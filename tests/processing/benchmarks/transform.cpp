// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <ios>
#include <iostream>
#include <limits>
#include <ratio>  // NOLINT(build/c++11): C++20 benchmark duration units.
#include <stdexcept>
#include <string>
#include <vector>

#include "curf/coordinates/transform_device.hpp"
#include "curf/tensor.hpp"

namespace {
  namespace c = curf::coordinates;
  using Clock = std::chrono::steady_clock;
  constexpr int trials = 5, eager_calls = 20, graph_calls = 16;

  /** @brief Surface every runtime/submission failure rather than reporting an invalid timing. */
  void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
  }

  /** @brief Benchmark-only device payload owner; timed code borrows existing allocations. */
  struct Memory {
    void* data = nullptr;

    explicit Memory(std::size_t bytes) { check(cudaMalloc(&data, bytes)); }

    ~Memory() { static_cast<void>(cudaFree(data)); }

    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;
  };

  /** @brief Keep timing/capture resources scoped, including if verification fails. */
  struct Execution {
    cudaStream_t stream{};
    cudaEvent_t begin{}, end{};
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};

    Execution() {
      check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      check(cudaEventCreate(&begin));
      check(cudaEventCreate(&end));
    }

    ~Execution() {
      static_cast<void>(cudaStreamSynchronize(stream));
      if (executable) static_cast<void>(cudaGraphExecDestroy(executable));
      if (graph) static_cast<void>(cudaGraphDestroy(graph));
      static_cast<void>(cudaEventDestroy(begin));
      static_cast<void>(cudaEventDestroy(end));
      static_cast<void>(cudaStreamDestroy(stream));
    }

    Execution(const Execution&) = delete;
    Execution& operator=(const Execution&) = delete;
  };

  /** @brief Median avoids making one scheduler interruption the benchmark result. */
  double median(std::array<double, trials> values) {
    std::sort(values.begin(), values.end());
    return values[trials / 2];
  }

  /** @brief Construct equivalent point sets with different physical tensor storage. */
  struct Layout {
    std::vector<std::int64_t> shape, strides;
    std::size_t count;

    Layout(std::int64_t points, const std::string& kind) {
      shape = {points, 3};
      if (kind == "grid")
        shape = {points >= 256 ? points / 256 : 1, points >= 256 ? 256 : points, 3};
      if (kind == "rank8") {
        shape = points >= 64 ? std::vector<std::int64_t>{2, 2, 2, 2, 2, 2, points / 64, 3}
                             : std::vector<std::int64_t>{1, 1, 1, 1, 1, 1, points, 3};
      }
      strides.resize(shape.size());
      std::int64_t step = 1;
      for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
        strides[i] = step;
        step *= shape[i];
      }
      count = static_cast<std::size_t>(points) * 3;
      if (kind == "padded") {
        strides = {4, 1};
        count = points * 4;
      }
      if (kind == "planar") strides = {1, points};
    }

    std::size_t offset(std::size_t point, int component) const {
      if (shape.size() == 2 && strides[0] == 1 && strides[1] != 1)
        return point + component * strides[1];
      return point * (shape.size() == 2 ? strides[0] : 3) + component;
    }
  };

  /** @brief Time the full public contract; graph batching isolates GPU work from host enqueue gaps.
   */
  template <typename In, typename Out>
  void measure(std::ostream& csv,
               const std::string& label,
               std::int64_t points,
               const std::string& layout_name,
               bool vector,
               bool inverse,
               const std::string& data,
               const std::string& frame_pair) {
    const Layout layout(points, layout_name);
    const c::EcefEnuTransform transform(c::GeodeticAnchor{37, -122, 100});
    const auto& t = transform.c_record();
    const auto earth = c::CartesianFrame::ecef();
    const c::CartesianFrame enu(c::CoordinateFrameType::enu, c::GeodeticAnchor{37, -122, 100});
    const c::CartesianFrame ned(c::CoordinateFrameType::ned, c::GeodeticAnchor{37.001, -122, 100});
    const std::array<double, 9> axes{.36, .48, -.8, -.8, .6, 0, .48, .64, .6};
    const c::CartesianFrame scene({-2700000, -4300000, 3900000}, axes);
    const c::CartesianTransform relationship(frame_pair == "ecef_enu" ? earth : enu,
                                             frame_pair == "ecef_enu"  ? enu
                                             : frame_pair == "enu_ned" ? ned
                                                                       : scene);
    const auto generic = inverse ? relationship.inverse() : relationship;
    const bool legacy = frame_pair == "legacy";
    std::vector<In> source(layout.count);
    std::vector<Out> result(layout.count);
    for (std::int64_t p = 0; p < points; ++p)
      for (int axis = 0; axis < 3; ++axis)
        source[layout.offset(p, axis)] = static_cast<In>(
            ((!inverse && !vector && (legacy || frame_pair == "ecef_enu")) ? t.origin_m[axis] : 0) +
            (p % 97 - 48) * .125 + axis * .25);
    if (data != "clean") {
      for (std::int64_t p = 0; p < points; ++p)
        if (data == "dense" || p % 97 == 0)
          source[layout.offset(p, 0)] = std::numeric_limits<In>::quiet_NaN();
    }
    Memory input(source.size() * sizeof(In)), output(result.size() * sizeof(Out)),
        status(sizeof(std::uint32_t));
    Execution execution;
    check(
        cudaMemcpy(input.data, source.data(), source.size() * sizeof(In), cudaMemcpyHostToDevice));
    const DLDevice device{kDLCUDA, 0};
    auto in = curf::make_tensor_descriptor(static_cast<In*>(input.data),
                                           layout.shape,
                                           layout.strides,
                                           device);
    auto out = curf::make_tensor_descriptor(static_cast<Out*>(output.data),
                                            layout.shape,
                                            layout.strides,
                                            device);
    auto flag = curf::make_tensor_descriptor(static_cast<std::uint32_t*>(status.data),
                                             std::array<std::int64_t, 1>{1},
                                             device);
    const auto direction =
        inverse ? c::TransformDirection::enu_to_ecef : c::TransformDirection::ecef_to_enu;
    const auto call = [&] {
      if (!legacy) {
        if (vector)
          c::transform_vectors<In, Out>(generic,
                                        in.dl_tensor(),
                                        out.dl_tensor(),
                                        flag.dl_tensor(),
                                        execution.stream);
        else
          c::transform_positions<In, Out>(generic,
                                          in.dl_tensor(),
                                          out.dl_tensor(),
                                          flag.dl_tensor(),
                                          execution.stream);
        return;
      }
      if (vector)
        c::transform_vectors<In, Out>(transform,
                                      in.dl_tensor(),
                                      out.dl_tensor(),
                                      flag.dl_tensor(),
                                      direction,
                                      execution.stream);
      else
        c::transform_positions<In, Out>(transform,
                                        in.dl_tensor(),
                                        out.dl_tensor(),
                                        flag.dl_tensor(),
                                        direction,
                                        execution.stream);
    };
    const auto first = Clock::now();
    call();
    const auto submitted = Clock::now();
    check(cudaStreamSynchronize(execution.stream));
    const auto completed = Clock::now();
    const auto us = [](auto duration) {
      return std::chrono::duration<double, std::micro>(duration).count();
    };
    check(cudaMemcpy(result.data(),
                     output.data,
                     result.size() * sizeof(Out),
                     cudaMemcpyDeviceToHost));
    std::uint32_t observed = 0;
    check(cudaMemcpy(&observed, status.data, sizeof(observed), cudaMemcpyDeviceToHost));
    if (observed != (data == "clean" ? 0U : 1U))
      throw std::runtime_error("Benchmark numerical status mismatch");
    // Verify sampled values before timing. Independent scientific references remain in unit tests.
    for (std::int64_t p = 0; p < points; p += std::max<std::int64_t>(1, points / 257)) {
      const bool invalid = data == "dense" || (data == "sparse" && p % 97 == 0);
      std::array<double, 3> value{};
      for (int axis = 0; axis < 3; ++axis) value[axis] = source[layout.offset(p, axis)];
      const auto expected = !legacy && !invalid
                                ? (vector ? generic.vector(value) : generic.position(value))
                            : invalid ? std::array<double, 3>{}
                            : vector  ? transform.vector(value, direction)
                                      : transform.position(value, direction);
      for (int axis = 0; axis < 3; ++axis) {
        const double tolerance =
            64 * std::numeric_limits<double>::epsilon() *
                (std::abs(t.origin_m[axis]) + std::abs(value[axis]) + 1) +
            2 * std::numeric_limits<Out>::epsilon() * (std::abs(expected[axis]) + 1);
        const double actual = result[layout.offset(p, axis)];
        if (!std::isfinite(actual) ||
            (invalid ? actual != 0 : std::abs(actual - expected[axis]) > tolerance))
          throw std::runtime_error("Benchmark output verification failed");
      }
    }
    for (int i = 0; i < 10; ++i) call();
    check(cudaStreamSynchronize(execution.stream));
    std::array<double, trials> host{}, eager{}, graph{};
    for (int trial = 0; trial < trials; ++trial) {
      const auto start = Clock::now();
      for (int i = 0; i < eager_calls; ++i) call();
      const auto end = Clock::now();
      check(cudaStreamSynchronize(execution.stream));
      host[trial] = us(end - start) / eager_calls;
      eager[trial] = us(Clock::now() - start) / eager_calls;
    }
    check(cudaStreamBeginCapture(execution.stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < graph_calls; ++i) call();
    check(cudaStreamEndCapture(execution.stream, &execution.graph));
    check(cudaGraphInstantiate(&execution.executable, execution.graph, 0));
    for (int i = 0; i < 3; ++i) check(cudaGraphLaunch(execution.executable, execution.stream));
    check(cudaStreamSynchronize(execution.stream));
    for (int trial = 0; trial < trials; ++trial) {
      check(cudaEventRecord(execution.begin, execution.stream));
      check(cudaGraphLaunch(execution.executable, execution.stream));
      check(cudaEventRecord(execution.end, execution.stream));
      check(cudaEventSynchronize(execution.end));
      float ms = 0;
      check(cudaEventElapsedTime(&ms, execution.begin, execution.end));
      graph[trial] = ms * 1000.0 / graph_calls;
    }
    csv << label << ',' << points << ',' << layout.shape.size() << ',' << layout_name << ','
        << sizeof(In) * 8 << ',' << sizeof(Out) * 8 << ',' << (vector ? "vector" : "position")
        << ',' << (inverse ? "inverse" : "forward") << ',' << data << ',' << us(submitted - first)
        << ',' << us(completed - first) << ',' << median(host) << ',' << median(eager) << ','
        << median(graph) << ','
        << points * 3.0 * (sizeof(In) + sizeof(Out)) / median(graph) / 1000.0 << '\n';
  }

  /** @brief A bounded sweep spans application pulse counts, image grids, layouts and failure
   * density.
   */
  template <typename In, typename Out>
  void sweep(std::ostream& csv, const std::string& label, const std::string& frame_pair) {
    for (auto points : {1LL, 512LL, 65536LL, 1048576LL})
      for (const std::string layout : {"compact", "padded", "planar", "grid", "rank8"})
        for (bool vector : {false, true})
          for (bool inverse : {false, true})
            measure<In, Out>(csv, label, points, layout, vector, inverse, "clean", frame_pair);
    for (const std::string layout : {"compact", "padded", "planar", "grid", "rank8"})
      for (const std::string data : {"sparse", "dense"})
        measure<In, Out>(csv, label, 65536, layout, false, false, data, frame_pair);
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 3 && argc != 4)
      throw std::invalid_argument(
          "Usage: curf_transform_benchmark LABEL OUTPUT.csv "
          "[legacy|ecef_enu|enu_ned|enu_scene]");
    const std::string frame_pair = argc == 4 ? argv[3] : "legacy";
    if (frame_pair != "legacy" && frame_pair != "ecef_enu" && frame_pair != "enu_ned" &&
        frame_pair != "enu_scene")
      throw std::invalid_argument("Unknown frame pair");
    std::ofstream csv(argv[2]);
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device, 0));
    int driver = 0, runtime = 0;
    check(cudaDriverGetVersion(&driver));
    check(cudaRuntimeGetVersion(&runtime));
    csv << "# gpu=" << device.name << ",driver=" << driver << ",runtime=" << runtime
        << ",pair=" << frame_pair << ",trials=" << trials << ",eager_calls=" << eager_calls
        << ",graph_calls=" << graph_calls << '\n';
    csv << "label,points,rank,layout,input_bits,output_bits,operation,direction,data,first_enqueue_"
           "us,first_complete_us,eager_enqueue_us,eager_complete_us,graph_us,logical_GBps\n";
    csv << std::setprecision(9);
    sweep<float, float>(csv, argv[1], frame_pair);
    sweep<float, double>(csv, argv[1], frame_pair);
    sweep<double, float>(csv, argv[1], frame_pair);
    sweep<double, double>(csv, argv[1], frame_pair);
    std::cout << "Verified and timed 360 transform cases: " << argv[2] << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
