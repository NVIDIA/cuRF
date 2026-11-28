// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

#include "curf/coordinates/lattice.hpp"
#include "curf/signal/accumulator.hpp"
#include "curf/signal/conditioning.hpp"
#include "curf/signal/phase_mapping.hpp"
#include "curf/signal/sar_processing.hpp"
#include "curf/signal/window.hpp"
#include "tests/processing/sar_test_support.hpp"
#include "tests/processing/stream_gate.hpp"

namespace {
  using curf_test::Buffer;
  using curf_test::check;
  using curf_test::L;
  using curf_test::require;
  using curf_test::Stream;
  using curf_test::Z;
  using Backend = curf::signal::BackprojectionBackend;

  /// @brief Retire executable and graph references before the borrowed payload owners leave scope.
  struct Graph {
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};

    Graph() = default;
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;

    ~Graph() {
      if (executable) static_cast<void>(cudaGraphExecDestroy(executable));
      if (graph) static_cast<void>(cudaGraphDestroy(graph));
    }

    void retire() {
      if (executable) check(cudaGraphExecDestroy(executable));
      if (graph) check(cudaGraphDestroy(graph));
      executable = nullptr;
      graph = nullptr;
    }

    template <typename Function>
    void record(cudaStream_t stream, Function function) {
      check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      try {
        function();
      } catch (...) {
        static_cast<void>(cudaStreamEndCapture(stream, &graph));
        throw;
      }
      check(cudaStreamEndCapture(stream, &graph));
    }

    void instantiate() { check(cudaGraphInstantiateWithFlags(&executable, graph, 0)); }

    void launch(cudaStream_t stream) { check(cudaGraphLaunch(executable, stream)); }
  };

  /// @brief Retire external references, then await CUDA's host-only acknowledgement.
  template <typename T, typename G>
  void retire(Graph& graph, curf::signal::BackprojectionAccumulator<T, G>& owner) {
    graph.retire();
    owner.wait_for_graph_retirement();
    require(!(owner.info().flags & CURF_ACCUMULATOR_CAPTURE_REFERENCES),
            "Owner graph retirement did not acknowledge");
  }

  /// @brief Use more completed FFT signatures than the retention target, with a larger request
  /// first.
  void grow_cache(cudaStream_t stream) {
    for (int length :
         {4096, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29}) {
      Buffer<std::complex<float>> input(2 * length), output(2 * length);
      const auto in = curf_test::matrix(input, 2, length, length, 1);
      const auto out = curf_test::matrix(output, 2, length, length, 1);
      curf::signal::sar_range_compress<float>(in.dl_tensor(), out.dl_tensor(), stream);
      check(cudaStreamSynchronize(stream));
    }
    int device = 0;
    cudaMemPool_t pool{};
    check(cudaGetDevice(&device));
    check(cudaDeviceGetDefaultMemPool(&pool, device));
    check(cudaMemPoolTrimTo(pool, 0));
    check(cudaDeviceGraphMemTrim(device));
  }

  /// @brief Compare complete replay with eager execution and an independent rounded-input DFT sum.
  template <typename T, typename G, int Bins = 17>
  void formation(Backend backend,
                 bool explicit_points,
                 bool grow,
                 cudaStream_t stream,
                 bool two_leg = false,
                 curf_midpoint_height_mode height = CURF_MIDPOINT_HEIGHT_VARIABLE,
                 bool third_order = false) {
    constexpr int pulses = 3, frequencies = 9, bins = Bins, pixels = 3;
    constexpr int stride = bins == 16 ? 1 : 2;
    const bool supplied = two_leg || bins % 2 == 0;
    Buffer<std::complex<T>> raw(stride * pulses * frequencies), profiles(stride * pulses * bins),
        eager_profiles(stride * pulses * bins);
    Buffer<std::complex<T>> image(pixels), eager(pixels);
    Buffer<T> taps(2 * frequencies), phase(pulses), weights(pulses);
    Buffer<G> positions(pulses * 3), receivers(pulses * 3), references(pulses * 3),
        points(pixels * 3);
    const auto history = curf_test::matrix(raw, pulses, frequencies, stride * frequencies, stride);
    const auto compressed = curf_test::matrix(profiles, pulses, bins, stride * bins, stride);
    const auto eager_compressed =
        curf_test::matrix(eager_profiles, pulses, bins, stride * bins, stride);
    const auto out = curf_test::matrix(image, 1, pixels, pixels, 1);
    const auto reference_image = curf_test::matrix(eager, 1, pixels, pixels, 1);
    const auto antenna = curf_test::matrix(positions, pulses, 3, 3, 1);
    const auto receiver = curf_test::matrix(receivers, pulses, 3, 3, 1);
    const auto pulse_weights = curf_test::vector_view(weights, pulses);
    const auto reference = curf_test::matrix(references, pulses, 3, 3, 1);
    const auto coefficients = curf::make_tensor_descriptor(taps.data,
                                                           std::array<std::int64_t, 1>{frequencies},
                                                           std::array<std::int64_t, 1>{2},
                                                           DLDevice{kDLCUDAManaged, 0});
    const auto errors = curf_test::vector_view(phase, pulses);
    const auto lattice = curf::make_tensor_descriptor(points.data,
                                                      std::array<std::int64_t, 3>{1, pixels, 3},
                                                      DLDevice{kDLCUDAManaged, 0});
    const curf::coordinates::ImageGrid grid(curf_test::frame(),
                                            {-0.5, 0, 0},
                                            {0, 1, 0},
                                            {0.5, 0, 0},
                                            1,
                                            pixels);
    constexpr double spacing = 0.25;
    const double step = 299792458.0 / (2 * bins * spacing);
    const auto sampling =
        curf::coordinates::derive_sar_range_sampling(2e8, step, frequencies, bins);
    const curf::signal::BackprojectionConfig config{
        two_leg ? curf::signal::BackprojectionModel::explicit_tx_rx
                : curf::signal::BackprojectionModel::effective_center,
        backend,
        backend == Backend::block_taylor_two_leg_fp64 ? 90.0 : 0.0};
    const curf::TensorInput rx(two_leg ? &receiver.dl_tensor() : nullptr);
    const curf::TensorInput aperture(two_leg ? &pulse_weights.dl_tensor() : nullptr);
    const curf::signal::WindowSpec hann(curf::signal::WindowType::hann);
    auto populate = [&](int iteration) {
      if (supplied)
        for (int f = 0; f < frequencies; ++f)
          taps[2 * f] = static_cast<T>(0.5 + 0.0625 * (f + iteration));
      for (int pixel = 0; pixel < pixels; ++pixel) {
        points[pixel * 3] =
            static_cast<G>(-0.5 + pixel * 0.5 + (explicit_points ? iteration * 0.02 : 0));
        points[pixel * 3 + 1] = points[pixel * 3 + 2] = 0;
      }
      for (int pulse = 0; pulse < pulses; ++pulse) {
        positions[pulse * 3] = static_cast<G>(100 + pulse * 3 + iteration);
        positions[pulse * 3 + 1] = static_cast<G>(30 + iteration * 2);
        positions[pulse * 3 + 2] = 0;
        receivers[pulse * 3] = static_cast<G>(110 - pulse + iteration);
        receivers[pulse * 3 + 1] = static_cast<G>(-32 + 3 * iteration);
        receivers[pulse * 3 + 2] = 0;
        weights[pulse] = static_cast<T>(1 + 0.25 * pulse - 0.1 * iteration);
        references[pulse * 3] = static_cast<G>(0.1 * iteration);
        references[pulse * 3 + 1] = references[pulse * 3 + 2] = 0;
        phase[pulse] = static_cast<T>(0.2 * pulse + 0.1 * iteration);
        const L target = std::hypot(static_cast<L>(positions[pulse * 3]),
                                    static_cast<L>(positions[pulse * 3 + 1]));
        const L origin = std::hypot(static_cast<L>(positions[pulse * 3]) - references[pulse * 3],
                                    static_cast<L>(positions[pulse * 3 + 1]));
        for (int frequency = 0; frequency < frequencies; ++frequency) {
          const auto value =
              Z(1 + 0.125L * iteration, 0.25L) *
              curf_test::polar(-4 * curf_test::pi * (2e8L + frequency * static_cast<L>(step)) /
                                   curf_test::speed * (target - origin) +
                               phase[pulse]);
          raw[stride * (pulse * frequencies + frequency)] = {static_cast<T>(value.real()),
                                                             static_cast<T>(value.imag())};
        }
      }
    };
    auto chain = [&](const DLTensor& destination, const DLTensor& ranges) {
      if (!supplied) curf::signal::generate_window<T>(coefficients.dl_tensor(), hann, stream);
      curf::signal::sar_range_compress<T>(history.dl_tensor(),
                                          coefficients.dl_tensor(),
                                          ranges,
                                          bins,
                                          curf::signal::FftNormalization::backward,
                                          stream);
      curf::signal::apply_phase<T>(ranges,
                                   errors.dl_tensor(),
                                   ranges,
                                   0,
                                   curf::signal::PhaseSign::subtract,
                                   stream);
      if (height != CURF_MIDPOINT_HEIGHT_VARIABLE || third_order) {
        const curf::signal::MidpointOptions options{
            third_order ? CURF_MIDPOINT_TAYLOR_FAST : CURF_MIDPOINT_DOUBLE,
            third_order ? CURF_MIDPOINT_PHASE_LUT : 0,
            third_order ? CURF_MIDPOINT_TAYLOR_THIRD_ORDER : CURF_MIDPOINT_TAYLOR_STANDARD,
            height};
        curf::signal::backproject<T, G>(ranges,
                                        antenna.dl_tensor(),
                                        reference.dl_tensor(),
                                        grid,
                                        destination,
                                        sampling.range_spacing_m,
                                        sampling.range_origin_m,
                                        sampling.phase_reference_frequency_hz,
                                        options,
                                        stream);
      } else if (explicit_points)
        curf::signal::backproject<T, G>(ranges,
                                        antenna.dl_tensor(),
                                        rx,
                                        reference.dl_tensor(),
                                        lattice.dl_tensor(),
                                        grid.frame(),
                                        destination,
                                        sampling.range_spacing_m,
                                        sampling.range_origin_m,
                                        sampling.phase_reference_frequency_hz,
                                        config,
                                        aperture,
                                        stream);
      else
        curf::signal::backproject<T, G>(ranges,
                                        antenna.dl_tensor(),
                                        rx,
                                        reference.dl_tensor(),
                                        grid,
                                        destination,
                                        sampling.range_spacing_m,
                                        sampling.range_origin_m,
                                        sampling.phase_reference_frequency_hz,
                                        config,
                                        aperture,
                                        stream);
    };
    populate(0);
    chain(reference_image.dl_tensor(), eager_compressed.dl_tensor());
    check(cudaStreamSynchronize(stream));
    for (int pixel = 0; pixel < pixels; ++pixel) image[pixel] = {42, -17};
    Graph graph;
    graph.record(stream, [&] { chain(out.dl_tensor(), compressed.dl_tensor()); });
    for (int pixel = 0; pixel < pixels; ++pixel)
      require(image[pixel] == std::complex<T>(42, -17), "Capture eagerly changed the image");
    graph.instantiate();
    if (grow) grow_cache(stream);
    for (int iteration = 0; iteration < 3; ++iteration) {
      populate(iteration);
      chain(reference_image.dl_tensor(), eager_compressed.dl_tensor());
      graph.launch(stream);
      check(cudaStreamSynchronize(stream));
      for (int sample = 0; sample < pulses * bins; ++sample)
        require(std::abs(profiles[stride * sample] - eager_profiles[stride * sample]) < 1e-6,
                "Replayed profiles differ from separate eager compression and phase application");
      for (int pixel = 0; pixel < pixels; ++pixel) {
        const L error = std::abs(curf_test::wide(image[pixel]) - curf_test::wide(eager[pixel]));
        require(error < 1e-6L, "Replay changed the eager source-backend result");
        // Independent DFT then the documented source-family interpolation and carrier phase.
        Z expected{};
        for (int pulse = 0; pulse < pulses; ++pulse) {
          std::array<Z, bins> profile{};
          for (int bin = 0; bin < bins; ++bin)
            for (int frequency = 0; frequency < frequencies; ++frequency) {
              const auto sample = curf_test::wide(raw[stride * (pulse * frequencies + frequency)]);
              const L tap =
                  supplied ? static_cast<L>(taps[2 * frequency])
                           : (1 - std::cos(2 * curf_test::pi * frequency / (frequencies - 1))) *
                                 frequencies / static_cast<L>(frequencies - 1);
              profile[bin] += sample * tap / static_cast<L>(bins) *
                              curf_test::polar(2 * curf_test::pi * (frequency - frequencies / 2) *
                                                   (bin - (bins - 1) / 2.0L) / bins -
                                               phase[pulse]);
            }
          const L x = explicit_points ? static_cast<L>(points[pixel * 3]) : -0.5L + pixel * 0.5L;
          const L distance = std::hypot(static_cast<L>(positions[pulse * 3]) - x,
                                        static_cast<L>(positions[pulse * 3 + 1]));
          const L baseline =
              std::hypot(static_cast<L>(positions[pulse * 3]) - references[pulse * 3],
                         static_cast<L>(positions[pulse * 3 + 1]));
          L delta = distance - baseline;
          if (two_leg) {
            const L rx_x = receivers[pulse * 3], rx_y = receivers[pulse * 3 + 1];
            delta = (delta + std::hypot(rx_x - x, rx_y) -
                     std::hypot(rx_x - references[pulse * 3], rx_y)) /
                    2;
          }
          const L bin = (delta - sampling.range_origin_m) / spacing;
          const int low = static_cast<int>(std::floor(bin));
          if (low >= 0 && low + 1 < bins) {
            const L fraction = bin - low;
            expected += (two_leg ? static_cast<L>(weights[pulse]) : 1) *
                        ((1 - fraction) * profile[low] + fraction * profile[low + 1]) *
                        curf_test::polar(4 * curf_test::pi * sampling.phase_reference_frequency_hz /
                                         curf_test::speed * delta);
          }
        }
        const L budget = !two_leg                                        ? 0.005L
                         : backend == Backend::block_taylor_two_leg_fp64 ? 2e-4L
                         : std::is_same_v<T, float>                      ? 3e-6L
                                                                         : 5e-8L;
        require(std::abs(curf_test::wide(image[pixel]) - expected) < budget,
                "Captured chain exceeded its independent complex-value fixture budget");
      }
    }
  }

  /// @brief Qualify device denominator state changes and graph-owned reduction scratch across
  /// replay.
  template <typename T>
  void normalization(cudaStream_t stream) {
    for (int length : {2, 17, 131071}) {
      Buffer<T> input(length), output(length);
      Buffer<std::uint32_t> flag(1);
      const auto in = curf_test::vector_view(input, length),
                 out = curf_test::vector_view(output, length);
      const auto status = curf::make_tensor_descriptor(flag.data,
                                                       std::array<std::int64_t, 0>{},
                                                       DLDevice{kDLCUDAManaged, 0});
      auto run = [&] {
        curf::signal::normalize_window<T>(in.dl_tensor(),
                                          out.dl_tensor(),
                                          status.dl_tensor(),
                                          curf::signal::WindowNormalization::coherent_gain,
                                          stream);
      };
      for (int i = 0; i < length; ++i) input[i] = 1;
      run();
      check(cudaStreamSynchronize(stream));
      Graph graph;
      graph.record(stream, run);
      graph.instantiate();
      if (length == 2) {
        Buffer<T> large_input(1048576), large_output(1048576);
        for (std::size_t index = 0; index < large_input.size; ++index) large_input[index] = 1;
        const auto large_in = curf_test::vector_view(large_input, 1048576);
        const auto large_out = curf_test::vector_view(large_output, 1048576);
        curf::signal::normalize_window<T>(large_in.dl_tensor(),
                                          large_out.dl_tensor(),
                                          curf::signal::WindowNormalization::coherent_gain,
                                          stream);
        check(cudaStreamSynchronize(stream));
      }
      for (int iteration = 0; iteration < 4; ++iteration) {
        for (int i = 0; i < length; ++i) input[i] = iteration == 1 ? 0 : static_cast<T>(i % 7 + 1);
        const bool overflow = length > 2 && iteration == 2;
        if (overflow) {
          for (int index = 0; index < length; ++index) input[index] = 0;
          input[0] = std::is_same_v<T, float> ? static_cast<T>(1e20) : static_cast<T>(1e300);
          input[1] = -input[0];
          input[2] = static_cast<T>(1e-25);
        }
        graph.launch(stream);
        check(cudaStreamSynchronize(stream));
        require(overflow ? flag[0] != 0
                         : flag[0] == (iteration == 1 ? CURF_WINDOW_STATUS_ZERO_DENOMINATOR : 0),
                "Captured denominator flags did not recompute or reset");
        L sum = 0;
        for (int i = 0; i < length; ++i) sum += output[i];
        require(iteration == 1 || overflow
                    ? sum == 0
                    : std::abs(sum - length) < 4 * length * std::numeric_limits<T>::epsilon(),
                "Captured reduction reused stale state or scratch");
      }
    }
  }

  /// @brief Retain one image through idle graphs, reject eager transitions and acknowledge
  /// retirement.
  template <typename T, typename G>
  void accumulation(Backend backend,
                    bool explicit_points,
                    cudaStream_t stream,
                    double origin = -2,
                    bool two_leg = false,
                    curf_midpoint_height_mode height = CURF_MIDPOINT_HEIGHT_VARIABLE) {
    Buffer<std::complex<T>> values(3 * 5), image(1);
    Buffer<G> geometry(9), receiver_geometry(9), reference_geometry(9), lattice(3);
    Buffer<T> weights(3);
    const auto input = curf_test::matrix(values, 3, 5, 5, 1);
    const auto pos = curf_test::matrix(geometry, 3, 3, 3, 1);
    const auto receiver = curf_test::matrix(receiver_geometry, 3, 3, 3, 1);
    const curf::TensorInput rx(two_leg ? &receiver.dl_tensor() : nullptr);
    const auto ref = curf_test::matrix(reference_geometry, 3, 3, 3, 1);
    const auto output = curf_test::matrix(image, 1, 1, 1, 1);
    const auto taps = curf_test::vector_view(weights, 3);
    const auto points = curf::make_tensor_descriptor(lattice.data,
                                                     std::array<std::int64_t, 3>{1, 1, 3},
                                                     DLDevice{kDLCUDAManaged, 0});
    const curf::coordinates::ImageGrid grid(curf_test::frame(),
                                            {0, 0, 0},
                                            {1, 0, 0},
                                            {0, 1, 0},
                                            1,
                                            1);
    for (int pulse = 0; pulse < 3; ++pulse) {
      geometry[pulse * 3 + 1] = 100;
      receiver_geometry[pulse * 3 + 1] = -110;
      weights[pulse] = 1;
      for (int bin = 0; bin < 5; ++bin) values[pulse * 5 + bin] = {1, 0.25};
    }
    using Owner = curf::signal::BackprojectionAccumulator<T, G>;
    const curf::signal::BackprojectionConfig config{
        two_leg ? curf::signal::BackprojectionModel::explicit_tx_rx
                : curf::signal::BackprojectionModel::effective_center,
        backend,
        backend == Backend::block_taylor_two_leg_fp64 ? 90.0 : 0.0};
    const curf::signal::MidpointOptions options{CURF_MIDPOINT_DOUBLE,
                                                0,
                                                CURF_MIDPOINT_TAYLOR_STANDARD,
                                                height};
    Owner owner = height != CURF_MIDPOINT_HEIGHT_VARIABLE
                      ? Owner(points.dl_tensor(), grid.frame(), options, stream)
                  : explicit_points ? Owner(points.dl_tensor(), grid.frame(), config, stream)
                                    : Owner(grid, config, stream);
    // Warm proof/scratch and signed removal capacity, then restore a truly empty image.
    owner.add_pulses(input.dl_tensor(),
                     pos.dl_tensor(),
                     rx,
                     ref.dl_tensor(),
                     1,
                     origin,
                     1e8,
                     taps.dl_tensor(),
                     stream);
    if (!two_leg && backend == Backend::direct_fp64 && !explicit_points &&
        height == CURF_MIDPOINT_HEIGHT_VARIABLE) {
      check(cudaStreamSynchronize(stream));
      Graph rejected;
      rejected.record(stream, [&] {
        auto malformed = output.dl_tensor();
        malformed.ndim = 1;
        require(curf_backprojection_accumulator_copy_image(owner.native_handle(),
                                                           &malformed,
                                                           stream,
                                                           nullptr) == CURF_ERROR_INVALID_ARGUMENT,
                "Captured snapshot accepted a malformed destination");
        require(curf_backprojection_accumulator_add(owner.native_handle(),
                                                    &input.dl_tensor(),
                                                    &pos.dl_tensor(),
                                                    nullptr,
                                                    &ref.dl_tensor(),
                                                    nullptr,
                                                    1,
                                                    origin,
                                                    -1,
                                                    stream,
                                                    nullptr) == CURF_ERROR_INVALID_ARGUMENT,
                "Captured midpoint update accepted invalid sampling");
        require(curf_backprojection_accumulator_subtract(owner.native_handle(),
                                                         &input.dl_tensor(),
                                                         &pos.dl_tensor(),
                                                         nullptr,
                                                         &ref.dl_tensor(),
                                                         &taps.dl_tensor(),
                                                         1,
                                                         origin,
                                                         1e8,
                                                         stream,
                                                         nullptr) == CURF_ERROR_NOT_SUPPORTED,
                "Captured midpoint subtraction accepted cold removal weights");
      });
      require(!(owner.info().flags & CURF_ACCUMULATOR_CAPTURE_REFERENCES),
              "Rejected midpoint operations pinned an empty graph");
      owner.copy_image(output.dl_tensor(), stream);
      check(cudaStreamSynchronize(stream));
      require(std::abs(image[0] - std::complex<T>(3, 0.75)) < 1e-5,
              "Rejected midpoint operations changed or blocked eager image access");
    }
    owner.subtract_pulses(input.dl_tensor(),
                          pos.dl_tensor(),
                          rx,
                          ref.dl_tensor(),
                          1,
                          origin,
                          1e8,
                          taps.dl_tensor(),
                          stream);
    owner.reset(stream);
    check(cudaStreamSynchronize(stream));
    image[0] = {42, -17};
    if (explicit_points)
      lattice[2] = G{123};  // The completed private copy/proof must not borrow this source anymore.
    if (height != CURF_MIDPOINT_HEIGHT_VARIABLE) {
      const auto frame = grid.frame();
      Graph borrowed;
      borrowed.record(stream, [&] {
        require(curf_backproject_points_with_midpoint_options(&input.dl_tensor(),
                                                              &pos.dl_tensor(),
                                                              &ref.dl_tensor(),
                                                              nullptr,
                                                              &points.dl_tensor(),
                                                              &frame.c_record(),
                                                              &output.dl_tensor(),
                                                              1,
                                                              origin,
                                                              1e8,
                                                              &options,
                                                              stream,
                                                              nullptr) == CURF_ERROR_NOT_SUPPORTED,
                "Capture admitted value-dependent validation of borrowed point heights");
      });
      borrowed.retire();
    }
    Graph graph;
    graph.record(stream, [&] {
      owner.reset(stream);
      owner.add_pulses(input.dl_tensor(),
                       pos.dl_tensor(),
                       rx,
                       ref.dl_tensor(),
                       1,
                       origin,
                       1e8,
                       taps.dl_tensor(),
                       stream);
      owner.subtract_pulses(input.dl_tensor(),
                            pos.dl_tensor(),
                            rx,
                            ref.dl_tensor(),
                            1,
                            origin,
                            1e8,
                            taps.dl_tensor(),
                            stream);
      owner.add_pulses(input.dl_tensor(),
                       pos.dl_tensor(),
                       rx,
                       ref.dl_tensor(),
                       1,
                       origin,
                       1e8,
                       taps.dl_tensor(),
                       stream);
      owner.copy_image(output.dl_tensor(), stream);
    });
    require(image[0] == std::complex<T>(42, -17), "Capture eagerly mutated retained state/output");
    require(owner.info().flags & CURF_ACCUMULATOR_CAPTURE_REFERENCES,
            "Owner did not retain its graph");
    bool refused = false;
    try {
      owner.close();
    } catch (const curf::Error& error) {
      refused = error.status() == CURF_ERROR_NOT_SUPPORTED;
    }
    require(refused, "Close consumed a captured owner");
    if (two_leg) {
      Graph competing;
      competing.record(stream, [&] {
        require(curf_backprojection_accumulator_reset(owner.native_handle(), stream, nullptr) ==
                    CURF_ERROR_NOT_SUPPORTED,
                "A second recording acquired a pinned two-leg owner");
      });
      competing.retire();
    }
    require(curf_backprojection_accumulator_reset(owner.native_handle(), stream, nullptr) ==
                CURF_ERROR_NOT_SUPPORTED,
            "Eager mutation of a captured owner was admitted");
    require(curf_backprojection_accumulator_replace_grid(owner.native_handle(),
                                                         &grid.c_record(),
                                                         stream,
                                                         nullptr) == CURF_ERROR_NOT_SUPPORTED,
            "Idle graph did not protect geometry replacement");
    graph.instantiate();
    for (int iteration = 1; iteration <= 3; ++iteration) {
      for (int pulse = 0; pulse < 3; ++pulse) weights[pulse] = static_cast<T>(iteration);
      graph.launch(stream);
      check(cudaStreamSynchronize(stream));
      require(std::abs(image[0] - std::complex<T>(3 * iteration, 0.75 * iteration)) < 1e-5,
              "Captured reset/update/snapshot reused state or stale weights");
    }
    retire(graph, owner);
    owner.reset(stream);
    check(cudaStreamSynchronize(stream));
    Buffer<T> old_weights(3);
    const auto old_taps = curf_test::vector_view(old_weights, 3);
    Graph sliding;
    sliding.record(stream, [&] {
      owner.add_pulses(input.dl_tensor(),
                       pos.dl_tensor(),
                       rx,
                       ref.dl_tensor(),
                       1,
                       origin,
                       1e8,
                       taps.dl_tensor(),
                       stream);
      owner.subtract_pulses(input.dl_tensor(),
                            pos.dl_tensor(),
                            rx,
                            ref.dl_tensor(),
                            1,
                            origin,
                            1e8,
                            old_taps.dl_tensor(),
                            stream);
      owner.copy_image(output.dl_tensor(), stream);
    });
    sliding.instantiate();
    Graph sliding_clone;
    if (two_leg) {
      check(cudaGraphClone(&sliding_clone.graph, sliding.graph));
      sliding_clone.instantiate();
    }
    Stream replay;
    cudaEvent_t ready{};
    check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    check(cudaEventRecord(ready, stream));
    check(cudaStreamWaitEvent(replay.value, ready, 0));
    for (int iteration = 1; iteration <= 3; ++iteration) {
      for (int pulse = 0; pulse < 3; ++pulse) {
        weights[pulse] = static_cast<T>(iteration);
        old_weights[pulse] = static_cast<T>(iteration - 1);
      }
      (two_leg && iteration == 2 ? sliding_clone : sliding).launch(replay.value);
      check(cudaStreamSynchronize(replay.value));
      require(std::abs(image[0] - std::complex<T>(3 * iteration, 0.75 * iteration)) < 1e-5,
              "Sliding replay did not preserve accumulated state across launches/streams");
    }
    check(cudaEventDestroy(ready));
    sliding_clone.retire();
    retire(sliding, owner);
    if (two_leg) {
      // The full retained chain combines an FFT lane and the owner in the same graph.
      Buffer<std::complex<T>> compressed(15);
      const auto compressed_view = curf_test::matrix(compressed, 3, 5, 5, 1);
      const auto compress = [&] {
        curf::signal::sar_range_compress<T>(input.dl_tensor(), compressed_view.dl_tensor(), stream);
      };
      compress();
      check(cudaStreamSynchronize(stream));
      Graph chain;
      chain.record(stream, [&] {
        owner.reset(stream);
        compress();
        owner.add_pulses(compressed_view.dl_tensor(),
                         pos.dl_tensor(),
                         rx,
                         ref.dl_tensor(),
                         1,
                         -2,
                         1e8,
                         stream);
        owner.copy_image(output.dl_tensor(), stream);
      });
      chain.instantiate();
      for (int iteration = 1; iteration <= 3; ++iteration) {
        for (int sample = 0; sample < 15; ++sample)
          values[sample] = std::complex<T>(iteration, 0.25 * iteration);
        chain.launch(stream);
        check(cudaStreamSynchronize(stream));
        require(std::abs(image[0] - std::complex<T>(3 * iteration, 0.75 * iteration)) < 1e-5,
                "Captured retained range compression or formation reused an old payload");
      }
      retire(chain, owner);
    }
    owner.close();
  }

  /// @brief Qualify cloneable kernel-only routes with changing phase/tap payloads and static
  /// geometry.
  void pure_clones(cudaStream_t stream) {
    Buffer<std::complex<double>> input(6), output(6);
    Buffer<double> weights(2), phase(3), mapped(5), affine_points(18), polar_points(18);
    const auto samples = curf_test::matrix(input, 3, 2, 2, 1);
    const auto result = curf_test::matrix(output, 3, 2, 2, 1);
    const auto taps = curf_test::vector_view(weights, 2), errors = curf_test::vector_view(phase, 3),
               target = curf_test::vector_view(mapped, 5);
    const auto affine = curf::make_tensor_descriptor(affine_points.data,
                                                     std::array<std::int64_t, 3>{2, 3, 3},
                                                     DLDevice{kDLCUDAManaged, 0});
    const auto curved = curf::make_tensor_descriptor(polar_points.data,
                                                     std::array<std::int64_t, 3>{2, 3, 3},
                                                     DLDevice{kDLCUDAManaged, 0});
    const auto frame = curf_test::frame();
    const curf::coordinates::ImageGrid grid(frame, {0, 0, 0}, {0.5, 0, 0}, {0, 0.25, 0}, 2, 3);
    const curf::coordinates::PolarAuxiliaryGrid
        polar(frame, {0, -100, 0}, {0, 1, 0}, {1, 0, 0}, 100, 0.5, 0.001, 2, 3);
    auto run = [&] {
      curf::signal::apply_window<double>(samples.dl_tensor(),
                                         taps.dl_tensor(),
                                         result.dl_tensor(),
                                         1,
                                         stream);
      curf::signal::apply_phase<double>(result.dl_tensor(),
                                        errors.dl_tensor(),
                                        result.dl_tensor(),
                                        0,
                                        curf::signal::PhaseSign::subtract,
                                        stream);
      curf::signal::map_pga_phase<double>(errors.dl_tensor(),
                                          target.dl_tensor(),
                                          0,
                                          1,
                                          0,
                                          0.5,
                                          stream);
      curf::coordinates::generate_sample_points<double>(grid, affine.dl_tensor(), stream);
      curf::coordinates::generate_sample_points<double>(polar, curved.dl_tensor(), stream);
    };
    run();
    check(cudaStreamSynchronize(stream));
    for (int i = 0; i < 6; ++i) output[i] = {42, -17};
    Graph original, clone;
    original.record(stream, run);
    require(output[0] == std::complex<double>(42, -17), "Kernel capture executed output writes");
    check(cudaGraphClone(&clone.graph, original.graph));
    original.instantiate();
    clone.instantiate();
    for (int iteration = 0; iteration < 3; ++iteration) {
      weights[0] = 2 + iteration;
      weights[1] = -0.5;
      for (int row = 0; row < 3; ++row) {
        phase[row] = 0.1 * row + 0.05 * iteration;
        for (int col = 0; col < 2; ++col)
          input[row * 2 + col] = {1.0 + iteration + row, 0.25 * col};
      }
      (iteration % 2 ? clone : original).launch(stream);
      check(cudaStreamSynchronize(stream));
      for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 2; ++col) {
          const Z expected = curf_test::wide(input[row * 2 + col]) * static_cast<L>(weights[col]) *
                             curf_test::polar(-static_cast<L>(phase[row]));
          require(std::abs(curf_test::wide(output[row * 2 + col]) - expected) < 2e-14L,
                  "Kernel-only graph/clone did not recompute payload values");
        }
      for (int i = 0; i < 5; ++i) {
        const int low = i / 2, high = std::min(low + 1, 2);
        const double expected = i % 2 ? (phase[low] + phase[high]) / 2 : phase[low];
        require(std::abs(mapped[i] - expected) < 1e-15,
                "Cloned phase transfer reused stale values");
      }
      for (int row = 0; row < 2; ++row)
        for (int col = 0; col < 3; ++col) {
          const auto a = grid.position(row, col), b = polar.position(row, col);
          for (int axis = 0; axis < 3; ++axis) {
            const int index = (row * 3 + col) * 3 + axis;
            require(std::abs(affine_points[index] - a[axis]) < 1e-13 &&
                        std::abs(polar_points[index] - b[axis]) < 1e-13,
                    "Cloned geometry calculation changed");
          }
        }
    }
  }

  /// @brief Prove graph clones retain the same private image until the final reference retires.
  void owner_clones(cudaStream_t stream) {
    Buffer<std::complex<float>> image(1);
    const auto output = curf_test::matrix(image, 1, 1, 1, 1);
    const curf::coordinates::ImageGrid grid(curf_test::frame(),
                                            {0, 0, 0},
                                            {1, 0, 0},
                                            {0, 1, 0},
                                            1,
                                            1);
    curf::signal::BackprojectionAccumulator<float> owner(grid, Backend::direct_fp64, stream);
    owner.copy_image(output.dl_tensor(), stream);
    check(cudaStreamSynchronize(stream));
    Graph original, clone;
    original.record(stream, [&] {
      owner.reset(stream);
      owner.copy_image(output.dl_tensor(), stream);
    });
    check(cudaGraphClone(&clone.graph, original.graph));
    original.instantiate();
    clone.instantiate();
    original.retire();
    require(owner.info().flags & CURF_ACCUMULATOR_CAPTURE_REFERENCES,
            "Clone lost owner protection");
    image[0] = {42, -17};
    clone.launch(stream);
    check(cudaStreamSynchronize(stream));
    require(image[0] == std::complex<float>{}, "Captured owner reset/snapshot clone failed");
    clone.retire();
    // Reverse RAII hands off cleanup if CUDA's host retirement acknowledgement is still pending.
  }

  /// @brief Keep an outstanding launch pending long enough to test retirement protection
  /// deterministically.
  void pending_retirement(cudaStream_t stream) {
    Buffer<std::complex<float>> image(1);
    const auto output = curf_test::matrix(image, 1, 1, 1, 1);
    const curf::coordinates::ImageGrid grid(curf_test::frame(),
                                            {0, 0, 0},
                                            {1, 0, 0},
                                            {0, 1, 0},
                                            1,
                                            1);
    curf::signal::BackprojectionAccumulator<float> owner(grid, Backend::direct_fp64, stream);
    owner.copy_image(output.dl_tensor(), stream);
    check(cudaStreamSynchronize(stream));
    Graph graph;
    graph.record(stream, [&] {
      owner.reset(stream);
      owner.copy_image(output.dl_tensor(), stream);
    });
    graph.instantiate();
    curf_test::GpuStreamGate gate(stream);
    graph.launch(stream);
    graph.retire();
    const bool pinned = (owner.info().flags & CURF_ACCUMULATOR_CAPTURE_REFERENCES) != 0;
    bool refused = false;
    try {
      owner.close();
    } catch (const curf::Error& error) {
      refused = error.status() == CURF_ERROR_NOT_SUPPORTED;
    }
    gate.release();
    check(cudaStreamSynchronize(stream));
    require(pinned && refused, "Outstanding launch did not retain/protect its owner");
    retire(graph, owner);
    owner.close();
  }

  /// @brief Refuse cold/foreign-stream plans and host-state transitions without launching invalid
  /// graphs.
  void admission(cudaStream_t stream) {
    Buffer<std::complex<double>> input(7 * 31), output(7 * 37);
    const auto in = curf_test::matrix(input, 7, 31, 31, 1),
               out = curf_test::matrix(output, 7, 37, 37, 1);
    curf_error error = CURF_ERROR_INIT;
    auto call = [&](cudaStream_t recording) {
      return curf_sar_range_compress(&in.dl_tensor(),
                                     nullptr,
                                     &out.dl_tensor(),
                                     nullptr,
                                     37,
                                     CURF_FFT_BACKWARD,
                                     recording,
                                     &error);
    };
    Graph cold;
    cold.record(stream, [&] {
      require(call(stream) == CURF_ERROR_NOT_SUPPORTED,
              "Cold FFT planning was admitted during capture");
    });
    cold.retire();
    curf_test::c_success(call(stream), error);
    check(cudaStreamSynchronize(stream));
    Stream other;
    Graph wrong_stream;
    wrong_stream.record(other.value, [&] {
      require(call(other.value) == CURF_ERROR_NOT_SUPPORTED,
              "Foreign-stream FFT warmup was admitted");
    });
    wrong_stream.retire();
    const curf::signal::WindowSpec hann(curf::signal::WindowType::hann);
    Graph generated;
    generated.record(stream, [&] {
      require(curf_sar_range_compress(&in.dl_tensor(),
                                      nullptr,
                                      &out.dl_tensor(),
                                      &hann.c_record(),
                                      37,
                                      CURF_FFT_BACKWARD,
                                      stream,
                                      &error) == CURF_ERROR_NOT_SUPPORTED,
              "Generated coefficient cache entered capture");
    });
    generated.retire();
    const curf::coordinates::ImageGrid grid(curf_test::frame(),
                                            {0, 0, 0},
                                            {1, 0, 0},
                                            {0, 1, 0},
                                            2,
                                            1);
    curf::signal::BackprojectionAccumulator<float> owner(grid, Backend::direct_fp64, stream);
    owner.scroll_rows(1, stream);
    check(cudaStreamSynchronize(stream));
    Graph transition;
    transition.record(stream, [&] {
      require(curf_backprojection_accumulator_reset(owner.native_handle(), stream, nullptr) ==
                  CURF_ERROR_NOT_SUPPORTED,
              "Captured reset advanced post-scroll host state");
    });
    transition.retire();
    require(!(owner.info().flags & CURF_ACCUMULATOR_SUBTRACTION_ALLOWED),
            "Capture changed a host removal flag without execution");
    owner.reset(stream);
    owner.close();
  }

  /// @brief Register context teardown before lazy library resources so cached plans retire first.
  struct Contexts {
    CUcontext first{}, second{};

    Contexts() {
      check(cudaSetDevice(0));
      CUcontext previous{};
      CUdevice device{};
      require(cuCtxGetCurrent(&previous) == CUDA_SUCCESS &&
                  cuCtxGetDevice(&device) == CUDA_SUCCESS &&
                  cuCtxCreate(&first, nullptr, 0, device) == CUDA_SUCCESS &&
                  cuCtxCreate(&second, nullptr, 0, device) == CUDA_SUCCESS &&
                  cuCtxSetCurrent(previous) == CUDA_SUCCESS,
              "Cannot prepare independent CUDA contexts");
    }

    ~Contexts() {
      static_cast<void>(cuCtxDestroy(second));
      static_cast<void>(cuCtxDestroy(first));
    }
  };

  /// @brief Restore caller context after an independently scoped stream/resource qualification.
  struct Context {
    explicit Context(CUcontext value) {
      require(cuCtxPushCurrent(value) == CUDA_SUCCESS, "Cannot enter context");
    }

    ~Context() {
      CUcontext popped{};
      static_cast<void>(cuCtxPopCurrent(&popped));
    }
  };

  /// @brief Keep a captured FFT idle while identical signatures and cache growth run in another
  /// context.
  void independent_contexts(const Contexts& contexts) {
    Context outer(contexts.first);
    Stream first_stream;
    Buffer<std::complex<float>> first_input(14), first_output(14);
    const auto first_in = curf_test::matrix(first_input, 2, 7, 7, 1);
    const auto first_out = curf_test::matrix(first_output, 2, 7, 7, 1);
    for (int i = 0; i < 14; ++i) first_input[i] = {1, 0.125};
    const auto first_call = [&] {
      curf::signal::sar_range_compress<float>(first_in.dl_tensor(),
                                              first_out.dl_tensor(),
                                              first_stream.value);
    };
    first_call();
    check(cudaStreamSynchronize(first_stream.value));
    Graph first;
    first.record(first_stream.value, first_call);
    first.instantiate();
    {
      Context inner(contexts.second);
      Stream second_stream;
      Buffer<std::complex<float>> second_input(14), second_output(14);
      const auto second_in = curf_test::matrix(second_input, 2, 7, 7, 1);
      const auto second_out = curf_test::matrix(second_output, 2, 7, 7, 1);
      for (int i = 0; i < 14; ++i) second_input[i] = {2, -0.25};
      const auto second_call = [&] {
        curf::signal::sar_range_compress<float>(second_in.dl_tensor(),
                                                second_out.dl_tensor(),
                                                second_stream.value);
      };
      second_call();
      check(cudaStreamSynchronize(second_stream.value));
      Graph second;
      second.record(second_stream.value, second_call);
      second.instantiate();
      grow_cache(second_stream.value);
      second.launch(second_stream.value);
      check(cudaStreamSynchronize(second_stream.value));
      require(std::abs(second_output[3] - std::complex<float>(2, -0.25)) < 1e-6F,
              "Captured FFT reused another context's resource state");
    }
    first.launch(first_stream.value);
    check(cudaStreamSynchronize(first_stream.value));
    require(std::abs(first_output[3] - std::complex<float>(1, 0.125)) < 1e-6F,
            "Another context's eager/captured work invalidated an idle FFT graph");
  }

}  // namespace

int main(int argc, char** argv) {
  try {
    const bool quick = argc > 1 && std::string_view(argv[1]) == "--memory-tools";
    const bool ordering_only = argc > 1 && std::string_view(argv[1]) == "--ordering-only";
    const bool skip_ordering = argc > 2 && std::string_view(argv[2]) == "--skip-ordering";
    if (ordering_only) {
      Stream stream;
      pending_retirement(stream.value);
      return 0;
    }
    static const Contexts contexts;
    independent_contexts(contexts);
    Stream stream;
    pure_clones(stream.value);
    // Complete the ordering proof before clone-only owners hand cleanup to the worker.
    if (!skip_ordering) pending_retirement(stream.value);
    owner_clones(stream.value);
    admission(stream.value);
    std::cout << "capture normalization float\n";
    normalization<float>(stream.value);
    std::cout << "capture normalization double\n";
    normalization<double>(stream.value);
    for (const Backend backend : {Backend::direct_fp64,
                                  Backend::direct_mixed,
                                  Backend::direct_fp64_phase_lut,
                                  Backend::direct_mixed_phase_lut,
                                  Backend::direct_fp32,
                                  Backend::direct_fp32_phase_lut,
                                  Backend::direct_compensated_phase_lut,
                                  Backend::block_taylor_fast}) {
      if (quick && backend != Backend::direct_fp64 && backend != Backend::direct_fp32 &&
          backend != Backend::block_taylor_fast)
        continue;
      formation<float, float>(backend,
                              false,
                              backend == Backend::direct_fp64 && !quick,
                              stream.value);
      formation<float, double>(backend, false, false, stream.value);
      formation<double, double>(backend, false, false, stream.value);
      formation<float, float>(backend, true, false, stream.value);
      formation<float, double>(backend, true, false, stream.value);
      formation<double, double>(backend, true, false, stream.value);
      for (bool points : {false, true}) {
        accumulation<float, float>(backend, points, stream.value);
        accumulation<float, double>(backend, points, stream.value);
        accumulation<double, double>(backend, points, stream.value);
      }
    }
    for (const auto backend : {Backend::direct_fp64, Backend::block_taylor_two_leg_fp64}) {
      for (const bool points : {false, true}) {
        if (points && backend != Backend::direct_fp64) continue;
        formation<float, double>(backend, points, !quick && !points, stream.value, true);
        accumulation<float, double>(backend, points, stream.value, -1.75, true);
        if (!quick) {
          formation<double, double>(backend, points, false, stream.value, true);
          accumulation<double, double>(backend, points, stream.value, -1.75, true);
        }
      }
    }
    formation<float, double, 18>(Backend::direct_fp64, false, false, stream.value, true);
    formation<float, double, 16>(Backend::direct_fp64, false, false, stream.value, true);
    formation<float, double>(Backend::block_taylor_fast,
                             false,
                             false,
                             stream.value,
                             false,
                             CURF_MIDPOINT_HEIGHT_VARIABLE,
                             true);
    for (const auto height : {CURF_MIDPOINT_HEIGHT_FIXED, CURF_MIDPOINT_HEIGHT_ZERO}) {
      formation<float, double>(Backend::direct_fp64, false, false, stream.value, false, height);
      accumulation<float, double>(Backend::direct_fp64, true, stream.value, -2, false, height);
    }
    accumulation<float, double>(Backend::direct_fp64, false, stream.value, -1.75);
    accumulation<float, double>(Backend::block_taylor_fast, true, stream.value, -1.75);
    return 0;
  } catch (const curf::Error& error) {
    std::cerr << error.diagnostic().operation << ": " << error.what() << " native "
              << error.diagnostic().native_code << '\n';
    return 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
