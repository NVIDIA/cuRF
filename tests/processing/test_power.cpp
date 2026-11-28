// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

#include "curf/signal/conditioning.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using namespace curf_test;  // NOLINT(build/namespaces)
  static_assert(requires(const curf::TensorInput& input, const curf::TensorOutput& output) {
    curf::signal::power<float>(input, output, 0);
    curf::signal::power<float>(input, output, {});
  });

  template <typename T>
  void reductions(int rank, int selection) {
    Stream stream;
    constexpr int values = 24;
    Buffer<std::complex<T>> input(values + 2);
    Buffer<T> output(values + 2);
    std::vector<std::int64_t> shape(rank, 1), strides(rank, 1);
    const std::array<int, 3> axes{0, rank / 2, rank - 1};
    shape[axes[0]] = 2;
    shape[axes[1]] = 3;
    shape[axes[2]] = 4;
    strides[axes[0]] = 1;
    strides[axes[1]] = 2;
    strides[axes[2]] = 6;
    std::vector<std::int32_t> selected;
    for (int j = 0; j < 3; ++j)
      if ((selection >> j) & 1) selected.push_back(axes[j] - rank);
    if (selection == 8) {
      selected.clear();
      for (int axis = 0; axis < rank; ++axis) selected.push_back(axis);
    }
    const auto in = curf::make_tensor_descriptor(input.data,
                                                 shape,
                                                 strides,
                                                 DLDevice{kDLCUDAManaged, 0},
                                                 sizeof(std::complex<T>));
    const auto requirements = curf::signal::power_requirements<T>(in.dl_tensor(), selected);
    std::vector<std::int64_t> expected_shape;
    for (int axis = 0; axis < rank; ++axis) {
      bool reduced = selection == 8;
      for (int j = 0; j < 3; ++j) reduced |= axis == axes[j] && ((selection >> j) & 1);
      if (!reduced) expected_shape.push_back(shape[axis]);
    }
    require(requirements.shape == expected_shape,
            "Power requirements did not remove selected axes");
    const auto out = curf::make_tensor_descriptor(output.data,
                                                  requirements.shape,
                                                  DLDevice{kDLCUDAManaged, 0},
                                                  sizeof(T));
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    curf::signal::power<T>(in.dl_tensor(), out.dl_tensor(), std::span(selected), stream.value);
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    // Exercise a larger eager reduction while the captured reduction remains live.
    {
      Buffer<std::complex<T>> extra(513);
      Buffer<T> extra_output(1);
      std::fill_n(extra.data, 513, std::complex<T>{3, 4});
      const auto source = vector_view(extra, 513);
      const auto scalar = curf::make_tensor_descriptor(extra_output.data,
                                                       std::array<std::int64_t, 0>{},
                                                       DLDevice{kDLCUDAManaged, 0});
      const std::array<std::int32_t, 1> all{0};
      curf::signal::power<T>(source.dl_tensor(), scalar.dl_tensor(), std::span(all), stream.value);
      check(cudaStreamSynchronize(stream.value));
      require(extra_output[0] == T{513 * 25}, "Scalar power reduction differs");
    }
    const int output_count = requirements.storage_bytes / sizeof(T);
    for (int iteration = 1; iteration <= 3; ++iteration) {
      for (int j = 0; j < values; ++j)
        input[j + 1] = {static_cast<T>(iteration + .125 * j), static_cast<T>(-.25 + .0625 * j)};
      output[0] = output[output_count + 1] = 99;
      check(cudaGraphLaunch(executable, stream.value));
      check(cudaStreamSynchronize(stream.value));
      std::vector<L> expected(output_count);
      for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 3; ++b)
          for (int c = 0; c < 4; ++c) {
            const std::array<int, 3> coordinate{a, b, c}, extent{2, 3, 4};
            int destination = 0;
            if (selection != 8)
              for (int j = 0; j < 3; ++j)
                if (!((selection >> j) & 1)) destination = destination * extent[j] + coordinate[j];
            const Z sample = wide(input[1 + a + b * 2 + c * 6]);
            expected[destination] += sample.real() * sample.real() + sample.imag() * sample.imag();
          }
      const L budget = std::is_same_v<T, float> ? 3e-6L : 3e-14L;
      for (int j = 0; j < output_count; ++j)
        require(std::abs(static_cast<L>(output[j + 1]) - expected[j]) < budget * (1 + expected[j]),
                "Power values/reduction/scale mismatch");
      require(output[0] == 99 && output[output_count + 1] == 99, "Power output guard changed");
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
  }

  template <typename T>
  void compact_leading_axis(bool strided = false) {
    Stream stream;
    constexpr std::int64_t rows = 17, columns = 29, pixels = rows * columns;
    const DLDevice device{kDLCUDAManaged, 0};
    const std::int32_t axis = 0;
    for (std::int64_t channels : {1, 3, 4, 12, 37, 8192}) {
      if (strided && channels != 37) continue;
      const std::int64_t plane = pixels + (strided ? 3 : 0);
      Buffer<std::complex<T>> input(channels * plane + 1);
      Buffer<T> output(pixels);
      for (std::int64_t i = 0; i < channels * plane + 1; ++i)
        input[i] = {static_cast<T>((i % 23) - 11) / 8, static_cast<T>(i % 17) / 16};
      input[1] = {std::numeric_limits<T>::quiet_NaN(), T{1}};
      input[2] = {std::numeric_limits<T>::infinity(), T{1}};
      input[3] = {std::numeric_limits<T>::infinity(), std::numeric_limits<T>::quiet_NaN()};
      const auto in = curf::make_tensor_descriptor(input.data,
                                                   std::array{channels, rows, columns},
                                                   std::array{plane, columns, std::int64_t{1}},
                                                   device,
                                                   sizeof(std::complex<T>));
      const auto out = curf::make_tensor_descriptor(output.data, std::array{rows, columns}, device);
      cudaGraph_t graph{};
      cudaGraphExec_t executable{};
      check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
      require(curf_power(&in.dl_tensor(), &out.dl_tensor(), &axis, 1, stream.value, nullptr) ==
                  CURF_SUCCESS,
              "Compact power rejected");
      check(cudaStreamEndCapture(stream.value, &graph));
      check(cudaGraphInstantiate(&executable, graph, 0));
      check(cudaGraphLaunch(executable, stream.value));
      check(cudaStreamSynchronize(stream.value));
      require(std::isnan(output[0]) && std::isinf(output[1]) && std::isnan(output[2]),
              "Leading-axis power changed nonfinite values");
      for (std::int64_t pixel = 3; pixel < pixels; ++pixel) {
        T expected = 0;
        for (std::int64_t channel = 0; channel < channels; ++channel)
          expected += std::norm(input[1 + channel * plane + pixel]);
        require(output[pixel] == expected, "Compact leading-axis power differs");
      }
      check(cudaGraphExecDestroy(executable));
      check(cudaGraphDestroy(graph));
    }
  }

  void alias_and_nonfinite() {
    Stream stream;
    Buffer<std::complex<float>> input(1);
    Buffer<float> output(1);
    const auto in = vector_view(input, 1), out = vector_view(output, 1);
    auto alias = in.dl_tensor();
    alias.dtype = {kDLFloat, 32, 1};
    require(curf_power(&in.dl_tensor(), &alias, nullptr, 0, stream.value, nullptr) ==
                CURF_ERROR_INVALID_ARGUMENT,
            "Power admitted overlapping complex/real storage");
    input[0] = {std::numeric_limits<float>::quiet_NaN(), 1};
    curf::signal::power<float>(in.dl_tensor(), out.dl_tensor(), stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(std::isnan(output[0]), "Power silently repaired a nonfinite sample");
  }

  void failures_and_empty() {
    std::int64_t shape[2]{0, 3}, sizes[2]{99, 99};
    DLTensor input{nullptr, {kDLCUDA, 0}, 2, {kDLComplex, 64, 1}, shape, nullptr, 0};
    curf_tensor_requirements result{};
    const std::int32_t duplicate[2]{1, -1};
    require(curf_power_requirements(&input, duplicate, 2, &result, sizes, 2, nullptr) ==
                    CURF_ERROR_INVALID_ARGUMENT &&
                sizes[0] == 99,
            "Duplicate power axes were admitted");
    Stream stream;
    Buffer<float> output(3);
    const auto out = vector_view(output, 3);
    const std::int32_t axis = 0;
    require(curf_power(&input, &out.dl_tensor(), &axis, 1, stream.value, nullptr) == CURF_SUCCESS,
            "Empty power reduction failed");
    check(cudaStreamSynchronize(stream.value));
    for (int j = 0; j < 3; ++j) require(output[j] == 0, "Empty sum did not produce zero");
  }
}  // namespace

int main() {
  try {
    failures_and_empty();
    alias_and_nonfinite();
    compact_leading_axis<float>();
    compact_leading_axis<double>();
    compact_leading_axis<float>(true);
    compact_leading_axis<double>(true);
    for (int rank : {3, 17})
      for (int axes = 0; axes <= 8; ++axes) {
        reductions<float>(rank, axes);
        reductions<double>(rank, axes);
      }
    std::puts("Independent arbitrary-rank power/reduction/scalar/replay checks passed");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
