// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <limits>
#include <vector>

#include "curf/signal/conditioning.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using namespace curf_test;  // NOLINT(build/namespaces)
  template <typename V>
  Z widen(V value) {
    if constexpr (std::is_floating_point_v<V>)
      return {static_cast<L>(value), 0};
    else
      return wide(value);
  }

  template <typename T, bool Complex>
  void numerical(int rank, int selected, curf::signal::ClutterMethod method, bool supplied) {
    using namespace curf::signal;
    using Value = std::conditional_t<Complex, std::complex<T>, T>;
    constexpr int count = 60;
    Stream stream;
    Buffer<Value> input(count + 2), output(count + 2);
    Buffer<T> weights(5);
    Buffer<std::uint32_t> flags(1);
    const std::array<int, 3> active{0, rank / 2, rank - 1};
    const std::array<std::int64_t, 3> extent{3, 4, 5}, step{1, 3, 12};
    const int axis = active[selected];
    const int samples = extent[selected];
    const int loss = method == ClutterMethod::single_delay   ? 1
                     : method == ClutterMethod::double_delay ? 2
                                                             : 0;
    std::vector<std::int64_t> shape(rank, 1), strides(rank, 1);
    for (int j = 0; j < 3; ++j) {
      shape[active[j]] = extent[j];
      strides[active[j]] = step[j];
    }
    const auto in = curf::make_tensor_descriptor(input.data,
                                                 shape,
                                                 strides,
                                                 DLDevice{kDLCUDAManaged, 0},
                                                 sizeof(Value));
    const auto taps = vector_view(weights, samples);
    const curf::TensorInput coefficients(taps.dl_tensor());
    const auto requirements = suppress_clutter_requirements<T>(in.dl_tensor(),
                                                               supplied ? &coefficients : nullptr,
                                                               axis - rank,
                                                               method);
    auto expected_shape = shape;
    expected_shape[axis] -= loss;
    require(requirements.output.shape == expected_shape,
            "Clutter requirements chirp loss mismatch");
    const bool weighted = supplied && method == ClutterMethod::mean_subtraction;
    require(requirements.validation_status.has_value() == weighted &&
                (!weighted || (requirements.validation_status->shape.empty() &&
                               requirements.validation_status->storage_bytes == 4)),
            "Clutter query did not describe the agreed scalar status");
    const int output_count = requirements.output.storage_bytes / sizeof(Value);
    const auto out = curf::make_tensor_descriptor(output.data,
                                                  expected_shape,
                                                  DLDevice{kDLCUDAManaged, 0},
                                                  sizeof(Value));
    const auto scalar = curf::make_tensor_descriptor(flags.data,
                                                     std::array<std::int64_t, 0>{},
                                                     DLDevice{kDLCUDAManaged, 0});
    const curf::TensorOutput status(scalar.dl_tensor());
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    suppress_clutter<T>(in.dl_tensor(),
                        supplied ? &coefficients : nullptr,
                        out.dl_tensor(),
                        &status,
                        axis - rank,
                        method,
                        stream.value);
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    auto filtered_extent = extent;
    filtered_extent[selected] -= loss;
    for (int iteration = 1; iteration <= 3; ++iteration) {
      for (int j = 0; j < count; ++j) {
        const T real = static_cast<T>(1 + .25 * iteration + .00390625 * j * j);
        if constexpr (Complex)
          input[j + 1] = {real, static_cast<T>(.125 - .0625 * (j % 7))};
        else
          input[j + 1] = real;
      }
      for (int j = 0; j < samples; ++j)
        weights[j] = method == ClutterMethod::mean_subtraction
                         ? static_cast<T>(.25 * iteration + .125 * j)
                         : std::numeric_limits<T>::quiet_NaN();
      flags[0] = UINT32_MAX;
      output[0] = output[output_count + 1] = Value{99};
      check(cudaGraphLaunch(executable, stream.value));
      check(cudaStreamSynchronize(stream.value));
      require(flags[0] == 0, "Clutter did not refresh scalar status");
      for (int j = 0; j < output_count; ++j) {
        int index = j;
        std::array<int, 3> coordinate{};
        for (int k = 2; k >= 0; --k) {
          coordinate[k] = index % filtered_extent[k];
          index /= filtered_extent[k];
        }
        const auto sample_value = [&](int n) {
          auto point = coordinate;
          point[selected] = n;
          return widen(input[1 + point[0] + point[1] * 3 + point[2] * 12]);
        };
        const int n = coordinate[selected];
        Z expected = sample_value(n);
        if (method == ClutterMethod::single_delay)
          expected = sample_value(n + 1) - expected;
        else if (method == ClutterMethod::double_delay)
          expected = expected - 2.L * sample_value(n + 1) + sample_value(n + 2);
        else if (method == ClutterMethod::double_delay_preserve_length) {
          if (n == 0)
            expected = sample_value(1) - expected;
          else if (n == samples - 1)
            expected -= sample_value(n - 1);
          else
            expected = sample_value(n - 1) - 2.L * expected + sample_value(n + 1);
        } else if (method == ClutterMethod::mean_subtraction) {
          Z numerator{};
          L denominator = 0;
          for (int k = 0; k < samples; ++k) {
            const L weight = supplied ? static_cast<L>(weights[k]) : 1;
            numerator += weight * sample_value(k);
            denominator += weight;
          }
          expected -= numerator / denominator;
        }
        const L budget = std::is_same_v<T, float> ? 3e-6L : 4e-14L;
        require(std::abs(widen(output[j + 1]) - expected) < budget * (1 + std::abs(expected)),
                "Clutter projection/delay/scale differs from independent values");
      }
      require(output[0] == Value{99} && output[output_count + 1] == Value{99},
              "Clutter output guard changed");
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
  }

  void denominator_and_alias() {
    using namespace curf::signal;
    Stream stream;
    Buffer<float> input(3), output(3), weights(3);
    Buffer<std::uint32_t> flags(1);
    const auto in = vector_view(input, 3), out = vector_view(output, 3),
               taps = vector_view(weights, 3), status = vector_view(flags, 1);
    for (int j = 0; j < 3; ++j) input[j] = j + 1;
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    require(curf_suppress_clutter(&in.dl_tensor(),
                                  &taps.dl_tensor(),
                                  &out.dl_tensor(),
                                  &status.dl_tensor(),
                                  0,
                                  CURF_CLUTTER_MEAN_SUBTRACTION,
                                  stream.value,
                                  nullptr) == CURF_SUCCESS,
            "Weighted clutter capture failed");
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    {
      Buffer<float> large_input(513), large_output(513);
      const auto src = vector_view(large_input, 513), dst = vector_view(large_output, 513);
      suppress_clutter<float>(src.dl_tensor(),
                              dst.dl_tensor(),
                              0,
                              ClutterMethod::mean_subtraction,
                              stream.value);
      check(cudaStreamSynchronize(stream.value));
    }
    for (int kind = 0; kind < 3; ++kind) {
      weights[0] = 1;
      weights[1] = -1;
      weights[2] = kind == 0 ? 0 : kind == 1 ? std::numeric_limits<float>::quiet_NaN() : 1;
      flags[0] = UINT32_MAX;
      check(cudaGraphLaunch(executable, stream.value));
      check(cudaStreamSynchronize(stream.value));
      require(flags[0] == (kind == 0   ? CURF_WINDOW_STATUS_ZERO_DENOMINATOR
                           : kind == 1 ? CURF_WINDOW_STATUS_NONFINITE_DENOMINATOR
                                       : 0),
              "Weighted clutter flags mismatch");
      if (kind < 2)
        for (int j = 0; j < 3; ++j)
          require(output[j] == 0, "Invalid denominator did not invalidate all output");
      else
        for (int j = 0; j < 3; ++j)
          require(output[j] == input[j] - 2, "Valid replay retained invalid-output placeholders");
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    require(curf_suppress_clutter(&in.dl_tensor(),
                                  &taps.dl_tensor(),
                                  &out.dl_tensor(),
                                  nullptr,
                                  0,
                                  CURF_CLUTTER_MEAN_SUBTRACTION,
                                  stream.value,
                                  nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Weighted clutter omitted its required scalar status");
    require(curf_suppress_clutter(&in.dl_tensor(),
                                  nullptr,
                                  &in.dl_tensor(),
                                  nullptr,
                                  0,
                                  CURF_CLUTTER_MEAN_SUBTRACTION,
                                  stream.value,
                                  nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Mean subtraction admitted in-place execution");
    suppress_clutter<float>(in.dl_tensor(), in.dl_tensor(), 0, ClutterMethod::none, stream.value);
    check(cudaStreamSynchronize(stream.value));
    for (int j = 0; j < 3; ++j) require(input[j] == j + 1, "NONE exact alias changed samples");
  }
  void empty_and_metadata() {
    Stream stream;
    Buffer<float> weights(3);
    Buffer<std::uint32_t> flags(1);
    std::int64_t shape[2]{0, 3};
    DLTensor empty{nullptr, {kDLCUDA, 0}, 2, {kDLFloat, 32, 1}, shape, nullptr, 0};
    const auto taps = vector_view(weights, 3), status = vector_view(flags, 1);
    for (int j = 0; j < 3; ++j) weights[j] = 0;
    flags[0] = UINT32_MAX;
    require(curf_suppress_clutter(&empty,
                                  &taps.dl_tensor(),
                                  &empty,
                                  &status.dl_tensor(),
                                  -1,
                                  CURF_CLUTTER_MEAN_SUBTRACTION,
                                  stream.value,
                                  nullptr) == CURF_SUCCESS,
            "Empty weighted clutter failed submission");
    check(cudaStreamSynchronize(stream.value));
    require(flags[0] == CURF_WINDOW_STATUS_ZERO_DENOMINATOR,
            "Empty weighted clutter failed to initialize per-call status");
    curf_processing_requirements record{};
    std::int64_t sizes[2]{99, 99};
    require(curf_suppress_clutter_requirements(&empty,
                                               nullptr,
                                               &record,
                                               sizes,
                                               2,
                                               2,
                                               CURF_CLUTTER_SINGLE_DELAY,
                                               nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                sizes[0] == 99,
            "Invalid clutter query axis changed output");
    std::int64_t short_shape[1]{2};
    auto too_short = empty;
    too_short.ndim = 1;
    too_short.shape = short_shape;
    require(curf_suppress_clutter_requirements(&too_short,
                                               nullptr,
                                               &record,
                                               sizes,
                                               2,
                                               0,
                                               CURF_CLUTTER_DOUBLE_DELAY,
                                               nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Second difference admitted fewer than three samples");
  }
  void preserve_endpoints() {
    Stream stream;
    Buffer<std::complex<float>> input(3), output(3);
    auto run = [&](std::int64_t n, bool alias = false) {
      const auto source = vector_view(input, n);
      const auto dest = vector_view(output, n);
      return curf_suppress_clutter(&source.dl_tensor(),
                                   nullptr,
                                   alias ? &source.dl_tensor() : &dest.dl_tensor(),
                                   nullptr,
                                   0,
                                   CURF_CLUTTER_DOUBLE_DELAY_PRESERVE_LENGTH,
                                   stream.value,
                                   nullptr);
    };
    const auto one = vector_view(input, 1);
    curf_processing_requirements req{};
    require(curf_suppress_clutter_requirements(&one.dl_tensor(),
                                               nullptr,
                                               &req,
                                               nullptr,
                                               0,
                                               0,
                                               CURF_CLUTTER_DOUBLE_DELAY_PRESERVE_LENGTH,
                                               nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                run(1) == CURF_ERROR_INVALID_ARGUMENT &&
                run(2, true) == CURF_ERROR_INVALID_ARGUMENT,
            "Preserving clutter rejects one sample and in-place execution");
    input[0] = {1, -1};
    input[1] = {4, 2};
    require(run(2) == CURF_SUCCESS, "Two-sample preserving clutter submission");
    check(cudaStreamSynchronize(stream.value));
    require(output[0] == std::complex<float>{3, 3} && output[1] == output[0],
            "Both endpoints use the same two-sample difference");
    input[0] = input[2] = {};
    input[1] = {std::numeric_limits<float>::infinity(), 1.f};
    require(run(3) == CURF_SUCCESS, "Nonfinite preserving clutter submission");
    check(cudaStreamSynchronize(stream.value));
    require(std::isinf(output[1].real()) && std::isnan(output[1].imag()),
            "Complex interior preserves nonfinite cross terms");
  }
}  // namespace

int main() {
  try {
    denominator_and_alias();
    empty_and_metadata();
    preserve_endpoints();
    for (int rank : {3, 17})
      for (int axis = 0; axis < 3; ++axis)
        for (auto method : {curf::signal::ClutterMethod::none,
                            curf::signal::ClutterMethod::mean_subtraction,
                            curf::signal::ClutterMethod::single_delay,
                            curf::signal::ClutterMethod::double_delay,
                            curf::signal::ClutterMethod::double_delay_preserve_length})
          for (bool supplied : {false, true}) {
            numerical<float, false>(rank, axis, method, supplied);
            numerical<float, true>(rank, axis, method, supplied);
            numerical<double, false>(rank, axis, method, supplied);
            numerical<double, true>(rank, axis, method, supplied);
          }
    std::puts(
        "Independent arbitrary-rank clutter, scalar status, chirp loss and replay checks passed");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
