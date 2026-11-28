// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>

#include "curf/signal/phase_mapping.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using curf_test::Buffer;
  using curf_test::check;
  using curf_test::L;
  using curf_test::require;
  using curf_test::Stream;

  /// @brief Independently interpolate rounded input samples over explicit forward/reverse grids.
  template <typename T>
  void transfer(cudaStream_t stream) {
    for (int samples : {2, 7, 8, 63, 64}) {
      Buffer<T> input(2 * samples + 2);
      const auto source = curf::make_tensor_descriptor(input.data,
                                                       std::array<std::int64_t, 1>{samples},
                                                       std::array<std::int64_t, 1>{2},
                                                       DLDevice{kDLCUDAManaged, 0},
                                                       sizeof(T));
      for (int sample = 0; sample < samples; ++sample)
        input[1 + 2 * sample] =
            static_cast<T>(0.1 * sample * sample + 0.2 * std::sin(0.31 * sample));
      for (int mode = 0; mode < 4; ++mode) {
        const int pulses = mode == 0 ? samples : mode == 3 ? 1 : 2 * samples - 1;
        const L first = mode == 2 ? samples - 1 : mode == 3 ? 0.25L : 0;
        const L increment = mode == 0 ? 1 : mode == 2 ? -0.5L : 0.5L;
        Buffer<T> output(3 * pulses + 2);
        for (std::size_t index = 0; index < output.size; ++index) output[index] = T{42};
        const auto target = curf::make_tensor_descriptor(output.data,
                                                         std::array<std::int64_t, 1>{pulses},
                                                         std::array<std::int64_t, 1>{3},
                                                         DLDevice{kDLCUDAManaged, 0},
                                                         sizeof(T));
        // A large common origin must not enter device search or erase the physical increment.
        constexpr double origin = 1e9, step = 0.125;
        curf::signal::map_pga_phase<T>(source.dl_tensor(),
                                       target.dl_tensor(),
                                       origin,
                                       step,
                                       origin + static_cast<double>(first) * step,
                                       static_cast<double>(increment) * step,
                                       stream);
        check(cudaStreamSynchronize(stream));
        for (int pulse = 0; pulse < pulses; ++pulse) {
          const L coordinate = first + pulse * increment;
          const int low = static_cast<int>(std::floor(coordinate));
          const int high = std::min(low + 1, samples - 1);
          const L fraction = coordinate - low;
          const L expected = (1 - fraction) * static_cast<L>(input[1 + 2 * low]) +
                             fraction * static_cast<L>(input[1 + 2 * high]);
          require(std::abs(static_cast<L>(output[1 + 3 * pulse]) - expected) <=
                      8 * std::numeric_limits<T>::epsilon() * std::max<L>(1, std::abs(expected)),
                  "Explicit phase transfer disagreed with independent interpolation");
        }
        for (std::size_t index = 0; index < output.size; ++index)
          require((index >= 1 && (index - 1) % 3 == 0 &&
                   index < static_cast<std::size_t>(1 + 3 * pulses)) ||
                      output[index] == 42,
                  "Phase transfer wrote layout padding");
      }
    }
  }

  /// @brief Refuse invalid support/alias/controls before writes; recording must not execute.
  void rejections(cudaStream_t stream) {
    Buffer<float> input(3), output(5);
    const auto in = curf_test::vector_view(input, 3), out = curf_test::vector_view(output, 5);
    for (int index = 0; index < 5; ++index) output[index] = 42;
    curf_error error = CURF_ERROR_INIT;
    const auto call = [&](double origin, double step, double pulse_origin, double pulse_step) {
      return curf_map_pga_phase(&in.dl_tensor(),
                                &out.dl_tensor(),
                                origin,
                                step,
                                pulse_origin,
                                pulse_step,
                                stream,
                                &error);
    };
    require(call(10, 2, 9, 1) == CURF_ERROR_INVALID_ARGUMENT, "Phase extrapolation below support");
    require(call(10, 2, 10, 2) == CURF_ERROR_INVALID_ARGUMENT, "Phase extrapolation above support");
    require(call(10, 0, 10, 1) == CURF_ERROR_INVALID_ARGUMENT, "Zero source step accepted");
    require(call(10, -2, 10, 1) == CURF_ERROR_INVALID_ARGUMENT, "Descending source step accepted");
    require(call(10, 2, 10, 0) == CURF_ERROR_INVALID_ARGUMENT, "Zero target step accepted");
    require(
        call(10, 2, 10, std::numeric_limits<double>::quiet_NaN()) == CURF_ERROR_INVALID_ARGUMENT,
        "Nonfinite target step accepted");
    require(curf_map_pga_phase(&in.dl_tensor(), &in.dl_tensor(), 10, 2, 10, 2, stream, &error) ==
                CURF_ERROR_INVALID_ARGUMENT,
            "Phase mapping accepted in-place interpolation");
    for (int index = 0; index < 5; ++index)
      require(output[index] == 42, "Phase transfer preflight failure changed output");
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    const auto status = call(10, 2, 10, 1);
    cudaGraph_t graph{};
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphDestroy(graph));
    require(status == CURF_SUCCESS, "Supported phase mapping refused capture");
    for (int index = 0; index < 5; ++index)
      require(output[index] == 42, "Capture executed phase transfer");
  }
}  // namespace

int main() {
  try {
    Stream stream;
    transfer<float>(stream.value);
    transfer<double>(stream.value);
    rejections(stream.value);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
