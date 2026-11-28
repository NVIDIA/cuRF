// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/simulation/radio/receive_control.hpp>
namespace curf::receiver_hw {
  namespace {
    struct StcGain {
      double half_c = 0, inverse_range = 0, half_exponent = 0, floor_amplitude = 0;
    };

    // The device caches the kernel reads.
    struct WindowTimes {
      const std::int32_t* nominal_row = nullptr;  // [W]; -1 for a receive-only window
      const double* receive_s = nullptr;          // [W]
      const double* transmit_s = nullptr;         // [T]
    };

    // One thread per complex sample.
    __global__ void stc_kernel(const c64* input,
                               c64* output,
                               std::size_t samples,
                               std::size_t windows,
                               std::size_t channels,
                               double axis0,
                               double axis_step,
                               WindowTimes times,
                               StcGain gain) {
      const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= samples * windows * channels) return;
      const std::size_t sample = i % samples, window = (i / samples) % windows;
      const std::int32_t row = times.nominal_row[window];
      double amplitude = 1;  // a receive-only window had no transmission to trigger the STC
      if (row >= 0) {
        const double since_tx = __dadd_rn(__dsub_rn(times.receive_s[window], times.transmit_s[row]),
                                          radio::receive_sample_time(axis0, axis_step, sample));
        const double range = __dmul_rn(gain.half_c, since_tx);
        amplitude = gain.floor_amplitude;
        if (range > 0) {
          const double ratio = __dmul_rn(range, gain.inverse_range);
          amplitude = fmax(fmin(1.0, pow(ratio, gain.half_exponent)), gain.floor_amplitude);
        }
      }
      const float scale = static_cast<float>(amplitude);
      const c64 value = input[i];
      output[i] = {value.real() * scale, value.imag() * scale};
    }
  }  // namespace
}  // namespace curf::receiver_hw
