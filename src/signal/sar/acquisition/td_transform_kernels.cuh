// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <curf/coordinates/phase.hpp>
#include <curf/signal/data.hpp>

namespace curf::scene::detail {
  struct TdInput {
    const c64* input;
    std::int64_t samples, live;

    __device__ c64 operator()(std::int64_t row, std::int64_t sample) const {
      return row < live ? input[row * samples + sample] : c64{};
    }
  };

  namespace {

    // Map FFT bins to the c64[live, K] frequency history, one thread per
    // [row, signed bin]. fft is c64[batch, F]; row_params is f64[live, 2] with
    // the transmit-relative first-sample time and the SRP path delay, in
    // seconds. The signed bin wraps only for the FFT lookup; its RF frequency
    // is carrier + bin/(F*dt). The acquisition map also multiplies by
    // exp(+i2pi*fRF*tauSRP + i2pi*(Phi(fRF) - Phi(fc))); the reference map omits it.
    __global__ void map_zoh(const c64* fft,
                            const double* row_params,
                            c64* out,
                            std::int64_t fft_length,
                            std::int64_t first_bin,
                            std::int64_t bin_count,
                            std::int64_t live,
                            double sample_interval_s,
                            double fourier_scale_s,
                            double carrier_hz,
                            double first_rf_hz,
                            PhaseClock clock,
                            bool acquisition) {
      const std::size_t count = static_cast<std::size_t>(live) * bin_count;
      const double bin_step_hz = 1 / (static_cast<double>(fft_length) * sample_interval_s);
      for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
           i += std::size_t(blockDim.x) * gridDim.x) {
        const std::size_t row = i / static_cast<std::size_t>(bin_count);
        const std::int64_t signed_bin = first_bin + static_cast<std::int64_t>(i % bin_count);
        const std::int64_t fft_bin = signed_bin < 0 ? signed_bin + fft_length : signed_bin;
        const double frequency_hz = static_cast<double>(signed_bin) * bin_step_hz;

        // sinc(pi*nu*dt) of the ZOH gain; amplitude applies the dt factor.
        const double x = kPi * frequency_hz * sample_interval_s;
        const double sinc = x == 0 ? 1 : sin(x) / x;
        const c64 spectrum = fft[row * static_cast<std::size_t>(fft_length) + fft_bin];

        // reduced_product keeps precision that forming a large RF-times-delay
        // product first would lose.
        double cycles = -reduced_product(frequency_hz, row_params[2 * row]) -
                        0.5 * frequency_hz * sample_interval_s;
        if (acquisition) {
          const double rf_hz = first_rf_hz + static_cast<double>(i % bin_count) * bin_step_hz;
          cycles += reduced_product(rf_hz, row_params[2 * row + 1]);
          cycles += reference_cycles(clock, rf_hz) - reference_cycles(clock, carrier_hz);
        }

        const c128 phase = phase_value(cycles);
        const double amplitude = sample_interval_s * sinc / fourier_scale_s;
        out[i] = {
            static_cast<float>(amplitude * (static_cast<double>(spectrum.real()) * phase.real() -
                                            static_cast<double>(spectrum.imag()) * phase.imag())),
            static_cast<float>(amplitude * (static_cast<double>(spectrum.real()) * phase.imag() +
                                            static_cast<double>(spectrum.imag()) * phase.real()))};
      }
    }

    // Grid size for a 128-thread grid-stride launch. The cap only
    // limits the grid, the stride still covers every item.
    unsigned blocks(std::size_t count) noexcept {
      return static_cast<unsigned>(std::min<std::size_t>(count / 128 + (count % 128 != 0), 65535));
    }
  }  // namespace
}  // namespace curf::scene::detail
