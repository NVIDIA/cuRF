// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief FFT range compression and block-anchored back-projection for the SAR
 *        image stage.
 *
 * The exact image sums, per pixel x and pulse p,
 *   sum_k c[p,k] exp(+i2pi f_k d_p(x)),  c = a b conj(w) Z exp(-i2pi Phi(f)),
 * with d the bistatic path difference to the SRP over c. Writing
 * f_k = f_c + (k - kc) df, kc = floor(N/2), this is exp(+i2pi f_c d) h_p(d),
 * where h_p(d) = sum_k c[p,k] exp(+i2pi (k - kc) df d) is a baseband range
 * profile. One zero-padded inverse FFT of length F samples h_p at
 * d_n = n/(F df), n in [-F/2, F/2); each pixel interpolates it linearly. The
 * centered spectrum bounds the profile's frequency by floor(N/2)/F cycles per
 * sample, so linear interpolation errs by at most 1 - cos(pi floor(N/2)/F) of
 * sum_k |c[p,k]|.
 *
 * The back-projection uses a block-anchored scheme: a 16x16 pixel block shares one anchor
 * pixel, the threads
 * cooperatively compute each pulse's anchor delay, phase and leg directions, and each pixel
 * expands its range about the anchor.
 * It uses two legs (TX and RX) for bistatic geometry, a third-order expansion, needed at
 * airborne ranges, and native fp64.
 */
#pragma once

#include <curf/coordinates/relationships.hpp>
#include <curf/core/status.hpp>
#include <curf_internal/range_compression_kernels.cuh>
#include <sar/two_leg/image.hpp>

namespace curf::scene::detail::backprojection {
  // Apply the common matched reference and remove the source-clock phase before
  // the exact sum or the FFT profile adds its own geometric phase.
  __device__ inline c128 correct_history_sample(c64 sample,
                                                c64 reference,
                                                PhaseClock clock,
                                                double frequency_hz) {
    const double a = sample.real(), b = sample.imag();
    const double r = reference.real(), s = reference.imag();
    const double real = a * r + b * s, imag = b * r - a * s;
    const c128 correction = phase_value(-reference_cycles(clock, frequency_hz));
    return {real * correction.real() - imag * correction.imag(),
            real * correction.imag() + imag * correction.real()};
  }

  // c[p, k] for this block's rows, zero-padded to the FFT length: the history
  // times its pulse and frequency weights, the conjugate matched reference and
  // the inverse source-clock phase, in fp64 as the exact sum forms them. Rows
  // past pulse_count are zero. Output c128[batch, F].
  struct SimulatorRangeHistory {
    const c64* history;
    const double* pulse_weights;
    const double* frequency_weights;
    const c64* matched;
    PhaseClock clock;
    double first_rf_hz, rf_step_hz;
    int first_pulse, frequency_count;

    __device__ c128 operator()(std::int64_t row, std::int64_t k, std::int64_t) const {
      const std::int64_t pulse = first_pulse + row;
      const c64 sample = history[static_cast<std::size_t>(pulse) * frequency_count + k];
      const double weight = pulse_weights[pulse] * frequency_weights[k];
      const double frequency_hz = first_rf_hz + static_cast<double>(k) * rf_step_hz;
      const c128 value = correct_history_sample(sample, matched[k], clock, frequency_hz);
      return {weight * value.real(), weight * value.imag()};
    }
  };

  struct SimulatorRangeProfiles {
    c64* profiles;
    int length;

    __device__ void operator()(std::int64_t row, std::int64_t bin, c128 value) const {
      profiles[row * length + bin] = {static_cast<float>(value.real()),
                                      static_cast<float>(value.imag())};
    }
  };

}  // namespace curf::scene::detail::backprojection
