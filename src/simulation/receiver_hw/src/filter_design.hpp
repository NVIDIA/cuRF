// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief FP64 host design of the receiver filter: analog prototype, sampled response and kernel.
 *
 * The analog low-pass prototypes follow scipy.signal with analog=True:
 * butter(order, 2 pi cutoff), cheby1(order, ripple_db, 2 pi cutoff) and
 * bessel(order, 2 pi cutoff, norm='mag'). All three are all-pole, so
 * H_a(s) / H_a(0) = prod_k 1 / (1 - s / p_k). The complex-baseband response
 *
 *   H(f) = H_a(j 2 pi f) / H_a(0) * exp(+j 2 pi f tau0),  tau0 = -sum_k 1 / p_k
 *
 * (the analog group delay at DC, a1/a0 - b1/b0, when delay compensation is on;
 * zero otherwise) is sampled on an odd grid of M frequencies f_k = k fs / M,
 * |k| <= (M - 1) / 2, symmetric about zero, so IDFT_M(H) is real: the same
 * filter on I and Q. M is at least twice the analog response's settling span
 * (envelope below 1e-9 of its peak, plus the delay advance), and the kernel's
 * lag window [-lead, M - lead) is centered on that span.
 *
 * H jumps at +-fs/2, so no finite kernel equals it. The applied kernel g is
 * IDFT_M(H) with a Tukey taper over the outer 25 % on each side (which holds
 * only the band-edge tail), renormalized to unit DC gain. Its response matches
 * H to about 1e-5 up to 0.48 fs; the last ~2 % of the band next to Nyquist is
 * not exact. Its white-noise power gain is sum_n g_n^2.
 */
#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <vector>

namespace curf::receiver_hw {
  enum class FilterFamily : std::uint8_t { butterworth, chebyshev1, bessel };

  struct FilterSpec {
    FilterFamily family = FilterFamily::butterworth;
    int order = 5;
    double cutoff_hz = 0;  // 0 < cutoff < fs / 2
    double ripple_db = 0;  // chebyshev1 only
    bool compensate_delay = true;
  };

  // Kernel grid exponents: 2^10 + 1 <= M <= 2^18 + 1.
  inline constexpr int kMinimumGridExponent = 10;
  inline constexpr int kMaximumGridExponent = 18;

  struct FilterDesign {
    double sample_rate_hz = 0;
    double tau0_s = 0;         // the advance applied (zero without compensation)
    double group_delay_s = 0;  // the analog group delay at DC, a1/a0
    std::size_t grid = 0;      // M, odd
    std::int64_t lead = 0;     // the kernel covers lags [-lead, grid - lead)
    // The longest convolution transform: FFT length L = 4 (M - 1) and input
    // samples per segment P = L - M + 1, so one segment's linear convolution
    // fills L exactly. Rows of at most M - 1 samples use L / 2 (one segment).
    std::size_t fft_length = 0, segment = 0;
    // sum_n g_n^2 of the applied kernel: the white-noise power gain.
    double power_gain = 0;
    // H(f_k) for k = 0 .. M - 1 in DFT order (k > (M - 1) / 2 is k - M).
    std::vector<std::complex<double>> response;
    // The applied (tapered) kernel g[d] for d = -lead .. grid - lead - 1.
    std::vector<double> kernel;
  };

  // DFT_L of the kernel placed at index d + lead, zero-padded to `length` and
  // divided by it (the inverse FFT on the device is unnormalized).
  std::vector<std::complex<double>> convolution_table(const FilterDesign&, std::size_t length);

  // Analog prototype poles, rad/s, scaled to the cutoff. Fails for an invalid
  // family, order, cutoff or ripple.
  Status analog_poles(const FilterSpec& spec, std::vector<std::complex<double>>& out) noexcept;

  // H_a(j omega) / H_a(0) of an all-pole prototype.
  std::complex<double> analog_response(const std::vector<std::complex<double>>& poles,
                                       double omega) noexcept;

  // Design the filter for a sample rate. Fails for a cutoff outside
  // (0, fs / 2) or a response longer than the largest grid.
  Status design_filter(const FilterSpec& spec, double fs, FilterDesign& out) noexcept;
}  // namespace curf::receiver_hw
