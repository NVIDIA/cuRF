// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Continuous Fourier transforms of the pulsed waveforms.
 *
 * W(nu) = integral of s(t) exp(-i 2 pi nu t) dt, with nu in baseband Hz and t
 * in transmit-local seconds, so results carry units of seconds (ideal FD
 * returns a dimensionless 1). Rectangular, chip and stepped-FM pulses use
 * closed-form sinc integrals; LFM uses Gauss-Legendre panels.
 */
#pragma once

namespace curf::scene::detail {
  // sin(x) / x with its limit 1 at x = 0.
  __device__ inline double integral_sinc(double x) { return x == 0 ? 1 : sin(x) / x; }

  // W(nu) for one baseband frequency of an exact form. `panels` is the LFM
  // quadrature panel count, already bounded by the caller. Gaussian and
  // sampled forms are not handled here.
  __device__ inline c128 continuous_spectrum(const WaveformForm& form,
                                             double nu,
                                             std::int64_t panels) {
    if (form.family == WaveformFamily::ideal_fd) return {1, 0};
    if (form.family == WaveformFamily::rectangular) {
      const double duration = form.rectangular.duration_s;
      return duration * integral_sinc(kPi * nu * duration) *
             phase_value(-nu * (form.sample_origin_s + duration / 2));
    }
    if (form.family == WaveformFamily::phase_code) {
      // Sum of chip values times each chip's rectangular transform.
      const WaveformForm::PhaseCode& code = form.phase_code;
      c128 sum{0, 0};
      for (std::int32_t j = 0; j < code.count; ++j) {
        const double center =
            form.sample_origin_s + (static_cast<double>(j) + 0.5) * code.chip_duration_s;
        sum += code.chips[j] * phase_value(-nu * center);
      }
      return sum * (code.chip_duration_s * integral_sinc(kPi * nu * code.chip_duration_s));
    }
    if (form.family == WaveformFamily::stepped_fm) {
      // Step j restarts its phase at a = edges[j]: exp(i 2 pi f_j (t - a)).
      // Its transform is width sinc(pi (f_j - nu) width)
      // exp(i 2 pi (-nu a + (f_j - nu) width / 2)). Compensated (Kahan) sums
      // limit cancellation near spectral nulls.
      const WaveformForm::SteppedFm& stepped = form.stepped_fm;
      double sum_real = 0, sum_imag = 0, carry_real = 0, carry_imag = 0;
      for (std::int64_t j = 0; j < stepped.step_count; ++j) {
        const double width = stepped.edges_s[j + 1] - stepped.edges_s[j];
        const double offset = stepped.frequencies_hz[j] - nu;
        const double cycles =
            -reduced_product(nu, stepped.edges_s[j]) + reduced_product(offset, width / 2);
        const c128 term = width * integral_sinc(kPi * offset * width) * phase_value(cycles);
        compensated(term.real(), sum_real, carry_real);
        compensated(term.imag(), sum_imag, carry_imag);
      }
      return {sum_real, sum_imag};
    }
    // LFM: 16-point Gauss-Legendre on each panel (positive nodes and weights;
    // both signs are used). The caller sizes panels so the phase varies by at
    // most 1/8 cycle across each one.
    constexpr double nodes[]{0.0950125098376374402,
                             0.281603550779258913,
                             0.458016777657227386,
                             0.617876244402643748,
                             0.755404408355003034,
                             0.865631202387831744,
                             0.944575023073232576,
                             0.989400934991649933};
    constexpr double weights[]{0.189450610455068496,
                               0.182603415044923589,
                               0.169156519395002538,
                               0.149595988816576732,
                               0.124628971255533872,
                               0.0951585116824927848,
                               0.0622535239386478929,
                               0.0271524594117540949};
    const double width = (form.support_end_s - form.sample_origin_s) / static_cast<double>(panels);
    const double slope = form.lfm.slope_hz_per_s;
    // Integrand phase P(t) = 0.5 slope t^2 + (-B/2 - nu) t cycles, with
    // signed bandwidth B and slope.
    const double linear = -0.5 * form.lfm.bandwidth_hz - nu;
    double sum_real = 0, sum_imag = 0, carry_real = 0, carry_imag = 0;
    for (std::int64_t panel = 0; panel < panels; ++panel) {
      const double center = form.sample_origin_s + (static_cast<double>(panel) + 0.5) * width;
      // Expand about the panel center:
      // P(center + u) = P(center) + P'(center) u + 0.5 slope u^2.
      const double center_cycles =
          reduced_product(0.5 * slope * center, center) + reduced_product(linear, center);
      const double derivative = slope * center + linear;
      for (int j = 0; j < 8; ++j)
        for (int sign = -1; sign <= 1; sign += 2) {
          const double u = sign * nodes[j] * (width / 2);
          const c128 term = (width / 2 * weights[j]) *
                            phase_value(center_cycles + derivative * u + 0.5 * slope * u * u);
          compensated(term.real(), sum_real, carry_real);
          compensated(term.imag(), sum_imag, carry_imag);
        }
    }
    return {sum_real, sum_imag};
  }
}  // namespace curf::scene::detail
