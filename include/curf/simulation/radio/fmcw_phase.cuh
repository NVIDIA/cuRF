// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Host/device local FMCW modulation frequency and phase laws.
 *
 * Inline arithmetic on validated WaveformForm::Fmcw ramp laws (see
 * fmcw_timeline.hpp). The RF carrier is not included: dechirp adds fc*tau plus
 * LO modulation phase minus delayed source modulation phase. fma residuals
 * keep fractional cycles exact in large products.
 */
#pragma once
#include <cmath>
#include <curf/coordinates/math.hpp>
#include <curf/simulation/radio/fmcw_timeline.hpp>

#if defined(__CUDACC__)
#define CURF_FMCW_HD __host__ __device__
#else
#define CURF_FMCW_HD
#endif

namespace curf::radio {

  /** Fraction of slope*t^2/2 in cycles. The residual of the first product is
   * carried through the second multiplication; reducing slope*t first would
   * drop integer cycles that become fractional at a noninteger t.
   */
  CURF_FMCW_HD inline double fmcw_quadratic_fraction(double slope, double t) {
    const double first = (0.5 * slope) * t;
    const double first_low = fma(0.5 * slope, t, -first);
    const double high = first * t;
    const double low = fma(first, t, -high) + first_low * t;
    return fraction(fraction(high) + fraction(low));
  }

  /** Instantaneous baseband frequency in Hz at local time_s (no support gate). */
  CURF_FMCW_HD inline double fmcw_modulation_frequency_hz(const WaveformForm::Fmcw& modulation,
                                                          double time_s) {
    // The bridge starts after the last authored up sample; both branches give
    // the same frequency at bridge_start_s.
    if (modulation.final_up_bridge && time_s > modulation.bridge_start_s)
      return modulation.initial_frequency_hz +
             modulation.slope_hz_per_s * modulation.bridge_start_s +
             modulation.bridge_slope_hz_per_s * (time_s - modulation.bridge_start_s);
    return modulation.initial_frequency_hz + modulation.slope_hz_per_s * time_s;
  }

  /** Modulation phase at local time_s, in cycles reduced modulo one (not
   * radians). The bridge integrates from its own start, so phase and frequency
   * stay continuous. Callers check support and causality.
   */
  CURF_FMCW_HD inline double fmcw_modulation_phase_fraction(const WaveformForm::Fmcw& modulation,
                                                            double time_s) {
    if (modulation.final_up_bridge && time_s > modulation.bridge_start_s) {
      const double bridge_start_s = modulation.bridge_start_s;
      const double since_bridge_s = time_s - bridge_start_s;
      const double at_bridge = reduced_product(modulation.initial_frequency_hz, bridge_start_s) +
                               fmcw_quadratic_fraction(modulation.slope_hz_per_s, bridge_start_s);
      const double bridge_frequency_hz =
          modulation.initial_frequency_hz + modulation.slope_hz_per_s * bridge_start_s;
      return fraction(modulation.anchor_fraction + at_bridge +
                      reduced_product(bridge_frequency_hz, since_bridge_s) +
                      fmcw_quadratic_fraction(modulation.bridge_slope_hz_per_s, since_bridge_s));
    }
    return fraction(modulation.anchor_fraction +
                    reduced_product(modulation.initial_frequency_hz, time_s) +
                    fmcw_quadratic_fraction(modulation.slope_hz_per_s, time_s));
  }
}  // namespace curf::radio
#undef CURF_FMCW_HD
