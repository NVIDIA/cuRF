// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Billingsley windblown internal clutter motion.
 *
 * Spectrum P(v) = r/(r+1) delta(v) + 1/(r+1) (beta/2) exp(-beta |v|), v the Doppler
 * velocity in m/s. Sources and units: docs/explanation/simulation/physics/land-clutter.md.
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/simulation/land/reflectivity.hpp>
#include <type_traits>

namespace curf::land_clutter {

  /** 1 international mile per hour in m/s, exactly (NIST SP 811, Appendix B). */
  inline constexpr double kMetersPerSecondPerMph = 0.44704;

  /** Wind span of the Billingsley beta table: 1 to 60 mph. */
  inline constexpr double kMinimumWindMph = 1.0;
  inline constexpr double kMaximumWindMph = 60.0;

  /** A region's internal motion: m(t) = dc_amplitude + ac_amplitude g(t). */
  struct InternalMotion {
    std::int32_t enabled;   // 0: wind off, m = 1
    double dc_to_ac_ratio;  // r
    double beta_s_per_m;    // exponential shape parameter, (m/s)^-1
    double dc_amplitude;    // sqrt(r / (1 + r))
    double ac_amplitude;    // sqrt(1 / (1 + r))
  };

  static_assert(std::is_trivially_copyable_v<InternalMotion>);

  /** Billingsley DC/AC ratio r = 489.8 w^-1.55 f^-1.21, w in mph, f in GHz. */
  double billingsley_dc_to_ac_ratio(double wind_mph, double carrier_ghz) noexcept;

  /** Billingsley shape parameter, 1/beta = 0.1048 (log10 w + 0.4147), w in mph. */
  double billingsley_beta(double wind_mph) noexcept;

  /**
   * Internal motion for a wind (m/s) and carrier (Hz). Wind 0 turns motion off at any
   * carrier; otherwise the wind must lie in [1, 60] mph (invalid_argument) and the
   * carrier in [30 MHz, 12 GHz] (not_supported).
   */
  Status billingsley_internal_motion(double wind_mps,
                                     double carrier_hz,
                                     InternalMotion& motion) noexcept;

  /**
   * Doppler velocity (m/s) of the AC spectrum for a uniform u in (0, 1): the inverse
   * CDF of the Laplace law (beta/2) exp(-beta |v|).
   *
   * Preconditions: u comes from curf::rng::open_uniform_from_word (curf/core/rng.hpp),
   * which lies in [2^-24, 1 - 2^-24], so |v| <= ln(2^23) / beta stays finite; u = 0 or
   * u = 1 would give an infinite velocity. Call it only when InternalMotion::enabled is
   * set. As a guard, a beta that is not positive (wind off, or NaN) returns 0.
   */
  CURF_LAND_CLUTTER_HD inline double billingsley_ac_velocity(double beta_s_per_m,
                                                             double u) noexcept {
    if (!(beta_s_per_m > 0.0)) return 0.0;
    return u < 0.5 ? ::log(2.0 * u) / beta_s_per_m : -::log(2.0 * (1.0 - u)) / beta_s_per_m;
  }

}  // namespace curf::land_clutter
