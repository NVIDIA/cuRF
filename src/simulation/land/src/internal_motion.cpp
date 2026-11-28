// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Billingsley internal-motion parameters.
 *
 * J. B. Billingsley, "Low-Angle Radar Land Clutter", 2002 [B02], as reproduced in
 * J. J. Strydom, UCT M.Eng. thesis, 2012 [S12], p. 20: eq. (25)-(26) spectrum,
 * eq. (27) 1/beta = 0.1048 [log10 w + 0.4147], eq. (28) r = 489.8 w^-1.55 f0^-1.21,
 * w in mph and f0 in GHz; Table 2 gives the wind span 1-60 mph.
 */
#include <curf/simulation/land/bands.hpp>
#include <curf/simulation/land/internal_motion.hpp>

namespace curf::land_clutter {

  double billingsley_dc_to_ac_ratio(double wind_mph, double carrier_ghz) noexcept {
    return 489.8 * std::pow(wind_mph, -1.55) * std::pow(carrier_ghz, -1.21);
  }

  double billingsley_beta(double wind_mph) noexcept {
    return 1.0 / (0.1048 * (std::log10(wind_mph) + 0.4147));
  }

  Status billingsley_internal_motion(double wind_mps,
                                     double carrier_hz,
                                     InternalMotion& motion) noexcept {
    if (wind_mps == 0.0) {
      motion = InternalMotion{0, 0.0, 0.0, 1.0, 0.0};
      return success();
    }
    const double wind_mph = wind_mps / kMetersPerSecondPerMph;
    // The span ends in m/s (0.44704, 26.8224) are accepted despite the mph rounding.
    constexpr double slack = 1.0e-12;
    if (!std::isfinite(wind_mps) || wind_mph < kMinimumWindMph * (1.0 - slack) ||
        wind_mph > kMaximumWindMph * (1.0 + slack))
      return failure(StatusCode::invalid_argument,
                     "wind_mps must be 0 (off) or within the Billingsley span of 1 to 60 mph "
                     "(0.44704 to 26.8224 m/s)");
    if (!std::isfinite(carrier_hz) || carrier_hz < kTabledLowHz || carrier_hz > kTabledHighHz)
      return failure(StatusCode::not_supported,
                     "Billingsley internal motion needs a carrier within 30 MHz to 12 GHz; "
                     "set wind_mps to 0 to turn it off");
    const double ratio = billingsley_dc_to_ac_ratio(wind_mph, carrier_hz / 1.0e9);
    motion = InternalMotion{1,
                            ratio,
                            billingsley_beta(wind_mph),
                            std::sqrt(ratio / (1.0 + ratio)),
                            std::sqrt(1.0 / (1.0 + ratio))};
    return success();
  }

}  // namespace curf::land_clutter
