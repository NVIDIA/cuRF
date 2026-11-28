// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Inland water sigma0 for the table build, in device FP64: VV from XMOD2 (X band) or
 * CMOD5.N (C band), HH = VV / PR with the TS-X or Mouche polarization ratio, averaged in linear
 * units over the wind-to-look azimuth (the wind direction is not known). phi is 0 when the radar
 * looks upwind.
 */
#pragma once

#include <curf_internal/water_gmf.cuh>

#include "physics/sigma0_tables.hpp"

namespace curf::terrain {
  namespace models {
    using internal::gmf::cmod5n;
    using internal::gmf::mouche_ratio;
    using internal::gmf::xmod2;

    // The TS-X VV/HH of the XMOD2 paper (manuscript p. 8, eq. 8 and Table I), the Thompson et al.
    // (1998) form (1 + 2 tan^2)^2 / (1 + alpha tan^2)^2 with alpha = 1.65. Incidence only.
    __device__ inline double tsx_ratio(double incidence_deg) {
      const double tangent = tan(incidence_deg * kPi / 180.0);
      const double t2 = tangent * tangent;
      const double ratio = (1.0 + 2.0 * t2) / (1.0 + 1.65 * t2);
      return ratio * ratio;
    }

    // The empirical sigma0 (linear) at the wind-to-look angle phi (deg).
    __device__ inline double water_empirical_sigma0(Band band,
                                                    Pol pol,
                                                    double wind_mps,
                                                    double incidence_deg,
                                                    double phi_deg) {
      const double phi_rad = phi_deg * kPi / 180.0;
      const double cos_phi = cos(phi_rad);
      const double cos_2phi = cos(2.0 * phi_rad);
      if (band == Band::x) {
        const double vv = xmod2(wind_mps, cos_phi, cos_2phi, incidence_deg);
        return pol == Pol::hh ? vv / tsx_ratio(incidence_deg) : vv;
      }
      const double vv = cmod5n(wind_mps, cos_phi, cos_2phi, incidence_deg);
      return pol == Pol::hh ? vv / mouche_ratio(cos_phi, cos_2phi, incidence_deg) : vv;
    }

    // The azimuthal mean uses this many uniform azimuths (periodic, so the mean converges
    // geometrically: 720 agree with 1440 to 1e-9 dB).
    inline constexpr int kWaterAzimuthCount = 720;

    // The edge slope of the extrapolation beyond the validity box: a five-point central
    // difference of the mean in dB with this step (deg).
    inline constexpr double kWaterSlopeStep_deg = 0.01;
  }  // namespace models
}  // namespace curf::terrain
