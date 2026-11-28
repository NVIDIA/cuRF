// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The empirical mean sigma0 the physics engine is calibrated to, in device FP64: VV from
 * CMOD5.N (C band) or XMOD2 (X band), C-band HH = VV / PR with Mouche's polarization ratio, and
 * the (incidence, wind) box where each is valid. X band has no empirical HH: XMOD2 VV calibrates
 * both polarizations there, and X HH is a prediction.
 *
 * The models take phi_gmf, 0 when the radar looks upwind. With phi_h from the direction the wind
 * blows toward (0 downwind), phi_gmf = phi_h - pi, so cos phi_gmf = -cos phi_h and
 * cos 2 phi_gmf = cos 2 phi_h.
 */
#pragma once

#include <curf_internal/water_gmf.cuh>

#include "physics/constants.hpp"

namespace curf::sea_clutter {
  enum class Band { c, x };

  // The empirical models cover C band [4, 8) GHz and X band [8, 12) GHz, with no frequency
  // scaling inside a band.
  inline bool band_of(double frequency_hz, Band& band) {
    if (frequency_hz >= 4e9 && frequency_hz < 8e9) {
      band = Band::c;
      return true;
    }
    if (frequency_hz >= 8e9 && frequency_hz < 12e9) {
      band = Band::x;
      return true;
    }
    return false;
  }

  struct ValidityBox {
    double incidence_low_deg;
    double incidence_high_deg;
    double wind_low_mps;
    double wind_high_mps;
  };

  // CMOD5.N: the ERS-2 and ASCAT incidences of its fit (Hersbach 2008, TM 554 p. 9) and winds to
  // 35 m/s (p. 7), from 2 m/s (TM 554 sets no lower limit). XMOD2: 20-45 deg and 2-20 m/s (Li and
  // Lehner, manuscript p. 11). Mouche (2005): 10-43 deg, 4-16 m/s (NWPSAF-KN-VS-009 p. 8).
  inline constexpr ValidityBox kCmod5nValidity{18.0, 65.0, 2.0, 35.0};
  inline constexpr ValidityBox kXmod2Validity{20.0, 45.0, 2.0, 20.0};
  inline constexpr ValidityBox kMoucheValidity{10.0, 43.0, 4.0, 16.0};

  // The box of the empirical mean that calibrates a polarization. VV is valid in the GMF's box.
  // C-band HH needs the GMF and Mouche's ratio, so its box is the intersection; X-band HH is
  // calibrated through VV, so its box is XMOD2's.
  constexpr ValidityBox validity_box(Band band, bool horizontal) {
    if (band == Band::x) return kXmod2Validity;
    if (!horizontal) return kCmod5nValidity;
    const ValidityBox vv = kCmod5nValidity;
    const ValidityBox ratio = kMoucheValidity;
    return {vv.incidence_low_deg > ratio.incidence_low_deg ? vv.incidence_low_deg
                                                           : ratio.incidence_low_deg,
            vv.incidence_high_deg < ratio.incidence_high_deg ? vv.incidence_high_deg
                                                             : ratio.incidence_high_deg,
            vv.wind_low_mps > ratio.wind_low_mps ? vv.wind_low_mps : ratio.wind_low_mps,
            vv.wind_high_mps < ratio.wind_high_mps ? vv.wind_high_mps : ratio.wind_high_mps};
  }

  // The empirical sigma0 (linear) at azimuth phi_h from the wind's "toward" direction. X band
  // has VV only; horizontal at X band gives NaN.
  __device__ inline double empirical_sigma0(Band band,
                                            bool horizontal,
                                            double wind_mps,
                                            double incidence_deg,
                                            double azimuth_rad) {
    const double cos_phi = -cos(azimuth_rad);
    const double cos_2phi = cos(2.0 * azimuth_rad);
    if (band == Band::c) {
      const double vv = internal::gmf::cmod5n(wind_mps, cos_phi, cos_2phi, incidence_deg);
      return horizontal ? vv / internal::gmf::mouche_ratio(cos_phi, cos_2phi, incidence_deg) : vv;
    }
    return horizontal ? nan("") : internal::gmf::xmod2(wind_mps, cos_phi, cos_2phi, incidence_deg);
  }
}  // namespace curf::sea_clutter
