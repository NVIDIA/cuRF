// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The expected sea spectrum: JONSWAP frequency spectrum, cos-2s spreading, the
 * deep-water wavenumber density and the wavenumber band a raster can hold.
 *
 * Angular frequency omega is in rad/s and wavenumber k in rad/m. Everything is host FP64.
 */
#pragma once

#include <curf/core/status.hpp>

#include "spectrum/sea_inputs.hpp"

namespace curf::ocean_surface {

  // A_gamma such that the integral of frequency_spectrum over (0, inf) is hs^2/16, by
  // adaptive quadrature. Exactly 1 for gamma == 1 (Pierson-Moskowitz). NaN for a gamma
  // that is not finite and > 0.
  double jonswap_normalization(double gamma);

  // S(omega) in m^2 s, JONSWAP with sigma 0.07 below the peak and 0.09 above.
  // 0 for omega <= 0 and wherever the low-frequency exponential underflows.
  double frequency_spectrum(const SeaParameters& parameters, double omega_rad_s);

  // Integral of S over [omega_low, omega_high] in m^2, by the same quadrature as the
  // normalization; omega_high may be +inf. 0 when the interval is empty.
  double frequency_spectrum_integral(const SeaParameters& parameters,
                                     double omega_low_rad_s,
                                     double omega_high_rad_s);

  // s(omega) = s_max (omega/omega_p)^5 at and below the peak, s_max (omega/omega_p)^-2.5
  // above. 0 for omega <= 0.
  double spreading_exponent(const SeaParameters& parameters, double omega_rad_s);

  // D(theta; omega) in 1/rad: cos-2s about parameters.direction_rad, integrating to 1 over
  // any 2 pi interval. theta is any real angle.
  double spreading(const SeaParameters& parameters, double omega_rad_s, double theta_rad);

  // Phi(kx, ky) in m^4 with deep-water omega = sqrt(g k), so that the integral of Phi over
  // the plane is m0 = hs^2/16. 0 at k = 0.
  double wavenumber_density(const SeaParameters& parameters, double kx_rad_m, double ky_rad_m);

  struct BandLimits {
    double k_min_rad_m;  // the spectrum below it holds at most 1e-6 of m0
    double k_max_rad_m;  // pi / region.spacing_m
  };

  // invalid_argument when hs, tp or the spacing is not finite and > 0, and when
  // k_max <= k_min (a raster too coarse for the sea).
  Status band_limits(const SeaParameters& parameters, BandLimits& limits);

}  // namespace curf::ocean_surface
