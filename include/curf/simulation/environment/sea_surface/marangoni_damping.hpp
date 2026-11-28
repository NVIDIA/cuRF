// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The Marangoni damping ratio of short waves under an elastic surface film: the
 * Lucassen-Reynders resonant form of Ermakov et al. (2018, eq. 6), which multiplies the clean
 * viscous dissipation 4 nu k^2 / omega of the short-wave spectrum.
 */
#pragma once

#include <math.h>

#include <curf/core/constants.hpp>
#include <curf/core/host_device.hpp>

namespace curf::sea_surface {

  /** Sea-water density rho. */
  inline constexpr double kSeaWaterDensity_kg_m3 = 1025.0;
  /** Sea-water kinematic viscosity nu. */
  inline constexpr double kSeaWaterViscosity_m2_s = 1.0e-6;
  /** sigma_s / rho of the capillary term of the dispersion relation. */
  inline constexpr double kSurfaceTensionPerDensity_m3_s2 = 7.4e-5;

  /** omega^2 = g k + (sigma_s / rho) k^3. */
  CURF_HOST_DEVICE inline double capillary_gravity_frequency_rad_s(double k_rad_m) {
    return ::sqrt(curf::kStandardGravity * k_rad_m +
                  kSurfaceTensionPerDensity_m3_s2 * k_rad_m * k_rad_m * k_rad_m);
  }

  /**
   * y(k; E) = (1 - X + X Y) / (1 - 2 X + 2 X^2) for a purely elastic film of modulus |E| (N/m),
   * X = |E| k^2 / sqrt(2 eta rho omega^3), Y = |E| k / (4 eta omega), eta = rho nu. y >= 1 and
   * peaks at X = 1; E = 0 gives exactly 1.
   */
  CURF_HOST_DEVICE inline double marangoni_damping_ratio(double k_rad_m, double modulus_n_m) {
    if (modulus_n_m == 0.0) return 1.0;
    const double omega = capillary_gravity_frequency_rad_s(k_rad_m);
    const double dynamic_viscosity = kSeaWaterDensity_kg_m3 * kSeaWaterViscosity_m2_s;
    const double x =
        modulus_n_m * k_rad_m * k_rad_m /
        ::sqrt(2.0 * dynamic_viscosity * kSeaWaterDensity_kg_m3 * omega * omega * omega);
    const double y = modulus_n_m * k_rad_m / (4.0 * dynamic_viscosity * omega);
    return (1.0 - x + x * y) / (1.0 - 2.0 * x + 2.0 * x * x);
  }

}  // namespace curf::sea_surface
