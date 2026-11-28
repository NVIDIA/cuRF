// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Reflectivities of the sea surface for a given permittivity and the bubble rule R1
 * of the bubble void fraction: bubbles scale the Bragg term by |G_p(theta_l; eps_eff)|^2 /
 * |G_p(theta_l; eps_MW)|^2 and the specular and breaking terms by |R(0; eps_eff)|^2 /
 * |R(0; eps_MW)|^2. eps follows exp(+j omega t) (eps'' < 0).
 */
#pragma once

#include <math.h>

#include <curf/core/host_device.hpp>
#include <curf/core/types.hpp>
#include <curf/simulation/environment/sea_surface/effective_permittivity.hpp>

namespace curf::sea_surface {

  /** |R(0)|^2 = |(1 - sqrt(eps)) / (1 + sqrt(eps))|^2 at normal incidence. */
  CURF_HOST_DEVICE inline double normal_reflectivity(c128 permittivity) {
    using namespace complex_math;
    const c128 index = square_root(permittivity);
    return squared_magnitude(1.0 - index) / squared_magnitude(1.0 + index);
  }

  /**
   * |G_p(theta)|^2 of first-order small-perturbation scattering at incidence theta (rad):
   *   G_h = (eps - 1) / (cos + sqrt(eps - sin^2))^2,
   *   G_v = (eps - 1) (eps (1 + sin^2) - sin^2) / (eps cos + sqrt(eps - sin^2))^2.
   */
  CURF_HOST_DEVICE inline double spm_coefficient(double incidence_rad,
                                                 c128 permittivity,
                                                 bool vertical) {
    using namespace complex_math;
    const double cosine = ::cos(incidence_rad);
    const double sine = ::sin(incidence_rad);
    const double sine2 = product(sine, sine);
    const c128 root = square_root(permittivity - sine2);
    const double contrast = squared_magnitude(permittivity - 1.0);
    if (!vertical) {
      const double denominator = squared_magnitude(cosine + root);
      return contrast / product(denominator, denominator);
    }
    const double denominator = squared_magnitude(scale(permittivity, cosine) + root);
    const double numerator =
        product(contrast, squared_magnitude(scale(permittivity, 1.0 + sine2) - sine2));
    return numerator / product(denominator, denominator);
  }

  /** R1's Bragg factor at the local incidence: exactly 1 at beta = 0. */
  CURF_HOST_DEVICE inline double bubble_bragg_factor(double local_incidence_rad,
                                                     c128 water,
                                                     double void_fraction,
                                                     bool vertical) {
    if (void_fraction == 0.0) return 1.0;
    return spm_coefficient(local_incidence_rad,
                           bubbly_water_permittivity(water, void_fraction),
                           vertical) /
           spm_coefficient(local_incidence_rad, water, vertical);
  }

  /** R1's specular and breaking factor: exactly 1 at beta = 0. */
  CURF_HOST_DEVICE inline double bubble_reflectivity_factor(c128 water, double void_fraction) {
    if (void_fraction == 0.0) return 1.0;
    return normal_reflectivity(bubbly_water_permittivity(water, void_fraction)) /
           normal_reflectivity(water);
  }

}  // namespace curf::sea_surface
