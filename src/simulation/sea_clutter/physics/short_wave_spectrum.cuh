// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The device quadrature of the sigma0 table build: 8-point Gauss-Legendre nodes in
 * constant memory and one panel of the transition integral behind B_K's f (KHCC eq. 25). The
 * wind and the spectrum themselves, with the breaking source of short waves, are the shared
 * core ones (curf/simulation/environment/sea_surface/short_wave_spectrum.hpp).
 */
#pragma once

#include <curf/simulation/environment/sea_surface/short_wave_spectrum.hpp>

namespace curf::sea_clutter {
  // 8-point Gauss-Legendre nodes on [-1, 1] and weights.
  static __constant__ double kGaussNodes[8] = {-0.960289856497536232,
                                               -0.796666477413626740,
                                               -0.525532409916328986,
                                               -0.183434642495649805,
                                               0.183434642495649805,
                                               0.525532409916328986,
                                               0.796666477413626740,
                                               0.960289856497536232};
  static __constant__ double kGaussWeights[8] = {0.101228536290376259,
                                                 0.222381034453374471,
                                                 0.313706645877887287,
                                                 0.362683783378361983,
                                                 0.362683783378361983,
                                                 0.313706645877887287,
                                                 0.222381034453374471,
                                                 0.101228536290376259};

  // int phi(1 / x) dx over [low, high] by one Gauss-Legendre panel.
  __device__ inline double transition_panel_integral(double low, double high) {
    const double center = 0.5 * (low + high);
    const double half_width = 0.5 * (high - low);
    double sum = 0.0;
    for (int node = 0; node < 8; ++node) {
      sum += kGaussWeights[node] *
             sea_surface::khcc_transition_density(center + half_width * kGaussNodes[node]);
    }
    return half_width * sum;
  }
}  // namespace curf::sea_clutter
