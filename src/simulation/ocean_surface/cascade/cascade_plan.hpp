// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The cascade of periodic FFT tiles that holds the sea's wavenumber band, and the
 * checks every plan must pass.
 *
 * Each tile of size L and N x N points owns a disjoint annulus k_lo <= |k| < k_hi of the
 * band [k_min, k_max]; the coarsest tile covers the scene, finer tiles repeat inside it.
 */
#pragma once

#include <curf/core/status.hpp>
#include <vector>

#include "spectrum/sea_inputs.hpp"

namespace curf::ocean_surface {

  struct TileBand {
    double size_m;      // L
    int n;              // N, even
    double k_lo_rad_m;  // the tile owns k_lo <= |k| < k_hi
    double k_hi_rad_m;
  };

  struct CascadePlan {
    std::vector<TileBand> tiles;     // coarsest first; bands contiguous, k_hi[i] == k_lo[i+1]
    double band_m0_m2;               // integral of Phi over [k_min, k_max]
    double captured_m0_m2;           // sum over every tile's nonzero bins of Phi * dk^2
    double captured_slope_variance;  // sum of k^2 Phi dk^2 over the same bins
  };

  // Automatic plan when parameters.cascade is empty, otherwise checks the explicit tiles.
  // Rules, all checked; invalid_argument with a static message naming the broken rule:
  //  - the first band starts at k_min and the last ends at k_max;
  //  - coarsest tile: L0 >= max(region extent x, y) and L0 >= 4 * 2 pi / k_min;
  //  - each tile: k_lo >= 8 * (2 pi / L) for every tile but the coarsest,
  //    and k_hi <= 0.6 * (pi * N / L);
  //  - bands are nonempty, disjoint and contiguous; 1 to 4 tiles; N even, 16..4096;
  //  - sizes decrease, coarsest first, and consecutive sizes have a ratio that is not
  //    within 1e-3 of an integer.
  // Every interior band edge, automatic or explicit, is as high as its coarser tile
  // allows: min(0.6 * (pi * N / L), k_max). The automatic plan
  // uses power-of-two N, up to 4096 for the finest tile and 2048 for the others (4096 for
  // the coarsest when 2048 cannot reach k_min at its 0.6 Nyquist edge), and
  // prefers the largest finest tile (it holds nearly all the slope variance, so its period
  // sets how visible the repetition is); then the fewest tiles; then the largest coarsest
  // N; then the fewest total points.
  // A bin (i, j), i and j in [-N/2 + 1, N/2 - 1], is at k = (2 pi / L) (i, j); the
  // Nyquist rows i or j == -N/2 are never in a band. plan is cleared on failure.
  Status plan_cascade(const SeaParameters& parameters, CascadePlan& plan);

}  // namespace curf::ocean_surface
