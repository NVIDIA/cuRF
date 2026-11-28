// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The random initial spectrum h0 of one cascade tile (Tessendorf), host FP64.
 *
 * Bins are in FFT order: array position p in [0, N) holds the signed wavenumber index
 * p for p < N/2 and p - N otherwise; bin (i, j) is at k = (2 pi / L) (i, j).
 */
#pragma once

#include <complex>
#include <curf/core/status.hpp>
#include <vector>

#include "cascade/cascade_plan.hpp"
#include "spectrum/constants.hpp"
#include "spectrum/sea_inputs.hpp"

namespace curf::ocean_surface {

  // The signed wavenumber index of FFT-order array position in [0, n).
  constexpr int signed_wavenumber_index(int position, int n) noexcept {
    return position < n / 2 ? position : position - n;
  }

  // invalid_argument unless n is even in [16, kMaxTileSize], size_m is finite and > 0,
  // and 0 <= k_lo < k_hi.
  Status check_tile_band(const TileBand& tile);

  // h0 for one tile of a plan, N*N in FFT order, [jy][ix]:
  //   h0 = 0.5 * (xi1 + i xi2) * sqrt(Phi(k) * dk^2) for k_lo <= |k| < k_hi,
  // with |k| = hypot(i dk, j dk), and 0 outside the band, at k = 0, and on the Nyquist row
  // and column (i or j == -N/2). xi1 and xi2 are independent FP64 standard normals that
  // depend only on (seed, tile_index, i, j); initial_spectrum.cpp documents the draw.
  // invalid_argument for a bad tile (check_tile_band) or tile_index < 0; h0 is then empty.
  Status initial_spectrum(const SeaParameters& parameters,
                          const TileBand& tile,
                          int tile_index,
                          std::vector<std::complex<double>>& h0);

  // As above, but only the bins with k_lo <= |k| < k_hi as well are drawn; the others are 0.
  // Each drawn bin is bitwise the same as above (the draw depends only on the bin), so a
  // caller that needs only a sub-band skips the rest of the tile's draws.
  Status initial_spectrum(const SeaParameters& parameters,
                          const TileBand& tile,
                          int tile_index,
                          double k_lo_rad_m,
                          double k_hi_rad_m,
                          std::vector<std::complex<double>>& h0);

}  // namespace curf::ocean_surface
