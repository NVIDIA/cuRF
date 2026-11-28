// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The terrain under a footprint, evaluated once on the device in FP64 from the layer
 * views for the upright and conform modes: the exact minimum of the bilinear
 * elevation over the closed footprint, and the least-squares plane through the elevation on the
 * centered lattice. Each call reads one small result back and waits for it (setup only).
 */
#pragma once

#include <cstdint>
#include <curf/core/status.hpp>

#include "layers/layer_views.hpp"
#include "placement/footprint.hpp"

namespace curf::terrain {
  // Lattice samples along one footprint side: max(2, ceil(side / spacing - 1e-9)).
  std::int32_t lattice_count(double side_m, double spacing_m) noexcept;

  // z = height_m + slope_along u + slope_across v in body coordinates (u along the heading, v
  // toward port).
  struct TerrainPlane {
    double height_m;      // the mean of the lattice samples (c0)
    double slope_along;   // dz/du (b)
    double slope_across;  // dz/dv (c)
  };

  /**
   * The minimum of the bilinear elevation over the closed footprint: the smallest of the layer
   * nodes inside it and of its boundary, cut at every crossing of a cell-center line into pieces
   * on which the elevation is one quadratic (each piece's ends and, when it lies inside, its
   * stationary point). Each bilinear patch is harmonic, so no other interior point can be lower.
   * The footprint must lie inside the layer rectangle.
   */
  Status terrain_minimum(const LayerViews& layers,
                         const Footprint& footprint,
                         double& minimum_m) noexcept;

  /**
   * The unweighted least-squares plane through the elevation at the lattice u_k = -l/2 + (k +
   * 1/2) l / n_u, v_m likewise. The lattice is a centered product grid, so the normal equations
   * are diagonal: c0 = mean z, b = sum u z / sum u^2, c = sum v z / sum v^2. The footprint must
   * lie inside the layer rectangle.
   */
  Status terrain_plane(const LayerViews& layers,
                       const Footprint& footprint,
                       TerrainPlane& plane) noexcept;
}  // namespace curf::terrain
