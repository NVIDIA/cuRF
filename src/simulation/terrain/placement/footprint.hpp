// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The footprint rectangle of a placed object: its body
 * axes on the scene plane, its points and corners, and the closed containment tests. The host
 * pose code and the device fit share these functions, so both round alike.
 */
#pragma once

#include <array>
#include <cmath>

#include "layers/layer_views.hpp"

#if defined(__CUDACC__)
#define CURF_TERRAIN_PLACEMENT_HD __host__ __device__
#else
#define CURF_TERRAIN_PLACEMENT_HD
#endif

namespace curf::terrain {
  struct ScenePoint {
    double x_m;
    double y_m;
  };

  /**
   * The closed rectangle {p + u x + v y : |u| <= length/2, |v| <= width/2} on the scene plane,
   * with body x = (cos psi, sin psi) at the heading psi (counterclockwise from +x) and body y =
   * (-sin psi, cos psi) toward port. The direction cosines are evaluated once on the host, so
   * the host and the device place every point identically.
   */
  struct Footprint {
    double center_m[2];
    double along[2];   // body x
    double across[2];  // body y
    double length_m;   // along body x
    double width_m;    // along body y
  };

  inline Footprint make_footprint(double x_m,
                                  double y_m,
                                  double heading_rad,
                                  double length_m,
                                  double width_m) noexcept {
    return {{x_m, y_m},
            {std::cos(heading_rad), std::sin(heading_rad)},
            {-std::sin(heading_rad), std::cos(heading_rad)},
            length_m,
            width_m};
  }

  // The scene point at body offsets (u, v) from the center.
  CURF_TERRAIN_PLACEMENT_HD inline ScenePoint footprint_point(const Footprint& footprint,
                                                              double u_m,
                                                              double v_m) {
    return {footprint.center_m[0] + u_m * footprint.along[0] + v_m * footprint.across[0],
            footprint.center_m[1] + u_m * footprint.along[1] + v_m * footprint.across[1]};
  }

  // Corners in the order (-,-), (+,-), (+,+), (-,+) of (u, v).
  inline std::array<ScenePoint, 4> footprint_corners(const Footprint& footprint) {
    const double half_length_m = 0.5 * footprint.length_m;
    const double half_width_m = 0.5 * footprint.width_m;
    return {footprint_point(footprint, -half_length_m, -half_width_m),
            footprint_point(footprint, half_length_m, -half_width_m),
            footprint_point(footprint, half_length_m, half_width_m),
            footprint_point(footprint, -half_length_m, half_width_m)};
  }

  CURF_TERRAIN_PLACEMENT_HD inline bool footprint_contains(const Footprint& footprint,
                                                           double x_m,
                                                           double y_m) {
    const double dx_m = x_m - footprint.center_m[0];
    const double dy_m = y_m - footprint.center_m[1];
    const double u_m = dx_m * footprint.along[0] + dy_m * footprint.along[1];
    const double v_m = dx_m * footprint.across[0] + dy_m * footprint.across[1];
    return fabs(u_m) <= 0.5 * footprint.length_m && fabs(v_m) <= 0.5 * footprint.width_m;
  }

  // Every corner inside the closed layer rectangle.
  inline bool footprint_inside(const LayerGrid& grid, const Footprint& footprint) {
    const double x_end_m = grid.origin_m[0] + grid.nx * grid.spacing_m;
    const double y_end_m = grid.origin_m[1] + grid.ny * grid.spacing_m;
    bool inside = true;
    for (const ScenePoint& corner : footprint_corners(footprint))
      inside = inside && corner.x_m >= grid.origin_m[0] && corner.x_m <= x_end_m &&
               corner.y_m >= grid.origin_m[1] && corner.y_m <= y_end_m;
    return inside;
  }
}  // namespace curf::terrain
