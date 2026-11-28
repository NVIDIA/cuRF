// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SBR launch frame: the launch plane of one radar position and the automatic grid
 *        pitch that fits a node budget. Host setup; the tracing is in discovery.cu.
 */
#include "sbr/discovery.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace curf::complex_scene::sbr_detail {
  namespace {

    // The launch plane lies this fraction of the bounding radius outside the sphere.
    constexpr double kPlaneMarginFraction = 1.0e-3;
    // Below this |z x s| the look is treated as vertical and the plane's u axis is
    // built from x instead.
    constexpr double kVerticalLookLength = 1.0e-6;

    Vec3 unit_vector(const Vec3& vector) { return scaled(vector, 1.0 / norm(vector)); }

    struct BoundingBox {
      Vec3 lowest_m;
      Vec3 highest_m;
    };

    // Axis-aligned bounds of the mesh vertices; mesh.vertices_m must not be empty.
    BoundingBox mesh_bounding_box(const TriangleMesh& mesh) {
      BoundingBox box{mesh.vertices_m.front(), mesh.vertices_m.front()};
      for (const Vec3& vertex_m : mesh.vertices_m) {
        for (int axis = 0; axis < 3; ++axis) {
          box.lowest_m[axis] = std::min(box.lowest_m[axis], vertex_m[axis]);
          box.highest_m[axis] = std::max(box.highest_m[axis], vertex_m[axis]);
        }
      }
      return box;
    }

    // Grid nodes along one side of extent_m at pitch spacing_m, with the margins.
    double side_nodes(double extent_m, double spacing_m) {
      return std::ceil(extent_m / spacing_m) + 3.0;
    }

    // The smallest pitch s with (u_extent / s + 4)(w_extent / s + 4) <= max_nodes, which
    // bounds the node count since ceil(e / s) + 3 <= e / s + 4: the root x = 1 / s of
    // a x^2 + b x + c = 0, with c < 0 since max_nodes >= kMinLaunchNodes. 0 when any
    // pitch fits (a point-like projection).
    double budget_spacing_m(double u_extent_m, double w_extent_m, std::size_t max_nodes) {
      const double a = u_extent_m * w_extent_m;
      const double b = 4.0 * (u_extent_m + w_extent_m);
      const double c = 16.0 - double(max_nodes);
      double inverse_m = std::numeric_limits<double>::infinity();
      if (a > 0.0) {
        inverse_m = (-b + std::sqrt(b * b - 4.0 * a * c)) / (2.0 * a);
      } else if (b > 0.0) {
        inverse_m = -c / b;
      }
      return 1.0 / inverse_m;
    }

  }  // namespace

  Status make_launch_grid(const TriangleMesh& mesh,
                          const Vec3& radar_m,
                          double minimum_spacing_m,
                          std::size_t max_launch_nodes,
                          LaunchGrid& grid) {
    grid = LaunchGrid{};
    grid.radar_m = radar_m;
    grid.spacing_m = minimum_spacing_m;
    if (mesh.vertices_m.empty()) return success();

    const BoundingBox box = mesh_bounding_box(mesh);
    const Vec3 center_m = scaled(sum(box.lowest_m, box.highest_m), 0.5);
    const double radius_m = 0.5 * norm(difference(box.highest_m, box.lowest_m));
    if (!(radius_m > 0.0)) return success();

    const Vec3 center_to_radar_m = difference(radar_m, center_m);
    const double range_m = norm(center_to_radar_m);
    const double plane_height_m = radius_m * (1.0 + kPlaneMarginFraction);
    if (!(range_m > plane_height_m)) {
      return failure(StatusCode::invalid_argument,
                     "SBR: the radar must lie outside the mesh's bounding sphere");
    }
    grid.toward_radar = scaled(center_to_radar_m, 1.0 / range_m);
    Vec3 u_axis = cross({0.0, 0.0, 1.0}, grid.toward_radar);
    if (norm(u_axis) < kVerticalLookLength) u_axis = cross({1.0, 0.0, 0.0}, grid.toward_radar);
    grid.u_axis = unit_vector(u_axis);
    grid.w_axis = cross(grid.toward_radar, grid.u_axis);
    grid.plane_origin_m = sum(center_m, scaled(grid.toward_radar, plane_height_m));
    grid.trace_distance_m = 2.0 * (plane_height_m + 2.0 * radius_m);

    // Each vertex seen from the radar lands on the plane at fraction t of the way.
    double u_lowest_m = std::numeric_limits<double>::infinity();
    double u_highest_m = -u_lowest_m;
    double w_lowest_m = u_lowest_m;
    double w_highest_m = -u_lowest_m;
    for (const Vec3& vertex_m : mesh.vertices_m) {
      const double along_m = dot(difference(vertex_m, center_m), grid.toward_radar);
      const double fraction = (range_m - plane_height_m) / (range_m - along_m);
      const Vec3 projected_m = sum(radar_m, scaled(difference(vertex_m, radar_m), fraction));
      const Vec3 in_plane_m = difference(projected_m, grid.plane_origin_m);
      const double u_m = dot(in_plane_m, grid.u_axis);
      const double w_m = dot(in_plane_m, grid.w_axis);
      u_lowest_m = std::min(u_lowest_m, u_m);
      u_highest_m = std::max(u_highest_m, u_m);
      w_lowest_m = std::min(w_lowest_m, w_m);
      w_highest_m = std::max(w_highest_m, w_m);
    }
    const double u_extent_m = u_highest_m - u_lowest_m;
    const double w_extent_m = w_highest_m - w_lowest_m;
    const std::size_t node_limit = std::min(max_launch_nodes, kMaxLaunchNodes);
    // The loop only absorbs rounding of the closed form.
    double spacing_m =
        std::max(minimum_spacing_m, budget_spacing_m(u_extent_m, w_extent_m, node_limit));
    for (int attempt = 0;
         attempt < 64 && std::isfinite(spacing_m) &&
         side_nodes(u_extent_m, spacing_m) * side_nodes(w_extent_m, spacing_m) > double(node_limit);
         ++attempt) {
      spacing_m *= 1.0 + 1.0e-9;
    }
    grid.spacing_m = spacing_m;
    const double u_nodes = side_nodes(u_extent_m, spacing_m);
    const double w_nodes = side_nodes(w_extent_m, spacing_m);
    if (!(u_nodes * w_nodes <= double(node_limit))) {
      return failure(StatusCode::internal, "SBR: the automatic launch pitch overflows its budget");
    }
    grid.u_start_m = u_lowest_m - spacing_m;
    grid.w_start_m = w_lowest_m - spacing_m;
    grid.u_count = static_cast<std::size_t>(u_nodes);
    grid.w_count = static_cast<std::size_t>(w_nodes);
    return success();
  }

}  // namespace curf::complex_scene::sbr_detail
