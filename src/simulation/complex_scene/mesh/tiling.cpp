// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Longest-edge midpoint bisection of mesh triangles into PO tiles.
 */
#include "mesh/tiling.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace curf::complex_scene {
  namespace {

    using Corners = std::array<Vec3, 3>;

    bool finite_vertex(const Vec3& vertex_m) {
      return std::isfinite(vertex_m[0]) && std::isfinite(vertex_m[1]) && std::isfinite(vertex_m[2]);
    }

    Status validate_source(const TriangleMesh& mesh, double max_tile_m) {
      if (!std::isfinite(max_tile_m) || !(max_tile_m > 0.0))
        return failure(StatusCode::invalid_argument,
                       "mesh tiling: max_tile_m must be finite and > 0");
      if (mesh.material_ids.size() != mesh.triangles.size())
        return failure(StatusCode::invalid_argument,
                       "mesh tiling: material_ids must have one entry per triangle");
      for (const Vec3& vertex_m : mesh.vertices_m)
        if (!finite_vertex(vertex_m))
          return failure(StatusCode::invalid_argument, "mesh tiling: a vertex is not finite");
      for (const std::array<std::uint32_t, 3>& corners : mesh.triangles)
        for (const std::uint32_t vertex : corners)
          if (vertex >= mesh.vertices_m.size())
            return failure(StatusCode::invalid_argument, "mesh tiling: vertex index out of range");
      return success();
    }

    // Index of the edge to split (0: v0 -> v1, 1: v1 -> v2, 2: v2 -> v0), or -1 when
    // every edge is at most max_tile_m. Ties go to the lower index.
    int edge_to_split(const Corners& corners_m, double max_tile_m) {
      int longest = -1;
      double longest_m = max_tile_m;
      for (int edge = 0; edge < 3; ++edge) {
        const double length_m = norm(difference(corners_m[(edge + 1) % 3], corners_m[edge]));
        if (length_m > longest_m) {
          longest = edge;
          longest_m = length_m;
        }
      }
      return longest;
    }

  }  // namespace

  Status tile_mesh(const TriangleMesh& mesh,
                   double max_tile_m,
                   std::size_t max_tiles,
                   TriangleMesh& tiles) {
    tiles = {};
    const Status status = validate_source(mesh, max_tile_m);
    if (!is_ok(status)) return status;

    TriangleMesh result;
    result.material_names = mesh.material_names;
    std::vector<Corners> pending;
    for (std::size_t source = 0; source < mesh.triangles.size(); ++source) {
      const std::array<std::uint32_t, 3>& corners = mesh.triangles[source];
      pending.push_back(
          {mesh.vertices_m[corners[0]], mesh.vertices_m[corners[1]], mesh.vertices_m[corners[2]]});

      // Depth first: the (a, m, c) child is pushed last so that it is split first.
      while (!pending.empty()) {
        const Corners corners_m = pending.back();
        pending.pop_back();
        const int edge = edge_to_split(corners_m, max_tile_m);
        if (edge < 0) {
          if (result.triangles.size() >= max_tiles ||
              result.vertices_m.size() > std::numeric_limits<std::uint32_t>::max() - 3)
            return failure(StatusCode::work_limit, "mesh tiling needs more tiles than allowed");
          const auto first = static_cast<std::uint32_t>(result.vertices_m.size());
          result.vertices_m.insert(result.vertices_m.end(), corners_m.begin(), corners_m.end());
          result.triangles.push_back({first, first + 1, first + 2});
          result.material_ids.push_back(mesh.material_ids[source]);
          continue;
        }

        const Vec3& a_m = corners_m[edge];
        const Vec3& b_m = corners_m[(edge + 1) % 3];
        const Vec3& c_m = corners_m[(edge + 2) % 3];
        const Vec3 midpoint_m = scaled(sum(a_m, b_m), 0.5);
        // A midpoint that rounds onto an endpoint would leave the edge unchanged
        // forever. Otherwise every split adds one tile, so max_tiles bounds the work.
        if (midpoint_m == a_m || midpoint_m == b_m)
          return failure(StatusCode::invalid_argument,
                         "mesh tiling: max_tile_m is below the mesh coordinate precision");
        pending.push_back({midpoint_m, b_m, c_m});
        pending.push_back({a_m, midpoint_m, c_m});
      }
    }

    tiles = std::move(result);
    return success();
  }

}  // namespace curf::complex_scene
