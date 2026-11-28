// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Splits mesh triangles into PO tiles no longer than a given edge length.
 *
 * The rule is deterministic, so the tile count N of a mesh can be computed
 * independently:
 *
 *   - The edges of triangle (v0, v1, v2) are e0 = v0 -> v1, e1 = v1 -> v2 and
 *     e2 = v2 -> v0. Each length is sqrt(dx*dx + dy*dy + dz*dz) in double, with
 *     d = end - start and the squares summed x, y, z in that order.
 *   - A triangle whose three lengths are all <= max_tile_m is one tile.
 *   - Otherwise its longest edge (a -> b) is split at m = 0.5 * (a + b), per
 *     coordinate. When lengths are equal, the first of e0, e1, e2 wins. With c the
 *     opposite vertex, the children are (a, m, c) and then (m, b, c); both keep the
 *     winding and are split again by the same rule.
 *
 * Tiles are listed by source triangle, and within one source depth first, the
 * (a, m, c) child before the (m, b, c) child.
 */
#pragma once

#include <cstddef>
#include <curf/core/status.hpp>

#include "mesh/mesh.hpp"

namespace curf::complex_scene {

  // Splits every triangle of mesh by the rule above. Each tile keeps its source
  // triangle's material id and has its own three vertices: tile i is
  // vertices_m[3i], vertices_m[3i + 1], vertices_m[3i + 2]. material_names are copied.
  // Returns invalid_argument for a max_tile_m that is not finite and > 0, a non-finite
  // vertex, a vertex index out of range, material_ids whose size differs from the
  // triangle count, or a split whose midpoint rounds onto an endpoint (max_tile_m below
  // the coordinate precision); work_limit when the mesh needs more than max_tiles
  // tiles. tiles is left empty on failure.
  Status tile_mesh(const TriangleMesh& mesh,
                   double max_tile_m,
                   std::size_t max_tiles,
                   TriangleMesh& tiles);

}  // namespace curf::complex_scene
