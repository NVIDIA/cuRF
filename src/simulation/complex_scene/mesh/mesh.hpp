// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Triangle mesh with per-face material ids, and its Wavefront OBJ reader and writer.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <string>
#include <vector>

#include "mesh/geometry.hpp"

namespace curf::complex_scene {

  // Scene-frame mesh, the input to the tracer and the solvers.
  struct TriangleMesh {
    std::vector<Vec3> vertices_m;
    // Vertex indices, counter-clockwise seen from the outward normal.
    std::vector<std::array<std::uint32_t, 3>> triangles;
    std::vector<std::uint32_t> material_ids;  // one per triangle
    std::vector<std::string> material_names;  // index = material id
  };

  // Reads v and f records: triangles and convex polygons, fan-split from the first
  // vertex; v, v/vt, v//vn and v/vt/vn forms; a negative index counts back from the last
  // vertex read. usemtl names become material ids in order of first appearance, and
  // faces before any usemtl get a material named "default". '#' starts a comment anywhere
  // on a line. o, g, s, vt, vn, mtllib and blank lines add no geometry. Degenerate faces
  // are kept. Returns io_error when the file cannot be read and invalid_argument for a
  // malformed record or an index out of range.
  Status load_obj(const std::string& path, TriangleMesh& mesh);

  // Writes vertices with 17 significant digits and declares every material name in id
  // order before the faces, so load_obj returns the same mesh bitwise. Empty
  // material_ids means material 0 for every face (named "default" when material_names is
  // empty too); load_obj then returns explicit ids. Names must be non-empty, without '#',
  // line breaks or surrounding whitespace.
  Status write_obj(const TriangleMesh& mesh, const std::string& path);

  // Unit normal from the winding, (b - a) x (c - a) normalized; the zero vector for a
  // degenerate triangle.
  Vec3 triangle_normal(const TriangleMesh& mesh, std::size_t triangle);

  // Zero for a degenerate triangle.
  double triangle_area_m2(const TriangleMesh& mesh, std::size_t triangle);

  // Edges used by exactly one triangle, after welding vertices with equal coordinates
  // (compared as numbers, so -0 equals +0): 0 for a closed mesh. Edges shared by more than two
  // triangles (touching closed parts) count as closed. Degenerate triangles (two corners welded
  // together) are skipped.
  std::size_t open_edge_count(const TriangleMesh& mesh);

  // Axis-aligned bounds of a mesh's vertices; both corners are the origin for an empty mesh.
  struct MeshBounds {
    Vec3 lowest_m{0.0, 0.0, 0.0};
    Vec3 highest_m{0.0, 0.0, 0.0};

    Vec3 center_m() const { return scaled(sum(lowest_m, highest_m), 0.5); }
    double diagonal_m() const { return norm(difference(highest_m, lowest_m)); }
  };
  MeshBounds mesh_bounds(const TriangleMesh& mesh);

}  // namespace curf::complex_scene
