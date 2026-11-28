// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Per-triangle tables of the occluding meshes for the masked and shadowed split
 * (mesh_occlusion.hpp): the connected closed part of each triangle, its neighbors across its
 * edges, its normal, and whether a face of another part lies on it (touching parts). Built on
 * the host at prepare.
 */
#pragma once

#include <cstdint>
#include <vector>

namespace curf::complex_scene {
  // Faces of two parts count as touching when their planes agree to these tolerances and their
  // bounding boxes overlap (conservative: an overlap of boxes, not of triangles).
  inline constexpr double kPlaneNormalQuantum = 1e-6;
  inline constexpr double kCoplanarTolerance_m = 1e-6;

  struct MeshPartTables {
    std::vector<std::uint32_t> part_of;   // [triangle]: global connected part
    std::vector<std::uint8_t> touching;   // [triangle]: 1 when a face of another part lies on it
    std::vector<std::int32_t> neighbors;  // [triangle][edge]: across edge (v_e, v_e+1), or -1
    std::vector<double> normals;          // [triangle][3]: unit, mesh frame; 0 when degenerate
    std::vector<std::uint32_t> mesh_of;   // [triangle]
    std::uint32_t parts = 0;
  };

  // Appends one mesh's triangles in order (global triangle ids continue those already held).
  // Parts are the connected components of the triangles over edges between bitwise-equal
  // vertices; an edge shared by exactly two triangles makes them neighbors. May throw
  // std::bad_alloc.
  void append_mesh_parts(const double* vertices_m,
                         std::int64_t vertex_count,
                         const std::uint32_t* triangles,
                         std::int64_t triangle_count,
                         std::uint32_t mesh,
                         MeshPartTables& out);
}  // namespace curf::complex_scene
