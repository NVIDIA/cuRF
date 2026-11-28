// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The host check of an occluding mesh (mesh_occlusion.hpp), in the tracer library and in
 * its stub alike.
 */
#include <curf/simulation/complex_scene/mesh_occlusion.hpp>

namespace curf::complex_scene {
  MeshCheck MeshOcclusion::check_mesh(const IRigidMesh& mesh) noexcept {
    if (mesh.mesh_vertex_count() <= 0 || mesh.mesh_triangle_count() <= 0)
      return {MeshDefect::no_triangles, 0};
    const std::int64_t open_edges = mesh.mesh_open_edge_count();
    if (open_edges != 0) return {MeshDefect::open_edges, open_edges};
    return {};
  }
}  // namespace curf::complex_scene
