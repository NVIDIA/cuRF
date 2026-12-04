// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Resolves a mesh's usemtl labels to materials the way `meshes` does: every label PEC
 *        without a materials file; otherwise the catalog entry of the same name, or the one a
 *        material map names, with the map's per-label diffuse overrides and omitted labels.
 */
#pragma once

#include <curf/core/status.hpp>
#include <string>
#include <vector>

#include "mesh/materials.hpp"
#include "mesh/mesh.hpp"

namespace curf::complex_scene {

  /**
   * Fills `materials` (indexed by mesh material id) for `mesh` at frequency_hz. An empty
   * materials_path makes every label PEC; an empty material_map_path maps each label to
   * the catalog entry of the same name. Faces of omitted labels are removed from `mesh`
   * (their slot keeps an unused PEC placeholder). Every material must pass
   * validate_po_material. On failure returns the status and sets `reason` to a message
   * that names the file or label at fault.
   */
  Status resolve_mesh_materials(TriangleMesh& mesh,
                                const std::string& materials_path,
                                const std::string& material_map_path,
                                double frequency_hz,
                                std::vector<Material>& materials,
                                std::string& reason);

}  // namespace curf::complex_scene
