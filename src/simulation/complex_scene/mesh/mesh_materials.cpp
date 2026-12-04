// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Label -> material resolution shared by tools that load meshes outside the plug-in. It
// follows MeshModel::load_mesh_materials (src/simulator/plugins/complex_scene/stage/models.cpp).

#include "mesh/mesh_materials.hpp"

#include <cstdint>
#include <limits>
#include <new>
#include <utility>

#include "po/triangle_po.hpp"

namespace curf::complex_scene {
  namespace {
    // Drops the faces whose material is omitted and the vertices only they used, keeping
    // the order of the rest.
    void remove_omitted_faces(TriangleMesh& mesh, const std::vector<bool>& omitted) {
      bool any = false;
      for (const std::uint32_t id : mesh.material_ids)
        any = any || (id < omitted.size() && omitted[id]);
      if (!any) return;

      constexpr std::uint32_t kUnused = std::numeric_limits<std::uint32_t>::max();
      TriangleMesh kept;
      kept.material_names = mesh.material_names;
      std::vector<std::uint32_t> new_index(mesh.vertices_m.size(), kUnused);
      for (std::size_t triangle = 0; triangle < mesh.triangles.size(); ++triangle) {
        const std::uint32_t id = mesh.material_ids[triangle];
        if (id < omitted.size() && omitted[id]) continue;
        std::array<std::uint32_t, 3> corners = mesh.triangles[triangle];
        for (std::uint32_t& vertex : corners) {
          if (vertex >= mesh.vertices_m.size()) continue;  // rejected by the solvers' checks
          if (new_index[vertex] == kUnused) {
            new_index[vertex] = static_cast<std::uint32_t>(kept.vertices_m.size());
            kept.vertices_m.push_back(mesh.vertices_m[vertex]);
          }
          vertex = new_index[vertex];
        }
        kept.triangles.push_back(corners);
        kept.material_ids.push_back(id);
      }
      mesh = std::move(kept);
    }

    Status fail(Status status, std::string message, std::string& reason) {
      reason = std::move(message);
      return status;
    }
  }  // namespace

  Status resolve_mesh_materials(TriangleMesh& mesh,
                                const std::string& materials_path,
                                const std::string& material_map_path,
                                double frequency_hz,
                                std::vector<Material>& materials,
                                std::string& reason) {
    try {
      materials.clear();
      if (materials_path.empty()) {
        for (const std::string& name : mesh.material_names)
          materials.push_back(Material{name, true, {1, 0}});
      } else {
        std::vector<Material> table;
        Status status = load_materials(materials_path, frequency_hz, table);
        if (!is_ok(status))
          return fail(status, "materials file " + materials_path + ": " + status.message, reason);
        std::vector<MaterialMapEntry> map;
        if (!material_map_path.empty()) {
          status = load_material_map(material_map_path, map);
          if (!is_ok(status))
            return fail(status,
                        "material map " + material_map_path + ": " + status.message,
                        reason);
        }

        std::vector<bool> omitted(mesh.material_names.size(), false);
        for (std::size_t id = 0; id < mesh.material_names.size(); ++id) {
          std::string catalog_name = mesh.material_names[id];
          const MaterialMapEntry* mapped = nullptr;
          if (!material_map_path.empty()) {
            for (const MaterialMapEntry& entry : map)
              if (entry.label == catalog_name) {
                mapped = &entry;
                break;
              }
            if (mapped == nullptr)
              return fail(invalid("usemtl label has no material_map entry"),
                          std::string("OBJ usemtl label \"")
                              .append(catalog_name)
                              .append("\" has no entry in ")
                              .append(material_map_path),
                          reason);
            if (mapped->omitted) {
              omitted[id] = true;
              materials.push_back(Material{catalog_name, true, {1, 0}});
              continue;
            }
            catalog_name = mapped->catalog_material;
          }

          const Material* match = nullptr;
          for (const Material& entry : table)
            if (entry.name == catalog_name) {
              match = &entry;
              break;
            }
          if (match == nullptr)
            return fail(invalid("material name has no catalog entry"),
                        std::string("material \"")
                            .append(catalog_name)
                            .append("\" has no entry in ")
                            .append(materials_path),
                        reason);
          materials.push_back(*match);
          if (mapped != nullptr && mapped->diffuse) {
            const Status applied =
                apply_diffuse_override(*mapped->diffuse, materials.back().diffuse);
            if (!is_ok(applied))
              return fail(applied,
                          "material_map diffuse override of \"" + mapped->label + "\" is invalid",
                          reason);
          }
        }
        if (mesh.material_ids.size() != mesh.triangles.size())
          return fail(invalid("one material id per triangle"),
                      "mesh needs one material id per triangle",
                      reason);
        remove_omitted_faces(mesh, omitted);
      }

      for (const Material& material : materials) {
        const Status status = validate_po_material(material);
        if (!is_ok(status))
          return fail(status,
                      "material \"" + material.name + "\" is not usable: " + status.message,
                      reason);
      }
      if (mesh.material_ids.empty() && !mesh.triangles.empty() && materials.size() == 1)
        mesh.material_ids.assign(mesh.triangles.size(), 0);
      if (mesh.material_ids.size() != mesh.triangles.size())
        return fail(invalid("one material id per triangle"),
                    "mesh needs one material id per triangle",
                    reason);
      for (const std::uint32_t id : mesh.material_ids)
        if (id >= materials.size())
          return fail(invalid("material id has no material"),
                      "mesh material id " + std::to_string(id) + " has no material",
                      reason);
      return success();
    } catch (const std::bad_alloc&) {
      return fail(failure(StatusCode::out_of_memory, "out of memory"),
                  "out of memory while resolving materials",
                  reason);
    }
  }

}  // namespace curf::complex_scene
