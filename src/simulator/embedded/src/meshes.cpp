// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The meshes in the typed configuration: their check and owned copy, their scenario
 * sections (`meshes` and `mesh_scene`), the rules they add between parts, the host pre-checks of
 * the tiles' geometry, the typed paths of their keys and models, and the complex-scene
 * registration.
 *
 * The value rules are the complex-scene models' own: with the complex scene built in
 * (CURF_SIMULATOR_COMPLEX_SCENE), the typed check writes each mesh's params and constructs
 * curf.complex_scene.mesh on the host, which reads the OBJ, materials and material map files
 * with the model's loaders (or generates the procedural shape), then reads each mechanism's
 * solver settings as its factory does, so no range is restated here; only what the params cannot
 * carry (a number that is not finite, a kind that is not an enumerator, an index) is checked
 * first. A model's message names its key ("complex scene solver max_tile_m must be > 0"), which
 * mesh_field turns into the typed field. A mesh with method po or sbr is also tiled as its
 * mechanism tiles it, for the bounding sphere the mechanism checks every block against
 * (check_mesh_geometry). Without the complex scene every mesh is refused with not_supported.
 */
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <curf/simulation/sar/fd_sar_support.hpp>
#include <curf/simulator/config/params.hpp>
#include <filesystem>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "internal.hpp"

#if defined(CURF_SIMULATOR_COMPLEX_SCENE)
#include "stage/carrier_checks.hpp"
#include "stage/mechanism.hpp"
#include "stage/mesh_carrier_scene.hpp"
#include "stage/models.hpp"
#include "stage/surface_patches.hpp"
#include "stage/table_source.hpp"
#endif

namespace curf::simulator_detail {
  namespace {
    std::string mesh_name(std::size_t index) { return "m" + std::to_string(index); }
    std::string mesh_path(std::size_t index) { return "meshes[" + std::to_string(index) + "]"; }

    ParamTree vec3(const std::array<double, 3>& value) {
      return ParamTree::list({value[0], value[1], value[2]});
    }
    ParamTree quat(const std::array<double, 4>& value) {
      return ParamTree::list({value[0], value[1], value[2], value[3]});
    }

    template <class T>
    void set_if(ParamTree& tree, std::string_view key, const std::optional<T>& value) {
      if (value) tree.set(key, *value);
    }
    void set_if(ParamTree& tree, std::string_view key, const std::optional<std::int32_t>& value) {
      if (value) tree.set(key, static_cast<std::int64_t>(*value));
    }

    void refuse(config::Error& error, const std::string& path, const std::string& message) {
      std::snprintf(error.path, sizeof(error.path), "%s", path.c_str());
      std::snprintf(error.message, sizeof(error.message), "%s", message.c_str());
    }

    // `mesh.procedural` as the model reads it: the shape and its own fields.
    ParamTree procedural_tree(const ProceduralMesh& p) {
      ParamTree tree = ParamTree::object();
      const auto count = [](std::int32_t value) { return static_cast<std::int64_t>(value); };
      switch (p.shape) {
        case MeshShape::plate:
          tree.set("shape", "plate");
          tree.set("width_m", p.width_m);
          tree.set("height_m", p.height_m);
          tree.set("subdivisions", count(p.subdivisions));
          break;
        case MeshShape::box:
          tree.set("shape", "box");
          tree.set("size_x_m", p.size_x_m);
          tree.set("size_y_m", p.size_y_m);
          tree.set("size_z_m", p.size_z_m);
          break;
        case MeshShape::dihedral:
          tree.set("shape", "dihedral");
          tree.set("fold_length_m", p.fold_length_m);
          tree.set("plate_width_m", p.plate_width_m);
          tree.set("subdivisions", count(p.subdivisions));
          break;
        case MeshShape::trihedral:
          tree.set("shape", "trihedral");
          tree.set("edge_m", p.edge_m);
          tree.set("subdivisions", count(p.subdivisions));
          break;
        case MeshShape::sphere:
          tree.set("shape", "sphere");
          tree.set("radius_m", p.radius_m);
          tree.set("refinement", count(p.refinement));
          break;
      }
      return tree;
    }

    // `meshes.<name>.mesh` with the owned (absolute) paths; `carrier_hz`, when given, is written
    // as material_frequency_hz where the scenario would derive it.
    ParamTree source_tree(const MeshData& data, std::optional<double> carrier_hz) {
      const MeshSource& s = data.value.mesh;
      ParamTree tree = ParamTree::object();
      if (!data.obj.empty()) tree.set("obj", data.obj);
      if (s.procedural) tree.set("procedural", procedural_tree(*s.procedural));
      if (!data.table.empty()) tree.set("table", data.table);
      set_if(tree, "id", s.id);
      if (!data.materials.empty()) tree.set("materials", data.materials);
      if (!data.material_map.empty()) tree.set("material_map", data.material_map);
      if (s.material_frequency_hz)
        tree.set("material_frequency_hz", *s.material_frequency_hz);
      else if (carrier_hz && !data.materials.empty())
        tree.set("material_frequency_hz", *carrier_hz);
      return tree;
    }

    // A solver's keys (po, sbr and scene_sbr share them): each written when set, max_tile_m
    // always. The model refuses a key of another method.
    ParamTree solver_tree(const MeshScattering& s) {
      ParamTree tree = ParamTree::object();
      tree.set("max_tile_m", s.max_tile_m);
      set_if(tree, "shadowing", s.shadowing);
      set_if(tree, "max_chunk_entries", s.max_chunk_entries);
      set_if(tree, "max_bounces", s.max_bounces);
      set_if(tree, "max_paths_per_row", s.max_paths_per_row);
      const MeshDiscovery& d = s.discovery;
      ParamTree discovery = ParamTree::object();
      set_if(discovery, "anchors", d.anchors);
      set_if(discovery, "coverage_rad", d.coverage_rad);
      ParamTree grid = ParamTree::object();
      set_if(grid, "launch_nodes", d.grid.launch_nodes);
      set_if(grid, "refinement_levels", d.grid.refinement_levels);
      if (grid.size()) discovery.set("grid", std::move(grid));
      ParamTree seeds = ParamTree::object();
      set_if(seeds, "rays", d.facet_seeds.rays);
      if (seeds.size()) discovery.set("facet_seeds", std::move(seeds));
      set_if(discovery, "from_receiver", d.from_receiver);
      if (discovery.size()) tree.set("discovery", std::move(discovery));
      ParamTree diffuse = ParamTree::object();
      set_if(diffuse, "enabled", s.diffuse.enabled);
      set_if(diffuse, "density_per_m2", s.diffuse.density_per_m2);
      set_if(diffuse, "seed", s.diffuse.seed);
      if (diffuse.size()) tree.set("diffuse", std::move(diffuse));
      return tree;
    }

    const char* method_name(MeshMethod method) {
      switch (method) {
        case MeshMethod::none:
          return "";
        case MeshMethod::po:
          return "po";
        case MeshMethod::sbr:
          return "sbr";
        case MeshMethod::scene:
          return "scene";
        case MeshMethod::table:
          return "table";
      }
      return "";
    }

    // The scene's own keys besides the solver's: the surface patch and the anchor rule.
    ParamTree scene_tree(const MeshScene& scene) {
      ParamTree tree = solver_tree(scene.scattering);
      const MeshSurfacePatch& p = scene.surface_patch;
      ParamTree patch = ParamTree::object();
      set_if(patch, "spacing_m", p.spacing_m);
      set_if(patch, "max_extent_m", p.max_extent_m);
      set_if(patch, "update_s", p.update_s);
      set_if(patch, "sea_temperature_c", p.sea_temperature_c);
      set_if(patch, "salinity_psu", p.salinity_psu);
      if (p.roughness)
        patch.set("roughness", *p.roughness == SurfaceRoughness::ament ? "ament" : "miller_brown");
      set_if(patch, "sample_every_pulse", p.sample_every_pulse);
      set_if(patch, "foam_void_fraction", p.foam_void_fraction);
      if (patch.size()) tree.set("surface_patch", std::move(patch));
      set_if(tree, "anchor_max_s", scene.anchor_max_s);
      return tree;
    }

    ParamTree body_tree(const MeshBody& body) {
      ParamTree tree = ParamTree::object();
      tree.set("rotation_center_m", vec3(body.rotation_center_m));
      tree.set("attitude", quat(body.attitude));
      return tree;
    }

    // One `meshes` entry of the scenario.
    ParamTree mesh_entry(const MeshData& data) {
      const Mesh& m = data.value;
      ParamTree entry = ParamTree::object();
      entry.set("mesh", source_tree(data, std::nullopt));
      if (m.body) entry.set("body", body_tree(*m.body));
      if (m.kinematics) {
        entry.set("kinematics", "m" + std::to_string(*m.kinematics));
      } else if (m.placement) {
        entry.set("placement", "o" + std::to_string(*m.placement));
      } else {
        entry.set("position_m", vec3(m.position_m));
        entry.set("velocity_m_s", vec3(m.velocity_m_s));
        entry.set("attitude", quat(m.attitude));
      }
      if (m.terrain_shadow) entry.set("terrain_shadow", true);
      if (m.scattering.method != MeshMethod::none) {
        ParamTree scattering = ParamTree::object();
        scattering.set("method", method_name(m.scattering.method));
        if (m.scattering.method != MeshMethod::scene && m.scattering.method != MeshMethod::table) {
          const ParamTree solver = solver_tree(m.scattering);
          for (const auto& [key, value] : solver.entries()) scattering.set(key, value);
        }
        entry.set("scattering", std::move(scattering));
      }
      return entry;
    }

    // ------------------------------------------------------------------------------------------
    // The checks the params cannot carry.

    bool finite3(const std::array<double, 3>& v) {
      return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
    }
    bool finite4(const std::array<double, 4>& v) {
      return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]) &&
             std::isfinite(v[3]);
    }
    bool finite(const std::optional<double>& value) { return !value || std::isfinite(*value); }

    // A solver's numbers and kinds; the path below `prefix` of the first refusal, or empty.
    std::string unreadable_solver(const MeshScattering& s,
                                  const std::string& prefix,
                                  const char*& message) {
      message = "must be finite";
      if (!std::isfinite(s.max_tile_m)) return prefix + ".max_tile_m";
      if (!finite(s.discovery.coverage_rad)) return prefix + ".discovery.coverage_rad";
      if (!finite(s.diffuse.density_per_m2)) return prefix + ".diffuse.density_per_m2";
      message = "is not an enumerator";
      if (s.method > MeshMethod::table) return prefix + ".method";
      return {};
    }

    // The first solver control of `s` that is set (its key below `scattering`), or empty.
    std::string set_control(const MeshScattering& s) {
      const MeshDiscovery& d = s.discovery;
      const std::pair<bool, const char*> controls[] = {
          {s.max_tile_m != 0, "max_tile_m"},
          {s.shadowing.has_value(), "shadowing"},
          {s.max_chunk_entries.has_value(), "max_chunk_entries"},
          {s.max_bounces.has_value(), "max_bounces"},
          {s.max_paths_per_row.has_value(), "max_paths_per_row"},
          {d.anchors.has_value(), "discovery.anchors"},
          {d.coverage_rad.has_value(), "discovery.coverage_rad"},
          {d.grid.launch_nodes.has_value(), "discovery.grid.launch_nodes"},
          {d.grid.refinement_levels.has_value(), "discovery.grid.refinement_levels"},
          {d.facet_seeds.rays.has_value(), "discovery.facet_seeds.rays"},
          {d.from_receiver.has_value(), "discovery.from_receiver"},
          {s.diffuse.enabled.has_value(), "diffuse.enabled"},
          {s.diffuse.density_per_m2.has_value(), "diffuse.density_per_m2"},
          {s.diffuse.seed.has_value(), "diffuse.seed"}};
      for (const auto& [set, key] : controls)
        if (set) return key;
      return {};
    }

    // Mesh `i`'s numbers, kinds and indices against the other parts; the first refusal's path,
    // or empty.
    std::string unreadable_mesh(const SimulatorConfig& in, std::size_t i, const char*& message) {
      const std::size_t objects = in.terrain ? in.terrain->objects.size() : 0;
      const Mesh& m = in.meshes[i];
      const std::string path = mesh_path(i);
      message = "must be finite";
      if (const std::optional<ProceduralMesh>& p = m.mesh.procedural) {
        for (const double value : {p->width_m,
                                   p->height_m,
                                   p->size_x_m,
                                   p->size_y_m,
                                   p->size_z_m,
                                   p->fold_length_m,
                                   p->plate_width_m,
                                   p->edge_m,
                                   p->radius_m})
          if (!std::isfinite(value)) return path + ".mesh.procedural";
        if (p->shape > MeshShape::sphere) {
          message = "is not an enumerator";
          return path + ".mesh.procedural.shape";
        }
      }
      if (!finite(m.mesh.material_frequency_hz)) return path + ".mesh.material_frequency_hz";
      if (m.body && !finite3(m.body->rotation_center_m)) return path + ".body.rotation_center_m";
      if (m.body && !finite4(m.body->attitude)) return path + ".body.attitude";
      if (!finite3(m.position_m)) return path + ".position_m";
      if (!finite3(m.velocity_m_s)) return path + ".velocity_m_s";
      if (!finite4(m.attitude)) return path + ".attitude";
      message = "must be at most half the largest single-precision value in magnitude";
      for (const double value : m.position_m)
        if (std::abs(value) > kPositionBound) return path + ".position_m";
      message = "must be at most the speed of light in magnitude";
      for (const double value : m.velocity_m_s)
        if (std::abs(value) > kSpeedBound) return path + ".velocity_m_s";
      std::string solver = unreadable_solver(m.scattering, path + ".scattering", message);
      if (!solver.empty()) return solver;
      const bool moved = m.position_m != std::array<double, 3>{0, 0, 0} ||
                         m.velocity_m_s != std::array<double, 3>{0, 0, 0} ||
                         m.attitude != std::array<double, 4>{1, 0, 0, 0};
      message = "a mesh is placed by kinematics or by placement, not by both";
      if (m.kinematics && m.placement) return path + ".placement";
      message =
          "a mesh placed by kinematics or placement takes its pose from it: position_m, "
          "velocity_m_s and attitude keep their defaults";
      if ((m.kinematics || m.placement) && moved) return path + ".position_m";
      message = "indexes no motion model of SimulatorConfig::motions";
      if (m.kinematics && *m.kinematics >= in.motions.size()) return path + ".kinematics";
      message = "indexes no object of Terrain::objects";
      if (m.placement && *m.placement >= objects) return path + ".placement";
      message = "applies only to a mesh placed on a terrain object (placement)";
      if (m.terrain_shadow && !m.placement) return path + ".terrain_shadow";
      message =
          "needs its object to shadow the clutter (TerrainObject::shadow): the terrain clutter "
          "shades meshes only on the objects it binds";
      // NOLINTNEXTLINE(bugprone-unchecked-optional-access): placement implies terrain
      if (m.terrain_shadow && !in.terrain->objects[*m.placement].shadow)
        return path + ".terrain_shadow";
      message = "method scene needs SimulatorConfig::mesh_scene";
      if (m.scattering.method == MeshMethod::scene && !in.mesh_scene)
        return path + ".scattering.method";
      message = "method table needs MeshSource::table, a scattering-center table";
      if (m.scattering.method == MeshMethod::table && m.mesh.table.empty())
        return path + ".scattering.method";
      message = "a mesh with MeshSource::table is scattered by method table, which reads the table";
      if (m.scattering.method != MeshMethod::table && !m.mesh.table.empty())
        return path + ".scattering.method";
      return {};
    }

    // The scene's numbers, kinds and parts; the first refusal's path, or empty.
    std::string unreadable_scene(const SimulatorConfig& in, const char*& message) {
      if (in.mesh_scene) {
        const MeshScene& scene = *in.mesh_scene;
        std::string solver = unreadable_solver(scene.scattering, "mesh_scene.scattering", message);
        if (!solver.empty() && solver != "mesh_scene.scattering.method") return solver;
        message = "must be finite";
        const MeshSurfacePatch& p = scene.surface_patch;
        for (const auto& [value, key] : {std::pair{&p.spacing_m, "spacing_m"},
                                         std::pair{&p.max_extent_m, "max_extent_m"},
                                         std::pair{&p.update_s, "update_s"},
                                         std::pair{&p.sea_temperature_c, "sea_temperature_c"},
                                         std::pair{&p.salinity_psu, "salinity_psu"},
                                         std::pair{&p.foam_void_fraction, "foam_void_fraction"}})
          if (!finite(*value)) return std::string("mesh_scene.surface_patch.") + key;
        if (!finite(scene.anchor_max_s)) return "mesh_scene.anchor_max_s";
        message = "is not an enumerator";
        if (scene.surface > MeshSurface::sea) return "mesh_scene.surface";
        if (p.roughness && *p.roughness > SurfaceRoughness::ament)
          return "mesh_scene.surface_patch.roughness";
        message = "surface terrain needs SimulatorConfig::terrain";
        if (scene.surface == MeshSurface::terrain && !in.terrain) return "mesh_scene.surface";
        message = "surface sea needs SimulatorConfig::sea";
        if (scene.surface == MeshSurface::sea && !in.sea) return "mesh_scene.surface";
        message = "needs at least one mesh with method scene";
        if (std::none_of(in.meshes.begin(), in.meshes.end(), [](const Mesh& m) {
              return m.scattering.method == MeshMethod::scene;
            }))
          return "mesh_scene";
        message = "must be above 0";
        if (scene.anchor_max_s && !(*scene.anchor_max_s > 0)) return "mesh_scene.anchor_max_s";
      }
      return {};
    }

    // The hulls, the meshes that do not scatter (each a hull, a terrain shadow or a wake vessel)
    // and the objects that do not shadow; the first refusal's path, or empty.
    std::string unreadable_links(const SimulatorConfig& in, const char*& message) {
      const std::size_t objects = in.terrain ? in.terrain->objects.size() : 0;
      if (in.sea)
        for (std::size_t j = 0; j < in.sea->hulls.size(); ++j) {
          const std::string path = "sea.hulls[" + std::to_string(j) + "]";
          message = "indexes no mesh of SimulatorConfig::meshes";
          if (in.sea->hulls[j] >= in.meshes.size()) return path;
          message = "names a hull twice";
          for (std::size_t k = 0; k < j; ++k)
            if (in.sea->hulls[k] == in.sea->hulls[j]) return path;
        }
      for (std::size_t i = 0; i < in.meshes.size(); ++i) {
        const Mesh& m = in.meshes[i];
        const bool hull = in.sea && std::find(in.sea->hulls.begin(), in.sea->hulls.end(), i) !=
                                        in.sea->hulls.end();
        const bool vessel =
            in.wakes && std::any_of(in.wakes->vessels.begin(),
                                    in.wakes->vessels.end(),
                                    [&](const WakeVessel& v) { return v.mesh == i; });
        message =
            "a mesh without scattering must be a sea hull (Sea::hulls) or shade the terrain "
            "clutter (terrain_shadow), or be a wake vessel (Wakes::vessels)";
        if (m.scattering.method == MeshMethod::none && !hull && !vessel && !m.terrain_shadow)
          return mesh_path(i);
      }
      if (in.terrain)
        for (std::size_t k = 0; k < objects; ++k) {
          if (in.terrain->objects[k].shadow) continue;
          const bool placed = std::any_of(in.meshes.begin(), in.meshes.end(), [&](const Mesh& m) {
            return m.placement && *m.placement == k;
          });
          message = "an object that does not shadow the clutter (shadow false) must place a mesh";
          if (!placed) return "terrain.objects[" + std::to_string(k) + "]";
        }
      return {};
    }

    // Each mesh's, the scene's and the links' rules, then the solver controls a mesh takes none
    // of, in that order; the first refusal's path, or empty.
    std::string unreadable(const SimulatorConfig& in, const char*& message) {
      for (std::size_t i = 0; i < in.meshes.size(); ++i) {
        std::string path = unreadable_mesh(in, i, message);
        if (!path.empty()) return path;
      }
      std::string path = unreadable_scene(in, message);
      if (path.empty()) path = unreadable_links(in, message);
      if (!path.empty()) return path;
      // A mesh with method scene takes its solver controls from mesh_scene, and one that does
      // not scatter takes none: a control set on either would be ignored.
      for (std::size_t i = 0; i < in.meshes.size(); ++i) {
        const MeshScattering& s = in.meshes[i].scattering;
        if (s.method != MeshMethod::scene && s.method != MeshMethod::none &&
            s.method != MeshMethod::table)
          continue;
        const std::string control = set_control(s);
        message = s.method == MeshMethod::scene
                      ? "a mesh with method scene takes its controls from mesh_scene"
                  : s.method == MeshMethod::table
                      ? "a mesh with method table takes no solver controls: its table holds the "
                        "scattering"
                      : "a mesh that does not scatter (method none) takes no solver controls";
        if (!control.empty()) return mesh_path(i) + ".scattering." + control;
      }
      return {};
    }

    // The first space-separated word of `text`; `text` keeps what follows it. Commas and colons
    // that end the word are dropped.
    std::string_view next_word(std::string_view& text) {
      const std::size_t end = text.find(' ');
      std::string_view first = text.substr(0, end);
      text = end == std::string_view::npos ? std::string_view() : text.substr(end + 1);
      while (!first.empty() && (first.back() == ',' || first.back() == ':')) first.remove_suffix(1);
      return first;
    }

    // Whether `word` (its part before the first '.') is a solver key below `parent` (empty: the
    // solver's own keys).
    bool solver_key(std::string_view parent, std::string_view word) {
      static constexpr std::array<std::pair<std::string_view, std::string_view>, 16> kKeys{
          {{"", "max_tile_m"},
           {"", "shadowing"},
           {"", "max_chunk_entries"},
           {"", "max_bounces"},
           {"", "max_paths_per_row"},
           {"", "discovery"},
           {"", "diffuse"},
           {"discovery", "anchors"},
           {"discovery", "coverage_rad"},
           {"discovery", "grid"},
           {"discovery", "facet_seeds"},
           {"discovery", "from_receiver"},
           {"discovery", "refinement_levels"},
           {"grid", "launch_nodes"},
           {"grid", "refinement_levels"},
           {"facet_seeds", "rays"}}};
      const std::string_view head = word.substr(0, word.find('.'));
      return std::any_of(kKeys.begin(), kKeys.end(), [&](const auto& key) {
        return key.first == parent && key.second == head;
      });
    }

    /**
     * The typed field a complex-scene model's message names, below `prefix` (the mesh, "meshes[i]",
     * or "mesh_scene"): "complex scene mesh <key> ..." as <prefix>.mesh.<key>, "complex scene
     * procedural ..." as <prefix>.mesh.procedural, "complex scene body ..." as <prefix>.body (and
     * its attitude), "complex scene solver <keys> ..." as <prefix>.scattering.<keys> (a mesh) or
     * mesh_scene.scattering.<keys>, "complex scene surface_patch.<key> ..." as
     * mesh_scene.surface_patch.<key>; `fallback` otherwise.
     */
    std::string mesh_field(std::string_view message,
                           std::string_view prefix,
                           std::string_view fallback) {
      const std::string base(prefix);
      // The loaders name themselves ("load_obj: face index out of range").
      if (message.starts_with("load_material_map")) return base + ".mesh.material_map";
      if (message.starts_with("load_materials")) return base + ".mesh.materials";
      if (message.starts_with("load_obj")) return base + ".mesh.obj";
      std::string_view rest = message;
      if (next_word(rest) != "complex" || next_word(rest) != "scene") return std::string(fallback);
      const std::string_view kind = next_word(rest);
      if (kind == "mesh") {
        // The resolution of the labels names the file it fails in ("complex scene mesh: an OBJ
        // usemtl label has no entry in material_map", "... has no entry in the materials file").
        if (message.starts_with("complex scene mesh:")) {
          if (message.find("material_map") != std::string_view::npos)
            return base + ".mesh.material_map";
          if (message.find("materials") != std::string_view::npos) return base + ".mesh.materials";
        }
        const std::string_view key = next_word(rest);
        for (const std::string_view known :
             {"obj", "table", "materials", "material_map", "material_frequency_hz", "id"})
          if (key == known) return base + ".mesh." + std::string(key);
        return base + ".mesh";
      }
      if (kind == "procedural") return base + ".mesh.procedural";
      if (kind == "body") {
        return next_word(rest) == "attitude" ? base + ".body.attitude" : base + ".body";
      }
      if (kind.starts_with("surface_patch")) return "mesh_scene." + std::string(kind);
      if (kind == "scene_sbr") {
        if (next_word(rest) == "anchor_max_s") return "mesh_scene.anchor_max_s";
        return std::string(fallback);
      }
      if (kind == "solver") {
        // The key and its nested keys ("discovery grid launch_nodes"); a list of keys names the
        // solver.
        std::string field = base + ".scattering";
        if (message.find(" are only used by") != std::string_view::npos) return field;
        std::string_view parent;
        for (std::string_view word = next_word(rest); solver_key(parent, word);
             word = next_word(rest)) {
          // "discovery refinement_levels" is the grid's.
          if (parent == "discovery" && word == "refinement_levels") field += ".grid";
          field += "." + std::string(word);
          parent = word;
        }
        return field;
      }
      return std::string(fallback);
    }
  }  // namespace

  bool complex_scene_available() noexcept {
#if defined(CURF_SIMULATOR_COMPLEX_SCENE)
    return complex_scene::kSolversBuilt;
#else
    return false;
#endif
  }

  bool scatterer_tables_available() noexcept {
#if defined(CURF_SIMULATOR_COMPLEX_SCENE)
    return true;
#else
    return false;
#endif
  }

  Status register_complex_scene(Registry& registry) noexcept {
#if defined(CURF_SIMULATOR_COMPLEX_SCENE)
    Status status = complex_scene::register_mesh_model(registry);
    if (is_ok(status)) status = complex_scene::register_mechanisms(registry);
    if (is_ok(status)) status = complex_scene::register_scene_mechanism(registry);
    return status;
#else
    (void)registry;
    return unsupported("the complex scene is not built in");
#endif
  }

  void mesh_sections(const ConfigData& config, ParamTree& root) {
    if (!config.meshes.empty()) {
      ParamTree section = ParamTree::object();
      for (std::size_t i = 0; i < config.meshes.size(); ++i)
        section.set(mesh_name(i), mesh_entry(config.meshes[i]));
      root.set("meshes", std::move(section));
    }
    if (config.mesh_scene) {
      ParamTree scene = scene_tree(*config.mesh_scene);
      if (config.mesh_scene->surface != MeshSurface::none) {
        ParamTree ordered = ParamTree::object();
        ordered.set("surface",
                    config.mesh_scene->surface == MeshSurface::terrain ? "terrain" : "sea");
        for (const auto& [key, value] : scene.entries()) ordered.set(key, value);
        scene = std::move(ordered);
      }
      root.set("mesh_scene", std::move(scene));
    }
  }

  bool file_stamp(const std::string& path,
                  std::uintmax_t& size,
                  std::int64_t& modified_ns,
                  std::uintmax_t& inode) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) return false;
    size = std::filesystem::file_size(path, error);
    if (error) return false;
    const std::filesystem::file_time_type time = std::filesystem::last_write_time(path, error);
    if (error) return false;
    modified_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count();
    struct stat status {};
    if (::stat(path.c_str(), &status) != 0) return false;
    inode = static_cast<std::uintmax_t>(status.st_ino);
    return true;
  }

  std::string absolute_path(std::string_view path) {
    if (path.empty()) return {};
    std::error_code error;
    const std::filesystem::path result =
        std::filesystem::absolute(std::filesystem::path(path), error);
    return error ? std::string(path) : result.lexically_normal().string();
  }

  namespace {
#if defined(CURF_SIMULATOR_COMPLEX_SCENE)
    // The model's own reading of one mesh and its mechanism, and the tiles' bounding sphere;
    // false with `error` filled on a refusal.
    Status model_check(MeshData& data, std::size_t index, double carrier_hz, config::Error& error) {
      const std::string path = mesh_path(index);
      ParamTree params = ParamTree::object();
      params.set("epoch_gps_ns", std::int64_t{0});
      params.set("mesh", source_tree(data, carrier_hz));
      if (data.value.body) params.set("body", body_tree(*data.value.body));
      std::optional<complex_scene::MeshModel> model;
      try {
        model.emplace(params.view());
      } catch (const ParamError& refusal) {
        const std::string_view text = refusal.message ? refusal.message : "";
        // Without material_frequency_hz the materials are read at the carrier.
        std::string field = mesh_field(text, path, path + ".mesh");
        if (field == path + ".mesh.material_frequency_hz" && !data.value.mesh.material_frequency_hz)
          field = "waveform.carrier_hz";
        refuse(error, field, std::string(text));
        return invalid("a Simulator input is outside its range");
      } catch (const Status& status) {
        refuse(error, path + ".mesh", status.message ? status.message : "");
        return status.code == StatusCode::out_of_memory
                   ? failure(StatusCode::out_of_memory, "the Simulator is out of memory")
                   : invalid("a Simulator input is outside its range");
      }
      const MeshMethod method = data.value.scattering.method;
      if (method == MeshMethod::table) {
        // The mechanism's sphere: around every center and the mesh origin.
        if (const std::shared_ptr<const complex_scene::LoadedTable>& table = model->table()) {
          data.center_m = {table->center_m.x, table->center_m.y, table->center_m.z};
          data.radius_m = table->radius_m;
          data.sphere = true;
          // Held for as long as this configuration is, so rebuilt pipelines share them (setup()
          // runs on the Simulator's device).
          std::shared_ptr<const complex_scene::DeviceTable> device;
          const Status uploaded = complex_scene::device_scatterer_table(table, device);
          if (!is_ok(uploaded)) {
            refuse(error, path + ".mesh.table", uploaded.message ? uploaded.message : "");
            return uploaded.code == StatusCode::out_of_memory
                       ? failure(StatusCode::out_of_memory, "the Simulator is out of memory")
                       : uploaded;
          }
          data.table_host = table;
          data.table_device = std::move(device);
        }
        return success();
      }
      if (method != MeshMethod::po && method != MeshMethod::sbr) return success();
      if constexpr (!complex_scene::kSolversBuilt) {
        // Built without the OptiX headers: only tables scatter.
        refuse(error,
               path + ".scattering.method",
               complex_scene::solvers_unavailable(
                   method == MeshMethod::sbr ? "curf.complex_scene.sbr" : "curf.complex_scene.po"));
        return unsupported("this build has no PO or SBR solver");
      }
      ParamTree solver = solver_tree(data.value.scattering);
      // The tile plan does not depend on the polarization, which the scenario derives from the
      // antennas; the solver requires one.
      solver.set("polarization", "hh");
      try {
        const complex_scene::SolverSettings settings(solver.view(),
                                                     method == MeshMethod::sbr
                                                         ? complex_scene::SolverMethod::sbr
                                                         : complex_scene::SolverMethod::po);
        complex_scene::MeshCarrierScene tiles;
        const Status planned = tiles.plan(*model, settings, complex_scene::MeshCarrierUse::alone);
        if (!is_ok(planned)) {
          refuse(error, path, planned.message ? planned.message : "");
          if (planned.code == StatusCode::out_of_memory)
            return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
          // The planner's limits stay work_limit, as the scenario's pipeline reports them.
          return planned.code == StatusCode::work_limit
                     ? failure(StatusCode::work_limit, "a mesh exceeds the complex scene's limits")
                     : invalid("a Simulator input is outside its range");
        }
        // The mechanism's sphere: the center of the box of the tile centroids, and the largest
        // distance from it (MeshCarrierScene::plan).
        if (!tiles.tiles().empty()) {
          Vec3 lowest{}, highest{};
          bool first = true;
          for (const complex_scene::PoTileGeometry& tile : tiles.tiles()) {
            const Vec3 centroid{tile.centroid_m.x, tile.centroid_m.y, tile.centroid_m.z};
            for (std::size_t j = 0; j < 3; ++j) {
              lowest[j] = first ? centroid[j] : std::min(lowest[j], centroid[j]);
              highest[j] = first ? centroid[j] : std::max(highest[j], centroid[j]);
            }
            first = false;
          }
          for (std::size_t j = 0; j < 3; ++j) data.center_m[j] = (lowest[j] + highest[j]) * 0.5;
          data.radius_m = tiles.bounding_radius_m();
          data.sphere = true;
        }
      } catch (const ParamError& refusal) {
        const std::string_view text = refusal.message ? refusal.message : "";
        refuse(error, mesh_field(text, path, path + ".scattering"), std::string(text));
        return invalid("a Simulator input is outside its range");
      }
      return success();
    }

    Status scene_check(const MeshScene& scene, config::Error& error) {
#if !CURF_COMPLEX_SCENE_SOLVERS
      // Built without the OptiX headers: no scene solver.
      (void)scene;
      refuse(error,
             "mesh_scene",
             complex_scene::solvers_unavailable("curf.complex_scene.scene_sbr"));
      return unsupported("this build has no scene solver");
#else
      ParamTree params = scene_tree(scene);
      params.set("polarization", "hh");  // derived from the antennas later; not checked here
      try {
        complex_scene::SolverSettings settings(params.view(), complex_scene::SolverMethod::sbr);
        if (scene.surface != MeshSurface::none) settings.use_surface_defaults();
        const complex_scene::SurfacePatchSettings patch(params.view());
        (void)patch;
      } catch (const ParamError& refusal) {
        const std::string_view text = refusal.message ? refusal.message : "";
        refuse(error, mesh_field(text, "mesh_scene", "mesh_scene"), std::string(text));
        return invalid("a Simulator input is outside its range");
      }
      if (scene.surface == MeshSurface::none &&
          (scene.surface_patch.spacing_m || scene.surface_patch.max_extent_m ||
           scene.surface_patch.update_s || scene.surface_patch.sea_temperature_c ||
           scene.surface_patch.salinity_psu || scene.surface_patch.roughness ||
           scene.surface_patch.sample_every_pulse || scene.surface_patch.foam_void_fraction)) {
        refuse(error, "mesh_scene.surface_patch", "applies only with a surface");
        return invalid("a Simulator input is outside its range");
      }
      return success();
#endif
    }
#endif
  }  // namespace

  Status own_meshes(const SimulatorConfig& in, ConfigData& config, config::Error& error) noexcept {
    try {
      const char* message = "";
      if (!complex_scene_available()) {
        // Built without the OptiX headers: scatterer tables run; meshes for the PO, SBR and
        // scene solvers, mesh_scene and sea hulls need the ray tracer. A mesh that names a
        // table is left to the checks below, which refuse a table with any other method.
        bool solver_mesh = false;
        for (const Mesh& mesh : in.meshes)
          solver_mesh = solver_mesh ||
                        (mesh.scattering.method != MeshMethod::table && mesh.mesh.table.empty());
        const char* part = solver_mesh                        ? "meshes"
                           : in.mesh_scene                    ? "mesh_scene"
                           : in.sea && !in.sea->hulls.empty() ? "sea.hulls"
                                                              : nullptr;
        if (part != nullptr) {
          refuse(error,
                 part,
                 "needs the complex scene's ray tracer and solvers, which this build lacks (it "
                 "was built without the OptiX headers); scatterer tables (method table) run");
          return unsupported("the Simulator does not support this request");
        }
      }
      const std::string path = unreadable(in, message);
      if (!path.empty()) {
        refuse(error, path, message);
        return invalid("a Simulator input is outside its range");
      }
      std::vector<MeshData> meshes;
      meshes.reserve(in.meshes.size());
      for (std::size_t i = 0; i < in.meshes.size(); ++i) {
        MeshData& data = meshes.emplace_back();
        data.value = in.meshes[i];
        data.obj = absolute_path(in.meshes[i].mesh.obj);
        data.materials = absolute_path(in.meshes[i].mesh.materials);
        data.material_map = absolute_path(in.meshes[i].mesh.material_map);
        data.table = absolute_path(in.meshes[i].mesh.table);
        data.value.mesh.obj = data.value.mesh.materials = data.value.mesh.material_map =
            data.value.mesh.table = {};
        for (const auto& [file, key] : {std::pair{&data.obj, "obj"},
                                        std::pair{&data.table, "table"},
                                        std::pair{&data.materials, "materials"},
                                        std::pair{&data.material_map, "material_map"}}) {
          if (file->empty()) continue;
          MeshFile& entry = data.files.emplace_back();
          entry.field = mesh_path(i) + ".mesh." + key;
          entry.path = *file;
          if (!file_stamp(entry.path, entry.size, entry.modified_ns, entry.inode)) {
            refuse(error, entry.field, "is not a readable regular file: " + entry.path);
            return invalid("a Simulator input is outside its range");
          }
        }
      }
#if defined(CURF_SIMULATOR_COMPLEX_SCENE)
      for (std::size_t i = 0; i < meshes.size(); ++i) {
        const Status status = model_check(meshes[i], i, in.waveform.carrier_hz, error);
        if (!is_ok(status)) return status;
      }
      if (in.mesh_scene) {
        const Status status = scene_check(*in.mesh_scene, error);
        if (!is_ok(status)) return status;
      }
#endif
      config.meshes = std::move(meshes);
      config.mesh_scene = in.mesh_scene;
      return success();
    } catch (const std::bad_alloc&) {
      refuse(error, "", "out of memory");
      return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
    } catch (...) {
      refuse(error, "", "unexpected failure");
      return failure(StatusCode::internal, "unexpected Simulator failure");
    }
  }

  Status check_meshes(const ConfigData& config, config::Error& error) noexcept {
    try {
      if (config.meshes.empty()) return success();
      // Table targets are per-transmission points, which synthesis's look-back check covers.
      const bool look_back =
          std::any_of(config.meshes.begin(), config.meshes.end(), [](const MeshData& mesh) {
            return mesh.value.scattering.method != MeshMethod::table;
          });
      if (look_back && config.mode != Mode::fmcw && config.timing.value.history_pulses > 0) {
        refuse(error,
               "timing.history_pulses",
               "must be 0 with meshes other than method table: the complex-scene mechanisms "
               "po, sbr and scene refuse look-back transmissions");
        return invalid("a Simulator input is outside its range");
      }
      if (look_back && config.mode == Mode::fmcw && config.ramp.value.history_ramps > 0) {
        refuse(error,
               "ramp.history_ramps",
               "must be 0 with meshes other than method table: the complex-scene mechanisms "
               "po, sbr and scene refuse look-back transmissions");
        return invalid("a Simulator input is outside its range");
      }
      for (const MeshData& mesh : config.meshes)
        for (const MeshFile& file : mesh.files) {
          std::uintmax_t size = 0, inode = 0;
          std::int64_t modified_ns = 0;
          if (!file_stamp(file.path, size, modified_ns, inode) || size != file.size ||
              modified_ns != file.modified_ns || inode != file.inode) {
            refuse(error,
                   file.field,
                   "changed since setup() (" + file.path +
                       "): a mesh's files must stay as setup() read them while the Simulator "
                       "builds pipelines from them");
            return invalid("a Simulator input is outside its range");
          }
        }
      return success();
    } catch (const std::bad_alloc&) {
      refuse(error, "", "out of memory");
      return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
    } catch (...) {
      refuse(error, "", "unexpected failure");
      return failure(StatusCode::internal, "unexpected Simulator failure");
    }
  }

  namespace {
    // The rotation matrix of [w, x, y, z] divided by its norm (the mesh model's).
    void rotation_of(const std::array<double, 4>& q, double (&r)[3][3]) {
      const double length = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
      const double w = q[0] / length, x = q[1] / length, y = q[2] / length, z = q[3] / length;
      r[0][0] = 1 - 2 * (y * y + z * z);
      r[0][1] = 2 * (x * y - w * z);
      r[0][2] = 2 * (x * z + w * y);
      r[1][0] = 2 * (x * y + w * z);
      r[1][1] = 1 - 2 * (x * x + z * z);
      r[1][2] = 2 * (y * z - w * x);
      r[2][0] = 2 * (x * z - w * y);
      r[2][1] = 2 * (y * z + w * x);
      r[2][2] = 1 - 2 * (x * x + y * y);
    }

    // The scene position of the mesh-frame point `local` of mesh `data` whose body is at
    // `position` with `attitude`: R(attitude) R_body (local - rotation center) + position. A
    // mesh on a seakeeping model without a body rotates about the hull's center of gravity, as
    // the scenario gives it.
    Vec3 posed(const ConfigData& config,
               const MeshData& data,
               const Vec3& position,
               const Quat& attitude,
               const Vec3& local) {
      double body[3][3], mesh[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
      rotation_of(attitude, body);
      Vec3 center{0, 0, 0};
      if (data.value.body) {
        rotation_of(data.value.body->attitude, mesh);
        center = data.value.body->rotation_center_m;
      } else if (const std::optional<std::size_t> motion = data.value.kinematics;
                 motion && *motion < config.motions.size() &&
                 config.motions[*motion].value.kind == MotionKind::seakeeping) {
        center = config.motions[*motion].value.seakeeping.hull.center_of_gravity_m;
      }
      Vec3 result{};
      for (std::size_t i = 0; i < 3; ++i) {
        double value = 0;
        for (std::size_t j = 0; j < 3; ++j) {
          const double turn =
              body[i][0] * mesh[0][j] + body[i][1] * mesh[1][j] + body[i][2] * mesh[2][j];
          value += turn * (local[j] - center[j]);
        }
        result[i] = position[i] + value;
      }
      return result;
    }
  }  // namespace

  std::uint64_t scatterer_table_uploads() noexcept {
#if defined(CURF_SIMULATOR_COMPLEX_SCENE)
    return complex_scene::scatterer_table_uploads();
#else
    return 0;
#endif
  }

  Status check_mesh_geometry(const ConfigData& config,
                             const DwellIdentity& identity,
                             config::Error& error) noexcept {
    try {
      if (config.meshes.empty() || config.receiver_platform) return success();
      // The transmit phase centers of the platform at each transmit time (seconds after the
      // dwell's epoch): every pulse, in every mode.
      std::vector<double> times;
      std::vector<std::vector<Vec3>> centers;
      const bool frequency = frequency_domain(config);
      if (frequency) {
        std::vector<FdPose> poses;
        std::size_t outside = 0;
        if (!is_ok(fd_platform_poses(config, identity, poses, outside))) return success();
        times = fd_pulse_times(config);
        for (const FdPose& pose : poses) centers.push_back({pose.position_m});
      } else {
        transmit_centers(config, identity, times, centers);
      }
      const Epoch origin = identity.motion_origin.value_or(identity.epoch);
      const double base_s = static_cast<double>(identity.epoch.gps_ns - origin.gps_ns) * 1e-9;
      const std::array<double, 2> support = fd_delay_support(config);
      for (std::size_t i = 0; i < config.meshes.size(); ++i) {
        const MeshData& data = config.meshes[i];
        if (!data.sphere || data.value.placement) continue;
        for (std::size_t p = 0; p < times.size() && p < centers.size(); ++p) {
          Vec3 position{};
          Quat attitude{};
          if (const std::optional<std::size_t> motion = data.value.kinematics) {
            motion_pose(config, identity, *motion, times[p], position, attitude);
          } else {
            const double elapsed_s = base_s + times[p];
            for (std::size_t j = 0; j < 3; ++j)
              position[j] = data.value.position_m[j] + elapsed_s * data.value.velocity_m_s[j];
            attitude = data.value.attitude;
          }
          const Vec3 center = posed(config, data, position, attitude, data.center_m);
          const double largest =
              std::max({std::abs(center[0]), std::abs(center[1]), std::abs(center[2])});
          // complex_scene::checked_radius_m: the radius with a 1e-12 relative slack.
          const double radius = data.radius_m + 1e-12 * (data.radius_m + largest + 1.0);
          const bool inside =
              std::any_of(centers[p].begin(), centers[p].end(), [&](const Vec3& tx) {
                return !(std::hypot(center[0] - tx[0], center[1] - tx[1], center[2] - tx[2]) >
                         radius);
              });
          if (inside) {
            refuse(error,
                   mesh_path(i),
                   "a transmit phase center of the radar is within the sphere around the mesh's "
                   "tiles at transmit " +
                       std::to_string(p) +
                       ": the complex-scene mechanism needs every tile's legs above 0");
            return invalid("a mesh is within reach of the radar");
          }
          if (!frequency) continue;
          const Vec3& tx = centers[p].front();
          const fd_sar::Row row{tx, tx, config.sar.scene_reference_m, Vec3{}, Vec3{}};
          if (!is_ok(fd_sar::validate_sphere(row, center, radius, support[0], support[1]))) {
            refuse(error,
                   mesh_path(i),
                   "the sphere around the mesh's tiles leaves sar.delay_support_s at pulse " +
                       std::to_string(p));
            return invalid("a mesh's delays leave the declared support");
          }
        }
      }
      return success();
    } catch (const std::bad_alloc&) {
      refuse(error, "", "out of memory");
      return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
    }
  }

  namespace {
    // A decimal index at the start of `text`, and what follows it.
    bool index_of(std::string_view text, std::size_t& index, std::string_view& rest) {
      std::size_t digits = 0;
      index = 0;
      while (digits < text.size() && digits < 18 && text[digits] >= '0' && text[digits] <= '9')
        index = index * 10 + static_cast<std::size_t>(text[digits++] - '0');
      rest = text.substr(digits);
      return digits > 0 &&
             (rest.empty() || rest.front() == '.' || rest.front() == '[' || rest.front() == '_');
    }

    // A mesh entry's scenario key below "$.meshes.m<i>" as the typed field: the solver's keys
    // move below `scattering` unchanged, the pose keys stay, `placement` and `kinematics` too.
    std::string mesh_key(std::size_t index, std::string_view rest) {
      return mesh_path(index) + std::string(rest);
    }
  }  // namespace

  std::string mesh_scenario_path(std::string_view path, const ConfigData& config) {
    std::size_t index = 0;
    std::string_view rest;
    constexpr std::string_view kMesh = "$.meshes.m", kObject = "$.terrain.objects.o",
                               kScene = "$.mesh_scene", kHulls = "$.sea.hulls";
    if (path.starts_with(kMesh) && index_of(path.substr(kMesh.size()), index, rest) &&
        index < config.meshes.size() && !rest.starts_with("_"))
      return mesh_key(index, rest);
    if (path == "$.meshes") return "meshes";
    if (path.starts_with(kObject) && index_of(path.substr(kObject.size()), index, rest) &&
        config.terrain && index < config.terrain->objects.size() && !rest.starts_with("_"))
      return "terrain.objects[" + std::to_string(index) + "]" + std::string(rest);
    if (path.starts_with(kScene)) {
      const std::string_view key = path.substr(kScene.size());
      if (key.empty() || key == ".surface") return "mesh_scene" + std::string(key);
      if (key.starts_with(".surface_patch") || key.starts_with(".anchor_max_s"))
        return "mesh_scene" + std::string(key);
      return "mesh_scene.scattering" + std::string(key);
    }
    if (path.starts_with(kHulls)) return "sea.hulls" + std::string(path.substr(kHulls.size()));
    return {};
  }

  std::string mesh_pipeline_path(std::string_view path,
                                 const ConfigData& config,
                                 std::string_view message) {
    std::size_t index = 0;
    std::string_view rest;
    constexpr std::string_view kMesh = "$.models.mesh_m", kObject = "$.models.terrain_object_o",
                               kScene = "$.models.mesh_scene";
    if (path.starts_with(kMesh) && index_of(path.substr(kMesh.size()), index, rest) &&
        index < config.meshes.size()) {
      std::string base = mesh_path(index);
      // mesh_m<i>: its params `mesh` and `body`; mesh_m<i>_po or _sbr: its scattering;
      // mesh_m<i>_motion: its linear pose.
      std::string_view below = rest;
      std::string part;
      if (below.starts_with("_po") || below.starts_with("_sbr") || below.starts_with("_table")) {
        below.remove_prefix(below.starts_with("_po") ? 3 : below.starts_with("_sbr") ? 4 : 6);
        part = ".scattering";
      } else if (below.starts_with("_motion")) {
        return base;
      }
      std::string named = mesh_field(message, base, "");
      if (!named.empty()) return named;
      if (below.starts_with(".params")) return base + part + std::string(below.substr(7));
      return base + part;
    }
    if (path.starts_with(kObject) && index_of(path.substr(kObject.size()), index, rest) &&
        config.terrain && index < config.terrain->objects.size()) {
      std::string base = "terrain.objects[" + std::to_string(index) + "]";
      if (rest.starts_with(".params")) return base + std::string(rest.substr(7));
      return base;
    }
    if (path.starts_with(kScene) && config.mesh_scene) {
      std::string named = mesh_field(message, "mesh_scene", "");
      if (!named.empty()) return named;
      std::string_view below = path.substr(kScene.size());
      if (!below.starts_with(".params")) return "mesh_scene";
      below.remove_prefix(7);
      if (below.empty()) return "mesh_scene";
      if (below.starts_with(".surface_patch") || below.starts_with(".anchor_max_s"))
        return "mesh_scene" + std::string(below);
      return "mesh_scene.scattering" + std::string(below);
    }
    return {};
  }
}  // namespace curf::simulator_detail
