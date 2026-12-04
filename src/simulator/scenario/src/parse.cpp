// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Reads and validates a scenario and applies its defaults.
 *
 * Every scenario key is read here exactly once; Reader::finish() rejects the
 * rest. Blocks documented as model or stage params (waveform, antennas,
 * array, synthesis, processing steps, receiver effect values) are copied as
 * authored and validated by the composer against the registered schema.
 */
#include <algorithm>
#include <cmath>
#include <curf/simulator/runtime/planning.hpp>
#include <filesystem>
#include <iterator>
#include <string_view>

#include "radio/ddm_code.hpp"
#include "spec.hpp"

namespace curf::scenario_detail {
  namespace {
    // Execution RNG key and Swerling seed used by the PD and FMCW examples.
    constexpr const char* kDefaultRng[2] = {"0x672fd13a5ac2114f", "0x08bb6c7399fc3bfd"};
    constexpr std::int64_t kDefaultRcsSeed = 42;
    constexpr std::int64_t kDefaultProvenanceHash = 0x1234;
    constexpr std::int64_t kDefaultRadarId = 7;
    // curf.land_clutter.clutter's own max_patches default;
    // the expansion always writes it, so the model and the work-limit bound agree.
    constexpr std::int64_t kDefaultMaxPatches = 100000;

    // Rejects a key that exists only for another mode or domain.
    void forbid(Reader& reader, std::string_view key, const char* reason) {
      if (reader.has(key)) reject(reader.path(key), reason);
    }

    // Copies a mapping without the keys the scenario itself interprets.
    Node without(const Node& block, std::initializer_list<std::string_view> keys) {
      Node result = Node::map();
      for (const std::pair<std::string, Node>& entry : block.entries()) {
        bool skipped = false;
        for (const std::string_view key : keys) skipped = skipped || entry.first == key;
        if (!skipped) result.set(entry.first, entry.second);
      }
      return result;
    }

    Target parse_target(const Params& value, const std::string& path) {
      Reader reader(value, path);
      Target target;
      target.id = reader.count("id", 1);
      target.position_m = reader.vector3("position_m");
      target.velocity_m_s = reader.vector3("velocity_m_s", {0, 0, 0});
      target.kinematics = reader.text("kinematics", "");
      target.rcs_sqm = reader.number("rcs_sqm", 1);
      target.fluctuation =
          reader.choice("fluctuation",
                        {"swerling_0", "swerling_1", "swerling_2", "swerling_3", "swerling_4"},
                        "");
      if (const Params* coefficient = reader.find("coefficient")) {
        const ParamList parts = list_value(*coefficient, reader.path("coefficient"));
        if (parts.size != 2) reject(reader.path("coefficient"), "expected [real, imaginary]");
        target.coefficient = Node::from_params(*coefficient, reader.path("coefficient"));
      }
      if (std::optional<Reader> lobe = reader.optional_child("forward_scatter")) {
        target.silhouette_area_m2 = lobe->positive("silhouette_area_m2");
        lobe->finish();
      }
      reader.finish();
      return target;
    }

    // Targets are optional when the scenario has clutter, terrain or a sea; a target-free scene
    // has no point-target models, so their settings are refused.
    Scene parse_scene(std::optional<Reader> section, bool clutter) {
      Scene scene;
      scene.rcs_seed = kDefaultRcsSeed;
      if (!section) {
        if (!clutter) reject("$.scene", "required key is missing");
        return scene;
      }
      Reader& reader = *section;
      const std::string targets_path = reader.path("targets");
      if (clutter && !reader.has("targets")) {
        for (const std::string_view key : {"target_capacity", "rcs_seed"})
          if (reader.has(key)) reject(reader.path(key), "applies only with targets");
        reader.finish();
        return scene;
      }
      const ParamList targets = list_value(reader.get("targets"), targets_path);
      if (!targets.size) {
        if (!clutter) reject(targets_path, "at least one target or a clutter section is required");
        for (const std::string_view key : {"target_capacity", "rcs_seed"})
          if (reader.has(key)) reject(reader.path(key), "applies only with targets");
      }
      for (std::size_t i = 0; i < targets.size; ++i)
        scene.targets.push_back(
            parse_target(targets.data[i], targets_path + "[" + std::to_string(i) + "]"));
      if (reader.has("target_capacity"))
        scene.target_capacity =
            reader.count("target_capacity", static_cast<std::int64_t>(scene.targets.size()));
      scene.rcs_seed = reader.count("rcs_seed", 0, kDefaultRcsSeed);
      reader.finish();
      return scene;
    }

    // One clutter region in the scenario's spelling, translated one to one
    // into the curf.land_clutter.clutter region params:
    // a preset name becomes {preset: name}, `wind_mps: off` becomes 0 and
    // `patch_spacing_m: auto` is left out. Shapes, distributions, preset names
    // and value ranges are the model's to check.
    Node parse_clutter_region(const Params& value, const std::string& path) {
      Reader reader(value, path);
      Node region = Node::map();
      region.from(path, Node::Origin::section);

      const Params& shape = reader.get("shape");
      if (shape.kind != ParamKind::object) reject(reader.path("shape"), "expected a mapping");
      region.set("shape", Node::from_params(shape, reader.path("shape")));

      const Params& terrain = reader.get("terrain");
      const std::string terrain_path = reader.path("terrain");
      Node terrain_params = Node::map();
      if (terrain.kind == ParamKind::string && terrain.value.string.size) {
        terrain_params.set("preset", Node::from_params(terrain, terrain_path));
      } else {
        bool one_kind = terrain.kind == ParamKind::object && terrain.value.object.size == 1;
        if (one_kind) {
          const ParamString name = terrain.value.object.data[0].name;
          const std::string_view kind(name.data, name.size);
          one_kind = kind == "gamma_db" || kind == "sigma0_table";
        }
        if (!one_kind)
          reject(terrain_path, "expected a preset name, {gamma_db: ...} or {sigma0_table: ...}");
        terrain_params = Node::from_params(terrain, terrain_path);
      }
      region.set("terrain", terrain_params);

      if (const Params* distribution = reader.find("distribution")) {
        if (distribution->kind != ParamKind::object)
          reject(reader.path("distribution"), "expected a mapping");
        region.set("distribution", Node::from_params(*distribution, reader.path("distribution")));
      }

      if (const Params* wind = reader.find("wind_mps")) {
        const std::string wind_path = reader.path("wind_mps");
        const char* expected = "expected a wind speed >= 0 in m/s or off";
        if (wind->kind == ParamKind::string) {
          if (std::string_view(wind->value.string.data, wind->value.string.size) != "off")
            reject(wind_path, expected);
          region.set("wind_mps", 0.0);
        } else {
          if (wind->kind != ParamKind::integer && wind->kind != ParamKind::real)
            reject(wind_path, expected);
          if (!(number_value(*wind, wind_path) >= 0)) reject(wind_path, expected);
          region.set("wind_mps", Node::from_params(*wind, wind_path));
        }
      }

      if (const Params* spacing = reader.find("patch_spacing_m")) {
        const std::string spacing_path = reader.path("patch_spacing_m");
        const char* expected = "expected auto or a spacing > 0 in m";
        if (spacing->kind == ParamKind::string) {
          if (std::string_view(spacing->value.string.data, spacing->value.string.size) != "auto")
            reject(spacing_path, expected);
        } else {
          if (spacing->kind != ParamKind::integer && spacing->kind != ParamKind::real)
            reject(spacing_path, expected);
          if (!(number_value(*spacing, spacing_path) > 0)) reject(spacing_path, expected);
          region.set("patch_spacing_m", Node::from_params(*spacing, spacing_path));
        }
      }

      if (reader.has("seed")) region.set("seed", reader.count("seed", 0));
      reader.finish();
      return region;
    }

    Clutter parse_clutter(Reader reader, Mode mode) {
      if (mode == Mode::sar) reject(reader.path(), "clutter applies to modes pd and fmcw");
      Clutter clutter;
      clutter.max_patches = reader.count("max_patches", 1, kDefaultMaxPatches);
      const std::string regions_path = reader.path("regions");
      const ParamList regions = list_value(reader.get("regions"), regions_path);
      if (!regions.size) reject(regions_path, "at least one region is required");
      Node list = Node::list();
      for (std::size_t i = 0; i < regions.size; ++i)
        list.push(
            parse_clutter_region(regions.data[i], regions_path + "[" + std::to_string(i) + "]"));
      reader.finish();
      clutter.params = Node::map();
      clutter.params.set("max_patches", clutter.max_patches);
      clutter.params.set("regions", list);
      return clutter;
    }

    // `terrain.objects: {name: {shadow?, ...params}}`: one curf.terrain.placement per entry,
    // its params as authored (the composer validates them) without `shadow`, which binds it in
    // the clutter's `objects` slot (default true). The expansion assigns the entity IDs.
    std::vector<TerrainObject> parse_terrain_objects(const Node& section) {
      std::vector<TerrainObject> objects;
      for (const auto& [name, block] : section.entries()) {
        const std::string path = "$.terrain.objects." + name;
        if (!block.is_map()) reject(path, "expected a mapping");
        TerrainObject object;
        object.name = name;
        object.params = Node::map();
        for (const auto& [key, value] : block.entries()) {
          if (key == "shadow") {
            if (value.kind() != Node::Kind::boolean) reject(path + ".shadow", "expected a boolean");
            object.shadow = value.boolean();
          } else if (key == "entity_id") {
            reject(path + ".entity_id", "the scenario assigns terrain object entity IDs");
          } else {
            object.params.set(key, value);
          }
        }
        objects.push_back(std::move(object));
      }
      return objects;
    }

    // `terrain: {surface, clutter, objects?}` (SAR only): the curf.terrain.surface and
    // curf.terrain.clutter params, which the composer validates, and the objects standing on
    // the surface. A clutter key written as `auto` is left out, the model's spelling of its auto
    // rules.
    Terrain parse_terrain(Reader reader, Mode mode) {
      if (mode != Mode::sar) reject(reader.path(), "terrain applies to mode sar");
      if (!reader.has("clutter")) reject(reader.path("clutter"), "required key is missing");
      Terrain terrain;
      terrain.surface = reader.passthrough("surface");
      const Node clutter = reader.passthrough("clutter");
      terrain.clutter = Node::map();
      for (const auto& [key, value] : clutter.entries()) {
        const bool automatic =
            value.kind() == Node::Kind::string && value.string() == "auto" &&
            (key == "patch_spacing_m" || key == "visibility_interval_ns" || key == "max_trunks");
        if (!automatic) terrain.clutter.set(key, value);
      }
      if (reader.has("objects")) {
        const Node objects = reader.passthrough("objects");
        if (objects.entries().empty())
          reject(reader.path("objects"), "expected a mapping of object names to placements");
        terrain.objects = parse_terrain_objects(objects);
      }
      reader.finish();
      return terrain;
    }

    // `sea: {surface, clutter}` (modes pd and sar, one surface per scenario): the
    // curf.ocean_surface.sea and curf.sea_clutter.ocean params, which the composer
    // validates. The clutter is required unless something else reads the sea (a seakeeping body
    // or mesh_scene's surface; check_sea_readers, once those sections are read); its
    // max_block_rows is the scenario's execution.pulses_per_block, so authoring it is refused.
    Sea parse_sea(Reader reader, Mode mode, bool other_surface) {
      if (mode == Mode::fmcw) reject(reader.path(), "sea applies to modes pd and sar");
      if (other_surface)
        reject(reader.path(),
               "sea is exclusive with clutter and terrain: one surface per scenario");
      Sea sea;
      sea.surface = reader.passthrough("surface");
      sea.has_clutter = reader.has("clutter");
      sea.clutter = reader.passthrough("clutter");
      if (sea.clutter.find("max_block_rows") != nullptr)
        reject(reader.path("clutter") + ".max_block_rows",
               "the scenario derives it from execution.pulses_per_block");
      // `hulls: [mesh names]`: the clutter's `hulls` slot (resolve_meshes checks the names).
      if (const Params* hulls = reader.find("hulls")) {
        const std::string path = reader.path("hulls");
        const ParamList names = list_value(*hulls, path);
        if (!names.size) reject(path, "expected a non-empty list of mesh names");
        if (!sea.has_clutter)
          reject(path, "hulls hide the sea clutter's patches: they need sea.clutter");
        for (std::size_t i = 0; i < names.size; ++i)
          sea.hulls.push_back(text_value(names.data[i], path + "[" + std::to_string(i) + "]"));
      }
      reader.finish();
      return sea;
    }

    // The rules a sea's clutter adds once the radar is read: the clutter refuses look-back
    // transmissions, and its diagonal [HH, VV] carriers need a polarized capability on one
    // antenna side.
    void check_sea(const Scenario& scenario) {
      if (!sea_clutter(scenario)) return;
      const Radar& radar = scenario.radar;
      if (radar.history_pulses > 0)
        reject("$.radar.history_pulses",
               "must be 0 with a sea: sea clutter refuses look-back transmissions");
      if (scalar_antenna(radar.tx_antenna) && scalar_antenna(radar.rx_antenna))
        reject("$.sea.clutter",
               "sea clutter writes diagonal [HH, VV] carriers, which need a polarized, table or "
               "tilted antenna (radar.antenna, radar.tx_antenna or radar.rx_antenna)");
    }

    const TerrainObject* find_object(const Scenario& scenario, const std::string& name) {
      if (!scenario.terrain) return nullptr;
      for (const TerrainObject& object : scenario.terrain->objects)
        if (object.name == name) return &object;
      return nullptr;
    }

    // An attitude quaternion [w, x, y, z] at `key` of `reader`, or the identity when absent.
    std::array<double, 4> quaternion(Reader& reader, std::string_view key) {
      std::array<double, 4> attitude{1, 0, 0, 0};
      if (const Params* value = reader.find(key)) {
        const std::string path = reader.path(key);
        const ParamList parts = list_value(*value, path);
        if (parts.size != 4) reject(path, "expected a quaternion [w, x, y, z]");
        for (std::size_t i = 0; i < 4; ++i)
          attitude[i] = number_value(parts.data[i], path + "[" + std::to_string(i) + "]");
      }
      return attitude;
    }

    // A mesh on the seakeeping body `body` rotates about the hull's center of gravity, as the mesh
    // model requires at bind (within 1e-9 m per axis): body.rotation_center_m defaults to
    // hull.center_of_gravity_m, and another value is refused. Nothing is done when the hull's
    // center is not three numbers (the composer refuses the seakeeping model).
    void seakeeping_center(const KinematicsModel& body, Reader& reader, Mesh& mesh) {
      constexpr double kTolerance_m = 1e-9;
      const Node* hull = body.params.find("hull");
      const Node* center = hull != nullptr ? hull->find("center_of_gravity_m") : nullptr;
      if (center == nullptr || center->kind() != Node::Kind::list || center->items().size() != 3)
        return;
      const auto number = [](const Node& value, double& out) {
        if (value.kind() == Node::Kind::real)
          out = value.real();
        else if (value.kind() == Node::Kind::integer)
          out = static_cast<double>(value.integer());
        else
          return false;
        return true;
      };
      std::array<double, 3> cg{};
      for (std::size_t i = 0; i < 3; ++i)
        if (!number(center->items()[i], cg[i])) return;
      Node placed = mesh.body ? *mesh.body : Node::map();
      if (const Node* given = placed.find("rotation_center_m")) {
        const std::string path = reader.path("body") + ".rotation_center_m";
        bool equal = given->kind() == Node::Kind::list && given->items().size() == 3;
        for (std::size_t i = 0; equal && i < 3; ++i) {
          double value = 0;
          equal = number(given->items()[i], value) && std::abs(value - cg[i]) <= kTolerance_m;
        }
        if (!equal)
          reject(path,
                 "a mesh on a seakeeping body rotates about its hull.center_of_gravity_m: leave "
                 "it out or give that value");
        return;
      }
      Node with_center = Node::map();
      with_center.set("rotation_center_m", *center);
      for (const auto& [key, value] : placed.entries()) with_center.set(key, value);
      mesh.body = with_center;
    }

    constexpr const char* kDerivedMeshPolarization =
        "is derived from the radar antennas (H/H or scalar: hh, V/V: vv); remove it";

    // One `meshes` entry (`name`). `mesh` and `body` pass through as the mesh model's params;
    // with `materials` and no material_frequency_hz the carrier is that frequency. The pose is
    // the linear motion of position_m, velocity_m_s and attitude (as a platform's), a
    // `kinematics` body, or a `terrain.objects` placement (`placement`), one of the three.
    // `scattering` is {method: po | sbr | table | scene, ...}: the other keys are the po, sbr or
    // table mechanism's params; a scene mesh takes its controls from mesh_scene. Method table
    // needs `mesh.table` (a scattering-center table), and a table is scattered only by it.
    Mesh parse_mesh(const std::string& name, const Params& value, const Scenario& scenario) {
      Reader reader(value, "$.meshes." + name);
      Mesh mesh;
      mesh.name = name;
      if (!reader.has("mesh")) reject(reader.path("mesh"), "required key is missing");
      mesh.mesh = reader.passthrough("mesh");
      if ((mesh.mesh.find("materials") != nullptr) &&
          (mesh.mesh.find("material_frequency_hz") == nullptr))
        mesh.mesh.set("material_frequency_hz", scenario.radar.carrier_hz);
      if (reader.has("body")) mesh.body = reader.passthrough("body");
      const bool kinematics = reader.has("kinematics");
      const bool placement = reader.has("placement");
      if (kinematics && placement)
        reject(reader.path("placement"),
               "a mesh is placed by kinematics or by placement, not by both");
      if (kinematics || placement)
        for (const char* key : {"position_m", "velocity_m_s", "attitude"})
          if (reader.has(key))
            reject(reader.path(key),
                   "a mesh placed by kinematics or placement takes its pose from it: position_m, "
                   "velocity_m_s and attitude are exclusive with it");
      const TerrainObject* object = nullptr;
      if (kinematics) {
        mesh.placement = MeshPlacement::kinematics;
        mesh.kinematics = reader.text("kinematics");
        const KinematicsModel* body = nullptr;
        for (const KinematicsModel& model : scenario.kinematics)
          if (model.name == mesh.kinematics) body = &model;
        if (body == nullptr) reject(reader.path("kinematics"), "names no kinematics model");
        if (body->type == "seakeeping") seakeeping_center(*body, reader, mesh);
      } else if (placement) {
        mesh.placement = MeshPlacement::object;
        mesh.object = reader.text("placement");
        object = find_object(scenario, mesh.object);
        if (object == nullptr)
          reject(reader.path("placement"),
                 scenario.terrain ? "names no terrain object in terrain.objects"
                                  : "applies only with terrain.objects");
      } else {
        mesh.position_m = reader.vector3("position_m", {0, 0, 0});
        mesh.velocity_m_s = reader.vector3("velocity_m_s", {0, 0, 0});
        mesh.attitude = quaternion(reader, "attitude");
      }
      mesh.terrain_shadow = reader.boolean("terrain_shadow", false);
      if (mesh.terrain_shadow && object == nullptr)
        reject(reader.path("terrain_shadow"),
               "applies only to a mesh placed on a terrain object (placement)");
      if (mesh.terrain_shadow && !object->shadow)
        reject(reader.path("terrain_shadow"),
               "needs its object to shadow the clutter (shadow: true): the terrain clutter "
               "shades meshes only on the objects it binds");
      if (reader.has("scattering")) {
        const std::string path = reader.path("scattering");
        const Node block = reader.passthrough("scattering");
        const Node* method = block.find("method");
        if (method == nullptr) reject(path + ".method", "required key is missing");
        if (method->kind() != Node::Kind::string ||
            (method->string() != "po" && method->string() != "sbr" && method->string() != "table" &&
             method->string() != "scene"))
          reject(path + ".method", "expected po, sbr, table or scene");
        mesh.method = method->string();
        const bool table = mesh.mesh.find("table") != nullptr;
        if (mesh.method == "table" && !table)
          reject(path + ".method", "method table needs mesh.table, a scattering-center table");
        if (mesh.method != "table" && table)
          reject(path + ".method",
                 "a mesh with mesh.table is scattered by method table, which reads the table");
        if (block.find("polarization")) reject(path + ".polarization", kDerivedMeshPolarization);
        mesh.scattering = without(block, {"method"});
        if (mesh.method == "scene" && !mesh.scattering.entries().empty())
          reject(path + "." + mesh.scattering.entries().front().first,
                 "a mesh with method scene takes its controls from mesh_scene");
        if (mesh.method != "scene") {
          const std::string polarization = mesh_polarization(scenario.radar);
          if (polarization.empty()) reject(path, mesh_polarization_refusal(scenario.radar));
          mesh.scattering.set("polarization", polarization);
        }
      }
      reader.finish();
      return mesh;
    }

    // `meshes: {name: entry}` in authored order.
    std::vector<Mesh> parse_meshes(const Params& section, const Scenario& scenario) {
      const std::string path = "$.meshes";
      if (section.kind != ParamKind::object || !section.value.object.size)
        reject(path, "expected a mapping of mesh names to meshes");
      std::vector<Mesh> meshes;
      for (std::size_t i = 0; i < section.value.object.size; ++i) {
        const ParamEntry& entry = section.value.object.data[i];
        meshes.push_back(
            parse_mesh(std::string(entry.name.data, entry.name.size), entry.value, scenario));
      }
      return meshes;
    }

    // `mesh_scene: {surface?, ...params}`: the scene_sbr params as authored, without `surface`
    // (`none`, `terrain` or `sea`), which binds that section's surface model.
    MeshScene parse_mesh_scene(const Node& section, const Scenario& scenario) {
      MeshScene scene;
      if (section.find("polarization"))
        reject("$.mesh_scene.polarization", kDerivedMeshPolarization);
      scene.params = without(section, {"surface"});
      const std::string polarization = mesh_polarization(scenario.radar);
      if (polarization.empty()) reject("$.mesh_scene", mesh_polarization_refusal(scenario.radar));
      scene.params.set("polarization", polarization);
      if (const Node* surface = section.find("surface")) {
        if (surface->kind() != Node::Kind::string ||
            (surface->string() != "none" && surface->string() != "terrain" &&
             surface->string() != "sea"))
          reject("$.mesh_scene.surface", "expected none, terrain or sea");
        scene.surface = surface->string();
      }
      if (scene.surface == "terrain" && !scenario.terrain)
        reject("$.mesh_scene.surface", "surface terrain needs the terrain section");
      if (scene.surface == "sea" && !scenario.sea)
        reject("$.mesh_scene.surface", "surface sea needs the sea section");
      return scene;
    }

    // `wakes: {vessels: [{mesh, ...overrides}], ...params}` (with a sea, once the meshes are
    // read): the curf.wake.vessels params as authored without `vessels`, which the composer
    // validates. Each vessel names a `meshes` entry, at most once, whose integer mesh.id (0 when
    // absent) no other vessel's mesh has; the expansion writes that id as the vessel's mesh_id,
    // so authoring mesh_id is refused. The vessel list is required and may be empty: the wake is
    // then its sea unchanged.
    Wakes parse_wakes(const Node& section, const Scenario& scenario) {
      const std::string path = "$.wakes";
      if (!scenario.sea)
        reject(path, "wakes need the sea section: the wake is a layer over the sea");
      if (!scenario.sea->has_clutter &&
          !(scenario.mesh_scene && scenario.mesh_scene->surface == "sea"))
        reject(path,
               "nothing reads the wake: it needs sea.clutter or mesh_scene with surface sea "
               "(seakeeping bodies ride the sea itself)");
      const Node* vessels = section.find("vessels");
      if (vessels == nullptr) reject(path + ".vessels", "required key is missing");
      if (vessels->kind() != Node::Kind::list)
        reject(path + ".vessels", "expected a list of vessels (it may be empty)");
      Wakes wakes;
      wakes.params = without(section, {"vessels"});
      for (std::size_t i = 0; i < vessels->items().size(); ++i) {
        const Node& item = vessels->items()[i];
        const std::string entry = path + ".vessels[" + std::to_string(i) + "]";
        if (!item.is_map()) reject(entry, "expected a mapping with the vessel's mesh");
        if (item.find("mesh_id") != nullptr)
          reject(entry + ".mesh_id", "the scenario derives it from the mesh's mesh.id");
        const Node* name = item.find("mesh");
        if (name == nullptr) reject(entry + ".mesh", "required key is missing");
        if (name->kind() != Node::Kind::string)
          reject(entry + ".mesh", "expected the name of a mesh in meshes");
        WakeVessel vessel;
        vessel.mesh = name->string();
        const Mesh* mesh = nullptr;
        for (const Mesh& candidate : scenario.meshes)
          if (candidate.name == vessel.mesh) mesh = &candidate;
        if (mesh == nullptr) reject(entry + ".mesh", "names no mesh in meshes");
        if (const Node* id = mesh->mesh.find("id")) {
          if (id->kind() != Node::Kind::integer)
            reject("$.meshes." + mesh->name + ".mesh.id",
                   "a wake vessel's mesh id must be an integer");
          vessel.mesh_id = id->integer();
        }
        for (const WakeVessel& earlier : wakes.vessels) {
          if (earlier.mesh == vessel.mesh) reject(entry + ".mesh", "names a vessel mesh twice");
          if (earlier.mesh_id == vessel.mesh_id)
            reject(entry + ".mesh",
                   "names a mesh whose mesh.id another vessel's mesh has: the wake tells its "
                   "vessels apart by mesh id");
        }
        vessel.overrides = without(item, {"mesh"});
        wakes.vessels.push_back(std::move(vessel));
      }
      return wakes;
    }

    // Whether the seakeeping model `name`, or a model on its base chain, is `wanted`.
    bool chain_has(const Scenario& scenario, std::string name, const std::string& wanted) {
      for (std::size_t step = 0; !name.empty() && step <= scenario.kinematics.size(); ++step) {
        if (name == wanted) return true;
        std::string next;
        for (const KinematicsModel& model : scenario.kinematics)
          if (model.name == name) next = model.base;
        name = next;
      }
      return false;
    }

    // A sea without its clutter needs a model that reads it, or the composer would refuse the
    // unused sea: mesh_scene tracing the sea, or a seakeeping body the expansion builds (every
    // body with targets, else the bodies on the base chains of the platform and the meshes).
    void check_sea_readers(const Scenario& scenario) {
      if (!scenario.sea || scenario.sea->has_clutter) return;
      if (scenario.mesh_scene && scenario.mesh_scene->surface == "sea") return;
      for (const KinematicsModel& model : scenario.kinematics) {
        if (model.type != "seakeeping") continue;
        if (!scenario.scene.targets.empty()) return;
        if (chain_has(scenario, scenario.platform.kinematics, model.name)) return;
        for (const Mesh& mesh : scenario.meshes)
          if (mesh.placement == MeshPlacement::kinematics &&
              chain_has(scenario, mesh.kinematics, model.name))
            return;
      }
      reject("$.sea.clutter",
             "required key is missing: a sea without clutter needs a reader, a seakeeping body "
             "that a target, the platform or a mesh rides, or mesh_scene with surface sea");
    }

    // The rules that relate the meshes to the other sections, once every section is read: each
    // mesh's method against mesh_scene, a mesh without a method bound elsewhere (a sea hull, a
    // terrain shadow or a wake vessel), the sea's hulls naming meshes, every terrain object used,
    // no receive history.
    void resolve_meshes(const Scenario& scenario) {
      // The model names each mesh derives (mesh_<name>, and mesh_<name>_motion for its linear
      // keys or mesh_<name>_po or _sbr for its mechanism) must differ from every other mesh's and
      // from mesh_scene's, or one model would replace another.
      std::vector<std::pair<std::string, std::string>> derived;  // (model, mesh)
      if (scenario.mesh_scene) derived.emplace_back("mesh_scene", "");
      for (const Mesh& mesh : scenario.meshes) {
        std::vector<std::string> names{mesh_model(mesh.name)};
        if (mesh.placement == MeshPlacement::linear)
          names.push_back(mesh_model(mesh.name) + "_motion");
        if (mesh.method == "po" || mesh.method == "sbr" || mesh.method == "table")
          names.push_back(mesh_model(mesh.name) + "_" + mesh.method);
        for (const std::string& name : names) {
          for (const auto& [model, owner] : derived)
            if (model == name)
              reject("$.meshes." + mesh.name,
                     "its model " + name + " is also " +
                         (owner.empty() ? std::string("the mesh_scene section's model")
                                        : "a model of mesh " + owner) +
                         ": rename the mesh");
        }
        for (const std::string& name : names) derived.emplace_back(name, mesh.name);
      }
      bool scene_mesh = false;
      for (const Mesh& mesh : scenario.meshes) {
        const std::string path = "$.meshes." + mesh.name;
        if (mesh.method == "scene") {
          scene_mesh = true;
          if (!scenario.mesh_scene)
            reject(path + ".scattering.method", "method scene needs the mesh_scene section");
        }
        bool bound = false;
        if (scenario.sea)
          for (const std::string& name : scenario.sea->hulls) bound = bound || name == mesh.name;
        if (scenario.wakes)
          for (const WakeVessel& vessel : scenario.wakes->vessels)
            bound = bound || vessel.mesh == mesh.name;
        if (mesh.method.empty() && !bound && !mesh.terrain_shadow)
          reject(path,
                 "a mesh without scattering must be a sea hull (sea.hulls) or shade the terrain "
                 "clutter (terrain_shadow), or be a wake vessel (wakes.vessels)");
      }
      if (scenario.mesh_scene && !scene_mesh)
        reject("$.mesh_scene", "needs at least one mesh with scattering method scene");
      if (scenario.sea)
        for (std::size_t i = 0; i < scenario.sea->hulls.size(); ++i) {
          const std::string& name = scenario.sea->hulls[i];
          const std::string path = "$.sea.hulls[" + std::to_string(i) + "]";
          bool found = false;
          for (const Mesh& mesh : scenario.meshes) found = found || mesh.name == name;
          if (!found) reject(path, "names no mesh in meshes");
          for (std::size_t j = 0; j < i; ++j)
            if (scenario.sea->hulls[j] == name) reject(path, "names a hull twice");
        }
      if (scenario.terrain)
        for (const TerrainObject& object : scenario.terrain->objects) {
          if (object.shadow) continue;
          bool placed = false;
          for (const Mesh& mesh : scenario.meshes)
            placed =
                placed || (mesh.placement == MeshPlacement::object && mesh.object == object.name);
          if (!placed)
            reject("$.terrain.objects." + object.name,
                   "an object that does not shadow the clutter (shadow: false) must place a mesh");
        }
      // Table targets are per-transmission points, which synthesis's look-back check covers;
      // the other complex-scene mechanisms refuse look-back transmissions.
      if (std::ranges::all_of(scenario.meshes,
                              [](const Mesh& mesh) { return mesh.method == "table"; }))
        return;
      if (scenario.radar.history_pulses > 0)
        reject("$.radar.history_pulses",
               "must be 0 with meshes other than method table: the complex-scene mechanisms "
               "po, sbr and scene refuse look-back transmissions");
      if (scenario.mode == Mode::fmcw) {
        const Node* history = scenario.radar.ramp.schedule.find("history_ramps");
        if ((history != nullptr) && history->kind() == Node::Kind::integer &&
            history->integer() > 0)
          reject("$.radar.ramp.history_ramps",
                 "must be 0 with meshes other than method table: the complex-scene mechanisms "
                 "po, sbr and scene refuse look-back transmissions");
      }
    }

    // `kinematics: {name: {type, base?, ...params}}`: type is linear, track, oscillation, sampled
    // or seakeeping (curf.simulation.platform.<type>); an oscillation and a seakeeping model
    // name their base, and no base chain comes back to itself. A seakeeping model has no
    // reference epoch (its response table follows each collection). Entity IDs start above the
    // platform's, in authored order.
    std::vector<KinematicsModel> parse_kinematics(const Node& section, std::int64_t first_entity) {
      std::vector<KinematicsModel> models;
      for (const auto& [name, block] : section.entries()) {
        const std::string path = "$.kinematics." + name;
        if (!block.is_map()) reject(path, "expected a mapping");
        KinematicsModel model;
        model.name = name;
        model.params = Node::map();
        for (const auto& [key, value] : block.entries()) {
          if (key == "type") {
            model.type = value.string();
          } else if (key == "base") {
            model.base = value.string();
          } else if (key == "entity_id") {
            reject(path + ".entity_id", "the scenario assigns kinematics entity IDs");
          } else {
            model.params.set(key, value);
          }
        }
        if (model.type != "linear" && model.type != "track" && model.type != "oscillation" &&
            model.type != "sampled" && model.type != "seakeeping")
          reject(path + ".type", "expected linear, track, oscillation, sampled or seakeeping");
        if ((model.type == "oscillation" || model.type == "seakeeping") != !model.base.empty())
          reject(path + ".base",
                 "an oscillation or a seakeeping model, and only those, names its base");
        if (model.type == "seakeeping" && model.params.find("reference_epoch_gps_ns") != nullptr)
          reject(path + ".reference_epoch_gps_ns",
                 "a seakeeping model has no reference epoch: its response table follows each "
                 "collection, and its base carries the track's reference");
        model.entity_id = first_entity + static_cast<std::int64_t>(models.size());
        models.push_back(std::move(model));
      }
      for (const KinematicsModel& model : models) {
        if (model.base.empty()) continue;
        bool found = false;
        for (const KinematicsModel& other : models) found = found || other.name == model.base;
        if (!found) reject("$.kinematics." + model.name + ".base", "names no kinematics model");
      }
      // A base chain longer than the section comes back to a model it passed (a cycle).
      for (const KinematicsModel& model : models) {
        std::string body = model.base;
        for (std::size_t step = 0; !body.empty(); ++step) {
          if (step >= models.size())
            reject("$.kinematics." + model.name + ".base",
                   "its base chain comes back to a model it passed (a cycle)");
          for (const KinematicsModel& other : models)
            if (other.name == body) {
              body = other.base;
              break;
            }
        }
      }
      return models;
    }

    // One platform: linear motion from position_m with velocity_m_s, a fixed
    // attitude and an entity ID (`default_entity` when not authored); or the motion of the
    // `kinematics` model it names, exclusive with those three keys (resolved against the
    // kinematics section by resolve_platform_motion).
    Platform parse_platform(Reader reader, std::int64_t default_entity) {
      Platform platform;
      platform.path = reader.path();
      platform.entity_id = reader.count("entity_id", 1, default_entity);
      if (reader.has("kinematics")) {
        platform.kinematics = reader.text("kinematics");
        if (platform.kinematics.empty())
          reject(reader.path("kinematics"), "expected the name of a kinematics model");
        for (const char* key : {"position_m", "velocity_m_s", "attitude"})
          if (reader.has(key))
            reject(reader.path(key),
                   "a platform with kinematics takes its motion from that model: position_m, "
                   "velocity_m_s and attitude are exclusive with it");
        reader.finish();
        return platform;
      }
      platform.position_m = reader.vector3("position_m", {0, 0, 0});
      platform.velocity_m_s = reader.vector3("velocity_m_s", {0, 0, 0});
      if (const Params* attitude = reader.find("attitude")) {
        const std::string path = reader.path("attitude");
        const ParamList parts = list_value(*attitude, path);
        if (parts.size != 4) reject(path, "expected a quaternion [w, x, y, z]");
        for (std::size_t i = 0; i < 4; ++i)
          platform.attitude[i] = number_value(parts.data[i], path + "[" + std::to_string(i) + "]");
      }
      reader.finish();
      return platform;
    }

    // `platforms: {name: platform}`: the same keys as `platform`, in authored
    // order; entity IDs default to 1, 2, ... in that order and must differ.
    std::vector<std::pair<std::string, Platform>> parse_platforms(const Params& section) {
      const std::string path = "$.platforms";
      if (section.kind != ParamKind::object || !section.value.object.size)
        reject(path, "expected a mapping of platform names to platforms");
      std::vector<std::pair<std::string, Platform>> platforms;
      for (std::size_t i = 0; i < section.value.object.size; ++i) {
        const ParamEntry& entry = section.value.object.data[i];
        const std::string name(entry.name.data, entry.name.size);
        std::string entry_path = path;
        entry_path += ".";
        entry_path += name;
        Platform platform =
            parse_platform(Reader(entry.value, entry_path), static_cast<std::int64_t>(i) + 1);
        for (const auto& [other, earlier] : platforms)
          if (earlier.entity_id == platform.entity_id)
            reject(entry_path + ".entity_id", "duplicates the entity_id of platform " + other);
        platforms.emplace_back(name, platform);
      }
      return platforms;
    }

    // A platform's `kinematics` (at `path`): it names a model of the kinematics section whose
    // type moves a platform (linear, track, oscillation or seakeeping), outside the frequency
    // domain, whose Doppler the expansion computes from position_m and velocity_m_s.
    void resolve_platform_motion(const Platform& platform,
                                 const std::string& path,
                                 const std::vector<KinematicsModel>& models,
                                 Domain domain) {
      if (platform.kinematics.empty()) return;
      if (domain == Domain::fd)
        reject(path,
               "domain fd computes each pulse's Doppler from the platform's position_m and "
               "velocity_m_s; a platform with kinematics is not supported there");
      for (const KinematicsModel& model : models) {
        if (model.name != platform.kinematics) continue;
        if (model.type == "sampled")
          reject(path,
                 "a platform moves by a linear, track, oscillation or seakeeping model, not a "
                 "sampled one");
        return;
      }
      reject(path, "names no kinematics model");
    }

    // `radar.transmitter` or one `radar.receivers` entry: {platform: name}.
    PlatformRole parse_role(const Params& value, const std::string& path) {
      Reader reader(value, path);
      PlatformRole role{reader.text("platform"), reader.path("platform")};
      reader.finish();
      return role;
    }

    // A member of an authored mapping, without marking it read.
    const Params* member(const Params* object, std::string_view key) {
      if (!object || object->kind != ParamKind::object) return nullptr;
      for (std::size_t i = 0; i < object->value.object.size; ++i) {
        const ParamEntry& entry = object->value.object.data[i];
        if (std::string_view(entry.name.data, entry.name.size) == key) return &entry.value;
      }
      return nullptr;
    }

    // The radar's platform roles, `radar.transmitter` and `radar.receivers`,
    // as authored (validated against `platforms` by resolve_platforms).
    struct RadarRoles {
      std::optional<PlatformRole> transmitter;
      std::optional<std::vector<PlatformRole>> receivers;

      // A receiver on a platform other than the transmitter's.
      [[nodiscard]] bool bistatic() const {
        return transmitter && receivers && !receivers->empty() &&
               receivers->front().platform != transmitter->platform;
      }
    };

    // Read once, before the sections a bistatic radar refuses, so their own
    // checks do not mask its errors; parse_radar only marks the keys read.
    RadarRoles parse_roles(const Params& root) {
      RadarRoles roles;
      const Params* radar = member(&root, "radar");
      if (const Params* transmitter = member(radar, "transmitter"))
        roles.transmitter = parse_role(*transmitter, "$.radar.transmitter");
      if (const Params* receivers = member(radar, "receivers")) {
        const std::string path = "$.radar.receivers";
        const ParamList items = list_value(*receivers, path);
        roles.receivers.emplace();
        for (std::size_t i = 0; i < items.size; ++i)
          roles.receivers->push_back(
              parse_role(items.data[i], path + "[" + std::to_string(i) + "]"));
      }
      return roles;
    }

    [[noreturn]] void refuse_bistatic(const std::string& path, const std::string& what) {
      reject(path, "bistatic does not support " + what + " yet");
    }

    constexpr std::string_view kAntennaPrefix = "curf.simulation.antenna.";
    // The pattern families of curf.simulation.antenna.analytic
    // (src/simulation/radio/antenna.cpp).
    constexpr std::string_view kAnalyticFamilies[] = {"gaussian", "sinc", "cos_n"};

    // `type` selects <prefix><type>, or the full name when it contains a dot
    // (a model from another plug-in); the other keys are its params.
    ModelBlock parse_model(Reader& radar,
                           std::string_view key,
                           const std::string& prefix,
                           const ModelBlock& fallback) {
      if (!radar.has(key)) return fallback;
      const Node block = radar.passthrough(key);
      ModelBlock model{fallback.type, without(block, {"type"}), radar.path(key)};
      model.params.from(radar.path(key));
      if (const Node* type = block.find("type")) {
        model.authored_type = true;
        if (type->kind() != Node::Kind::string || type->string().empty())
          reject(radar.path(key) + ".type", "expected a model type name");
        const std::string& name = type->string();
        if (prefix == kAntennaPrefix &&
            std::find(std::begin(kAnalyticFamilies), std::end(kAnalyticFamilies), name) !=
                std::end(kAnalyticFamilies))
          reject(radar.path(key) + ".type",
                 name +
                     " is a family of the analytic antenna, not a type; use type: analytic "
                     "with family: " +
                     name);
        model.type = name.find('.') == std::string::npos ? prefix + name : name;
      }
      return model;
    }

    // The families whose pulse starts at an explicit support_origin default it
    // to 0 s, the transmit time, as the embedded Simulator does.
    void default_support_origin(Node& waveform) {
      const Node* family = waveform.find("family");
      if (family == nullptr || family->kind() != Node::Kind::string ||
          waveform.find("support_origin") != nullptr)
        return;
      for (const char* name : {"rectangular", "barker13", "phase_code", "barker", "polyphase"})
        if (family->string() == name) {
          waveform.set("support_origin", 0.0);
          return;
        }
    }

    Ramp parse_ramp(Reader reader) {
      Ramp ramp;
      ramp.duration_s = reader.positive("duration_s");
      ramp.slope_hz_per_s = reader.number("slope_hz_per_s");
      // An unwritten sweep follows the sign of the signed slope.
      ramp.sweep = reader.choice("sweep",
                                 {"up", "down", "triangle"},
                                 ramp.slope_hz_per_s < 0 ? "down" : "up");
      const bool falling = ramp.slope_hz_per_s < 0;
      if ((ramp.sweep == "down") != falling || (ramp.sweep == "triangle" && falling))
        reject(reader.path("sweep"),
               "sweep " + ramp.sweep + " disagrees with slope_hz_per_s " +
                   (falling ? "(negative: use down)" : "(positive: use up or triangle)"));
      // Optional keys pass through: the triangle's authoring grid to the
      // waveform, the schedule keys to the timeline.
      ramp.law = Node::map();
      if (const Params* value = reader.find("author_sample_rate_hz"))
        ramp.law.set("author_sample_rate_hz",
                     Node::from_params(*value, reader.path("author_sample_rate_hz")));
      ramp.schedule = Node::map();
      for (const std::string_view key : {"origin_s", "history_ramps", "tx_sequence", "ddm"})
        if (const Params* value = reader.find(key))
          ramp.schedule.set(std::string(key), Node::from_params(*value, reader.path(key)));
      if (const Node* ddm = ramp.schedule.find("ddm")) {
        if (ddm->kind() != Node::Kind::map) reject(reader.path("ddm"), "expected a mapping");
        if (ramp.schedule.find("tx_sequence"))
          reject(reader.path("ddm"), "is mutually exclusive with tx_sequence");
        const Node* count = ddm->find("num_tx");
        if (!count || count->kind() != Node::Kind::integer || count->integer() < 1 ||
            count->integer() > 64)
          reject(reader.path("ddm.num_tx"), "expected a transmit antenna count from 1 to 64");
        ramp.ddm_transmitters = count->integer();
      }
      reader.finish();
      return ramp;
    }

    // Model-name prefixes of the simulation's receiver effects and of the
    // receiver hardware plug-in's (stc, filter, adc).
    constexpr const char* kReceiverModelPrefix = "curf.simulation.receiver.";
    constexpr const char* kReceiverHardwarePrefix = "curf.receiver_hw.";

    // The receive chain in its fixed order: gate, sensitivity time control,
    // system loss and noise, residual phase, receiver filter, gain, IQ
    // imbalance, DC, ADC, correction, blanking. Each authored key adds one
    // effect model; the models check the values. stc, filter and adc name the
    // receiver hardware plug-in's models (curf_receiver_hw_plugin), which
    // composition finds only when that plug-in is loaded.
    std::vector<ReceiverEffect> parse_receiver(std::optional<Reader> section,
                                               const std::vector<std::int64_t>& transmission_ids) {
      std::vector<ReceiverEffect> effects;
      if (!section) return effects;
      Reader& reader = *section;
      // `key` is the receiver key that adds the effect, empty for several.
      auto add = [&](const char* name,
                     const char* key,
                     const char* type,
                     Node params,
                     const char* prefix = kReceiverModelPrefix) {
        effects.push_back({name,
                           std::string(prefix) + type,
                           std::move(params),
                           *key ? reader.path(key) : reader.path()});
      };

      if (const Params* gate = reader.find("gate_s")) {
        Node params = Node::map();
        params.set("receive_gate_s", Node::from_params(*gate, reader.path("gate_s")));
        add("receiver_gate", "gate_s", "gate", params);
      }
      if (reader.has("stc"))
        add("receiver_stc", "stc", "stc", reader.passthrough("stc"), kReceiverHardwarePrefix);

      const Params* loss = reader.find("system_loss");
      std::optional<Reader> noise = reader.optional_child("noise");
      if (loss || noise) {
        Node params = Node::map();
        if (loss) params.set("system_loss", Node::from_params(*loss, reader.path("system_loss")));
        Node mode = Node::map();
        if (!noise)
          mode.set("mode", "off");
        else if (const Params* rms = noise->find("rms_sqrt_w")) {
          mode.set("mode", "rms");
          mode.set("complex_rms_sqrt_w", Node::from_params(*rms, noise->path("rms_sqrt_w")));
        } else {
          mode.set("mode", "hardware");
          for (const auto& [key, field] : {std::pair{"temperature_k", "temperature_k"},
                                           std::pair{"noise_factor", "noise_factor"},
                                           std::pair{"bandwidth_hz", "noise_bandwidth_hz"}})
            if (const Params* value = noise->find(key))
              mode.set(field, Node::from_params(*value, noise->path(key)));
        }
        if (noise) noise->finish();
        params.set("noise", mode);
        add("receiver_noise", "", "thermal_noise", params);
      }

      if (std::optional<Reader> phase = reader.optional_child("phase_error")) {
        Node params = Node::map();
        if (const Params* table = phase->find("phase_rad")) {
          params.set("mode", "table");
          params.set("transmission_ids", id_list(transmission_ids));
          params.set("phase_rad", Node::from_params(*table, phase->path("phase_rad")));
          params.set("source_id",
                     Node::from_params(phase->get("source_id"), phase->path("source_id")));
        } else {
          params.set("mode", "polynomial");
          // Contiguous IDs as the rule; the model accepts a first ID of zero.
          if (const std::optional<std::int64_t> first = first_of_run(transmission_ids);
              first && *first >= 0) {
            params.set("first_transmission_id", *first);
            params.set("transmission_count", static_cast<std::int64_t>(transmission_ids.size()));
          } else {
            params.set("transmission_ids", id_list(transmission_ids));
          }
          for (const char* key : {"quadratic_rad", "cubic_rad"})
            if (const Params* value = phase->find(key))
              params.set(key, Node::from_params(*value, phase->path(key)));
        }
        phase->finish();
        add("receiver_phase", "phase_error", "phase_error", params);
      }
      if (reader.has("filter"))
        add("receiver_filter",
            "filter",
            "filter",
            reader.passthrough("filter"),
            kReceiverHardwarePrefix);

      if (const Params* gain = reader.find("gain")) {
        Node params = Node::map();
        params.set("gain", Node::from_params(*gain, reader.path("gain")));
        add("receiver_gain", "gain", "gain", params);
      }
      if (reader.has("iq")) add("receiver_iq", "iq", "iq_imbalance", reader.passthrough("iq"));
      if (const Params* dc = reader.find("dc_sqrt_w")) {
        Node params = Node::map();
        params.set("dc_sqrt_w", Node::from_params(*dc, reader.path("dc_sqrt_w")));
        add("receiver_dc", "dc_sqrt_w", "dc_offset", params);
      }
      if (reader.has("adc"))
        add("receiver_adc", "adc", "adc", reader.passthrough("adc"), kReceiverHardwarePrefix);
      if (reader.has("correction"))
        add("receiver_correction", "correction", "correction", reader.passthrough("correction"));
      if (const Params* blanks = reader.find("blanks_s")) {
        Node params = Node::map();
        params.set("blank_intervals_s", Node::from_params(*blanks, reader.path("blanks_s")));
        add("receiver_blank", "blanks_s", "blank", params);
      }
      reader.finish();
      return effects;
    }

    // Table antennas need a memory plan and an authored receive polarization reference.
    // Antennas the scenario knows to be scalar refuse the reference.
    void parse_nominal_jones(Reader& reader, Radar& radar) {
      const std::string table = std::string(kAntennaPrefix) + "table";
      const char* key = reader.has("tx_antenna") && radar.tx_antenna.type == table   ? "tx_antenna"
                        : reader.has("rx_antenna") && radar.rx_antenna.type == table ? "rx_antenna"
                        : radar.tx_antenna.type == table || radar.rx_antenna.type == table
                            ? "antenna"
                            : nullptr;
      const std::string path = reader.path("nominal_rx_jones");
      if (const Params* jones = reader.find("nominal_rx_jones")) {
        if (scalar_antenna(radar.tx_antenna) && scalar_antenna(radar.rx_antenna))
          reject(path, "applies only with a polarized, table or tilted antenna");
        radar.nominal_rx_jones = Node::from_params(*jones, path);
        return;
      }
      if (key) reject(reader.path(key), "a table antenna needs radar.nominal_rx_jones");
    }

    Radar parse_radar(Reader reader, Mode mode, Domain domain) {
      Radar radar;
      radar.radar_id = reader.count("id", 0, kDefaultRadarId);
      radar.collection_id = reader.count("collection_id", 1, 1);
      // FMCW window indices are ramp IDs, which must be positive.
      const std::int64_t lowest_window = mode == Mode::fmcw ? 1 : 0;
      radar.first_window = reader.count("first_window", lowest_window, lowest_window);
      radar.carrier_hz = reader.positive("carrier_hz");
      radar.peak_power_w = reader.number("peak_power_w", 1);
      radar.pulses = reader.count("pulses", 1);
      radar.prf_hz = reader.positive("prf_hz");
      radar.samples = reader.count("samples", 1);

      if (domain == Domain::td) {
        radar.sample_rate_hz = reader.positive("sample_rate_hz");
        radar.sample_delay_s = reader.number("sample_delay_s", 0);
        forbid(reader, "frequency_step_hz", "frequency_step_hz applies to domain fd");
      } else {
        radar.frequency_step_hz = reader.positive("frequency_step_hz");
        forbid(reader, "sample_rate_hz", "domain fd samples frequency; use frequency_step_hz");
        forbid(reader, "sample_delay_s", "domain fd samples frequency; use frequency_step_hz");
      }

      if (mode == Mode::fmcw) {
        // The ADC samples within the ramp: before its start no echo of it has arrived.
        if (!(radar.sample_delay_s >= 0))
          reject(reader.path("sample_delay_s"),
                 "fmcw samples within each ramp: the first sample must be at or after the ramp "
                 "start (>= 0)");
        radar.ramp = parse_ramp(reader.child("ramp"));
        forbid(reader, "waveform", "fmcw transmits the ramp; use radar.ramp");
        forbid(reader, "transmission_ids", "fmcw transmission IDs are the ramp IDs");
        forbid(reader, "history_pulses", "fmcw uses radar.ramp.history_ramps");
      } else {
        if (!reader.has("waveform")) reject(reader.path("waveform"), "required key is missing");
        radar.waveform = reader.passthrough("waveform");
        default_support_origin(radar.waveform);
        forbid(reader, "ramp", "radar.ramp applies to mode fmcw");
        if (mode == Mode::pd)
          radar.history_pulses = reader.count("history_pulses", 0, 0);
        else
          forbid(reader, "history_pulses", "history_pulses applies to mode pd");

        // Default transmission IDs 1..pulses.
        if (const Params* ids = reader.find("transmission_ids")) {
          const std::string path = reader.path("transmission_ids");
          const ParamList items = list_value(*ids, path);
          if (static_cast<std::int64_t>(items.size) != radar.pulses)
            reject(path, "expected one transmission ID per pulse");
          for (std::size_t i = 0; i < items.size; ++i)
            radar.transmission_ids.push_back(
                integer_value(items.data[i], path + "[" + std::to_string(i) + "]"));
        } else
          for (std::int64_t i = 1; i <= radar.pulses; ++i) radar.transmission_ids.push_back(i);
      }

      const std::string antenna(kAntennaPrefix);
      const ModelBlock isotropic{antenna + "isotropic", Node::map(), {}, false};
      const ModelBlock shared = parse_model(reader, "antenna", antenna, isotropic);
      radar.tx_antenna = parse_model(reader, "tx_antenna", antenna, shared);
      radar.rx_antenna = parse_model(reader, "rx_antenna", antenna, shared);
      const std::string polarized = antenna + "polarized";
      if (reader.has("tx_antenna") && radar.tx_antenna.type == polarized)
        radar.polarized_key = "tx_antenna";
      else if (reader.has("rx_antenna") && radar.rx_antenna.type == polarized)
        radar.polarized_key = "rx_antenna";
      else if (radar.tx_antenna.type == polarized || radar.rx_antenna.type == polarized)
        radar.polarized_key = "antenna";
      parse_nominal_jones(reader, radar);
      const std::string propagation = "curf.simulation.propagation.";
      radar.propagation = parse_model(reader,
                                      "propagation",
                                      propagation,
                                      {propagation + "vacuum", Node::map(), {}, false});
      if (mode == Mode::sar) forbid(reader, "array", "sar images from a single phase center");
      if (reader.has("array")) radar.array = reader.passthrough("array");
      if (radar.ramp.ddm_transmitters) {
        const Node* offsets = radar.array ? radar.array->find("tx_offsets_body_m") : nullptr;
        if (offsets && offsets->kind() != Node::Kind::list)
          reject(reader.path("array.tx_offsets_body_m"), "expected a list of transmit offsets");
        const std::size_t transmitters =
            offsets && !offsets->items().empty() ? offsets->items().size() : 1;
        if (transmitters != static_cast<std::size_t>(radar.ramp.ddm_transmitters))
          reject(reader.path("ramp.ddm.num_tx"), "must match the transmit antenna geometry");
      }
      radar.synthesis = reader.passthrough("synthesis");
      // FMCW phase and noise rows are the ramp IDs.
      std::vector<std::int64_t> ids = radar.transmission_ids;
      if (mode == Mode::fmcw)
        for (std::int64_t i = 0; i < radar.pulses; ++i) ids.push_back(radar.first_window + i);
      radar.receiver = parse_receiver(reader.optional_child("receiver"), ids);

      // The platform roles, already read by parse_roles.
      reader.find("transmitter");
      reader.find("receivers");
      reader.finish();
      return radar;
    }

    // Resolve `radar.transmitter` and `radar.receivers` against `platforms`:
    // the transmitter's platform becomes the scenario platform and a receiver
    // on another platform the receiver platform (bistatic). Without
    // `platforms` both roles are refused.
    void resolve_platforms(Scenario& scenario,
                           const RadarRoles& roles,
                           const std::vector<std::pair<std::string, Platform>>& platforms,
                           bool named) {
      if (!named) {
        if (roles.transmitter) reject("$.radar.transmitter", "applies only with platforms");
        if (roles.receivers) reject("$.radar.receivers", "applies only with platforms");
        return;
      }
      if (!roles.transmitter)
        reject("$.radar.transmitter", "required with platforms: {platform: name}");
      if (!roles.receivers)
        reject("$.radar.receivers", "required with platforms: [{platform: name}]");
      if (roles.receivers->size() > 1)
        reject("$.radar.receivers", "multiple receivers are not supported yet");
      if (roles.receivers->empty()) reject("$.radar.receivers", "expected one receiver");
      const auto find = [&](const PlatformRole& role) -> const Platform& {
        for (const auto& [name, platform] : platforms)
          if (name == role.platform) return platform;
        reject(role.path, "names no platform in platforms");
      };
      const PlatformRole& transmitter = *roles.transmitter;
      const PlatformRole& receiver = roles.receivers->front();
      scenario.platform = find(transmitter);
      const Platform& receiving = find(receiver);
      for (const auto& [name, platform] : platforms)
        if (name != transmitter.platform && name != receiver.platform)
          reject("$.platforms." + name, "is not used by radar.transmitter or radar.receivers");
      // A receiver on the transmitter's platform is monostatic.
      if (receiver.platform != transmitter.platform) scenario.receiver_platform = receiving;
    }

    // What a bistatic radar does not support yet once every section is read:
    // a polarized antenna and the receiver's STC. Mode, domain, clutter and
    // terrain are refused before their sections are read.
    void check_bistatic(const Scenario& scenario) {
      if (!scenario.receiver_platform) return;
      const Radar& radar = scenario.radar;
      if (!radar.polarized_key.empty())
        refuse_bistatic("$.radar." + radar.polarized_key, "a polarized antenna");
      for (const ReceiverEffect& effect : radar.receiver)
        if (effect.name == "receiver_stc") refuse_bistatic("$.radar.receiver.stc", "stc");
    }

    Image parse_image(Reader reader, const Radar& radar, Domain domain) {
      Image image;
      image.center_m = reader.vector3("center_m");
      image.nx = reader.count("nx", 1);
      image.ny = reader.count("ny", 1);
      image.dx_m = reader.positive("dx_m");
      image.dy_m = reader.positive("dy_m");
      image.x_direction = reader.vector3("x_direction", {1, 0, 0});
      image.y_direction = reader.vector3("y_direction", {0, 1, 0});

      if (domain == Domain::fd) {
        image.delay_support_s = {-1.0e-6, 1.0e-6};
        if (const Params* support = reader.find("delay_support_s")) {
          const std::string path = reader.path("delay_support_s");
          const ParamList bounds = list_value(*support, path);
          if (bounds.size != 2) reject(path, "expected [earliest, latest]");
          image.delay_support_s = {number_value(bounds.data[0], path + "[0]"),
                                   number_value(bounds.data[1], path + "[1]")};
          if (image.delay_support_s[0] > image.delay_support_s[1])
            reject(path, "earliest delay exceeds latest");
        }
        forbid(reader, "first_bin", "matched-filter bins apply to domain td");
        forbid(reader, "frequency_count", "matched-filter bins apply to domain td");
      } else {
        // Default: the central quarter of the fast-time FFT.
        image.frequency_count = reader.count("frequency_count", 1, radar.samples / 4 + 1);
        image.first_bin = reader.integer("first_bin", -(image.frequency_count - 1) / 2);
        forbid(reader, "delay_support_s", "delay support applies to domain fd");
      }

      // Windows, the normalization label and the image method go to the
      // imaging stage, which validates the method and its settings.
      // A window is a taper object ({family: ...}); absent means rectangular.
      Node stage = Node::map();
      for (const char* window : {"frequency_window", "pulse_window"})
        if (reader.has(window)) stage.set(window, reader.passthrough(window));
      stage.set("normalization_id", reader.text("normalization_id", "physical_image"));
      stage.set("method", reader.text("method"));
      if (reader.has("backprojection"))
        stage.set("backprojection", reader.passthrough("backprojection"));
      image.stage = stage;
      reader.finish();
      return image;
    }

    Processing parse_processing(std::optional<Reader> reader, const Scenario& scenario) {
      Processing processing;
      if (scenario.mode == Mode::sar) {
        if (!reader) reject("$.processing", "sar requires processing.image");
        processing.image = parse_image(reader->child("image"), scenario.radar, scenario.domain);
        reader->finish();
        return processing;
      }
      if (!reader) return processing;
      if (scenario.radar.ramp.ddm_transmitters)
        for (const char* step : {"range", "beam", "doppler", "cfar"})
          forbid(*reader, step, "FMCW DDM scenarios write raw IQ for standalone processing");

      if (scenario.mode == Mode::pd)
        processing.compress = reader->passthrough("compress");
      else
        processing.range = reader->passthrough("range");
      if (reader->has("beam")) processing.beam = reader->passthrough("beam");
      processing.doppler_authored = reader->has("doppler");
      processing.doppler = reader->passthrough("doppler");
      processing.cfar_authored = reader->has("cfar");
      processing.cfar = reader->passthrough("cfar");
      // PD's range taper and Doppler window, passed to compression and
      // range-Doppler, which validate them. The stage maps may not set them too.
      if (scenario.mode == Mode::pd) {
        const auto pass = [&](const char* key, Node& stage, const char* stage_key) {
          if (!reader->has(key)) return;
          if (stage.find(key) != nullptr)
            reject(reader->path(key), std::string("also set in ") + stage_key);
          stage.set(key, reader->passthrough(key));
        };
        pass("range_taper", processing.compress, "processing.compress");
        pass("doppler_window", processing.doppler, "processing.doppler");
      }
      reader->finish();
      return processing;
    }

    // A relative output.dir is resolved against the current working directory
    // and normalized, so the writers receive the absolute path they require.
    Output parse_output(Reader reader) {
      Output output;
      output.directory = reader.text("dir");
      if (output.directory.empty()) reject(reader.path("dir"), "must not be empty");
      std::filesystem::path directory(output.directory);
      if (directory.is_relative()) directory = std::filesystem::current_path() / directory;
      output.directory = directory.lexically_normal().string();
      output.incident = reader.boolean("incident", false);
      reader.finish();
      return output;
    }

    Execution parse_execution(std::optional<Reader> reader,
                              const Radar& radar,
                              bool sea,
                              bool meshes) {
      // A block holds at most 512 pulses in every mode, so the default block is
      // min(pulses, 512). A longer collection spans several blocks: PD processing assembles
      // its map on the last one, FMCW Doppler gathers every block into one map on the last one,
      // and SAR image formation adds every block's pulses. With a sea every mode defaults to
      // blocks of at most 16 pulses, the sea clutter's own default block: the clutter holds its
      // block scratch for the block size.
      constexpr std::int64_t kMaximumBlock = kMaximumBlockWindows;
      constexpr std::int64_t kSeaBlock = 16;
      Execution execution;
      execution.pulses_per_block = std::min(radar.pulses, sea ? kSeaBlock : kMaximumBlock);
      std::int64_t ddm_block_limit = kMaximumBlock;
      if (radar.ramp.ddm_transmitters) {
        const Node* history = radar.ramp.schedule.find("history_ramps");
        const std::int64_t history_count =
            history && history->kind() == Node::Kind::integer ? history->integer() : 0;
        ddm_block_limit = scene::detail::ddm_block_windows(radar.ramp.ddm_transmitters,
                                                           radar.pulses,
                                                           history_count,
                                                           kMaximumBlock,
                                                           meshes);
        if (ddm_block_limit < 1)
          reject("$.radar.ramp.history_ramps",
                 "DDM history exceeds the TX row budget for one ramp");
        execution.pulses_per_block = std::min(execution.pulses_per_block, ddm_block_limit);
      }
      execution.rng = Node::list({kDefaultRng[0], kDefaultRng[1]});
      execution.provenance_hash = kDefaultProvenanceHash;
      execution.stream_capacity = 1;
      execution.device_budget_bytes = 268435456;
      execution.pinned_budget_bytes = 33554432;
      execution.host_budget_bytes = 33554432;
      execution.work_limits = Node::map();
      execution.work_limits.set("max_carriers", 4096);
      execution.work_limits.set("max_paths", 100000000);
      execution.work_limits.set("max_bytes", 33554432);
      execution.authored_work_limits = Node::map();
      if (!reader) return execution;

      execution.pulses_per_block_authored = reader->has("pulses_per_block");
      execution.pulses_per_block = reader->count("pulses_per_block", 1, execution.pulses_per_block);
      if (execution.pulses_per_block > radar.pulses)
        reject(reader->path("pulses_per_block"), "exceeds radar.pulses");
      if (radar.ramp.ddm_transmitters && execution.pulses_per_block > ddm_block_limit)
        reject(reader->path("pulses_per_block"), "exceeds the FMCW DDM transmit-row limit");
      if (execution.pulses_per_block > kMaximumBlock)
        reject(reader->path("pulses_per_block"),
               meshes ? "exceeds the 512-pulse block limit of the complex-scene mechanisms"
                      : "exceeds the 512-pulse block limit");
      if (const Params* rng = reader->find("rng")) {
        const std::string path = reader->path("rng");
        const ParamList words = list_value(*rng, path);
        if (words.size != 2) reject(path, "expected two words, each an integer or 0x hex text");
        for (std::size_t i = 0; i < 2; ++i)
          if (words.data[i].kind != ParamKind::integer && words.data[i].kind != ParamKind::string)
            reject(path + "[" + std::to_string(i) + "]", "expected an integer or 0x hex text");
        execution.rng = Node::from_params(*rng, path);
      }
      execution.provenance_hash = reader->count("provenance_hash", 0, kDefaultProvenanceHash);
      execution.stream_capacity = reader->count("stream_capacity", 1, execution.stream_capacity);
      execution.device_budget_bytes =
          reader->count("device_budget_bytes", 1, execution.device_budget_bytes);
      execution.pinned_budget_bytes =
          reader->count("pinned_budget_bytes", 1, execution.pinned_budget_bytes);
      execution.host_budget_bytes =
          reader->count("host_budget_bytes", 1, execution.host_budget_bytes);
      execution.authored_work_limits = reader->passthrough("work_limits");
      execution.work_limits.merge(execution.authored_work_limits);
      // Pipeline execution keys the scenario does not derive pass through as authored.
      for (const char* key : {"pacing",
                              "blocks_in_flight",
                              "cuda_graphs",
                              "graph_cache_entries",
                              "graph_max_nodes",
                              "host_queue_depth",
                              "completed_queue_depth",
                              "host_memory_budget",
                              "replay_rate_hz"})
        if (const Params* value = reader->find(key))
          execution.options.set(key, Node::from_params(*value, reader->path(key)));
      // The memory plan's budget and latency keys; the block size and window bound are the
      // scenario's pulses_per_block.
      if (std::optional<Reader> memory_plan = reader->optional_child("memory_plan")) {
        Reader& plan = *memory_plan;
        for (const char* key : {"pulses_per_block", "maximum_windows"})
          if (plan.has(key))
            reject(plan.path(key), "the scenario derives it from execution.pulses_per_block");
        for (const char* key : {"efficiency_windows",
                                "natural_unit_windows",
                                "latency_budget_ns",
                                "maximum_window_interval_ns",
                                "memory_budget_bytes",
                                "host_memory_budget_bytes",
                                "external_device_live_bytes",
                                "external_host_live_bytes",
                                "external_device_headroom_bytes",
                                "external_host_headroom_bytes",
                                "shared_dram_host_reservation_bytes"})
          if (const Params* value = plan.find(key))
            execution.memory_plan.set(key, Node::from_params(*value, plan.path(key)));
        plan.finish();
      }
      reader->finish();
      return execution;
    }
  }  // namespace

  Scenario parse_scenario(const Params& root, const RunIdentity& identity) {
    Reader reader(root, "$");
    Scenario scenario;
    scenario.identity = identity;

    Reader header = reader.child("curf");
    if (header.integer("scenario") != 1) reject("$.curf.scenario", "unsupported scenario version");
    header.finish();

    const std::string mode = reader.choice("mode", {"pd", "fmcw", "sar"});
    const std::string domain = reader.choice("domain", {"td", "fd"}, "td");
    scenario.mode = mode == "pd" ? Mode::pd : mode == "fmcw" ? Mode::fmcw : Mode::sar;
    scenario.domain = domain == "td" ? Domain::td : Domain::fd;
    // A bistatic radar (platforms and a receiver on another platform) is PD-TD
    // with point targets only, so far.
    const RadarRoles roles = parse_roles(root);
    const bool named = reader.has("platforms");
    if (named && roles.bistatic()) {
      if (scenario.mode != Mode::pd) refuse_bistatic("$.mode", "mode " + mode);
      if (scenario.domain != Domain::td) refuse_bistatic("$.domain", "domain " + domain);
      for (const char* key : {"clutter", "terrain", "sea", "meshes", "mesh_scene", "wakes"})
        if (reader.has(key)) refuse_bistatic(reader.path(key), key);
    }
    if (scenario.domain == Domain::fd && scenario.mode != Mode::sar)
      reject("$.domain", "domain fd is supported for mode sar only");

    scenario.epoch_gps_ns = reader.count("epoch_gps_ns", 0);
    if (std::optional<Reader> clutter = reader.optional_child("clutter"))
      scenario.clutter = parse_clutter(*clutter, scenario.mode);
    if (std::optional<Reader> terrain = reader.optional_child("terrain"))
      scenario.terrain = parse_terrain(*terrain, scenario.mode);
    if (std::optional<Reader> sea = reader.optional_child("sea"))
      scenario.sea = parse_sea(*sea,
                               scenario.mode,
                               scenario.clutter.has_value() || scenario.terrain.has_value());
    // A mesh with a scattering method, like clutter, terrain or a sea, makes targets optional.
    bool scattering_meshes = false;
    if (const Params* meshes = member(&root, "meshes"); meshes && meshes->kind == ParamKind::object)
      for (std::size_t i = 0; i < meshes->value.object.size; ++i)
        scattering_meshes = scattering_meshes ||
                            member(&meshes->value.object.data[i].value, "scattering") != nullptr;
    scenario.scene = parse_scene(reader.optional_child("scene"),
                                 scenario.clutter.has_value() || scenario.terrain.has_value() ||
                                     sea_clutter(scenario) || scattering_meshes);
    // `platform` is the monostatic form; `platforms` names the transmitting
    // and receiving platforms that radar.transmitter and radar.receivers use.
    if (named && reader.has("platform"))
      reject("$.platform",
             "platform and platforms are exclusive: use platform alone (monostatic) or platforms "
             "with radar.transmitter and radar.receivers");
    std::vector<std::pair<std::string, Platform>> platforms;
    std::int64_t last_entity = 1;
    if (named) {
      platforms = parse_platforms(reader.get("platforms"));
      for (const auto& entry : platforms)
        last_entity = std::max(last_entity, entry.second.entity_id);
    } else if (std::optional<Reader> platform = reader.optional_child("platform")) {
      scenario.platform = parse_platform(*platform, 1);
      last_entity = scenario.platform.entity_id;
    }
    scenario.kinematics = parse_kinematics(reader.passthrough("kinematics"), last_entity + 1);
    for (const KinematicsModel& model : scenario.kinematics)
      if (model.type == "seakeeping" && !scenario.sea)
        reject("$.kinematics." + model.name,
               "a seakeeping model needs the sea section: the hull rides the sea's waves");
    // Entity IDs after the kinematics models': the terrain objects, then the meshes' own linear
    // motions (assigned once the meshes are read), each in authored order.
    std::int64_t next_entity =
        last_entity + 1 + static_cast<std::int64_t>(scenario.kinematics.size());
    if (scenario.terrain)
      for (TerrainObject& object : scenario.terrain->objects) object.entity_id = next_entity++;
    resolve_platform_motion(scenario.platform,
                            "$.platform.kinematics",
                            scenario.kinematics,
                            scenario.domain);
    for (const auto& [name, platform] : platforms)
      resolve_platform_motion(platform,
                              "$.platforms." + name + ".kinematics",
                              scenario.kinematics,
                              scenario.domain);
    for (std::size_t i = 0; i < scenario.scene.targets.size(); ++i) {
      const std::string& name = scenario.scene.targets[i].kinematics;
      if (name.empty()) continue;
      bool found = false;
      for (const KinematicsModel& model : scenario.kinematics) found = found || model.name == name;
      if (!found)
        reject("$.scene.targets[" + std::to_string(i) + "].kinematics",
               "names no kinematics model");
    }
    scenario.radar = parse_radar(reader.child("radar"), scenario.mode, scenario.domain);
    resolve_platforms(scenario, roles, platforms, named);
    check_bistatic(scenario);
    check_sea(scenario);
    if (const Params* meshes = reader.find("meshes")) {
      scenario.meshes = parse_meshes(*meshes, scenario);
      for (Mesh& mesh : scenario.meshes)
        if (mesh.placement == MeshPlacement::linear) mesh.entity_id = next_entity++;
    }
    if (reader.has("mesh_scene"))
      scenario.mesh_scene = parse_mesh_scene(reader.passthrough("mesh_scene"), scenario);
    if (reader.has("wakes")) scenario.wakes = parse_wakes(reader.passthrough("wakes"), scenario);
    resolve_meshes(scenario);
    check_sea_readers(scenario);
    scenario.processing = parse_processing(reader.optional_child("processing"), scenario);
    scenario.output = parse_output(reader.child("output"));
    scenario.execution = parse_execution(reader.optional_child("execution"),
                                         scenario.radar,
                                         sea_clutter(scenario),
                                         !scenario.meshes.empty());
    reader.finish();
    return scenario;
  }
}  // namespace curf::scenario_detail
