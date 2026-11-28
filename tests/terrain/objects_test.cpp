// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Checks of static objects in the terrain clutter: curf.terrain.clutter with
// curf.terrain.placement models in its `objects` slot on crafted scenes through the
// mechanism harness (clearing under the footprints, the object shadow against h tan(theta),
// slot refusals), and one end-to-end scene composed from the built plug-ins: a building and a
// car (curf.complex_scene.mesh bound to placements, physical optics) with terrain clutter.
// One GPU.
//
// Usage: curf_terrain_objects_test <check> <terrain plug-in> <simulation plug-in>
//                                     <complex-scene plug-in or none>

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <curf/simulator/runtime/run_context.hpp>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "check_log.hpp"
#include "device_support.hpp"
#include "objects_support.hpp"
#include "placement_reference.hpp"

#ifndef CURF_TERRAIN_TEST_MESHES_DIR
#error "CURF_TERRAIN_TEST_MESHES_DIR must name tests/terrain/meshes"
#endif

namespace {

  using namespace terrain_test;
  namespace mech = terrain_test::mechanism;
  namespace pl = terrain_test::placement;
  namespace ob = terrain_test::objects;

  constexpr double kSpacing = 0.5;  // L, the layer and patch spacing of the crafted scenes
  constexpr double kShadowBand = 2.5 * kSpacing;  // the shadow edge band: 2.5 L

  pl::PlacementSpec object(double x,
                           double y,
                           double heading,
                           const char* mode,
                           double length,
                           double width,
                           double height) {
    pl::PlacementSpec s;
    s.x = x;
    s.y = y;
    s.heading_deg = heading;
    s.mode = std::string(mode);
    s.length = length;
    s.width = width;
    s.height = height;
    return s;
  }

  struct Start {
    mech::Runtime runtime;
    mech::PluginModels plugin;
  };

  bool start(CheckLog& log, Start& s) {
    if (!s.runtime.create(log) || !s.plugin.load(log)) return false;
    return log.is_true(std::string("the plug-in registers ") + pl::kPlacementName,
                       s.plugin.registration(pl::kPlacementName) != nullptr);
  }

  // Radar position of a static look at incidence theta along +y, slant range `slant`.
  mech::Vec3 radar_for(double theta_deg, double slant) {
    return mech::tx_for(mech::deg(theta_deg), mech::deg(90.0), slant);
  }

  // Ground distance over which a ray from P toward the radar stays below z_top (0 when P is
  // above it): the reach of anything up to z_top on P's visibility.
  double reach(const mech::Vec3& p, const mech::Vec3& radar, double z_top) {
    if (p.z >= z_top) return 0.0;
    return (z_top - p.z) * std::hypot(radar.x - p.x, radar.y - p.y) / (radar.z - z_top);
  }

  // Inside an object's influence: within `margin` of a footprint, or a footprint within the
  // reach of P's ray toward the radar.
  bool influenced(const mech::Vec3& p,
                  const mech::Vec3& radar,
                  double z_top,
                  const std::vector<pl::Footprint>& footprints,
                  double margin) {
    const double horizontal = std::hypot(radar.x - p.x, radar.y - p.y);
    const double dx = (radar.x - p.x) / horizontal;
    const double dy = (radar.y - p.y) / horizontal;
    const double s = reach(p, radar, z_top);
    for (const pl::Footprint& f : footprints) {
      if (pl::sweep_hits(f, margin, p.x, p.y, dx, dy, s)) return true;
    }
    return false;
  }

  // ======================================================================================
  // objects_slot: the clutter declares `objects` as a repeated, optional IKinematics slot
  // ======================================================================================

  int objects_slot() {
    CheckLog log("terrain.objects.objects_slot");
    Start s;
    if (!start(log, s)) return log.finish();
    const curf::ModelRegistration* registration = s.plugin.registration(mech::kClutterModelName);
    const std::int32_t index = pl::slot_index(registration, ob::kObjectsSlotName);
    if (!log.is_true("curf.terrain.clutter declares a slot `objects`", index >= 0))
      return log.finish();
    const curf::ModelSlotInfo& slot = registration->models[index];
    log.is_true("objects: interface IKinematics",
                std::string(slot.interface_id) == "IKinematics",
                slot.interface_id);
    log.is_true("objects: repeated", slot.repeated);
    log.is_true("objects: optional", slot.optional);
    return log.finish();
  }

  // ======================================================================================
  // objects_refusals: only placements of the clutter's own surface are accepted
  // ======================================================================================

  mech::CraftedScene small_scene() {
    mech::CraftedScene scene(-16.0, -16.0, kSpacing, 64, 64);
    scene.add_shrub(1, -14.0, -14.0);
    return scene;
  }

  int objects_refusals() {
    CheckLog log("terrain.objects.objects_refusals");
    Start s;
    if (!start(log, s)) return log.finish();
    const mech::CraftedScene scene = small_scene();
    const mech::MechanismConfig config = mech::whole_scene(scene);
    const pl::PlacementSpec car = object(2.0, 1.0, 20.0, "conform", 4.5, 1.8, 1.5);
    const auto refused = [&](const curf::Status& bind, ob::ObjectsRun& run) {
      return !curf::is_ok(bind) || !curf::is_ok(run.prepare_clutter());
    };
    {  // control: a placement of the same surface
      ob::ObjectsRun run;
      const auto dir = fresh_directory("objects_refusals_control");
      if (run.make_surface(log, s.runtime, s.plugin, dir, scene) &&
          log.status_ok("place the car", run.add_placement(s.plugin, car)) &&
          run.make_clutter(log, s.plugin, config)) {
        const curf::Status bound = run.bind({run.placement(0).model()});
        log.status_ok("control: bind a placement of the same surface", bound);
        log.status_ok("control: prepare", run.prepare_clutter());
      }
      remove_if_passed(log, dir);
    }
    {  // an IKinematics that is not a placement
      ob::ObjectsRun run;
      const auto dir = fresh_directory("objects_refusals_platform");
      mech::TestPlatform platform({0.0, -3000.0, 2000.0}, {100.0, 0.0, 0.0});
      if (run.make_surface(log, s.runtime, s.plugin, dir, scene) &&
          run.make_clutter(log, s.plugin, config)) {
        log.is_true("a non-placement IKinematics in objects is refused at bind or prepare",
                    refused(run.bind({&platform}), run));
      }
      remove_if_passed(log, dir);
    }
    {  // a placement bound to another surface
      ob::ObjectsRun run, other;
      const auto dir = fresh_directory("objects_refusals_other");
      const auto other_dir = fresh_directory("objects_refusals_other_surface");
      if (run.make_surface(log, s.runtime, s.plugin, dir, scene) &&
          other.make_surface(log, s.runtime, s.plugin, other_dir, scene) &&
          log.status_ok("place the car on the other surface",
                        run.add_placement(s.plugin, car, other.surface())) &&
          run.make_clutter(log, s.plugin, config)) {
        log.is_true("a placement of another surface is refused at bind or prepare",
                    refused(run.bind({run.placement(0).model()}), run));
      }
      remove_if_passed(log, dir);
      remove_if_passed(log, other_dir);
    }
    return log.finish();
  }

  // ======================================================================================
  // clearing: no terrain carrier under a footprint; every carrier outside the objects'
  // influence identical to the run without objects
  // ======================================================================================

  mech::CraftedScene clearing_scene() {
    mech::CraftedScene scene(-32.0, -32.0, kSpacing, 128, 128);
    const auto block = [](double x, double y) {
      return x >= -24.0 && x <= 4.0 && y >= -16.0 && y <= 16.0;
    };
    scene.set_class(kForestBroadleaf, block);
    scene.set_canopy(kBroadleaf, 4.0F, 14.0F, block);
    std::uint64_t id = 1001;
    for (double x = -21.0; x <= 3.0; x += 6.0) {
      for (double y = -13.0; y <= 11.0; y += 6.0) {
        scene.add_tree(id++, x, y, kBroadleaf, 14.0F, 4.0F, 0.4F, 3.0F);
      }
    }
    scene.add_cylinder_crown(16.0, 10.0, 2.5, kBroadleaf, 3.0F, 10.0F);
    scene.add_tree(2001, 16.0, 10.0, kBroadleaf, 10.0F, 3.0F, 0.3F, 2.5F);
    return scene;
  }

  int clearing() {
    CheckLog log("terrain.objects.clearing");
    Start s;
    if (!start(log, s)) return log.finish();
    const mech::CraftedScene scene = clearing_scene();
    const mech::MechanismConfig config = mech::whole_scene(scene);
    const std::vector<pl::PlacementSpec> objects{
        object(-8.0, 1.0, 30.0, "upright", 16.0, 10.0, 8.0),
        object(16.0, -12.0, -60.0, "conform", 4.5, 1.8, 1.5)};
    std::vector<pl::Footprint> footprints;
    for (const auto& o : objects) footprints.push_back(o.footprint());
    const mech::Vec3 radar = radar_for(45.0, 3000.0);
    const std::vector<mech::Row> rows = mech::static_rows(radar, 2, 1e-3);
    mech::Series without, with;
    without.keep_positions = with.keep_positions = true;
    {
      ob::ObjectsRun run;
      const auto dir = fresh_directory("clearing_without");
      if (!run.start(log, s.runtime, s.plugin, dir, scene, config, {}) ||
          !run.run(log, rows, 0, 0, without)) {
        return log.finish();
      }
      remove_if_passed(log, dir);
    }
    {
      ob::ObjectsRun run;
      const auto dir = fresh_directory("clearing_with");
      if (!run.start(log, s.runtime, s.plugin, dir, scene, config, objects) ||
          !run.run(log, rows, 0, 0, with)) {
        return log.finish();
      }
      remove_if_passed(log, dir);
    }
    log.equal("labels seen twice in a block (with objects)", with.duplicates, 0);
    log.equal("nonfinite carriers (with objects)", with.nonfinite, 0);

    // Preconditions: the run without objects has ground, canopy and trunk carriers under the
    // eroded building footprint and ground carriers under the eroded car footprint.
    std::array<std::int64_t, 3> under_building{0, 0, 0};
    std::int64_t under_car = 0;
    without.each(mech::kGround, [&](const mech::Carrier& c) {
      if (ob::lit(c, 0) && footprints[1].contains(c.position.x, c.position.y, -kSpacing))
        ++under_car;
    });
    for (const mech::Carrier& c : without.carriers) {
      if (ob::lit(c, 0) && footprints[0].contains(c.position.x, c.position.y, -kSpacing) &&
          c.label.component() >= 0 && c.label.component() <= 2) {
        ++under_building[static_cast<std::size_t>(c.label.component())];
      }
    }
    log.at_least("without objects: ground carriers under the eroded building",
                 static_cast<double>(under_building[0]),
                 1);
    log.at_least("without objects: canopy carriers under the eroded building",
                 static_cast<double>(under_building[1]),
                 1);
    log.at_least("without objects: trunk carriers under the eroded building",
                 static_cast<double>(under_building[2]),
                 1);
    log.at_least("without objects: ground carriers under the eroded car",
                 static_cast<double>(under_car),
                 1);

    // Nothing under a footprint eroded by the dither bound L.
    std::int64_t inside = 0;
    for (const mech::Carrier& c : with.carriers) {
      for (std::size_t r = 0; r < rows.size(); ++r) {
        if (!ob::lit(c, r)) continue;
        for (const pl::Footprint& f : footprints)
          inside += f.contains(c.position.x, c.position.y, -kSpacing) ? 1 : 0;
      }
    }
    log.equal("carriers with objects under an eroded footprint (row x carrier)", inside, 0);

    // Outside the influence zones every carrier is bitwise the run without objects, and no carrier
    // is new anywhere.
    double z_top = scene.max_surface();
    for (const auto& o : objects) z_top = std::max(z_top, o.height);
    z_top += 0.5;
    const double margin = kSpacing + 0.1;
    std::int64_t compared = 0, changed = 0, missing = 0, extra = 0;
    for (const mech::Carrier& a : without.carriers) {
      if (influenced(a.position, radar, z_top, footprints, margin)) continue;
      const mech::Carrier* b = with.find({a.label.class_id, a.label.instance_id});
      if (b == nullptr) {
        missing += ob::lit(a, 0) ? 1 : 0;
        continue;
      }
      ++compared;
      bool same = std::memcmp(a.raw.data(), b->raw.data(), sizeof(a.raw[0])) == 0;
      for (std::size_t r = 0; r < rows.size(); ++r) {
        same =
            same && a.present[r] == b->present[r] && ob::same_bits(a.amplitude[r], b->amplitude[r]);
      }
      changed += same ? 0 : 1;
    }
    for (const mech::Carrier& b : with.carriers) {
      if (without.find({b.label.class_id, b.label.instance_id}) == nullptr && ob::lit(b, 0))
        ++extra;
    }
    log.at_least("carriers compared outside the influence zones",
                 static_cast<double>(compared),
                 1000);
    log.equal(
        "carriers outside the influence zones that differ (position, presence, amplitude bits)",
        changed,
        0);
    log.equal("carriers outside the influence zones missing with objects", missing, 0);
    log.equal("carriers with objects that the run without objects lacks", extra, 0);

    // The exact rule through the carrier labels: a ground or canopy carrier's instance_id is its
    // patch p, whose nominal center is the patch-grid center; a trunk's is the instance-table id,
    // whose stem is the table's (x, y). Every carrier whose nominal point lies in a closed
    // footprint is dark with objects (points within 1e-6 m of an edge skipped), and so is checked
    // against the run without objects, where it was lit.
    const mech::PatchGrid patches = mech::patch_grid(config, kSpacing);
    std::map<std::int64_t, std::array<double, 2>> stems;
    for (const mech::InstanceRow& tree : scene.instances) {
      stems[static_cast<std::int64_t>(tree.id)] = {tree.x, tree.y};
    }
    const auto nominal = [&](const mech::Carrier& c, std::array<double, 2>& point) {
      if (c.label.component() == mech::kTrunk) {
        const auto it = stems.find(c.label.instance_id);
        if (it == stems.end()) return false;
        point = it->second;
        return true;
      }
      if (c.label.instance_id < 0 || c.label.instance_id >= patches.count()) return false;
      point = {patches.cx(c.label.instance_id), patches.cy(c.label.instance_id)};
      return true;
    };
    std::array<std::int64_t, 3> nominal_inside{0, 0, 0};
    std::int64_t unknown = 0, rule_violations = 0;
    for (const mech::Carrier& a : without.carriers) {
      std::array<double, 2> point{};
      if (!nominal(a, point)) {
        ++unknown;
        continue;
      }
      bool in = false, near_edge = false;
      for (const pl::Footprint& f : footprints) {
        in = in || f.contains(point[0], point[1]);
        near_edge = near_edge ||
                    (f.contains(point[0], point[1], 1e-6) != f.contains(point[0], point[1], -1e-6));
      }
      if (!in || near_edge || !ob::lit(a, 0)) continue;
      const int component = a.label.component();
      if (component >= 0 && component <= 2) ++nominal_inside[static_cast<std::size_t>(component)];
      const mech::Carrier* b = with.find({a.label.class_id, a.label.instance_id});
      bool dark = true;
      for (std::size_t r = 0; r < rows.size(); ++r)
        dark = dark && (b == nullptr || !ob::lit(*b, r));
      rule_violations += dark ? 0 : 1;
    }
    log.equal("carriers whose label names no patch or stem", unknown, 0);
    log.at_least("lit ground carriers with the patch center in a footprint",
                 static_cast<double>(nominal_inside[0]),
                 1);
    log.at_least("lit canopy carriers with the patch center in a footprint",
                 static_cast<double>(nominal_inside[1]),
                 1);
    log.at_least("lit trunk carriers with the stem in a footprint",
                 static_cast<double>(nominal_inside[2]),
                 1);
    log.equal("carriers with the nominal point in a footprint still lit with objects",
              rule_violations,
              0);
    return log.finish();
  }

  // ======================================================================================
  // shadow_length: an upright 10 x 10 x 12 m box on flat bare soil lit along +y at 50 deg; the
  // ground behind it is dark for h (y_wall - R_y) / (R_z - h) (= h tan(theta) far away)
  // ======================================================================================

  int shadow_length() {
    CheckLog log("terrain.objects.shadow_length");
    Start s;
    if (!start(log, s)) return log.finish();
    mech::CraftedScene scene(-24.0, -16.0, kSpacing, 96, 128);
    scene.set_class(kBareSoil, [](double, double) { return true; });
    scene.add_shrub(1, -22.0, 46.0);
    const mech::MechanismConfig config = mech::whole_scene(scene);
    const double h = 12.0;
    const pl::PlacementSpec box = object(0.0, 0.0, 0.0, "upright", 10.0, 10.0, h);
    const double theta = 50.0;
    const double slant = 2000.0 / std::cos(mech::deg(theta));
    const mech::Vec3 radar = radar_for(theta, slant);
    const std::vector<mech::Row> rows = mech::static_rows(radar, 2, 1e-3);
    const double wall = 5.0;
    const double expected = h * (wall - radar.y) / (radar.z - h);
    log.note("expected shadow length " + format(expected) +
             " m; h tan(theta) = " + format(h * std::tan(mech::deg(theta))) + " m");
    mech::Series without, with;
    without.keep_positions = with.keep_positions = true;
    {
      ob::ObjectsRun run;
      const auto dir = fresh_directory("shadow_without");
      if (!run.start(log, s.runtime, s.plugin, dir, scene, config, {}) ||
          !run.run(log, rows, 0, 0, without)) {
        return log.finish();
      }
      remove_if_passed(log, dir);
    }
    {
      ob::ObjectsRun run;
      const auto dir = fresh_directory("shadow_with");
      if (!run.start(log, s.runtime, s.plugin, dir, scene, config, {box}) ||
          !run.run(log, rows, 0, 0, with)) {
        return log.finish();
      }
      remove_if_passed(log, dir);
    }
    const double far = 30.0;  // the strip ends 30 m behind the wall
    std::int64_t strip = 0, strip_lit_with = 0, dark_checked = 0, dark_violations = 0,
                 lit_checked = 0, lit_violations = 0, front_checked = 0, front_violations = 0,
                 geometric_disagreements = 0;
    for (const mech::Carrier& a : without.carriers) {
      if (a.label.component() != mech::kGround || std::abs(a.position.x) > 3.0) continue;
      const mech::Carrier* b = with.find({a.label.class_id, a.label.instance_id});
      const auto identical = [&]() {
        if (b == nullptr || std::memcmp(a.raw.data(), b->raw.data(), sizeof(a.raw[0])) != 0)
          return false;
        for (std::size_t r = 0; r < rows.size(); ++r) {
          if (a.present[r] != b->present[r] || !ob::same_bits(a.amplitude[r], b->amplitude[r]))
            return false;
        }
        return true;
      };
      const double d = a.position.y - wall;
      if (a.position.y <= -wall - kSpacing && a.position.y >= -16.0 + kSpacing) {
        ++front_checked;
        front_violations += identical() ? 0 : 1;
        continue;
      }
      if (d < kSpacing || d > far || !ob::lit(a, 0)) continue;
      ++strip;
      const bool lit_with = b != nullptr && ob::lit(*b, 0);
      strip_lit_with += lit_with ? 1 : 0;
      const bool geometric_dark = pl::segment_hits_box(box.footprint(),
                                                       0.0,
                                                       h,
                                                       {a.position.x, a.position.y, a.position.z},
                                                       {radar.x, radar.y, radar.z});
      if (d <= expected - kShadowBand) {
        ++dark_checked;
        geometric_disagreements += geometric_dark ? 0 : 1;
        bool dark = true;
        for (std::size_t r = 0; r < rows.size(); ++r)
          dark = dark && (b == nullptr || !ob::lit(*b, r));
        dark_violations += dark ? 0 : 1;
      } else if (d >= expected + kShadowBand) {
        ++lit_checked;
        geometric_disagreements += geometric_dark ? 1 : 0;
        lit_violations += identical() ? 0 : 1;
      }
    }
    log.equal("FP64 segment-box test disagrees with the closed-form length outside the band",
              geometric_disagreements,
              0);
    log.at_least("strip carriers without the box (|x| <= 3, L <= d <= 30 m)",
                 static_cast<double>(strip),
                 200);
    log.at_least("dark-zone carriers checked", static_cast<double>(dark_checked), 50);
    log.equal("dark zone (d <= l - 2.5 L): carriers lit with the box", dark_violations, 0);
    log.at_least("lit-zone carriers checked", static_cast<double>(lit_checked), 50);
    log.equal("lit zone (d >= l + 2.5 L): carriers not bitwise the run without the box",
              lit_violations,
              0);
    log.at_least("radar-side carriers checked", static_cast<double>(front_checked), 50);
    log.equal("radar side of the box: carriers not bitwise the run without the box",
              front_violations,
              0);
    if (strip > 0) {
      const double measured =
          kSpacing + (far - kSpacing) *
                         (1.0 - static_cast<double>(strip_lit_with) / static_cast<double>(strip));
      log.near_abs("shadow length from the dark fraction of the strip (m)",
                   measured,
                   expected,
                   kShadowBand);
    }
    return log.finish();
  }

  // ======================================================================================
  // scene: a building and a car on generated terrain with clutter, composed end to end
  // ======================================================================================

  // Build-tree plug-ins reach their private libraries (the simulation plug-in's
  // libcurf_simulation) through a RUNPATH with an empty, relative entry, which the sealed
  // loader refuses. Loading those libraries first, as the session metadata test does, lets the
  // loader accept them as already loaded. The handles stay open for the process.
  bool preload_private_libraries(CheckLog& log, const std::vector<std::string>& plugins) {
    bool loaded = true;
    for (const std::string& plugin : plugins) {
      std::error_code error;
      for (const auto& entry :
           std::filesystem::directory_iterator(std::filesystem::path(plugin).parent_path(),
                                               error)) {
        const std::string name = entry.path().filename().string();
        if (!name.starts_with("lib") || !name.ends_with(".so") || name.ends_with("_plugin.so"))
          continue;
        const bool opened = dlopen(entry.path().c_str(), RTLD_NOW | RTLD_LOCAL) != nullptr;
        loaded = log.is_true("preload the private library " + entry.path().string(),
                             opened,
                             opened ? "" : dlerror()) &&
                 loaded;
      }
      if (error)
        loaded = log.is_true("list the plug-in directory of " + plugin, false, error.message()) &&
                 loaded;
    }
    return loaded;
  }

  // The run context of scene_pipeline_yaml: its identity (run 997016044, scenario 991, scene
  // version 17, device 0), an empty frame and the clock and phase reference 1 of its timeline at
  // the scene epoch. The mesh and PO models are point models, which prepare only with an owned
  // scene and phases, as curf-run builds them from the pipeline.
  std::string scene_run_context(const ob::ScenePipeline& p) {
    const std::string epoch = std::to_string(p.epoch_ns);
    return "{\"curf_run_context\": {\"schema\": 1}, \"run_id\": 997016044, \"device\": 0, "
           "\"scenario_id\": 991, "
           "\"scene_version\": 17, \"frame\": {\"crs\": \"\", \"reference_anchor\": [0, 0, 0], "
           "\"recenter_origin\": "
           "[0, 0, 0]}, \"clocks\": [{\"id\": 1, \"origin_gps_ns\": " +
           epoch +
           "}], \"phases\": [{\"id\": 1, "
           "\"clock_id\": 1, \"origin_gps_ns\": " +
           epoch + ", \"phase_cycles\": 0}]}\n";
  }

  // ob::compose_and_run, prepared in a run context (the steps curf-run takes). The context
  // outlives the composition.
  bool compose_in_context(CheckLog& log,
                          const std::string& yaml,
                          const std::string& context_yaml,
                          const std::vector<std::string>& plugins,
                          const std::vector<std::string>& stages,
                          ob::ComposedRun& out) {
    curf::config::Error error{};
    curf::RunContextOwner context;
    const auto fail = [&](const char* step, const curf::Status& status) {
      out.stage = step;
      out.message = std::string(error.path) + " " + error.message + " " +
                    (status.message ? status.message : "");
      return log.is_true(std::string("composition: ") + step, false, out.message);
    };
    curf::Status status =
        curf::RunContextOwner::from_yaml(ob::text_view(context_yaml), context, error);
    if (!curf::is_ok(status)) return fail("run context", status);
    curf::RunContext run{};
    status = context.context(run);
    if (!curf::is_ok(status)) return fail("run context", status);
    bool completed = false;
    {
      curf::Composition composition;
      // As curf-run: drain the composition, then the run context, while the composition (and
      // so the streams it registered with the context) is alive, on every exit path.
      struct Cleanup {
        curf::Composition& composition;
        curf::RunContextOwner& context;
        bool finished = false;
        curf::Status close() {
          finished = true;
          curf::Status result = composition.drain();
          const curf::Status context_status = context.drain();
          return curf::is_ok(result) ? context_status : result;
        }
        ~Cleanup() {
          if (!finished) static_cast<void>(close());  // A destructor cannot report a failure.
        }
      } cleanup{composition, context};
      for (const std::string& plugin : plugins) {
        status = composition.load_plugin({plugin.c_str()}, error);
        if (!curf::is_ok(status)) return fail("load_plugin", status);
      }
      status = composition.configure_yaml(ob::text_view(yaml), nullptr, 0, error);
      if (!curf::is_ok(status)) return fail("configure", status);
      status = context.check_composition(composition, error);
      if (!curf::is_ok(status)) return fail("check_composition", status);
      status = composition.prepare(run, context.owner(), error);
      if (!curf::is_ok(status)) return fail("prepare", status);
      out.carriers.assign(stages.size(), {});
      for (std::size_t i = 0; i < composition.block_count(); ++i) {
        curf::BlockHeader header{};
        status = composition.block_at(i, header);
        if (!curf::is_ok(status)) return fail("block_at", status);
        curf::StepResult result = composition.step(header);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(600);
        while (result.state != curf::StepState::completed &&
               result.state != curf::StepState::failed) {
          if (std::chrono::steady_clock::now() > deadline)
            return fail("step (timeout)", result.status);
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          result = result.state == curf::StepState::back_pressure ? composition.step(header)
                                                                  : composition.poll();
        }
        if (result.state != curf::StepState::completed) return fail("step", result.status);
        for (std::size_t s = 0; s < stages.size(); ++s) {
          curf::OutputLease lease;
          const std::string port = "carrier";
          status = composition.output(ob::text_view(stages[s]), ob::text_view(port), lease);
          if (!curf::is_ok(status)) return fail("output", status);
          std::vector<ob::PublishedRow> rows;
          if (!ob::read_published(log,
                                  *static_cast<const curf::CarrierBatch*>(lease.view().data),
                                  rows)) {
            return false;
          }
          out.carriers[s].insert(out.carriers[s].end(), rows.begin(), rows.end());
        }
      }
      status = cleanup.close();
      if (!curf::is_ok(status)) return fail("drain the composition and the run context", status);
      completed = true;
    }
    out.stage = "ok";
    return completed;
  }

  int scene() {
    CheckLog log("terrain.objects.scene");
    if (!log.is_true("the complex-scene plug-in is built",
                     ob::complex_scene_plugin_path != "none",
                     ob::complex_scene_plugin_path)) {
      return log.finish();
    }
    const auto dir = fresh_directory("scene_layers");
    TerrainScene terrain;
    terrain.seed = 404;
    terrain.origin_m = {-40.0, -40.0};
    terrain.extent_m = {80.0, 80.0};
    terrain.spacing_m = kSpacing;
    terrain.style = "rolling";
    terrain.elevation_range_m = 4.0;
    terrain.fractions = ClassFractions{0.10, 0.40, 0.20, 0.05, 0.20, 0.05, 0.0, 0.0};
    terrain.isolated_trees_per_km2 = 400.0;
    terrain.river = false;
    terrain.layers_export = dir.string();
    mech::MechanismConfig clutter;
    clutter.origin_m = {-40.0, -40.0};
    clutter.extent_m = {80.0, 80.0};
    clutter.patch_spacing_m = std::nullopt;         // the auto rule
    clutter.visibility_interval_ns = std::nullopt;  // the auto rule
    clutter.max_block_rows = 2;

    ob::ScenePipeline p;
    p.surface_params = scene_yaml(terrain);
    p.clutter_params = mech::clutter_yaml(clutter);
    p.objects = {object(-12.0, 8.0, 25.0, "upright", 16.0, 10.0, 8.0),
                 object(14.0, -10.0, -40.0, "conform", 4.5, 1.8, 1.5)};
    p.obj_paths = {std::string(CURF_TERRAIN_TEST_MESHES_DIR) + "/building.obj",
                   std::string(CURF_TERRAIN_TEST_MESHES_DIR) + "/car.obj"};
    p.max_tile_m = {1.0, 0.3};
    p.mesh_ids = {41, 42};
    const std::string yaml = ob::scene_pipeline_yaml(p);
    ob::ComposedRun run;
    const std::vector<std::string> plugins{ob::simulation_plugin_path,
                                           plugin_path,
                                           ob::complex_scene_plugin_path};
    if (!preload_private_libraries(log, plugins)) return log.finish();
    if (!compose_in_context(log,
                            yaml,
                            scene_run_context(p),
                            plugins,
                            {"terrain_scatter", "objects_scatter"},
                            run)) {
      std::cout << yaml;
      return log.finish();
    }
    log.equal("terrain rows published",
              static_cast<std::int64_t>(run.carriers[0].size()),
              p.pulses);
    log.equal("object rows published", static_cast<std::int64_t>(run.carriers[1].size()), p.pulses);

    // The expected poses from the exported elevation (the frozen definitions).
    pl::Terrain layers;
    if (!read_layers(log, dir, layers.layers)) return log.finish();
    std::vector<pl::ExpectedPose> expected;
    std::vector<pl::Footprint> footprints;
    for (const pl::PlacementSpec& o : p.objects) {
      expected.push_back(pl::expected_pose(layers, o));
      footprints.push_back(o.footprint());
    }
    const std::array<std::array<double, 3>, 2> half{{{8.0, 5.0, 8.0}, {2.25, 0.9, 1.5}}};
    std::array<double, 2> tolerance{};
    for (std::size_t k = 0; k < 2; ++k) {
      const double lever = std::hypot(half[k][0], half[k][1], half[k][2]);
      tolerance[k] =
          expected[k].z_tolerance + 0.01 +
          (p.objects[k].conform() ? lever * (expected[k].bounds.pitch + expected[k].bounds.roll)
                                  : 0.0);
    }

    for (std::size_t r = 0; r < run.carriers[1].size(); ++r) {
      const ob::PublishedRow& row = run.carriers[1][r];
      std::array<std::int64_t, 2> count{0, 0};
      std::array<std::int64_t, 2> outside_box{0, 0};
      std::int64_t stray = 0;
      double roof = -1e300;
      for (const pl::Vec3& q : row.position) {
        int owner = -1;
        for (int k = 0; k < 2; ++k) {
          if (footprints[static_cast<std::size_t>(k)].contains(q[0], q[1], 0.05)) owner = k;
        }
        if (owner < 0) {
          ++stray;
          continue;
        }
        const std::size_t k = static_cast<std::size_t>(owner);
        ++count[k];
        const pl::Pose& pose = expected[k].pose;
        const pl::Quat inverse{pose.attitude[0],
                               -pose.attitude[1],
                               -pose.attitude[2],
                               -pose.attitude[3]};
        const pl::Vec3 body =
            pl::rotate(inverse,
                       {q[0] - pose.position[0], q[1] - pose.position[1], q[2] - pose.position[2]});
        const bool in_box = std::abs(body[0]) <= half[k][0] + tolerance[k] &&
                            std::abs(body[1]) <= half[k][1] + tolerance[k] &&
                            body[2] >= -tolerance[k] && body[2] <= half[k][2] + tolerance[k];
        outside_box[k] += in_box ? 0 : 1;
        if (k == 0) roof = std::max(roof, body[2]);
      }
      const std::string at = "row " + std::to_string(r) + ": ";
      log.at_least(at + "building carriers", static_cast<double>(count[0]), 1);
      log.at_least(at + "car carriers", static_cast<double>(count[1]), 1);
      log.equal(at + "object carriers outside both footprints", stray, 0);
      log.equal(at + "building carriers off the posed 16 x 10 x 8 m box", outside_box[0], 0);
      log.equal(at + "car carriers off the posed 4.5 x 1.8 x 1.5 m box", outside_box[1], 0);
      if (count[0] > 0)
        log.near_abs(at + "highest building carrier, body z (the roof, m)",
                     roof,
                     8.0,
                     tolerance[0]);

      const ob::PublishedRow& ground = run.carriers[0][r];
      std::int64_t under = 0, canopy = 0;
      for (std::size_t c = 0; c < ground.position.size(); ++c) {
        const pl::Vec3& q = ground.position[c];
        for (const pl::Footprint& f : footprints)
          under += f.contains(q[0], q[1], -kSpacing) ? 1 : 0;
        if (!ground.class_id.empty() && (ground.class_id[c] >> 8) == mech::kCanopy) ++canopy;
      }
      log.at_least(at + "terrain carriers", static_cast<double>(ground.position.size()), 1000);
      log.equal(at + "terrain carriers under an eroded footprint", under, 0);
      if (!ground.class_id.empty()) {
        log.at_least(at + "canopy carriers (vegetation present)", static_cast<double>(canopy), 1);
      } else {
        log.note(at + "published terrain carriers carry no labels; canopy presence not checked");
      }
    }
    log.note("building base z " + format(expected[0].base_z, 9) + " m; car pitch " +
             format(expected[1].pose.pitch * 180.0 / kPi) + " deg, roll " +
             format(expected[1].pose.roll * 180.0 / kPi) + " deg");
    remove_if_passed(log, dir);
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 5) {
    ob::simulation_plugin_path = argv[3];
    ob::complex_scene_plugin_path = argv[4];
  }
  const std::array<NamedCheck, 5> checks{{
      {"objects_slot", objects_slot},
      {"objects_refusals", objects_refusals},
      {"clearing", clearing},
      {"shadow_length", shadow_length},
      {"scene", scene},
  }};
  return dispatch(argc, argv, checks, true);
}
