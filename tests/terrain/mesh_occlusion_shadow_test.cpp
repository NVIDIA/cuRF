// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Mesh shadows in the clutter (its `meshes` slot), on the mechanism and object harnesses with
// complex-scene mesh models created in process, against the FP64 segment-mesh reference
// (mesh_occlusion_reference.hpp):
// - shadow_box, shadow_raised, shadow_trunk, shadow_clearing, shadow_off, determinism, knots.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "mesh_occlusion_checks.hpp"

namespace terrain_test::mesh_occlusion_checks {

  namespace {

    // ======================================================================================
    // Row digests and the placement scenes
    // ======================================================================================

    struct Digest {
      std::uint64_t value = 1469598103934665603ULL;  // FNV-1a 64
      void add(const void* data, std::size_t bytes) {
        const auto* p = static_cast<const unsigned char*>(data);
        for (std::size_t k = 0; k < bytes; ++k) {
          value ^= p[k];
          value *= 1099511628211ULL;
        }
      }
      template <typename T>
      void add(const T& item) {
        add(&item, sizeof(T));
      }
    };

    // The clearing scene (objects_test.cpp clearing_scene).
    mech::CraftedScene clearing_scene() {
      mech::CraftedScene scene(-32.0, -32.0, kSpacing, 128, 128);
      const auto block = [](double x, double y) {
        return x >= -24.0 && x <= 4.0 && y >= -16.0 && y <= 16.0;
      };
      scene.set_class(kForestBroadleaf, block);
      scene.set_canopy(kBroadleaf, 4.0F, 14.0F, block);
      std::uint64_t id = 1001;
      for (double x = -21.0; x <= 3.0; x += 6.0)
        for (double y = -13.0; y <= 11.0; y += 6.0)
          scene.add_tree(id++, x, y, kBroadleaf, 14.0F, 4.0F, 0.4F, 3.0F);
      scene.add_cylinder_crown(16.0, 10.0, 2.5, kBroadleaf, 3.0F, 10.0F);
      scene.add_tree(2001, 16.0, 10.0, kBroadleaf, 10.0F, 3.0F, 0.3F, 2.5F);
      return scene;
    }

    // ======================================================================================
    // Mesh shadows in the clutter and the meshes slot's refusals
    // ======================================================================================

    constexpr double kMeshMargin_m = 1e-3;  // edge and end distance of the reference

    // One mesh per listed placement index, from `obj`.
    struct MeshSpec {
      std::size_t placement;
      std::string obj;
    };

    // A clutter run of `scene` with `objects` and, when given, meshes on them; the series of
    // `rows`, the posed triangles and the prepare log.
    struct ClutterRun {
      mech::Series series;
      std::vector<mesh_occlusion::Triangle> triangles;
      std::string log_text;
    };

    bool run_clutter(CheckLog& log,
                     mech::Runtime& runtime,
                     const mech::PluginModels& plugin,
                     const std::string& name,
                     const mech::CraftedScene& scene,
                     const mech::MechanismConfig& config,
                     const std::vector<pl::PlacementSpec>& objects,
                     const std::vector<MeshSpec>& meshes,
                     const mech::Setup& setup,
                     const std::vector<mech::Row>& rows,
                     ClutterRun& out) {
      out.series = {};
      out.series.keep_positions = true;
      MeshModels models;
      if (!meshes.empty() && !models.load(log)) return false;
      ob::ObjectsRun run;
      const auto dir = fresh_directory("mesh_occlusion_" + name);
      const ob::ObjectsRun::MeshHook hook = [&](ob::ObjectsRun& r,
                                                std::vector<curf::IModel*>& bound) {
        for (std::size_t k = 0; k < meshes.size(); ++k) {
          curf::IModel* model = nullptr;
          if (!log.status_ok(name + ": mesh " + std::to_string(k),
                             models.add(meshes[k].obj,
                                        61 + static_cast<std::int64_t>(k),
                                        r.placement(meshes[k].placement).model(),
                                        r.run_context(),
                                        model)))
            return false;
          bound.push_back(model);
        }
        return true;
      };
      StderrCapture capture;
      const bool captured = capture.begin();
      const bool started = run.start(log,
                                     runtime,
                                     plugin,
                                     dir,
                                     scene,
                                     config,
                                     objects,
                                     setup,
                                     meshes.empty() ? ob::ObjectsRun::MeshHook{} : hook);
      out.log_text = captured ? capture.end() : "";
      std::cerr << out.log_text;
      if (!started) return false;
      for (std::size_t first = 0; first < rows.size(); first += 16) {
        const std::vector<mech::Row> part(
            rows.begin() + static_cast<std::ptrdiff_t>(first),
            rows.begin() + static_cast<std::ptrdiff_t>(std::min(rows.size(), first + 16)));
        if (!run.run(log, part, static_cast<std::int64_t>(first / 16), first, out.series))
          return false;
      }
      if (!meshes.empty() && !models.triangles(log, out.triangles)) return false;
      remove_if_passed(log, dir);
      return true;
    }

    bool same_rows(const mech::Carrier& a, const mech::Carrier& b, std::size_t r) {
      return a.present[r] == b.present[r] && ob::same_bits(a.amplitude[r], b.amplitude[r]);
    }

    std::string mesh_line(const std::string& text) {
      const std::string marker = "mesh shadows: ";
      const std::size_t at = text.find(marker);
      if (at == std::string::npos) return "";
      return text.substr(at, text.find('\n', at) - at);
    }

    // The reference outcome of every carrier and row of `run`: the segment from the visibility
    // point (the emitted position; a trunk's + half its crown base from the instance table) to the
    // row's visibility TX against the posed triangles.
    struct Reference {
      std::vector<std::vector<mesh_occlusion::SegmentOutcome>> outcomes;  // [carrier][row]
      std::int64_t carrier_rows = 0, undecided = 0;
    };

    Reference reference_of(const ClutterRun& run,
                           const mech::CraftedScene& scene,
                           const std::vector<mech::Row>& rows,
                           std::int64_t tau_ns) {
      std::map<std::int64_t, double> crown_base;
      for (const mech::InstanceRow& tree : scene.instances)
        crown_base[static_cast<std::int64_t>(tree.id)] = tree.base;
      Reference ref;
      for (const mech::Carrier& c : run.series.carriers) {
        mesh_occlusion::Point p{c.position.x, c.position.y, c.position.z};
        if (c.label.component() == mech::kTrunk) p[2] += 0.5 * crown_base[c.label.instance_id];
        std::vector<mesh_occlusion::SegmentOutcome> per_row;
        for (const mech::Row& row : rows) {
          const std::int64_t time_ns = mech::kBlockEpochNs + std::llround(row.t_s * 1e9);
          const mesh_occlusion::Point tx =
              mesh_occlusion::knot_tx({row.tx.x, row.tx.y, row.tx.z},
                                      {row.velocity.x, row.velocity.y, row.velocity.z},
                                      time_ns,
                                      tau_ns);
          per_row.push_back(mesh_occlusion::classify_segment(p, tx, run.triangles, kMeshMargin_m));
          ++ref.carrier_rows;
          ref.undecided += per_row.back().undecided ? 1 : 0;
        }
        ref.outcomes.push_back(per_row);
      }
      return ref;
    }

    // The reference rule: every hidden carrier-row dark; every other decided carrier-row that
    // `base` holds (lit there, when lit_only) bitwise base's. Returns the hidden counts per
    // component.
    std::array<std::int64_t, 3> check_rule(CheckLog& log,
                                           const std::string& name,
                                           const ClutterRun& run,
                                           const Reference& ref,
                                           const mech::Series& base,
                                           bool lit_only) {
      std::array<std::int64_t, 3> hidden{0, 0, 0};
      std::int64_t lit_hidden = 0, compared = 0, differing = 0;
      for (std::size_t k = 0; k < run.series.carriers.size(); ++k) {
        const mech::Carrier& c = run.series.carriers[k];
        const mech::Carrier* b = base.find({c.label.class_id, c.label.instance_id});
        for (std::size_t r = 0; r < ref.outcomes[k].size(); ++r) {
          const mesh_occlusion::SegmentOutcome& o = ref.outcomes[k][r];
          if (o.undecided) continue;
          if (o.blocked) {
            if (c.label.component() >= 0 && c.label.component() <= 2)
              ++hidden[static_cast<std::size_t>(c.label.component())];
            lit_hidden += ob::lit(c, r) ? 1 : 0;
            continue;
          }
          if (b == nullptr || (lit_only && !ob::lit(*b, r))) continue;
          ++compared;
          differing += same_rows(c, *b, r) ? 0 : 1;
        }
      }
      const double fraction =
          ref.carrier_rows > 0 ? static_cast<double>(ref.undecided) / ref.carrier_rows : 0.0;
      log.note(name + ": carrier-rows " + std::to_string(ref.carrier_rows) +
               ", skipped by the 1e-3 m margin " + std::to_string(ref.undecided) + " (" +
               format(100.0 * fraction, 3) + " %), hidden ground/canopy/trunk " +
               std::to_string(hidden[0]) + "/" + std::to_string(hidden[1]) + "/" +
               std::to_string(hidden[2]));
      log.at_most(name + ": fraction skipped by the margin", fraction, 0.01);
      log.equal(name + ": reference-hidden carrier-rows lit", lit_hidden, 0);
      log.at_least(name + ": not-hidden carrier-rows compared", static_cast<double>(compared), 100);
      log.equal(name + ": not-hidden carrier-rows not bitwise the " +
                    (lit_only ? "box run" : "run without objects"),
                differing,
                0);
      return hidden;
    }

    // Ground carriers present with the mesh but not in `box` (removed there by the footprint).
    std::int64_t extra_ground(const mech::Series& with_mesh,
                              const mech::Series& box,
                              bool& all_dark,
                              std::size_t rows) {
      std::int64_t extra = 0;
      all_dark = true;
      for (const mech::Carrier& c : with_mesh.carriers) {
        if (c.label.component() != mech::kGround ||
            box.find({c.label.class_id, c.label.instance_id}) != nullptr)
          continue;
        ++extra;
        for (std::size_t r = 0; r < rows; ++r) all_dark = all_dark && !ob::lit(c, r);
      }
      return extra;
    }

    std::int64_t ground_count(const mech::Series& series) {
      std::int64_t count = 0;
      for (const mech::Carrier& c : series.carriers)
        count += c.label.component() == mech::kGround ? 1 : 0;
      return count;
    }

    // shadow_box and shadow_raised.
    int shadow_box_check(const std::string& check, bool raised) {
      CheckLog log("terrain.mesh_occlusion." + check);
      mech::Runtime runtime;
      mech::PluginModels plugin;
      if (!composition_ready(log) || !runtime.create(log) || !plugin.load(log)) return log.finish();
      const auto dir = fresh_directory("mesh_occlusion_" + check + "_meshes");
      if (!write_box_obj(log, dir / "box.obj", 5.0, 5.0, 0.0, 12.0)) return log.finish();
      const mech::CraftedScene scene = shadow_scene();
      const mech::MechanismConfig config = mech::whole_scene(scene);
      const mech::Vec3 radar = shadow_radar();
      const std::vector<mech::Row> rows = mech::static_rows(radar, 2, 1e-3);
      const mech::Setup setup = static_setup(radar, 2);
      const pl::PlacementSpec box = raised ? shadow_box(1.0) : shadow_box();
      ClutterRun none, boxed, meshed;
      if (!run_clutter(log,
                       runtime,
                       plugin,
                       check + "_none",
                       scene,
                       config,
                       {},
                       {},
                       setup,
                       rows,
                       none) ||
          !run_clutter(log,
                       runtime,
                       plugin,
                       check + "_box",
                       scene,
                       config,
                       {box},
                       {},
                       setup,
                       rows,
                       boxed) ||
          !run_clutter(log,
                       runtime,
                       plugin,
                       check + "_mesh",
                       scene,
                       config,
                       {box},
                       {{0, (dir / "box.obj").string()}},
                       setup,
                       rows,
                       meshed))
        return log.finish();
      log.note(check + ": " + mesh_line(meshed.log_text));
      log.equal(check + ": nonfinite carriers", meshed.series.nonfinite, 0);
      log.equal(check + ": posed mesh triangles",
                static_cast<std::int64_t>(meshed.triangles.size()),
                12);

      // Ground under the footprint: present (the count the box run masks).
      const std::int64_t masked = ground_count(none.series) - ground_count(boxed.series);
      bool all_dark = true;
      const std::int64_t extra = extra_ground(meshed.series, boxed.series, all_dark, rows.size());
      log.note(check + ": ground count the box footprint masks " + std::to_string(masked) +
               ", ground present with the mesh " + std::to_string(extra));
      log.at_least(check + ": ground count the box footprint masks",
                   static_cast<double>(masked),
                   100);
      log.equal(check + ": ground carriers under the footprint present with the mesh",
                extra,
                masked);
      if (!raised) log.is_true(check + ": every ground carrier under the footprint dark", all_dark);

      const Reference ref = reference_of(meshed, scene, rows, 0);
      check_rule(log, check, meshed, ref, none.series, false);

      // The strip |x| <= 3 m: the closed-form edges.
      const double wall = 5.0, bottom = raised ? 1.0 : 0.0, top = bottom + 12.0;
      const double behind = top * (wall - radar.y) / (radar.z - top);
      const double under =
          -wall + bottom * (-wall - radar.y) / (radar.z - bottom);  // lit below it (raised)
      log.note(check + ": shadow behind the far wall " + format(behind, 6) + " m" +
               (raised ? ", lit under the box below y = " + format(under, 6) + " m" : ""));
      double last_dark = -INFINITY;
      std::int64_t strip = 0, strip_wrong = 0;
      for (const mech::Carrier& c : meshed.series.carriers) {
        if (c.label.component() != mech::kGround || std::abs(c.position.x) > 3.0) continue;
        const bool dark = !ob::lit(c, 0);
        const double y = c.position.y;
        if (y > wall && dark) last_dark = std::max(last_dark, y - wall);
        // Away from the edges by one patch spacing: the closed-form classification.
        bool expect_dark = false, decided = true;
        if (y < -wall) {
          expect_dark = false;
        } else if (y <= wall) {
          expect_dark = !raised || y > under;
          decided = !raised || std::abs(y - under) > kSpacing;
        } else {
          expect_dark = y - wall < behind;
          decided = std::abs(y - wall - behind) > kSpacing;
        }
        if (!decided || std::abs(std::abs(y) - wall) < kSpacing) continue;
        ++strip;
        strip_wrong += dark == expect_dark ? 0 : 1;
      }
      log.at_least(check + ": strip carriers classified by the closed form",
                   static_cast<double>(strip),
                   200);
      log.equal(check + ": strip carriers against the closed form", strip_wrong, 0);
      log.note(check + ": the dark region behind the far wall ends at " + format(last_dark, 6) +
               " m (closed form " + format(behind, 6) + " m)");
      log.near_abs(check + ": end of the shadow behind the far wall (m)",
                   last_dark,
                   behind,
                   kSpacing);
      // The frozen literals: the closed forms at this radar to their printed digits, and the
      // measured edges within the one patch-spacing sampling.
      const double frozen_behind = raised ? 20.6269 - wall : 14.4175;
      log.near_abs(check + ": closed-form shadow length against the frozen literal (m)",
                   behind,
                   frozen_behind,
                   5e-5);
      log.near_abs(check + ": end of the shadow against the frozen literal (m)",
                   last_dark,
                   frozen_behind,
                   kSpacing);
      if (raised) {
        log.near_abs(check + ": closed-form edge under the box against the frozen -3.8102 m",
                     under,
                     -3.8102,
                     5e-5);
        log.near_abs(check + ": end of the shadow against the frozen 20.6269 m (y)",
                     wall + last_dark,
                     20.6269,
                     kSpacing);
        double first_dark_under = INFINITY;
        for (const mech::Carrier& c : meshed.series.carriers)
          if (c.label.component() == mech::kGround && std::abs(c.position.x) <= 3.0 &&
              c.position.y > -wall && c.position.y < wall && !ob::lit(c, 0))
            first_dark_under = std::min(first_dark_under, c.position.y);
        log.note(check + ": the first dark ground under the box at y = " +
                 format(first_dark_under, 6) + " m");
        log.near_abs(check + ": lit/dark edge under the box against the frozen -3.8102 m",
                     first_dark_under,
                     -3.8102,
                     kSpacing);
      }
      if (raised) {
        // Lit ground under the radar-side edge: bitwise the run without objects (part of the rule).
        std::int64_t lit_under = 0;
        for (const mech::Carrier& c : meshed.series.carriers)
          if (c.label.component() == mech::kGround && std::abs(c.position.x) <= 3.0 &&
              c.position.y > -wall && c.position.y < under - kSpacing / 2 && ob::lit(c, 0))
            ++lit_under;
        log.at_least(check + ": lit ground carriers under the radar-side edge",
                     static_cast<double>(lit_under),
                     6);
      }
      remove_if_passed(log, dir);
      return log.finish();
    }

    // shadow_clearing: the clearing scene with the building and the car as meshes.
    struct ClearingRuns {
      ClutterRun boxed, meshed;
    };

    const std::vector<pl::PlacementSpec>& clearing_objects() {
      static const std::vector<pl::PlacementSpec> objects{
          object(-8.0, 1.0, 30.0, "upright", 16.0, 10.0, 8.0),
          object(16.0, -12.0, -60.0, "conform", 4.5, 1.8, 1.5)};
      return objects;
    }

    std::vector<MeshSpec> clearing_meshes() {
      const std::string meshes = CURF_TERRAIN_TEST_MESHES_DIR;
      return {{0, meshes + "/building.obj"}, {1, meshes + "/car.obj"}};
    }

    mech::Vec3 clearing_radar() { return mech::tx_for(mech::deg(45.0), mech::deg(90.0), 3000.0); }

    // ---- determinism ----

    std::vector<std::uint64_t> series_digests(const mech::Series& series) {
      std::vector<std::uint64_t> digests;
      for (std::size_t r = 0; r < series.rows; ++r) {
        Digest digest;
        for (const mech::Carrier& c : series.carriers) {
          digest.add(c.label.class_id);
          digest.add(c.label.instance_id);
          digest.add(c.label.bounce);
          digest.add(c.present[r]);
          digest.add(c.amplitude[r]);
          digest.add(c.raw[r]);
          digest.add(c.velocity[r]);
        }
        digests.push_back(digest.value);
      }
      return digests;
    }

    bool clearing_digests(CheckLog& log,
                          mech::Runtime& runtime,
                          const mech::PluginModels& plugin,
                          const std::string& name,
                          std::vector<std::uint64_t>& digests) {
      const mech::CraftedScene scene = clearing_scene();
      const mech::Vec3 radar = clearing_radar();
      ClutterRun run;
      if (!run_clutter(log,
                       runtime,
                       plugin,
                       name,
                       scene,
                       mech::whole_scene(scene),
                       clearing_objects(),
                       clearing_meshes(),
                       static_setup(radar, 2),
                       mech::static_rows(radar, 2, 1e-3),
                       run))
        return false;
      digests = series_digests(run.series);
      return true;
    }

  }  // namespace

  // ---- shadow_box, shadow_raised and shadow_trunk ----

  int shadow_box_mesh() { return shadow_box_check("shadow_box", false); }

  // A trunk whose visibility point (mid-trunk, 7 m) lies above the clutter's stop height (no crown
  // stamped in the canopy layers) behind the box of shadow_box: its segment passes the far wall at
  // 11.2 m < 12 m, so it is hidden; the candidates' disk prefilter must keep it.
  int shadow_trunk() {
    CheckLog log("terrain.mesh_occlusion.shadow_trunk");
    mech::Runtime runtime;
    mech::PluginModels plugin;
    if (!composition_ready(log) || !runtime.create(log) || !plugin.load(log)) return log.finish();
    const auto dir = fresh_directory("mesh_occlusion_shadow_trunk_meshes");
    if (!write_box_obj(log, dir / "box.obj", 5.0, 5.0, 0.0, 12.0)) return log.finish();
    mech::CraftedScene scene = shadow_scene();
    scene.add_tree(5001, 0.0, 10.0, kBroadleaf, 20.0F, 14.0F, 0.4F, 2.5F);
    log.note("shadow_trunk: the scene's highest surface " + format(scene.max_surface()) +
             " m, the trunk's visibility point at 7 m");
    log.at_least("shadow_trunk: the trunk's visibility point above the highest surface (m)",
                 7.0 - scene.max_surface(),
                 1.0);
    const mech::MechanismConfig config = mech::whole_scene(scene);
    const mech::Vec3 radar = shadow_radar();
    const std::vector<mech::Row> rows = mech::static_rows(radar, 2, 1e-3);
    const mech::Setup setup = static_setup(radar, 2);
    ClutterRun none, meshed;
    if (!run_clutter(log,
                     runtime,
                     plugin,
                     "trunk_none",
                     scene,
                     config,
                     {},
                     {},
                     setup,
                     rows,
                     none) ||
        !run_clutter(log,
                     runtime,
                     plugin,
                     "trunk_mesh",
                     scene,
                     config,
                     {shadow_box()},
                     {{0, (dir / "box.obj").string()}},
                     setup,
                     rows,
                     meshed))
      return log.finish();
    log.note("shadow_trunk: " + mesh_line(meshed.log_text));
    const mech::Carrier* trunk = nullptr;
    for (const mech::Carrier& c : none.series.carriers)
      if (c.label.component() == mech::kTrunk && c.label.instance_id == 5001) trunk = &c;
    log.is_true("shadow_trunk: the trunk is lit without objects",
                trunk != nullptr && ob::lit(*trunk, 0));
    const Reference ref = reference_of(meshed, scene, rows, 0);
    const std::array<std::int64_t, 3> hidden =
        check_rule(log, "shadow_trunk", meshed, ref, none.series, false);
    log.equal("shadow_trunk: hidden trunk carrier-rows",
              hidden[2],
              static_cast<std::int64_t>(rows.size()));
    remove_if_passed(log, dir);
    return log.finish();
  }
  int shadow_raised() { return shadow_box_check("shadow_raised", true); }

  // shadow_clearing: the clearing scene with the building and the car as meshes.

  int shadow_clearing() {
    CheckLog log("terrain.mesh_occlusion.shadow_clearing");
    mech::Runtime runtime;
    mech::PluginModels plugin;
    if (!composition_ready(log) || !runtime.create(log) || !plugin.load(log)) return log.finish();
    const mech::CraftedScene scene = clearing_scene();
    const mech::MechanismConfig config = mech::whole_scene(scene);
    const mech::Vec3 radar = clearing_radar();
    const std::vector<mech::Row> rows = mech::static_rows(radar, 2, 1e-3);
    const mech::Setup setup = static_setup(radar, 2);
    ClutterRun boxed, meshed;
    if (!run_clutter(log,
                     runtime,
                     plugin,
                     "clearing_box",
                     scene,
                     config,
                     clearing_objects(),
                     {},
                     setup,
                     rows,
                     boxed) ||
        !run_clutter(log,
                     runtime,
                     plugin,
                     "clearing_mesh",
                     scene,
                     config,
                     clearing_objects(),
                     clearing_meshes(),
                     setup,
                     rows,
                     meshed))
      return log.finish();
    log.note("shadow_clearing: " + mesh_line(meshed.log_text));
    log.equal("shadow_clearing: nonfinite carriers", meshed.series.nonfinite, 0);

    // Canopy and trunks inside the footprints absent, as in the box run: the same labels.
    std::int64_t vegetation_differs = 0;
    for (const mech::Carrier& c : meshed.series.carriers)
      if (c.label.component() != mech::kGround &&
          boxed.series.find({c.label.class_id, c.label.instance_id}) == nullptr)
        ++vegetation_differs;
    for (const mech::Carrier& c : boxed.series.carriers)
      if (c.label.component() != mech::kGround &&
          meshed.series.find({c.label.class_id, c.label.instance_id}) == nullptr)
        ++vegetation_differs;
    log.equal("shadow_clearing: canopy and trunk labels differing from the box-footprint run",
              vegetation_differs,
              0);
    bool all_dark = true;
    const std::int64_t extra = extra_ground(meshed.series, boxed.series, all_dark, rows.size());
    log.at_least("shadow_clearing: ground carriers under the footprints present",
                 static_cast<double>(extra),
                 100);
    log.is_true("shadow_clearing: every ground carrier under the footprints dark", all_dark);

    const Reference ref = reference_of(meshed, scene, rows, 0);
    const std::array<std::int64_t, 3> hidden =
        check_rule(log, "shadow_clearing", meshed, ref, boxed.series, true);
    log.at_least("shadow_clearing: hidden canopy carrier-rows", static_cast<double>(hidden[1]), 50);
    log.at_least("shadow_clearing: hidden trunk carrier-rows", static_cast<double>(hidden[2]), 1);
    return log.finish();
  }

  // shadow_off: no segment traced; the box run with shadow off plus the ground under the footprint.
  int shadow_off() {
    CheckLog log("terrain.mesh_occlusion.shadow_off");
    mech::Runtime runtime;
    mech::PluginModels plugin;
    if (!composition_ready(log) || !runtime.create(log) || !plugin.load(log)) return log.finish();
    const auto dir = fresh_directory("mesh_occlusion_shadow_off_meshes");
    if (!write_box_obj(log, dir / "box.obj", 5.0, 5.0, 0.0, 12.0)) return log.finish();
    const mech::CraftedScene scene = shadow_scene();
    mech::MechanismConfig config = mech::whole_scene(scene);
    config.shadow = false;
    const mech::Vec3 radar = shadow_radar();
    const std::vector<mech::Row> rows = mech::static_rows(radar, 2, 1e-3);
    const mech::Setup setup = static_setup(radar, 2);
    ClutterRun none, boxed, meshed;
    if (!run_clutter(log, runtime, plugin, "off_none", scene, config, {}, {}, setup, rows, none) ||
        !run_clutter(log,
                     runtime,
                     plugin,
                     "off_box",
                     scene,
                     config,
                     {shadow_box()},
                     {},
                     setup,
                     rows,
                     boxed) ||
        !run_clutter(log,
                     runtime,
                     plugin,
                     "off_mesh",
                     scene,
                     config,
                     {shadow_box()},
                     {{0, (dir / "box.obj").string()}},
                     setup,
                     rows,
                     meshed))
      return log.finish();
    const std::string line = mesh_line(meshed.log_text);
    log.note("shadow_off: " + line);
    log.is_true("shadow_off: the info line shows 0 segments",
                line.find(" 0 segments per occlude") != std::string::npos,
                line);
    std::int64_t missing = 0, differing = 0;
    for (const mech::Carrier& b : boxed.series.carriers) {
      const mech::Carrier* c = meshed.series.find({b.label.class_id, b.label.instance_id});
      if (c == nullptr) {
        ++missing;
        continue;
      }
      for (std::size_t r = 0; r < rows.size(); ++r) differing += same_rows(*c, b, r) ? 0 : 1;
    }
    log.equal("shadow_off: box-footprint-run carriers missing with the mesh", missing, 0);
    log.equal("shadow_off: carrier-rows not bitwise the box-footprint run with shadow off",
              differing,
              0);
    // The extra carriers: the ground under the footprint, lit and bitwise the run without objects.
    const std::int64_t masked = ground_count(none.series) - ground_count(boxed.series);
    bool all_dark = true;
    const std::int64_t extra = extra_ground(meshed.series, boxed.series, all_dark, rows.size());
    log.equal("shadow_off: extra carriers = the ground count the box footprint masks",
              extra,
              masked);
    log.equal("shadow_off: carriers in all",
              static_cast<std::int64_t>(meshed.series.carriers.size()),
              static_cast<std::int64_t>(boxed.series.carriers.size()) + masked);
    std::int64_t extra_differs = 0;
    for (const mech::Carrier& c : meshed.series.carriers) {
      if (boxed.series.find({c.label.class_id, c.label.instance_id}) != nullptr) continue;
      const mech::Carrier* a = none.series.find({c.label.class_id, c.label.instance_id});
      for (std::size_t r = 0; r < rows.size(); ++r)
        extra_differs += a != nullptr && same_rows(c, *a, r) ? 0 : 1;
    }
    log.equal("shadow_off: extra carrier-rows not bitwise the run without objects",
              extra_differs,
              0);
    remove_if_passed(log, dir);
    return log.finish();
  }

  // ---- determinism ----

  // The child process of determinism: one fresh run's digests to digest_path.
  int determinism_child() {
    CheckLog log("terrain.mesh_occlusion.determinism_child");
    mech::Runtime runtime;
    mech::PluginModels plugin;
    std::vector<std::uint64_t> digests;
    if (!log.is_true("a digest file is named", !digest_path.empty()) || !composition_ready(log) ||
        !runtime.create(log) || !plugin.load(log) ||
        !clearing_digests(log, runtime, plugin, "determinism_child", digests))
      return log.finish();
    std::ofstream out(digest_path);
    for (const std::uint64_t d : digests) out << d << '\n';
    log.is_true("write " + digest_path, static_cast<bool>(out));
    return log.finish();
  }

  int determinism() {
    CheckLog log("terrain.mesh_occlusion.determinism");
    mech::Runtime runtime;
    mech::PluginModels plugin;
    if (!composition_ready(log) || !runtime.create(log) || !plugin.load(log)) return log.finish();
    std::vector<std::uint64_t> first, second;
    if (!clearing_digests(log, runtime, plugin, "determinism_1", first) ||
        !clearing_digests(log, runtime, plugin, "determinism_2", second))
      return log.finish();
    log.is_true("shadow_clearing twice in one process: equal row digests", first == second);
    const auto file = std::filesystem::current_path() / "terrain_test_output" /
                      "mesh_occlusion_determinism_fresh.txt";
    std::filesystem::remove(file);
    const std::string command = self_arguments + " '" + file.string() + "'";
    const int code = std::system(command.c_str());
    std::vector<std::uint64_t> fresh;
    std::ifstream in(file);
    for (std::uint64_t d = 0; in >> d;) fresh.push_back(d);
    log.is_true("the fresh process runs", code == 0, command);
    log.is_true("shadow_clearing in a fresh process: equal row digests",
                !fresh.empty() && fresh == first);
    log.note("determinism: " + std::to_string(first.size()) + " row digests");
    std::filesystem::remove(file);
    return log.finish();
  }

  // ---- knots ----

  int knots() {
    CheckLog log("terrain.mesh_occlusion.knots");
    mech::Runtime runtime;
    mech::PluginModels plugin;
    if (!composition_ready(log) || !runtime.create(log) || !plugin.load(log)) return log.finish();
    const auto dir = fresh_directory("mesh_occlusion_knots_meshes");
    if (!write_box_obj(log, dir / "box.obj", 5.0, 5.0, 0.0, 12.0)) return log.finish();
    const mech::CraftedScene scene = shadow_scene();
    mech::MechanismConfig config = mech::whole_scene(scene);
    const std::int64_t tau_ns = 200000000;  // knots at 0 and 0.2 s
    config.visibility_interval_ns = tau_ns;
    config.motion = false;
    // 16 rows at 10 ms from 13 ms: rows before 0.1 s hold knot 0, the rest knot 0.2 s.
    const mech::Vec3 start = shadow_radar() - mech::Vec3{40.0, 0.0, 0.0};
    const mech::Vec3 velocity{400.0, 0.0, 0.0};
    const mech::TestPlatform platform(start, velocity);
    std::vector<double> times;
    for (int n = 0; n < 16; ++n) times.push_back(0.013 + 0.01 * n);
    const std::vector<mech::Row> rows = mech::track_rows(platform, times, mech::kTransmissionBase);
    mech::Setup setup;
    setup.platform = {start, velocity};
    setup.timeline.planned_windows = 16;
    setup.timeline.pri_s = 0.01;
    setup.timeline.first_time_s = 0.013;
    ClutterRun none, meshed;
    if (!run_clutter(log,
                     runtime,
                     plugin,
                     "knots_none",
                     scene,
                     config,
                     {},
                     {},
                     setup,
                     rows,
                     none) ||
        !run_clutter(log,
                     runtime,
                     plugin,
                     "knots_mesh",
                     scene,
                     config,
                     {shadow_box()},
                     {{0, (dir / "box.obj").string()}},
                     setup,
                     rows,
                     meshed))
      return log.finish();
    log.note("knots: " + mesh_line(meshed.log_text));
    const Reference ref = reference_of(meshed, scene, rows, tau_ns);
    check_rule(log, "knots", meshed, ref, none.series, false);
    // The second knot's rows have their own segments: carriers classified differently by the
    // two knots, decided in both.
    std::int64_t differing = 0;
    for (const auto& per_row : ref.outcomes)
      if (!per_row.front().undecided && !per_row.back().undecided &&
          per_row.front().blocked != per_row.back().blocked)
        ++differing;
    log.note("knots: carriers whose reference outcome differs between the two knots: " +
             std::to_string(differing));
    log.at_least("knots: carriers whose outcome differs between the knots",
                 static_cast<double>(differing),
                 1);
    remove_if_passed(log, dir);
    return log.finish();
  }

}  // namespace terrain_test::mesh_occlusion_checks
