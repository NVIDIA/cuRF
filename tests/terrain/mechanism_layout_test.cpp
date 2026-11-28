// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// curf.terrain.clutter carrier layout and configuration: the carrier layout of the ground,
// canopy and trunk components with their labels, headers and switches; the automatic patch
// spacing; and the refusals and degenerate inputs (error_paths).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "mechanism_checks.hpp"

namespace terrain_test::mechanism_checks {

  // ---- layout ----
  int layout() {
    CheckLog log("layout");
    Runtime runtime;
    PluginModels plugin;
    if (!begin(log, runtime, plugin, "layout")) return log.finish();
    const CraftedScene scene = layout_scene();
    const MechanismConfig config = layout_config();
    const Vec3 tx = tx_for(deg(40.0), 0.0, 3000.0);
    const std::vector<Row> rows = static_rows(tx, 2, 1e-3);
    const auto run_with =
        [&](const MechanismConfig& c, const std::string& name, Series& series, Run& run) {
          run.anchor = {100.0, -50.0, 3.0};
          return run.start(log, runtime, plugin, directory("layout", name), scene, c) &&
                 run.run(log, rows, 0, 0, series);
        };
    Run run;
    Series all;
    all.keep_positions = true;
    if (!run_with(config, "all", all, run)) return finish(log, "layout");
    common_gates(log, all, "all components");

    // Capacity and headers.
    const curf::MechanismCapacity& cap = run.capacity();
    log.equal("amp_forms = diagonal only",
              cap.amp_forms,
              1u << static_cast<unsigned>(curf::AmpForm::diagonal));
    log.at_least("carriers per sub-batch", static_cast<double>(cap.carriers), 1.0);
    log.at_most("carriers per sub-batch <= max_tile_carriers default",
                static_cast<double>(cap.carriers),
                4194304.0);
    log.at_most("carriers x sub_batches fits int32",
                static_cast<double>(cap.carriers) * cap.sub_batches,
                2147483647.0);
    std::set<std::int32_t> sub_batches;
    bool headers_ok = !all.headers.empty();
    for (const curf::CarrierBatchHeader& h : all.headers) {
      headers_ok = headers_ok && h.layout == curf::CarrierLayout::per_tx &&
                   h.freq_dep == curf::FreqDep::none && h.amp_form == curf::AmpForm::diagonal &&
                   h.n_tx == 2 && h.n_ch == 1 && h.n_pol == 1 && h.n_terms == 1 &&
                   (h.presence & curf::kHasVelocity) != 0 && (h.presence & curf::kHasLabels) != 0 &&
                   h.applied == 0 && h.n_carriers <= cap.carriers && h.sub_batch >= 0 &&
                   h.sub_batch < cap.sub_batches && sub_batches.insert(h.sub_batch).second;
    }
    log.is_true(
        "every header: per_tx, FreqDep::none, diagonal, n_ch = n_pol = n_terms = 1, velocity and "
        "labels, "
        "nothing applied, distinct sub-batches within capacity",
        headers_ok);
    log.equal("reserved = submitted sub-batches (no cancel)",
              run.sink().submits,
              run.sink().reserves);
    const std::array<double, 3> anchor{100.0, -50.0, 3.0};
    bool anchors = true;
    for (const auto& a : all.anchors)
      anchors = anchors && std::memcmp(a.data(), anchor.data(), sizeof(anchor)) == 0;
    log.is_true("every sub-batch anchor = the block anchor, bitwise", anchors);

    // Ground carriers: one per patch at its center on the surface.
    const PatchGrid grid = patch_grid(config, 0.25);
    std::vector<int> ground_seen(static_cast<std::size_t>(grid.count()), 0);
    double ground_xy = 0.0, ground_z = 0.0;
    bool ground_labels = true, velocity_zero = true;
    all.each(kGround, [&](const Carrier& c) {
      const std::int64_t p = c.label.instance_id;
      if (p < 0 || p >= grid.count()) {
        ground_labels = false;
        return;
      }
      ++ground_seen[static_cast<std::size_t>(p)];
      const double x = grid.cx(p), y = grid.cy(p);
      ground_xy = std::max({ground_xy, std::abs(c.position.x - x), std::abs(c.position.y - y)});
      ground_z = std::max(ground_z, std::abs(c.position.z - (0.1 * x + 0.05 * y + 2.0)));
      ground_labels =
          ground_labels && c.label.land_class() == land_at(scene, x, y) && c.label.bounce == 1;
      for (const auto& v : c.velocity)
        velocity_zero = velocity_zero && v[0] == 0.0F && v[1] == 0.0F && v[2] == 0.0F;
    });
    log.is_true("every ground patch exactly once",
                std::all_of(ground_seen.begin(), ground_seen.end(), [](int n) { return n == 1; }),
                std::to_string(grid.count()) + " patches");
    log.is_true("ground labels: patch index, land class of the nearest cell, bounce 1",
                ground_labels);
    log.at_most("ground patch horizontal offset from its center (m)", ground_xy, 1e-4);
    log.at_most("ground patch height minus the surface (m)", ground_z, 1e-4);

    // Canopy carriers: n layers per patch cell under canopy, dithered inside cell and layer.
    std::map<std::int64_t, std::set<int>> canopy_layers;
    bool canopy_ok = true;
    double canopy_xy = 0.0;
    all.each(kCanopy, [&](const Carrier& c) {
      const std::int64_t p = c.label.instance_id;
      const double x = grid.cx(p), y = grid.cy(p);
      const auto [i, j] = nearest_cell(scene.grid, x, y);
      const std::size_t cell = scene.index(i, j);
      const double base = scene.canopy_base[cell], top = scene.canopy_top[cell];
      const int layer = c.label.layer();
      const double t = (top - base) / 2.0;
      const double h = c.position.z - (0.1 * c.position.x + 0.05 * c.position.y + 2.0);
      canopy_ok = canopy_ok && scene.canopy_template[cell] != kNoTemplate &&
                  c.label.template_id() == scene.canopy_template[cell] && layer < 2 &&
                  h >= base + layer * t - 1e-4 && h <= base + (layer + 1) * t + 1e-4 &&
                  c.label.bounce == 1;
      canopy_xy = std::max({canopy_xy, std::abs(c.position.x - x), std::abs(c.position.y - y)});
      canopy_layers[p].insert(layer);
      for (const auto& v : c.velocity)
        velocity_zero = velocity_zero && v[0] == 0.0F && v[1] == 0.0F && v[2] == 0.0F;
    });
    std::int64_t canopy_cells = 0;
    bool layers_complete = true;
    for (std::int64_t p = 0; p < grid.count(); ++p) {
      const auto [i, j] = nearest_cell(scene.grid, grid.cx(p), grid.cy(p));
      const bool has = scene.canopy_template[scene.index(i, j)] != kNoTemplate;
      canopy_cells += has;
      const auto it = canopy_layers.find(p);
      layers_complete =
          layers_complete &&
          (has ? (it != canopy_layers.end() && it->second.size() == 2) : it == canopy_layers.end());
    }
    log.is_true("canopy carriers: template, layer slab, bounce 1", canopy_ok);
    log.is_true("two layers exactly under canopy, none elsewhere (" + std::to_string(canopy_cells) +
                    " cells)",
                layers_complete);
    log.at_most("canopy carrier offset from its patch center (m)", canopy_xy, 0.125 + 1e-4);
    log.is_true("velocity exactly 0 for every carrier", velocity_zero);

    // Trunk carriers: trees with a trunk inside the region.
    std::map<std::int64_t, const Carrier*> trunks;
    all.each(kTrunk, [&](const Carrier& c) { trunks[c.label.instance_id] = &c; });
    log.equal("trunk carriers (trees 2, 3, 4)", static_cast<std::int64_t>(trunks.size()), 3);
    for (const InstanceRow& tree : scene.instances) {
      const bool expected = tree.id >= 2 && tree.id <= 4;
      const auto it = trunks.find(static_cast<std::int64_t>(tree.id));
      log.is_true(
          "trunk of instance " + std::to_string(tree.id) + (expected ? " present" : " absent"),
          (it != trunks.end()) == expected);
      if (it == trunks.end() || !expected) continue;
      const Carrier& c = *it->second;
      log.at_most("trunk " + std::to_string(tree.id) + " junction position error (m)",
                  norm(c.position - Vec3{tree.x, tree.y, tree.ground}),
                  1e-3);
      log.is_true("trunk " + std::to_string(tree.id) + " label: template, bounce 2",
                  c.label.class_id == trunk_class_id(tree.template_id) && c.label.bounce == 2);
      log.is_true("trunk " + std::to_string(tree.id) + " amplitude nonzero",
                  c.power(0, 0) > 0.0 && c.power(0, 1) > 0.0);
    }

    // Components off: those carriers absent or exactly 0; the others bitwise unchanged.
    const auto compare_without = [&](const char* name, MechanismConfig c, int component) {
      Run other;
      Series series;
      if (!run_with(c, name, series, other)) return;
      std::int64_t leaked = 0, changed = 0, missing = 0;
      for (const Carrier& carrier : series.carriers) {
        if (carrier.label.component() == component) {
          leaked += carrier.power(0, 0) > 0.0 || carrier.power(0, 1) > 0.0;
          continue;
        }
        const Carrier* reference = all.find({carrier.label.class_id, carrier.label.instance_id});
        if (reference == nullptr) {
          ++missing;
          continue;
        }
        changed +=
            std::memcmp(reference->amplitude.data(), carrier.amplitude.data(), 2 * sizeof(Pair)) !=
            0;
      }
      log.equal(std::string(name) + ": switched-off carriers with power", leaked, 0);
      log.equal(std::string(name) + ": other carriers not in the full run", missing, 0);
      log.equal(std::string(name) + ": other carriers changed", changed, 0);
    };
    MechanismConfig c = config;
    c.ground = false;
    compare_without("ground_off", c, kGround);
    c = config;
    c.canopy = false;
    compare_without("canopy_off", c, kCanopy);
    c = config;
    c.trunk = false;
    compare_without("trunk_off", c, kTrunk);

    // canopy_layers 1, 4 and the example's 6.
    for (const int n : {1, 4, 6}) {
      c = config;
      c.canopy_layers = n;
      Run other;
      Series series;
      if (!run_with(c, "layers" + std::to_string(n), series, other)) continue;
      std::int64_t count = 0;
      series.each(kCanopy, [&](const Carrier&) { ++count; });
      log.equal("canopy carriers with canopy_layers " + std::to_string(n), count, canopy_cells * n);
    }
    return finish(log, "layout");
  }

  // ---- patch_spacing (the auto rule) ----
  int patch_spacing() {
    CheckLog log("patch_spacing");
    Runtime runtime;
    PluginModels plugin;
    if (!begin(log, runtime, plugin, "patch_spacing")) return log.finish();
    CraftedScene scene(-8.0, -8.0, 0.5, 32, 32);
    scene.add_shrub(1, -7.9, -7.9);
    const double lambda = kC / 9.65e9;
    struct Case {
      const char* name;
      double bandwidth;
      std::int64_t windows;
      double y0;
    };
    // Capacity is sized at bind from the range limit c/(2 B_r) alone (poses may be
    // unavailable before the platform's prepare); prepare refuses when the aperture limit then
    // needs a finer spacing, and otherwise keeps the bind-time spacing.
    for (const Case& k : {Case{"500MHz_short", 500e6, 100, -6.0},
                          Case{"1m_short", 149.896229e6, 100, -6.0},
                          Case{"500MHz_long_aperture", 500e6, 2000, -120.0},
                          Case{"1m_long_aperture", 149.896229e6, 2000, -120.0}}) {
      Setup setup;
      setup.bandwidth_hz = k.bandwidth;
      setup.timeline.planned_windows = k.windows;
      setup.timeline.pri_s = 1e-3;
      setup.platform = {{-3000.0, k.y0, 3000.0}, {0.0, 120.0, 0.0}};
      MechanismConfig config = whole_scene(scene);
      config.patch_spacing_m.reset();
      config.visibility_interval_ns = 0;
      const Vec3 first = setup.platform->first;
      const Vec3 last =
          first + (static_cast<double>(k.windows - 1) * 1e-3) * setup.platform->second;
      const double aperture = std::acos(dot(first, last) / (norm(first) * norm(last)));
      const double expected =
          mref::patch_spacing_m(0.5, mref::spacing_limit_m(k.bandwidth, lambda, aperture));
      const double range_only =
          mref::patch_spacing_m(0.5, mref::spacing_limit_m(k.bandwidth, lambda, 0.0));
      Run run;
      Series series;
      if (expected < range_only) {
        const bool started = run.start(log,
                                       runtime,
                                       plugin,
                                       directory("patch_spacing", k.name),
                                       scene,
                                       config,
                                       setup,
                                       true);
        log.is_true(std::string(k.name) + ": the aperture limit needs Delta " + format(expected) +
                        " m below the " + "bind-time " + format(range_only) +
                        " m: refused at prepare",
                    !started && run.stage == "prepare" && !curf::is_ok(run.status),
                    run.stage + " " + run.detail);
        continue;
      }
      if (!run.start(log,
                     runtime,
                     plugin,
                     directory("patch_spacing", k.name),
                     scene,
                     config,
                     setup) ||
          !run.run(log, {static_rows(first, 1, 1e-3).front()}, 0, 0, series))
        continue;
      std::int64_t ground = 0;
      series.each(kGround, [&](const Carrier&) { ++ground; });
      const double side = 16.0 / expected;
      log.note(std::string(k.name) + ": aperture " + format(aperture) + " rad, expected Delta " +
               format(expected) + " m");
      log.equal(std::string(k.name) + ": ground patches = (16 m / Delta)^2",
                ground,
                std::llround(side * side));
    }
    return finish(log, "patch_spacing");
  }

  // ---- error_paths ----
  int error_paths() {
    CheckLog log("error_paths");
    Runtime runtime;
    PluginModels plugin;
    if (!begin(log, runtime, plugin, "error_paths")) return log.finish();
    const CraftedScene scene = layout_scene();
    int case_index = 0;
    // Runs create, bind, capacity and prepare; returns the stage that failed ("" when none).
    const auto attempt = [&](const MechanismConfig& c, const Setup& setup, Run& run) {
      const bool started = run.start(log,
                                     runtime,
                                     plugin,
                                     directory("error_paths", std::to_string(case_index++)),
                                     scene,
                                     c,
                                     setup,
                                     true);
      return started ? std::string() : (run.stage.empty() ? std::string("setup") : run.stage);
    };
    const auto refused_at = [&](const std::string& what,
                                const MechanismConfig& c,
                                std::initializer_list<const char*> stages,
                                const Setup& setup = {}) {
      Run run;
      const std::string stage = attempt(c, setup, run);
      bool expected = false;
      for (const char* s : stages) expected = expected || stage == s;
      log.is_true(what + ": refused at " + (stage.empty() ? "no step" : stage),
                  expected && run.stage == stage && !curf::is_ok(run.status),
                  run.detail);
    };
    const auto accepted =
        [&](const std::string& what, const MechanismConfig& c, const Setup& setup = {}) {
          Run run;
          const std::string stage = attempt(c, setup, run);
          log.is_true(what + ": accepted", stage.empty(), stage + " " + run.detail);
        };
    const MechanismConfig base = layout_config();
    // Schema (create).
    MechanismConfig c = base;
    for (const int n : {0, 9}) {  // allowed: 1 to 8
      c = base;
      c.canopy_layers = n;
      refused_at("canopy_layers " + std::to_string(n), c, {"create"});
    }
    for (const double w : {1.99, 20.01}) {
      c = base;
      c.wind_mps = w;
      refused_at("wind_mps " + format(w), c, {"create"});
    }
    c = base;
    c.max_tile_carriers = 0;
    refused_at("max_tile_carriers 0", c, {"create"});
    for (const std::int64_t r : {std::int64_t{0}, std::int64_t{1048577}}) {
      c = base;
      c.max_block_rows = r;
      refused_at("max_block_rows " + std::to_string(r), c, {"create"});
    }
    c = base;
    c.visibility_interval_ns = -1;
    refused_at("visibility_interval_ns -1", c, {"create"});
    c = base;
    c.footprint_radius_m = 0.0;
    refused_at("footprint_radius_m 0", c, {"create"});
    c = base;
    c.extent_m = {0.0, 12.0};
    refused_at("region extent 0", c, {"create"});
    c = base;
    c.max_trunks = -1;
    refused_at("max_trunks -1", c, {"create"});
    c = base;
    c.extra = "bogus: 1\n";
    refused_at("an unknown key", c, {"create"});
    c = base;
    c.raw_yaml =
        "seed: 1\nregion: {origin_m: [-14.0, -6.0], extent_m: [26.0, 12.0]}\npatch_spacing_m: "
        "0.25\n"
        "components: {ground: true, sky: true}\nvisibility_interval_ns: 0\n";
    refused_at("an unknown component", c, {"create"});
    c = base;
    c.raw_yaml = "seed: 1\npatch_spacing_m: 0.25\nvisibility_interval_ns: 0\n";
    refused_at("no region", c, {"create"});
    for (const int n : {1, 4, 6, 8}) {
      c = base;
      c.canopy_layers = n;
      accepted("canopy_layers " + std::to_string(n), c);
    }
    for (const double w : {2.0, 20.0}) {
      c = base;
      c.wind_mps = w;
      accepted("wind_mps " + format(w), c);
    }
    c = base;
    c.max_block_rows = 1048576;
    accepted("max_block_rows 2^20", c);
    // Region and spacing against the terrain (bind, capacity or prepare).
    c = base;
    c.origin_m = {-16.5, -6.0};
    refused_at("region extending 0.5 m outside the terrain", c, {"bind", "capacity", "prepare"});
    c = base;
    c.origin_m = {-13.9, -6.0};
    refused_at("region not aligned to the layer grid", c, {"bind", "capacity", "prepare"});
    c = base;
    c.patch_spacing_m = 0.3;
    refused_at("patch spacing 0.3 m with layer spacing 0.5 m", c, {"bind", "capacity", "prepare"});
    c = base;
    c.max_trunks = 2;
    refused_at("max_trunks 2 with 3 trunks in the region", c, {"prepare"});
    // Slots (bind).
    PlainEnvironment plain;
    Setup s;
    s.terrain_override = &plain;
    refused_at("a non-terrain IEnvironmentModel in the terrain slot", base, {"bind"}, s);
    s = Setup{};
    s.bind_terrain = false;
    refused_at("no terrain bound", base, {"bind"}, s);
    s = Setup{};
    s.bind_timeline = false;
    refused_at("no timeline bound", base, {"bind"}, s);
    s = Setup{};
    s.bind_waveform = false;
    refused_at("no waveform bound", base, {"bind"}, s);
    for (const double f : {13.0e9, 3.9e9}) {
      s = Setup{};
      s.timeline.carrier_hz = f;
      refused_at("carrier " + format(f) + " Hz", base, {"bind", "capacity", "prepare"}, s);
    }
    // Auto is the absent key; the text "auto" is not a schema value.
    c = base;
    c.patch_spacing_m.reset();
    refused_at("patch_spacing_m absent (auto) without a platform",
               c,
               {"bind", "capacity", "prepare"});
    c = base;
    c.raw_yaml =
        "seed: 1\nregion: {origin_m: [-14.0, -6.0], extent_m: [26.0, 12.0]}\npatch_spacing_m: "
        "auto\n"
        "visibility_interval_ns: 0\n";
    refused_at("patch_spacing_m given as the text auto", c, {"create"});
    c = base;
    c.raw_yaml =
        "seed: 1\nregion: {origin_m: [-14.0, -6.0], extent_m: [26.0, 12.0]}\npatch_spacing_m: "
        "0.25\n"
        "visibility_interval_ns: auto\n";
    refused_at("visibility_interval_ns given as the text auto", c, {"create"});
    c = base;
    c.visibility_interval_ns.reset();
    refused_at("visibility_interval_ns absent (auto) without a platform",
               c,
               {"bind", "capacity", "prepare"});
    s = Setup{};
    s.platform = {{-3000.0, 0.0, 3000.0}, {0.0, 120.0, 0.0}};
    refused_at("visibility_interval_ns auto with an unbounded timeline",
               c,
               {"bind", "capacity", "prepare"},
               s);
    s = Setup{};
    s.timeline.domain = curf::Domain::fd_stepped;
    s.timeline.axis0 = 9.6e9;
    s.timeline.axis_step = 1e6;
    s.timeline.sample_count = 256;
    accepted("an fd_stepped timeline (no window culling)", base, s);
    // Order of calls.
    {
      CreatedModel model;
      const CreateOutcome made = plugin.create(kClutterModelName, clutter_yaml(base), model);
      if (log.is_true("create an unbound mechanism", made.created(), made.detail())) {
        auto* scatter = dynamic_cast<curf::IScatteringMechanism*>(model.handle.object);
        curf::MechanismCapacity cap{};
        log.status_code("capacity before bind",
                        scatter->capacity(cap),
                        curf::StatusCode::invalid_argument);
        Scene scene_snapshot;
        log.status_refused("prepare before bind",
                           scatter->prepare(runtime.run_context(&scene_snapshot.snapshot)));
      }
    }
    {
      Run run;
      MechanismConfig rows3 = base;
      rows3.max_block_rows = 3;
      Setup setup;
      setup.max_rows = 4;
      if (run.start(log, runtime, plugin, directory("error_paths", "rows"), scene, rows3, setup)) {
        Block block;
        if (block.build(log,
                        static_rows(tx_for(deg(40.0), 0.0, 3000.0), 4, 1e-3),
                        0,
                        runtime.stream())) {
          log.status_code("a 4-row block at max_block_rows 3",
                          run.evaluate(block),
                          curf::StatusCode::work_limit);
        }
        Series series;
        log.is_true(
            "a 3-row block afterward",
            run.run(log, static_rows(tx_for(deg(40.0), 0.0, 3000.0), 3, 1e-3), 1, 0, series));
      }
    }
    // Water outside its allowed incidence: amplitude exactly 0, never NaN.
    {
      CraftedScene water(-8.0, -8.0, 0.5, 32, 32);
      water.set_class(kWater, [](double, double) { return true; });
      water.add_shrub(1, -7.9, -7.9);
      Run run;
      Series series;
      if (run.start(log,
                    runtime,
                    plugin,
                    directory("error_paths", "water"),
                    water,
                    whole_scene(water)) &&
          run.run(log, static_rows(tx_for(deg(70.0), 0.0, 3000.0), 1, 1e-3), 0, 0, series)) {
        std::int64_t nonzero = 0, count = 0;
        series.each(kGround, [&](const Carrier& carrier) {
          ++count;
          nonzero += carrier.power(0, 0) != 0.0 || carrier.power(0, 1) != 0.0;
        });
        log.equal("water at 70 deg (outside 10-55 deg): nonfinite values", series.nonfinite, 0);
        log.equal("water at 70 deg: carriers with power", nonzero, 0);
      }
    }
    return finish(log, "error_paths");
  }

}  // namespace terrain_test::mechanism_checks
