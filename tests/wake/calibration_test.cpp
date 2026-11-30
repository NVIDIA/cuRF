// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Checks of the global Kelvin amplitude calibration of curf.wake.vessels through the built
// plug-ins (docs/explanation/simulation/physics/wake.md): the field's exact linearity in the
// per-vessel kelvin_amplitude_scale and its default, the override's schema, the mesh block
// coefficient and the full-hull warning. The base sea is CalmSea (kelvin_support.hpp), so the
// wake's output minus the calm values is the Kelvin field alone. Expected values come from closed
// forms (prism and Wigley mesh volumes), from IEEE arithmetic (power-of-two scaling is exact) and
// from the documented calibration (0.407 and the full-hull warning rule); never from the wake
// plug-in. Usage:
//   curf_wake_calibration_test <check> <ocean_surface plug-in> <wake plug-in> <asset dir>
// Exit codes: 0 pass, 1 fail, 2 usage.

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "kelvin_support.hpp"

namespace {

  using namespace wake_kelvin;

  std::string plugin_ocean, plugin_wake, asset_dir;

  constexpr double kAlpha = 0.407;  // the production calibration, 1 / 2.4548 to 3 digits
  constexpr std::int64_t kW100 = 101, kTransom = 104;
  constexpr std::int64_t kBox = 301, kPrism80 = 302, kPrism70 = 303, kCoarse = 304, kFine = 305;
  // Meshes whose signed volume is wrong.
  constexpr std::int64_t kDoubleSided = 306, kMixedWinding = 307;
  constexpr std::int64_t kTug = 201;
  constexpr std::uint32_t kKelvinMask = curf::kEnvElevation | curf::kEnvSlope |
                                        curf::kEnvOrbitalVelocity | curf::kEnvDisplacement |
                                        curf::kEnvJacobian | curf::kEnvVelocityDivergence;
  const std::vector<double> kPulses{0.0, 2.0, 4.0};  // t_first 0, t_last 4 + receive span

  // Bounds.
  constexpr double kJacobianCombination = 9.0e-7;  // 1.875 x four FP32 ulps of 1
  constexpr double kScaleRelative = 1e-4;          // two FP32 pipelines, 1/200 of the cut bound
  constexpr double kPrismRelative = 1e-9;          // exact prism volumes, FP64 rounding
  constexpr double kMeshRelative = 1e-5;           // the closed-form mesh volume
  constexpr double kWigleyRelative = 1e-4;         // 4/9, mesh deficit 6.48e-5 plus 3.5e-5

  double speed_of(double Fn, double L) { return Fn * std::sqrt(kG * L); }

  // ---- Ships and meshes ----

  struct Ship {
    std::unique_ptr<PathKinematics> path;
    std::unique_ptr<TestMesh> mesh;
  };

  Ship mesh_ship(std::int64_t label, MeshData mesh, const PathSpec& spec) {
    Ship ship;
    ship.path = std::make_unique<PathKinematics>(static_cast<std::uint64_t>(label), spec);
    ship.mesh = std::make_unique<TestMesh>(label, ship.path.get(), std::move(mesh));
    return ship;
  }

  Ship wigley_ship(std::int64_t label,
                   const Wigley& hull,
                   const PathSpec& spec,
                   int nx = 512,
                   int nz = 64) {
    return mesh_ship(label, wigley_mesh(hull, nx, nz, 0.05 * hull.L), spec);
  }

  // A closed vertical prism from z = -T to the freeboard: a rectangular plan L x B whose forward
  // `bow` meters taper linearly to a point on the centerline (bow 0: a box). Its block
  // coefficient is the plan area over L B, 1 - bow / (2 L).
  MeshData prism_mesh(double L, double B, double T, double freeboard, double bow) {
    std::vector<std::array<double, 2>> plan{{-0.5 * L, -0.5 * B}};  // counterclockwise from +z
    if (bow > 0.0) {
      plan.push_back({0.5 * L - bow, -0.5 * B});
      plan.push_back({0.5 * L, 0.0});
      plan.push_back({0.5 * L - bow, 0.5 * B});
    } else {
      plan.push_back({0.5 * L, -0.5 * B});
      plan.push_back({0.5 * L, 0.5 * B});
    }
    plan.push_back({-0.5 * L, 0.5 * B});
    const auto n = static_cast<std::uint32_t>(plan.size());
    MeshData mesh;
    for (const double z : {-T, freeboard})
      for (const auto& p : plan) mesh.vertices.insert(mesh.vertices.end(), {p[0], p[1], z});
    for (std::uint32_t k = 1; k + 1 < n; ++k) {
      mesh.triangles.insert(mesh.triangles.end(), {0u, k + 1, k});         // bottom, outward -z
      mesh.triangles.insert(mesh.triangles.end(), {n, n + k, n + k + 1});  // top, outward +z
    }
    for (std::uint32_t i = 0; i < n; ++i) {  // sides, outward
      const std::uint32_t j = (i + 1) % n;
      mesh.triangles.insert(mesh.triangles.end(), {i, j, n + j});
      mesh.triangles.insert(mesh.triangles.end(), {i, n + j, n + i});
    }
    return mesh;
  }

  // The prism family of the B and V checks: L 60 m, B 12 m, T 4 m, freeboard 2 m.
  constexpr double kPrismL = 60.0, kPrismB = 12.0, kPrismT = 4.0, kPrismFreeboard = 2.0;

  // The exact block coefficient of the parabolic Wigley mesh of wigley_mesh (nx even, so a
  // station lies at midship): the surface is the tensor trapezoid of the half-breadth up to a
  // diagonal term that vanishes for pointed ends, so V = (4/9) L B T (1 - nx^-2)(1 - (4 nz^2)^-1).
  double wigley_mesh_block_coefficient(int nx, int nz) {
    return 4.0 / 9.0 * (1.0 - 1.0 / (static_cast<double>(nx) * nx)) *
           (1.0 - 1.0 / (4.0 * static_cast<double>(nz) * nz));
  }

  // ---- Records and logs ----

  // Create, bind and prepare only (the prepare-time records); no reserve.
  bool prepare_only(CheckLog& log,
                    Scenario& scenario,
                    WakeRun& run,
                    const KelvinParams& params,
                    curf::IModel* sea,
                    const std::vector<curf::IModel*>& vessels,
                    curf::IModel* timeline) {
    support::StderrCapture capture;
    capture.begin();
    bool ok = run.wake.create_yaml(log, scenario.plugins, kelvin_yaml(params, vessels));
    if (ok) run.status = run.wake.bind(scenario.plugins, sea, vessels, timeline);
    if (ok && curf::is_ok(run.status))
      run.status = run.wake.environment->prepare(scenario.context.run(scenario.runtime));
    run.log_text = capture.end();
    std::cout << run.log_text;
    return ok && log.status_ok("create, bind and prepare the wake", run.status);
  }

  // The kelvin_vessel record of one mesh id, copied out of the run's log; nullopt if missing.
  std::optional<Json> vessel_of(CheckLog& log, const WakeRun& run, std::int64_t label) {
    const std::vector<Json> records = diagnostics_records(run.log_text, "kelvin_vessel");
    const Json* record = vessel_record(records, label);
    if (!log.is_true("kelvin_vessel record for mesh id " + std::to_string(label),
                     record != nullptr))
      return std::nullopt;
    return *record;
  }

  bool has_warning(const Json& record, const std::string& text) {
    const Json* list = record.get("warnings");
    if (list == nullptr) return false;
    for (const Json& item : list->items)
      if (item.text.find(text) != std::string::npos) return true;
    return false;
  }

  bool has_exact_warning(const Json& record, const std::string& text) {
    const Json* list = record.get("warnings");
    if (list == nullptr) return false;
    for (const Json& item : list->items)
      if (item.text == text) return true;
    return false;
  }

  // One log line holds both the warning text and "mesh id <label>".
  bool logged_with_id(const std::string& text, const std::string& warning, std::int64_t label) {
    std::istringstream lines(text);
    std::string line;
    const std::string id = "mesh id " + std::to_string(label);
    while (std::getline(lines, line))
      if (contains(line, warning) && contains(line, id)) return true;
    return false;
  }

  // ---- Columns of the Kelvin mask ----

  struct Column {
    std::string name;
    int index;
    bool linear;  // every column but the Jacobian is linear in the source
  };

  std::vector<Column> kelvin_columns() {
    std::vector<Column> out;
    int c = 0;
    for (const std::uint32_t bit : mask_bits(kKelvinMask)) {
      std::vector<std::string> names;
      switch (bit) {
        case curf::kEnvElevation:
          names = {"eta"};
          break;
        case curf::kEnvSlope:
          names = {"slope_x", "slope_y"};
          break;
        case curf::kEnvOrbitalVelocity:
          names = {"u", "v", "w"};
          break;
        case curf::kEnvDisplacement:
          names = {"D_x", "D_y"};
          break;
        case curf::kEnvJacobian:
          names = {"J"};
          break;
        default:
          names = {"divergence"};
          break;
      }
      for (const std::string& name : names) out.push_back({name, c++, bit != curf::kEnvJacobian});
    }
    return out;
  }

  std::vector<double> column_values(const std::vector<float>& table,
                                    int columns,
                                    int c,
                                    double factor = 1.0) {
    std::vector<double> out(table.size() / static_cast<std::size_t>(columns));
    for (std::size_t i = 0; i < out.size(); ++i)
      out[i] = factor * static_cast<double>(table[i * columns + c]);
    return out;
  }

  // Entries of column c (or of every entry when c < 0) where measured != factor * reference in
  // FP32; factor is a power of two, so the product is exact.
  std::int64_t mismatches(const std::vector<float>& measured,
                          const std::vector<float>& reference,
                          float factor,
                          int columns,
                          int c) {
    if (measured.size() != reference.size()) return -1;
    std::int64_t count = 0;
    for (std::size_t i = 0; i < measured.size(); ++i) {
      if (c >= 0 && static_cast<int>(i % static_cast<std::size_t>(columns)) != c) continue;
      if (!(measured[i] == factor * reference[i])) ++count;
    }
    return count;
  }

  // The Kelvin cuts (kelvin_cuts) of a hull of waterline length L at 4 m, about the body origin
  // `origin`, heading +x.
  std::vector<std::array<double, 2>> cut_points_of(std::array<double, 2> origin, double L) {
    std::vector<std::array<double, 2>> points;
    for (const Cut& cut : kelvin_cuts(L, 4.0))
      for (std::size_t i = 0; i < cut.X.size(); ++i)
        points.push_back(to_scene(origin, 0.0, cut.X[i], cut.y[i]));
    return points;
  }

  double max_abs(const std::vector<double>& values) {
    double m = 0.0;
    for (const double v : values) m = std::max(m, std::abs(v));
    return m;
  }

  // ======================= Linearity in the amplitude scale =======================

  struct Variant {
    std::string name;
    std::optional<double> scale;  // absent: no override, the production default
    bool frozen = false;
    // Filled by the run:
    bool ok = false;
    std::vector<float> table, grid_eta, grid_slope;
    std::optional<Json> record;
  };

  int linearity() {
    CheckLog log("wake.calibration.linearity");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    // The truncated Wigley: panels (strengths and moments) and an aft-facing sheet with its
    // closure, so a scale missing from any of the three shows.
    const Wigley hull = Wigley::truncated(100.0, -25.0);
    const double Lwl = hull.waterline_length(), U = speed_of(0.3, Lwl), t = 2.0, k_cap = kPi / 8.0;
    Ship ship = wigley_ship(kTransom, hull, straight_path(U, 0.0, {0.0, 0.0}));
    const auto origin = ship.path->position(t);
    const auto points = cut_points_of(origin, Lwl);
    const curf::GridSpec spec{{origin[0] - 200.0, origin[1] - 40.0}, {4.0, 4.0}, 48, 32};
    const std::int64_t capacity =
        std::max<std::int64_t>(static_cast<std::int64_t>(points.size()),
                               static_cast<std::int64_t>(spec.nx) * spec.ny) +
        8;
    std::vector<Variant> variants{{"scale 1", 1.0},
                                  {"scale 1/2", 0.5},
                                  {"scale 1/4", 0.25},
                                  {"default (no override)", std::nullopt},
                                  {"override 0.407", 0.407},
                                  {"frozen, scale 1", 1.0, true},
                                  {"frozen, scale 1/2", 0.5, true}};
    for (Variant& v : variants) {
      CalmSea sea;
      FakeTimeline timeline(kPulses);
      KelvinParams params;
      params.kelvin_k_max_rad_m = k_cap;
      params.kelvin_history_s = 60.0;
      params.kelvin_amplitude_scale = v.scale;
      if (v.frozen) params.evaluation = "frozen";
      WakeRun run;
      if (!run.ready(log,
                     scenario,
                     params,
                     &sea,
                     {ship.mesh.get()},
                     &timeline,
                     bounding_region(points, 60.0),
                     capacity,
                     1,
                     false))
        continue;
      if (!log.status_ok(v.name + ": sample",
                         sample_plan(log,
                                     *run.wake.environment,
                                     scenario.runtime,
                                     kKelvinMask,
                                     at_time(points, t),
                                     kInfinity,
                                     v.table)))
        continue;
      bool grids = true;
      for (const auto& [field, components] :
           std::vector<std::pair<curf::EnvField, int>>{{curf::kEnvElevation, 1},
                                                       {curf::kEnvSlope, 2}}) {
        support::EnvironmentField env{field, "grid", components, {}};
        grids =
            grids && support::model_grid(log,
                                         *run.wake.environment,
                                         scenario.runtime,
                                         env,
                                         spec,
                                         curf::Epoch{kCollectionEpochNs},
                                         t,
                                         field == curf::kEnvElevation ? v.grid_eta : v.grid_slope);
      }
      v.record = vessel_of(log, run, kTransom);
      v.ok = grids && v.record.has_value();
    }
    const auto find = [&](const std::string& name) -> Variant& {
      return *std::find_if(variants.begin(), variants.end(), [&](const Variant& v) {
        return v.name == name;
      });
    };
    Variant& one = find("scale 1");
    Variant& half = find("scale 1/2");
    Variant& quarter = find("scale 1/4");
    Variant& standard = find("default (no override)");
    Variant& override_alpha = find("override 0.407");
    Variant& frozen_one = find("frozen, scale 1");
    Variant& frozen_half = find("frozen, scale 1/2");
    for (const Variant& v : variants)
      if (!log.is_true(v.name + ": ran", v.ok)) return log.finish();

    const int columns = mask_columns(kKelvinMask);
    const std::vector<Column> list = kelvin_columns();
    const int jacobian = column_of(kKelvinMask, curf::kEnvJacobian);

    // Premise: a field to scale, on every linear column, and a Jacobian away from 1.
    for (const Column& c : list) {
      const std::vector<double> values = column_values(one.table, columns, c.index);
      if (c.linear)
        log.at_least("premise: scale 1 max |" + c.name + "| > 0", max_abs(values), 1e-30);
    }
    {
      std::vector<double> j1 = column_values(one.table, columns, jacobian);
      for (double& j : j1) j -= 1.0;
      log.at_least("premise: scale 1 max |J - 1| (the Jacobian check resolves 1 % of it)",
                   max_abs(j1),
                   1e-4);
    }

    // Power-of-two scales: every linear column and the grids are exactly s times scale 1.
    for (const auto& [v, base, s] :
         std::vector<std::tuple<Variant*, Variant*, float>>{{&half, &one, 0.5F},
                                                            {&quarter, &one, 0.25F},
                                                            {&frozen_half, &frozen_one, 0.5F}}) {
      for (const Column& c : list)
        if (c.linear)
          log.equal("" + v->name + ": " + c.name + " entries not exactly " + support::format(s, 3) +
                        " x " + base->name,
                    mismatches(v->table, base->table, s, columns, c.index),
                    0);
      log.equal("" + v->name + ": grid() elevation entries not exactly s x " + base->name,
                mismatches(v->grid_eta, base->grid_eta, s, 1, -1),
                0);
      log.equal("" + v->name + ": grid() slope entries not exactly s x " + base->name,
                mismatches(v->grid_slope, base->grid_slope, s, 2, -1),
                0);
    }

    // The Jacobian det(I + s dD): J(1/4) - 1 = 0.75 (J(1/2) - 1) - 0.125 (J(1) - 1).
    {
      const auto j1 = column_values(one.table, columns, jacobian),
                 jh = column_values(half.table, columns, jacobian),
                 jq = column_values(quarter.table, columns, jacobian);
      double worst = 0.0;
      for (std::size_t i = 0; i < j1.size(); ++i)
        worst = std::max(worst,
                         std::abs((jq[i] - 1.0) - (0.75 * (jh[i] - 1.0) - 0.125 * (j1[i] - 1.0))) /
                             std::max({1.0, std::abs(j1[i]), std::abs(jh[i]), std::abs(jq[i])}));
      log.at_most("Jacobian: |J(1/4) - 1 - 0.75 (J(1/2) - 1) + 0.125 (J(1) - 1)| / max(1, |J|)",
                  worst,
                  kJacobianCombination);
    }

    // The default is exactly the 0.407 override.
    log.equal("default = override 0.407: sample entries that differ",
              mismatches(standard.table, override_alpha.table, 1.0F, columns, -1),
              0);
    log.equal("default = override 0.407: grid() elevation entries that differ",
              mismatches(standard.grid_eta, override_alpha.grid_eta, 1.0F, 1, -1),
              0);
    log.equal("default = override 0.407: grid() slope entries that differ",
              mismatches(standard.grid_slope, override_alpha.grid_slope, 1.0F, 2, -1),
              0);
    log.same("default: record kelvin_amplitude_scale is 0.407",
             standard.record->num("kelvin_amplitude_scale"),
             kAlpha);
    log.same("override 0.407: record kelvin_amplitude_scale",
             override_alpha.record->num("kelvin_amplitude_scale"),
             kAlpha);
    log.same("override 1: record kelvin_amplitude_scale",
             one.record->num("kelvin_amplitude_scale"),
             1.0);
    log.same("override 1/2: record kelvin_amplitude_scale",
             half.record->num("kelvin_amplitude_scale"),
             0.5);
    log.same("override 1/4: record kelvin_amplitude_scale",
             quarter.record->num("kelvin_amplitude_scale"),
             0.25);
    log.same("default = override 0.407: wave_resistance_n",
             standard.record->num("wave_resistance_n"),
             override_alpha.record->num("wave_resistance_n"));

    // The production scale: alpha times the field at 1, to FP32 rounding.
    for (const Column& c : list) {
      if (!c.linear) continue;
      log.at_most("default: " + c.name + " relative L2 against 0.407 x scale 1",
                  relative_l2(column_values(standard.table, columns, c.index),
                              column_values(one.table, columns, c.index, kAlpha)),
                  kScaleRelative);
    }
    log.at_most("default: grid() elevation relative L2 against 0.407 x scale 1",
                relative_l2(column_values(standard.grid_eta, 1, 0),
                            column_values(one.grid_eta, 1, 0, kAlpha)),
                kScaleRelative);
    for (int k = 0; k < 2; ++k)
      log.at_most("default: grid() slope component " + std::to_string(k) +
                      " relative L2 against 0.407 x scale 1",
                  relative_l2(column_values(standard.grid_slope, 2, k),
                              column_values(one.grid_slope, 2, k, kAlpha)),
                  kScaleRelative);

    // The wave resistance scales by s^2: exactly for powers of two, to rounding for alpha.
    const double R1 = one.record->num("wave_resistance_n");
    log.at_least("premise: scale 1 wave_resistance_n > 0", R1, 1e-30);
    log.same("wave_resistance_n at 1/2 = R(1) / 4 exactly",
             half.record->num("wave_resistance_n"),
             0.25 * R1);
    log.same("wave_resistance_n at 1/4 = R(1) / 16 exactly",
             quarter.record->num("wave_resistance_n"),
             0.0625 * R1);
    log.near_rel("default wave_resistance_n = 0.407^2 R(1)",
                 standard.record->num("wave_resistance_n"),
                 kAlpha * kAlpha * R1,
                 kScaleRelative);

    // The scale changes amplitudes only: geometry, discretization and warnings are the same.
    for (const Variant* v : {&half, &quarter, &standard, &override_alpha}) {
      const Json& a = *v->record;
      const Json& b = *one.record;
      for (const char* key : {"length_m",
                              "beam_m",
                              "draft_m",
                              "block_coefficient",
                              "froude",
                              "rms_slope",
                              "max_slope",
                              "bluff_share",
                              "time_step_s",
                              "sources",
                              "sheets",
                              "closure_m",
                              "speed_mps"})
        log.same("" + v->name + ": " + key + " as at scale 1", a.num(key), b.num(key));
      for (const char* key : {"panels", "sheet_x_m"}) {
        const Json* x = a.get(key);
        const Json* y = b.get(key);
        bool equal = x != nullptr && y != nullptr && x->items.size() == y->items.size();
        for (std::size_t i = 0; equal && i < x->items.size(); ++i)
          equal = x->items[i].number == y->items[i].number;
        log.is_true("" + v->name + ": " + key + " as at scale 1", equal);
      }
      const Json* wa = a.get("warnings");
      const Json* wb = b.get("warnings");
      bool equal = wa != nullptr && wb != nullptr && wa->items.size() == wb->items.size();
      for (std::size_t i = 0; equal && i < wa->items.size(); ++i)
        equal = wa->items[i].text == wb->items[i].text;
      log.is_true("" + v->name + ": warnings as at scale 1", equal);
      if (v == &half ||
          v == &quarter) {  // f_drop is a ratio of resistances: exact for powers of two
        const Json* fa = a.get("f_drop");
        const Json* fb = b.get("f_drop");
        bool same_f = fa != nullptr && fb != nullptr && fa->items.size() == fb->items.size();
        for (std::size_t i = 0; same_f && i < fa->items.size(); ++i)
          same_f = fa->items[i].items.size() == 2 && fb->items[i].items.size() == 2 &&
                   fa->items[i].items[0].number == fb->items[i].items[0].number &&
                   fa->items[i].items[1].number == fb->items[i].items[1].number;
        log.is_true("" + v->name + ": f_drop as at scale 1", same_f);
      }
    }
    return log.finish();
  }

  // ======================= The override's schema and binding =======================

  int schema() {
    CheckLog log("wake.calibration.schema");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    const std::vector<std::pair<std::string, std::string>> accepted{
        {"1.0", "vessels: [{mesh_id: 1, kelvin_amplitude_scale: 1.0}]\n"},
        {"0.407", "vessels: [{mesh_id: 1, kelvin_amplitude_scale: 0.407}]\n"},
        {"0.001", "vessels: [{mesh_id: 1, kelvin_amplitude_scale: 0.001}]\n"},
        {"2.5 (above 1)", "vessels: [{mesh_id: 1, kelvin_amplitude_scale: 2.5}]\n"},
        {"beside the dark-wake overrides, two vessels",
         "vessels: [{mesh_id: 1, initial_width_m: 2.0, foam_coverage: 0.5, kelvin_amplitude_scale: "
         "0.5}, "
         "{mesh_id: 2, kelvin_amplitude_scale: 1.0}]\n"},
        {"with Kelvin off",
         "components: {kelvin: false}\nvessels: [{mesh_id: 1, kelvin_amplitude_scale: 0.5}]\n"}};
    for (const auto& [what, yaml] : accepted) {
      support::CreatedModel model;
      const support::CreateOutcome outcome = scenario.plugins.create(kWakeModel, yaml, model);
      log.status_ok("accepted: " + what, outcome.status);
      if (!curf::is_ok(outcome.status)) log.note(outcome.detail());
    }
    struct Refused {
      std::string what, yaml;
      bool names_key;  // the message names kelvin_amplitude_scale (a range error of the reader)
    };
    const std::vector<Refused> refused{
        {"0", "vessels: [{mesh_id: 1, kelvin_amplitude_scale: 0.0}]\n", true},
        {"-0.0", "vessels: [{mesh_id: 1, kelvin_amplitude_scale: -0.0}]\n", true},
        {"negative", "vessels: [{mesh_id: 1, kelvin_amplitude_scale: -0.5}]\n", true},
        {".inf (a string)", "vessels: [{mesh_id: 1, kelvin_amplitude_scale: .inf}]\n", false},
        {".nan (a string)", "vessels: [{mesh_id: 1, kelvin_amplitude_scale: .nan}]\n", false},
        {"text", "vessels: [{mesh_id: 1, kelvin_amplitude_scale: thin}]\n", false},
        {"a list", "vessels: [{mesh_id: 1, kelvin_amplitude_scale: [0.5]}]\n", false},
        {"at the top level (a per-vessel key only)", "kelvin_amplitude_scale: 0.5\n", false},
        {"without mesh_id", "vessels: [{kelvin_amplitude_scale: 0.5}]\n", false},
        {"two entries with one mesh_id",
         "vessels: [{mesh_id: 1, kelvin_amplitude_scale: 1.0}, {mesh_id: 1, "
         "kelvin_amplitude_scale: 0.5}]\n",
         false}};
    for (const Refused& r : refused) {
      support::CreatedModel model;
      const support::CreateOutcome outcome = scenario.plugins.create(kWakeModel, r.yaml, model);
      log.is_true("refused: " + r.what, !curf::is_ok(outcome.status), outcome.detail());
      if (r.names_key)
        log.is_true("refused: " + r.what + ": the message names kelvin_amplitude_scale",
                    contains(outcome.detail(), "kelvin_amplitude_scale"),
                    outcome.detail());
    }
    // The binding is that of model_test.cpp's vessel_overrides; the override reaches the record.
    const std::string head =
        "components: {kelvin: true, film: false, bubbles: false, foam: false}\n"
        "kelvin_k_max_rad_m: " +
        support::yaml_real(kPi / 8.0) +
        "\nkelvin_history_s: 60.0\n"
        "diagnostics: true\n";
    const double U = speed_of(0.3, kPrismL);
    {
      Ship ship = mesh_ship(kPrism70,
                            prism_mesh(kPrismL, kPrismB, kPrismT, kPrismFreeboard, 0.6 * kPrismL),
                            straight_path(U, 0.0, {0.0, 0.0}));
      CalmSea sea;
      FakeTimeline timeline(kPulses);
      Wake wake;
      if (wake.create_yaml(log,
                           scenario.plugins,
                           head + "vessels: [{mesh_id: 999, kelvin_amplitude_scale: 0.5}]\n"))
        log.status_code("an override for a mesh id no bound vessel has",
                        wake.bind(scenario.plugins, &sea, {ship.mesh.get()}, &timeline),
                        curf::StatusCode::invalid_argument);
    }
    {
      Ship a = mesh_ship(kPrism70,
                         prism_mesh(kPrismL, kPrismB, kPrismT, kPrismFreeboard, 0.6 * kPrismL),
                         straight_path(U, 0.0, {0.0, 0.0}));
      Ship b = mesh_ship(kPrism70,
                         prism_mesh(kPrismL, kPrismB, kPrismT, kPrismFreeboard, 0.6 * kPrismL),
                         straight_path(U, 0.0, {0.0, 500.0}));
      CalmSea sea;
      FakeTimeline timeline(kPulses);
      Wake wake;
      if (wake.create_yaml(log,
                           scenario.plugins,
                           head + "vessels: [{mesh_id: " + std::to_string(kPrism70) +
                               ", kelvin_amplitude_scale: 0.5}]\n"))
        log.status_code("an override for a mesh id two bound vessels share",
                        wake.bind(scenario.plugins, &sea, {a.mesh.get(), b.mesh.get()}, &timeline),
                        curf::StatusCode::invalid_argument);
    }
    {
      // Two vessels, one overridden: the override applies to its mesh id only.
      Ship a = mesh_ship(kPrism70,
                         prism_mesh(kPrismL, kPrismB, kPrismT, kPrismFreeboard, 0.6 * kPrismL),
                         straight_path(U, 0.0, {0.0, 0.0}));
      Ship b = mesh_ship(kPrism80,
                         prism_mesh(kPrismL, kPrismB, kPrismT, kPrismFreeboard, 0.4 * kPrismL),
                         straight_path(U, 0.0, {0.0, 500.0}));
      CalmSea sea;
      FakeTimeline timeline(kPulses);
      KelvinParams params;
      params.kelvin_k_max_rad_m = kPi / 8.0;
      params.kelvin_history_s = 60.0;
      params.kelvin_amplitude_scale = 0.5;
      // The YAML names mesh a only; both vessels are bound.
      WakeRun both;
      support::StderrCapture capture;
      capture.begin();
      bool ok = both.wake.create_yaml(log, scenario.plugins, kelvin_yaml(params, {a.mesh.get()}));
      if (ok)
        both.status =
            both.wake.bind(scenario.plugins, &sea, {a.mesh.get(), b.mesh.get()}, &timeline);
      if (ok && curf::is_ok(both.status))
        both.status = both.wake.environment->prepare(scenario.context.run(scenario.runtime));
      both.log_text = capture.end();
      std::cout << both.log_text;
      if (ok && log.status_ok("two vessels, one overridden: prepare", both.status)) {
        const auto ra = vessel_of(log, both, kPrism70), rb = vessel_of(log, both, kPrism80);
        if (ra)
          log.same("the overridden vessel's kelvin_amplitude_scale",
                   ra->num("kelvin_amplitude_scale"),
                   0.5);
        if (rb)
          log.same("the other vessel keeps the default", rb->num("kelvin_amplitude_scale"), kAlpha);
      }
    }
    return log.finish();
  }

  // ======================= The mesh block coefficient =======================

  int block_coefficient() {
    CheckLog log("wake.calibration.block_coefficient");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    struct Case {
      std::string id;
      std::int64_t label;
      std::function<MeshData()> mesh;
      double L, B, T;    // the waterline length, largest waterline breadth and draft of the mesh
      double expected;   // C_B
      double tolerance;  // relative
      std::optional<double> analytic;  // the continuous hull's C_B, with kWigleyRelative
    };
    const Wigley wigley = Wigley::parabolic(100.0);
    const std::vector<Case> cases{
        {"box",
         kBox,
         [] { return prism_mesh(kPrismL, kPrismB, kPrismT, kPrismFreeboard, 0.0); },
         kPrismL,
         kPrismB,
         kPrismT,
         1.0,
         kPrismRelative,
         std::nullopt},
        {"prism, bow 0.4 L",
         kPrism80,
         [] { return prism_mesh(kPrismL, kPrismB, kPrismT, kPrismFreeboard, 0.4 * kPrismL); },
         kPrismL,
         kPrismB,
         kPrismT,
         0.8,
         kPrismRelative,
         std::nullopt},
        {"prism, bow 0.6 L",
         kPrism70,
         [] { return prism_mesh(kPrismL, kPrismB, kPrismT, kPrismFreeboard, 0.6 * kPrismL); },
         kPrismL,
         kPrismB,
         kPrismT,
         0.7,
         kPrismRelative,
         std::nullopt},
        {"Wigley mesh 16 x 4",
         kCoarse,
         [&] { return wigley_mesh(wigley, 16, 4, 0.05 * wigley.L); },
         wigley.L,
         wigley.B,
         wigley.T,
         wigley_mesh_block_coefficient(16, 4),
         kMeshRelative,
         std::nullopt},
        {"Wigley mesh 512 x 64",
         kFine,
         [&] { return wigley_mesh(wigley, 512, 64, 0.05 * wigley.L); },
         wigley.L,
         wigley.B,
         wigley.T,
         wigley_mesh_block_coefficient(512, 64),
         kMeshRelative,
         4.0 / 9.0}};
    for (const Case& c : cases) {
      Ship ship = mesh_ship(c.label, c.mesh(), straight_path(speed_of(0.3, c.L), 0.0, {0.0, 0.0}));
      log.equal(c.id + ": the mesh is closed", ship.mesh->mesh_open_edge_count(), 0);
      CalmSea sea;
      FakeTimeline timeline(kPulses);
      KelvinParams params;
      params.kelvin_k_max_rad_m = kPi / 8.0;
      params.kelvin_history_s = 60.0;
      WakeRun run;
      if (!prepare_only(log, scenario, run, params, &sea, {ship.mesh.get()}, &timeline)) continue;
      const auto r = vessel_of(log, run, c.label);
      if (!r) continue;
      log.near_rel(c.id + ": premise length_m (L_wl)", r->num("length_m"), c.L, 1e-6);
      log.near_rel(c.id + ": premise beam_m", r->num("beam_m"), c.B, 1e-6);
      log.near_rel(c.id + ": premise draft_m", r->num("draft_m"), c.T, 1e-6);
      log.near_rel(c.id + ": block_coefficient = V / (L_wl B T) of the mesh",
                   r->num("block_coefficient"),
                   c.expected,
                   c.tolerance);
      if (c.analytic)
        log.near_rel(c.id + ": block_coefficient against the parabolic Wigley's 4/9",
                     r->num("block_coefficient"),
                     *c.analytic,
                     kWigleyRelative);
      log.is_true(c.id + ": no mesh-orientation warning",
                  !has_warning(*r, "hull mesh not closed or not consistently oriented"));
    }

    // A double-sided box (every face also reversed; signed volume 0) and a box with one bottom
    // triangle reversed (signed volume 0). C_B falls back to the section-area volume, 1 within
    // its 401-station trapezoid error, and the orientation warning is logged.
    // one_bottom: reverse only the first triangle, which prism_mesh writes for the bottom (the
    // bottom's two triangles carry equal signed volume, so the sum becomes 0).
    const auto reversed = [](MeshData mesh, bool one_bottom) {
      if (one_bottom) {
        std::swap(mesh.triangles[1], mesh.triangles[2]);
        return mesh;
      }
      const std::size_t rows = mesh.triangles.size() / 3;
      for (std::size_t row = 0; row < rows; ++row)
        mesh.triangles.insert(
            mesh.triangles.end(),
            {mesh.triangles[3 * row], mesh.triangles[3 * row + 2], mesh.triangles[3 * row + 1]});
      return mesh;
    };
    const MeshData box = prism_mesh(kPrismL, kPrismB, kPrismT, kPrismFreeboard, 0.0);
    for (const auto& [id, label, mesh] :
         {std::tuple{std::string("double-sided box"), kDoubleSided, reversed(box, false)},
          std::tuple{std::string("box with one reversed bottom triangle"),
                     kMixedWinding,
                     reversed(box, true)}}) {
      Ship ship = mesh_ship(label, mesh, straight_path(speed_of(0.3, kPrismL), 0.0, {0.0, 0.0}));
      CalmSea sea;
      FakeTimeline timeline(kPulses);
      KelvinParams params;
      params.kelvin_k_max_rad_m = kPi / 8.0;
      params.kelvin_history_s = 60.0;
      WakeRun run;
      if (!prepare_only(log, scenario, run, params, &sea, {ship.mesh.get()}, &timeline)) continue;
      const auto r = vessel_of(log, run, label);
      if (!r) continue;
      log.near_rel(id + ": block_coefficient from the section areas",
                   r->num("block_coefficient"),
                   1.0,
                   5e-3);
      log.is_true(id + ": orientation warning",
                  has_exact_warning(
                      *r,
                      "hull mesh not closed or not consistently oriented: C_B from section areas"));
    }
    return log.finish();
  }

  // ======================= The full-hull warning =======================

  int warnings() {
    CheckLog log("wake.calibration.warnings");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    const std::string rms = "rms |dY/dx| > 0.1", low = "Fn < 0.2",
                      transom = "transom: closure from 2D linear theory";
    struct Case {
      std::string id;
      std::int64_t label;
      std::function<MeshData()> mesh;
      double L_wl, Fn;
      bool diagnostics;
      std::vector<std::string> present, absent;
      bool full;  // the full-hull warning, exact text
    };
    const auto prism = [](double bow) {
      return [bow] { return prism_mesh(kPrismL, kPrismB, kPrismT, kPrismFreeboard, bow); };
    };
    const Wigley wigley = Wigley::parabolic(100.0);
    const std::vector<Case> cases{{"C_B 0.8 at Fn 0.15",
                                   kPrism80,
                                   prism(0.4 * kPrismL),
                                   kPrismL,
                                   0.15,
                                   true,
                                   {low, transom},
                                   {rms},
                                   true},
                                  {"C_B 0.8 at Fn 0.25",
                                   kPrism80,
                                   prism(0.4 * kPrismL),
                                   kPrismL,
                                   0.25,
                                   true,
                                   {transom},
                                   {low, rms},
                                   false},
                                  {"C_B 1 (box) at Fn 0.15",
                                   kBox,
                                   prism(0.0),
                                   kPrismL,
                                   0.15,
                                   true,
                                   {low, transom},
                                   {rms},
                                   true},
                                  {"C_B 0.7 at Fn 0.15",
                                   kPrism70,
                                   prism(0.6 * kPrismL),
                                   kPrismL,
                                   0.15,
                                   true,
                                   {low, transom},
                                   {rms},
                                   false},
                                  {"Wigley C_B 4/9 at Fn 0.15",
                                   kW100,
                                   [&] { return wigley_mesh(wigley, 512, 64, 0.05 * wigley.L); },
                                   wigley.L,
                                   0.15,
                                   true,
                                   {low},
                                   {rms, transom},
                                   false},
                                  {"C_B 0.8 at Fn 0.15, diagnostics off",
                                   kPrism80,
                                   prism(0.4 * kPrismL),
                                   kPrismL,
                                   0.15,
                                   false,
                                   {low},
                                   {},
                                   true}};
    for (const Case& c : cases) {
      Ship ship =
          mesh_ship(c.label, c.mesh(), straight_path(speed_of(c.Fn, c.L_wl), 0.0, {0.0, 0.0}));
      CalmSea sea;
      FakeTimeline timeline(kPulses);
      KelvinParams params;
      params.kelvin_k_max_rad_m = kPi / 8.0;
      params.kelvin_history_s = 60.0;
      params.diagnostics = c.diagnostics;
      WakeRun run;
      if (!prepare_only(log, scenario, run, params, &sea, {ship.mesh.get()}, &timeline)) continue;
      // Warnings are logged with the mesh id whether diagnostics are on or off.
      for (const std::string& w : c.present)
        log.is_true(c.id + ": warning '" + w + "' logged with the mesh id",
                    logged_with_id(run.log_text, w, c.label));
      log.is_true(c.id + (c.full ? ": the full-hull warning is logged with the mesh id"
                                 : ": no full-hull warning is logged"),
                  logged_with_id(run.log_text, kFullHullWarning, c.label) == c.full);
      log.is_true(c.id + (c.full ? ": the full-hull text is in the log"
                                 : ": the full-hull text is not in the log"),
                  contains(run.log_text, "full hull at low Fn") == c.full);
      log.is_true(c.id + ": the rms |dY/dx| warning is never logged", !contains(run.log_text, rms));
      if (!c.diagnostics) {
        log.is_true(c.id + ": no diagnostics line", !contains(run.log_text, kDiagnosticsLine));
        continue;
      }
      const auto r = vessel_of(log, run, c.label);
      if (!r) continue;
      for (const char* key : {"kelvin_amplitude_scale", "block_coefficient", "rms_slope"})
        log.is_true(c.id + ": kelvin_vessel key " + key, r->get(key) != nullptr);
      for (const std::string& w : c.present)
        log.is_true(c.id + ": warning '" + w + "' in the record", has_warning(*r, w));
      for (const std::string& w : c.absent)
        log.is_true(c.id + ": no warning '" + w + "' in the record", !has_warning(*r, w));
      log.is_true(c.id + (c.full ? ": the record lists the full-hull warning, exact text"
                                 : ": the record has no full-hull warning"),
                  has_exact_warning(*r, kFullHullWarning) == c.full &&
                      has_warning(*r, "full hull") == c.full);
      log.near_rel(c.id + ": premise froude", r->num("froude"), c.Fn, 1e-6);
    }
    return log.finish();
  }

  // ======================= A real hull (the tug) =======================

  int real_hulls() {
    CheckLog log("wake.calibration.real_hulls");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    struct Case {
      const char* name;
      std::int64_t label;
      double U, low, high;  // speed; the expected C_B window
      std::vector<std::string> present, absent;
    };
    // C_B of the tug is 0.62: 551 m^3 in 24.36 x 12.14 x 3.00 m (the asset's README).
    const std::vector<Case> cases{
        {"tug", kTug, 3.0, 0.60, 0.64, {"Fn < 0.2"}, {"rms |dY/dx| > 0.1", "full hull"}},
        {"tug", kTug, 6.0, 0.60, 0.64, {}, {"Fn < 0.2", "rms |dY/dx| > 0.1", "full hull"}}};
    for (const Case& c : cases) {
      const std::string path = asset_dir + "/boat.obj";
      MeshData mesh;
      if (!log.is_true("the tug loads from " + path, load_obj(path, mesh))) continue;
      Ship ship = mesh_ship(c.label, std::move(mesh), straight_path(c.U, 0.0, {0.0, 0.0}));
      CalmSea sea;
      FakeTimeline timeline(kPulses);
      KelvinParams params;
      params.kelvin_k_max_rad_m = kPi / 8.0;
      params.kelvin_history_s = 60.0;
      params.kelvin_amplitude_scale = std::nullopt;  // production
      WakeRun run;
      if (!prepare_only(log, scenario, run, params, &sea, {ship.mesh.get()}, &timeline)) continue;
      const auto r = vessel_of(log, run, c.label);
      if (!r) continue;
      const std::string tag = std::string(c.name) + " " + std::to_string(c.U) + " m/s: ";
      log.within(tag + "block_coefficient", r->num("block_coefficient"), c.low, c.high);
      log.same(tag + "kelvin_amplitude_scale is the default",
               r->num("kelvin_amplitude_scale"),
               kAlpha);
      for (const std::string& w : c.present)
        log.is_true(tag + "warning '" + w + "'", has_warning(*r, w));
      for (const std::string& w : c.absent)
        log.is_true(tag + "no warning '" + w + "'", !has_warning(*r, w));
    }
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  plugin_ocean = argc > 2 ? argv[2] : "";
  plugin_wake = argc > 3 ? argv[3] : "";
  asset_dir = argc > 4 ? argv[4] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"linearity", linearity},
      {"schema", schema},
      {"block_coefficient", block_coefficient},
      {"warnings", warnings},
      {"real_hulls", real_hulls},
  };
  const auto found = checks.find(check);
  if (found == checks.end() || plugin_ocean.empty() || plugin_ocean[0] != '/' ||
      plugin_wake.empty() || plugin_wake[0] != '/') {
    std::cerr << "usage: curf_wake_calibration_test <check> <absolute ocean_surface plug-in> "
                 "<absolute wake plug-in> "
                 "<asset dir>\n";
    return 2;
  }
  // Report-only: the wall time against the check's budget.
  const auto start = std::chrono::steady_clock::now();
  const int code = found->second();
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  const char* budget = std::getenv("CURF_CALIBRATION_BUDGET_S");
  std::cout << check << ": runtime " << seconds << " s (budget "
            << (budget != nullptr ? budget : "?") << " s)\n";
  return code;
}
