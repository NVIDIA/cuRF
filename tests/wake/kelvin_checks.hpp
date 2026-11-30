// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Shared pieces of the wake.kelvin checks (kelvin_*_test.cpp): the plug-in and data paths from
// the command line, the mesh ids, field mask, accuracy bounds and pulse times, the Wigley and
// reference-hull ships, the Kelvin fields out of a sampled table and their comparison, the FP64
// reference at scene points, the diagnostics records, the two crossing ships and the serpentine
// track shared by several checks, and the check declarations for the dispatcher
// (kelvin_test.cpp).

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "kelvin_support.hpp"

namespace wake_kelvin_checks {

  using namespace wake_kelvin;

  inline std::string plugin_ocean, plugin_wake, data_dir, asset_dir;

  inline constexpr std::int64_t kW100 = 101, kW60 = 102, kPoint = 103, kTransom = 104;
  inline constexpr std::int64_t kTug = 201;
  inline constexpr std::uint32_t kKelvinMask = curf::kEnvElevation | curf::kEnvSlope |
                                               curf::kEnvOrbitalVelocity | curf::kEnvDisplacement |
                                               curf::kEnvJacobian | curf::kEnvVelocityDivergence;
  // Accuracy bounds: wave resistance (relative), cut fields (relative L2), angles (deg),
  // time-dependent fields and energy (relative).
  inline constexpr double kResistanceTolerance = 0.01, kCutFieldTolerance = 0.02,
                          kAngleTolerance_deg = 0.05, kTimeDependentTolerance = 0.02;

  inline const std::vector<double> kPulses{0.0, 2.0, 4.0};  // t_first 0, t_last 4 + receive span

  inline double speed_of(double Fn, double L) { return Fn * std::sqrt(kG * L); }

  // ---- Ships ----

  struct Ship {
    std::unique_ptr<PathKinematics> path;
    std::unique_ptr<TestMesh> mesh;
    Wigley hull;
  };

  inline Ship wigley_ship(std::int64_t label,
                          const Wigley& hull,
                          const PathSpec& spec,
                          int nx = 512,
                          int nz = 64) {
    Ship ship;
    ship.hull = hull;
    ship.path = std::make_unique<PathKinematics>(static_cast<std::uint64_t>(label), spec);
    ship.mesh = std::make_unique<TestMesh>(label,
                                           ship.path.get(),
                                           wigley_mesh(hull, nx, nz, 0.05 * hull.L));
    return ship;
  }

  // The tug (examples/simulation/assets/boat), the hull of the real-hull checks.
  inline constexpr double kTugLength_m = 24.36;  // on the waterline
  inline std::string asset_path() { return asset_dir + "/boat.obj"; }

  inline bool obj_ship(CheckLog& log,
                       std::int64_t label,
                       const std::string& name,
                       const PathSpec& spec,
                       Ship& ship) {
    const std::string path = asset_path();
    MeshData mesh;
    if (!log.is_true("hull " + name + " loads from " + path, load_obj(path, mesh))) return false;
    ship.path = std::make_unique<PathKinematics>(static_cast<std::uint64_t>(label), spec);
    ship.mesh = std::make_unique<TestMesh>(label, ship.path.get(), std::move(mesh));
    log.note(name + ": " + std::to_string(ship.mesh->mesh_triangle_count()) + " triangles, " +
             std::to_string(ship.mesh->mesh_open_edge_count()) + " open edges");
    return true;
  }

  inline std::vector<curf::IModel*> models(const std::vector<Ship*>& ships) {
    std::vector<curf::IModel*> out;
    for (Ship* ship : ships) out.push_back(ship->mesh.get());
    return out;
  }

  // ---- Kelvin fields out of a sampled table (calm base: subtract its constants) ----

  inline std::vector<KelvinFields> kelvin_of(const std::vector<float>& table,
                                             std::uint32_t mask,
                                             std::array<double, 2> current) {
    const int columns = mask_columns(mask);
    const std::size_t rows = table.size() / static_cast<std::size_t>(columns);
    std::vector<KelvinFields> out(rows);
    const int e = column_of(mask, curf::kEnvElevation), s = column_of(mask, curf::kEnvSlope);
    const int v = column_of(mask, curf::kEnvOrbitalVelocity),
              d = column_of(mask, curf::kEnvDisplacement);
    const int j = column_of(mask, curf::kEnvJacobian),
              g = column_of(mask, curf::kEnvVelocityDivergence);
    for (std::size_t r = 0; r < rows; ++r) {
      const float* row = table.data() + r * columns;
      KelvinFields& f = out[r];
      if (e >= 0) f.eta = row[e];
      if (s >= 0) f.sx = row[s], f.sy = row[s + 1];
      if (v >= 0) f.u = row[v] - current[0], f.v = row[v + 1] - current[1], f.w = row[v + 2];
      if (d >= 0) f.dx = row[d], f.dy = row[d + 1];
      if (j >= 0) f.dxx = row[j] - 1.0;  // J - 1 kept in dxx; compare with jacobian() - 1
      if (g >= 0) f.div = row[g];
    }
    return out;
  }

  struct Component {
    const char* name;
    std::function<double(const KelvinFields&)> get;
  };

  inline const std::vector<Component>& measured_components() {
    static const std::vector<Component> list{
        {"eta", [](const KelvinFields& f) { return f.eta; }},
        {"slope_x", [](const KelvinFields& f) { return f.sx; }},
        {"slope_y", [](const KelvinFields& f) { return f.sy; }},
        {"u", [](const KelvinFields& f) { return f.u; }},
        {"v", [](const KelvinFields& f) { return f.v; }},
        {"w", [](const KelvinFields& f) { return f.w; }},
        {"D_x", [](const KelvinFields& f) { return f.dx; }},
        {"D_y", [](const KelvinFields& f) { return f.dy; }},
        {"J-1", [](const KelvinFields& f) { return f.dxx; }},
        {"divergence", [](const KelvinFields& f) { return f.div; }}};
    return list;
  }

  // The reference in the same layout as kelvin_of (J - 1 in dxx).
  inline std::vector<KelvinFields> as_measured(std::vector<KelvinFields> reference) {
    for (KelvinFields& f : reference) f.dxx = f.jacobian() - 1.0;
    return reference;
  }

  // Relative L2 of each component; returns the largest. `only` limits to the first n components.
  inline double compare(CheckLog& log,
                        const std::string& what,
                        const std::vector<KelvinFields>& measured,
                        const std::vector<KelvinFields>& expected,
                        double bound,
                        std::size_t only = 10) {
    double worst = 0.0;
    const auto& list = measured_components();
    for (std::size_t c = 0; c < std::min(only, list.size()); ++c) {
      std::vector<double> m, e;
      for (std::size_t i = 0; i < expected.size(); ++i) {
        m.push_back(list[c].get(measured[i]));
        e.push_back(list[c].get(expected[i]));
      }
      const double error = relative_l2(m, e);
      log.at_most(what + " " + list[c].name + " relative L2", error, bound);
      worst = std::max(worst, error);
    }
    return worst;
  }

  // Sample `mask` at scene points at one time; Kelvin fields with the calm base removed.
  inline bool kelvin_at(CheckLog& log,
                        Scenario& scenario,
                        const curf::IEnvironmentModel& model,
                        const std::vector<std::array<double, 2>>& points,
                        double t,
                        double k_max,
                        std::array<double, 2> current,
                        std::vector<KelvinFields>& out,
                        std::uint32_t mask = kKelvinMask) {
    std::vector<float> table;
    if (!log.status_ok(
            "sample at t " + support::format(t, 6),
            sample_plan(log, model, scenario.runtime, mask, at_time(points, t), k_max, table)))
      return false;
    out = kelvin_of(table, mask, current);
    return true;
  }

  // Cut points at the body origin `origin` (heading psi), flattened, with cut boundaries.
  inline std::vector<std::array<double, 2>> cut_points(const std::vector<Cut>& cuts,
                                                       std::array<double, 2> origin,
                                                       double psi) {
    std::vector<std::array<double, 2>> points;
    for (const Cut& cut : cuts)
      for (std::size_t i = 0; i < cut.X.size(); ++i)
        points.push_back(to_scene(origin, psi, cut.X[i], cut.y[i]));
    return points;
  }

  // The FP64 reference at scene points for ships on straight tracks (positions at time t).
  inline std::vector<KelvinFields> reference_at(const std::vector<StraightShip>& ships,
                                                double k_max,
                                                double history_s,
                                                double period_m,
                                                const std::vector<std::array<double, 2>>& points) {
    const FourierReference reference(ships, k_max, history_s, period_m);
    return as_measured(reference.evaluate(points));
  }

  // The kelvin_vessel and reserve_samples records of a run.
  inline const Json* vessel_of(CheckLog& log,
                               const WakeRun& run,
                               std::int64_t label,
                               std::vector<Json>& keep) {
    keep = diagnostics_records(run.log_text, "kelvin_vessel");
    const Json* record = vessel_record(keep, label);
    log.is_true("kelvin_vessel record for mesh id " + std::to_string(label), record != nullptr);
    return record;
  }

  // Create, bind and prepare only (the prepare-time records); no reserve.
  inline bool prepare_only(CheckLog& log,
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

  // Two Wigley ships on crossing straight tracks (superposition, determinism, capture).
  struct TwoShips {
    Ship a, b;
    double Ua = speed_of(0.3, 100.0), Ub = 7.0;
    TwoShips()
        : a(wigley_ship(kW100,
                        Wigley::parabolic(100.0),
                        straight_path(speed_of(0.3, 100.0), 0.0, {0.0, 0.0}))),
          b(wigley_ship(kW60,
                        Wigley::parabolic(60.0),
                        straight_path(7.0, 0.5 * kPi, {-150.0, -64.0}))) {}
    std::vector<StraightShip> reference(double t) const {
      const auto pa = a.path->position(t), pb = b.path->position(t);
      return {{a.hull, Ua, 0.0, pa[0], pa[1], true}, {b.hull, Ub, 0.5 * kPi, pb[0], pb[1], true}};
    }
  };

  inline std::vector<std::array<double, 2>> crossing_grid() {
    std::vector<std::array<double, 2>> points;
    for (int r = 0; r < 40; ++r)
      for (int c = 0; c < 40; ++c)
        points.push_back({-300.0 + 340.0 * c / 39.0, -250.0 + 350.0 * r / 39.0});
    return points;
  }

  // A serpentine heading at constant speed (frozen and horizon checks).
  inline PathSpec serpentine(double U) {
    PathSpec spec;
    const double amplitude = 20.0 * kPi / 180.0, period = 120.0;
    spec.speed = [U](double) { return U; };
    spec.heading = [=](double t) { return amplitude * std::sin(2.0 * kPi * t / period); };
    spec.heading_rate = [=](double t) {
      return amplitude * 2.0 * kPi / period * std::cos(2.0 * kPi * t / period);
    };
    spec.t_begin = -2000.0;
    spec.t_end = 2000.0;
    return spec;
  }

  // Checks, one per ctest entry wake.kelvin.<check>.
  // kelvin_steady_test.cpp
  int geometry();
  int cusp_point();
  int upstream();
  int wave_resistance();
  int band_limit();
  int steady();
  // kelvin_unsteady_test.cpp
  int transient();
  int turning();
  int fp64();
  int superposition();
  int current();
  int frozen();
  // kelvin_hulls_test.cpp
  int transom();
  int validity();
  int real_hulls();
  int convergence(const std::string& name, std::int64_t label, double U, double L, double scale);
  // kelvin_horizon_test.cpp
  int horizon_turning();
  int horizon_stopped();
  int horizon_wigley();
  int coverage();
  // kelvin_execution_test.cpp
  int determinism();
  int capture();
  int one_sea();
  int schema();
  int with_sea();

}  // namespace wake_kelvin_checks
