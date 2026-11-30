// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// wake.kelvin checks of the time-dependent Kelvin field
// (docs/explanation/simulation/physics/wake.md): the impulsive start, a turning ship, the six
// fields against the FP64 reference, the linear superposition of two ships, current advection and
// frozen evaluation.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "kelvin_checks.hpp"

namespace wake_kelvin_checks {

  // ======================= impulsive start =======================

  int transient() {
    CheckLog log("wake.kelvin.transient");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    const Wigley hull = Wigley::parabolic(1.0);
    const double U = 5.0, k0 = k0_of(U), lambda0 = 2.0 * kPi / k0, k_cap = kPi / 4.0;
    const double history = 10.0, t_s = 0.0 - history;  // emission starts at t_first - history
    Ship ship = wigley_ship(kPoint, hull, straight_path(U, 0.0, {0.0, 0.0}), 64, 16);
    CalmSea sea;
    FakeTimeline timeline({0.0, 92.0});
    // Probes one wavelength behind, outside the source's near field, where the start
    // transient's g/(4U) stationary-phase term leads (the FP64 series fits it within 0.3 %).
    const std::vector<std::array<double, 2>> probes{{-lambda0, 0.0}, {-lambda0, 0.25 * lambda0}};
    SamplePlan plan;
    const int times = 120;
    for (int n = 0; n < times; ++n) plan.table_s.push_back(0.2 + (92.0 - 0.2) * n / (times - 1));
    for (int n = 0; n < times; ++n)
      for (const auto& probe : probes) {
        plan.points.push_back(
            to_scene(ship.path->position(plan.table_s[n]), 0.0, probe[0], probe[1]));
        plan.index.push_back(static_cast<std::uint32_t>(n));
      }
    KelvinParams params;
    params.kelvin_k_max_rad_m = k_cap;
    params.kelvin_history_s = history;
    WakeRun run;
    std::vector<float> table;
    if (!run.ready(log,
                   scenario,
                   params,
                   &sea,
                   {ship.mesh.get()},
                   &timeline,
                   bounding_region(plan.points, 30.0),
                   static_cast<std::int64_t>(plan.points.size()),
                   times) ||
        !log.status_ok("multi-time sample",
                       sample_plan(log,
                                   *run.wake.environment,
                                   scenario.runtime,
                                   curf::kEnvElevation,
                                   plan,
                                   kInfinity,
                                   table)))
      return log.finish();
    const double omega_tr = kG / (4.0 * U);
    std::vector<std::vector<double>> reference_eta(probes.size());
    for (int n = 0; n < times; ++n) {  // one FP64 reference per time, both probes
      const double t = plan.table_s[n];
      const auto origin = ship.path->position(t);
      const FourierReference reference({{hull, U, 0.0, origin[0], origin[1], true}},
                                       k_cap,
                                       t - t_s,
                                       4096.0);
      std::vector<std::array<double, 2>> at;
      for (const auto& probe : probes) at.push_back(to_scene(origin, 0.0, probe[0], probe[1]));
      const auto values = reference.evaluate(at, 2);
      for (std::size_t p = 0; p < probes.size(); ++p) reference_eta[p].push_back(values[p].eta);
    }
    for (std::size_t p = 0; p < probes.size(); ++p) {
      std::vector<double> age, eta;
      const std::vector<double>& ref = reference_eta[p];
      for (int n = 0; n < times; ++n) {
        age.push_back(plan.table_s[n] - t_s);
        eta.push_back(table[n * probes.size() + p]);
      }
      const std::string tag = "probe " + std::to_string(p + 1) + ": ";
      log.at_most(tag + "time series against the FP64 impulsive-start reference, relative L2",
                  relative_l2(eta, ref),
                  kTimeDependentTolerance);
      double best = kInfinity, best_omega = 0.0, steady_value = 0.0;
      for (double f = 0.5; f <= 2.0; f += 0.0005) {
        const double omega = f * omega_tr;
        std::vector<std::vector<double>> rows;
        for (const double a : age)
          rows.push_back({1.0, std::cos(omega * a) / a, std::sin(omega * a) / a, 1.0 / a});
        const auto x = least_squares(rows, eta);
        const double residual = fit_residual(rows, eta, x);
        if (residual < best) best = residual, best_omega = omega, steady_value = x[0];
      }
      log.near_rel(tag + "transient frequency against g / (4 U)", best_omega, omega_tr, 0.02);
      log.note(tag + "report: eta at 200 U/g against the fitted steady value " +
               support::format(
                   std::abs(eta.back() - steady_value) / std::max(1e-30, std::abs(steady_value)),
                   4));
    }
    return log.finish();
  }

  // ======================= a turning ship =======================

  namespace {

    PathSpec circle(double U, double radius, double stop_at = kInfinity) {
      PathSpec spec;
      const double rate = U / radius;
      spec.speed = [U, stop_at](double t) { return t < stop_at ? U : 0.0; };
      spec.heading = [rate, stop_at](double t) { return rate * std::min(t, stop_at); };
      spec.heading_rate = [rate, stop_at](double t) { return t < stop_at ? rate : 0.0; };
      spec.t_begin = -1000.0;
      spec.t_end = 1000.0;
      return spec;
    }

  }  // namespace

  int turning() {
    CheckLog log("wake.kelvin.turning");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    const Wigley hull = Wigley::parabolic(100.0);
    const double U = speed_of(0.3, hull.L), k0 = k0_of(U), radius = 1000.0, L = hull.L;
    // The wedge follows the path.
    {
      Ship ship = wigley_ship(kW100, hull, circle(U, radius));
      CalmSea sea;
      FakeTimeline timeline({0.0, 1.0});
      const double t = 0.0, tan_cusp = std::tan(kCuspDeg * kPi / 180.0);
      std::vector<std::array<double, 2>> points;
      std::vector<std::pair<double, std::vector<double>>> sections;
      for (const double s : {2.0 * L, 4.0 * L, 6.0 * L}) {
        const double ts = t - s / U;
        const auto p = ship.path->position(ts);
        const double psi = ship.path->heading(ts), half = s * tan_cusp + L;
        std::vector<double> rho;
        for (double r = -half; r <= half; r += 2.0) {
          rho.push_back(r);
          points.push_back({p[0] - r * std::sin(psi), p[1] + r * std::cos(psi)});
        }
        sections.push_back({s, rho});
      }
      KelvinParams params;
      params.kelvin_k_max_rad_m = kPi / 8.0;
      params.kelvin_history_s = 200.0;
      WakeRun run;
      std::vector<KelvinFields> f;
      if (run.ready(log,
                    scenario,
                    params,
                    &sea,
                    {ship.mesh.get()},
                    &timeline,
                    bounding_region(points, 50.0),
                    static_cast<std::int64_t>(points.size()),
                    1) &&
          kelvin_at(log,
                    scenario,
                    *run.wake.environment,
                    points,
                    t,
                    kInfinity,
                    {0, 0},
                    f,
                    curf::kEnvElevation | curf::kEnvSlope)) {
        std::size_t at = 0;
        for (const auto& [s, rho] : sections) {
          double num = 0.0, den = 0.0;
          for (const double r : rho) {
            const KelvinFields& v = f[at++];
            const double e = v.eta * v.eta + (v.sx * v.sx + v.sy * v.sy) / (k0 * k0);
            num += r * e;
            den += e;
          }
          const double centroid = num / den, deviation = radius * (1.0 - std::cos(s / radius));
          const std::string tag = "s = " + support::format(s / L, 2) + " L: ";
          if (s > 2.5 * L)
            log.at_most(tag + "|energy centroid offset from the path| / (tangent-line offset)",
                        std::abs(centroid) / deviation,
                        0.5);
          else
            log.note(tag + "report: centroid " + support::format(centroid, 4) +
                     " m, tangent offset " + support::format(deviation, 4) + " m");
        }
      }
    }
    // Free-wave energy after an abrupt stop is conserved.
    {
      Ship ship = wigley_ship(kW100, hull, circle(U, radius, 0.0));
      CalmSea sea;
      FakeTimeline timeline({20.0, 80.0});
      const std::size_t n = 2048;
      const double h = 4.0, cx = -500.0, cy = 500.0;
      std::vector<std::array<double, 2>> grid;
      grid.reserve(n * n);
      for (std::size_t r = 0; r < n; ++r)
        for (std::size_t c = 0; c < n; ++c)
          grid.push_back({cx + (static_cast<double>(c) - 0.5 * n) * h,
                          cy + (static_cast<double>(r) - 0.5 * n) * h});
      KelvinParams params;
      params.kelvin_k_max_rad_m = kPi / 8.0;
      params.kelvin_history_s = 200.0;  // emission over [-180, 0] s: every source of the turn
      WakeRun run;
      if (!run.ready(log,
                     scenario,
                     params,
                     &sea,
                     {ship.mesh.get()},
                     &timeline,
                     bounding_region(grid, 0.0),
                     static_cast<std::int64_t>(grid.size()),
                     1))
        return log.finish();
      std::vector<double> energy, potential;
      for (const double t : {20.0, 80.0}) {
        std::vector<KelvinFields> f;
        if (!kelvin_at(log,
                       scenario,
                       *run.wake.environment,
                       grid,
                       t,
                       kInfinity,
                       {0, 0},
                       f,
                       curf::kEnvElevation | curf::kEnvOrbitalVelocity))
          return log.finish();
        std::vector<cplx> eta(n * n), w(n * n);
        for (std::size_t i = 0; i < n * n; ++i) eta[i] = f[i].eta, w[i] = f[i].w;
        fft2(eta, n);
        fft2(w, n);
        double pe = 0.0, ke = 0.0;
        const double dk = 2.0 * kPi / (n * h);
        for (std::size_t r = 0; r < n; ++r)
          for (std::size_t c = 0; c < n; ++c) {
            const double kx =
                dk * (c < n / 2 ? static_cast<double>(c) : static_cast<double>(c) - n);
            const double ky =
                dk * (r < n / 2 ? static_cast<double>(r) : static_cast<double>(r) - n);
            const double kappa = std::hypot(kx, ky);
            pe += 0.5 * kRho * kG * std::norm(eta[r * n + c]);
            if (kappa > 0.0) ke += 0.5 * kRho * std::norm(w[r * n + c]) / kappa;
          }
        energy.push_back(pe + ke);
        potential.push_back(pe / (pe + ke));
      }
      log.near_rel("free-wave energy at 80 s against 20 s after the stop",
                   energy[1],
                   energy[0],
                   kTimeDependentTolerance);
      log.note("report: potential share " + support::format(potential[0], 4) + ", " +
               support::format(potential[1], 4));
    }
    return log.finish();
  }

  // ======================= the six fields against the FP64 reference =======================

  int fp64() {
    CheckLog log("wake.kelvin.fp64");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    const Wigley hull = Wigley::parabolic(100.0);
    const double U = speed_of(0.3, hull.L), k_cap = kPi / 8.0, history = 120.0, t_s = -history;
    Ship ship = wigley_ship(kW100, hull, straight_path(U, 0.0, {0.0, 0.0}));
    CalmSea sea;
    FakeTimeline timeline(kPulses);
    const std::vector<Cut> cuts = kelvin_cuts(hull.L, 2.0);
    const auto points_at = [&](double t) { return cut_points(cuts, ship.path->position(t), 0.0); };
    std::vector<std::array<double, 2>> all;
    for (const double t : {0.5, 2.0, 3.5}) {
      const auto p = points_at(t);
      all.insert(all.end(), p.begin(), p.end());
    }
    KelvinParams params;
    params.kelvin_k_max_rad_m = k_cap;
    params.kelvin_history_s = history;
    WakeRun run;
    if (!run.ready(log,
                   scenario,
                   params,
                   &sea,
                   {ship.mesh.get()},
                   &timeline,
                   bounding_region(all, 60.0),
                   static_cast<std::int64_t>(all.size()) + 8,
                   4))
      return log.finish();
    const auto ship_at = [&](double t) {
      const auto p = ship.path->position(t);
      return std::vector<StraightShip>{{hull, U, 0.0, p[0], p[1], true}};
    };
    // Plain (k_max infinite: the cap) and band-limited (pi / 16) calls at t = 2 s.
    for (const double k_call : {kInfinity, kPi / 16.0}) {
      const double k_eff = std::min(k_call, k_cap);
      std::vector<KelvinFields> f;
      const auto points = points_at(2.0);
      if (!kelvin_at(log, scenario, *run.wake.environment, points, 2.0, k_call, {0, 0}, f))
        continue;
      compare(log,
              std::string(std::isfinite(k_call) ? "band-limited pi/16" : "plain") + ":",
              f,
              reference_at(ship_at(2.0), k_eff, 2.0 - t_s, 8192.0, points),
              kCutFieldTolerance);
    }
    // Multi-time: t = 0.5 s and 3.5 s in one call, a NaN table time and an index >= M.
    {
      SamplePlan plan;
      plan.table_s = {0.5, 3.5, std::numeric_limits<double>::quiet_NaN()};
      for (std::uint32_t m = 0; m < 2; ++m)
        for (const auto& p : points_at(plan.table_s[m]))
          plan.points.push_back(p), plan.index.push_back(m);
      plan.points.push_back(points_at(2.0)[10]), plan.index.push_back(2);
      plan.points.push_back(points_at(2.0)[11]), plan.index.push_back(7);
      std::vector<float> table;
      if (log.status_ok("multi-time sample",
                        sample_plan(log,
                                    *run.wake.environment,
                                    scenario.runtime,
                                    kKelvinMask,
                                    plan,
                                    kInfinity,
                                    table))) {
        const auto f = kelvin_of(table, kKelvinMask, {0, 0});
        const std::size_t per = points_at(0.5).size();
        for (std::uint32_t m = 0; m < 2; ++m) {
          const std::vector<KelvinFields> part(f.begin() + m * per, f.begin() + (m + 1) * per);
          compare(log,
                  "multi-time t " + support::format(plan.table_s[m], 3) + ":",
                  part,
                  reference_at(ship_at(plan.table_s[m]),
                               k_cap,
                               plan.table_s[m] - t_s,
                               8192.0,
                               points_at(plan.table_s[m])),
                  kCutFieldTolerance);
        }
        const int columns = mask_columns(kKelvinMask);
        bool all_nan = true;
        for (std::size_t r = 2 * per; r < 2 * per + 2; ++r)
          for (int c = 0; c < columns; ++c) all_nan = all_nan && std::isnan(table[r * columns + c]);
        log.is_true("contract rows (NaN time, index >= M) are NaN in every column", all_nan);
      }
    }
    // grid() of elevation, slope and Jacobian (grid includes the wake).
    {
      const auto origin = ship.path->position(2.0);
      curf::GridSpec spec{{origin[0] - 250.0, origin[1] - 60.0}, {4.0, 4.0}, 64, 32};
      std::vector<std::array<double, 2>> nodes;
      for (int r = 0; r < spec.ny; ++r)
        for (int c = 0; c < spec.nx; ++c)
          nodes.push_back({spec.origin[0] + c * 4.0, spec.origin[1] + r * 4.0});
      const auto expected = reference_at(ship_at(2.0), k_cap, 2.0 - t_s, 8192.0, nodes);
      for (const auto& [field, components] :
           std::vector<std::pair<curf::EnvField, int>>{{curf::kEnvElevation, 1},
                                                       {curf::kEnvSlope, 2},
                                                       {curf::kEnvJacobian, 1}}) {
        support::EnvironmentField env{field, "grid", components, {}};
        std::vector<float> host;
        if (!support::model_grid(log,
                                 *run.wake.environment,
                                 scenario.runtime,
                                 env,
                                 spec,
                                 curf::Epoch{kCollectionEpochNs},
                                 2.0,
                                 host))
          continue;
        for (int k = 0; k < components; ++k) {
          std::vector<double> m, e;
          for (std::size_t i = 0; i < nodes.size(); ++i) {
            m.push_back(host[i * components + k] - (field == curf::kEnvJacobian ? 1.0 : 0.0));
            const KelvinFields& x = expected[i];
            e.push_back(field == curf::kEnvElevation ? x.eta
                        : field == curf::kEnvSlope   ? (k == 0 ? x.sx : x.sy)
                                                     : x.dxx);
          }
          log.at_most("grid field " + std::to_string(static_cast<int>(field)) + " component " +
                          std::to_string(k) + " against the reference, relative L2",
                      relative_l2(m, e),
                      kCutFieldTolerance);
        }
      }
    }
    // Outside the reserved region union the Kelvin contribution is zero.
    {
      const auto origin = ship.path->position(2.0);
      std::vector<KelvinFields> f;
      if (kelvin_at(log,
                    scenario,
                    *run.wake.environment,
                    {{origin[0] - 20000.0, origin[1]}},
                    2.0,
                    kInfinity,
                    {0, 0},
                    f))
        log.is_true("a point outside the region union carries no Kelvin field",
                    f[0].eta == 0.0 && f[0].sx == 0.0 && f[0].w == 0.0 && f[0].dxx == 0.0);
    }
    return log.finish();
  }

  // ======================= linear superposition of two ships =======================

  int superposition() {
    CheckLog log("wake.kelvin.superposition");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    TwoShips ships;
    CalmSea sea;
    FakeTimeline timeline(kPulses);
    const auto points = crossing_grid();
    const double t = 2.0, history = 60.0;
    KelvinParams params;
    params.kelvin_k_max_rad_m = kPi / 8.0;
    params.kelvin_history_s = history;
    const Region region = bounding_region(points, 50.0);
    const auto run_of =
        [&](WakeRun& run, const std::vector<Ship*>& list, std::vector<KelvinFields>& f) {
          return run.ready(log,
                           scenario,
                           params,
                           &sea,
                           models(list),
                           &timeline,
                           region,
                           static_cast<std::int64_t>(points.size()),
                           1) &&
                 kelvin_at(log, scenario, *run.wake.environment, points, t, kInfinity, {0, 0}, f);
        };
    WakeRun both, first, second;
    std::vector<KelvinFields> fb, f1, f2;
    if (!run_of(both, {&ships.a, &ships.b}, fb)) return log.finish();
    compare(log,
            "two ships against the FP64 sum:",
            fb,
            reference_at(ships.reference(t), kPi / 8.0, t + history, 8192.0, points),
            kCutFieldTolerance);
    if (run_of(first, {&ships.a}, f1) && run_of(second, {&ships.b}, f2)) {
      std::vector<KelvinFields> sum(f1.size());
      for (std::size_t i = 0; i < sum.size(); ++i) {
        sum[i] = f1[i];
        sum[i].eta += f2[i].eta, sum[i].sx += f2[i].sx, sum[i].sy += f2[i].sy;
        sum[i].u += f2[i].u, sum[i].v += f2[i].v, sum[i].w += f2[i].w;
        sum[i].dx += f2[i].dx, sum[i].dy += f2[i].dy, sum[i].div += f2[i].div;
        // J = det(I + sum of the ships' dD/dx) is not the product of each
        // ship's J; it is checked against the FP64 two-ship reference above, and left out here.
        sum[i].dxx = fb[i].dxx;
      }
      compare(log,
              "two ships against the sum of each alone (GPU; J excluded):",
              fb,
              sum,
              0.5 * kCutFieldTolerance);
    }
    return log.finish();
  }

  // ======================= current advection =======================

  int current() {
    CheckLog log("wake.kelvin.current");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    const Wigley hull = Wigley::parabolic(100.0);
    const double U = speed_of(0.3, hull.L), t = 2.0, history = 120.0;
    const std::array<double, 2> c{-0.5, 1.0};
    Ship ship = wigley_ship(kW100, hull, straight_path(U, 0.0, {0.0, 0.0}, c));
    CalmSea sea(c);
    FakeTimeline timeline(kPulses);
    const auto origin = ship.path->position(t);
    const auto points = cut_points(kelvin_cuts(hull.L, 2.0), origin, 0.0);
    KelvinParams params;
    params.kelvin_k_max_rad_m = kPi / 8.0;
    params.kelvin_history_s = history;
    WakeRun run;
    std::vector<KelvinFields> f;
    if (!run.ready(log,
                   scenario,
                   params,
                   &sea,
                   {ship.mesh.get()},
                   &timeline,
                   bounding_region(points, 60.0),
                   static_cast<std::int64_t>(points.size()),
                   1) ||
        !kelvin_at(log, scenario, *run.wake.environment, points, t, kInfinity, c, f))
      return log.finish();
    compare(log,
            "current (-0.5, 1.0) m/s:",
            f,
            reference_at({{hull, U, 0.0, origin[0], origin[1], true}},
                         kPi / 8.0,
                         t + history,
                         8192.0,
                         points),
            kCutFieldTolerance);
    const auto g = ship.path->ground_velocity(t);
    const auto wrong = reference_at(
        {{hull, std::hypot(g[0], g[1]), std::atan2(g[1], g[0]), origin[0], origin[1], true}},
        kPi / 8.0,
        t + history,
        8192.0,
        points);
    std::vector<double> m, e;
    for (std::size_t i = 0; i < f.size(); ++i) m.push_back(f[i].eta), e.push_back(wrong[i].eta);
    log.note(
        "report (negative control): against a wake along the ground track at the ground speed, eta "
        "L2 " +
        support::format(relative_l2(m, e), 4));
    std::vector<Json> keep;
    if (const Json* record = vessel_of(log, run, kW100, keep)) {
      const Json* cm = record->get("current_mps");
      log.is_true("kelvin_vessel current_mps is the base sea's ISeaCurrent",
                  cm != nullptr && cm->items.size() == 2 && cm->items[0].number == c[0] &&
                      cm->items[1].number == c[1]);
      log.near_rel("kelvin_vessel speed_mps is the speed through water",
                   record->num("speed_mps"),
                   U,
                   1e-9);
    }
    return log.finish();
  }

  // ======================= frozen evaluation =======================

  int frozen() {
    CheckLog log("wake.kelvin.frozen");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    const Wigley hull = Wigley::parabolic(100.0);
    const double U = speed_of(0.3, hull.L), L = hull.L;
    // Straight track: frozen against per_pulse; the FP64 reference's own change.
    {
      Ship ship = wigley_ship(kW100, hull, straight_path(U, 0.0, {0.0, 0.0}));
      CalmSea sea;
      FakeTimeline timeline(kPulses);
      const double t_ref = run_center(kPulses), history = 240.0, t_s = -history;
      std::vector<Cut> cuts = kelvin_cuts(L, 4.0);
      cuts = {cuts[0], cuts[2]};
      const std::vector<double> times{0.0, 1.5, t_ref, 2.5, 4.0};
      std::vector<std::array<double, 2>> all;
      for (const double t : times) {
        const auto p = cut_points(cuts, ship.path->position(t), 0.0);
        all.insert(all.end(), p.begin(), p.end());
      }
      KelvinParams pp, fz;
      pp.kelvin_k_max_rad_m = fz.kelvin_k_max_rad_m = kPi / 8.0;
      pp.kelvin_history_s = fz.kelvin_history_s = history;
      fz.evaluation = "frozen";
      WakeRun per_pulse, frozen_run;
      const Region region = bounding_region(all, 60.0);
      if (!per_pulse.ready(log,
                           scenario,
                           pp,
                           &sea,
                           {ship.mesh.get()},
                           &timeline,
                           region,
                           static_cast<std::int64_t>(all.size()),
                           1) ||
          !frozen_run.ready(log,
                            scenario,
                            fz,
                            &sea,
                            {ship.mesh.get()},
                            &timeline,
                            region,
                            static_cast<std::int64_t>(all.size()),
                            1))
        return log.finish();
      const auto pref = ship.path->position(t_ref);
      const FourierReference at_ref({{hull, U, 0.0, pref[0], pref[1], true}},
                                    kPi / 8.0,
                                    t_ref - t_s,
                                    8192.0);
      const auto ref_ref = at_ref.evaluate(cut_points(cuts, pref, 0.0));
      for (const double t : times) {
        const auto points = cut_points(cuts, ship.path->position(t), 0.0);
        std::vector<KelvinFields> a, b;
        if (!kelvin_at(log,
                       scenario,
                       *per_pulse.wake.environment,
                       points,
                       t,
                       kInfinity,
                       {0, 0},
                       a,
                       curf::kEnvElevation | curf::kEnvSlope) ||
            !kelvin_at(log,
                       scenario,
                       *frozen_run.wake.environment,
                       points,
                       t,
                       kInfinity,
                       {0, 0},
                       b,
                       curf::kEnvElevation | curf::kEnvSlope))
          continue;
        std::vector<double> ma, mb;
        for (std::size_t i = 0; i < a.size(); ++i) ma.push_back(a[i].eta), mb.push_back(b[i].eta);
        const double e_F = relative_l2(mb, ma);
        if (t == t_ref) {
          compare(log,
                  "frozen at the default epoch (run center) against per_pulse there:",
                  b,
                  a,
                  1e-3,
                  3);
          continue;
        }
        const auto p = ship.path->position(t);
        const auto ref_t =
            FourierReference({{hull, U, 0.0, p[0], p[1], true}}, kPi / 8.0, t - t_s, 8192.0)
                .evaluate(points);
        std::vector<double> rt, rr;
        for (std::size_t i = 0; i < ref_t.size(); ++i)
          rt.push_back(ref_t[i].eta), rr.push_back(ref_ref[i].eta);
        const double delta = relative_l2(rr, rt);
        log.at_most("straight track, t - t_ref = " + support::format(t - t_ref, 3) +
                        " s: e_F(eta) within the reference's own change + 2e-3",
                    e_F,
                    delta + 2e-3);
      }
      std::vector<Json> keep;
      if (const Json* record = vessel_of(log, frozen_run, kW100, keep)) {
        log.near_abs("straight: turn_total_deg", record->num("turn_total_deg"), 0.0, 1e-9);
        log.near_abs("straight: turn_net_deg", record->num("turn_net_deg"), 0.0, 1e-9);
        log.near_abs("straight: speed_change", record->num("speed_change"), 0.0, 1e-9);
      }
    }
    // Serpentine: frozen moves the epoch's field rigidly with the base pose; the turn and speed
    // records.
    {
      Ship ship = wigley_ship(kW100, hull, serpentine(U));
      CalmSea sea;
      const std::vector<double> pulses{0.0, 5.0, 10.0};
      FakeTimeline timeline(pulses);
      const double t_e = 5.0;
      std::vector<std::array<double, 2>> body;
      for (int r = 0; r < 10; ++r)
        for (int c = 0; c < 20; ++c)
          body.push_back({-3.0 * L + 3.5 * L * c / 19.0, -1.5 * L + 3.0 * L * r / 9.0});
      const auto scene_at = [&](double t) {
        std::vector<std::array<double, 2>> out;
        for (const auto& b : body)
          out.push_back(to_scene(ship.path->position(t), ship.path->heading(t), b[0], b[1]));
        return out;
      };
      std::vector<std::array<double, 2>> all;
      for (const double t : {0.0, t_e, 10.0}) {
        const auto p = scene_at(t);
        all.insert(all.end(), p.begin(), p.end());
      }
      KelvinParams pp, fz;
      pp.kelvin_k_max_rad_m = fz.kelvin_k_max_rad_m = kPi / 8.0;
      pp.kelvin_history_s = fz.kelvin_history_s = 120.0;
      fz.evaluation = "frozen";
      fz.frozen_epoch_gps_ns = kCollectionEpochNs + 5000000000LL;
      WakeRun per_pulse, frozen_run;
      const Region region = bounding_region(all, 60.0);
      std::vector<KelvinFields> at_epoch;
      if (!per_pulse.ready(log,
                           scenario,
                           pp,
                           &sea,
                           {ship.mesh.get()},
                           &timeline,
                           region,
                           static_cast<std::int64_t>(all.size()),
                           1) ||
          !frozen_run.ready(log,
                            scenario,
                            fz,
                            &sea,
                            {ship.mesh.get()},
                            &timeline,
                            region,
                            static_cast<std::int64_t>(all.size()),
                            1) ||
          !kelvin_at(log,
                     scenario,
                     *per_pulse.wake.environment,
                     scene_at(t_e),
                     t_e,
                     kInfinity,
                     {0, 0},
                     at_epoch))
        return log.finish();
      for (const double t : {0.0, 10.0}) {
        std::vector<KelvinFields> f;
        if (!kelvin_at(log,
                       scenario,
                       *frozen_run.wake.environment,
                       scene_at(t),
                       t,
                       kInfinity,
                       {0, 0},
                       f))
          continue;
        const double d = ship.path->heading(t) - ship.path->heading(t_e), cd = std::cos(d),
                     sd = std::sin(d);
        std::vector<KelvinFields> expected = at_epoch;
        for (KelvinFields& x : expected) {
          const auto rot = [&](double& a, double& b) {
            const double ra = cd * a - sd * b, rb = sd * a + cd * b;
            a = ra, b = rb;
          };
          rot(x.sx, x.sy);
          rot(x.u, x.v);
          rot(x.dx, x.dy);
        }
        compare(log,
                "serpentine, frozen at t " + support::format(t, 3) +
                    " s against the epoch's per_pulse field moved rigidly:",
                f,
                expected,
                1e-3);
      }
      std::vector<Json> keep;
      if (const Json* record = vessel_of(log, frozen_run, kW100, keep)) {
        const double first = run_first(pulses), last = run_last(pulses);
        const double net =
            std::abs(ship.path->heading(last) - ship.path->heading(first)) * 180.0 / kPi;
        log.near_abs("serpentine: turn_total_deg (monotone over the run)",
                     record->num("turn_total_deg"),
                     net,
                     0.01);
        log.near_abs("serpentine: turn_net_deg", record->num("turn_net_deg"), net, 0.01);
        log.near_abs("serpentine: speed_change", record->num("speed_change"), 0.0, 1e-6);
      }
    }
    return log.finish();
  }

}  // namespace wake_kelvin_checks
