// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// wake.kelvin checks of the Kelvin history (docs/explanation/simulation/physics/wake.md): the
// history horizon on a turning ship, a stopped ship and a Wigley hull, and the history coverage of
// the Kelvin reach.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include "kelvin_checks.hpp"

namespace wake_kelvin_checks {

  // ======================= the Kelvin history horizon =======================

  namespace {

    struct HorizonCase {
      std::string name;
      std::function<bool(CheckLog&, Ship&)> make;
      std::vector<double> pulses;
      double k_cap;
      std::function<Region(const Ship&)> region;
      double spacing;
    };

    int horizon_case(CheckLog& log, const HorizonCase& c) {
      Scenario scenario;
      if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
      Ship ship;
      if (!c.make(log, ship)) return log.finish();
      CalmSea sea;
      FakeTimeline timeline(c.pulses);
      const Region region = c.region(ship);
      std::vector<std::array<double, 2>> grid;
      for (double y = region.min_y; y <= region.max_y; y += c.spacing)
        for (double x = region.min_x; x <= region.max_x; x += c.spacing) grid.push_back({x, y});
      const std::vector<double> times{run_first(c.pulses),
                                      run_center(c.pulses),
                                      run_last(c.pulses)};
      KelvinParams params;
      params.kelvin_k_max_rad_m = c.k_cap;
      WakeRun rule;
      if (!rule.ready(log,
                      scenario,
                      params,
                      &sea,
                      {ship.mesh.get()},
                      &timeline,
                      region,
                      static_cast<std::int64_t>(grid.size()),
                      1))
        return log.finish();
      const auto records = diagnostics_records(rule.log_text, "reserve_samples");
      if (!log.is_true("reserve_samples record", !records.empty())) return log.finish();
      const Json& record = records.back();
      const double T_K = record.num("kelvin_reach_s"), T_H = record.num("kelvin_horizon_s");
      log.note(c.name + ": T_K " + support::format(T_K, 6) + " s, T_H " + support::format(T_H, 6) +
               " s");
      log.is_true(
          "T_H is T_K times a power of two",
          T_H >= T_K && std::abs(std::log2(T_H / T_K) - std::round(std::log2(T_H / T_K))) < 1e-9);
      log.is_true("not capped (no max_age_s)",
                  record.get("kelvin_horizon_capped") != nullptr &&
                      !record.get("kelvin_horizon_capped")->boolean);
      const double f = record.num("kelvin_tail_fraction"), rms = record.num("kelvin_tail_rms_m");
      log.is_true("the rule's own stop: doubling increment <= 0.5 % or <= 1 mm rms",
                  f <= 0.005 || rms <= 1e-3);
      log.near_rel("max_age_s in use is T_H (Kelvin only)", record.num("max_age_s"), T_H, 1e-12);
      KelvinParams longer = params;
      longer.kelvin_history_s = 4.0 * T_H;
      WakeRun reference;
      if (!reference.ready(log,
                           scenario,
                           longer,
                           &sea,
                           {ship.mesh.get()},
                           &timeline,
                           region,
                           static_cast<std::int64_t>(grid.size()),
                           1))
        return log.finish();
      for (const double t : times) {
        std::vector<KelvinFields> short_history, long_history;
        if (!kelvin_at(log,
                       scenario,
                       *rule.wake.environment,
                       grid,
                       t,
                       kInfinity,
                       {0, 0},
                       short_history,
                       curf::kEnvElevation) ||
            !kelvin_at(log,
                       scenario,
                       *reference.wake.environment,
                       grid,
                       t,
                       kInfinity,
                       {0, 0},
                       long_history,
                       curf::kEnvElevation))
          continue;
        double tail = 0.0, total = 0.0;
        for (std::size_t i = 0; i < grid.size(); ++i) {
          const double d = long_history[i].eta - short_history[i].eta;
          tail += d * d;
          total += long_history[i].eta * long_history[i].eta;
        }
        log.at_most(c.name + " t " + support::format(t, 6) +
                        " s: truncated-tail energy / region energy (4 T_H proxy)",
                    tail / total,
                    0.01);
      }
      return log.finish();
    }

  }  // namespace

  int horizon_turning() {
    CheckLog log("wake.kelvin.horizon_turning");
    HorizonCase c{"turning tug 5 m/s, +-20 deg, 120 s",
                  [](CheckLog& l, Ship& s) { return obj_ship(l, kTug, "tug", serpentine(5.0), s); },
                  {0.0, 0.55, 1.1},
                  kPi / 2.0,
                  [](const Ship& s) {
                    const auto p = s.path->position(0.55);
                    return Region{p[0] - 250.0, p[1] - 250.0, p[0] + 250.0, p[1] + 250.0};
                  },
                  1.0};
    return horizon_case(log, c);
  }

  namespace {

    PathSpec stopping(double U0, double t_slow, double t_stop) {
      PathSpec spec;
      spec.speed = [=](double t) {
        return t < t_slow ? U0 : t < t_stop ? U0 * (t_stop - t) / (t_stop - t_slow) : 0.0;
      };
      spec.t_anchor = t_stop;
      spec.t_begin = -8000.0;
      spec.t_end = 1000.0;
      return spec;
    }

  }  // namespace

  int horizon_stopped() {
    CheckLog log("wake.kelvin.horizon_stopped");
    const double L = kTugLength_m;
    HorizonCase c{"stopped tug (4 -> 0 m/s over 60 s, stopped 120 s before the run)",
                  [](CheckLog& l, Ship& s) {
                    return obj_ship(l, kTug, "tug", stopping(4.0, -180.0, -120.0), s);
                  },
                  {0.0, 15.0, 30.0},
                  0.4 * kPi,
                  [L](const Ship&) { return Region{-3.0 * L, -1.5 * L, 0.5 * L, 1.5 * L}; },
                  0.6};
    return horizon_case(log, c);
  }

  int horizon_wigley() {
    CheckLog log("wake.kelvin.horizon_wigley");
    const Wigley hull = Wigley::truncated(100.0, -25.0);
    HorizonCase c{"turning truncated Wigley 8.14 m/s, +-20 deg, 120 s",
                  [hull](CheckLog&, Ship& s) {
                    s = wigley_ship(kTransom, hull, serpentine(speed_of(0.3, 75.0)));
                    return true;
                  },
                  {0.0, 0.55, 1.1},
                  kPi / 8.0,
                  [](const Ship& s) {
                    const auto p = s.path->position(0.55);
                    return Region{p[0] - 600.0, p[1] - 600.0, p[0] + 600.0, p[1] + 600.0};
                  },
                  4.0};
    const int code = horizon_case(log, c);
    // max_age_s caps the horizon: flagged and warned.
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    Ship ship = wigley_ship(kTransom, hull, serpentine(speed_of(0.3, 75.0)));
    CalmSea sea;
    FakeTimeline timeline(c.pulses);
    KelvinParams params;
    params.kelvin_k_max_rad_m = kPi / 8.0;
    params.max_age_s = 30.0;
    WakeRun run;
    if (run.ready(log,
                  scenario,
                  params,
                  &sea,
                  {ship.mesh.get()},
                  &timeline,
                  c.region(ship),
                  1024,
                  1)) {
      const auto records = diagnostics_records(run.log_text, "reserve_samples");
      if (log.is_true("capped run: reserve_samples record", !records.empty())) {
        const Json* capped = records.back().get("kelvin_horizon_capped");
        log.is_true("capped run: kelvin_horizon_capped true", capped != nullptr && capped->boolean);
        log.near_rel("capped run: max_age_s is the cap",
                     records.back().num("max_age_s"),
                     30.0,
                     1e-15);
      }
      log.is_true(
          "capped run: warning 'kelvin history capped' with the mesh id",
          contains(run.log_text, "kelvin history capped") && contains(run.log_text, "mesh id 104"));
    }
    (void)code;
    return log.finish();
  }

  // ======================= history coverage of the Kelvin reach =======================

  namespace {

    // T_K, scanned on the host: the earliest track time tau that fails
    // d(tau) > U(tau)/2 (t_last - tau), d the distance from the stern point (body x_aft, y 0) at
    // tau to the region box (no current: water frame = scene); T_K = t_first - that tau (0 if
    // none).
    double reach_time(const PathKinematics& path,
                      double x_aft,
                      const Region& box,
                      double t_first,
                      double t_last,
                      double t_oldest) {
      double earliest = kInfinity;
      for (double tau = t_first; tau >= t_oldest; tau -= 0.01) {
        const auto p = path.position(tau);
        const double psi = path.heading(tau);
        const double sx = p[0] + x_aft * std::cos(psi), sy = p[1] + x_aft * std::sin(psi);
        const double dx = std::max({box.min_x - sx, 0.0, sx - box.max_x});
        const double dy = std::max({box.min_y - sy, 0.0, sy - box.max_y});
        if (std::hypot(dx, dy) <= 0.5 * path.speed(tau) * (t_last - tau)) earliest = tau;
      }
      return std::isfinite(earliest) ? std::max(0.0, t_first - earliest) : 0.0;
    }

  }  // namespace

  int coverage() {
    CheckLog log("wake.kelvin.coverage");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    const Wigley hull = Wigley::parabolic(100.0);
    const double U = speed_of(0.3, hull.L);
    const double t_first = run_first(kPulses), t_last = run_last(kPulses);
    KelvinParams params;  // Kelvin on, no max_age_s, no kelvin_history_s: the measured horizon
    params.kelvin_k_max_rad_m = kPi / 8.0;
    // The reach needs about 206 s of history; the track starts 100 s before t_first.
    {
      const Region box{-1000.0, -300.0, 100.0, 300.0};
      PathSpec bounded = straight_path(U, 0.0, {0.0, 0.0});
      bounded.t_begin = t_first - 100.0;
      const PathKinematics unbounded(1, straight_path(U, 0.0, {0.0, 0.0}));
      const double expected =
          reach_time(unbounded, hull.x_aft, box, t_first, t_last, t_first - 4000.0);
      log.note("host T_K " + support::format(expected, 6) + " s");
      if (log.at_least("premise: the reach needs more than the track's 100 s", expected, 150.0)) {
        Ship ship = wigley_ship(kW100, hull, bounded);
        CalmSea sea;
        FakeTimeline timeline(kPulses);
        Wake wake;
        if (wake.create_yaml(log, scenario.plugins, kelvin_yaml(params, {ship.mesh.get()})) &&
            log.status_ok("bind",
                          wake.bind(scenario.plugins, &sea, {ship.mesh.get()}, &timeline)) &&
            log.status_ok("prepare (checks [t_first, t_last] only)",
                          wake.environment->prepare(scenario.context.run(scenario.runtime))) &&
            scenario.runtime.lease_workspace(log, *wake.environment)) {
          support::StderrCapture capture;
          capture.begin();
          const curf::Status status = wake.environment->reserve_samples(
              capacity_box(4096, 1, kBaseSeaBits, box.min_x, box.min_y, box.max_x, box.max_y),
              scenario.runtime.context());
          const std::string text = capture.end();
          std::cout << text;
          log.status_code("reserve_samples refused", status, curf::StatusCode::invalid_argument);
          log.is_true("message contains 'does not cover'",
                      contains(message_of(status), "does not cover"),
                      message_of(status));
          log.is_true("stderr names mesh id 101", contains(text, "mesh id 101"));
        }
      }
    }
    // A ship that crossed the region 20 min before the run and is now 11 km away.
    {
      // The track is sized from the host T_K: the measured horizon
      // doubles from T_K and its last doubling queries twice the accepted horizon, so the track
      // covers 8 T_K + 500 s (horizons up to 4 T_K) before t_first.
      const PathKinematics probe(1, straight_path(U, 0.0, {0.0, 0.0}));
      const auto crossed = probe.position(-1200.0);
      const Region box{crossed[0] - 500.0,
                       crossed[1] - 500.0,
                       crossed[0] + 500.0,
                       crossed[1] + 500.0};
      const double expected = reach_time(probe, hull.x_aft, box, t_first, t_last, t_first - 8000.0);
      PathSpec spec = straight_path(U, 0.0, {0.0, 0.0});
      spec.t_begin = t_first - (8.0 * expected + 500.0);
      Ship ship = wigley_ship(kW100, hull, spec);
      CalmSea sea;
      FakeTimeline timeline(kPulses);
      log.note("host T_K " + support::format(expected, 6) + " s");
      std::vector<std::array<double, 2>> grid;
      for (int r = 0; r < 20; ++r)
        for (int c = 0; c < 20; ++c)
          grid.push_back({box.min_x + 25.0 + 50.0 * c, box.min_y + 25.0 + 50.0 * r});
      WakeRun run;
      std::vector<KelvinFields> f;
      if (!run.ready(log, scenario, params, &sea, {ship.mesh.get()}, &timeline, box, 4096, 1) ||
          !kelvin_at(log,
                     scenario,
                     *run.wake.environment,
                     grid,
                     2.0,
                     kInfinity,
                     {0, 0},
                     f,
                     curf::kEnvElevation | curf::kEnvSlope))
        return log.finish();
      const auto records = diagnostics_records(run.log_text, "reserve_samples");
      if (log.is_true("reserve_samples record", !records.empty())) {
        const Json& record = records.back();
        log.at_least("kelvin_reach_s covers the crossing (host T_K - 1 s)",
                     record.num("kelvin_reach_s"),
                     expected - 1.0);
        log.at_most("kelvin_reach_s not beyond 1.05 host T_K + 1 s",
                    record.num("kelvin_reach_s"),
                    1.05 * expected + 1.0);
        log.at_least("kelvin_horizon_s >= kelvin_reach_s",
                     record.num("kelvin_horizon_s"),
                     record.num("kelvin_reach_s"));
        const Json* span = record.get("history_span_s");
        log.is_true("history_span_s starts at or before t_first - T_K",
                    span != nullptr && span->items.size() == 2 &&
                        span->items[0].number <= t_first - expected + 1.0);
      }
      const auto origin = ship.path->position(2.0);
      double r_max = 0.0;
      for (const auto& g : grid)
        r_max = std::max(r_max, std::hypot(g[0] - origin[0], g[1] - origin[1]));
      const FarField far(hull, U, kPi / 8.0, r_max + hull.L);
      double gpu = 0.0, ref = 0.0;
      for (std::size_t i = 0; i < grid.size(); ++i) {
        gpu += f[i].eta * f[i].eta;
        const double e = far.at(grid[i][0] - origin[0], grid[i][1] - origin[1])[0];
        ref += e * e;
      }
      log.at_least(
          "the old wake is in the region: rms eta over the steady far field's (not dropped)",
          std::sqrt(gpu / ref),
          0.25);
    }
    return log.finish();
  }

}  // namespace wake_kelvin_checks
