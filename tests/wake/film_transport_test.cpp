// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// wake.film checks of transport and superposition (docs/explanation/simulation/physics/wake.md):
// - conservation: film and bubble totals under advection, diffusion and decay to 1e-4, a
//   stopped ship emits nothing;
// - curved_track: the curved-track rule on a track whose 5 sigma exceeds its radius;
// - combine: several ships and the EOS cap;
// - frozen: frozen evaluation exact on a straight track.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "film_checks.hpp"

namespace wake_film_checks {

  // ---- Conservation ----

  namespace {

    // Sum of field * h^2 over a lattice of spacing h covering [x0, x1] x [y0, y1] at time t.
    bool box_total(CheckLog& log,
                   const curf::IEnvironmentModel& model,
                   support::ModelRuntime& runtime,
                   std::uint32_t mask,
                   int column,
                   bool film,
                   double x0,
                   double y0,
                   double x1,
                   double y1,
                   double h,
                   double t,
                   double& total) {
      ScenePoints points;
      points.anchor_x = x0;
      points.anchor_y = y0;
      const int nx = static_cast<int>(std::ceil((x1 - x0) / h)) + 1;
      const int ny = static_cast<int>(std::ceil((y1 - y0) / h)) + 1;
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
          points.offsets.push_back({static_cast<float>(i * h), static_cast<float>(j * h)});
      std::vector<float> out;
      if (!sample_at(log, model, runtime, mask, points, t, out)) return false;
      const int columns = wake_test::mask_columns(mask);
      support::CompensatedSum sum;
      for (std::size_t i = 0; i < points.size(); ++i) {
        const double value = static_cast<double>(
            out[i * static_cast<std::size_t>(columns) + static_cast<std::size_t>(column)]);
        sum.add(film ? gamma_from_modulus(value) : value);
      }
      total = sum.value() * h * h;
      log.note("box " + support::format(x1 - x0, 6) + " x " + support::format(y1 - y0, 6) +
               " m at " + support::format(h, 3) + " m: " + std::to_string(points.size()) +
               " points");
      return true;
    }

    // The box of every emitting element center at time t, padded.
    std::array<double, 4> element_box(const Ship& ship,
                                      Current current,
                                      double t,
                                      double history,
                                      double pad) {
      std::array<double, 4> box{std::numeric_limits<double>::infinity(),
                                std::numeric_limits<double>::infinity(),
                                -std::numeric_limits<double>::infinity(),
                                -std::numeric_limits<double>::infinity()};
      for (double age = 0.0; age <= history; age += 0.25) {
        if (!(water_speed(ship.state(t - age), current) > 0.0)) continue;
        const std::array<double, 2> c = ship.center(t - age, t, current);
        box[0] = std::min(box[0], c[0]);
        box[1] = std::min(box[1], c[1]);
        box[2] = std::max(box[2], c[0]);
        box[3] = std::max(box[3], c[1]);
      }
      return {box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad};
    }

  }  // namespace

  int conservation() {
    CheckLog log("wake.film.conservation");
    FilmFixture fixture;
    if (!fixture.start(log, plugin_ocean, plugin_wake)) return log.finish();
    BaseSea* sea = fixture.sea(log, {kCurrent, 8.0});
    if (sea == nullptr) return log.finish();
    const ReferenceVessel& h = hobart8();
    const double speed = 8.0, history = 200.0, t_stop = 60.0;
    const Width width{10.0, 0.5, 0.005};
    const double spacing = width.sigma0_m / 4.0;  // sigma_min / 4
    const double pad = 6.6 * width(history);      // 1 - 1e-9 of every element's mass
    const std::vector<double> pulses{100.0, 120.0, 140.0};
    struct Case {
      const char* name;
      bool serpentine, exchange;
    };
    for (const Case item : {Case{"serpentine with current", true, false},
                            Case{"serpentine with current, exchange on", true, true},
                            Case{"stop at 60 s with current", false, false}}) {
      Ship ship(kHull,
                h.length_m,
                h.beam_m,
                h.draft_m,
                item.serpentine ? serpentine_track(speed, 20.0 * kPi / 180.0, 120.0, kCurrent)
                                : stopping_track(speed, 0.0, kCurrent, t_stop, t_stop, 0.0, 0.0));
      FakeTimeline timeline(pulses);
      const Contents contents{1e-5, item.exchange ? 0.02 * 5e-4 : 0.0, 100.0, 0.02, kTauB};
      FilmParams params;
      params.bubbles = item.exchange;
      params.max_age_s = history;
      params.fade_threshold_db = 0.0;
      params.diagnostics = true;
      VesselOverrides entry;
      entry.mesh_id = kHull;
      entry.initial_width_m = width.sigma0_m;
      entry.diffusivity_m2_s = width.diffusivity_m2_s;
      entry.entrainment_m_s = width.entrainment_m_s;
      entry.film_source_mol_m = contents.m_f0;
      entry.film_yield_mol_m2 = item.exchange ? 5e-4 : 0.0;
      entry.film_lifetime_s = contents.tau_f;
      entry.bubble_source_m = contents.m_b0;
      entry.bubble_lifetime_s = contents.tau_b;
      params.vessels = {entry};
      Wake wake;
      std::string text;
      Reserve reserve;
      reserve.max_points = kChunk;
      if (!ready_captured(log,
                          fixture,
                          wake,
                          *sea,
                          film_yaml(params),
                          {ship.mesh.get()},
                          &timeline,
                          text,
                          reserve))
        return log.finish();
      const std::optional<std::string> record = film_vessel_record(text, kHull);
      if (log.is_true(std::string(item.name) + ": film_vessel record written", record.has_value()))
        check_record(log, *record, "chart_fallback_fraction", 0.0, 0.0, item.name);
      for (const double t : {100.0, 140.0}) {
        const std::string what = std::string(item.name) + ", t = " + support::format(t, 4) + " s";
        // Emission per unit water-relative track length of the base track: U da from age
        // first to H; the stopped ship emits nothing after t_stop.
        const double first = item.serpentine ? 0.0 : t - t_stop;
        const auto integral = [&](const std::function<double(double)>& fn) {
          return speed *
                 support::integrate(fn, {first, 0.5 * (first + history), history}, 1e-14).value;
        };
        const double film_expected = integral([&](double a) { return contents.film(a); });
        const std::array<double, 4> box = element_box(ship, kCurrent, t, history, pad);
        double film_total = 0.0;
        const std::uint32_t mask = item.exchange ? (kFilm | kBubbles) : kFilm;
        if (!box_total(log,
                       *wake.environment,
                       fixture.runtime,
                       mask,
                       0,
                       true,
                       box[0],
                       box[1],
                       box[2],
                       box[3],
                       spacing,
                       t,
                       film_total))
          return log.finish();
        log.near_rel(what + ": film total over the box against the analytic content",
                     film_total,
                     film_expected,
                     1e-4);
        if (item.exchange) {
          const double bubble_expected = integral([&](double a) { return contents.bubbles(a); });
          double bubble_total = 0.0;
          if (!box_total(log,
                         *wake.environment,
                         fixture.runtime,
                         mask,
                         1,
                         false,
                         box[0],
                         box[1],
                         box[2],
                         box[3],
                         spacing,
                         t,
                         bubble_total))
            return log.finish();
          log.near_rel(what + ": bubble total over the box against the analytic content",
                       bubble_total,
                       bubble_expected,
                       1e-4);
        }
      }
    }
    return log.finish();
  }

  // ---- The curved-track rule ----

  int curved_track() {
    CheckLog log("wake.film.curved_track");
    FilmFixture fixture;
    if (!fixture.start(log, plugin_ocean, plugin_wake)) return log.finish();
    BaseSea* sea = fixture.sea(log, {});
    if (sea == nullptr) return log.finish();
    const double radius = 150.0, speed = 8.0, history = 300.0, length = 40.0;
    Ship ship(kHull, length, 8.0, 3.0, circle_track(radius, speed, 0.0, 0.0, {}));
    FakeTimeline timeline(kPulses);
    const Width width{10.0, 2.0, 0.0};
    const Contents contents{1e-5, 0.0, 300.0, 0.01, kTauB};
    FilmParams params;
    params.max_age_s = history;
    params.fade_threshold_db = 0.0;
    params.diagnostics = true;
    VesselOverrides entry;
    entry.mesh_id = kHull;
    entry.initial_width_m = width.sigma0_m;
    entry.diffusivity_m2_s = width.diffusivity_m2_s;
    entry.entrainment_m_s = 0.0;
    entry.film_source_mol_m = contents.m_f0;
    entry.film_yield_mol_m2 = 0.0;
    entry.film_lifetime_s = contents.tau_f;
    entry.bubble_source_m = contents.m_b0;
    params.vessels = {entry};
    Wake wake;
    std::string text;
    Reserve reserve;
    reserve.max_points = kChunk;
    if (!ready_captured(log,
                        fixture,
                        wake,
                        *sea,
                        film_yaml(params),
                        {ship.mesh.get()},
                        &timeline,
                        text,
                        reserve))
      return log.finish();
    const double stern_radius = std::hypot(radius, 0.5 * length);
    const double widest = width(history);
    log.note("stern-path radius " + support::format(stern_radius, 6) + " m, 5 sigma(H) " +
             support::format(5.0 * widest, 6) + " m");

    // The field against the emission-time integral (the definition), peak-relative bound.
    {
      const double half = stern_radius + 5.0 * widest;
      ScenePoints points;
      for (int j = 0; j <= 40; ++j)
        for (int i = 0; i <= 40; ++i)
          points.add(-half + 2.0 * half * i / 40.0, -half + 2.0 * half * j / 40.0);
      std::vector<float> out;
      if (!sample_at(log, *wake.environment, fixture.runtime, kFilm, points, kT, out))
        return log.finish();
      std::vector<double> numeric, reference;
      for (std::size_t i = 0; i < points.size(); ++i) {
        const std::array<double, 2> at = points.position(i);
        numeric.push_back(gamma_from_modulus(static_cast<double>(out[i])));
        reference.push_back(film_on_track(
            ship,
            {},
            at[0],
            at[1],
            kT,
            history,
            width,
            [&](double a) { return contents.film(a); },
            0.5,
            1e-20));
      }
      log.at_most("overlapping circle: peak-relative metric against the emission-time integral",
                  peak_relative_metric(numeric, reference, std::vector<char>(numeric.size(), 1)),
                  0.01);
    }
    // Conservation over the box (1e-4).
    {
      const double half = stern_radius + 6.6 * widest;
      double total = 0.0;
      if (!box_total(log,
                     *wake.environment,
                     fixture.runtime,
                     kFilm,
                     0,
                     true,
                     -half,
                     -half,
                     half,
                     half,
                     width.sigma0_m / 4.0,
                     kT,
                     total))
        return log.finish();
      const double expected =
          speed * contents.m_f0 * contents.tau_f * (1.0 - std::exp(-history / contents.tau_f));
      log.near_rel("overlapping circle: film total against the analytic content",
                   total,
                   expected,
                   1e-4);
    }
    // The share of the history evaluated by P (5 sigma(a) >= R) at the last pulse.
    {
      const double t_last = kPulses.back() + kReceiveSpan_s;
      const double onset = (std::pow(stern_radius / 5.0, 2) - width.sigma0_m * width.sigma0_m) /
                           (2.0 * width.diffusivity_m2_s);
      const double expected = (history - onset) / history;
      const std::optional<std::string> record = film_vessel_record(text, kHull);
      if (log.is_true("film_vessel record written", record.has_value())) {
        const std::optional<double> share = json_number(*record, "chart_fallback_fraction");
        if (log.is_true("chart_fallback_fraction is a number", share.has_value()))
          log.near_abs(
              "chart_fallback_fraction at the last pulse (t " + support::format(t_last, 9) + " s)",
              *share,
              expected,
              0.02);
      }
    }
    return log.finish();
  }

  // ---- Combining ships ----

  int combine() {
    CheckLog log("wake.film.combine");
    FilmFixture fixture;
    if (!fixture.start(log, plugin_ocean, plugin_wake)) return log.finish();
    BaseSea* sea = fixture.sea(log, {});
    if (sea == nullptr) return log.finish();
    const ReferenceVessel& h = hobart8();
    const double half = 0.5 * h.length_m;
    // A's stern crosses the origin at t = -7 s (age 20 s at kT), B's at t = 8 s (age 5 s).
    Ship first(1, h.length_m, h.beam_m, h.draft_m, straight_track(8.0, 0.0, {}, 56.0 + half, 0.0));
    Ship second(2,
                h.length_m,
                h.beam_m,
                h.draft_m,
                straight_track(8.0, 0.5 * kPi, {}, 0.0, half - 64.0));
    FakeTimeline timeline(kPulses);
    const auto overrides = [](std::int64_t mesh_id) {
      VesselOverrides entry;
      entry.mesh_id = mesh_id;
      entry.film_source_mol_m = 3e-4;
      entry.film_yield_mol_m2 = 0.0;
      entry.bubble_source_m = 21.6;
      entry.foam_lifetime_s = 60.0;
      return entry;
    };
    FilmParams params;
    params.bubbles = true;
    params.foam = true;
    params.max_age_s = 200.0;
    params.fade_threshold_db = 0.0;
    ScenePoints points;
    for (int j = 0; j <= 40; ++j)
      for (int i = 0; i <= 40; ++i) points.add(-60.0 + 3.0 * i, -60.0 + 3.0 * j);
    std::array<std::vector<float>, 3> out;  // A, B, A and B
    const std::array<std::vector<std::int64_t>, 3> members{{{1}, {2}, {1, 2}}};
    for (std::size_t m = 0; m < 3; ++m) {
      FilmParams p = params;
      std::vector<curf::IModel*> meshes;
      for (const std::int64_t id : members[m]) {
        p.vessels.push_back(overrides(id));
        meshes.push_back(id == 1 ? first.mesh.get() : second.mesh.get());
      }
      Wake wake;
      if (!fixture.ready(log, wake, *sea, film_yaml(p), meshes, &timeline) ||
          !sample_at(log, *wake.environment, fixture.runtime, kFilmBits, points, kT, out[m]))
        return log.finish();
    }
    double worst_x = 0.0, worst_beta = 0.0, worst_foam = 0.0;
    std::int64_t capped_film = 0, uncapped_film = 0, capped_beta = 0, both_foam = 0;
    for (std::size_t i = 0; i < points.size(); ++i) {
      const auto value = [&](std::size_t m, int column) {
        return static_cast<double>(out[m][3 * i + static_cast<std::size_t>(column)]);
      };
      const double x_sum = eos_fraction(value(0, 0)) + eos_fraction(value(1, 0));
      const double beta_sum = value(0, 1) + value(1, 1);
      const double foam_combined = 1.0 - (1.0 - value(0, 2)) * (1.0 - value(1, 2));
      worst_x =
          support::worst_of(worst_x, std::abs(eos_fraction(value(2, 0)) - std::min(x_sum, kXCap)));
      worst_beta =
          support::worst_of(worst_beta, std::abs(value(2, 1) - std::min(beta_sum, kBetaMax)));
      worst_foam = support::worst_of(worst_foam, std::abs(value(2, 2) - foam_combined));
      capped_film += x_sum > kXCap ? 1 : 0;
      uncapped_film += x_sum < 0.9 && x_sum > 1e-3 ? 1 : 0;
      capped_beta += beta_sum > kBetaMax ? 1 : 0;
      both_foam += value(0, 2) > 0.1 && value(1, 2) > 0.1 ? 1 : 0;
    }
    log.at_least("points with x_A + x_B > 0.99 (test design)",
                 static_cast<double>(capped_film),
                 10.0);
    log.at_least("points with 1e-3 < x_A + x_B < 0.9 (test design)",
                 static_cast<double>(uncapped_film),
                 10.0);
    log.at_least("points with beta_A + beta_B > 0.64 (test design)",
                 static_cast<double>(capped_beta),
                 10.0);
    log.at_least("points with both foams > 0.1 (test design)",
                 static_cast<double>(both_foam),
                 10.0);
    log.at_most("film: |x_AB - min(x_A + x_B, 0.99)| (Gamma adds; E through the EOS)",
                worst_x,
                1e-5);
    log.at_most("bubbles: |beta_AB - min(beta_A + beta_B, 0.64)|", worst_beta, 1e-6);
    log.at_most("foam: |f_AB - (1 - (1 - f_A)(1 - f_B))|", worst_foam, 1e-6);
    return log.finish();
  }

  // ---- Frozen evaluation ----

  int frozen() {
    CheckLog log("wake.film.frozen");
    FilmFixture fixture;
    if (!fixture.start(log, plugin_ocean, plugin_wake)) return log.finish();
    BaseSea* sea = fixture.sea(log, {kCurrent, 8.0});
    if (sea == nullptr) return log.finish();
    const ReferenceVessel& h = hobart8();
    const double speed = 8.0, history = 800.0;
    Ship ship(kHull,
              h.length_m,
              h.beam_m,
              h.draft_m,
              straight_track(speed, 0.0, kCurrent, 0.0, 0.0));
    FakeTimeline timeline(kPulses);
    const Width width = rule_width(h.length_m, h.beam_m, speed);
    const double m_b0 = 1e-3 * kSqrtTwoPi * width.sigma0_m;
    const Contents contents = rule_contents(h.length_m, h.beam_m, speed, m_b0);
    const double lifetime = rule_foam_lifetime(h.beam_m, speed),
                 sigma_f = rule_foam_width(h.beam_m);
    const std::vector<double> ages = log_ages(h.length_m / speed, 600.0, 30);
    const std::vector<ProfileField> fields{
        {"film", 0, [contents](double a) { return contents.film(a); }, ages},
        {"bubbles", 1, [contents](double a) { return contents.bubbles(a); }, ages}};
    const double t_first = kPulses.front(), t_last = kPulses.back() + kReceiveSpan_s;
    const double t_ref = 0.5 * (t_first + t_last);
    struct Variant {
      std::string label, yaml;
      std::vector<double> times;
    };
    const std::vector<Variant> variants{
        {"frozen at the run center", "evaluation: frozen\n", {t_ref - 2.5, t_ref, t_ref + 2.5}},
        {"frozen at collection + 11 s",
         "evaluation: frozen\nfrozen_epoch_gps_ns: " +
             std::to_string(kCollectionEpochNs + 11000000000LL) + "\n",
         {15.0}}};
    for (const Variant& variant : variants) {
      FilmParams params;
      params.bubbles = true;
      params.foam = true;
      params.max_age_s = history;
      params.fade_threshold_db = 0.0;
      params.evaluation = variant.yaml;
      VesselOverrides entry;
      entry.mesh_id = kHull;
      entry.bubble_source_m = m_b0;
      params.vessels = {entry};
      Wake wake;
      if (!fixture.ready(log, wake, *sea, film_yaml(params), {ship.mesh.get()}, &timeline))
        return log.finish();
      for (const double t : variant.times) {
        const std::string label = variant.label + ", t " + support::format(t, 9) + " s";
        slender_profiles(log,
                         label,
                         *wake.environment,
                         fixture.runtime,
                         ship,
                         speed,
                         0.0,
                         width,
                         fields,
                         history,
                         t);
        const std::array<double, 2> stern = ship.stern(t);
        ScenePoints points;
        points.anchor_x = stern[0];
        points.anchor_y = stern[1];
        for (const double xi : {-0.5, 0.0, 0.5, 1.0, 1.5, 2.0})
          for (const double n : {0.0, 0.5})
            points.add(stern[0] - xi * h.beam_m, stern[1] + n * h.beam_m);
        std::vector<float> out;
        if (!sample_at(log, *wake.environment, fixture.runtime, kFilmBits, points, t, out))
          return log.finish();
        std::int64_t bad = 0;
        for (std::size_t i = 0; i < points.size(); ++i) {
          const std::array<double, 2> at = points.position(i);
          const double xi = stern[0] - at[0], n = at[1] - stern[1];
          const double expected = xi >= 0.0
                                      ? std::exp(-xi / (speed * lifetime)) *
                                            std::exp(-n * n / (2.0 * sigma_f * sigma_f))
                                      : std::exp(-(xi * xi + n * n) / (2.0 * sigma_f * sigma_f));
          bad += foam_close(static_cast<double>(out[3 * i + 2]), expected) ? 0 : 1;
        }
        log.equal(label + ": foam points outside 1e-3 f + 1e-6 of the foam-lifetime rule", bad, 0);
      }
    }
    return log.finish();
  }

}  // namespace wake_film_checks
