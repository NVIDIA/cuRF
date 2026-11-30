// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// wake.film checks of the fade horizons and the foam (docs/explanation/simulation/physics/wake.md):
// - fade_horizon: T_D against the wake study's values and the film horizon;
// - foam: the foam-lifetime rule, foam length, the capped foam lifetime, a stopped ship and two
//   passes;
// - kelvin_horizon: Kelvin's history is the same with the film and bubbles on;
// - light_wind: with T_D = 0, bubbles and foam keep their own windows.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "film_checks.hpp"

namespace wake_film_checks {

  // ---- T_D and the film horizon ----

  int fade_horizon() {
    CheckLog log("wake.film.fade_horizon");
    FilmFixture fixture;
    if (!fixture.start(log, plugin_ocean, plugin_wake)) return log.finish();
    FakeTimeline timeline(kPulses);
    const std::array<std::size_t, 3> chosen{kHobart8, kTrawler4, kContainer8};
    const auto make_ships = [&]() {
      std::vector<std::unique_ptr<Ship>> ships;
      for (std::size_t i = 0; i < chosen.size(); ++i) {
        const ReferenceVessel& rc = kReferenceVessels[chosen[i]];
        ships.push_back(std::make_unique<Ship>(
            static_cast<std::int64_t>(i + 1),
            rc.length_m,
            rc.beam_m,
            rc.draft_m,
            straight_track(rc.speed_mps, 0.0, {}, 0.0, 20000.0 * static_cast<double>(i))));
      }
      return ships;
    };
    const auto run =
        [&](const std::string& label,
            std::size_t wind,
            const FilmParams& params,
            const std::function<void(const std::string&, std::size_t, const std::string&)>&
                per_vessel,
            std::string& text) {
          BaseSea* sea = fixture.sea(log, {Current{}, kFadeWinds[wind]});
          if (sea == nullptr) return false;
          std::vector<std::unique_ptr<Ship>> ships = make_ships();
          std::vector<curf::IModel*> meshes;
          for (const auto& ship : ships) meshes.push_back(ship->mesh.get());
          Wake wake;
          if (!ready_captured(log, fixture, wake, *sea, film_yaml(params), meshes, &timeline, text))
            return false;
          for (std::size_t i = 0; i < chosen.size(); ++i) {
            const std::string what = label + " " + kReferenceVessels[chosen[i]].name;
            const std::optional<std::string> record =
                film_vessel_record(text, static_cast<std::int64_t>(i + 1));
            if (log.is_true(what + ": film_vessel record written", record.has_value()))
              per_vessel(what, i, *record);
          }
          return true;
        };

    // T_D (no max_age_s) against the stored study values; the film horizon is T_D.
    for (std::size_t wind = 0; wind < kFadeWinds.size(); ++wind) {
      FilmParams params;
      params.diagnostics = true;
      const std::string label = "U10 " + support::format(kFadeWinds[wind], 3) + " m/s";
      std::string text;
      double longest = 0.0;
      const bool ran = run(
          label,
          wind,
          params,
          [&](const std::string& what, std::size_t i, const std::string& record) {
            const ReferenceVessel& rc = kReferenceVessels[chosen[i]];
            const std::optional<double> fade = json_number(record, "T_D_s");
            const std::optional<double> horizon = json_number(record, "film_max_age_s");
            if (log.is_true(what + ": T_D_s and film_max_age_s are numbers",
                            fade.has_value() && horizon.has_value())) {
              log.near_rel(what + ": T_D against the wake study", *fade, rc.t_d_s[wind], 0.01);
              log.same(what + ": film_max_age_s = T_D_s", *horizon, *fade);
              longest = std::max(longest, *horizon);
            }
            check_record(log, record, "peak_film_x", kX0, 2e-6, what);
            check_record(log, record, "u10_mps", kFadeWinds[wind], 1e-6, what);
            check_record(log, record, "chart_fallback_fraction", 0.0, 0.0, what);
          },
          text);
      if (!ran) return log.finish();
      const wake_test::ReserveRecord reserve = wake_test::last_reserve_record(text);
      if (log.is_true(label + ": reserve_samples record written", reserve.found))
        log.same(label + ": reserve max_age_s = the longest film horizon (Kelvin off)",
                 reserve.max_age_s,
                 longest);
    }
    // max_age_s caps the film horizon.
    {
      FilmParams params;
      params.diagnostics = true;
      params.max_age_s = 1000.0;
      std::string text;
      if (!run(
              "max_age_s 1000, U10 7 m/s",
              1,
              params,
              [&](const std::string& what, std::size_t i, const std::string& record) {
                check_record(log, record, "film_max_age_s", 1000.0, 0.0, what);
                check_record(log,
                             record,
                             "T_D_s",
                             kReferenceVessels[chosen[i]].t_d_s[1],
                             0.01,
                             what);
              },
              text))
        return log.finish();
      const wake_test::ReserveRecord reserve = wake_test::last_reserve_record(text);
      if (log.is_true("reserve_samples record written", reserve.found))
        log.same("reserve max_age_s = max_age_s", reserve.max_age_s, 1000.0);
    }
    // fade_threshold_db 0: T_D infinite (null), the horizon is max_age_s.
    {
      FilmParams params;
      params.diagnostics = true;
      params.max_age_s = 1000.0;
      params.fade_threshold_db = 0.0;
      std::string text;
      if (!run(
              "fade_threshold_db 0",
              1,
              params,
              [&](const std::string& what, std::size_t, const std::string& record) {
                log.is_true(what + ": T_D_s is null", json_null(record, "T_D_s"));
                check_record(log, record, "film_max_age_s", 1000.0, 0.0, what);
              },
              text))
        return log.finish();
    }
    return log.finish();
  }

  // ---- Stern foam ----

  int foam() {
    CheckLog log("wake.film.foam");
    FilmFixture fixture;
    if (!fixture.start(log, plugin_ocean, plugin_wake)) return log.finish();
    BaseSea* current_sea = fixture.sea(log, {kCurrent, 8.0});
    BaseSea* still_sea = fixture.sea(log, {});
    if (current_sea == nullptr || still_sea == nullptr) return log.finish();
    const ReferenceVessel& h = hobart8();
    FilmParams params;
    params.film = false;
    params.foam = true;
    params.max_age_s = 100.0;
    params.fade_threshold_db = 0.0;
    params.diagnostics = true;

    // Foam length and the capped foam lifetime: straight tracks at 8 and 1 m/s, with the
    // current.
    for (const double speed : {8.0, 1.0}) {
      const std::string label = speed == 8.0 ? "8 m/s" : "1 m/s";
      Ship ship(kHull,
                h.length_m,
                h.beam_m,
                h.draft_m,
                straight_track(speed, 0.0, kCurrent, 0.0, 0.0));
      FakeTimeline timeline(kPulses);
      // The oldest checked point is 6B = 111.6 m aft, 111.6 s old
      // at 1 m/s, so max_age_s 150 s keeps every checked point inside the foam's window.
      FilmParams straight = params;
      straight.max_age_s = 150.0;
      Wake wake;
      std::string text;
      if (!ready_captured(log,
                          fixture,
                          wake,
                          *current_sea,
                          film_yaml(straight),
                          {ship.mesh.get()},
                          &timeline,
                          text))
        return log.finish();
      const double lifetime = rule_foam_lifetime(h.beam_m, speed);
      const double sigma = rule_foam_width(h.beam_m);
      const std::optional<std::string> record = film_vessel_record(text, kHull);
      if (log.is_true(label + ": film_vessel record written", record.has_value())) {
        check_record(log, *record, "foam_lifetime_s", lifetime, 1e-9, label);
        check_record(log, *record, "foam_width_m", sigma, 1e-9, label);
      }
      const std::array<double, 2> stern = ship.stern(kT);
      ScenePoints points;
      points.anchor_x = stern[0];
      points.anchor_y = stern[1];
      std::vector<std::array<double, 2>> local;  // (xi aft of the stern, n)
      for (int k = 0; k <= 28; ++k) local.push_back({(k - 4) * 0.25 * h.beam_m, 0.0});
      for (const double q : q_values(17, 3.0)) local.push_back({h.beam_m, q * sigma});
      local.push_back({h.beam_m, 0.5 * h.beam_m});
      local.push_back({h.beam_m, -0.5 * h.beam_m});
      if (speed == 1.0)
        for (const double xi : {2.6, 5.2, 10.4, 20.8, 41.6}) local.push_back({xi, 0.0});
      for (const auto& p : local) points.add(stern[0] - p[0], stern[1] + p[1]);
      std::vector<float> out;
      if (!sample_at(log, *wake.environment, fixture.runtime, kFoam, points, kT, out))
        return log.finish();
      std::int64_t bad = 0;
      double worst = 0.0;
      for (std::size_t i = 0; i < points.size(); ++i) {
        const std::array<double, 2> at = points.position(i);
        const double xi = stern[0] - at[0], n = at[1] - stern[1];
        const double expected =
            xi >= 0.0 ? kFoamCoverage * std::exp(-xi / (speed * lifetime)) *
                            std::exp(-n * n / (2.0 * sigma * sigma))
                      : kFoamCoverage * std::exp(-(xi * xi + n * n) / (2.0 * sigma * sigma));
        const double measured = static_cast<double>(out[i]);
        if (!foam_close(measured, expected)) {
          if (bad < 5)
            log.note(label + " foam at xi " + support::format(xi, 6) + ", n " +
                     support::format(n, 6) + ": " + support::format(measured, 9) + " vs " +
                     support::format(expected, 9));
          ++bad;
        }
        worst = support::worst_of(worst, std::abs(measured - expected));
      }
      log.equal(label + ": points outside 1e-3 f + 1e-6 of the foam-lifetime rule", bad, 0);
      log.note(label + ": worst |f - f_ref| " + support::format(worst, 3));
      if (speed == 8.0) {
        // Points 12 (xi = 2B), 29 + 17 (n = +B/2), 29 + 8 (n = 0 at xi = B).
        const double at_two_beams = static_cast<double>(out[12]);
        log.near_abs("foam length: coverage 0.1 at two beams aft of the stern",
                     at_two_beams,
                     0.1,
                     1e-3 * 0.1 + kFoamFloor);
        const double ratio =
            0.5 * (static_cast<double>(out[29 + 17]) + static_cast<double>(out[29 + 18])) /
            static_cast<double>(out[29 + 8]);
        const double fwhm = kFwhmPerSigma * 0.5 * h.beam_m / std::sqrt(-2.0 * std::log(ratio));
        log.near_rel("cross-track FWHM = B", fwhm, h.beam_m, 0.01);
      } else {
        // Point 50 is 10.4 m aft at 1 m/s: one capped lifetime, coverage e^-1.
        log.near_abs("capped foam lifetime: coverage e^-1 one capped lifetime (10.4 s) aft",
                     static_cast<double>(out[50]),
                     std::exp(-1.0),
                     1e-3 * std::exp(-1.0) + kFoamFloor);
      }
    }

    // Foam lifetime: the trawler decelerates from 5 m/s to 0 over 60 s and has been stopped
    // 120 s.
    {
      const ReferenceVessel& rc = kReferenceVessels[kTrawler4];
      const double t_stop = kT - 120.0;
      Ship ship(kHull,
                rc.length_m,
                rc.beam_m,
                rc.draft_m,
                stopping_track(5.0, 0.0, {}, t_stop - 60.0, t_stop, 0.0, 0.0));
      FakeTimeline timeline(kPulses);
      FilmParams stopped = params;
      stopped.max_age_s = 400.0;
      Wake wake;
      if (!fixture.ready(log, wake, *still_sea, film_yaml(stopped), {ship.mesh.get()}, &timeline))
        return log.finish();
      const std::array<double, 2> at_stop = ship.stern(t_stop);
      const double sigma = rule_foam_width(rc.beam_m);
      ScenePoints points;
      points.anchor_x = at_stop[0];
      points.anchor_y = at_stop[1];
      points.add(at_stop[0], at_stop[1]);
      for (int j = 0; j <= 20; ++j)
        for (int i = 0; i <= 20; ++i)
          points.add(at_stop[0] + (i - 10) * 0.3 * sigma, at_stop[1] + (j - 10) * 0.3 * sigma);
      std::vector<float> out;
      if (!sample_at(log, *wake.environment, fixture.runtime, kFoam, points, kT, out))
        return log.finish();
      const double low = std::exp(-125.0 / kFoamLifetimeCap);
      const double high = std::exp(-120.0 / kFoamLifetimeCap) * (1.0 + 1e-3);
      double largest = 0.0;
      for (const float value : out)
        largest = support::worst_of(largest, static_cast<double>(value));
      log.within("foam lifetime: the largest coverage near a ship stopped 120 s",
                 largest,
                 low,
                 high);
      log.within("foam lifetime: the coverage at the stop point",
                 static_cast<double>(out[0]),
                 low,
                 high);
    }

    // Two passes of one ship (a hairpin): the maximum over the passes' nearest points.
    {
      const double speed = 4.0, radius = 6.0, t = 20.0;
      Ship ship(kHull, 4.0, 2.0, 1.0, hairpin_track(speed, radius));
      FakeTimeline timeline({15.0, 20.0, 25.0});
      FilmParams passes = params;
      VesselOverrides entry;
      entry.mesh_id = kHull;
      entry.foam_coverage = 1.0;
      entry.foam_width_m = 5.0;
      entry.foam_lifetime_s = 15.0;
      passes.vessels = {entry};
      Wake wake;
      if (!fixture.ready(log, wake, *still_sea, film_yaml(passes), {ship.mesh.get()}, &timeline))
        return log.finish();
      ScenePoints points;
      for (const double x : {-20.0, -30.0, -40.0})
        for (const double y : {-2.0, 0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 14.0})
          points.add(x, y);
      std::vector<float> out;
      if (!sample_at(log, *wake.environment, fixture.runtime, kFoam, points, t, out))
        return log.finish();
      std::int64_t bad = 0, discriminating = 0;
      for (std::size_t i = 0; i < points.size(); ++i) {
        const std::array<double, 2> at = points.position(i);
        const FoamReference expected =
            foam_on_track(ship, {}, at[0], at[1], t, 100.0, 1e-3, 1.0, 5.0, [](double) {
              return 15.0;
            });
        if (std::abs(expected.value - expected.nearest_only) > 0.1 * expected.value)
          ++discriminating;
        const double measured = static_cast<double>(out[i]);
        if (!foam_close(measured, expected.value)) {
          log.note("foam at (" + support::format(at[0], 6) + ", " + support::format(at[1], 6) +
                   "): " + support::format(measured, 9) + " vs " +
                   support::format(expected.value, 9) + " (nearest pass only " +
                   support::format(expected.nearest_only, 9) + ")");
          ++bad;
        }
      }
      log.at_least("points where the younger, farther pass decides (test design)",
                   static_cast<double>(discriminating),
                   1.0);
      log.equal("points outside 1e-3 f + 1e-6 of the maximum over the passes", bad, 0);
    }
    return log.finish();
  }

  // ---- Kelvin keeps its own history with the film on ----

  int kelvin_horizon() {
    CheckLog log("wake.film.kelvin_horizon");
    FilmFixture fixture;
    if (!fixture.start(log, plugin_ocean, plugin_wake)) return log.finish();
    BaseSea* sea = fixture.sea(log, {Current{}, 3.0});  // light wind: T_D over an hour
    if (sea == nullptr) return log.finish();
    const double speed = 5.0, length = 40.0, beam = 8.0, max_age = 6000.0;
    Ship ship(kHull, length, beam, 3.0, straight_track(speed, 0.0, {}, 0.0, 0.0));
    FakeTimeline timeline(kPulses);
    const std::array<double, 2> stern = ship.stern(kT);
    // A small queried region about the ship, so that the Kelvin horizon is short and cheap.
    Reserve reserve;
    reserve.max_points = 64;
    reserve.max_times = 4;
    reserve.box[0] = stern[0] - 200.0;
    reserve.box[1] = stern[1] - 100.0;
    reserve.box[2] = stern[0] + 60.0;
    reserve.box[3] = stern[1] + 100.0;
    const std::string cap = "kelvin_k_max_rad_m: " + support::yaml_real(kPi / 8.0) + "\n";
    const std::vector<std::pair<std::string, std::string>> variants{
        {"kelvin_history_s 60", cap + "kelvin_history_s: 60.0\n"},
        {"measured T_H", cap}};
    for (const auto& [label, kelvin_keys] : variants) {
      double span[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
      double horizon[2] = {0.0, 0.0};
      bool read[2] = {false, false};
      for (int on = 0; on < 2; ++on) {
        const std::string what = label + (on == 1 ? ", film and bubbles on" : ", Kelvin alone");
        FilmParams params;
        params.kelvin = true;
        params.film = on == 1;
        params.bubbles = on == 1;
        params.max_age_s = max_age;
        params.diagnostics = true;
        params.evaluation = kelvin_keys;
        if (on == 1) {
          VesselOverrides entry;
          entry.mesh_id = kHull;
          entry.bubble_source_m = 1e-3 * kSqrtTwoPi * rule_width(length, beam, speed).sigma0_m;
          params.vessels = {entry};
        }
        Wake wake;
        std::string text;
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
        const std::vector<std::string> records = diagnostics_records(text, "reserve_samples");
        if (!log.is_true(what + ": reserve_samples record written", !records.empty())) continue;
        const std::string& record = records.back();
        const std::optional<double> kelvin = json_number(record, "kelvin_horizon_s");
        const std::optional<double> in_use = json_number(record, "max_age_s");
        read[on] = log.is_true(what + ": history_span_s and kelvin_horizon_s read",
                               wake_test::json_pair(record,
                                                    wake_test::json_value(record, "history_span_s"),
                                                    span[on]) &&
                                   kelvin.has_value() && in_use.has_value());
        if (!read[on]) continue;
        horizon[on] = *kelvin;
        if (on == 0) {
          log.same(what + ": the record's max_age_s is Kelvin's horizon", *in_use, *kelvin);
          continue;
        }
        // Premise: the film's and the bubbles' windows are longer than Kelvin's, so a shared
        // history would have changed Kelvin's span.
        const std::optional<std::string> vessel = film_vessel_record(text, kHull);
        if (!log.is_true(what + ": film_vessel record written", vessel.has_value())) continue;
        const std::optional<double> film = json_number(*vessel, "film_max_age_s");
        const std::optional<double> bubbles = json_number(*vessel, "bubble_max_age_s");
        if (log.is_true(what + ": film_max_age_s and bubble_max_age_s read",
                        film.has_value() && bubbles.has_value())) {
          log.is_true(
              what + ": premise: the film window is longer than Kelvin's",
              *film > *kelvin,
              support::format(*film, 9) + " s against " + support::format(*kelvin, 9) + " s");
          log.near_rel(what + ": bubble window min(max_age_s, tau_b ln 1e6)",
                       *bubbles,
                       std::min(max_age, -kTauB * std::log(kBubbleFloor)),
                       1e-12);
          log.same(what + ": the record's max_age_s is the longest window (coverage only)",
                   *in_use,
                   std::max({*kelvin, *film, *bubbles}));
        }
      }
      if (read[0] && read[1]) {
        log.same(label + ": kelvin_horizon_s with the film on = with it off",
                 horizon[1],
                 horizon[0]);
        log.same(label + ": history_span_s start with the film on = with it off",
                 span[1][0],
                 span[0][0]);
        log.same(label + ": history_span_s end with the film on = with it off",
                 span[1][1],
                 span[0][1]);
      }
      if (label == variants.front().first && read[0])
        log.same(label + ": Kelvin's horizon is kelvin_history_s", horizon[0], 60.0);
    }
    return log.finish();
  }

  // ---- Bubbles and foam outlive the film's fade ----

  int light_wind() {
    CheckLog log("wake.film.light_wind");
    FilmFixture fixture;
    if (!fixture.start(log, plugin_ocean, plugin_wake)) return log.finish();
    // The film's horizon is made 0 by a film far too faint to reach the fade
    // threshold (M_f0 = 1e-12 mol/m, Y_s = 0: peak E ~ 5e-11 N/m), at any wind; Gamma would still
    // be nonzero (in f32) inside a nonzero film window, so +0.0f tests the window itself.
    BaseSea* sea = fixture.sea(log, {Current{}, 8.0});
    if (sea == nullptr) return log.finish();
    const ReferenceVessel& h = hobart8();
    const double speed = h.speed_mps, a1 = h.length_m / speed;
    Ship ship(kHull, h.length_m, h.beam_m, h.draft_m, straight_track(speed, 0.0, {}, 0.0, 0.0));
    FakeTimeline timeline(kPulses);
    const Width width = rule_width(h.length_m, h.beam_m, speed);
    const double m_b0 = 1e-3 * kSqrtTwoPi * width.sigma0_m;
    const double bubble_window = -kTauB * std::log(kBubbleFloor);  // 2072.3 s
    FilmParams params;
    params.bubbles = true;
    params.foam = true;
    params.diagnostics = true;
    VesselOverrides entry;
    entry.mesh_id = kHull;
    entry.bubble_source_m = m_b0;
    entry.film_source_mol_m = 1e-12;
    entry.film_yield_mol_m2 = 0.0;
    params.vessels = {entry};
    Wake wake;
    std::string text;
    if (!ready_captured(log,
                        fixture,
                        wake,
                        *sea,
                        film_yaml(params),
                        {ship.mesh.get()},
                        &timeline,
                        text))
      return log.finish();
    const std::optional<std::string> record = film_vessel_record(text, kHull);
    if (log.is_true("film_vessel record written", record.has_value())) {
      check_record(log, *record, "T_D_s", 0.0, 0.0, "light wind premise");
      check_record(log, *record, "film_max_age_s", 0.0, 0.0, "light wind");
      check_record(log, *record, "bubble_max_age_s", bubble_window, 1e-12, "light wind");
    }
    // Bubbles: the slender form at the profile points, within their own window.
    std::vector<ProfileField> fields{
        {"bubbles", 1, [m_b0](double a) { return m_b0 * std::exp(-a / kTauB); }, {}}};
    {
      const auto peak = [&](double a) { return fields[0].content(a) / width(a); };
      double top = 0.0;
      for (int i = 0; i < 400; ++i) top = std::max(top, peak(a1 + (20.0 * kTauB - a1) * i / 399.0));
      double a_end = a1;
      while (peak(a_end) > 1e-3 * top || a_end < 2.0 * a1) a_end *= 1.05;
      fields[0].ages = log_ages(a1, a_end, 60);
      log.at_most("premise: the oldest bubble point and its reach lie inside the window",
                  a_end * 1.3 + 30.0 * width(a_end) / speed,
                  bubble_window);
    }
    slender_profiles(log,
                     "faint film",
                     *wake.environment,
                     fixture.runtime,
                     ship,
                     speed,
                     0.0,
                     width,
                     fields,
                     bubble_window,
                     kT);
    // Film zero and foam by the foam-lifetime rule near the stern and along the wake.
    const std::array<double, 2> stern = ship.stern(kT);
    const double lifetime = rule_foam_lifetime(h.beam_m, speed), sigma = rule_foam_width(h.beam_m);
    ScenePoints points;
    points.anchor_x = stern[0];
    points.anchor_y = stern[1];
    for (int k = 0; k <= 28; ++k)
      for (const double n : {0.0, 0.5, 1.0})
        points.add(stern[0] - (k - 4) * 0.25 * h.beam_m, stern[1] + n * h.beam_m);
    for (const double age : {100.0, 500.0, 1000.0})
      for (const double n : {0.0, 20.0}) points.add(stern[0] - speed * age, stern[1] + n);
    std::vector<float> out;
    if (!sample_at(log, *wake.environment, fixture.runtime, kFilmBits, points, kT, out))
      return log.finish();
    std::int64_t film_nonzero = 0, foam_bad = 0, bubbles_present = 0;
    for (std::size_t i = 0; i < points.size(); ++i) {
      const std::array<double, 2> at = points.position(i);
      const double xi = stern[0] - at[0], n = at[1] - stern[1];
      film_nonzero += wake_test::positive_zero(out[3 * i]) ? 0 : 1;
      bubbles_present += out[3 * i + 1] > 0.0F ? 1 : 0;
      const double expected =
          xi >= 0.0 ? std::exp(-xi / (speed * lifetime)) * std::exp(-n * n / (2.0 * sigma * sigma))
                    : std::exp(-(xi * xi + n * n) / (2.0 * sigma * sigma));
      foam_bad += foam_close(static_cast<double>(out[3 * i + 2]), expected) ? 0 : 1;
    }
    log.equal("film values that are not +0.0f (T_D = 0)", film_nonzero, 0);
    log.equal("foam points outside 1e-3 f + 1e-6 of the foam-lifetime rule", foam_bad, 0);
    log.at_least("points with bubbles present",
                 static_cast<double>(bubbles_present),
                 static_cast<double>(points.size()) / 2.0);
    const wake_test::ReserveRecord reserve = wake_test::last_reserve_record(text);
    if (log.is_true("reserve_samples record written", reserve.found))
      log.near_rel("the record's max_age_s is the bubble window (the longest)",
                   reserve.max_age_s,
                   bubble_window,
                   1e-12);
    return log.finish();
  }

}  // namespace wake_film_checks
