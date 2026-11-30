// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// wake.film checks against closed forms (docs/explanation/simulation/physics/wake.md):
// - width_law: the dark-wake FWHM against the frozen width law and RM02's 2.5 B (x/L)^(1/5);
// - point_source, slender: the 1 % peak-relative bound against the moving point source (K0) and the
// slender form,
//   film and bubbles, the film exchange including tau_f = tau_b;
// - calibration: the film calibration and its per-ship values, overrides, the peak x0.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "film_checks.hpp"

namespace wake_film_checks {

  // ---- Dark-wake width growth ----

  namespace {

    // The full width at half maximum of a sampled profile (linear interpolation of the
    // half-maximum crossings on both sides of the largest sample); NaN when one is missing.
    double measured_fwhm(const std::vector<double>& y, const std::vector<double>& value) {
      std::size_t peak = 0;
      for (std::size_t i = 1; i < value.size(); ++i)
        if (value[i] > value[peak]) peak = i;
      const double half = 0.5 * value[peak];
      double right = std::numeric_limits<double>::quiet_NaN();
      double left = std::numeric_limits<double>::quiet_NaN();
      for (std::size_t i = peak + 1; i < value.size(); ++i)
        if (value[i] < half) {
          right = y[i - 1] + (half - value[i - 1]) * (y[i] - y[i - 1]) / (value[i] - value[i - 1]);
          break;
        }
      for (std::size_t i = peak; i-- > 0;)
        if (value[i] < half) {
          left = y[i + 1] + (half - value[i + 1]) * (y[i] - y[i + 1]) / (value[i] - value[i + 1]);
          break;
        }
      return right - left;
    }

  }  // namespace

  int width_law() {
    CheckLog log("wake.film.width_law");
    FilmFixture fixture;
    if (!fixture.start(log, plugin_ocean, plugin_wake)) return log.finish();
    BaseSea* sea = fixture.sea(log, {});
    if (sea == nullptr) return log.finish();
    const ReferenceVessel& h = hobart8();
    const double speed = h.speed_mps;
    Ship ship(kHull, h.length_m, h.beam_m, h.draft_m, straight_track(speed, 0.0, {}, 0.0, 0.0));
    FakeTimeline timeline(kPulses);
    FilmParams params;
    params.max_age_s = 1200.0;
    params.fade_threshold_db = 0.0;
    Wake wake;
    if (!fixture.ready(log, wake, *sea, film_yaml(params), {ship.mesh.get()}, &timeline))
      return log.finish();
    const Width width = rule_width(h.length_m, h.beam_m, speed);
    const std::array<double, 2> stern = ship.stern(kT);
    double worst_model = 0.0, worst_law = 0.0;
    for (int k = 0; k < 20; ++k) {
      const double distance = h.length_m * std::pow(50.0, k / 19.0);
      const double sigma = width(distance / speed);
      ScenePoints points;
      points.anchor_x = stern[0] - distance;
      points.anchor_y = stern[1];
      for (int j = 0; j <= 80; ++j)
        points.add(points.anchor_x, stern[1] + (j - 40) / 40.0 * 3.0 * sigma);
      std::vector<float> out;
      if (!sample_at(log, *wake.environment, fixture.runtime, kFilm, points, kT, out))
        return log.finish();
      std::vector<double> y, gamma;
      for (std::size_t i = 0; i < points.size(); ++i) {
        y.push_back(points.position(i)[1] - stern[1]);
        gamma.push_back(gamma_from_modulus(static_cast<double>(out[i])));
      }
      const double fwhm = measured_fwhm(y, gamma);
      const double model = kFwhmPerSigma * sigma;
      const double law = kLawBeams * h.beam_m * std::pow(distance / h.length_m, kLawExponent);
      const std::string at = "x = " + support::format(distance / h.length_m, 4) + " L";
      log.near_rel("width " + at + ": FWHM against the frozen width law 2 sqrt(2 ln 2) sigma(x/U)",
                   fwhm,
                   model,
                   0.02);
      log.at_most("width " + at + ": |ln(FWHM / (2.5 B (x/L)^(1/5)))| (RM02)",
                  std::abs(std::log(fwhm / law)),
                  kFitMaxLnResidual + 0.02);
      worst_model = support::worst_of(worst_model, std::abs(fwhm / model - 1.0));
      worst_law = support::worst_of(worst_law, std::abs(std::log(fwhm / law)));
    }
    log.note("worst relative FWHM error " + support::format(worst_model, 3) +
             ", worst |ln| against RM02 " + support::format(worst_law, 3) + " (report)");
    return log.finish();
  }

  // ---- The moving point source ----

  int point_source() {
    CheckLog log("wake.film.point_source");
    FilmFixture fixture;
    if (!fixture.start(log, plugin_ocean, plugin_wake)) return log.finish();
    BaseSea* sea = fixture.sea(log, {});
    if (sea == nullptr) return log.finish();
    const ReferenceVessel& h = hobart8();
    const double speed = 8.0, a1 = h.length_m / speed;
    const double m_f0 = 1e-6, m_b0 = 1e-3, sigma0 = 0.1;
    for (const double diffusivity : {0.01, 0.1, 1.0}) {
      const std::string label = "point source K = " + support::format(diffusivity, 3);
      const Width width{sigma0, diffusivity, 0.0};
      struct Field {
        const char* name;
        int column;
        double tau, content0, a_end;
      };
      std::array<Field, 2> fields{{{"film", 0, kTauF, m_f0, a1}, {"bubbles", 1, kTauB, m_b0, a1}}};
      double history = 0.0;
      for (Field& field : fields) {
        const auto tail = [&](double age) { return std::exp(-age / field.tau) / std::sqrt(age); };
        while (tail(field.a_end) > 1e-3 * tail(a1)) field.a_end *= 1.05;
        history = std::max(history, field.a_end * 1.3 + 30.0 * width(field.a_end) / speed);
      }
      Ship ship(kHull, h.length_m, h.beam_m, h.draft_m, straight_track(speed, 0.0, {}, 0.0, 0.0));
      FakeTimeline timeline(kPulses);
      FilmParams params;
      params.bubbles = true;
      params.max_age_s = history;
      params.fade_threshold_db = 0.0;
      VesselOverrides entry;
      entry.mesh_id = kHull;
      entry.initial_width_m = sigma0;
      entry.diffusivity_m2_s = diffusivity;
      entry.entrainment_m_s = 0.0;
      entry.film_source_mol_m = m_f0;
      entry.film_yield_mol_m2 = 0.0;
      entry.film_lifetime_s = kTauF;
      entry.bubble_source_m = m_b0;
      entry.bubble_lifetime_s = kTauB;
      params.vessels = {entry};
      Wake wake;
      if (!fixture.ready(log, wake, *sea, film_yaml(params), {ship.mesh.get()}, &timeline))
        return log.finish();
      const std::array<double, 2> stern = ship.stern(kT);
      for (const Field& field : fields) {
        std::vector<double> numeric, reference;
        double transcription = 0.0;
        for (const double age : log_ages(a1, field.a_end, 60)) {
          const double sigma = width(age);
          ScenePoints points;
          points.anchor_x = stern[0] - speed * age;
          points.anchor_y = stern[1];
          for (const double q : q_values(33, 4.0))
            points.add(points.anchor_x, stern[1] + q * sigma);
          std::vector<float> out;
          if (!sample_at(log,
                         *wake.environment,
                         fixture.runtime,
                         kFilm | kBubbles,
                         points,
                         kT,
                         out))
            return log.finish();
          for (std::size_t i = 0; i < points.size(); ++i) {
            const std::array<double, 2> at = points.position(i);
            const double xi = at[0] - stern[0], y = at[1] - stern[1];
            const double value =
                static_cast<double>(out[2 * i + static_cast<std::size_t>(field.column)]);
            numeric.push_back(field.column == 0 ? gamma_from_modulus(value) : value);
            const double expected =
                point_source_shifted(xi, y, speed, diffusivity, field.tau, field.content0, sigma0);
            reference.push_back(expected);
            const double exact = straight_age_integral(
                xi,
                y,
                speed,
                width,
                [&](double a) { return field.content0 * std::exp(-a / field.tau); },
                history);
            transcription = std::max(transcription, std::abs(expected - exact));
          }
        }
        const std::vector<char> mask(reference.size(), 1);
        log.at_most(label + " " + field.name +
                        ": point source against the exact age integral (test transcription), of "
                        "the maximum",
                    transcription / max_of(reference),
                    1e-6);
        log.at_most(label + " " + field.name + ": peak-relative metric against the point source",
                    peak_relative_metric(numeric, reference, mask),
                    0.01);
      }
    }
    return log.finish();
  }

  // ---- The slender form: the default contents, the film exchange ----

  int slender() {
    CheckLog log("wake.film.slender");
    FilmFixture fixture;
    if (!fixture.start(log, plugin_ocean, plugin_wake)) return log.finish();
    BaseSea* sea = fixture.sea(log, {});
    if (sea == nullptr) return log.finish();
    struct Case {
      std::size_t reference;
      std::optional<double> tau_f;
      const char* note;
    };
    const std::vector<Case> cases{{kTrawler4, std::nullopt, ""},
                                  {kHobart8, std::nullopt, ""},
                                  {kHobart15, std::nullopt, ""},
                                  {kContainer8, std::nullopt, ""},
                                  {kHobart8, kTauB, ", tau_f = tau_b (film exchange limit)"},
                                  {kHobart8, kTauB * (1.0 + 1e-6), ", tau_f = tau_b (1 + 1e-6)"}};
    for (const Case& item : cases) {
      const ReferenceVessel& rc = kReferenceVessels[item.reference];
      const std::string label = std::string("slender ") + rc.name + item.note;
      const double speed = rc.speed_mps, a1 = rc.length_m / speed;
      const Width width = rule_width(rc.length_m, rc.beam_m, speed);
      const double tau_f = item.tau_f.value_or(kTauF);
      const Calibration calibration = film_calibration(width, tau_f, kTauB);
      const double m_b0 = 1e-3 * kSqrtTwoPi * width.sigma0_m;  // beta_0 = 1e-3
      const Contents contents{calibration.m_f0, calibration.exchange, tau_f, m_b0, kTauB};
      std::vector<ProfileField> fields{
          {"film", 0, [contents](double a) { return contents.film(a); }, {}},
          {"bubbles", 1, [contents](double a) { return contents.bubbles(a); }, {}}};
      double history = 0.0;
      for (ProfileField& field : fields) {
        const double decay = field.column == 0 ? tau_f : kTauB;
        const auto peak = [&](double a) { return field.content(a) / width(a); };
        double top = 0.0;
        for (int i = 0; i < 400; ++i)
          top = std::max(top, peak(a1 + (20.0 * decay - a1) * i / 399.0));
        double a_end = a1;
        while (peak(a_end) > 1e-3 * top || a_end < 2.0 * a1) a_end *= 1.05;
        field.ages = log_ages(a1, a_end, 60);
        history = std::max(history, a_end * 1.3 + 30.0 * width(a_end) / speed);
      }
      Ship ship(kHull,
                rc.length_m,
                rc.beam_m,
                rc.draft_m,
                straight_track(speed, 0.0, {}, 0.0, 0.0));
      FakeTimeline timeline(kPulses);
      FilmParams params;
      params.bubbles = true;
      params.max_age_s = history;
      params.fade_threshold_db = 0.0;
      VesselOverrides entry;
      entry.mesh_id = kHull;
      entry.bubble_source_m = m_b0;
      if (item.tau_f) entry.film_lifetime_s = *item.tau_f;
      params.vessels = {entry};
      Wake wake;
      if (!fixture.ready(log, wake, *sea, film_yaml(params), {ship.mesh.get()}, &timeline))
        return log.finish();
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
                       kT);
    }
    return log.finish();
  }

  // ---- The film calibration and per-ship values ----

  int calibration() {
    CheckLog log("wake.film.calibration");
    FilmFixture fixture;
    if (!fixture.start(log, plugin_ocean, plugin_wake)) return log.finish();
    BaseSea* sea = fixture.sea(log, {});
    if (sea == nullptr) return log.finish();
    FakeTimeline timeline(kPulses);
    const double history = 2000.0;

    struct Vessel {
      std::int64_t mesh_id;
      const ReferenceVessel* reference;
      std::unique_ptr<Ship> ship;
      Width width;
      Contents contents;
      VesselOverrides overrides;
      double foam_width, foam_lifetime, peak_x;
    };
    std::vector<Vessel> vessels;
    for (std::size_t i = 0; i < kReferenceVessels.size(); ++i) {
      const ReferenceVessel& rc = kReferenceVessels[i];
      Vessel vessel{static_cast<std::int64_t>(i + 1), &rc, nullptr, {}, {}, {}, 0.0, 0.0, kX0};
      vessel.width = rule_width(rc.length_m, rc.beam_m, rc.speed_mps);
      const double m_b0 = 1e-3 * kSqrtTwoPi * vessel.width.sigma0_m;
      vessel.contents = rule_contents(rc.length_m, rc.beam_m, rc.speed_mps, m_b0);
      vessel.overrides.mesh_id = vessel.mesh_id;
      vessel.overrides.bubble_source_m = m_b0;
      vessel.foam_width = rule_foam_width(rc.beam_m);
      vessel.foam_lifetime = rule_foam_lifetime(rc.beam_m, rc.speed_mps);
      vessels.push_back(std::move(vessel));
    }
    const ReferenceVessel& h = hobart8();
    {  // Width, tau_f and foam overrides; the film calibration recomputed with them.
      Vessel vessel{7, &h, nullptr, {30.0, 2.0, 0.0}, {}, {}, 5.0, 3.0, kX0};
      const Calibration c = film_calibration(vessel.width, 1000.0, kTauB);
      vessel.contents = {c.m_f0, c.exchange, 1000.0, 1e-3 * kSqrtTwoPi * 30.0, kTauB};
      vessel.overrides.mesh_id = 7;
      vessel.overrides.initial_width_m = 30.0;
      vessel.overrides.diffusivity_m2_s = 2.0;
      vessel.overrides.film_lifetime_s = 1000.0;
      vessel.overrides.foam_width_m = 5.0;
      vessel.overrides.foam_lifetime_s = 3.0;
      vessel.overrides.bubble_source_m = vessel.contents.m_b0;
      vessels.push_back(std::move(vessel));
    }
    {  // Source overrides; M_f0 and Y_s M_b0 replace the rule's.
      Vessel vessel{8,
                    &h,
                    nullptr,
                    rule_width(h.length_m, h.beam_m, h.speed_mps),
                    {1e-4, 0.05 * 0.002, kTauF, 0.05, kTauB},
                    {},
                    rule_foam_width(h.beam_m),
                    rule_foam_lifetime(h.beam_m, h.speed_mps),
                    0.0};
      vessel.peak_x = peak_film_fraction(vessel.width, vessel.contents).value;
      vessel.overrides.mesh_id = 8;
      vessel.overrides.film_source_mol_m = 1e-4;
      vessel.overrides.bubble_source_m = 0.05;
      vessel.overrides.film_yield_mol_m2 = 0.002;
      vessels.push_back(std::move(vessel));
    }
    FilmParams params;
    params.bubbles = true;
    params.foam = true;
    params.max_age_s = history;
    params.fade_threshold_db = 0.0;
    params.diagnostics = true;
    std::vector<curf::IModel*> meshes;
    for (std::size_t i = 0; i < vessels.size(); ++i) {
      Vessel& vessel = vessels[i];
      vessel.ship = std::make_unique<Ship>(vessel.mesh_id,
                                           vessel.reference->length_m,
                                           vessel.reference->beam_m,
                                           vessel.reference->draft_m,
                                           straight_track(vessel.reference->speed_mps,
                                                          0.0,
                                                          {},
                                                          0.0,
                                                          20000.0 * static_cast<double>(i)));
      meshes.push_back(vessel.ship->mesh.get());
      params.vessels.push_back(vessel.overrides);
    }
    Wake wake;
    std::string text;
    if (!ready_captured(log, fixture, wake, *sea, film_yaml(params), meshes, &timeline, text))
      return log.finish();

    // Test transcription: the test's film calibration and rules reproduce the stored study values.
    for (std::size_t i = 0; i < kReferenceVessels.size(); ++i) {
      const ReferenceVessel& rc = kReferenceVessels[i];
      const Vessel& vessel = vessels[i];
      const Calibration c = film_calibration(vessel.width, kTauF, kTauB);
      const std::string what = std::string("transcription ") + rc.name;
      log.near_rel(what + ": M_f0 against the wake study", c.m_f0, rc.m_f0_mol_m, 1e-6);
      log.near_rel(what + ": Y_s M_b0 against the wake study", c.exchange, rc.m_f0_mol_m, 1e-6);
      log.near_rel(what + ": peak age against the wake study", c.a_peak_s, rc.a_peak_s, 1e-4);
      log.near_rel(what + ": sigma0 against the wake study",
                   vessel.width.sigma0_m,
                   rc.sigma0_m,
                   1e-12);
      log.near_rel(what + ": K against the wake study",
                   vessel.width.diffusivity_m2_s,
                   rc.diffusivity_m2_s,
                   1e-12);
      log.near_rel(what + ": tau_foam against the wake study",
                   vessel.foam_lifetime,
                   rc.foam_lifetime_s,
                   1e-12);
    }

    // The records.
    for (const Vessel& vessel : vessels) {
      const std::string what =
          "C mesh " + std::to_string(vessel.mesh_id) + " (" + vessel.reference->name + ")";
      const std::optional<std::string> record = film_vessel_record(text, vessel.mesh_id);
      if (!log.is_true(what + ": film_vessel record written", record.has_value())) continue;
      const ReferenceVessel& rc = *vessel.reference;
      check_record(log, *record, "speed_mps", rc.speed_mps, 1e-9, what);
      check_record(log, *record, "length_m", rc.length_m, 1e-9, what);
      check_record(log, *record, "beam_m", rc.beam_m, 1e-9, what);
      check_record(log, *record, "stern_x_m", -0.5 * rc.length_m, 1e-9, what);
      check_record(log, *record, "initial_width_m", vessel.width.sigma0_m, 1e-9, what);
      check_record(log, *record, "diffusivity_m2_s", vessel.width.diffusivity_m2_s, 1e-9, what);
      check_record(log, *record, "entrainment_m_s", vessel.width.entrainment_m_s, 1e-12, what);
      check_record(log, *record, "film_source_mol_m", vessel.contents.m_f0, 1e-5, what);
      check_record(log, *record, "film_exchange_mol_m", vessel.contents.exchange, 1e-5, what);
      check_record(log, *record, "film_lifetime_s", vessel.contents.tau_f, 1e-12, what);
      check_record(log, *record, "bubble_source_m", vessel.contents.m_b0, 1e-12, what);
      check_record(log, *record, "bubble_lifetime_s", kTauB, 1e-12, what);
      check_record(log, *record, "foam_coverage", kFoamCoverage, 1e-12, what);
      check_record(log, *record, "foam_width_m", vessel.foam_width, 1e-9, what);
      check_record(log, *record, "foam_lifetime_s", vessel.foam_lifetime, 1e-9, what);
      check_record(log,
                   *record,
                   "peak_film_x",
                   vessel.peak_x,
                   vessel.mesh_id == 8 ? 1e-5 : 2e-6,
                   what);
      check_record(log, *record, "film_max_age_s", history, 1e-12, what);
      check_record(log, *record, "u10_mps", 8.0, 1e-6, what);
      check_record(log, *record, "chart_fallback_fraction", 0.0, 0.0, what);
      log.is_true(what + ": T_D_s is null (fade_threshold_db 0)", json_null(*record, "T_D_s"));
      double current[2] = {1.0, 1.0};
      log.is_true(
          what + ": current_mps is [0, 0]",
          wake_test::json_pair(*record, wake_test::json_value(*record, "current_mps"), current) &&
              current[0] == 0.0 && current[1] == 0.0);
      const std::optional<double> lifetime = json_number(*record, "foam_lifetime_s");
      if (vessel.mesh_id <= 6 && lifetime)
        log.at_most(what + ": capped tau_foam <= 10.4 s", *lifetime, kFoamLifetimeCap);
    }

    // The field. The straight-track centerline around the peak age against the slender form, and
    // the peak x0 (1 % of the peak).
    for (const Vessel& vessel : vessels) {
      const std::string what =
          "C mesh " + std::to_string(vessel.mesh_id) + " (" + vessel.reference->name + ") field";
      const double speed = vessel.reference->speed_mps;
      const Maximum peak = peak_film_fraction(vessel.width, vessel.contents);
      const std::array<double, 2> stern = vessel.ship->stern(kT);
      ScenePoints points;
      points.anchor_x = stern[0];
      points.anchor_y = stern[1];
      const std::vector<double> ages = log_ages(peak.age_s / 3.0, 3.0 * peak.age_s, 41);
      for (const double age : ages) points.add(stern[0] - speed * age, stern[1]);
      std::vector<float> out;
      if (!sample_at(log, *wake.environment, fixture.runtime, kFilmBits, points, kT, out))
        return log.finish();
      std::vector<double> numeric, reference;
      for (std::size_t i = 0; i < points.size(); ++i) {
        const double age = (stern[0] - points.position(i)[0]) / speed;
        numeric.push_back(gamma_from_modulus(static_cast<double>(out[3 * i])));
        reference.push_back(vessel.contents.film(age) / (kSqrtTwoPi * vessel.width(age)));
      }
      log.at_most(what + ": peak-relative metric of the centerline against the slender form",
                  peak_relative_metric(numeric, reference, std::vector<char>(numeric.size(), 1)),
                  0.01);
      log.near_rel(what + ": the maximum over age of x = Gamma / Gamma_inf (film calibration)",
                   max_of(numeric) / kGammaInf,
                   vessel.peak_x,
                   0.01);
    }
    return log.finish();
  }

}  // namespace wake_film_checks
