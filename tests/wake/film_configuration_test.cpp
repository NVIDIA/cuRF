// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// wake.film checks of the configuration (docs/explanation/simulation/physics/wake.md): the schema
// of fade_threshold_db and the film, bubble and foam components; the refusals (M_b0 required while
// Y_s is overridden, an infinite fade needs max_age_s; bubbles on without M_b0 is accepted); and
// missing_bubble_source: the default components with no vessels entry prepare and sample, and a
// vessel without bubble_source_m adds no bubbles to another vessel's field.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "film_checks.hpp"

namespace wake_film_checks {

  // ---- Schema ----

  int schema() {
    CheckLog log("wake.film.schema");
    Plugins plugins;
    if (!plugins.load(log, plugin_ocean) || !plugins.load(log, plugin_wake)) return log.finish();
    const std::string every =
        "vessels: [{mesh_id: 4321, initial_width_m: 2.0, diffusivity_m2_s: 0.05, entrainment_m_s: "
        "0.01, "
        "film_source_mol_m: 0.000001, film_yield_mol_m2: 0.0005, film_lifetime_s: 1800.0, "
        "bubble_source_m: 0.001, bubble_lifetime_s: 150.0, foam_coverage: 1.0, "
        "foam_width_m: 4.0, foam_lifetime_s: 5.0}]\n";
    const std::vector<std::pair<std::string, std::string>> accepted{
        {"fade_threshold_db 0 with max_age_s", "fade_threshold_db: 0.0\nmax_age_s: 100.0\n"},
        {"fade_threshold_db 0.2", "fade_threshold_db: 0.2\n"},
        {"fade_threshold_db 5.5", "fade_threshold_db: 5.5\n"},
        {"film, bubbles and foam on, Kelvin off, every override",
         "components: {kelvin: false, film: true, bubbles: true, foam: true}\n"
         "fade_threshold_db: 0.2\nmax_age_s: 600.0\n" +
             every},
    };
    for (const auto& [what, yaml] : accepted) {
      support::CreatedModel model;
      const support::CreateOutcome outcome = plugins.create(wake_test::kWakeModel, yaml, model);
      log.status_ok(what, outcome.status);
      if (!curf::is_ok(outcome.status)) log.note(outcome.detail());
    }
    const std::vector<std::pair<std::string, std::string>> refused{
        {"fade_threshold_db negative", "fade_threshold_db: -0.1\n"},
        {"fade_threshold_db .inf (a string)", "fade_threshold_db: .inf\n"},
        {"fade_threshold_db text", "fade_threshold_db: faint\n"},
        {"fade_threshold_db a boolean", "fade_threshold_db: true\n"},
        {"fade_threshold_db a list", "fade_threshold_db: [0.2]\n"},
    };
    for (const auto& [what, yaml] : refused) {
      support::CreatedModel model;
      const support::CreateOutcome outcome = plugins.create(wake_test::kWakeModel, yaml, model);
      log.is_true(what + " is refused (schema or factory)",
                  !curf::is_ok(outcome.status),
                  outcome.detail());
    }
    return log.finish();
  }

  // ---- Refusals ----

  namespace {

    struct Attempt {
      std::string stage = "reserve_samples";  // the stage that failed, or the last one
      curf::StatusCode code = curf::StatusCode::ok;
      std::string message;
      std::string text;  // stderr
    };

    // Create, bind, prepare and reserve (a bounded region) without logging; the first failure.
    Attempt attempt(FilmFixture& fixture,
                    BaseSea& sea,
                    const std::string& yaml,
                    const std::vector<curf::IModel*>& vessels,
                    curf::IModel* timeline) {
      Attempt result;
      support::StderrCapture capture;
      capture.begin();
      Wake wake;
      const support::CreateOutcome outcome =
          fixture.plugins.create(wake_test::kWakeModel, yaml, wake.model);
      const auto fail = [&](const char* stage, const curf::Status& status) {
        result.stage = stage;
        result.code = status.code;
        result.message = wake_test::message_of(status);
      };
      if (!curf::is_ok(outcome.status)) {
        fail("create", outcome.status);
        result.message = outcome.detail();
      } else {
        wake.environment = dynamic_cast<curf::IEnvironmentModel*>(wake.model.handle.object);
        wake.binder = dynamic_cast<curf::IModelBinder*>(wake.model.handle.object);
        if (wake.environment == nullptr || wake.binder == nullptr) {
          fail("create", curf::failure(curf::StatusCode::internal, "not a wake"));
        } else {
          curf::Status status = wake.bind(fixture.plugins, sea.object(), vessels, timeline);
          if (!curf::is_ok(status)) {
            fail("bind", status);
          } else if (status = fixture.prepare(wake); !curf::is_ok(status)) {
            fail("prepare", status);
          } else {
            CheckLog quiet("wake.film.refusals (quiet)");
            fixture.runtime.lease_workspace(quiet, *wake.environment);
            status = wake.environment->reserve_samples(
                wake_test::capacity_box(64, 4, wake.environment->fields(), -1e4, -1e4, 1e4, 1e4),
                fixture.runtime.context());
            if (!curf::is_ok(status)) fail("reserve_samples", status);
          }
        }
      }
      result.text = capture.end();
      return result;
    }

    void expect_refused(CheckLog& log,
                        const std::string& what,
                        const Attempt& attempt,
                        const std::vector<std::string>& stages,
                        const std::string& message_part,
                        const std::string& log_part) {
      const bool stage_ok = std::find(stages.begin(), stages.end(), attempt.stage) != stages.end();
      log.is_true(what + ": refused with invalid_argument at an allowed stage",
                  stage_ok && attempt.code == curf::StatusCode::invalid_argument,
                  attempt.stage + ", code " + std::to_string(static_cast<int>(attempt.code)) +
                      ", " + attempt.message);
      log.is_true(what + ": the message names " + message_part,
                  wake_test::contains(attempt.message, message_part),
                  attempt.message);
      if (!log_part.empty())
        log.is_true(what + ": stderr names " + log_part,
                    wake_test::contains(attempt.text, log_part));
    }

    void expect_accepted(CheckLog& log, const std::string& what, const Attempt& attempt) {
      log.is_true(what + ": created, bound, prepared and reserved",
                  attempt.code == curf::StatusCode::ok,
                  attempt.stage + ": " + attempt.message);
    }

  }  // namespace

  int refusals() {
    CheckLog log("wake.film.refusals");
    FilmFixture fixture;
    if (!fixture.start(log, plugin_ocean, plugin_wake)) return log.finish();
    BaseSea* sea = fixture.sea(log, {});
    if (sea == nullptr) return log.finish();
    const ReferenceVessel& h = hobart8();
    Ship first(kHull, h.length_m, h.beam_m, h.draft_m, straight_track(8.0, 0.0, {}, 0.0, 0.0));
    Ship second(kSecondHull,
                h.length_m,
                h.beam_m,
                h.draft_m,
                straight_track(8.0, 0.0, {}, 0.0, 5000.0));
    FakeTimeline timeline(kPulses);
    const std::vector<curf::IModel*> one{first.mesh.get()};
    const std::vector<curf::IModel*> two{first.mesh.get(), second.mesh.get()};
    const std::vector<std::string> bind_or_prepare{"bind", "prepare"};

    FilmParams base;
    base.max_age_s = 100.0;
    {
      FilmParams params = base;
      params.bubbles = true;
      expect_accepted(log,
                      "bubbles on, no vessel entry",
                      attempt(fixture, *sea, film_yaml(params), one, &timeline));
    }
    {
      FilmParams params = base;
      params.bubbles = true;
      VesselOverrides entry;
      entry.mesh_id = kHull;
      entry.initial_width_m = 5.0;
      params.vessels = {entry};
      expect_accepted(log,
                      "bubbles on, an entry without bubble_source_m",
                      attempt(fixture, *sea, film_yaml(params), one, &timeline));
    }
    {
      FilmParams params = base;
      VesselOverrides entry;
      entry.mesh_id = kHull;
      entry.film_yield_mol_m2 = 1e-4;
      params.vessels = {entry};
      expect_refused(log,
                     "film on, film_yield_mol_m2 without bubble_source_m",
                     attempt(fixture, *sea, film_yaml(params), one, &timeline),
                     bind_or_prepare,
                     "bubble_source_m",
                     "mesh id 4321");
    }
    {
      FilmParams params = base;
      params.bubbles = true;
      VesselOverrides entry;
      entry.mesh_id = kHull;
      entry.bubble_source_m = 0.05;
      params.vessels = {entry};
      expect_accepted(log,
                      "bubbles on, two hulls, only the first has bubble_source_m",
                      attempt(fixture, *sea, film_yaml(params), two, &timeline));
    }
    {
      FilmParams params;
      params.fade_threshold_db = 0.0;
      expect_refused(log,
                     "fade_threshold_db 0 without max_age_s",
                     attempt(fixture, *sea, film_yaml(params), one, &timeline),
                     {"create", "bind", "prepare", "reserve_samples"},
                     "max_age_s",
                     "");
    }
    {
      FilmParams params = base;
      params.foam = true;
      expect_accepted(log,
                      "control: film and foam on without bubble_source_m",
                      attempt(fixture, *sea, film_yaml(params), one, &timeline));
    }
    {
      FilmParams params = base;
      params.bubbles = true;
      VesselOverrides entry;
      entry.mesh_id = kHull;
      entry.bubble_source_m = 0.05;
      entry.film_yield_mol_m2 = 1e-4;
      params.vessels = {entry};
      expect_accepted(log,
                      "control: bubbles on with bubble_source_m and film_yield_mol_m2",
                      attempt(fixture, *sea, film_yaml(params), one, &timeline));
    }
    {
      FilmParams params = base;
      params.fade_threshold_db = 0.0;
      expect_accepted(log,
                      "control: fade_threshold_db 0 with max_age_s",
                      attempt(fixture, *sea, film_yaml(params), one, &timeline));
    }
    return log.finish();
  }

  // ---- A vessel without bubble_source_m ----

  int missing_bubble_source() {
    CheckLog log("wake.film.missing_bubble_source");
    FilmFixture fixture;
    if (!fixture.start(log, plugin_ocean, plugin_wake)) return log.finish();
    BaseSea* sea = fixture.sea(log, {});
    if (sea == nullptr) return log.finish();
    FakeTimeline timeline(kPulses);

    // The default components (Kelvin, film, bubbles and foam on) and no vessels entry: the
    // wake prepares, reserves and samples finite values, with no bubbles. A small queried
    // region and a capped Kelvin band keep the Kelvin part short.
    {
      const double speed = 5.0, length = 40.0, beam = 8.0;
      Ship ship(kHull, length, beam, 3.0, straight_track(speed, 0.0, {}, 0.0, 0.0));
      const std::array<double, 2> stern = ship.stern(kT);
      Reserve reserve;
      reserve.max_points = 64;
      reserve.max_times = 4;
      reserve.box[0] = stern[0] - 200.0;
      reserve.box[1] = stern[1] - 100.0;
      reserve.box[2] = stern[0] + 60.0;
      reserve.box[3] = stern[1] + 100.0;
      const std::string yaml =
          "max_age_s: 600.0\nkelvin_k_max_rad_m: " + support::yaml_real(kPi / 8.0) +
          "\nkelvin_history_s: 60.0\n";
      Wake wake;
      if (!fixture.ready(log, wake, *sea, yaml, {ship.mesh.get()}, &timeline, reserve))
        return log.finish();
      ScenePoints points;
      points.anchor_x = stern[0];
      points.anchor_y = stern[1];
      for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 4; ++j) points.add(stern[0] - 20.0 * i, stern[1] - 6.0 + 4.0 * j);
      std::vector<float> out;
      if (!sample_at(log, *wake.environment, fixture.runtime, kFilmBits, points, kT, out))
        return log.finish();
      bool finite = true;
      double film = 0.0, bubbles = 0.0;
      for (std::size_t i = 0; i < points.size(); ++i) {
        for (int column = 0; column < 3; ++column)
          finite = finite && std::isfinite(out[3 * i + static_cast<std::size_t>(column)]);
        film = std::max(film, static_cast<double>(out[3 * i]));
        bubbles = std::max(bubbles, std::abs(static_cast<double>(out[3 * i + 1])));
      }
      log.is_true("default components, no vessels entry: every sample is finite", finite);
      log.is_true("default components, no vessels entry: the film is present", film > 0.0);
      log.at_most("default components, no vessels entry: largest bubble fraction", bubbles, 0.0);
    }

    // Two hulls with bubbles on, only A with bubble_source_m: the bubble fraction equals A's
    // alone at every point, while B's film is present.
    {
      const ReferenceVessel& h = hobart8();
      const double half = 0.5 * h.length_m;
      Ship first(1,
                 h.length_m,
                 h.beam_m,
                 h.draft_m,
                 straight_track(8.0, 0.0, {}, 56.0 + half, 0.0));
      Ship second(2,
                  h.length_m,
                  h.beam_m,
                  h.draft_m,
                  straight_track(8.0, 0.5 * kPi, {}, 0.0, half - 64.0));
      FilmParams params;
      params.bubbles = true;
      params.max_age_s = 200.0;
      VesselOverrides entry;
      entry.mesh_id = 1;
      entry.bubble_source_m = 21.6;
      params.vessels = {entry};
      ScenePoints points;
      for (int j = 0; j <= 40; ++j)
        for (int i = 0; i <= 40; ++i) points.add(-60.0 + 3.0 * i, -60.0 + 3.0 * j);
      std::array<std::vector<float>, 2> out;  // A alone, A and B
      const std::array<std::vector<curf::IModel*>, 2> meshes{
          {{first.mesh.get()}, {first.mesh.get(), second.mesh.get()}}};
      for (std::size_t m = 0; m < 2; ++m) {
        Wake wake;
        if (!fixture.ready(log, wake, *sea, film_yaml(params), meshes[m], &timeline) ||
            !sample_at(log,
                       *wake.environment,
                       fixture.runtime,
                       kFilm | kBubbles,
                       points,
                       kT,
                       out[m]))
          return log.finish();
      }
      std::int64_t bubbles = 0, differing_bubbles = 0, differing_film = 0;
      for (std::size_t i = 0; i < points.size(); ++i) {
        bubbles += out[0][2 * i + 1] > 0.0F ? 1 : 0;
        differing_bubbles += out[1][2 * i + 1] != out[0][2 * i + 1] ? 1 : 0;
        differing_film += out[1][2 * i] != out[0][2 * i] ? 1 : 0;
      }
      log.at_least("points with bubbles from A (test design)", static_cast<double>(bubbles), 10.0);
      log.at_most("points where B changes the bubble fraction",
                  static_cast<double>(differing_bubbles),
                  0.0);
      log.at_least("points where B changes the film (B is bound)",
                   static_cast<double>(differing_film),
                   10.0);
    }
    return log.finish();
  }

}  // namespace wake_film_checks
