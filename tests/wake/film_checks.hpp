// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Shared pieces of the wake.film checks (film_*_test.cpp): the plug-in paths from the command
// line, the pulse times, hulls, current and epoch of the base scene, sampling helpers, the
// straight-track profile comparison against the slender form, the foam comparison, and the check
// declarations for the dispatcher (film_test.cpp).

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "film_support.hpp"

namespace wake_film_checks {

  using namespace wake_film;
  using wake_test::FakeTimeline;
  using wake_test::kCollectionEpochNs;

  inline std::string plugin_ocean, plugin_wake;

  inline const std::vector<double> kPulses{10.0, 13.0, 16.0};  // run span [10, 16 + receive span] s
  inline constexpr double kT = 13.0;                           // the sample time of most checks
  inline constexpr std::int64_t kHull = 4321;
  inline constexpr std::int64_t kSecondHull = 4322;
  inline const Current kCurrent{0.25, -0.125};  // the base sea's current, m/s
  inline const curf::Epoch kEpoch{kCollectionEpochNs};

  inline const ReferenceVessel& hobart8() { return kReferenceVessels[kHobart8]; }

  // q values of the profile sample points: 33 offsets in +-4 sigma.
  inline std::vector<double> q_values(int count, double q_max) {
    std::vector<double> q;
    for (int i = 0; i < count; ++i) q.push_back(-q_max + 2.0 * q_max * i / (count - 1));
    return q;
  }

  inline std::vector<double> log_ages(double first, double last, int count) {
    std::vector<double> ages;
    for (int i = 0; i < count; ++i)
      ages.push_back(
          first * std::pow(last / first, count > 1 ? static_cast<double>(i) / (count - 1) : 0.0));
    return ages;
  }

  inline double max_of(const std::vector<double>& values) {
    double best = -std::numeric_limits<double>::infinity();
    for (const double value : values) best = std::max(best, value);
    return best;
  }

  // Ready a wake while capturing stderr (for the diagnostics records).
  inline bool ready_captured(CheckLog& log,
                             FilmFixture& fixture,
                             Wake& wake,
                             BaseSea& sea,
                             const std::string& yaml,
                             const std::vector<curf::IModel*>& vessels,
                             curf::IModel* timeline,
                             std::string& text,
                             const Reserve& reserve = {}) {
    support::StderrCapture capture;
    const bool capturing = capture.begin();
    const bool ok = fixture.ready(log, wake, sea, yaml, vessels, timeline, reserve);
    text = capture.end();
    log.is_true("stderr captured", capturing);
    return ok;
  }

  // ---- Straight-track profiles against the slender form (the slender and frozen checks) ----

  struct ProfileField {
    const char* name;
    int column;  // in [film, bubbles]
    std::function<double(double)> content;
    std::vector<double> ages;
  };

  // Samples profile points at the given ages behind the stern of a straight track (per-age anchors
  // on the centerline), and checks each field against the slender form, masked where it differs
  // from the exact age integral by >= 1e-3 of its maximum.
  inline void slender_profiles(CheckLog& log,
                               const std::string& label,
                               const curf::IEnvironmentModel& model,
                               support::ModelRuntime& runtime,
                               const Ship& ship,
                               double speed,
                               double heading,
                               const Width& width,
                               const std::vector<ProfileField>& fields,
                               double history_s,
                               double t) {
    const std::array<double, 2> stern = ship.stern(t);
    const double ex = std::cos(heading), ey = std::sin(heading);
    for (const ProfileField& field : fields) {
      std::vector<double> numeric, reference, exact;
      for (const double age : field.ages) {
        const double sigma = width(age);
        ScenePoints points;
        points.anchor_x = stern[0] - speed * age * ex;
        points.anchor_y = stern[1] - speed * age * ey;
        for (const double q : q_values(33, 4.0))
          points.add(points.anchor_x - q * sigma * ey, points.anchor_y + q * sigma * ex);
        std::vector<float> out;
        if (!sample_at(log, model, runtime, kFilm | kBubbles, points, t, out)) return;
        for (std::size_t i = 0; i < points.size(); ++i) {
          const std::array<double, 2> at = points.position(i);
          const double dx = at[0] - stern[0], dy = at[1] - stern[1];
          const double xi = dx * ex + dy * ey, y = -dx * ey + dy * ex;
          const double value =
              static_cast<double>(out[2 * i + static_cast<std::size_t>(field.column)]);
          numeric.push_back(field.column == 0 ? gamma_from_modulus(value) : value);
          const double point_age = -xi / speed;
          reference.push_back(slender_field(y, width(point_age), field.content(point_age)));
          exact.push_back(straight_age_integral(xi, y, speed, width, field.content, history_s));
        }
      }
      const double top = max_of(exact);
      std::vector<char> mask(reference.size());
      double slender_error = 0.0;
      std::int64_t used = 0;
      for (std::size_t i = 0; i < reference.size(); ++i) {
        const double error = std::abs(reference[i] - exact[i]) / top;
        slender_error = std::max(slender_error, error);
        mask[i] = error < 1e-3 ? 1 : 0;
        used += mask[i];
      }
      log.note(label + " " + field.name + ": slender form against the exact age integral, max " +
               support::format(slender_error, 3) + " of the maximum; slender form used at " +
               std::to_string(used) + "/" + std::to_string(mask.size()) + " points (report)");
      log.at_most(label + " " + field.name + ": peak-relative metric against the slender form",
                  peak_relative_metric(numeric, reference, mask),
                  0.01);
    }
  }

  // The foam comparison of the foam, frozen and light_wind checks.
  inline bool foam_close(double measured, double expected) {
    return std::abs(measured - expected) <= 1e-3 * expected + kFoamFloor;
  }

  // Checks, one per ctest entry wake.film.<check>.
  // film_configuration_test.cpp
  int schema();
  int refusals();
  int missing_bubble_source();
  // film_closed_forms_test.cpp
  int width_law();
  int point_source();
  int slender();
  int calibration();
  // film_transport_test.cpp
  int conservation();
  int curved_track();
  int combine();
  int frozen();
  // film_horizons_test.cpp
  int fade_horizon();
  int foam();
  int kelvin_horizon();
  int light_wind();
  // film_execution_test.cpp
  int determinism();
  int capture();
  int edges();

}  // namespace wake_film_checks
