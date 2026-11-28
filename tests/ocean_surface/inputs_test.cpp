// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host checks of the sea inputs: the preset table against the reference sea-state table,
// defaults and overrides, unit conversion, and the range check of every field. The first
// argument names the check; ctest registers each as ocean_surface.inputs.<check>.

#include <climits>
#include <cmath>
#include <curf/core/constants.hpp>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "spectrum/constants.hpp"
#include "spectrum/sea_inputs.hpp"
#include "test_support.hpp"

namespace {

  namespace os = curf::ocean_surface;
  using ocean_surface_test::CheckLog;
  using ocean_surface_test::format;
  using ocean_surface_test::kPi;
  using ocean_surface_test::kTwoPi;

  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  constexpr double kInfinity = std::numeric_limits<double>::infinity();
  constexpr double kSmallestNormal = std::numeric_limits<double>::min();
  // 2 pi / Tp may be formed in either order; both are one rounding of the same real value.
  constexpr double kPeakFrequencyRelativeTolerance = 1e-15;

  double above(double value) { return std::nextafter(value, kInfinity); }

  double below(double value) { return std::nextafter(value, -kInfinity); }

  struct PresetRow {
    int sea_state;
    double wind_speed_mps;
    double hs_m;
    double tp_s;
  };

  // The reference sea-state table: sea state: (U10 m/s, Hs m, Tp s).
  constexpr PresetRow kReferencePresets[] = {
      {0, 0.5, 0.02, 2.0},
      {1, 2.0, 0.10, 2.5},
      {2, 4.0, 0.35, 3.5},
      {3, 6.5, 0.85, 5.0},
      {4, 9.0, 1.75, 6.5},
      {5, 12.0, 3.0, 8.0},
      {6, 15.5, 5.0, 10.0},
      {7, 19.0, 7.5, 12.0},
      {8, 23.0, 11.5, 14.0},
      {9, 28.0, 16.0, 16.0},
  };

  const PresetRow& reference_preset(int sea_state) { return kReferencePresets[sea_state]; }

  struct ExpectedSea {
    double hs_m;
    double tp_s;
    double gamma;
    double spreading_s_max;
    double wind_speed_mps;
  };

  void check_sea(CheckLog& log,
                 const std::string& label,
                 const os::SeaParameters& parameters,
                 const ExpectedSea& expected) {
    log.same(label + " hs_m", parameters.hs_m, expected.hs_m);
    log.same(label + " tp_s", parameters.tp_s, expected.tp_s);
    log.near_rel(label + " peak_angular_frequency_rad_s",
                 parameters.peak_angular_frequency_rad_s,
                 kTwoPi / expected.tp_s,
                 kPeakFrequencyRelativeTolerance);
    log.same(label + " gamma", parameters.gamma, expected.gamma);
    log.same(label + " spreading_s_max", parameters.spreading_s_max, expected.spreading_s_max);
    log.same(label + " wind_speed_mps", parameters.wind_speed_mps, expected.wind_speed_mps);
  }

  int presets_match_reference_table() {
    CheckLog log("ocean_surface.inputs.presets_match_reference_table");
    for (const PresetRow& row : kReferencePresets) {
      const std::string label = "sea state " + std::to_string(row.sea_state);
      os::SeaStatePreset preset{};
      const curf::Status status = os::sea_state_preset(row.sea_state, preset);
      if (!log.status_ok(label + " sea_state_preset", status)) {
        continue;
      }
      log.same(label + " wind_speed_mps", preset.wind_speed_mps, row.wind_speed_mps);
      log.same(label + " hs_m", preset.hs_m, row.hs_m);
      log.same(label + " tp_s", preset.tp_s, row.tp_s);
    }

    for (int sea_state : {-1, 10, INT_MIN, INT_MAX}) {
      os::SeaStatePreset preset{};
      log.status_code("sea_state_preset(" + std::to_string(sea_state) + ")",
                      os::sea_state_preset(sea_state, preset),
                      curf::StatusCode::invalid_argument);
    }
    return log.finish();
  }

  int defaults() {
    CheckLog log("ocean_surface.inputs.defaults");
    log.same("curf::kStandardGravity", curf::kStandardGravity, 9.80665);

    const os::SeaInputs inputs{};
    log.equal("SeaInputs sea_state", inputs.sea_state, 3);
    log.equal("SeaInputs epoch_gps_ns", inputs.epoch_gps_ns, 0);
    log.equal("SeaInputs seed", static_cast<std::int64_t>(inputs.seed), 0);
    log.same("SeaInputs direction_deg", inputs.direction_deg, 0.0);
    log.same("SeaInputs current x", inputs.current_mps[0], 0.0);
    log.same("SeaInputs current y", inputs.current_mps[1], 0.0);
    log.same("SeaInputs choppiness", inputs.choppiness, 1.0);
    log.same("SeaInputs mean_level_m", inputs.mean_level_m, 0.0);
    log.is_true("SeaInputs overrides unset",
                !inputs.overrides.hs_m && !inputs.overrides.tp_s && !inputs.overrides.gamma &&
                    !inputs.overrides.spreading_s_max && !inputs.overrides.wind_speed_mps);
    log.same("SeaRegion center x", inputs.region.center_m[0], 0.0);
    log.same("SeaRegion center y", inputs.region.center_m[1], 0.0);
    log.same("SeaRegion extent x", inputs.region.extent_m[0], 2000.0);
    log.same("SeaRegion extent y", inputs.region.extent_m[1], 2000.0);
    log.same("SeaRegion spacing_m", inputs.region.spacing_m, 0.25);
    log.equal("SeaInputs cascade size (automatic)",
              static_cast<std::int64_t>(inputs.cascade.size()),
              0);
    log.is_true("SeaInputs second_order.enabled", inputs.second_order.enabled);
    log.equal("SeaInputs second_order.rank", inputs.second_order.rank, 8);

    os::SeaParameters parameters{};
    if (!log.status_ok("resolve defaults", os::resolve_sea_parameters(inputs, parameters))) {
      return log.finish();
    }
    log.equal("sea_state", parameters.sea_state, 3);
    check_sea(log, "default (sea state 3)", parameters, {0.85, 5.0, 3.3, 10.0, 6.5});
    log.same("direction_rad", parameters.direction_rad, 0.0);
    log.same("current x", parameters.current_mps[0], 0.0);
    log.same("current y", parameters.current_mps[1], 0.0);
    log.same("choppiness", parameters.choppiness, 1.0);
    log.same("mean_level_m", parameters.mean_level_m, 0.0);
    log.same("region extent x", parameters.region.extent_m[0], 2000.0);
    log.same("region spacing_m", parameters.region.spacing_m, 0.25);
    log.equal("cascade size", static_cast<std::int64_t>(parameters.cascade.size()), 0);
    log.is_true("second_order.enabled", parameters.second_order.enabled);
    log.equal("second_order.rank", parameters.second_order.rank, 8);
    return log.finish();
  }

  int presets_resolve() {
    CheckLog log("ocean_surface.inputs.presets_resolve");
    for (const PresetRow& row : kReferencePresets) {
      os::SeaInputs inputs;
      inputs.sea_state = row.sea_state;
      os::SeaParameters parameters{};
      const std::string label = "sea state " + std::to_string(row.sea_state);
      if (!log.status_ok(label + " resolve", os::resolve_sea_parameters(inputs, parameters))) {
        continue;
      }
      log.equal(label + " sea_state", parameters.sea_state, row.sea_state);
      check_sea(log, label, parameters, {row.hs_m, row.tp_s, 3.3, 10.0, row.wind_speed_mps});
    }
    return log.finish();
  }

  int overrides_apply() {
    CheckLog log("ocean_surface.inputs.overrides_apply");
    const PresetRow& preset = reference_preset(5);
    const ExpectedSea base{preset.hs_m, preset.tp_s, 3.3, 10.0, preset.wind_speed_mps};

    struct OverrideCase {
      std::string label;
      std::function<void(os::SeaOverrides&)> apply;
      ExpectedSea expected;
    };
    const std::vector<OverrideCase> cases = {
        {"none", [](os::SeaOverrides&) {}, base},
        {"hs_m 2.2",
         [](os::SeaOverrides& overrides) { overrides.hs_m = 2.2; },
         {2.2, base.tp_s, base.gamma, base.spreading_s_max, base.wind_speed_mps}},
        {"tp_s 9.5",
         [](os::SeaOverrides& overrides) { overrides.tp_s = 9.5; },
         {base.hs_m, 9.5, base.gamma, base.spreading_s_max, base.wind_speed_mps}},
        {"gamma 1 (Pierson-Moskowitz)",
         [](os::SeaOverrides& overrides) { overrides.gamma = 1.0; },
         {base.hs_m, base.tp_s, 1.0, base.spreading_s_max, base.wind_speed_mps}},
        {"gamma 7",
         [](os::SeaOverrides& overrides) { overrides.gamma = 7.0; },
         {base.hs_m, base.tp_s, 7.0, base.spreading_s_max, base.wind_speed_mps}},
        {"spreading_s_max 25",
         [](os::SeaOverrides& overrides) { overrides.spreading_s_max = 25.0; },
         {base.hs_m, base.tp_s, base.gamma, 25.0, base.wind_speed_mps}},
        {"wind_speed_mps 3 (no effect on Hs or Tp)",
         [](os::SeaOverrides& overrides) { overrides.wind_speed_mps = 3.0; },
         {base.hs_m, base.tp_s, base.gamma, base.spreading_s_max, 3.0}},
        {"all",
         [](os::SeaOverrides& overrides) {
           overrides.hs_m = 4.4;
           overrides.tp_s = 11.0;
           overrides.gamma = 2.0;
           overrides.spreading_s_max = 75.0;
           overrides.wind_speed_mps = 40.0;
         },
         {4.4, 11.0, 2.0, 75.0, 40.0}},
    };

    for (const OverrideCase& entry : cases) {
      os::SeaInputs inputs;
      inputs.sea_state = 5;
      entry.apply(inputs.overrides);
      os::SeaParameters parameters{};
      const std::string label = "sea state 5, override " + entry.label;
      if (!log.status_ok(label + " resolve", os::resolve_sea_parameters(inputs, parameters))) {
        continue;
      }
      check_sea(log, label, parameters, entry.expected);
    }
    return log.finish();
  }

  // Expected direction from exact degree arithmetic: remainder(deg, 360) is exact, then
  // -180 maps to +180, then one conversion to radians.
  double expected_direction_rad(double direction_deg) {
    double wrapped_deg = std::remainder(direction_deg, 360.0);
    if (wrapped_deg == -180.0) {
      wrapped_deg = 180.0;
    }
    return wrapped_deg * (kPi / 180.0);
  }

  int direction_wraps() {
    CheckLog log("ocean_surface.inputs.direction_wraps");
    for (double direction_deg : {0.0,
                                 30.0,
                                 90.0,
                                 -90.0,
                                 179.999,
                                 -179.999,
                                 180.0,
                                 -180.0,
                                 270.0,
                                 360.0,
                                 540.0,
                                 -540.0,
                                 725.0,
                                 -725.0,
                                 1.0e6}) {
      os::SeaInputs inputs;
      inputs.direction_deg = direction_deg;
      os::SeaParameters parameters{};
      const std::string label = "direction_deg " + format(direction_deg, 9);
      if (!log.status_ok(label + " resolve", os::resolve_sea_parameters(inputs, parameters))) {
        continue;
      }
      // The conversion rounding grows with the unwrapped angle (about 1e-12 rad at 1e6 deg).
      const double tolerance_rad = 1e-12 + 1e-15 * std::abs(direction_deg);
      const double expected_rad = expected_direction_rad(direction_deg);
      log.near_abs(label + " direction_rad (difference wrapped to [-pi, pi])",
                   std::remainder(parameters.direction_rad - expected_rad, kTwoPi),
                   0.0,
                   tolerance_rad);
      log.is_true(label + " direction_rad in (-pi, pi]",
                  parameters.direction_rad > -kPi && parameters.direction_rad <= kPi,
                  format(parameters.direction_rad, 17));
    }
    return log.finish();
  }

  int pass_through() {
    CheckLog log("ocean_surface.inputs.pass_through");
    os::SeaInputs inputs;
    inputs.epoch_gps_ns = 1400000000000000000LL;
    inputs.seed = 0xFEDCBA9876543210ULL;
    inputs.sea_state = 4;
    inputs.current_mps[0] = 0.3;
    inputs.current_mps[1] = -0.2;
    inputs.choppiness = 0.5;
    inputs.second_order.enabled = false;
    inputs.second_order.rank = 37;
    inputs.mean_level_m = -1.25;
    inputs.region.center_m[0] = 100.0;
    inputs.region.center_m[1] = -50.0;
    inputs.region.extent_m[0] = 3000.0;
    inputs.region.extent_m[1] = 1500.0;
    inputs.region.spacing_m = 0.5;
    inputs.cascade = {{2000.0, 1024}, {79.0, 512}};

    os::SeaParameters parameters{};
    if (!log.status_ok("resolve", os::resolve_sea_parameters(inputs, parameters))) {
      return log.finish();
    }
    log.equal("epoch_gps_ns", parameters.epoch_gps_ns, inputs.epoch_gps_ns);
    log.is_true("seed", parameters.seed == inputs.seed, std::to_string(parameters.seed));
    log.equal("sea_state", parameters.sea_state, 4);
    log.same("current x", parameters.current_mps[0], 0.3);
    log.same("current y", parameters.current_mps[1], -0.2);
    log.same("choppiness", parameters.choppiness, 0.5);
    log.same("mean_level_m", parameters.mean_level_m, -1.25);
    log.same("region center x", parameters.region.center_m[0], 100.0);
    log.same("region center y", parameters.region.center_m[1], -50.0);
    log.same("region extent x", parameters.region.extent_m[0], 3000.0);
    log.same("region extent y", parameters.region.extent_m[1], 1500.0);
    log.same("region spacing_m", parameters.region.spacing_m, 0.5);
    if (log.equal("cascade size", static_cast<std::int64_t>(parameters.cascade.size()), 2)) {
      log.same("cascade[0] size_m", parameters.cascade[0].size_m, 2000.0);
      log.equal("cascade[0] n", parameters.cascade[0].n, 1024);
      log.same("cascade[1] size_m", parameters.cascade[1].size_m, 79.0);
      log.equal("cascade[1] n", parameters.cascade[1].n, 512);
    }
    log.is_true("second_order.enabled (false)", !parameters.second_order.enabled);
    log.equal("second_order.rank", parameters.second_order.rank, 37);
    return log.finish();
  }

  // ---- Range checks: one ctest per field, each boundary checked just outside and just inside ----

  struct RangeCase {
    std::string label;
    std::function<void(os::SeaInputs&)> edit;
    bool rejected;
  };

  // A rejected case must return invalid_argument with a message naming field_name; an
  // accepted case must resolve.
  int check_range(const std::string& test_name,
                  const std::string& field_name,
                  const std::vector<RangeCase>& cases) {
    CheckLog log(test_name);
    for (const RangeCase& entry : cases) {
      os::SeaInputs inputs;
      entry.edit(inputs);
      os::SeaParameters parameters{};
      const curf::Status status = os::resolve_sea_parameters(inputs, parameters);
      if (!entry.rejected) {
        log.status_ok(entry.label + " accepted", status);
        continue;
      }
      const curf::StatusCode expected = curf::StatusCode::invalid_argument;
      if (log.status_code(entry.label + " rejected", status, expected)) {
        const std::string message = status.message != nullptr ? status.message : "";
        log.is_true(entry.label + " message names " + field_name,
                    message.find(field_name) != std::string::npos,
                    "\"" + message + "\"");
      }
    }
    return log.finish();
  }

  // Cases for an optional override with range [low, high], both inclusive (or low exclusive).
  std::vector<RangeCase> override_cases(std::optional<double> os::SeaOverrides::*field,
                                        double low,
                                        bool low_inclusive,
                                        double high,
                                        double inside_low) {
    const auto set = [field](double value) {
      return [field, value](os::SeaInputs& inputs) { inputs.overrides.*field = value; };
    };
    std::vector<RangeCase> cases = {
        {"high " + format(high, 17), set(high), false},
        {"just above high " + format(above(high), 17), set(above(high)), true},
        {"inside low " + format(inside_low, 17), set(inside_low), false},
        {"NaN", set(kNaN), true},
        {"+inf", set(kInfinity), true},
        {"-inf", set(-kInfinity), true},
        {"-1", set(-1.0), true},
    };
    if (low_inclusive) {
      cases.push_back({"just below low " + format(below(low), 17), set(below(low)), true});
    } else {
      cases.push_back({"low " + format(low, 17) + " (excluded)", set(low), true});
      cases.push_back({"-0 (excluded)", set(-0.0), true});
    }
    return cases;
  }

  int rejects_sea_state() {
    const auto set = [](int sea_state) {
      return [sea_state](os::SeaInputs& inputs) { inputs.sea_state = sea_state; };
    };
    return check_range("ocean_surface.inputs.rejects_sea_state",
                       "sea_state",
                       {{"-1", set(-1), true},
                        {"0", set(0), false},
                        {"9", set(9), false},
                        {"10", set(10), true},
                        {"INT_MIN", set(INT_MIN), true},
                        {"INT_MAX", set(INT_MAX), true}});
  }

  int rejects_hs() {
    return check_range("ocean_surface.inputs.rejects_hs",
                       "hs_m",
                       override_cases(&os::SeaOverrides::hs_m, 0.0, false, 30.0, kSmallestNormal));
  }

  int rejects_tp() {
    return check_range("ocean_surface.inputs.rejects_tp",
                       "tp_s",
                       override_cases(&os::SeaOverrides::tp_s, 1.0, true, 30.0, 1.0));
  }

  int rejects_gamma() {
    return check_range("ocean_surface.inputs.rejects_gamma",
                       "gamma",
                       override_cases(&os::SeaOverrides::gamma, 1.0, true, 10.0, 1.0));
  }

  int rejects_spreading_s_max() {
    return check_range("ocean_surface.inputs.rejects_spreading_s_max",
                       "spreading_s_max",
                       override_cases(&os::SeaOverrides::spreading_s_max, 1.0, true, 100.0, 1.0));
  }

  int rejects_wind_speed() {
    return check_range("ocean_surface.inputs.rejects_wind_speed",
                       "wind_speed_mps",
                       override_cases(&os::SeaOverrides::wind_speed_mps, 0.0, true, 60.0, 0.0));
  }

  int rejects_direction() {
    const auto set = [](double direction_deg) {
      return [direction_deg](os::SeaInputs& inputs) { inputs.direction_deg = direction_deg; };
    };
    return check_range("ocean_surface.inputs.rejects_direction",
                       "direction_deg",
                       {{"NaN", set(kNaN), true},
                        {"+inf", set(kInfinity), true},
                        {"-inf", set(-kInfinity), true},
                        {"-1e6", set(-1.0e6), false},
                        {"1e6", set(1.0e6), false},
                        {"largest finite", set(std::numeric_limits<double>::max()), false}});
  }

  int rejects_current() {
    const auto set = [](double x_mps, double y_mps) {
      return [x_mps, y_mps](os::SeaInputs& inputs) {
        inputs.current_mps[0] = x_mps;
        inputs.current_mps[1] = y_mps;
      };
    };
    return check_range("ocean_surface.inputs.rejects_current",
                       "current_mps",
                       {{"(5, 0)", set(5.0, 0.0), false},
                        {"(0, -5)", set(0.0, -5.0), false},
                        {"(3, 4), |U| = 5", set(3.0, 4.0), false},
                        {"(-3, -4), |U| = 5", set(-3.0, -4.0), false},
                        {"(just above 5, 0)", set(above(5.0), 0.0), true},
                        {"(0, just below -5)", set(0.0, below(-5.0)), true},
                        {"(3, 4.0000001)", set(3.0, 4.0000001), true},
                        {"(4, 4), |U| = 5.66", set(4.0, 4.0), true},
                        {"(1e200, 0)", set(1.0e200, 0.0), true},
                        {"(NaN, 0)", set(kNaN, 0.0), true},
                        {"(0, +inf)", set(0.0, kInfinity), true}});
  }

  int rejects_choppiness() {
    const auto set = [](double choppiness) {
      return [choppiness](os::SeaInputs& inputs) { inputs.choppiness = choppiness; };
    };
    return check_range("ocean_surface.inputs.rejects_choppiness",
                       "choppiness",
                       {{"0", set(0.0), false},
                        {"1", set(1.0), false},
                        {"just below 0", set(below(0.0)), true},
                        {"just above 1", set(above(1.0)), true},
                        {"1.0001", set(1.0001), true},
                        {"2", set(2.0), true},
                        {"NaN", set(kNaN), true},
                        {"+inf", set(kInfinity), true}});
  }

  int rejects_mean_level() {
    const auto set = [](double mean_level_m) {
      return [mean_level_m](os::SeaInputs& inputs) { inputs.mean_level_m = mean_level_m; };
    };
    return check_range("ocean_surface.inputs.rejects_mean_level",
                       "mean_level_m",
                       {{"-1e4", set(-1.0e4), false},
                        {"1e4", set(1.0e4), false},
                        {"NaN", set(kNaN), true},
                        {"+inf", set(kInfinity), true},
                        {"-inf", set(-kInfinity), true}});
  }

  int rejects_region_extent() {
    const auto set = [](int axis, double extent_m) {
      return [axis, extent_m](os::SeaInputs& inputs) { inputs.region.extent_m[axis] = extent_m; };
    };
    return check_range("ocean_surface.inputs.rejects_region_extent",
                       "extent_m",
                       {{"x 100000", set(0, 1.0e5), false},
                        {"y 100000", set(1, 1.0e5), false},
                        {"x 0.001", set(0, 0.001), false},
                        {"x 0", set(0, 0.0), true},
                        {"y 0", set(1, 0.0), true},
                        {"x -1", set(0, -1.0), true},
                        {"x just above 100000", set(0, above(1.0e5)), true},
                        {"y just above 100000", set(1, above(1.0e5)), true},
                        {"y NaN", set(1, kNaN), true},
                        {"x +inf", set(0, kInfinity), true}});
  }

  int rejects_region_spacing() {
    const auto set = [](double spacing_m) {
      return [spacing_m](os::SeaInputs& inputs) { inputs.region.spacing_m = spacing_m; };
    };
    return check_range("ocean_surface.inputs.rejects_region_spacing",
                       "spacing_m",
                       {{"100", set(100.0), false},
                        {"0.001", set(0.001), false},
                        {"0", set(0.0), true},
                        {"-0.25", set(-0.25), true},
                        {"just above 100", set(above(100.0)), true},
                        {"NaN", set(kNaN), true},
                        {"+inf", set(kInfinity), true}});
  }

  int rejects_region_center() {
    const auto set = [](int axis, double center_m) {
      return [axis, center_m](os::SeaInputs& inputs) { inputs.region.center_m[axis] = center_m; };
    };
    return check_range("ocean_surface.inputs.rejects_region_center",
                       "center_m",
                       {{"x -1e6", set(0, -1.0e6), false},
                        {"y 1e6", set(1, 1.0e6), false},
                        {"x NaN", set(0, kNaN), true},
                        {"y +inf", set(1, kInfinity), true}});
  }

  // second_order.rank is an integer in 1..64.
  int rejects_second_order_rank() {
    const auto set = [](int rank) {
      return [rank](os::SeaInputs& inputs) { inputs.second_order.rank = rank; };
    };
    return check_range("ocean_surface.inputs.rejects_second_order_rank",
                       "rank",
                       {{"1", set(1), false},
                        {"8", set(8), false},
                        {"64", set(64), false},
                        {"0", set(0), true},
                        {"65", set(65), true},
                        {"-8", set(-8), true},
                        {"INT_MAX", set(INT_MAX), true},
                        {"INT_MIN", set(INT_MIN), true}});
  }

  int rejects_cascade_tile() {
    const auto set = [](double size_m, int n) {
      return [size_m, n](os::SeaInputs& inputs) { inputs.cascade = {{2000.0, 1024}, {size_m, n}}; };
    };
    return check_range("ocean_surface.inputs.rejects_cascade_tile",
                       "cascade",
                       {{"n 16", set(79.0, 16), false},
                        {"n 4096", set(79.0, 4096), false},
                        {"n 512", set(79.0, 512), false},
                        {"n 15 (odd)", set(79.0, 15), true},
                        {"n 17 (odd)", set(79.0, 17), true},
                        {"n 1023 (odd)", set(79.0, 1023), true},
                        {"n 14 (below 16)", set(79.0, 14), true},
                        {"n 4098 (above 4096)", set(79.0, 4098), true},
                        {"n 0", set(79.0, 0), true},
                        {"n -512", set(79.0, -512), true},
                        {"size_m 0", set(0.0, 512), true},
                        {"size_m -79", set(-79.0, 512), true},
                        {"size_m NaN", set(kNaN, 512), true},
                        {"size_m +inf", set(kInfinity, 512), true}});
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"presets_match_reference_table", presets_match_reference_table},
      {"defaults", defaults},
      {"presets_resolve", presets_resolve},
      {"overrides_apply", overrides_apply},
      {"direction_wraps", direction_wraps},
      {"pass_through", pass_through},
      {"rejects_sea_state", rejects_sea_state},
      {"rejects_hs", rejects_hs},
      {"rejects_tp", rejects_tp},
      {"rejects_gamma", rejects_gamma},
      {"rejects_spreading_s_max", rejects_spreading_s_max},
      {"rejects_wind_speed", rejects_wind_speed},
      {"rejects_direction", rejects_direction},
      {"rejects_current", rejects_current},
      {"rejects_choppiness", rejects_choppiness},
      {"rejects_mean_level", rejects_mean_level},
      {"rejects_region_extent", rejects_region_extent},
      {"rejects_region_spacing", rejects_region_spacing},
      {"rejects_region_center", rejects_region_center},
      {"rejects_cascade_tile", rejects_cascade_tile},
      {"rejects_second_order_rank", rejects_second_order_rank},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::cerr << "usage: curf_ocean_surface_inputs_test <check>\n";
    return 2;
  }
  return found->second();
}
