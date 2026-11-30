// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Checks of the curf.ocean_surface.sea environment model
// (docs/reference/simulation/plugins/ocean_surface.md), created by the registered factory of the
// built plug-in from YAML parameters: the factory and its rejections, grid() against SeaSurface at
// the mapped absolute time, sample() against grid(), sample() against the exact modal sum, the time
// mapping under block-epoch changes, tensor validation, the default and automatic cascades, and the
// wind-speed log. sample() takes device time tables after reserve_samples(); the checks of the
// displacement, Jacobian, divergence and wind fields and of the band limit are in
// sampling_fields_test.cpp and sampling_band_limit_test.cpp. Arguments: the check name and the
// absolute path of the plug-in; ctest registers each check as ocean_surface.model.<check>.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "cascade/cascade_plan.hpp"
#include "model_support.hpp"
#include "sampling/sea_surface.hpp"
#include "spectrum/sea_inputs.hpp"
#include "surface_support.hpp"
#include "test_support.hpp"
#include "tile_support.hpp"

namespace {

  namespace os = curf::ocean_surface;
  namespace support = ocean_surface_test;
  using support::CheckLog;
  using support::EnvironmentField;
  using support::format;
  using support::index_of;
  using support::Position;
  using support::SurfaceField;
  using support::TileField;

  // Tolerances.
  constexpr double kRmsBoundRelative = 0.01;     // of the elevation RMS
  constexpr double kZScoreBound = 5.0;           // mean-square error vs the spline model
  constexpr double kFloatFloorRelative = 2e-5;   // FP32 floor of an RMS error, of the field RMS
  constexpr double kGaussianBound = 6.0;         // largest error, in conditional deviations
  constexpr double kFloatBudgetRelative = 3e-5;  // one FP32 evaluation, of the field scale
  constexpr double kNewtonTolerance_m = 1e-9;    // the exact oracle's converged residual

  constexpr int kInterpolationNodes = 12;  // Gauss-Legendre nodes per cell axis
  constexpr int kExactPointCount = 2000;
  constexpr int kChoppyExactPointCount = 400;
  constexpr int kRoundingPointCount = 64;
  constexpr int kNewtonStepLimit = 40;

  constexpr std::int64_t kModelEpoch_ns = 1400000000000000000;
  constexpr std::int64_t kSecond_ns = 1000000000;
  constexpr double kTime_s = 37.25;

  // Not aligned to either tile grid of the two-tile cascade (spacings 2.148 m and 0.380 m).
  const curf::GridSpec kGrid{{-40.3, 913.1}, {0.37, 0.41}, 96, 80};

  std::string plugin_path;

  // ---- Cases ----

  // The two-tile sea (surface_support.hpp two_tile_case), as model inputs.
  os::SeaInputs two_tile_inputs(double choppiness, bool second_order) {
    os::SeaInputs inputs;
    inputs.epoch_gps_ns = kModelEpoch_ns;
    inputs.seed = 21;
    inputs.sea_state = 4;
    inputs.direction_deg = 30.0;
    inputs.current_mps[0] = 0.4;
    inputs.current_mps[1] = -0.2;
    inputs.choppiness = choppiness;
    inputs.mean_level_m = 0.7;
    inputs.region.center_m[0] = 0.0;
    inputs.region.center_m[1] = 0.0;
    inputs.region.extent_m[0] = 1000.0;
    inputs.region.extent_m[1] = 1000.0;
    inputs.region.spacing_m = 0.7;
    inputs.cascade = {{1100.0, 512}, {97.3, 256}};
    inputs.second_order.enabled = second_order;
    return inputs;
  }

  // A small automatic plan: sea state 3 over 300 m at 1 m.
  os::SeaInputs automatic_inputs() {
    os::SeaInputs inputs = two_tile_inputs(1.0, true);
    inputs.sea_state = 3;
    inputs.mean_level_m = 0.0;
    inputs.region.extent_m[0] = 300.0;
    inputs.region.extent_m[1] = 300.0;
    inputs.region.spacing_m = 1.0;
    inputs.cascade.clear();
    return inputs;
  }

  // A complete parameter set with empty overrides and cascade.
  const char kCompleteYaml[] =
      "epoch_gps_ns: 1400000000000000000\n"
      "seed: 7\n"
      "sea_state: 4\n"
      "direction_deg: 30.0\n"
      "current_mps: [0.3, 0.0]\n"
      "choppiness: 1.0\n"
      "overrides: {}\n"
      "region: {center_m: [0.0, 0.0], extent_m: [2000.0, 2000.0], spacing_m: 0.25}\n"
      "cascade: []\n";

  // ---- Setup ----

  struct ModelSetup {
    support::ModelRuntime runtime;
    support::SeaModelPlugin plugin;
  };

  bool start(CheckLog& log, ModelSetup& setup) {
    return setup.runtime.create(log) && setup.plugin.load(log, plugin_path);
  }

  bool create_model(CheckLog& log,
                    ModelSetup& setup,
                    const std::string& yaml,
                    support::CreatedModel& model) {
    const support::CreateOutcome outcome = setup.plugin.create(yaml, model);
    if (!outcome.normalized || !curf::is_ok(outcome.status)) {
      log.is_true("create the model", false, outcome.detail() + "\n" + yaml);
      return false;
    }
    return log.is_true("the created model is an IEnvironmentModel", model.environment() != nullptr);
  }

  // Create, prepare, lease the workspace and reserve the sampling capacity (reserve_samples
  // is called once, after prepare and before any sample).
  bool create_prepared(CheckLog& log,
                       ModelSetup& setup,
                       const std::string& yaml,
                       support::CreatedModel& model,
                       const curf::EnvSampleCapacity& capacity = support::default_capacity()) {
    return create_model(log, setup, yaml, model) &&
           support::quiet_status_ok(log,
                                    "prepare",
                                    model.handle.object->prepare(setup.runtime.run_context())) &&
           setup.runtime.lease_workspace(log, *model.handle.object) &&
           support::reserve_samples(log, *model.environment(), setup.runtime, capacity);
  }

  // Every field sample() returns, support::kEnvironmentFields first.
  std::vector<EnvironmentField> sampled_fields() {
    std::vector<EnvironmentField> fields(support::kEnvironmentFields.begin(),
                                         support::kEnvironmentFields.end());
    fields.push_back(support::kDivergenceField);
    fields.push_back(support::kWindField);
    return fields;
  }

  bool reference_surface(CheckLog& log,
                         const os::SeaInputs& inputs,
                         cudaStream_t stream,
                         os::SeaParameters& parameters,
                         os::SeaSurface& surface) {
    return support::quiet_status_ok(log,
                                    "resolve_sea_parameters",
                                    os::resolve_sea_parameters(inputs, parameters)) &&
           support::create_surface(log, surface, parameters, stream);
  }

  std::size_t count_differing(const std::vector<float>& first, const std::vector<float>& second) {
    std::size_t differing = 0;
    for (std::size_t index = 0; index < std::min(first.size(), second.size()); ++index) {
      differing += std::memcmp(&first[index], &second[index], sizeof(float)) != 0 ? 1 : 0;
    }
    return differing;
  }

  // A call epoch and offset, and the absolute time (s since the model epoch) they name.
  struct CallTime {
    std::string name;
    curf::Epoch epoch;
    double t_s;
  };

  // ---- 1. The factory ----

  // A configuration that must fail with invalid_argument, at the schema or the factory, with a
  // message naming the field (any message when field is empty), and leave no model.
  void expect_rejected(CheckLog& log,
                       ModelSetup& setup,
                       const std::string& what,
                       const std::string& yaml,
                       const std::string& field) {
    support::CreatedModel model;
    const support::CreateOutcome outcome = setup.plugin.create(yaml, model);
    const std::string stage = outcome.normalized ? "factory" : "schema";
    const std::string text = outcome.detail();
    log.status_code(what + " (rejected at the " + stage + ")",
                    outcome.status,
                    curf::StatusCode::invalid_argument);
    if (field.empty()) {
      log.is_true(what + ": the message is not empty",
                  outcome.status.message != nullptr && outcome.status.message[0] != '\0',
                  text);
    } else {
      log.is_true(what + ": the message names " + field,
                  text.find(field) != std::string::npos,
                  text);
    }
    log.is_true(what + ": no model is created", model.handle.object == nullptr);
  }

  std::string replaced(std::string text, const std::string& from, const std::string& to) {
    const std::size_t position = text.find(from);
    if (position != std::string::npos) {
      text.replace(position, from.size(), to);
    }
    return text;
  }

  int factory() {
    CheckLog log("ocean_surface.model.factory");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }

    const curf::ModelInfo& registered = setup.plugin.registration().info;
    log.is_true("registered type name",
                std::strcmp(registered.type_name, support::kSeaModelName) == 0,
                registered.type_name);
    log.is_true("registered interface IEnvironmentModel 1.0",
                std::strcmp(registered.interface_id, "IEnvironmentModel") == 0 &&
                    registered.interface_major == 1 && registered.interface_minor == 0,
                std::string(registered.interface_id) + " " +
                    std::to_string(registered.interface_major) + "." +
                    std::to_string(registered.interface_minor));
    log.equal("registered capabilities", registered.capabilities, support::kSeaModelFields);

    struct ValidCase {
      std::string name;
      std::string yaml;
      bool prepare;
    };
    support::YamlKeys no_cascade_key;
    no_cascade_key.cascade = false;
    support::YamlKeys no_second_order_key;
    no_second_order_key.second_order = false;
    // The defaults and kCompleteYaml are 2 km at 0.25 m; only `defaults` prepares one.
    const std::vector<ValidCase> cases{
        {"empty params (defaults)", "{}\n", false},
        {"a complete parameter set", kCompleteYaml, false},
        {"explicit cascade, second order on", support::sea_yaml(two_tile_inputs(1.0, true)), true},
        {"explicit cascade, second order off",
         support::sea_yaml(two_tile_inputs(1.0, false)),
         true},
        {"second_order omitted",
         support::sea_yaml(two_tile_inputs(0.5, true), no_second_order_key),
         false},
        {"empty cascade (automatic)", support::sea_yaml(automatic_inputs()), true},
        {"cascade omitted (automatic)",
         support::sea_yaml(automatic_inputs(), no_cascade_key),
         true},
    };
    for (const ValidCase& valid : cases) {
      support::CreatedModel model;
      if (!create_model(log, setup, valid.yaml, model)) {
        continue;
      }
      const curf::ModelInfo info = model.handle.object->info();
      log.is_true(
          valid.name + ": info() matches the registration",
          std::strcmp(info.type_name, registered.type_name) == 0 &&
              std::strcmp(info.interface_id, registered.interface_id) == 0 &&
              info.interface_major == registered.interface_major &&
              info.interface_minor == registered.interface_minor &&
              info.capabilities == registered.capabilities,
          std::string(info.type_name) + ", reuse " + std::to_string(static_cast<int>(info.reuse)));
      log.equal(valid.name + ": info().capabilities", info.capabilities, support::kSeaModelFields);
      log.equal(valid.name + ": fields()", model.environment()->fields(), support::kSeaModelFields);
      if (valid.prepare) {
        log.status_ok(valid.name + ": prepare",
                      model.handle.object->prepare(setup.runtime.run_context()));
      }
    }

    // Prepare once: a second prepare fails and leaves the prepared model as it was.
    {
      support::CreatedModel model;
      const curf::GridSpec grid{{-8.0, 3.0}, {0.5, 0.5}, 24, 16};
      const EnvironmentField& elevation = support::kEnvironmentFields[0];
      std::vector<float> before;
      std::vector<float> after;
      if (create_prepared(log, setup, support::sea_yaml(two_tile_inputs(1.0, false)), model) &&
          support::model_grid(log,
                              *model.environment(),
                              setup.runtime,
                              elevation,
                              grid,
                              {kModelEpoch_ns},
                              kTime_s,
                              before)) {
        const curf::Status second = model.handle.object->prepare(setup.runtime.run_context());
        log.is_true("a second prepare fails",
                    second.code != curf::StatusCode::ok,
                    "status " + std::to_string(static_cast<int>(second.code)) + " (" +
                        (second.message != nullptr ? second.message : "") + ")");
        if (support::model_grid(log,
                                *model.environment(),
                                setup.runtime,
                                elevation,
                                grid,
                                {kModelEpoch_ns},
                                kTime_s,
                                after)) {
          support::same_floats(log, "grid after the failed second prepare", after, before);
        }
      }
    }

    // Rejections: each names its field; unknown keys are named too.
    const std::string base = support::sea_yaml(two_tile_inputs(1.0, true));
    const auto with = [&](double choppiness) {
      return support::sea_yaml(two_tile_inputs(choppiness, true));
    };
    expect_rejected(log, setup, "choppiness 1.5", with(1.5), "choppiness");
    expect_rejected(log, setup, "choppiness -0.25", with(-0.25), "choppiness");
    expect_rejected(log,
                    setup,
                    "choppiness next above 1",
                    with(std::nextafter(1.0, 2.0)),
                    "choppiness");
    expect_rejected(log,
                    setup,
                    "sea_state 10",
                    replaced(base, "sea_state: 4", "sea_state: 10"),
                    "sea_state");
    expect_rejected(log,
                    setup,
                    "sea_state not a number",
                    replaced(base, "sea_state: 4", "sea_state: four"),
                    "sea_state");
    expect_rejected(log,
                    setup,
                    "overrides.hs_m 0",
                    replaced(base, "overrides: {}", "overrides: {hs_m: 0.0}"),
                    "hs_m");
    expect_rejected(log,
                    setup,
                    "cascade n 513 (odd)",
                    replaced(base, "n: 512", "n: 513"),
                    "cascade");
    expect_rejected(log, setup, "cascade n 15", replaced(base, "n: 256", "n: 15"), "cascade");
    expect_rejected(log,
                    setup,
                    "second_order.rank 0",
                    replaced(base, "rank: 8", "rank: 0"),
                    "rank");
    expect_rejected(log,
                    setup,
                    "second_order.rank 65",
                    replaced(base, "rank: 8", "rank: 65"),
                    "rank");
    expect_rejected(log,
                    setup,
                    "second_order.rank 2.5 (not an integer)",
                    replaced(base, "rank: 8", "rank: 2.5"),
                    "rank");
    // Keys that second_order does not accept are rejected as unknown keys.
    expect_rejected(log,
                    setup,
                    "removed key second_order.energy_fraction",
                    replaced(base, "rank: 8", "rank: 8, energy_fraction: 0.995"),
                    "energy_fraction");
    expect_rejected(log,
                    setup,
                    "removed key second_order.max_modes",
                    replaced(base, "rank: 8", "rank: 8, max_modes: 32768"),
                    "max_modes");
    expect_rejected(log,
                    setup,
                    "removed key second_order.method",
                    replaced(base, "rank: 8", "rank: 8, method: low_rank"),
                    "method");
    expect_rejected(log,
                    setup,
                    "region.spacing_m 0",
                    replaced(base, "spacing_m: 0.7", "spacing_m: 0.0"),
                    "spacing_m");
    expect_rejected(log, setup, "unknown key sea_stat", base + "sea_stat: 4\n", "sea_stat");
    expect_rejected(log,
                    setup,
                    "unknown key overrides.significant_height_m",
                    replaced(base, "overrides: {}", "overrides: {significant_height_m: 2.0}"),
                    "significant_height_m");
    expect_rejected(log,
                    setup,
                    "unknown key second_order.mode_count",
                    replaced(base, "rank: 8", "mode_count: 100"),
                    "mode_count");
    // Valid tiles, but the fine tile's ceiling 0.6 pi 256 / 110 = 4.39 rad/m is below
    // k_max = pi / 0.7 = 4.49 rad/m, and 1100 / 110 is an integer: an invalid plan.
    expect_rejected(log,
                    setup,
                    "an invalid cascade plan",
                    replaced(base, "size_m: 97.3", "size_m: 110.0"),
                    "");
    return log.finish();
  }

  // ---- 2. grid() equals SeaSurface at the mapped absolute time ----

  std::vector<CallTime> exact_call_times() {
    return {
        {"model epoch, t 37.25 s", {kModelEpoch_ns}, kTime_s},
        {"epoch - 2 s, t 39.25 s", {kModelEpoch_ns - 2 * kSecond_ns}, 39.25},
        {"epoch + 4096 s, t 37.25 s", {kModelEpoch_ns + 4096 * kSecond_ns}, kTime_s},
        {"epoch + 0.5 s, t 1000 s", {kModelEpoch_ns + kSecond_ns / 2}, 1000.0},
    };
  }

  int grid_matches_surface() {
    CheckLog log("ocean_surface.model.grid_matches_surface");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }

    // Second order on at the default rank 8, off, and on at rank 3 (the YAML
    // second_order.rank reaches the surface).
    struct OrderCase {
      bool second_order;
      int rank;
      const char* name;
    };
    const std::array<OrderCase, 3> order_cases{OrderCase{true, 8, "second order on"},
                                               OrderCase{false, 8, "second order off"},
                                               OrderCase{true, 3, "second order on, rank 3"}};
    std::array<std::vector<float>, 3> elevation_by_order;
    for (std::size_t order_index = 0; order_index < order_cases.size(); ++order_index) {
      const OrderCase& order_case = order_cases[order_index];
      os::SeaInputs inputs = two_tile_inputs(1.0, order_case.second_order);
      inputs.second_order.rank = order_case.rank;
      const std::string order = order_case.name;
      support::CreatedModel model;
      os::SeaParameters parameters{};
      os::SeaSurface surface;
      if (!create_prepared(log, setup, support::sea_yaml(inputs), model) ||
          !reference_surface(log, inputs, setup.runtime.stream(), parameters, surface)) {
        return log.finish();
      }
      for (const CallTime& time : exact_call_times()) {
        const double absolute_s = support::model_time_s(kModelEpoch_ns, time.epoch, time.t_s);
        for (const EnvironmentField& field : support::kEnvironmentFields) {
          std::vector<float> measured;
          std::vector<float> expected;
          if (!support::model_grid(log,
                                   *model.environment(),
                                   setup.runtime,
                                   field,
                                   kGrid,
                                   time.epoch,
                                   time.t_s,
                                   measured) ||
              !support::surface_grid(log,
                                     surface,
                                     field,
                                     kGrid,
                                     absolute_s,
                                     setup.runtime.stream(),
                                     expected)) {
            return log.finish();
          }
          support::same_floats(log,
                               order + ", " + time.name + " (absolute " + format(absolute_s, 17) +
                                   " s), " + field.name + " vs SeaSurface",
                               measured,
                               expected);
          if (field.field == curf::kEnvElevation && time.epoch.gps_ns == kModelEpoch_ns) {
            elevation_by_order[order_index] = measured;
          }
        }
      }

      // The time is used: 37.25 s and 4133.25 s give different seas.
      std::vector<float> later;
      if (support::model_grid(log,
                              *model.environment(),
                              setup.runtime,
                              support::kEnvironmentFields[0],
                              kGrid,
                              {kModelEpoch_ns + 4096 * kSecond_ns},
                              kTime_s,
                              later)) {
        const double differing =
            static_cast<double>(count_differing(later, elevation_by_order[order_index]));
        log.at_least(order + ": fraction of elevations that differ between 37.25 s and 4133.25 s",
                     differing / static_cast<double>(later.size()),
                     0.5);
      }
    }

    // second_order reaches the surface: the correction changes the elevation, and so does its
    // rank.
    const double compared =
        static_cast<double>(std::max<std::size_t>(1, elevation_by_order[0].size()));
    log.at_least(
        "fraction of elevations that differ between second order on and off",
        static_cast<double>(count_differing(elevation_by_order[0], elevation_by_order[1])) /
            compared,
        0.5);
    log.at_least(
        "fraction of elevations that differ between rank 8 and rank 3",
        static_cast<double>(count_differing(elevation_by_order[0], elevation_by_order[2])) /
            compared,
        0.5);
    return log.finish();
  }

  // ---- 3. sample() equals grid() ----

  // The anchor has bits below a float ulp, so a model that rounds it to FP32 misplaces every
  // point. z is ignored.
  const std::array<double, 3> kAnchor{1024.0 + 0x1p-16, -2048.0 - 0x1p-15, 7.5};
  constexpr double kPointOffsetX_m = -37.5;
  constexpr double kPointOffsetY_m = 12.25;
  constexpr double kPointSpacingX_m = 0.75;
  constexpr double kPointSpacingY_m = 0.5;
  constexpr int kPointColumns = 48;
  constexpr int kPointRows = 40;

  // The grid whose nodes are the anchored points: every position is exact in FP64.
  curf::GridSpec anchored_grid() {
    return {{kAnchor[0] + kPointOffsetX_m, kAnchor[1] + kPointOffsetY_m},
            {kPointSpacingX_m, kPointSpacingY_m},
            kPointColumns,
            kPointRows};
  }

  // The grid nodes as anchored points, in a fixed shuffled order; node[n] is point n's node.
  support::PointQuery anchored_points(std::vector<std::size_t>& node) {
    const std::size_t count = static_cast<std::size_t>(kPointColumns) * kPointRows;
    node.resize(count);
    for (std::size_t index = 0; index < count; ++index) {
      node[index] = index;
    }
    support::SplitMix64 numbers(404);
    for (std::size_t index = count - 1; index > 0; --index) {
      std::swap(node[index], node[numbers.next() % (index + 1)]);
    }
    support::PointQuery query;
    query.anchor = kAnchor;
    for (std::size_t point = 0; point < count; ++point) {
      const int ix = static_cast<int>(node[point] % kPointColumns);
      const int iy = static_cast<int>(node[point] / kPointColumns);
      query.points.push_back({static_cast<float>(kPointOffsetX_m + ix * kPointSpacingX_m),
                              static_cast<float>(kPointOffsetY_m + iy * kPointSpacingY_m),
                              static_cast<float>(3.0 + 0.125 * (ix % 7))});
    }
    return query;
  }

  // sample() values against the grid() values of each point's node, time by time.
  void compare_with_grids(CheckLog& log,
                          const std::string& what,
                          const EnvironmentField& field,
                          const std::vector<float>& sampled,
                          const std::vector<std::size_t>& node,
                          const std::vector<int>& time_of_point,
                          const std::vector<std::vector<float>>& grids) {
    std::vector<float> expected(sampled.size(), 0.0F);
    for (std::size_t point = 0; point < node.size(); ++point) {
      for (int component = 0; component < field.components; ++component) {
        expected[point * field.components + component] =
            grids[time_of_point[point]][node[point] * field.components + component];
      }
    }
    support::same_floats(log, what, sampled, expected);
  }

  int sample_matches_grid() {
    CheckLog log("ocean_surface.model.sample_matches_grid");
    ModelSetup setup;
    support::CreatedModel model;
    if (!start(log, setup) ||
        !create_prepared(log, setup, support::sea_yaml(two_tile_inputs(1.0, true)), model)) {
      return log.finish();
    }
    const curf::IEnvironmentModel& sea = *model.environment();
    const auto grid_of = [&](const EnvironmentField& field,
                             const curf::GridSpec& spec,
                             curf::Epoch epoch,
                             double t_s,
                             std::vector<float>& host) {
      return support::model_grid(log, sea, setup.runtime, field, spec, epoch, t_s, host);
    };
    const curf::GridSpec grid = anchored_grid();
    std::vector<std::size_t> node;
    support::PointQuery query = anchored_points(node);

    // Three times at epoch + 4096 s: 37.25 s, 40.75 s and 37.25 s + 2^-20 s (absolute), the last
    // one FP64 step that FP32 cannot hold.
    const curf::Epoch epoch{kModelEpoch_ns + 4096 * kSecond_ns};
    const std::array<double, 3> times_s{kTime_s - 4096.0,
                                        kTime_s + 3.5 - 4096.0,
                                        kTime_s - 4096.0 + 0x1p-20};
    const std::array<std::string, 3> time_names{"37.25 s", "40.75 s", "37.25 s + 2^-20 s"};

    for (const EnvironmentField& field : sampled_fields()) {
      std::vector<std::vector<float>> grids(times_s.size());
      for (std::size_t time = 0; time < times_s.size(); ++time) {
        if (!grid_of(field, grid, epoch, times_s[time], grids[time])) {
          return log.finish();
        }
      }

      // One time for every point.
      for (std::size_t time = 0; time < times_s.size(); ++time) {
        query.times_s.assign(query.points.size(), times_s[time]);
        std::vector<float> sampled;
        if (!support::model_sample(log, sea, setup.runtime, field, query, epoch, sampled)) {
          return log.finish();
        }
        compare_with_grids(
            log,
            std::string(field.name) + ", every point at " + time_names[time] + " vs grid()",
            field,
            sampled,
            node,
            std::vector<int>(query.points.size(), static_cast<int>(time)),
            grids);
      }

      // Mixed times in one call, interleaved.
      std::vector<int> time_of_point(query.points.size());
      query.times_s.clear();
      for (std::size_t point = 0; point < query.points.size(); ++point) {
        time_of_point[point] = static_cast<int>((point * 7 + point / 5) % times_s.size());
        query.times_s.push_back(times_s[time_of_point[point]]);
      }
      std::vector<float> sampled;
      if (!support::model_sample(log, sea, setup.runtime, field, query, epoch, sampled)) {
        return log.finish();
      }
      compare_with_grids(log,
                         std::string(field.name) + ", three times in one call vs grid()",
                         field,
                         sampled,
                         node,
                         time_of_point,
                         grids);

      if (field.field == curf::kEnvElevation) {
        // The 2^-20 s step moves the sea, so the comparisons above see it.
        log.at_least("fraction of elevations that differ between 37.25 s and 37.25 s + 2^-20 s",
                     static_cast<double>(count_differing(grids[0], grids[2])) /
                         static_cast<double>(grids[0].size()),
                     0.1);
      }
    }

    // Arbitrary float offsets: the FP64 position is anchor + offset. A model that forms it in
    // FP32 may move the point by one FP32 rounding; the elevation then
    // moves by the slope times that, plus two FP32 evaluations.
    support::PointQuery random;
    random.anchor = kAnchor;
    support::SplitMix64 numbers(97);
    for (int point = 0; point < kRoundingPointCount; ++point) {
      random.points.push_back({static_cast<float>(400.0 * numbers.symmetric()),
                               static_cast<float>(400.0 * numbers.symmetric()),
                               static_cast<float>(numbers.symmetric())});
    }
    random.times_s.assign(random.points.size(), times_s[0]);
    std::vector<float> sampled;
    std::vector<float> anchored_elevation;
    if (!support::model_sample(log,
                               sea,
                               setup.runtime,
                               support::kEnvironmentFields[0],
                               random,
                               epoch,
                               sampled) ||
        !grid_of(support::kEnvironmentFields[0], grid, epoch, times_s[0], anchored_elevation)) {
      return log.finish();
    }
    double sum_squares = 0.0;
    for (const float value : anchored_elevation) {
      sum_squares += (value - 0.7) * (value - 0.7);
    }
    const double elevation_rms_m = std::sqrt(sum_squares / anchored_elevation.size());
    double worst = 0.0;
    std::size_t bitwise = 0;
    for (std::size_t point = 0; point < random.points.size(); ++point) {
      const Position position = random.position(point);
      const curf::GridSpec single{{position[0], position[1]}, {1.0, 1.0}, 1, 1};
      std::vector<float> elevation;
      std::vector<float> slope;
      if (!grid_of(support::kEnvironmentFields[0], single, epoch, times_s[0], elevation) ||
          !grid_of(support::kEnvironmentFields[1], single, epoch, times_s[0], slope)) {
        return log.finish();
      }
      double shift_m = 0.0;
      for (int axis = 0; axis < 2; ++axis) {
        shift_m = std::max(shift_m,
                           0x1p-23 * (std::abs(kAnchor[axis]) +
                                      std::abs(static_cast<double>(random.points[point][axis]))));
      }
      const double allowance_m = (std::abs(slope[0]) + std::abs(slope[1])) * shift_m +
                                 2.0 * kFloatBudgetRelative * elevation_rms_m;
      worst = support::worst_of(worst, std::abs(sampled[point] - elevation[0]) / allowance_m);
      bitwise += std::memcmp(&sampled[point], &elevation[0], sizeof(float)) == 0 ? 1 : 0;
    }
    log.at_most(
        "arbitrary offsets: largest |sample - grid| / (slope x FP32 position rounding + "
        "2 x 3e-5 RMS)",
        worst,
        1.0);
    log.note("arbitrary offsets: " + std::to_string(bitwise) + " of " +
             std::to_string(random.points.size()) + " bitwise equal to grid()");
    return log.finish();
  }

  // ---- 4. sample() against the exact modal sum ----

  // Points uniform over one coarse period (1100 m) in x and y, as float offsets from an anchor
  // with bits below a float ulp, so the coarse and fine cell positions are uniform.
  support::PointQuery period_points(int count, std::uint64_t seed) {
    support::PointQuery query;
    query.anchor = {550.0 + 0x1p-17, -275.0 + 0x1p-17, 0.0};
    support::SplitMix64 numbers(seed);
    for (int point = 0; point < count; ++point) {
      query.points.push_back({static_cast<float>(550.0 * numbers.symmetric()),
                              static_cast<float>(550.0 * numbers.symmetric()),
                              0.0F});
    }
    return query;
  }

  struct ExactSetup {
    os::SeaParameters parameters{};
    os::CascadePlan plan{};
    std::vector<support::Spectrum> h0_per_tile;
  };

  bool exact_setup(CheckLog& log, const os::SeaInputs& inputs, ExactSetup& exact) {
    return support::quiet_status_ok(log,
                                    "resolve_sea_parameters",
                                    os::resolve_sea_parameters(inputs, exact.parameters)) &&
           support::quiet_status_ok(log,
                                    "plan_cascade",
                                    os::plan_cascade(exact.parameters, exact.plan)) &&
           support::realize_plan(log, exact.parameters, exact.plan, exact.h0_per_tile);
  }

  int exact_sum() {
    CheckLog log("ocean_surface.model.exact_sum");
    const os::SeaInputs inputs = two_tile_inputs(0.0, false);
    ModelSetup setup;
    support::CreatedModel model;
    ExactSetup exact;
    if (!start(log, setup) || !create_prepared(log, setup, support::sea_yaml(inputs), model) ||
        !exact_setup(log, inputs, exact)) {
      return log.finish();
    }

    // Two times in one call, alternating.
    const std::array<double, 2> times_s{kTime_s, 1000.5};
    support::PointQuery query = period_points(kExactPointCount, 4242);
    for (std::size_t point = 0; point < query.points.size(); ++point) {
      query.times_s.push_back(times_s[point % 2]);
    }
    std::vector<float> sampled;
    if (!support::model_sample(log,
                               *model.environment(),
                               setup.runtime,
                               support::kEnvironmentFields[0],
                               query,
                               {kModelEpoch_ns},
                               sampled)) {
      return log.finish();
    }

    // The spline model of each time; half the points are at each.
    double predicted = 0.0;
    double spread_squared = 0.0;
    double largest_variance = 0.0;
    double variance_m2 = 0.0;
    std::vector<support::ExactSea> seas;
    seas.reserve(times_s.size());
    for (const double t_s : times_s) {
      seas.emplace_back(exact.parameters, exact.plan, exact.h0_per_tile, t_s);
      const support::InterpolationError error =
          support::cascade_interpolation_error(seas.back(),
                                               {TileField::elevation},
                                               kInterpolationNodes)[0];
      const double square_spread =
          3.0 * error.mean_variance_squared - error.mean_square * error.mean_square;
      predicted += 0.5 * error.mean_square;
      spread_squared += 0.5 * std::max(square_spread, 0.0);
      largest_variance = std::max(largest_variance, error.largest_variance);
      variance_m2 += 0.5 * support::modal_variance(seas.back(), TileField::elevation);
    }
    const double count = static_cast<double>(query.points.size());
    const double spread = std::sqrt(spread_squared / count);
    const double rms_m = std::sqrt(variance_m2);

    support::CompensatedSum squares;
    double largest_m = 0.0;
    for (std::size_t point = 0; point < query.points.size(); ++point) {
      const Position position = query.position(point);
      const support::LabelValues values = seas[point % 2].evaluate(position[0], position[1]);
      const double exact_m = inputs.mean_level_m + values[index_of(TileField::elevation)];
      const double error_m = sampled[point] - exact_m;
      squares.add(error_m * error_m);
      largest_m = support::worst_of(largest_m, std::abs(error_m));
    }
    const double mean_square_m2 = squares.value() / count;
    const double float_floor = (kFloatFloorRelative * rms_m) * (kFloatFloorRelative * rms_m);
    log.at_most("RMS elevation error / elevation RMS " + format(rms_m) + " m (1 % bound)",
                std::sqrt(mean_square_m2) / rms_m,
                kRmsBoundRelative);
    log.within("mean-square elevation error vs the exact modal sum (spline model " +
                   format(predicted) + " m^2, standard error " + format(spread) +
                   ", relative RMS error " + format(std::sqrt(predicted) / rms_m) + ")",
               mean_square_m2,
               predicted - kZScoreBound * spread,
               predicted + kZScoreBound * spread + float_floor);
    log.at_most(
        "largest error / (6 x the largest conditional deviation + 2e-5 RMS)",
        largest_m / (kGaussianBound * std::sqrt(largest_variance) + kFloatFloorRelative * rms_m),
        1.0);
    log.note("largest error " + format(largest_m) + " m = " + format(largest_m / rms_m) +
             " of the elevation RMS");
    return log.finish();
  }

  // Newton on F(a) = a + c D(a) - x over the exact sum, to kNewtonTolerance_m.
  bool exact_label(const support::ExactSea& sea,
                   double choppiness,
                   const Position& query,
                   support::LabelValues& values) {
    double ax_m = query[0];
    double ay_m = query[1];
    for (int step = 0; step < kNewtonStepLimit; ++step) {
      values = sea.evaluate(ax_m, ay_m);
      const double dx_m = values[index_of(TileField::displacement_x)];
      const double dy_m = values[index_of(TileField::displacement_y)];
      const double fx_m = ax_m + choppiness * dx_m - query[0];
      const double fy_m = ay_m + choppiness * dy_m - query[1];
      if (std::hypot(fx_m, fy_m) <= kNewtonTolerance_m) {
        return true;
      }
      const double a = 1.0 + choppiness * values[index_of(TileField::displacement_xx)];
      const double b = choppiness * values[index_of(TileField::displacement_xy)];
      const double c = 1.0 + choppiness * values[index_of(TileField::displacement_yy)];
      const double determinant = a * c - b * b;
      ax_m -= (c * fx_m - b * fy_m) / determinant;
      ay_m -= (a * fy_m - b * fx_m) / determinant;
    }
    return false;
  }

  int exact_sum_choppy() {
    CheckLog log("ocean_surface.model.exact_sum_choppy");
    const os::SeaInputs inputs = two_tile_inputs(1.0, false);
    ModelSetup setup;
    support::CreatedModel model;
    ExactSetup exact;
    if (!start(log, setup) || !create_prepared(log, setup, support::sea_yaml(inputs), model) ||
        !exact_setup(log, inputs, exact)) {
      return log.finish();
    }
    support::PointQuery query = period_points(kChoppyExactPointCount, 5151);
    query.times_s.assign(query.points.size(), kTime_s);
    std::vector<float> sampled;
    if (!support::model_sample(log,
                               *model.environment(),
                               setup.runtime,
                               support::kEnvironmentFields[0],
                               query,
                               {kModelEpoch_ns},
                               sampled)) {
      return log.finish();
    }

    const support::ExactSea sea(exact.parameters, exact.plan, exact.h0_per_tile, kTime_s);
    const double rms_m = std::sqrt(support::modal_variance(sea, TileField::elevation));
    const support::InterpolationError spline =
        support::cascade_interpolation_error(sea, {TileField::elevation}, kInterpolationNodes)[0];
    std::size_t unconverged = 0;
    support::CompensatedSum squares;
    double largest_m = 0.0;
    for (std::size_t point = 0; point < query.points.size(); ++point) {
      support::LabelValues values{};
      unconverged += exact_label(sea, inputs.choppiness, query.position(point), values) ? 0 : 1;
      const double error_m =
          sampled[point] - inputs.mean_level_m - values[index_of(TileField::elevation)];
      squares.add(error_m * error_m);
      largest_m = support::worst_of(largest_m, std::abs(error_m));
    }
    log.equal("exact Newton solves that did not reach 1e-9 m",
              static_cast<std::int64_t>(unconverged),
              0);
    const double rms_error_m = std::sqrt(squares.value() / query.points.size());
    log.note("largest error " + format(largest_m) + " m; spline-only RMS prediction " +
             format(std::sqrt(spline.mean_square)) + " m");
    log.at_most("RMS error vs the exact Eulerian elevation / elevation RMS " + format(rms_m) +
                    " m (1 % bound)",
                rms_error_m / rms_m,
                kRmsBoundRelative);
    return log.finish();
  }

  // ---- 5. A block-epoch change leaves the sea unchanged ----

  // RMS over values of |departure| for the elevation (from the mean level), the orbital speed
  // (from the current), the Jacobian (from 1) or any other field (from 0), k components per
  // point.
  double field_scale(const EnvironmentField& field,
                     const std::vector<float>& values,
                     const os::SeaInputs& inputs) {
    const std::size_t points = values.size() / field.components;
    double sum = 0.0;
    for (std::size_t point = 0; point < points; ++point) {
      for (int component = 0; component < field.components; ++component) {
        double offset = 0.0;
        if (field.field == curf::kEnvElevation) {
          offset = inputs.mean_level_m;
        } else if (field.field == curf::kEnvOrbitalVelocity && component < 2) {
          offset = inputs.current_mps[component];
        } else if (field.field == curf::kEnvJacobian) {
          offset = 1.0;
        }
        const double departure = values[point * field.components + component] - offset;
        sum += departure * departure;
      }
    }
    return std::sqrt(sum / static_cast<double>(points));
  }

  double largest_float_difference(const std::vector<float>& measured,
                                  const std::vector<float>& expected) {
    double largest = 0.0;
    for (std::size_t index = 0; index < std::min(measured.size(), expected.size()); ++index) {
      const double difference = static_cast<double>(measured[index]) - expected[index];
      largest = support::worst_of(largest, std::abs(difference));
    }
    return measured.size() == expected.size() ? largest : std::numeric_limits<double>::quiet_NaN();
  }

  int epoch_invariance() {
    CheckLog log("ocean_surface.model.epoch_invariance");
    const os::SeaInputs inputs = two_tile_inputs(1.0, true);
    ModelSetup setup;
    support::CreatedModel model;
    if (!start(log, setup) || !create_prepared(log, setup, support::sea_yaml(inputs), model)) {
      return log.finish();
    }
    const curf::IEnvironmentModel& sea = *model.environment();
    const auto grid_of = [&](const EnvironmentField& field,
                             curf::Epoch epoch,
                             double t_s,
                             std::vector<float>& host) {
      return support::model_grid(log, sea, setup.runtime, field, kGrid, epoch, t_s, host);
    };

    // Every pair names absolute time 37.25 s. The first set is exact in any rounding order.
    const std::vector<CallTime> exact_times{
        {"epoch + 1 s, t 36.25 s", {kModelEpoch_ns + kSecond_ns}, kTime_s - 1.0},
        {"epoch - 2 s, t 39.25 s", {kModelEpoch_ns - 2 * kSecond_ns}, kTime_s + 2.0},
        {"epoch + 4096 s, t -4058.75 s", {kModelEpoch_ns + 4096 * kSecond_ns}, kTime_s - 4096.0},
        {"epoch - 4096 s, t 4133.25 s", {kModelEpoch_ns - 4096 * kSecond_ns}, kTime_s + 4096.0},
    };
    // These round the time by at most a few ulps of the offset (1e-8 s at a year).
    const std::vector<CallTime> rounded_times{
        {"epoch + 123456789 ns", {kModelEpoch_ns + 123456789}, kTime_s - 0.123456789},
        {"epoch + 365 days", {kModelEpoch_ns + 31536000 * kSecond_ns}, kTime_s - 31536000.0},
        {"GPS epoch 0", {0}, kTime_s + 1.4e9},
    };

    for (const EnvironmentField& field : sampled_fields()) {
      std::vector<float> base;
      if (!grid_of(field, {kModelEpoch_ns}, kTime_s, base)) {
        return log.finish();
      }
      for (const CallTime& time : exact_times) {
        std::vector<float> measured;
        if (grid_of(field, time.epoch, time.t_s, measured)) {
          support::same_floats(
              log,
              std::string("grid ") + field.name + ", " + time.name + " vs model epoch, t 37.25 s",
              measured,
              base);
        }
      }
      if (field.field == curf::kEnvSlope) {
        continue;  // slopes carry 1/J; the exact set covers them bitwise
      }
      const double scale = field_scale(field, base, inputs);
      for (const CallTime& time : rounded_times) {
        std::vector<float> measured;
        if (grid_of(field, time.epoch, time.t_s, measured)) {
          log.at_most(std::string("grid ") + field.name + ", " + time.name +
                          ": largest difference / field scale",
                      largest_float_difference(measured, base) / scale,
                      2.0 * kFloatBudgetRelative);
        }
      }
    }

    // sample(): mixed times at the model epoch, then the same absolute times from other epochs.
    support::PointQuery query = period_points(300, 77);
    const std::array<double, 2> absolute_s{kTime_s, kTime_s + 3.5};
    const auto times_from = [&](double offset_s) {
      std::vector<double> times;
      for (std::size_t point = 0; point < query.points.size(); ++point) {
        times.push_back((absolute_s[(point / 3) % 2] - offset_s));
      }
      return times;
    };
    for (const EnvironmentField& field : sampled_fields()) {
      query.times_s = times_from(0.0);
      std::vector<float> base;
      if (!support::model_sample(log, sea, setup.runtime, field, query, {kModelEpoch_ns}, base)) {
        return log.finish();
      }
      for (const CallTime& time : exact_times) {
        const double offset_s = support::model_time_s(kModelEpoch_ns, time.epoch, 0.0);
        query.times_s = times_from(offset_s);
        std::vector<float> measured;
        if (support::model_sample(log, sea, setup.runtime, field, query, time.epoch, measured)) {
          support::same_floats(log,
                               std::string("sample ") + field.name + ", " + time.name +
                                   " offsets vs the model epoch",
                               measured,
                               base);
        }
      }
      if (field.field == curf::kEnvSlope) {
        continue;
      }
      const double scale = field_scale(field, base, inputs);
      const CallTime& year = rounded_times[1];
      query.times_s = times_from(31536000.0);
      std::vector<float> measured;
      if (support::model_sample(log, sea, setup.runtime, field, query, year.epoch, measured)) {
        log.at_most(std::string("sample ") + field.name + ", " + year.name +
                        ": largest difference / field scale",
                    largest_float_difference(measured, base) / scale,
                    2.0 * kFloatBudgetRelative);
      }
    }
    return log.finish();
  }

  // ---- 6. Tensor validation ----

  // Fills a device buffer with a byte pattern, and checks later that nothing changed it.
  class Sentinel {
   public:
    static constexpr unsigned char kSentinelByte = 0xA5;

    bool fill(CheckLog& log, support::DeviceArray<float>& buffer, cudaStream_t stream) {
      buffer_ = &buffer;
      const std::size_t bytes = buffer.count() * sizeof(float);
      return support::cuda_ok(log,
                              "fill the sentinel",
                              cudaMemsetAsync(buffer.data(), kSentinelByte, bytes, stream)) &&
             support::cuda_ok(log, "synchronize", cudaStreamSynchronize(stream));
    }

    bool unchanged(CheckLog& log, cudaStream_t stream) const {
      std::vector<unsigned char> host(buffer_->count() * sizeof(float));
      if (!support::cuda_ok(log, "synchronize", cudaStreamSynchronize(stream)) ||
          !support::cuda_ok(
              log,
              "download the sentinel",
              cudaMemcpy(host.data(), buffer_->data(), host.size(), cudaMemcpyDeviceToHost))) {
        return false;
      }
      return std::all_of(host.begin(), host.end(), [](unsigned char byte) {
        return byte == kSentinelByte;
      });
    }

   private:
    support::DeviceArray<float>* buffer_ = nullptr;
  };

  int tensor_validation() {
    CheckLog log("ocean_surface.model.tensor_validation");
    ModelSetup setup;
    support::CreatedModel model;
    if (!start(log, setup) ||
        !create_prepared(log, setup, support::sea_yaml(two_tile_inputs(1.0, false)), model)) {
      return log.finish();
    }
    const curf::IEnvironmentModel& sea = *model.environment();
    const cudaStream_t stream = setup.runtime.stream();
    const curf::ExecCtx context = setup.runtime.context();
    const curf::Epoch epoch{kModelEpoch_ns};
    const curf::EnvField elevation = curf::kEnvElevation;
    const curf::EnvField slope = curf::kEnvSlope;
    const curf::DType f32 = curf::DType::f32;
    const curf::DType f64 = curf::DType::f64;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();

    // Every output view points into one device buffer (or one host buffer) that a sentinel
    // pattern fills; a rejected call must leave it unchanged.
    support::DeviceArray<float> output;
    Sentinel sentinel;
    std::vector<float> host_output(4096, 0.5F);
    if (!output.allocate(log, 4096) || !sentinel.fill(log, output, stream)) {
      return log.finish();
    }
    const auto out = [&](curf::DType dtype, std::initializer_list<std::int64_t> shape) {
      return support::device_view(output.data(), dtype, shape);
    };
    const auto host_out = [&](std::initializer_list<std::int64_t> shape) {
      return support::tensor_view(host_output.data(), f32, curf::Device::host, shape);
    };
    const auto rejected = [&](const std::string& what,
                              const curf::Status& status,
                              bool unprovided_field) {
      const bool expected_code =
          status.code == curf::StatusCode::invalid_argument ||
          (unprovided_field && status.code == curf::StatusCode::not_supported);
      log.is_true(what + ": invalid_argument" + (unprovided_field ? " or not_supported" : ""),
                  expected_code,
                  "status " + std::to_string(static_cast<int>(status.code)) + " (" +
                      (status.message != nullptr ? status.message : "") + ")");
      const bool host_unchanged = std::all_of(host_output.begin(),
                                              host_output.end(),
                                              [](float value) { return value == 0.5F; });
      log.is_true(what + ": nothing written", sentinel.unchanged(log, stream) && host_unchanged);
    };

    struct FieldCase {
      std::string name;
      std::uint32_t bits;
      bool unprovided;  // a single EnvField this model does not provide
    };
    // The wind is provided; grid() takes one field, sample() a mask.
    const std::vector<FieldCase> field_cases{
        {"field 0", 0u, false},
        {"elevation | slope", curf::kEnvElevation | curf::kEnvSlope, false},
        {"bit 31", 1u << 31, false},
        {"wetness", curf::kEnvWetness, true},
        {"rain rate", curf::kEnvRainRate, true},
    };

    // grid(): a 16 x 12 window, f32 [12, 16, k].
    constexpr std::int32_t kColumns = 16;
    constexpr std::int32_t kRows = 12;
    const curf::GridSpec grid{{-8.0, 3.0}, {0.5, 0.5}, kColumns, kRows};
    const curf::TensorView elevation_out = out(f32, {kRows, kColumns, 1});
    const auto grid_call = [&](curf::EnvField field,
                               const curf::GridSpec& spec,
                               double t_s,
                               const curf::TensorView& view) {
      return sea.grid(field, spec, epoch, t_s, view, context);
    };
    for (const FieldCase& field : field_cases) {
      rejected("grid " + field.name,
               grid_call(static_cast<curf::EnvField>(field.bits), grid, kTime_s, elevation_out),
               field.unprovided);
    }
    struct OutputCase {
      std::string name;
      curf::EnvField field;
      curf::TensorView view;
    };
    curf::TensorView other_device = elevation_out;
    other_device.device_id = 1;
    const std::vector<OutputCase> grid_outputs{
        {"out f64", elevation, out(f64, {kRows, kColumns, 1})},
        {"slope out rank 2 [ny, 2 nx]", slope, out(f32, {kRows, 2 * kColumns})},
        {"out rank 4", elevation, out(f32, {1, kRows, kColumns, 1})},
        {"elevation out k 2", elevation, out(f32, {kRows, kColumns, 2})},
        {"slope out k 3", slope, out(f32, {kRows, kColumns, 3})},
        {"out ny + 1", elevation, out(f32, {kRows + 1, kColumns, 1})},
        {"out nx - 1", elevation, out(f32, {kRows, kColumns - 1, 1})},
        {"out [nx, ny, 1]", elevation, out(f32, {kColumns, kRows, 1})},
        {"out on the host", elevation, host_out({kRows, kColumns, 1})},
        {"out on device 1", elevation, other_device},
        {"out null data", elevation, support::device_view(nullptr, f32, {kRows, kColumns, 1})},
    };
    for (const OutputCase& output_case : grid_outputs) {
      rejected("grid " + output_case.name,
               grid_call(output_case.field, grid, kTime_s, output_case.view),
               false);
    }
    struct GridCase {
      std::string name;
      curf::GridSpec spec;
    };
    std::vector<GridCase> grid_cases(4, GridCase{"", grid});
    grid_cases[0].name = "nx 0";
    grid_cases[0].spec.nx = 0;
    grid_cases[1].name = "ny -1";
    grid_cases[1].spec.ny = -1;
    grid_cases[2].name = "origin NaN";
    grid_cases[2].spec.origin[0] = nan;
    grid_cases[3].name = "spacing inf";
    grid_cases[3].spec.spacing[1] = infinity;
    for (const GridCase& grid_case : grid_cases) {
      rejected("grid " + grid_case.name,
               grid_call(elevation, grid_case.spec, kTime_s, elevation_out),
               false);
    }
    rejected("grid t NaN", grid_call(elevation, grid, nan, elevation_out), false);
    rejected("grid t inf", grid_call(elevation, grid, infinity, elevation_out), false);

    // sample(): 8 points, points f32 [8, 3], anchor f64 [3], times f64 [M = 2],
    // time_index u32 [8], out f32 [8, K]. Shapes are checked on the host from tensor metadata
    // only; the values on the device are never read on the host, so a NaN time or a nonfinite
    // anchor is not a host-side rejection.
    constexpr std::int64_t kPoints = 8;
    support::PointQuery query = period_points(static_cast<int>(kPoints), 3);
    for (std::int64_t point = 0; point < kPoints; ++point) {
      query.times_s.push_back((point % 2 == 0 ? kTime_s : kTime_s + 0.5));
    }
    support::DeviceQuery device;
    support::DeviceArray<double> doubles;
    support::DeviceArray<std::int32_t> signed_index;
    if (!device.upload_query(log, query, stream) || !doubles.allocate(log, 64) ||
        !signed_index.allocate(log, 64)) {
      return log.finish();
    }
    log.equal("the query has two distinct times", device.time_count, 2);
    std::vector<float> host_points(3 * kPoints, 0.0F);
    std::vector<double> host_times(3, kTime_s);
    std::vector<std::uint32_t> host_index(kPoints, 0u);
    const curf::TensorView points = device.points_view();
    const curf::TensorView anchor = device.anchor_view();
    const curf::TensorView times = device.times_view();
    const curf::TensorView index = device.index_view();
    const curf::TensorView sample_out = out(f32, {kPoints, 1});
    const curf::EnvSampleOptions unlimited{};
    const curf::DType u32 = curf::DType::u32;
    const auto points_as = [&](curf::DType dtype, std::initializer_list<std::int64_t> shape) {
      return support::device_view(device.points.data(), dtype, shape);
    };
    const auto times_as = [&](curf::DType dtype, std::initializer_list<std::int64_t> shape) {
      return support::device_view(device.times_s.data(), dtype, shape);
    };
    const auto index_as = [&](curf::DType dtype, std::initializer_list<std::int64_t> shape) {
      return support::device_view(device.time_index.data(), dtype, shape);
    };
    const auto doubles_as = [&](curf::DType dtype, std::initializer_list<std::int64_t> shape) {
      return support::device_view(doubles.data(), dtype, shape);
    };

    struct SampleCase {
      std::string name;
      std::uint32_t fields;
      curf::TensorView points;
      curf::TensorView anchor;
      curf::TensorView times;
      curf::TensorView index;
      curf::TensorView out;
      curf::EnvSampleOptions options{};
    };
    const auto sample_call = [&](const SampleCase& sample_case, const curf::ExecCtx& ctx) {
      return sea.sample(sample_case.fields,
                        epoch,
                        sample_case.points,
                        sample_case.anchor,
                        sample_case.times,
                        sample_case.index,
                        sample_case.options,
                        sample_case.out,
                        ctx);
    };
    const SampleCase valid{"valid", elevation, points, anchor, times, index, sample_out};
    const auto with = [&](std::string name) {
      SampleCase sample_case = valid;
      sample_case.name = std::move(name);
      return sample_case;
    };

    // Field masks: 0, an unknown bit and the fields the sea does not provide.
    std::vector<SampleCase> sample_cases;
    for (const FieldCase& field : field_cases) {
      if (field.bits == (curf::kEnvElevation | curf::kEnvSlope)) {
        continue;  // a valid mask for sample(); checked below with K = 3
      }
      SampleCase sample_case = with(field.name);
      sample_case.fields = field.bits;
      sample_cases.push_back(sample_case);
    }
    const std::size_t field_case_count = sample_cases.size();
    std::vector<bool> unprovided(field_case_count, false);
    for (std::size_t field = 0, kept = 0; field < field_cases.size(); ++field) {
      if (field_cases[field].bits != (curf::kEnvElevation | curf::kEnvSlope)) {
        unprovided[kept++] = field_cases[field].unprovided;
      }
    }
    // A provided field plus an unprovided one.
    {
      SampleCase sample_case = with("elevation | wetness");
      sample_case.fields = curf::kEnvElevation | curf::kEnvWetness;
      sample_case.out = out(f32, {kPoints, 1});
      sample_cases.push_back(sample_case);
    }
    const auto add = [&](std::string name, auto&& change) {
      SampleCase sample_case = with(std::move(name));
      change(sample_case);
      sample_cases.push_back(sample_case);
    };
    // points
    add("points f64", [&](SampleCase& c) { c.points = doubles_as(f64, {kPoints, 3}); });
    add("points [N, 2]", [&](SampleCase& c) { c.points = points_as(f32, {kPoints, 2}); });
    add("points rank 1", [&](SampleCase& c) { c.points = points_as(f32, {3 * kPoints}); });
    add("points [N - 1, 3] (time_index [N])",
        [&](SampleCase& c) { c.points = points_as(f32, {kPoints - 1, 3}); });
    add("points on the host", [&](SampleCase& c) {
      c.points = support::tensor_view(host_points.data(), f32, curf::Device::host, {kPoints, 3});
    });
    add("points null data",
        [&](SampleCase& c) { c.points = support::device_view(nullptr, f32, {kPoints, 3}); });
    // anchor
    add("anchor f32",
        [&](SampleCase& c) { c.anchor = support::device_view(device.anchor.data(), f32, {3}); });
    add("anchor [2]",
        [&](SampleCase& c) { c.anchor = support::device_view(device.anchor.data(), f64, {2}); });
    add("anchor null data",
        [&](SampleCase& c) { c.anchor = support::device_view(nullptr, f64, {3}); });
    add("anchor on the host", [&](SampleCase& c) {
      c.anchor = support::tensor_view(host_times.data(), f64, curf::Device::host, {3});
    });
    // times (the table)
    add("times f32", [&](SampleCase& c) { c.times = times_as(f32, {2}); });
    add("times rank 2 [2, 1]", [&](SampleCase& c) { c.times = times_as(f64, {2, 1}); });
    add("times [0] with N = 8", [&](SampleCase& c) { c.times = times_as(f64, {0}); });
    add("times null data",
        [&](SampleCase& c) { c.times = support::device_view(nullptr, f64, {2}); });
    add("times on the host", [&](SampleCase& c) {
      c.times = support::tensor_view(host_times.data(), f64, curf::Device::host, {2});
    });
    // time_index
    add("time_index i32", [&](SampleCase& c) {
      c.index = support::device_view(signed_index.data(), curf::DType::i32, {kPoints});
    });
    add("time_index u64",
        [&](SampleCase& c) { c.index = doubles_as(curf::DType::u64, {kPoints}); });
    add("time_index [N + 1]", [&](SampleCase& c) { c.index = index_as(u32, {kPoints + 1}); });
    add("time_index [N - 1]", [&](SampleCase& c) { c.index = index_as(u32, {kPoints - 1}); });
    add("time_index rank 2 [N, 1]", [&](SampleCase& c) { c.index = index_as(u32, {kPoints, 1}); });
    add("time_index null data",
        [&](SampleCase& c) { c.index = support::device_view(nullptr, u32, {kPoints}); });
    add("time_index on the host", [&](SampleCase& c) {
      c.index = support::tensor_view(host_index.data(), u32, curf::Device::host, {kPoints});
    });
    // out
    add("elevation out [N, 2]", [&](SampleCase& c) { c.out = out(f32, {kPoints, 2}); });
    add("slope out [N, 1]", [&](SampleCase& c) { c.fields = slope; });
    add("elevation | slope out [N, 2] (K = 3)", [&](SampleCase& c) {
      c.fields = curf::kEnvElevation | curf::kEnvSlope;
      c.out = out(f32, {kPoints, 2});
    });
    add("out [N + 1, 1]", [&](SampleCase& c) { c.out = out(f32, {kPoints + 1, 1}); });
    add("out rank 1", [&](SampleCase& c) { c.out = out(f32, {kPoints}); });
    add("out f64", [&](SampleCase& c) { c.out = out(f64, {kPoints, 1}); });
    add("out on the host", [&](SampleCase& c) { c.out = host_out({kPoints, 1}); });
    add("out null data",
        [&](SampleCase& c) { c.out = support::device_view(nullptr, f32, {kPoints, 1}); });
    // options: the band limit must be a positive number (+inf is the default).
    add("k_max NaN", [&](SampleCase& c) { c.options.k_max_rad_m = nan; });
    add("k_max 0", [&](SampleCase& c) { c.options.k_max_rad_m = 0.0; });
    add("k_max -1 rad/m", [&](SampleCase& c) { c.options.k_max_rad_m = -1.0; });
    add("k_max -inf", [&](SampleCase& c) { c.options.k_max_rad_m = -infinity; });
    for (std::size_t case_index = 0; case_index < sample_cases.size(); ++case_index) {
      const SampleCase& sample_case = sample_cases[case_index];
      rejected("sample " + sample_case.name,
               sample_call(sample_case, context),
               case_index < field_case_count && unprovided[case_index]);
    }

    // N = 0: null points, time_index and out views are accepted and nothing happens; dtype,
    // rank and shape are still checked. M may be 0 when N is 0.
    const auto null_view = [&](curf::DType dtype, std::initializer_list<std::int64_t> shape) {
      return support::device_view(nullptr, dtype, shape);
    };
    SampleCase empty{"N = 0",
                     elevation,
                     null_view(f32, {0, 3}),
                     anchor,
                     null_view(f64, {0}),
                     null_view(u32, {0}),
                     null_view(f32, {0, 1})};
    log.status_ok("sample N = 0, M = 0, every per-point view null", sample_call(empty, context));
    {
      SampleCase with_times = empty;
      with_times.times = times;
      log.status_ok("sample N = 0 with a valid time table", sample_call(with_times, context));
      SampleCase velocity = empty;
      velocity.fields = curf::kEnvOrbitalVelocity;
      velocity.out = null_view(f32, {0, 3});
      log.status_ok("sample orbital velocity N = 0", sample_call(velocity, context));
    }
    std::vector<SampleCase> empty_cases;
    const auto add_empty = [&](std::string name, auto&& change) {
      SampleCase sample_case = empty;
      sample_case.name = std::move(name);
      change(sample_case);
      empty_cases.push_back(sample_case);
    };
    add_empty("N = 0, points f64", [&](SampleCase& c) { c.points = null_view(f64, {0, 3}); });
    add_empty("N = 0, points [0, 2]", [&](SampleCase& c) { c.points = null_view(f32, {0, 2}); });
    add_empty("N = 0, anchor f32", [&](SampleCase& c) { c.anchor = null_view(f32, {3}); });
    add_empty("N = 0, times f32", [&](SampleCase& c) { c.times = null_view(f32, {0}); });
    add_empty("N = 0, time_index i32",
              [&](SampleCase& c) { c.index = null_view(curf::DType::i32, {0}); });
    add_empty("N = 0, time_index [1]", [&](SampleCase& c) { c.index = null_view(u32, {1}); });
    add_empty("N = 0, out [0, 2]", [&](SampleCase& c) { c.out = null_view(f32, {0, 2}); });
    add_empty("N = 0, out f64", [&](SampleCase& c) { c.out = null_view(f64, {0, 1}); });
    add_empty("N = 0, field 0", [&](SampleCase& c) { c.fields = 0u; });
    add_empty("N = 0, k_max NaN", [&](SampleCase& c) { c.options.k_max_rad_m = nan; });
    for (const SampleCase& sample_case : empty_cases) {
      rejected("sample " + sample_case.name, sample_call(sample_case, context), false);
    }

    // A context whose device is not the prepared one (device 0) is invalid_argument.
    curf::ExecCtx other_context = context;
    other_context.device = 1;
    rejected("grid with ctx.device 1",
             sea.grid(elevation, grid, epoch, kTime_s, elevation_out, other_context),
             false);
    rejected("sample with ctx.device 1", sample_call(valid, other_context), false);

    // The valid calls still work after the rejections, including a two-field mask.
    log.status_ok("grid after the rejections", grid_call(elevation, grid, kTime_s, elevation_out));
    log.status_ok("sample after the rejections", sample_call(valid, context));
    {
      SampleCase two_fields = with("elevation | slope");
      two_fields.fields = curf::kEnvElevation | curf::kEnvSlope;
      two_fields.out = out(f32, {kPoints, 3});
      log.status_ok("sample elevation | slope into [N, 3]", sample_call(two_fields, context));
      SampleCase unlimited_case = valid;
      unlimited_case.options = unlimited;
      unlimited_case.options.k_max_rad_m = 1e30;
      log.status_ok("sample with k_max 1e30 rad/m", sample_call(unlimited_case, context));
    }
    support::cuda_ok(log, "synchronize", cudaStreamSynchronize(stream));
    return log.finish();
  }

  // ---- 6b. The device-memory cap (max_device_bytes) ----

  constexpr std::int64_t kSmallestCap_bytes = std::int64_t{64} << 20;

  std::string with_cap(const std::string& yaml, std::int64_t cap_bytes) {
    return yaml + "max_device_bytes: " + std::to_string(cap_bytes) + "\n";
  }

  int memory_cap() {
    CheckLog log("ocean_surface.model.memory_cap");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    const os::SeaInputs inputs = two_tile_inputs(1.0, false);
    const std::string two_tile = support::sea_yaml(inputs);

    // Below 64 MiB the schema rejects the value at creation.
    expect_rejected(log,
                    setup,
                    "max_device_bytes 64 MiB - 1",
                    with_cap(two_tile, kSmallestCap_bytes - 1),
                    "max_device_bytes");
    expect_rejected(log, setup, "max_device_bytes 0", with_cap(two_tile, 0), "max_device_bytes");

    // The default sea (2 km at 0.25 m, a 4096^2 finest tile: 64 MiB per field) cannot be
    // prepared under 64 MiB.
    {
      support::CreatedModel model;
      if (create_model(log, setup, with_cap("", kSmallestCap_bytes), model)) {
        log.status_code("prepare the default sea under a 64 MiB cap",
                        model.handle.object->prepare(setup.runtime.run_context()),
                        curf::StatusCode::work_limit);
      }
    }

    // reserve_samples counts against the cap. 2^26 points with every field (at least
    // 4 B x 12 columns per point of output staging, labels and indices: far above 64 MiB) is
    // work_limit; the model is left unreserved, so a sample then is invalid_argument.
    {
      support::CreatedModel model;
      if (create_model(log, setup, with_cap(two_tile, kSmallestCap_bytes), model) &&
          support::quiet_status_ok(log,
                                   "prepare the two-tile sea under a 64 MiB cap",
                                   model.handle.object->prepare(setup.runtime.run_context())) &&
          setup.runtime.lease_workspace(log, *model.handle.object)) {
        const curf::EnvSampleCapacity huge{std::int64_t{1} << 26, 8, support::kSeaModelFields};
        log.status_code("reserve_samples of 2^26 points, every field, under 64 MiB",
                        model.environment()->reserve_samples(huge, setup.runtime.context()),
                        curf::StatusCode::work_limit);
      }
    }

    // The two-tile sea fits in 64 MiB. A 4096 x 4096 orbital-velocity grid (k = 3) would grow
    // the model past it: work_limit, nothing written. The elevation (k = 1) of the same window
    // succeeds and equals SeaSurface. The sampling reserve is small (64 points, elevation).
    support::CreatedModel model;
    os::SeaParameters parameters{};
    os::SeaSurface surface;
    if (!create_prepared(log,
                         setup,
                         with_cap(two_tile, kSmallestCap_bytes),
                         model,
                         {64, 1, curf::kEnvElevation}) ||
        !reference_surface(log, inputs, setup.runtime.stream(), parameters, surface)) {
      return log.finish();
    }
    const curf::IEnvironmentModel& sea = *model.environment();
    const cudaStream_t stream = setup.runtime.stream();
    constexpr std::int32_t kSide = 4096;
    const curf::GridSpec large{{-512.0, -512.0}, {0.25, 0.25}, kSide, kSide};
    const std::size_t plane = static_cast<std::size_t>(kSide) * kSide;
    support::DeviceArray<float> output;
    Sentinel sentinel;
    if (!output.allocate(log, 3 * plane) || !sentinel.fill(log, output, stream)) {
      return log.finish();
    }
    const curf::Status refused =
        sea.grid(curf::kEnvOrbitalVelocity,
                 large,
                 {kModelEpoch_ns},
                 kTime_s,
                 support::device_view(output.data(), curf::DType::f32, {kSide, kSide, 3}),
                 setup.runtime.context());
    log.status_code("grid k = 3, 4096 x 4096, under 64 MiB", refused, curf::StatusCode::work_limit);
    log.is_true("grid k = 3, 4096 x 4096: nothing written", sentinel.unchanged(log, stream));

    const EnvironmentField& elevation = support::kEnvironmentFields[0];
    const EnvironmentField& velocity = support::kEnvironmentFields[2];
    const curf::Epoch epoch{kModelEpoch_ns};
    std::vector<float> measured;
    std::vector<float> expected;
    if (support::model_grid(log, sea, setup.runtime, elevation, large, epoch, kTime_s, measured) &&
        support::surface_grid(log, surface, elevation, large, kTime_s, stream, expected)) {
      support::same_floats(log,
                           "grid k = 1, 4096 x 4096, under 64 MiB, vs SeaSurface",
                           measured,
                           expected);
    }

    // The model still works after the refusal.
    if (support::model_grid(log, sea, setup.runtime, velocity, kGrid, epoch, kTime_s, measured) &&
        support::surface_grid(log, surface, velocity, kGrid, kTime_s, stream, expected)) {
      support::same_floats(log,
                           "grid k = 3, 96 x 80, after the refusal, vs SeaSurface",
                           measured,
                           expected);
    }
    return log.finish();
  }

  // ---- 6c. Calls that grow the model's buffers ----

  // Each call is bitwise correct when it needs larger buffers than the one before: a grid with
  // k = 2 and then a larger one with k = 3, and on a fresh model sample() with k = 2 and then
  // more points with k = 3, both within the reserved capacity. Expected values come from
  // SeaSurface.
  int buffer_growth() {
    CheckLog log("ocean_surface.model.buffer_growth");
    const os::SeaInputs inputs = two_tile_inputs(1.0, true);
    ModelSetup setup;
    support::CreatedModel model;
    os::SeaParameters parameters{};
    os::SeaSurface surface;
    if (!start(log, setup) || !create_prepared(log, setup, support::sea_yaml(inputs), model) ||
        !reference_surface(log, inputs, setup.runtime.stream(), parameters, surface)) {
      return log.finish();
    }
    const cudaStream_t stream = setup.runtime.stream();
    const EnvironmentField& slope = support::kEnvironmentFields[1];
    const EnvironmentField& velocity = support::kEnvironmentFields[2];

    struct GrowthCase {
      const EnvironmentField* field;
      curf::GridSpec grid;
    };
    const std::array<GrowthCase, 2> grid_cases{{
        {&slope, {{-40.3, 913.1}, {0.37, 0.41}, 32, 24}},
        {&velocity, {{-140.3, 713.1}, {0.37, 0.41}, 400, 300}},
    }};
    for (const GrowthCase& growth : grid_cases) {
      std::vector<float> measured;
      std::vector<float> expected;
      const EnvironmentField& field = *growth.field;
      if (support::model_grid(log,
                              *model.environment(),
                              setup.runtime,
                              field,
                              growth.grid,
                              {kModelEpoch_ns},
                              kTime_s,
                              measured) &&
          support::surface_grid(log, surface, field, growth.grid, kTime_s, stream, expected)) {
        support::same_floats(log,
                             std::string("grid ") + growth.field->name + " " +
                                 std::to_string(growth.grid.nx) + " x " +
                                 std::to_string(growth.grid.ny) + " vs SeaSurface",
                             measured,
                             expected);
      }
    }

    // sample() on a fresh model reserved for exactly 1920 points, one time, slope and velocity:
    // 100 lattice points with k = 2, then all 1920 with k = 3, at the capacity.
    support::CreatedModel fresh;
    if (!create_prepared(log,
                         setup,
                         support::sea_yaml(inputs),
                         fresh,
                         {static_cast<std::int64_t>(kPointColumns) * kPointRows,
                          1,
                          curf::kEnvSlope | curf::kEnvOrbitalVelocity})) {
      return log.finish();
    }
    std::vector<std::size_t> node;
    const support::PointQuery lattice = anchored_points(node);
    const curf::GridSpec grid = anchored_grid();
    struct SampleGrowth {
      const EnvironmentField* field;
      std::size_t count;
    };
    const std::array<SampleGrowth, 2> sample_cases{{{&slope, 100}, {&velocity, node.size()}}};
    for (const SampleGrowth& growth : sample_cases) {
      const EnvironmentField& field = *growth.field;
      support::PointQuery query;
      query.anchor = lattice.anchor;
      query.points.assign(lattice.points.begin(),
                          lattice.points.begin() + static_cast<std::ptrdiff_t>(growth.count));
      query.times_s.assign(growth.count, kTime_s);
      std::vector<float> sampled;
      std::vector<float> nodes;
      const curf::IEnvironmentModel& sea = *fresh.environment();
      if (!support::model_sample(log,
                                 sea,
                                 setup.runtime,
                                 field,
                                 query,
                                 {kModelEpoch_ns},
                                 sampled) ||
          !support::surface_grid(log, surface, field, grid, kTime_s, stream, nodes)) {
        return log.finish();
      }
      std::vector<float> expected(sampled.size(), 0.0F);
      for (std::size_t point = 0; point < growth.count; ++point) {
        for (int component = 0; component < field.components; ++component) {
          expected[point * field.components + component] =
              nodes[node[point] * field.components + component];
        }
      }
      support::same_floats(log,
                           std::string("sample ") + field.name + " of " +
                               std::to_string(growth.count) + " points vs SeaSurface",
                           sampled,
                           expected);
    }
    return log.finish();
  }

  // ---- 7. The defaults and the automatic cascade ----

  // The model from `yaml` and SeaSurface from `inputs`, one after the other (the default sea is
  // 2 km at 0.25 m), compared bitwise on a grid.
  void compare_model_with_surface(CheckLog& log,
                                  ModelSetup& setup,
                                  const std::string& what,
                                  const std::string& yaml,
                                  const os::SeaInputs& inputs,
                                  const curf::GridSpec& grid,
                                  const std::vector<EnvironmentField>& fields,
                                  double t_s) {
    std::vector<std::vector<float>> measured(fields.size());
    {
      support::CreatedModel model;
      if (!create_prepared(log, setup, yaml, model)) {
        return;
      }
      for (std::size_t field = 0; field < fields.size(); ++field) {
        if (!support::model_grid(log,
                                 *model.environment(),
                                 setup.runtime,
                                 fields[field],
                                 grid,
                                 {inputs.epoch_gps_ns},
                                 t_s,
                                 measured[field])) {
          return;
        }
      }
    }
    os::SeaParameters parameters{};
    os::SeaSurface surface;
    if (!reference_surface(log, inputs, setup.runtime.stream(), parameters, surface)) {
      return;
    }
    for (std::size_t field = 0; field < fields.size(); ++field) {
      std::vector<float> expected;
      if (support::surface_grid(log,
                                surface,
                                fields[field],
                                grid,
                                t_s,
                                setup.runtime.stream(),
                                expected)) {
        support::same_floats(log,
                             what + ", " + fields[field].name + " vs SeaSurface",
                             measured[field],
                             expected);
      }
    }
  }

  int defaults() {
    CheckLog log("ocean_surface.model.defaults");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    const curf::GridSpec grid{{-8.0, -8.0}, {0.25, 0.25}, 64, 64};
    compare_model_with_surface(log,
                               setup,
                               "empty params vs SeaInputs{}",
                               "{}\n",
                               os::SeaInputs{},
                               grid,
                               {support::kEnvironmentFields[0]},
                               10.0);
    return log.finish();
  }

  int automatic_cascade() {
    CheckLog log("ocean_surface.model.automatic_cascade");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    const os::SeaInputs inputs = automatic_inputs();
    const curf::GridSpec grid{{-31.3, 12.7}, {0.9, 0.7}, 64, 48};
    const std::vector<EnvironmentField> fields{support::kEnvironmentFields[0],
                                               support::kEnvironmentFields[1]};
    support::YamlKeys no_cascade_key;
    no_cascade_key.cascade = false;
    compare_model_with_surface(log,
                               setup,
                               "cascade []",
                               support::sea_yaml(inputs),
                               inputs,
                               grid,
                               fields,
                               kTime_s);
    compare_model_with_surface(log,
                               setup,
                               "cascade omitted",
                               support::sea_yaml(inputs, no_cascade_key),
                               inputs,
                               grid,
                               fields,
                               kTime_s);
    return log.finish();
  }

  // ---- 8. wind_speed_mps is logged and leaves the surface unchanged ----

  int wind_log() {
    CheckLog log("ocean_surface.model.wind_log");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    os::SeaInputs windy = two_tile_inputs(1.0, false);
    windy.overrides.wind_speed_mps = 12.5;

    support::CreatedModel with_wind;
    support::StderrCapture capture;
    const bool capturing = capture.begin();
    const bool created = create_prepared(log, setup, support::sea_yaml(windy), with_wind);
    const std::string text = capturing ? capture.end() : std::string();
    std::cerr << text;
    log.is_true("stderr capture", capturing);
    if (!created) {
      return log.finish();
    }
    log.is_true("construction and prepare log a line naming wind_speed_mps",
                text.find("wind_speed_mps") != std::string::npos,
                "captured " + std::to_string(text.size()) + " bytes");

    support::CreatedModel calm;
    if (!create_prepared(log, setup, support::sea_yaml(two_tile_inputs(1.0, false)), calm)) {
      return log.finish();
    }
    for (const EnvironmentField& field : support::kEnvironmentFields) {
      std::vector<float> measured;
      std::vector<float> expected;
      const curf::Epoch epoch{kModelEpoch_ns};
      const curf::IEnvironmentModel& windy_sea = *with_wind.environment();
      const curf::IEnvironmentModel& calm_sea = *calm.environment();
      if (support::model_grid(log,
                              windy_sea,
                              setup.runtime,
                              field,
                              kGrid,
                              epoch,
                              kTime_s,
                              measured) &&
          support::model_grid(log,
                              calm_sea,
                              setup.runtime,
                              field,
                              kGrid,
                              epoch,
                              kTime_s,
                              expected)) {
        support::same_floats(log,
                             std::string(field.name) + " with wind_speed_mps 12.5 vs without",
                             measured,
                             expected);
      }
    }
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  plugin_path = argc > 2 ? argv[2] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"factory", factory},
      {"grid_matches_surface", grid_matches_surface},
      {"sample_matches_grid", sample_matches_grid},
      {"exact_sum", exact_sum},
      {"exact_sum_choppy", exact_sum_choppy},
      {"epoch_invariance", epoch_invariance},
      {"tensor_validation", tensor_validation},
      {"memory_cap", memory_cap},
      {"buffer_growth", buffer_growth},
      {"defaults", defaults},
      {"automatic_cascade", automatic_cascade},
      {"wind_log", wind_log},
  };
  const auto found = checks.find(check);
  if (found == checks.end() || plugin_path.empty() || plugin_path[0] != '/') {
    std::cerr << "usage: curf_ocean_surface_model_test <check> <absolute plug-in path>\n";
    return 2;
  }
  return found->second();
}
