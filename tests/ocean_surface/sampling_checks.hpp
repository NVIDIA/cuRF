// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Shared tolerances, seas, query points, model setup and field comparisons of the
 * sampling contract checks (curf_ocean_surface_sampling_test), and the declarations of every
 * check that sampling_test.cpp dispatches.
 */

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "bound_waves_support.hpp"
#include "cascade/cascade_plan.hpp"
#include "low_rank_support.hpp"
#include "model_support.hpp"
#include "sampling/sea_surface.hpp"
#include "sampling_support.hpp"
#include "second_order/low_rank.hpp"
#include "spectrum/sea_inputs.hpp"
#include "spectrum/spectrum.hpp"
#include "surface_support.hpp"
#include "test_support.hpp"
#include "tile_support.hpp"

namespace sampling_checks {

  namespace os = curf::ocean_surface;
  namespace support = ocean_surface_test;
  namespace bound = ocean_surface_test::bound;
  namespace lr = ocean_surface_test::low_rank;
  namespace sampling = ocean_surface_test::sampling;
  using support::CheckLog;
  using support::EnvironmentField;
  using support::format;
  using support::kPi;
  using support::Position;

  // ---- Tolerances ----

  inline constexpr double kReadingTolerance = 3e-5;  // FP32 read and inversion, of the scale
  inline constexpr double kTransformTolerance =
      1e-5;                                        // FP32 tile transform, of the coefficient RMS
  inline constexpr double kMinimumJacobian = 0.5;  // compared where J_ref >= 0.5 (c > 0)
  inline constexpr double kExcludedLimit = 0.05;   // power: at most 5% of points below J_ref 0.5
  inline constexpr double kDifferingFraction =
      0.5;  // the band limit changes at least half the points
  inline constexpr std::int64_t kModelEpoch_ns = 1400000000000000000;
  inline constexpr double kFirstTime_s = 37.25;
  inline constexpr double kSecondTime_s = 1000.5;

  // Every field but the wind (which has no modal reference) in ascending bit order.
  inline constexpr std::uint32_t kSurfaceMask = curf::kEnvElevation | curf::kEnvSlope |
                                                curf::kEnvOrbitalVelocity | curf::kEnvDisplacement |
                                                curf::kEnvJacobian | curf::kEnvVelocityDivergence;

  inline std::string plugin_path;

  // ---- Seas and points ----

  // The two-tile sea (model_test.cpp two_tile_inputs).
  inline os::SeaInputs two_tile_inputs(double choppiness, bool second_order) {
    os::SeaInputs inputs;
    inputs.epoch_gps_ns = kModelEpoch_ns;
    inputs.seed = 21;
    inputs.sea_state = 4;
    inputs.direction_deg = 30.0;
    inputs.current_mps[0] = 0.4;
    inputs.current_mps[1] = -0.2;
    inputs.choppiness = choppiness;
    inputs.mean_level_m = 0.7;
    inputs.region.extent_m[0] = 1000.0;
    inputs.region.extent_m[1] = 1000.0;
    inputs.region.spacing_m = 0.7;
    inputs.cascade = {{1100.0, 512}, {97.3, 256}};
    inputs.second_order.enabled = second_order;
    return inputs;
  }

  // Points uniform over one coarse period (1100 m), float offsets from an anchor with bits below a
  // float ulp.
  inline support::PointQuery period_points(int count, std::uint64_t seed) {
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

  // Two times, alternating point by point.
  inline void alternate_times(support::PointQuery& query, double first_s, double second_s) {
    query.times_s.clear();
    for (std::size_t point = 0; point < query.points.size(); ++point) {
      query.times_s.push_back((point % 2 == 0 ? first_s : second_s));
    }
  }

  // ---- Setup ----

  struct ModelSetup {
    support::ModelRuntime runtime;
    support::SeaModelPlugin plugin;
  };

  inline bool start(CheckLog& log, ModelSetup& setup) {
    return setup.runtime.create(log) && setup.plugin.load(log, plugin_path);
  }

  inline bool create_model(CheckLog& log,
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

  inline bool create_unreserved(CheckLog& log,
                                ModelSetup& setup,
                                const std::string& yaml,
                                support::CreatedModel& model) {
    return create_model(log, setup, yaml, model) &&
           support::quiet_status_ok(log,
                                    "prepare",
                                    model.handle.object->prepare(setup.runtime.run_context())) &&
           setup.runtime.lease_workspace(log, *model.handle.object);
  }

  inline bool create_prepared(CheckLog& log,
                              ModelSetup& setup,
                              const std::string& yaml,
                              support::CreatedModel& model,
                              const curf::EnvSampleCapacity& capacity) {
    return create_unreserved(log, setup, yaml, model) &&
           support::reserve_samples(log, *model.environment(), setup.runtime, capacity);
  }

  // The realized sea of a model's inputs, for the FP64 references.
  struct Realized {
    os::SeaParameters parameters{};
    os::CascadePlan plan{};
    std::vector<support::Spectrum> h0_per_tile;
  };

  inline bool realize(CheckLog& log, const os::SeaInputs& inputs, Realized& realized) {
    return support::quiet_status_ok(log,
                                    "resolve_sea_parameters",
                                    os::resolve_sea_parameters(inputs, realized.parameters)) &&
           support::quiet_status_ok(log,
                                    "plan_cascade",
                                    os::plan_cascade(realized.parameters, realized.plan)) &&
           support::realize_plan(log, realized.parameters, realized.plan, realized.h0_per_tile);
  }

  inline std::size_t count_differing(const std::vector<float>& first,
                                     const std::vector<float>& second) {
    std::size_t differing = 0;
    for (std::size_t index = 0; index < std::min(first.size(), second.size()); ++index) {
      differing += std::memcmp(&first[index], &second[index], sizeof(float)) != 0 ? 1 : 0;
    }
    return differing;
  }

  // ---- Comparison of a [N, K] sample against FP64 solved points ----

  struct FieldColumns {
    std::uint32_t bit;
    const char* name;
    int components;
  };

  inline const std::array<FieldColumns, 6> kSurfaceColumns{{
      {curf::kEnvElevation, "elevation", 1},
      {curf::kEnvSlope, "slope", 2},
      {curf::kEnvOrbitalVelocity, "orbital velocity", 3},
      {curf::kEnvDisplacement, "displacement", 2},
      {curf::kEnvJacobian, "jacobian", 1},
      {curf::kEnvVelocityDivergence, "velocity divergence", 1},
  }};

  // max |sample - reference| / scale for every field of kSurfaceMask, the scale being the RMS
  // departure from calm water over the compared points (vector magnitude for k > 1). With c > 0
  // points with J_ref < 0.5 are skipped and slopes are weighted by J_ref^2.
  inline void compare_fields(CheckLog& log,
                             const std::string& label,
                             const std::vector<float>& sampled,
                             const std::vector<sampling::Solved>& reference,
                             const os::SeaParameters& parameters,
                             double choppiness,
                             double tolerance) {
    const int columns = support::env_columns(kSurfaceMask);
    std::vector<bool> compared(reference.size(), true);
    std::size_t skipped = 0;
    if (choppiness > 0.0) {
      for (std::size_t point = 0; point < reference.size(); ++point) {
        const double jacobian =
            reference[point].surface[support::index_of(os::SurfaceField::jacobian)];
        compared[point] = jacobian >= kMinimumJacobian;
        skipped += compared[point] ? 0 : 1;
      }
      log.at_most(label + ": fraction of points with J_ref < 0.5 (skipped)",
                  static_cast<double>(skipped) / static_cast<double>(reference.size()),
                  kExcludedLimit);
    }
    for (const FieldColumns& field : kSurfaceColumns) {
      const int first = support::env_column_of(kSurfaceMask, field.bit);
      support::CompensatedSum squares;
      std::size_t count = 0;
      for (std::size_t point = 0; point < reference.size(); ++point) {
        if (!compared[point]) {
          continue;
        }
        for (int component = 0; component < field.components; ++component) {
          const double departure =
              sampling::reference_value(field.bit, component, reference[point]) -
              sampling::calm_value(field.bit, component, parameters);
          squares.add(departure * departure);
        }
        ++count;
      }
      const double scale =
          std::sqrt(squares.value() / static_cast<double>(std::max<std::size_t>(1, count)));
      if (choppiness == 0.0 &&
          (field.bit == curf::kEnvDisplacement || field.bit == curf::kEnvJacobian)) {
        const float exact = field.bit == curf::kEnvJacobian ? 1.0F : 0.0F;
        std::int64_t different = 0;
        for (std::size_t point = 0; point < reference.size(); ++point) {
          for (int component = 0; component < field.components; ++component) {
            different += sampled[point * columns + first + component] == exact ? 0 : 1;
          }
        }
        log.equal(label + ", " + field.name + ": values not exactly " + format(exact) +
                      " with choppiness 0",
                  different,
                  0);
        continue;
      }
      double worst = 0.0;
      for (std::size_t point = 0; point < reference.size(); ++point) {
        if (!compared[point]) {
          continue;
        }
        const double jacobian =
            reference[point].surface[support::index_of(os::SurfaceField::jacobian)];
        const double weight =
            field.bit == curf::kEnvSlope && choppiness > 0.0 ? jacobian * jacobian : 1.0;
        for (int component = 0; component < field.components; ++component) {
          const double measured = sampled[point * columns + first + component];
          const double expected = sampling::reference_value(field.bit, component, reference[point]);
          worst = support::worst_of(worst, std::abs(measured - expected) * weight);
        }
      }
      log.at_most(label + ", " + field.name + ": max |sample - FP64 spline sum| / scale (scale " +
                      format(scale) + ")",
                  worst / scale,
                  tolerance);
    }
  }

  // The FP64 references of a query at its times (absolute s since the model epoch = t_s here).
  inline std::vector<sampling::Solved> solve_query(const Realized& realized,
                                                   const support::PointQuery& query,
                                                   double k_max_rad_m,
                                                   bool spline_reading,
                                                   int iterations,
                                                   double& prefilter_gain) {
    std::map<double, std::unique_ptr<sampling::SplineSea>> seas;
    std::vector<sampling::Solved> solved;
    prefilter_gain = 1.0;
    for (std::size_t point = 0; point < query.points.size(); ++point) {
      const double time_s = query.times_s[point];
      auto found = seas.find(time_s);
      if (found == seas.end()) {
        const support::ExactSea exact(realized.parameters,
                                      realized.plan,
                                      realized.h0_per_tile,
                                      time_s);
        found = seas.emplace(time_s,
                             std::make_unique<sampling::SplineSea>(exact,
                                                                   realized.parameters,
                                                                   k_max_rad_m,
                                                                   spline_reading))
                    .first;
        prefilter_gain = std::max(prefilter_gain, found->second->largest_prefilter_gain());
      }
      const Position position = query.position(point);
      solved.push_back(sampling::solve(*found->second,
                                       realized.parameters.choppiness,
                                       realized.parameters.mean_level_m,
                                       position[0],
                                       position[1],
                                       iterations));
    }
    return solved;
  }

  // The tolerance of a sample against the FP64 spline sum: the reading and inversion
  // budget plus the transform budget scaled by the largest prefilter gain (a coefficient
  // array can exceed its field by that factor, mode by mode).
  inline double spline_tolerance(double prefilter_gain) {
    return kReadingTolerance + kTransformTolerance * prefilter_gain;
  }

  inline curf::TensorView output_view(support::DeviceArray<float>& output,
                                      std::int64_t points,
                                      int columns) {
    return support::device_view(output.data(), curf::DType::f32, {points, columns});
  }

  inline bool download_all(CheckLog& log,
                           const support::DeviceArray<float>& device,
                           cudaStream_t stream,
                           std::vector<float>& host) {
    return support::download(log, device, device.count(), stream, host);
  }

  // ---- Checks ----

  int new_fields_c0();
  int new_fields_c1();
  int wind_velocity();
  int multi_field_columns();
  int band_limit_bitwise();
  int band_limit_cascade();
  int band_limit_skewness();
  int band_limit_mean_level();
  int capture();
  int determinism();
  int invalid_device_inputs();
  int capacity_errors();

}  // namespace sampling_checks
