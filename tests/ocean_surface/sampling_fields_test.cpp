// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The sampled fields of the sea model.
 *
 * - new_fields_c0, new_fields_c1: the displacement, Jacobian and velocity divergence against an
 *   FP64 modal sum over the realized h0 bins read through the tile splines (and with exact
 *   phases), at choppiness 0 and 1.
 * - wind_velocity: the wind against the resolved sea parameters.
 * - multi_field_columns: the column packing of a field mask.
 */

#include "sampling_checks.hpp"

namespace sampling_checks {

  namespace {

    constexpr double kRmsBoundRelative = 0.01;   // RMS error bound, of the field RMS
    constexpr double kWindUlps = 8.0;            // x 2^-24 x U10
    constexpr double kNewtonTolerance_m = 1e-9;  // exact FP64 label
    constexpr int kNewtonStepLimit = 40;

    // ======================================================================================
    // new_fields_c0, new_fields_c1: the sampled fields against the FP64 spline sum
    // ======================================================================================

    int new_fields(double choppiness, const char* name, int point_count) {
      CheckLog log(std::string("ocean_surface.sampling.") + name);
      const os::SeaInputs inputs = two_tile_inputs(choppiness, false);
      ModelSetup setup;
      support::CreatedModel model;
      Realized realized;
      if (!start(log, setup) ||
          !create_prepared(log,
                           setup,
                           support::sea_yaml(inputs),
                           model,
                           support::default_capacity()) ||
          !realize(log, inputs, realized)) {
        return log.finish();
      }
      support::PointQuery query = period_points(point_count, 7100 + point_count);
      alternate_times(query, kFirstTime_s, kSecondTime_s);
      std::vector<float> sampled;
      if (!support::model_sample_mask(log,
                                      *model.environment(),
                                      setup.runtime,
                                      kSurfaceMask,
                                      query,
                                      {kModelEpoch_ns},
                                      {},
                                      sampled)) {
        return log.finish();
      }
      double gain = 1.0;
      const std::vector<sampling::Solved> reference =
          solve_query(realized,
                      query,
                      support::kNoBandLimit_rad_m,
                      true,
                      os::SeaSurface::kInversionIterations,
                      gain);
      const double tolerance = spline_tolerance(gain);
      log.note("largest prefilter gain " + format(gain) + ", tolerance " + format(tolerance) +
               " of each field's scale");
      compare_fields(log,
                     "c " + format(choppiness) + ", two times",
                     sampled,
                     reference,
                     realized.parameters,
                     choppiness,
                     tolerance);

      // The physics of the representation: against the exact modal sum (no splines) at the
      // converged Eulerian label. The displacement carries the elevation's spectral weighting and
      // meets the 1 % bound; the k-weighted fields are reported.
      if (choppiness > 0.0) {
        const int columns = support::env_columns(kSurfaceMask);
        std::map<double, std::unique_ptr<sampling::SplineSea>> exact_seas;
        std::array<support::CompensatedSum, 3> error_squares;
        std::array<support::CompensatedSum, 3> value_squares;
        std::size_t unconverged = 0;
        for (std::size_t point = 0; point < query.points.size(); ++point) {
          const double time_s = query.times_s[point];
          auto found = exact_seas.find(time_s);
          if (found == exact_seas.end()) {
            const support::ExactSea exact(realized.parameters,
                                          realized.plan,
                                          realized.h0_per_tile,
                                          time_s);
            found = exact_seas
                        .emplace(time_s,
                                 std::make_unique<sampling::SplineSea>(exact,
                                                                       realized.parameters,
                                                                       support::kNoBandLimit_rad_m,
                                                                       false))
                        .first;
          }
          const Position position = query.position(point);
          const sampling::Solved solved = sampling::solve(*found->second,
                                                          choppiness,
                                                          realized.parameters.mean_level_m,
                                                          position[0],
                                                          position[1],
                                                          kNewtonStepLimit);
          const support::LabelValues& label = solved.read.label;
          const double residual_m = std::hypot(
              solved.label_m[0] +
                  choppiness * label[support::index_of(support::TileField::displacement_x)] -
                  position[0],
              solved.label_m[1] +
                  choppiness * label[support::index_of(support::TileField::displacement_y)] -
                  position[1]);
          if (!(residual_m <= kNewtonTolerance_m)) {
            ++unconverged;
            continue;
          }
          const std::array<std::uint32_t, 3> bits{curf::kEnvDisplacement,
                                                  curf::kEnvJacobian,
                                                  curf::kEnvVelocityDivergence};
          for (std::size_t field = 0; field < bits.size(); ++field) {
            const int first = support::env_column_of(kSurfaceMask, bits[field]);
            for (int component = 0; component < support::env_components(bits[field]); ++component) {
              const double expected = sampling::reference_value(bits[field], component, solved);
              const double departure =
                  expected - sampling::calm_value(bits[field], component, realized.parameters);
              const double error = sampled[point * columns + first + component] - expected;
              error_squares[field].add(error * error);
              value_squares[field].add(departure * departure);
            }
          }
        }
        log.at_most("exact Newton solves that did not reach 1e-9 m (fraction)",
                    static_cast<double>(unconverged) / static_cast<double>(query.points.size()),
                    kExcludedLimit);
        const std::array<const char*, 3> names{"displacement", "jacobian", "velocity divergence"};
        for (std::size_t field = 0; field < names.size(); ++field) {
          const double relative =
              std::sqrt(error_squares[field].value() / value_squares[field].value());
          if (field == 0) {
            log.at_most("displacement: RMS |sample - exact modal sum| / RMS (1 % bound)",
                        relative,
                        kRmsBoundRelative);
          } else {
            log.note(std::string(names[field]) + ": RMS |sample - exact modal sum| / RMS = " +
                     format(relative) + " (spline representation; reported)");
          }
        }
      }
      return log.finish();
    }

  }  // namespace

  int new_fields_c0() { return new_fields(0.0, "new_fields_c0", 2000); }
  int new_fields_c1() { return new_fields(1.0, "new_fields_c1", 400); }

  // ======================================================================================
  // wind_velocity: U10 (cos phi, sin phi) from the resolved parameters, constant
  // ======================================================================================

  int wind_velocity() {
    CheckLog log("ocean_surface.sampling.wind_velocity");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    struct WindCase {
      std::string name;
      os::SeaInputs inputs;
    };
    std::vector<WindCase> cases;
    cases.push_back({"sea state 4 preset, direction 30 deg", two_tile_inputs(1.0, false)});
    {
      os::SeaInputs inputs = two_tile_inputs(0.5, false);
      inputs.overrides.wind_speed_mps = 12.5;
      inputs.direction_deg = 200.0;
      cases.push_back({"wind_speed_mps 12.5, direction 200 deg", inputs});
    }
    for (const WindCase& wind_case : cases) {
      os::SeaParameters parameters{};
      support::CreatedModel model;
      if (!support::quiet_status_ok(log,
                                    "resolve_sea_parameters",
                                    os::resolve_sea_parameters(wind_case.inputs, parameters)) ||
          !create_prepared(log,
                           setup,
                           support::sea_yaml(wind_case.inputs),
                           model,
                           support::default_capacity())) {
        return log.finish();
      }
      const double speed_mps = parameters.wind_speed_mps;
      const std::array<double, 2> expected{speed_mps * std::cos(parameters.direction_rad),
                                           speed_mps * std::sin(parameters.direction_rad)};
      const double tolerance = kWindUlps * 0x1p-24 * speed_mps;
      log.note(wind_case.name + ": U10 " + format(speed_mps) + " m/s toward " +
               format(parameters.direction_rad) + " rad");

      support::PointQuery query = period_points(500, 31);
      alternate_times(query, kFirstTime_s, kSecondTime_s);
      std::vector<float> sampled;
      std::vector<float> gridded;
      const curf::GridSpec grid{{-40.3, 913.1}, {0.37, 0.41}, 32, 24};
      if (!support::model_sample(log,
                                 *model.environment(),
                                 setup.runtime,
                                 support::kWindField,
                                 query,
                                 {kModelEpoch_ns},
                                 sampled) ||
          !support::model_grid(log,
                               *model.environment(),
                               setup.runtime,
                               support::kWindField,
                               grid,
                               {kModelEpoch_ns},
                               kSecondTime_s,
                               gridded)) {
        return log.finish();
      }
      for (int component = 0; component < 2; ++component) {
        log.near_abs(wind_case.name + ": sample component " + std::to_string(component) +
                         " vs U10 (cos phi, sin phi)",
                     sampled[component],
                     expected[component],
                     tolerance);
      }
      const auto repeated = [&](std::size_t count) {
        std::vector<float> values;
        for (std::size_t point = 0; point < count; ++point) {
          values.push_back(sampled[0]);
          values.push_back(sampled[1]);
        }
        return values;
      };
      support::same_floats(log,
                           wind_case.name + ": every sampled point at both times",
                           sampled,
                           repeated(query.points.size()));
      support::same_floats(log,
                           wind_case.name + ": every grid node",
                           gridded,
                           repeated(gridded.size() / 2));
    }
    return log.finish();
  }

  // ======================================================================================
  // multi_field_columns: a mask packs the fields in ascending bit order
  // ======================================================================================

  int multi_field_columns() {
    CheckLog log("ocean_surface.sampling.multi_field_columns");
    const os::SeaInputs inputs = two_tile_inputs(1.0, true);
    ModelSetup setup;
    support::CreatedModel model;
    if (!start(log, setup) || !create_prepared(log,
                                               setup,
                                               support::sea_yaml(inputs),
                                               model,
                                               support::default_capacity())) {
      return log.finish();
    }
    const curf::IEnvironmentModel& sea = *model.environment();
    support::PointQuery query = period_points(700, 41);
    alternate_times(query, kFirstTime_s, kSecondTime_s);
    log.equal("K of every field", support::env_columns(support::kSeaModelFields), 12);

    const std::array<std::uint32_t, 3> masks{
        support::kSeaModelFields,
        curf::kEnvElevation | curf::kEnvJacobian | curf::kEnvWindVelocity,
        curf::kEnvVelocityDivergence | curf::kEnvSlope};
    for (const std::uint32_t mask : masks) {
      std::vector<float> combined;
      if (!support::model_sample_mask(log,
                                      sea,
                                      setup.runtime,
                                      mask,
                                      query,
                                      {kModelEpoch_ns},
                                      {},
                                      combined)) {
        return log.finish();
      }
      const int columns = support::env_columns(mask);
      for (int bit = 0; bit < 32; ++bit) {
        const std::uint32_t field = 1u << bit;
        if ((mask & field) == 0) {
          continue;
        }
        std::vector<float> single;
        if (!support::model_sample_mask(log,
                                        sea,
                                        setup.runtime,
                                        field,
                                        query,
                                        {kModelEpoch_ns},
                                        {},
                                        single)) {
          return log.finish();
        }
        const int first = support::env_column_of(mask, field);
        const int components = support::env_components(field);
        std::vector<float> extracted;
        for (std::size_t point = 0; point < query.points.size(); ++point) {
          for (int component = 0; component < components; ++component) {
            extracted.push_back(combined[point * columns + first + component]);
          }
        }
        support::same_floats(log,
                             "mask " + std::to_string(mask) + ", field bit " + std::to_string(bit) +
                                 " at columns " + std::to_string(first) + ".." +
                                 std::to_string(first + components - 1) + " vs a one-field call",
                             extracted,
                             single);
      }
    }
    return log.finish();
  }

}  // namespace sampling_checks
