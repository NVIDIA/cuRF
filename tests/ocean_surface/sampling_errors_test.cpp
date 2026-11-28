// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The error paths of device-only sampling.
 *
 * - invalid_device_inputs: invalid device inputs are refused.
 * - capacity_errors: the capacity error paths.
 */

#include "sampling_checks.hpp"

namespace sampling_checks {

  namespace {

    // ======================================================================================
    // invalid_device_inputs: a NaN time, a time_index >= M or a nonfinite anchor gives all-NaN
    // rows and leaves every other row bitwise unchanged
    // ======================================================================================

    // sample() of an uploaded query into host [N, K].
    bool sample_device(CheckLog& log,
                       const curf::IEnvironmentModel& sea,
                       support::ModelRuntime& runtime,
                       const support::DeviceQuery& device,
                       std::uint32_t mask,
                       curf::Epoch epoch,
                       const std::string& what,
                       std::vector<float>& host) {
      const int columns = support::env_columns(mask);
      support::DeviceArray<float> output;
      return output.allocate(log, static_cast<std::size_t>(device.point_count) * columns) &&
             log.status_ok(what,
                           sea.sample(mask,
                                      epoch,
                                      device.points_view(),
                                      device.anchor_view(),
                                      device.times_view(),
                                      device.index_view(),
                                      {},
                                      output_view(output, device.point_count, columns),
                                      runtime.context())) &&
             download_all(log, output, runtime.stream(), host);
    }

    // Rows in `invalid` are NaN in every column; every other row equals `base` bitwise.
    void expect_rows(CheckLog& log,
                     const std::string& what,
                     const std::vector<float>& measured,
                     const std::vector<float>& base,
                     int columns,
                     const std::vector<bool>& invalid) {
      std::int64_t not_nan = 0;
      std::int64_t changed = 0;
      std::int64_t invalid_rows = 0;
      for (std::size_t row = 0; row < invalid.size(); ++row) {
        invalid_rows += invalid[row] ? 1 : 0;
        for (int column = 0; column < columns; ++column) {
          const std::size_t at = row * columns + column;
          if (invalid[row]) {
            not_nan += std::isnan(measured[at]) ? 0 : 1;
          } else {
            changed += std::memcmp(&measured[at], &base[at], sizeof(float)) == 0 ? 0 : 1;
          }
        }
      }
      log.equal(what + ": values not NaN in the " + std::to_string(invalid_rows) + " invalid rows",
                not_nan,
                0);
      log.equal(what + ": values of the other rows that differ from the valid call", changed, 0);
    }

  }  // namespace

  int invalid_device_inputs() {
    CheckLog log("ocean_surface.sampling.invalid_device_inputs");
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
    const cudaStream_t stream = setup.runtime.stream();
    const std::uint32_t mask = support::kSeaModelFields;
    const int columns = support::env_columns(mask);
    const curf::Epoch epoch{kModelEpoch_ns};
    const float float_nan = std::numeric_limits<float>::quiet_NaN();
    const float float_infinity = std::numeric_limits<float>::infinity();

    support::PointQuery query = period_points(300, 123);
    alternate_times(query, kFirstTime_s, kSecondTime_s);
    const support::TimeTable valid = support::time_table(query.times_s);
    support::DeviceQuery device;
    std::vector<float> base;
    if (!device.upload_table(log, query, valid, stream) ||
        !sample_device(log, sea, setup.runtime, device, mask, epoch, "valid call", base)) {
      return log.finish();
    }

    // A NaN entry in the table (M = 3), used by every 7th point.
    {
      support::TimeTable table = valid;
      table.times_s.push_back(float_nan);
      std::vector<bool> invalid(query.points.size(), false);
      for (std::size_t point = 0; point < invalid.size(); point += 7) {
        table.index[point] = 2;
        invalid[point] = true;
      }
      support::DeviceQuery nan_time;
      std::vector<float> measured;
      if (nan_time.upload_table(log, query, table, stream) &&
          sample_device(log, sea, setup.runtime, nan_time, mask, epoch, "NaN time", measured)) {
        expect_rows(log, "a NaN time for every 7th point", measured, base, columns, invalid);
      }
    }
    // A time_index >= M (M = 2) for every 11th point.
    {
      support::TimeTable table = valid;
      std::vector<bool> invalid(query.points.size(), false);
      for (std::size_t point = 0; point < invalid.size(); point += 11) {
        table.index[point] = point % 2 == 0 ? 2u : 0xFFFFFFFFu;
        invalid[point] = true;
      }
      support::DeviceQuery out_of_range;
      std::vector<float> measured;
      if (out_of_range.upload_table(log, query, table, stream) && sample_device(log,
                                                                                sea,
                                                                                setup.runtime,
                                                                                out_of_range,
                                                                                mask,
                                                                                epoch,
                                                                                "time_index >= M",
                                                                                measured)) {
        expect_rows(log, "time_index 2 or 2^32 - 1 with M = 2", measured, base, columns, invalid);
      }
    }
    // A nonfinite anchor: every row is NaN.
    struct AnchorCase {
      std::string name;
      int axis;
      float value;
    };
    const std::vector<AnchorCase> anchor_cases{{"x NaN", 0, float_nan},
                                               {"y +inf", 1, float_infinity},
                                               {"z -inf", 2, -float_infinity}};
    for (const AnchorCase& anchor_case : anchor_cases) {
      support::PointQuery bad = query;
      bad.anchor[anchor_case.axis] = anchor_case.value;
      support::DeviceQuery bad_anchor;
      std::vector<float> measured;
      if (bad_anchor.upload_table(log, bad, valid, stream) &&
          sample_device(log,
                        sea,
                        setup.runtime,
                        bad_anchor,
                        mask,
                        epoch,
                        "anchor " + anchor_case.name,
                        measured)) {
        expect_rows(log,
                    "anchor " + anchor_case.name,
                    measured,
                    base,
                    columns,
                    std::vector<bool>(query.points.size(), true));
      }
    }
    // The model still gives the valid values afterward.
    std::vector<float> again;
    if (sample_device(log, sea, setup.runtime, device, mask, epoch, "valid call again", again)) {
      support::same_floats(log, "valid call after the invalid ones", again, base);
    }
    return log.finish();
  }

  // ======================================================================================
  // capacity_errors: reserve and sample against the reserved capacity
  // ======================================================================================

  int capacity_errors() {
    CheckLog log("ocean_surface.sampling.capacity_errors");
    const os::SeaInputs inputs = two_tile_inputs(1.0, false);
    const std::string yaml = support::sea_yaml(inputs);
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    const curf::Epoch epoch{kModelEpoch_ns};
    const curf::ExecCtx context = setup.runtime.context();
    const cudaStream_t stream = setup.runtime.stream();
    const auto is_rejection = [](const curf::Status& status, bool allow_not_supported) {
      return status.code == curf::StatusCode::invalid_argument ||
             (allow_not_supported && status.code == curf::StatusCode::not_supported);
    };
    const auto describe = [](const curf::Status& status) {
      return "status " + std::to_string(static_cast<int>(status.code)) + " (" +
             (status.message != nullptr ? status.message : "") + ")";
    };

    // reserve before prepare.
    {
      support::CreatedModel model;
      if (create_model(log, setup, yaml, model)) {
        const curf::Status status =
            model.environment()->reserve_samples({100, 2, curf::kEnvElevation}, context);
        log.is_true("reserve_samples before prepare: invalid_argument",
                    is_rejection(status, false),
                    describe(status));
      }
    }
    // Invalid capacities.
    struct ReserveCase {
      std::string name;
      curf::EnvSampleCapacity capacity;
      bool unprovided;
    };
    const std::vector<ReserveCase> reserve_cases{
        {"max_points -1", {-1, 2, curf::kEnvElevation}, false},
        {"max_times -1", {100, -1, curf::kEnvElevation}, false},
        {"fields 0", {100, 2, 0u}, false},
        {"fields bit 31", {100, 2, 1u << 31}, false},
        {"fields wetness", {100, 2, curf::kEnvWetness}, true},
        {"fields elevation | rain rate", {100, 2, curf::kEnvElevation | curf::kEnvRainRate}, true},
    };
    for (const ReserveCase& reserve_case : reserve_cases) {
      support::CreatedModel model;
      if (create_unreserved(log, setup, yaml, model)) {
        const curf::Status status =
            model.environment()->reserve_samples(reserve_case.capacity, context);
        log.is_true("reserve_samples " + reserve_case.name + ": invalid_argument" +
                        (reserve_case.unprovided ? " or not_supported" : ""),
                    is_rejection(status, reserve_case.unprovided),
                    describe(status));
      }
    }

    // A prepared model that was never reserved refuses sample().
    support::PointQuery query = period_points(100, 5);
    alternate_times(query, kFirstTime_s, kSecondTime_s);
    {
      support::CreatedModel model;
      support::DeviceQuery device;
      support::DeviceArray<float> output;
      if (create_unreserved(log, setup, yaml, model) && device.upload_query(log, query, stream) &&
          output.allocate(log, 100)) {
        const curf::Status status = model.environment()->sample(curf::kEnvElevation,
                                                                epoch,
                                                                device.points_view(),
                                                                device.anchor_view(),
                                                                device.times_view(),
                                                                device.index_view(),
                                                                {},
                                                                output_view(output, 100, 1),
                                                                context);
        log.is_true("sample without reserve_samples: invalid_argument",
                    is_rejection(status, false),
                    describe(status));
      }
    }

    // Reserved for 100 points, 2 times, elevation and slope.
    support::CreatedModel model;
    if (!create_prepared(log,
                         setup,
                         yaml,
                         model,
                         {100, 2, curf::kEnvElevation | curf::kEnvSlope})) {
      return log.finish();
    }
    const curf::IEnvironmentModel& sea = *model.environment();
    support::PointQuery more = period_points(101, 6);
    alternate_times(more, kFirstTime_s, kSecondTime_s);
    support::PointQuery three_times = query;
    three_times.times_s[2] = kFirstTime_s + 1.0;
    struct LimitCase {
      std::string name;
      std::uint32_t fields;
      const support::PointQuery* query;
      curf::StatusCode expected;
    };
    const std::vector<LimitCase> limit_cases{
        {"101 points (max 100)", curf::kEnvElevation, &more, curf::StatusCode::work_limit},
        {"3 times (max 2)", curf::kEnvElevation, &three_times, curf::StatusCode::work_limit},
        {"orbital velocity (not reserved)",
         curf::kEnvOrbitalVelocity,
         &query,
         curf::StatusCode::invalid_argument},
        {"elevation | jacobian (jacobian not reserved)",
         curf::kEnvElevation | curf::kEnvJacobian,
         &query,
         curf::StatusCode::invalid_argument},
    };
    support::DeviceArray<float> output;
    if (!output.allocate(log, 4096)) {
      return log.finish();
    }
    for (const LimitCase& limit : limit_cases) {
      support::DeviceQuery device;
      if (!device.upload_query(log, *limit.query, stream) ||
          !support::cuda_ok(log,
                            "fill the sentinel",
                            cudaMemsetAsync(output.data(), 0xA5, 4096 * sizeof(float), stream))) {
        return log.finish();
      }
      const int columns = support::env_columns(limit.fields);
      log.status_code("sample " + limit.name,
                      sea.sample(limit.fields,
                                 epoch,
                                 device.points_view(),
                                 device.anchor_view(),
                                 device.times_view(),
                                 device.index_view(),
                                 {},
                                 output_view(output, device.point_count, columns),
                                 context),
                      limit.expected);
      std::vector<unsigned char> bytes(4096 * sizeof(float));
      if (support::cuda_ok(log, "synchronize", cudaStreamSynchronize(stream)) &&
          support::cuda_ok(
              log,
              "download the sentinel",
              cudaMemcpy(bytes.data(), output.data(), bytes.size(), cudaMemcpyDeviceToHost))) {
        log.is_true("sample " + limit.name + ": nothing written",
                    std::all_of(bytes.begin(), bytes.end(), [](unsigned char byte) {
                      return byte == 0xA5;
                    }));
      }
    }
    // At the capacity, and with a subset of the reserved fields, sample works.
    std::vector<float> values;
    log.is_true("sample elevation | slope of 100 points at 2 times (the capacity)",
                support::model_sample_mask(log,
                                           sea,
                                           setup.runtime,
                                           curf::kEnvElevation | curf::kEnvSlope,
                                           query,
                                           epoch,
                                           {},
                                           values));
    log.is_true("sample slope only",
                support::model_sample(log,
                                      sea,
                                      setup.runtime,
                                      support::kEnvironmentFields[1],
                                      query,
                                      epoch,
                                      values));

    // A second reserve_samples grows the capacity to the max of each count and
    // the union of the fields: {100, 2, elevation | slope} then {50, 3, Jacobian} gives
    // {100, 3, elevation | slope | Jacobian}.
    if (!support::reserve_samples(log,
                                  *model.environment(),
                                  setup.runtime,
                                  {50, 3, curf::kEnvJacobian})) {
      return log.finish();
    }
    log.is_true(
        "after a second reserve: elevation | slope | Jacobian of 100 points at 3 times",
        support::model_sample_mask(log,
                                   sea,
                                   setup.runtime,
                                   curf::kEnvElevation | curf::kEnvSlope | curf::kEnvJacobian,
                                   three_times,
                                   epoch,
                                   {},
                                   values));
    {
      support::DeviceQuery device;
      if (device.upload_query(log, more, stream)) {
        log.status_code("after a second reserve: 101 points (max still 100)",
                        sea.sample(curf::kEnvElevation,
                                   epoch,
                                   device.points_view(),
                                   device.anchor_view(),
                                   device.times_view(),
                                   device.index_view(),
                                   {},
                                   output_view(output, device.point_count, 1),
                                   context),
                        curf::StatusCode::work_limit);
      }
      support::DeviceQuery velocity_query;
      if (velocity_query.upload_query(log, query, stream)) {
        log.status_code("after a second reserve: orbital velocity (still not reserved)",
                        sea.sample(curf::kEnvOrbitalVelocity,
                                   epoch,
                                   velocity_query.points_view(),
                                   velocity_query.anchor_view(),
                                   velocity_query.times_view(),
                                   velocity_query.index_view(),
                                   {},
                                   output_view(output, velocity_query.point_count, 3),
                                   context),
                        curf::StatusCode::invalid_argument);
      }
    }
    return log.finish();
  }

}  // namespace sampling_checks
