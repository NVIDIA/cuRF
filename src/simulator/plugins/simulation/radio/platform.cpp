// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Evaluates linear and sampled platform motion.
 *
 * SampledMotion interpolates authored knots with a cubic Hermite polynomial,
 * returns the authored row exactly at a knot and never extrapolates.
 * Kinematics answers pose queries in scene meters, meters per second,
 * body-to-scene quaternions [w,x,y,z] and scene-frame angular velocity.
 */
#include "radio/knot_hermite.hpp"
#include "radio/radio_models.hpp"

namespace curf::scene::detail {
  namespace {
    // Interpolate the attitude between knots `left` and `left + 1` along the
    // shortest quaternion arc (slerp). A negative fraction marks an exact knot.
    // The arc angle comes from atan2, accurate for nearly parallel endpoints,
    // where sin(a angle) / sin(angle) uses its series; so the attitude turns at
    // exactly the interval's constant angular velocity everywhere.
    Status sampled_attitude(const Kinematics& model,
                            std::size_t left,
                            double fraction,
                            std::array<double, 4>& out) noexcept {
      if (fraction < 0) {
        out = model.attitudes[left];
        return success();
      }

      std::array<double, 4> start = model.attitudes[left];
      std::array<double, 4> end = model.attitudes[left + 1];
      double start_norm_squared = 0, end_norm_squared = 0;
      for (int j = 0; j < 4; ++j) {
        start_norm_squared += start[j] * start[j];
        end_norm_squared += end[j] * end[j];
      }
      const double start_norm = std::sqrt(start_norm_squared);
      const double end_norm = std::sqrt(end_norm_squared);

      double dot = 0;
      for (int j = 0; j < 4; ++j) {
        start[j] /= start_norm;
        end[j] /= end_norm;
        dot += start[j] * end[j];
      }
      // q and -q are the same rotation; flip one to take the shorter arc.
      if (dot < 0) {
        for (double& component : end) component = -component;
      }
      double difference_squared = 0, sum_squared = 0;
      for (int j = 0; j < 4; ++j) {
        difference_squared += (end[j] - start[j]) * (end[j] - start[j]);
        sum_squared += (end[j] + start[j]) * (end[j] + start[j]);
      }
      const double angle = 2 * std::atan2(std::sqrt(difference_squared), std::sqrt(sum_squared));
      const auto weight = [angle](double share) {
        return angle < 1e-4 ? share * (1 + (1 - share * share) * angle * angle / 6)
                            : std::sin(share * angle) / std::sin(angle);
      };
      const double start_weight = weight(1 - fraction), end_weight = weight(fraction);

      double norm = 0;
      for (int j = 0; j < 4; ++j) {
        out[j] = start_weight * start[j] + end_weight * end[j];
        norm += out[j] * out[j];
      }
      norm = std::sqrt(norm);
      if (!std::isfinite(norm) || norm <= 0) return invalid("sampled attitude is nonfinite");
      for (double& component : out) component /= norm;
      return success();
    }
  }  // namespace

  Status knot_rates(const double* times_s,
                    const std::array<double, 4>* attitudes,
                    std::size_t count,
                    std::array<double, 3>* out) noexcept {
    for (std::size_t i = 0; i + 1 < count; ++i) {
      rigid::Quat start = attitudes[i], end = attitudes[i + 1];
      if (!(rigid::normalize(start) && rigid::normalize(end)))
        return invalid("sampled attitude must be a nonzero finite quaternion");
      const rigid::Vec3 rate = slerp_rate(start, end, times_s[i + 1] - times_s[i]);
      if (out) out[i] = rate;
    }
    return success();
  }

  // Read authored knots: GPS epoch, strictly increasing times in seconds,
  // positions in meters and velocities in meters per second, and record
  // knot_capacity; Kinematics::prepare reserves it.
  SampledMotion::SampledMotion(const Params& params) {
    epoch = {integer(get(params, "epoch_gps_ns"))};

    const ParamList time_list =
        list(get(params, "times_s"), 1, std::numeric_limits<std::int32_t>::max());
    count = capacity = time_list.size;
    if (const Params* reserved = find(params, "knot_capacity")) {
      const std::int64_t value = integer(*reserved);
      require(value >= 1 && static_cast<std::uint64_t>(value) >= count,
              "sampled motion knot_capacity is less than its knot count");
      capacity = static_cast<std::size_t>(value);
    }
    times.resize(count);
    positions.resize(count);
    velocities.resize(count);

    const ParamList position_list = list(get(params, "positions_m"), count, count);
    const Params* velocity_rows = find(params, "velocities_m_s");
    const ParamList velocity_list =
        velocity_rows ? list(*velocity_rows, count, count) : ParamList{};
    for (std::size_t i = 0; i < count; ++i) {
      times[i] = number(time_list.data[i]);
      const Status status = check_knot_time(epoch, times.data(), i);
      require(is_ok(status), status.message);
      positions[i] = vector3(position_list.data[i]);
      if (velocity_rows) velocities[i] = vector3(velocity_list.data[i]);
    }
    if (velocity_rows || count < 2) return;

    // Centered differences inside, one-sided at the ends.
    const Status status = derive_knot_velocities(
        times.data(),
        count,
        [&](std::size_t i, int j) { return positions[i][j]; },
        velocities.data());
    require(is_ok(status), status.message);
  }

  // Evaluate position and velocity at query_epoch + offset_s (locate_knot).
  // Queries outside the first and last knots fail without writing output.
  // `left` and `fraction` report the bracketing knot for attitude
  // interpolation; fraction is -1 at an exact knot.
  Status SampledMotion::evaluate(Epoch query_epoch,
                                 double offset_s,
                                 std::array<double, 3>& position,
                                 std::array<double, 3>& velocity,
                                 std::size_t* left,
                                 double* fraction) const noexcept {
    KnotLocation at{};
    const Status status = locate_knot(epoch, times.data(), count, query_epoch, offset_s, at);
    if (!is_ok(status)) return status;
    if (at.exact) {
      position = positions[at.left];
      velocity = velocities[at.left];
      if (left) *left = at.left;
      if (fraction) *fraction = -1;
      return success();
    }

    // Cubic Hermite with its analytic derivative (hermite_knot).
    const std::size_t start = at.left;
    const double u = at.fraction;
    std::array<double, 3> interpolated_position{}, interpolated_velocity{};
    hermite_knot(positions[start].data(),
                 velocities[start].data(),
                 positions[start + 1].data(),
                 velocities[start + 1].data(),
                 u,
                 at.interval_s,
                 interpolated_position.data(),
                 interpolated_velocity.data());
    for (int j = 0; j < 3; ++j)
      if (!std::isfinite(interpolated_position[j]) || !std::isfinite(interpolated_velocity[j]))
        return invalid("sampled motion interpolated row is nonfinite");
    if (!std::isfinite(u) || u < 0 || u > 1)
      return invalid("sampled motion interpolation fraction is invalid");

    position = interpolated_position;
    velocity = interpolated_velocity;
    if (left) *left = start;
    if (fraction) *fraction = u;
    return success();
  }

  // Configure one platform motion law:
  // - linear: constant velocity from a reference epoch (static by default);
  // - sampled: authored knots with an optional attitude per knot.
  Kinematics::Kinematics(const Params& params, KinematicsLaw motion_law) : law(motion_law) {
    track.id = integer(params, "entity_id", 1);
    require(track.id > 0, "kinematics entity must be positive");

    if (law == KinematicsLaw::sampled) {
      sampled_motion = std::make_unique<SampledMotion>(params);

      // Without authored attitudes every knot keeps the identity track.attitude.
      const Params* attitude_rows = find(params, "attitudes");
      if (!attitude_rows) return;
      const std::size_t count = sampled_motion->count;
      const ParamList attitude_list = list(*attitude_rows, count, count);
      attitudes.resize(count);
      for (std::size_t i = 0; i < count; ++i) {
        const ParamList values = list(attitude_list.data[i], 4, 4);
        double value[4];
        for (std::size_t j = 0; j < 4; ++j) value[j] = number(values.data[j]);
        const Status status = knot_attitude(value, attitudes[i]);
        require(is_ok(status), status.message);
      }

      // Slerp turns at a constant rate about a fixed axis on each interval.
      interval_rates.assign(count > 1 ? count - 1 : 0, {0, 0, 0});
      const Status status =
          knot_rates(sampled_motion->times.data(), attitudes.data(), count, interval_rates.data());
      require(is_ok(status), status.message);
      return;
    }

    track.epoch = {integer(params, "reference_epoch_gps_ns", 0)};
    track.position = vector3(get(params, "position_m"));
    if (const Params* velocity = find(params, "velocity_m_s")) track.velocity = vector3(*velocity);
    track.attitude = quaternion(find(params, "attitude"));
  }

  ModelInfo Kinematics::info() const noexcept {
    return model_info(law == KinematicsLaw::sampled ? "curf.simulation.platform.sampled"
                                                    : "curf.simulation.platform.linear",
                      "IKinematics");
  }

  // A sampled law reserves knot_capacity knots here, so replace_knots never allocates:
  // 112 bytes per knot (time, position, velocity, attitude and interval rate). Spare
  // capacity beyond the authored knots is first checked against what the run's host pool
  // has left of its budget (work_limit when it does not fit), so an absurd knot_capacity
  // is refused instead of attempted. The check is not a reservation: nothing is drawn from
  // the pool (the vectors come from the C++ heap), so several sampled models can each pass
  // while together they exceed the budget.
  Status Kinematics::prepare(const RunContext& run) noexcept {
    if (prepared) return invalid("point model is already prepared");
    Status status = check_run_context(run);
    if (is_ok(status) && sampled_motion) status = reserve_knots(run);
    if (is_ok(status)) prepared = true;
    return status;
  }

  Status Kinematics::reserve_knots(const RunContext& run) noexcept {
    SampledMotion& motion = *sampled_motion;
    const std::size_t capacity = motion.capacity;
    constexpr std::size_t kKnotBytes = sizeof(double) + 2 * sizeof(std::array<double, 3>) +
                                       sizeof(std::array<double, 4>) +
                                       sizeof(std::array<double, 3>);
    if (capacity > motion.count) {
      PoolStats host{};
      const Status status = prepare_pool_stats(run, Device::host, host);
      if (!is_ok(status)) return status;
      const std::size_t left =
          host.budget_bytes > host.reserved_bytes ? host.budget_bytes - host.reserved_bytes : 0;
      if (capacity > left / kKnotBytes)
        return work_limit("sampled motion knot_capacity exceeds the host memory budget");
    }
    try {
      motion.times.reserve(capacity);
      motion.positions.reserve(capacity);
      motion.velocities.reserve(capacity);
      attitudes.reserve(capacity);
      interval_rates.reserve(capacity - 1);
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "sampled motion knot reservation failed");
    } catch (const std::length_error&) {
      return failure(StatusCode::out_of_memory, "sampled motion knot reservation failed");
    }
    return success();
  }

  Status pose_views(const TensorView& time,
                    const TensorView& position,
                    const TensorView& velocity,
                    const TensorView& attitude,
                    const TensorView& angular_velocity) noexcept {
    if (time.rank != 1) return invalid("kinematics time rank differs");
    const std::int64_t count = time.shape[0];
    const bool rates = !angular_velocity.empty();
    Status status = host_view(time, DType::f64, {count});
    if (is_ok(status)) status = host_view(position, DType::f64, {count, 3});
    if (is_ok(status)) status = host_view(velocity, DType::f64, {count, 3});
    if (is_ok(status)) status = host_view(attitude, DType::f64, {count, 4});
    if (is_ok(status) && rates) status = host_view(angular_velocity, DType::f64, {count, 3});
    // The rows are written densely, so the widths must match exactly.
    if (is_ok(status) && (position.shape[1] != 3 || velocity.shape[1] != 3 ||
                          attitude.shape[1] != 4 || (rates && angular_velocity.shape[1] != 3)))
      return invalid("pose output widths must be 3, 3, 4 and 3");
    if (!is_ok(status) || count == 0) return status;
    const TensorView outputs[] = {position, velocity, attitude, angular_velocity};
    for (int a = 0; a < 4 && is_ok(status); ++a) {
      if (outputs[a].empty()) continue;
      status = disjoint_views(outputs[a], time);
      for (int b = a + 1; b < 4 && is_ok(status); ++b)
        if (!outputs[b].empty()) status = disjoint_views(outputs[a], outputs[b]);
    }
    return status;
  }

  // Fill host f64 poses for each query time (seconds from `epoch`): position,
  // velocity and angular velocity [N,3], attitude [N,4]. Every query is
  // checked before any output is written, so a failure leaves the outputs
  // unchanged.
  Status Kinematics::pose(Epoch epoch,
                          const TensorView& time,
                          TensorView position,
                          TensorView velocity,
                          TensorView attitude,
                          TensorView angular_velocity) const noexcept {
    if (!prepared) return invalid("kinematics is not prepared");
    Status status = pose_views(time, position, velocity, attitude, angular_velocity);
    if (!is_ok(status)) return status;
    const std::int64_t query_count = time.shape[0];

    const double* query_s = host_data<double>(time);
    auto* position_out = host_data<double>(position);
    auto* velocity_out = host_data<double>(velocity);
    auto* attitude_out = host_data<double>(attitude);
    double* rate_out = angular_velocity.empty() ? nullptr : host_data<double>(angular_velocity);

    if (sampled_motion) {
      // Pass 0 only checks every query; pass 1 repeats the same pure
      // interpolation and writes. This avoids staging memory at execute time.
      for (int pass = 0; pass < 2; ++pass)
        for (std::int64_t i = 0; i < query_count; ++i) {
          std::array<double, 3> row_position{}, row_velocity{}, row_rate{};
          std::array<double, 4> row_attitude{};
          std::size_t left = 0;
          double fraction = 0;
          status = sampled_motion
                       ->evaluate(epoch, query_s[i], row_position, row_velocity, &left, &fraction);
          if (!is_ok(status)) return status;
          if (attitudes.empty())
            row_attitude = track.attitude;
          else {
            status = sampled_attitude(*this, left, fraction, row_attitude);
            if (!is_ok(status)) return status;
            // An exact knot takes the interval to its right; the last knot the
            // one to its left.
            if (!interval_rates.empty())
              row_rate = interval_rates[std::min(left, interval_rates.size() - 1)];
          }

          if (pass) {
            std::copy(row_position.begin(), row_position.end(), position_out + 3 * i);
            std::copy(row_velocity.begin(), row_velocity.end(), velocity_out + 3 * i);
            std::copy(row_attitude.begin(), row_attitude.end(), attitude_out + 4 * i);
            if (rate_out) std::copy(row_rate.begin(), row_rate.end(), rate_out + 3 * i);
          }
        }
      return success();
    }

    // Check every query first, so a linear pose that overflows writes nothing.
    for (std::int64_t i = 0; i < query_count; ++i) {
      const double query = query_s[i];
      if (!std::isfinite(query)) return invalid("kinematics time must be finite");
      const double elapsed_s = seconds(epoch, track.epoch, query);
      for (std::size_t j = 0; j < 3; ++j)
        if (!std::isfinite(track.position[j] + track.velocity[j] * elapsed_s))
          return invalid("linear pose overflows");
    }

    for (std::int64_t i = 0; i < query_count; ++i) {
      const double elapsed_s = seconds(epoch, track.epoch, query_s[i]);
      for (std::size_t j = 0; j < 3; ++j) {
        position_out[3 * i + j] = track.position[j] + track.velocity[j] * elapsed_s;
        velocity_out[3 * i + j] = track.velocity[j];
        if (rate_out) rate_out[3 * i + j] = 0;
      }
      std::copy(track.attitude.begin(), track.attitude.end(), attitude_out + 4 * i);
    }
    return success();
  }

  // Every refusal of construction, on raw arrays, plus the capacity; changes
  // nothing. The order differs from construction's: the knot count and array
  // sizes first, then the finiteness of every array, then the times, the
  // derived velocities and the attitudes.
  Status SampledKinematics::check_knots(const MotionKnots& knots) const noexcept {
    const SampledMotion& motion = *sampled_motion;
    const std::size_t count = knots.times_s.size();
    if (!count) return invalid("sampled motion needs at least one knot");
    if (count > motion.capacity)
      return failure(StatusCode::work_limit, "sampled motion knot count exceeds its knot_capacity");
    const std::span<const double> arrays[] = {knots.times_s,
                                              knots.positions_m,
                                              knots.velocities_m_s,
                                              knots.attitudes};
    for (const std::span<const double>& values : arrays)
      if (!values.data() && !values.empty())
        return invalid("sampled motion knot arrays are invalid");
    if (knots.positions_m.size() != 3 * count)
      return invalid("sampled motion positions need three values per knot");
    if (!knots.velocities_m_s.empty() && knots.velocities_m_s.size() != 3 * count)
      return invalid("sampled motion velocities need three values per knot");
    if (!knots.attitudes.empty() && knots.attitudes.size() != 4 * count)
      return invalid("sampled motion attitudes need four values per knot");
    for (const std::span<const double>& values : arrays)
      for (const double value : values)
        if (!std::isfinite(value)) return invalid("sampled motion knots must be finite");

    const double* times = knots.times_s.data();
    for (std::size_t i = 0; i < count; ++i) {
      const Status status = check_knot_time(knots.epoch, times, i);
      if (!is_ok(status)) return status;
    }
    const double* positions = knots.positions_m.data();
    if (knots.velocities_m_s.empty() && count >= 2) {
      const Status status = derive_knot_velocities(
          times,
          count,
          [&](std::size_t i, int j) { return positions[3 * i + j]; },
          nullptr);
      if (!is_ok(status)) return status;
    }
    if (knots.attitudes.empty()) return success();
    std::array<double, 4> start{}, end{};
    for (std::size_t i = 0; i < count; ++i) {
      Status status = knot_attitude(knots.attitudes.data() + 4 * i, end);
      if (!is_ok(status)) return status;
    }
    for (std::size_t i = 0; i + 1 < count; ++i) {
      (void)knot_attitude(knots.attitudes.data() + 4 * i, start);
      (void)knot_attitude(knots.attitudes.data() + 4 * (i + 1), end);
      const std::array<double, 4> pair[] = {start, end};
      const Status status = knot_rates(times + i, pair, 2, nullptr);
      if (!is_ok(status)) return status;
    }
    return success();
  }

  // Overwrite the knots within the reserved capacity, with the construction's
  // derivations: the vectors only shrink or grow within their capacity.
  Status SampledKinematics::replace_knots(const MotionKnots& knots) noexcept {
    const Status status = check_knots(knots);
    if (!is_ok(status)) return status;
    SampledMotion& motion = *sampled_motion;
    const std::size_t count = knots.times_s.size();
    const double* positions = knots.positions_m.data();
    motion.epoch = knots.epoch;
    motion.count = count;
    motion.times.resize(count);
    motion.positions.resize(count);
    motion.velocities.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
      motion.times[i] = knots.times_s[i];
      motion.positions[i] = {positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]};
    }
    if (!knots.velocities_m_s.empty()) {
      const double* velocities = knots.velocities_m_s.data();
      for (std::size_t i = 0; i < count; ++i)
        motion.velocities[i] = {velocities[3 * i], velocities[3 * i + 1], velocities[3 * i + 2]};
    } else if (count < 2) {
      motion.velocities[0] = {0, 0, 0};
    } else {
      (void)derive_knot_velocities(
          motion.times.data(),
          count,
          [&](std::size_t i, int j) { return motion.positions[i][j]; },
          motion.velocities.data());
    }

    if (knots.attitudes.empty()) {
      attitudes.clear();
      interval_rates.clear();
      return success();
    }
    attitudes.resize(count);
    for (std::size_t i = 0; i < count; ++i)
      (void)knot_attitude(knots.attitudes.data() + 4 * i, attitudes[i]);
    interval_rates.resize(count - 1);
    (void)knot_rates(motion.times.data(), attitudes.data(), count, interval_rates.data());
    return success();
  }
}  // namespace curf::scene::detail
