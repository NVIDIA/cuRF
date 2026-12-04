// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The built-in IPointScene model curf.simulation.scene.points: constant-velocity
 *        targets, each in the scene frame or in the body frame of a bound
 *        IKinematics, or trajectory targets on one shared knot grid.
 *
 * Construction reads all input once; prepare moves records into budgeted host
 * tensors, so queries do no allocation. A target with kinematics_entity names
 * one model of the repeated kinematics slot by its entity_id: its position_m
 * and velocity_m_s are then body-frame values, and a query places it with the
 * body pose at the query time.
 *
 * With `trajectory`, every target follows its own knots on the shared grid, with the
 * method of curf.simulation.platform.sampled (exact instants, the knot row at a knot,
 * cubic Hermite between knots, no extrapolation). The knot table is resident on the
 * device; evaluate locates each query time on the host and interpolates on the device,
 * and the host snapshot repeats the device arithmetic bit for bit. ITrajectoryScene
 * replaces the targets and knots in place at a re-arm.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <curf/core/diagnostics.hpp>
#include <curf/core/status.hpp>
#include <curf/core/tensor.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/executor.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <curf_internal/epoch.hpp>
#include <limits>
#include <new>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

#include "radio/radio_models.hpp"
#include "radio/rigid_motion.hpp"
#include "scene/point_kernels.hpp"

namespace curf::scene {
  namespace {
    namespace rigid = detail::rigid;
    using detail::align_device_bytes;
    using detail::DevicePointRow;
    using detail::DevicePose;
    using detail::launch_point_states;

    // Setup helpers throw Status; the registered factory returns it as is.
    void need(bool pass, const char* text) {
      if (!pass) throw invalid(text);
    }

    // Schemas check shapes, required fields and per-field ranges; the code below
    // checks cross-field rules. A coefficient is complex [real, imaginary];
    // vectors are [x,y,z].
    constexpr Params kZeroInteger = integer_value(0);
    constexpr Params kOneInteger = integer_value(1);
    constexpr Params kMaxInteger = integer_value(std::numeric_limits<std::int64_t>::max());
    constexpr Params kZeroReal = real_value(0.0);
    constexpr Params kFluctuationModels[] = {string_value("swerling_0"),
                                             string_value("swerling_1"),
                                             string_value("swerling_2"),
                                             string_value("swerling_3"),
                                             string_value("swerling_4")};
    constexpr ParamSchema kCoordinate{.type = ParamType::real,
                                      .description = param_string("Finite scene-frame coordinate "
                                                                  "in meters.")};
    constexpr ParamSchema kVelocityComponent{
        .type = ParamType::real,
        .description = param_string("Finite velocity component in meters per second.")};
    constexpr ParamSchema kCoefficientComponent{
        .type = ParamType::real,
        .description = param_string("Finite real or imaginary part of the dimensionless complex "
                                    "scattering coefficient.")};
    constexpr ParamSchema kRcsSchema{
        .type = ParamType::real,
        .description = param_string("Effective radar cross section in square meters; finite and "
                                    "at least 0."),
        .has_minimum = true,
        .minimum = kZeroReal};
    constexpr ParamSchema kIdSchema{
        .type = ParamType::integer,
        .description = param_string("Target ID, at least 0 (default: the target's position in "
                                    "the list)."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = kZeroInteger,
        .maximum = kMaxInteger};
    constexpr ParamSchema kFluctuationSchema{
        .type = ParamType::string,
        .description = param_string("Fluctuation model carried with the target for the RCS model "
                                    "to use: swerling_0 through swerling_4 (default swerling_0)."),
        .enum_values = kFluctuationModels,
        .enum_count = std::size(kFluctuationModels)};
    constexpr ParamSchema kEntitySchema{
        .type = ParamType::integer,
        .description = param_string("Entity ID of the bound kinematics model that carries the "
                                    "target, at least 1; absent places the target in the scene "
                                    "frame."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = kOneInteger,
        .maximum = kMaxInteger};
    constexpr ParamSchema kVec3{
        .type = ParamType::list,
        .description = param_string("Position [x, y, z] in meters at the scene epoch, in the "
                                    "scene frame or the carrying body's frame."),
        .element = &kCoordinate,
        .min_items = 3,
        .has_max_items = true,
        .max_items = 3};
    constexpr ParamSchema kVelocity3{
        .type = ParamType::list,
        .description = param_string("Velocity [x, y, z] in meters per second in the target's "
                                    "frame (default zero)."),
        .element = &kVelocityComponent,
        .min_items = 3,
        .has_max_items = true,
        .max_items = 3};
    constexpr ParamSchema kCoefficient{
        .type = ParamType::list,
        .description = param_string("Complex scattering coefficient [real, imaginary]."),
        .element = &kCoefficientComponent,
        .min_items = 2,
        .has_max_items = true,
        .max_items = 2};
    constexpr ParamField kPointFields[] = {
        {.name = param_string("position_m"), .schema = &kVec3, .required = true},
        {.name = param_string("velocity_m_s"), .schema = &kVelocity3},
        {.name = param_string("rcs_sqm"), .schema = &kRcsSchema, .required = true},
        {.name = param_string("id"), .schema = &kIdSchema},
        {.name = param_string("fluctuation_model"), .schema = &kFluctuationSchema},
        {.name = param_string("coefficient"), .schema = &kCoefficient},
        {.name = param_string("kinematics_entity"), .schema = &kEntitySchema}};
    constexpr ParamSchema kPoint{.type = ParamType::object,
                                 .description = param_string("One point target."),
                                 .fields = kPointFields,
                                 .field_count = std::size(kPointFields)};
    constexpr ParamSchema kPoints{.type = ParamType::list,
                                  .description = param_string("The point targets; omitted means "
                                                              "none."),
                                  .element = &kPoint};
    constexpr ParamSchema kEpochSchema{
        .type = ParamType::integer,
        .description = param_string("Absolute GPS epoch of the scene in signed 64-bit "
                                    "nanoseconds; target positions are given at this epoch "
                                    "(default 0).")};
    constexpr ParamSchema kCapacitySchema{
        .type = ParamType::integer,
        .description = param_string("Target slots to reserve, at least the number of listed "
                                    "targets (default: that number); live edits may fill the "
                                    "rest."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = kZeroInteger,
        .maximum = kMaxInteger};
    // Trajectory targets: one knot grid shared by every target, each target with one
    // position (and optionally one velocity) per knot.
    constexpr Params kMaxKnots = integer_value(std::numeric_limits<std::int32_t>::max());
    constexpr ParamSchema kKnotTimeSchema{
        .type = ParamType::real,
        .description = param_string("Finite knot time in seconds after the trajectory epoch.")};
    constexpr ParamSchema kKnotTimes{
        .type = ParamType::list,
        .description = param_string("Knot times in seconds after epoch_gps_ns, strictly "
                                    "increasing and each a representable instant; every "
                                    "trajectory target has one row per knot."),
        .element = &kKnotTimeSchema,
        .min_items = 1};
    constexpr ParamSchema kKnotPosition{
        .type = ParamType::list,
        .description = param_string("Scene-frame position [x, y, z] in meters at one knot."),
        .element = &kCoordinate,
        .min_items = 3,
        .has_max_items = true,
        .max_items = 3};
    constexpr ParamSchema kKnotVelocity{
        .type = ParamType::list,
        .description = param_string("Scene-frame velocity [x, y, z] in meters per second at one "
                                    "knot."),
        .element = &kVelocityComponent,
        .min_items = 3,
        .has_max_items = true,
        .max_items = 3};
    constexpr ParamSchema kKnotPositions{
        .type = ParamType::list,
        .description = param_string("One position per knot of times_s."),
        .element = &kKnotPosition,
        .min_items = 1};
    constexpr ParamSchema kKnotVelocities{
        .type = ParamType::list,
        .description = param_string("One velocity per knot of times_s (default: centered "
                                    "differences of the positions, one-sided at the ends, zero "
                                    "with one knot)."),
        .element = &kKnotVelocity,
        .min_items = 1};
    constexpr ParamField kTrajectoryPointFields[] = {
        {.name = param_string("positions_m"), .schema = &kKnotPositions, .required = true},
        {.name = param_string("velocities_m_s"), .schema = &kKnotVelocities},
        {.name = param_string("rcs_sqm"), .schema = &kRcsSchema, .required = true},
        {.name = param_string("id"), .schema = &kIdSchema},
        {.name = param_string("fluctuation_model"), .schema = &kFluctuationSchema},
        {.name = param_string("coefficient"), .schema = &kCoefficient}};
    constexpr ParamSchema kTrajectoryPoint{
        .type = ParamType::object,
        .description = param_string("One point target on the shared knots, in the scene frame."),
        .fields = kTrajectoryPointFields,
        .field_count = std::size(kTrajectoryPointFields)};
    constexpr ParamSchema kTrajectoryPoints{
        .type = ParamType::list,
        .description = param_string("The trajectory targets; omitted means none."),
        .element = &kTrajectoryPoint};
    constexpr ParamSchema kKnotEpochSchema{
        .type = ParamType::integer,
        .description = param_string("Absolute GPS epoch of the knot times in signed 64-bit "
                                    "nanoseconds.")};
    constexpr ParamSchema kKnotCapacitySchema{
        .type = ParamType::integer,
        .description = param_string("Knots to reserve per target, at least the number of "
                                    "times_s (default: that number); a re-arm may replace the "
                                    "knots with up to this many."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = kOneInteger,
        .maximum = kMaxKnots};
    constexpr ParamField kTrajectoryFields[] = {
        {.name = param_string("epoch_gps_ns"), .schema = &kKnotEpochSchema, .required = true},
        {.name = param_string("times_s"), .schema = &kKnotTimes, .required = true},
        {.name = param_string("knot_capacity"), .schema = &kKnotCapacitySchema},
        {.name = param_string("targets"), .schema = &kTrajectoryPoints}};
    constexpr ParamSchema kTrajectorySchema{
        .type = ParamType::object,
        .description = param_string("Targets on one shared knot grid, interpolated on the "
                                    "device: the knot row exactly at a knot, cubic Hermite "
                                    "positions with analytic velocities between knots and no "
                                    "extrapolation. Excludes targets and epoch_gps_ns."),
        .fields = kTrajectoryFields,
        .field_count = std::size(kTrajectoryFields)};
    constexpr ParamField kSceneFields[] = {
        {.name = param_string("epoch_gps_ns"), .schema = &kEpochSchema},
        {.name = param_string("targets"), .schema = &kPoints},
        {.name = param_string("target_capacity"), .schema = &kCapacitySchema},
        {.name = param_string("trajectory"), .schema = &kTrajectorySchema}};
    constexpr ParamSchema kSceneSchema{.type = ParamType::object,
                                       .description = param_string("Authored point targets with "
                                                                   "optional spare capacity."),
                                       .fields = kSceneFields,
                                       .field_count = std::size(kSceneFields)};
    constexpr const char* kTypeName = "curf.simulation.scene.points";

    // Decode a schema-validated [x,y,z]; a missing field (velocity) is zero.
    std::array<double, 3> vector(const Params* row) {
      return row ? vector3(*row) : std::array<double, 3>{};
    }

    // Per-record checks shared by authored and live targets. IDs are not
    // checked for uniqueness.
    bool valid(const PointTarget& target) noexcept {
      const PointState& state = target.state;
      if (target.fluctuation_model > 4 || !std::isfinite(state.effective_rcs_sqm) ||
          state.effective_rcs_sqm < 0 || !std::isfinite(state.coefficient[0]) ||
          !std::isfinite(state.coefficient[1]))
        return false;
      for (unsigned i = 0; i < 3; ++i)
        if (!std::isfinite(state.position_m[i]) || !std::isfinite(state.velocity_m_per_s[i]))
          return false;
      return true;
    }

    // A trajectory target's scattering fields; its position and velocity are unused.
    bool valid_scattering(const PointTarget& target) noexcept {
      PointTarget at_rest = target;
      at_rest.state.position_m = {};
      at_rest.state.velocity_m_per_s = {};
      return valid(at_rest);
    }

    // Knot rules shared by configuration and re-arm (check_trajectories): finite, strictly
    // increasing, representable times.
    Status check_knot_grid(Epoch epoch, std::span<const double> times) noexcept {
      if (times.empty()) return invalid("point scene trajectory needs at least one knot");
      for (std::size_t i = 0; i < times.size(); ++i) {
        if (!std::isfinite(times[i])) return invalid("point scene trajectory knots must be finite");
        if (i && !(times[i] > times[i - 1]))
          return invalid("point scene trajectory times must increase strictly");
        if (!is_ok(detail::check_knot_time(epoch, times.data(), i)))
          return invalid("point scene trajectory time is not representable");
      }
      return success();
    }

    // One target's knots: finite positions [count, 3] and velocities [count, 3] (null:
    // derived, which must not overflow), within the interpolation bound on every interval
    // (knot_interpolation_bounded). Configuration and check_trajectories both call it, so
    // they refuse the same knots with the same messages. One pass: each knot's velocity is
    // read or derived once, and bounds the interval that ends at it.
    Status check_knot_row(const double* times,
                          std::size_t count,
                          const double* positions,
                          const double* velocities) noexcept {
      for (std::size_t j = 0; j < 3 * count; ++j)
        if (!std::isfinite(positions[j]) || (velocities && !std::isfinite(velocities[j])))
          return invalid("point scene trajectory knots must be finite");
      if (count < 2) return success();
      const auto position = [&](std::size_t i, int j) { return positions[3 * i + j]; };
      // The velocities of knots k - 1 and k, given or derived as derive_knot_velocities
      // derives them.
      std::array<double, 3> previous{}, current{};
      for (std::size_t k = 0; k < count; ++k) {
        if (velocities)
          std::copy_n(velocities + 3 * k, 3, current.data());
        else if (!detail::derived_knot_velocity(times, count, position, k, current.data()))
          return invalid("point scene trajectory derived velocity overflows");
        if (k && !detail::knot_interpolation_bounded(times[k - 1],
                                                     times[k],
                                                     positions + 3 * (k - 1),
                                                     positions + 3 * k,
                                                     previous.data(),
                                                     current.data()))
          return invalid("point scene trajectory knots can overflow the interpolation");
        previous = current;
      }
      return success();
    }

    // Write one checked target's knots into its table row (DeviceKnot layout): positions at
    // row[k], velocities at row[stride + k], derived as curf.simulation.platform.sampled
    // derives them when `velocities` is null.
    void fill_knot_row(const double* times,
                       std::size_t count,
                       const double* positions,
                       const double* velocities,
                       detail::DeviceKnot* row,
                       std::size_t stride) noexcept {
      for (std::size_t k = 0; k < count; ++k)
        row[k] = {positions[3 * k], positions[3 * k + 1], positions[3 * k + 2]};
      detail::DeviceKnot* rates = row + stride;
      if (velocities) {
        for (std::size_t k = 0; k < count; ++k)
          rates[k] = {velocities[3 * k], velocities[3 * k + 1], velocities[3 * k + 2]};
      } else if (count < 2) {
        rates[0] = {0, 0, 0};
      } else {
        (void)detail::derive_knot_velocities(
            times,
            count,
            [&](std::size_t i, int j) { return positions[3 * i + j]; },
            rates);
      }
    }

    // Decode a row's RCS, coefficient, ID (default `index`) and fluctuation model; omitted
    // fields keep the PointTarget defaults.
    void scattering_fields(const Params& row, std::size_t index, PointTarget& target) {
      target.state.effective_rcs_sqm = number(get(row, "rcs_sqm"));
      if (const Params* coefficient = find(row, "coefficient"))
        target.state.coefficient = {number(coefficient->value.list.data[0]),
                                    number(coefficient->value.list.data[1])};
      target.target_id = index;
      if (const Params* id = find(row, "id")) {
        need(id->value.integer >= 0, "point scene id must be nonnegative");
        target.target_id = static_cast<std::uint64_t>(id->value.integer);
      }
      if (const Params* fluctuation = find(row, "fluctuation_model")) {
        const std::string_view model(fluctuation->value.string.data,
                                     fluctuation->value.string.size);
        need(model.size() == 10 && model.substr(0, 9) == "swerling_" && model[9] >= '0' &&
                 model[9] <= '4',
             "point scene fluctuation_model must be swerling_0 through swerling_4");
        target.fluctuation_model = static_cast<std::uint32_t>(model[9] - '0');
      }
    }

    // Decode a plain target list; a missing list is empty. Omitted IDs use list order;
    // omitted scattering fields keep the PointTarget defaults. `entities` receives each
    // target's kinematics_entity, 0 for the scene frame.
    std::vector<PointTarget> targets(const Params* list, std::vector<std::uint64_t>& entities) {
      std::vector<PointTarget> result;
      entities.clear();
      if (!list) return result;
      result.reserve(list->value.list.size);
      for (std::size_t i = 0; i < list->value.list.size; ++i) {
        const Params& row = list->value.list.data[i];
        PointTarget target{};
        target.state.position_m = vector(find(row, "position_m"));
        target.state.velocity_m_per_s = vector(find(row, "velocity_m_s"));
        scattering_fields(row, i, target);
        std::uint64_t entity = 0;
        if (const Params* body = find(row, "kinematics_entity")) {
          need(body->value.integer > 0, "point scene kinematics_entity must be positive");
          entity = static_cast<std::uint64_t>(body->value.integer);
        }
        need(valid(target), "point scene target is invalid");
        result.push_back(target);
        entities.push_back(entity);
      }
      return result;
    }

    // Targets that share an ID share their RCS fluctuation draws, which may be intended (the
    // scatterers of one body fading together) or a copied row. Logs one warning naming the
    // first target, in list order, that repeats an earlier target's ID, and returns whether it
    // logged. `list` names the target list in the warning. Allocation failure skips the warning.
    bool warn_shared_ids(std::span<const PointTarget> targets, const char* list) noexcept {
      if (targets.size() < 2) return false;
      try {
        std::vector<std::pair<std::uint64_t, std::size_t>> order(targets.size());
        for (std::size_t i = 0; i < targets.size(); ++i) order[i] = {targets[i].target_id, i};
        std::sort(order.begin(), order.end());
        std::size_t repeats = 0, earlier = 0, later = targets.size(), group = 0;
        for (std::size_t k = 1; k < order.size(); ++k) {
          if (order[k].first != order[k - 1].first) {
            group = k;
            continue;
          }
          ++repeats;
          if (order[k].second < later) {
            later = order[k].second;
            earlier = order[group].second;
          }
        }
        if (!repeats) return false;
        char text[512];
        std::snprintf(text,
                      sizeof(text),
                      "%s: %s[%zu] has the id %llu of %s[%zu] (%zu target%s repeat%s an "
                      "earlier target's id); targets with one id share their RCS fluctuation "
                      "draws, so give each target its own id unless that is intended",
                      kTypeName,
                      list,
                      later,
                      static_cast<unsigned long long>(targets[later].target_id),
                      list,
                      earlier,
                      repeats,
                      repeats == 1 ? "" : "s",
                      repeats == 1 ? "s" : "");
        log(LogLevel::warning, text);
        return true;
      } catch (...) {
        return false;
      }
    }

    // Byte size of `count` records, checked against the signed tensor-size range.
    std::size_t bytes(std::size_t count, std::size_t record_size) {
      need(count <= std::size_t(INT64_MAX) / record_size, "point scene storage size overflows");
      return count * record_size;
    }

    // Seconds from anchor to epoch. Subtracting integer nanoseconds first keeps
    // small differences exact at a large absolute epoch.
    Status delta(Epoch epoch, Epoch anchor, double& value) noexcept {
      std::int64_t difference_ns = 0;
      if (!internal::subtract_epoch_ns(epoch.gps_ns, anchor.gps_ns, difference_ns))
        return invalid("point scene relative epoch overflows");
      value = static_cast<double>(difference_ns) * 1e-9;
      return success();
    }

    // Trivial records in a host Tensor charged to the run budget. size is the
    // reserved capacity, which can exceed the number of live points.
    template <class T>
    struct Rows {
      Tensor storage;
      std::size_t size = 0;

      T* data() noexcept { return static_cast<T*>(storage.data()); }

      [[nodiscard]] const T* data() const noexcept { return static_cast<const T*>(storage.data()); }

      // Copy pending rows into new storage and free the setup vector. The
      // caller has checked the byte size and that pending fits in capacity.
      Status prepare(const RunContext& run,
                     std::vector<T>& pending,
                     std::size_t capacity) noexcept {
        static_assert(std::is_trivially_destructible_v<T> &&
                      std::is_nothrow_default_constructible_v<T>);
        size = capacity;
        if (capacity) {
          const std::int64_t shape[] = {static_cast<std::int64_t>(capacity * sizeof(T))};
          const Status status = prepare_tensor(run, DType::u8, Device::host, shape, storage);
          if (!is_ok(status)) return status;
          if (reinterpret_cast<std::uintptr_t>(storage.data()) % alignof(T))
            return invalid("point scene host storage alignment differs");
          auto* rows = ::new (storage.data()) T[capacity];
          std::copy(pending.begin(), pending.end(), rows);
        }
        std::vector<T>().swap(pending);
        return success();
      }
    };

    // One body's pose at a query time: position, velocity, rotation, angular velocity.
    struct BodyPose {
      rigid::Vec3 position{}, velocity{}, angular_velocity{};
      rigid::Quat attitude{1, 0, 0, 0};
    };

    // anchor_ moves with live edits. pending_* vectors exist only until prepare.
    // A failed prepare is final; prepared_ keeps queries off partial storage.
    // bodies_[k] is the k-th bound kinematics model; body_of_[i] the body index of
    // target row i, or -1 for the scene frame. poses_ caches each body's pose for
    // the query being answered; queries come from one thread at a time.
    // Re-arm replaces its points through replace_targets, or with a trajectory through
    // replace_trajectories; it keeps nothing from the collection itself.
    //
    // With a trajectory (trajectory_), every row follows the shared knot grid
    // (knot_epoch_, knot_times_[0, knot_count_)): knots_ is the host table of
    // capacity_ rows of 2 * knot_capacity_ DeviceKnot (positions, then velocities) and
    // device_knots_ its device copy, which evaluate reads in place. Until prepare,
    // pending_knots_ holds the configured rows densely, 2 * knot_count_ DeviceKnot each.
    class Scene final : public IPointScene,
                        public ITrajectoryScene,
                        public IModelBinder,
                        public CollectionIndependent,
                        public IParamUpdateModel {
      bool bound_ = false, prepare_attempted_ = false, prepared_ = false;
      // Whether this model has warned of targets sharing an ID (warn_shared_ids): once per
      // configuration, at construction or else at the first re-arm that shares one. A re-arm
      // checks only when its IDs differ from the rows it replaces (rearm_ids_changed).
      bool warned_shared_ids_ = false;
      std::int64_t capacity_ = 0;
      Epoch anchor_{};
      std::size_t dynamic_count_ = 0;
      std::vector<PointTarget> pending_targets_;
      std::vector<std::uint64_t> entities_;
      Rows<PointTarget> targets_;
      Rows<std::int32_t> body_of_;
      std::vector<std::int32_t> pending_body_of_;
      std::vector<const IKinematics*> bodies_;
      mutable std::vector<BodyPose> poses_;
      // Host staging for one evaluate call's upload, and the pose rows of one
      // body over the call's times (batch_poses), grown on demand.
      mutable std::vector<std::byte> staging_;
      mutable std::vector<double> pose_rows_;

      bool trajectory_ = false;
      Epoch knot_epoch_{};
      std::size_t knot_count_ = 0, knot_capacity_ = 0;
      std::vector<double> pending_times_;
      std::vector<detail::DeviceKnot> pending_knots_;
      Rows<double> knot_times_;
      Rows<detail::DeviceKnot> knots_;
      Tensor device_knots_;
      Stream upload_stream_;  // The setup stream that writes device_knots_.

      // evaluate's workspace: rows, then elapsed times, then poses [time, body]; with a
      // trajectory, one located knot per time.
      struct EvaluateLayout {
        std::size_t elapsed, poses, bytes;
      };
      EvaluateLayout evaluate_layout(std::size_t times, std::size_t count) const noexcept {
        EvaluateLayout layout{};
        if (trajectory_) {
          layout.bytes = times * sizeof(detail::DeviceKnotTime);
          return layout;
        }
        layout.elapsed = align_device_bytes(count * sizeof(DevicePointRow));
        layout.poses = layout.elapsed + align_device_bytes(times * sizeof(double));
        layout.bytes = layout.poses + times * bodies_.size() * sizeof(DevicePose);
        return layout;
      }

      // Knots per table row: positions, then velocities.
      std::size_t knot_row() const noexcept { return 2 * knot_capacity_; }

      // Where epoch + offset_s falls on the knot grid (locate_knot), with the scene's
      // refusals; changes nothing.
      Status locate(Epoch epoch, double offset_s, detail::DeviceKnotTime& out) const noexcept {
        if (!std::isfinite(offset_s)) return invalid("point scene is not prepared or time differs");
        detail::KnotLocation at{};
        const Status status =
            detail::locate_knot(knot_epoch_, knot_times_.data(), knot_count_, epoch, offset_s, at);
        if (status.code == StatusCode::not_supported)
          return failure(StatusCode::not_supported,
                         "point scene trajectory query is outside coverage");
        if (!is_ok(status)) return status;
        if (!at.exact && (!std::isfinite(at.fraction) || at.fraction < 0 || at.fraction > 1))
          return invalid("point scene trajectory interpolation fraction is invalid");
        out = {at.fraction,
               at.interval_s,
               static_cast<std::int32_t>(at.left),
               static_cast<std::int32_t>(at.exact)};
        return success();
      }

      // Row i's trajectory state at a located time, as the device computes it.
      PointState trajectory_placed(std::size_t row,
                                   const detail::DeviceKnotTime& at) const noexcept {
        PointState state = targets_.data()[row].state;
        detail::trajectory_state(knots_.data() + row * knot_row(),
                                 knot_capacity_,
                                 at,
                                 state.position_m.data(),
                                 state.velocity_m_per_s.data());
        return state;
      }

      // Copy the first `rows` table rows to the device on upload_stream_ and wait.
      Status upload_knots(std::size_t rows) const noexcept {
        if (!rows) return success();
        const Status status =
            cuda_status(cudaMemcpyAsync(device_knots_.data(),
                                        knots_.data(),
                                        rows * knot_row() * sizeof(detail::DeviceKnot),
                                        cudaMemcpyHostToDevice,
                                        upload_stream_.handle()));
        const Status completion = upload_stream_.synchronize();
        return is_ok(status) ? completion : status;
      }

      // Read the trajectory parameters (configuration only; throws Status).
      void configure_trajectory(const Params& params, const Params& trajectory) {
        const Params* plain = find(params, "targets");
        need(plain == nullptr || plain->value.list.size == 0,
             "point scene targets and trajectory are exclusive; list trajectory targets under "
             "trajectory.targets");
        need(find(params, "epoch_gps_ns") == nullptr,
             "point scene epoch_gps_ns does not apply with a trajectory; use "
             "trajectory.epoch_gps_ns");
        trajectory_ = true;
        knot_epoch_.gps_ns = get(trajectory, "epoch_gps_ns").value.integer;
        const Params& times = get(trajectory, "times_s");
        for (std::size_t k = 0; k < times.value.list.size; ++k)
          pending_times_.push_back(number(times.value.list.data[k]));
        knot_count_ = knot_capacity_ = pending_times_.size();
        if (const Params* reserved = find(trajectory, "knot_capacity")) {
          need(reserved->value.integer >= 1 &&
                   static_cast<std::uint64_t>(reserved->value.integer) >= knot_count_,
               "point scene trajectory knot_capacity is less than its knot count");
          knot_capacity_ = static_cast<std::size_t>(reserved->value.integer);
        }
        Status status = check_knot_grid(knot_epoch_, pending_times_);
        if (!is_ok(status)) throw status;

        // The authored knots stay dense (2 * knot_count_ per target) until prepare, which
        // spreads them to the knot_capacity_ stride in budgeted storage; a large
        // knot_capacity allocates nothing here.
        const Params* rows = find(trajectory, "targets");
        const std::size_t count = rows ? rows->value.list.size : 0;
        pending_knots_.resize(count * 2 * knot_count_);
        std::vector<double> positions(3 * knot_count_), velocities(3 * knot_count_);
        for (std::size_t i = 0; i < count; ++i) {
          const Params& row = rows->value.list.data[i];
          PointTarget target{};
          scattering_fields(row, i, target);
          need(valid_scattering(target), "point scene target is invalid");
          const Params& position_rows = get(row, "positions_m");
          const Params* velocity_rows = find(row, "velocities_m_s");
          need(position_rows.value.list.size == knot_count_,
               "point scene trajectory positions_m needs one row per knot");
          need(velocity_rows == nullptr || velocity_rows->value.list.size == knot_count_,
               "point scene trajectory velocities_m_s needs one row per knot");
          for (std::size_t k = 0; k < knot_count_; ++k) {
            const std::array<double, 3> p = vector3(position_rows.value.list.data[k]);
            std::copy(p.begin(), p.end(), positions.begin() + std::ptrdiff_t(3 * k));
            if (velocity_rows) {
              const std::array<double, 3> v = vector3(velocity_rows->value.list.data[k]);
              std::copy(v.begin(), v.end(), velocities.begin() + std::ptrdiff_t(3 * k));
            }
          }
          const double* rates = velocity_rows ? velocities.data() : nullptr;
          status = check_knot_row(pending_times_.data(), knot_count_, positions.data(), rates);
          if (!is_ok(status)) throw status;
          fill_knot_row(pending_times_.data(),
                        knot_count_,
                        positions.data(),
                        rates,
                        pending_knots_.data() + i * 2 * knot_count_,
                        knot_count_);
          pending_targets_.push_back(target);
          entities_.push_back(0);
        }
      }

      // Every bound body's pose at epoch + time_offset_s.
      Status body_poses(Epoch epoch, double time_offset_s) const noexcept {
        for (std::size_t k = 0; k < bodies_.size(); ++k) {
          double time[1] = {time_offset_s}, position[3], velocity[3], attitude[4], rate[3];
          const auto view = [](double* data, std::uint8_t rank, std::int64_t width) {
            TensorView out{data, DType::f64, Device::host, rank, 0, -1, {1}};
            if (rank == 2) out.shape[1] = width;
            return out;
          };
          const Status status = bodies_[k]->pose(epoch,
                                                 view(time, 1, 1),
                                                 view(position, 2, 3),
                                                 view(velocity, 2, 3),
                                                 view(attitude, 2, 4),
                                                 view(rate, 2, 3));
          if (!is_ok(status)) return status;
          BodyPose& pose = poses_[k];
          pose.position = {position[0], position[1], position[2]};
          pose.velocity = {velocity[0], velocity[1], velocity[2]};
          pose.angular_velocity = {rate[0], rate[1], rate[2]};
          pose.attitude = {attitude[0], attitude[1], attitude[2], attitude[3]};
          if (!rigid::normalize(pose.attitude))
            return invalid("point scene body attitude is not a finite quaternion");
        }
        return success();
      }

      // A row's scene state at elapsed_s after the scene epoch: x = x0 + u elapsed in
      // its frame; on a body, p + R x and v + w x (R x) + R u.
      PointState placed(std::size_t row, double elapsed_s) const noexcept {
        PointState state = targets_.data()[row].state;
        for (unsigned d = 0; d < 3; ++d)
          state.position_m[d] += elapsed_s * state.velocity_m_per_s[d];
        const std::int32_t body = body_of_.data()[row];
        if (body < 0) return state;
        const BodyPose& pose = poses_[std::size_t(body)];
        const rigid::Vec3 lever =
            rigid::rotate(pose.attitude,
                          {state.position_m[0], state.position_m[1], state.position_m[2]});
        const rigid::Vec3 carried = rigid::rotate(
            pose.attitude,
            {state.velocity_m_per_s[0], state.velocity_m_per_s[1], state.velocity_m_per_s[2]});
        const rigid::Vec3 spin = rigid::cross(pose.angular_velocity, lever);
        for (unsigned d = 0; d < 3; ++d) {
          state.position_m[d] = pose.position[d] + lever[d];
          state.velocity_m_per_s[d] = pose.velocity[d] + spin[d] + carried[d];
        }
        return state;
      }

     public:
      static constexpr ModelSlotInfo kSlots[] = {
          {"kinematics", "IKinematics", 1, 0, 0, true, true}};

      // Throws Status on invalid configuration.
      explicit Scene(const Params& params) {
        config::Error error{};
        // A large finite node cap: the composition applies the real budget, and the
        // default 65,536 nodes would cap long parameter lists a second time.
        config::Limits limits;
        limits.max_nodes = std::size_t{1} << 26;
        const Status status = config::validate_params(kSceneSchema, params, error, limits);
        if (!is_ok(status)) throw status;

        if (const Params* trajectory = find(params, "trajectory"))
          configure_trajectory(params, *trajectory);
        else {
          if (const Params* epoch = find(params, "epoch_gps_ns"))
            anchor_.gps_ns = epoch->value.integer;
          pending_targets_ = targets(find(params, "targets"), entities_);
        }
        dynamic_count_ = pending_targets_.size();
        warned_shared_ids_ =
            warn_shared_ids(pending_targets_, trajectory_ ? "trajectory.targets" : "targets");
        capacity_ = static_cast<std::int64_t>(dynamic_count_);
        if (const Params* capacity = find(params, "target_capacity")) {
          need(capacity->value.integer >= 0 &&
                   static_cast<std::uint64_t>(capacity->value.integer) >= dynamic_count_,
               "point scene target_capacity is too small");
          capacity_ = capacity->value.integer;
        }
        bytes(static_cast<std::size_t>(capacity_), sizeof(PointTarget));
        if (trajectory_) {
          // Host and device tables of capacity_ x knot_capacity_ x 48 bytes each.
          const auto rows = static_cast<std::size_t>(capacity_);
          need(
              rows == 0 || knot_row() <= std::size_t(INT64_MAX) / sizeof(detail::DeviceKnot) / rows,
              "point scene storage size overflows");
        }
      }

      ModelInfo info() const noexcept override {
        // IPointScene 1.1: device evaluate.
        return {kTypeName, "IPointScene", 1, 1, 0, ReusePolicy::block_retired};
      }

      // Resolves every target's kinematics_entity to one bound model.
      Status bind(const ModelBindings& bindings) noexcept override {
        if (bound_ || prepare_attempted_) return invalid("point scene is already bound");
        if (trajectory_ && bindings.size(0))
          return invalid("point scene trajectory targets ride no kinematics model; bind none");
        try {
          for (std::size_t k = 0; k < bindings.size(0); ++k) {
            const auto* body = dynamic_cast<const IKinematics*>(bindings.at(0, k));
            if (!body) return invalid("point scene kinematics binding is not an IKinematics");
            for (const IKinematics* other : bodies_)
              if (other->entity_id() == body->entity_id())
                return invalid("point scene kinematics bindings share an entity_id");
            bodies_.push_back(body);
          }
          poses_.assign(bodies_.size(), BodyPose{});
          pending_body_of_.assign(static_cast<std::size_t>(capacity_), -1);
          for (std::size_t i = 0; i < entities_.size(); ++i) {
            if (entities_[i] == 0) continue;
            std::int32_t found = -1;
            for (std::size_t k = 0; k < bodies_.size(); ++k)
              if (bodies_[k]->entity_id() == entities_[i]) found = static_cast<std::int32_t>(k);
            if (found < 0)
              return invalid("point scene kinematics_entity matches no bound kinematics model");
            pending_body_of_[i] = found;
          }
        } catch (const std::bad_alloc&) {
          return failure(StatusCode::out_of_memory, "point scene binding allocation failed");
        }
        bound_ = true;
        return success();
      }

      std::int64_t target_capacity() const noexcept override { return capacity_; }

      // Only one attempt is allowed; prepared_ is set after every array succeeds.
      Status prepare(const RunContext& run) noexcept override {
        if (prepare_attempted_) return invalid("point scene preparation was already attempted");
        prepare_attempted_ = true;
        if (!bound_) pending_body_of_.assign(static_cast<std::size_t>(capacity_), -1);
        for (const std::uint64_t entity : entities_)
          if (entity != 0 && !bound_)
            return invalid("point scene kinematics_entity matches no bound kinematics model");
        Status status =
            targets_.prepare(run, pending_targets_, static_cast<std::size_t>(capacity_));
        if (is_ok(status))
          status = body_of_.prepare(run, pending_body_of_, static_cast<std::size_t>(capacity_));
        if (is_ok(status) && trajectory_) status = prepare_trajectory(run);
        if (is_ok(status)) prepared_ = true;
        return status;
      }

      // The knot tables: host rows and their device copy, both charged to the run's budgets
      // (a capacity that does not fit is refused here), uploaded once and then only by
      // replace_trajectories. The dense configured knots are spread to the knot_capacity_
      // stride; unused knot slots are zero.
      Status prepare_trajectory(const RunContext& run) noexcept {
        const auto rows = static_cast<std::size_t>(capacity_);
        Status status = knot_times_.prepare(run, pending_times_, knot_capacity_);
        std::vector<detail::DeviceKnot> none;
        if (is_ok(status)) status = knots_.prepare(run, none, rows * knot_row());
        if (is_ok(status)) {
          detail::DeviceKnot* table = knots_.data();
          std::fill_n(table, rows * knot_row(), detail::DeviceKnot{});
          const std::size_t dense = 2 * knot_count_;
          for (std::size_t i = 0; i < pending_knots_.size() / std::max<std::size_t>(dense, 1);
               ++i) {
            const detail::DeviceKnot* source = pending_knots_.data() + i * dense;
            std::copy_n(source, knot_count_, table + i * knot_row());
            std::copy_n(source + knot_count_, knot_count_, table + i * knot_row() + knot_capacity_);
          }
        }
        std::vector<detail::DeviceKnot>().swap(pending_knots_);
        if (!is_ok(status) || !rows) return status;
        const std::int64_t shape[] = {
            static_cast<std::int64_t>(rows * knot_row() * sizeof(detail::DeviceKnot))};
        status = prepare_tensor(run, DType::u8, Device::cuda, shape, device_knots_);
        if (is_ok(status)) status = prepare_stream(run, upload_stream_);
        if (is_ok(status)) status = upload_knots(dynamic_count_);
        return status;
      }

      // Every state and the output capacity are checked before output or
      // count is written. Queries never advance stored motion.
      Status snapshot(Epoch epoch,
                      double time_offset_s,
                      std::span<PointTarget> output,
                      std::size_t& count) const noexcept override {
        if (!prepared_ || !std::isfinite(time_offset_s))
          return invalid("point scene is not prepared or time differs");
        if (trajectory_) return trajectory_snapshot(epoch, time_offset_s, output, count);
        double elapsed_s = 0;
        Status status = delta(epoch, anchor_, elapsed_s);
        if (!is_ok(status)) return status;
        elapsed_s += time_offset_s;
        status = body_poses(epoch, time_offset_s);
        if (!is_ok(status)) return status;
        if (output.size() < dynamic_count_)
          return failure(StatusCode::work_limit, "point scene output capacity is too small");

        for (std::size_t i = 0; i < dynamic_count_; ++i) {
          const PointState state = placed(i, elapsed_s);
          for (unsigned d = 0; d < 3; ++d)
            if (!std::isfinite(state.position_m[d]) || !std::isfinite(state.velocity_m_per_s[d]))
              return invalid("point scene propagated position is nonfinite");
        }
        for (std::size_t i = 0; i < dynamic_count_; ++i) {
          output[i] = targets_.data()[i];
          output[i].state = placed(i, elapsed_s);
        }
        count = dynamic_count_;
        return success();
      }

      // snapshot with a trajectory: every row at one located time. With no rows nothing is
      // placed, so the time needs no knot coverage.
      Status trajectory_snapshot(Epoch epoch,
                                 double time_offset_s,
                                 std::span<PointTarget> output,
                                 std::size_t& count) const noexcept {
        detail::DeviceKnotTime at{};
        if (dynamic_count_) {
          const Status status = locate(epoch, time_offset_s, at);
          if (!is_ok(status)) return status;
        }
        if (output.size() < dynamic_count_)
          return failure(StatusCode::work_limit, "point scene output capacity is too small");
        for (std::size_t i = 0; i < dynamic_count_; ++i) {
          const PointState state = trajectory_placed(i, at);
          for (unsigned d = 0; d < 3; ++d)
            if (!std::isfinite(state.position_m[d]) || !std::isfinite(state.velocity_m_per_s[d]))
              return invalid("point scene propagated position is nonfinite");
        }
        for (std::size_t i = 0; i < dynamic_count_; ++i) {
          output[i] = targets_.data()[i];
          output[i].state = trajectory_placed(i, at);
        }
        count = dynamic_count_;
        return success();
      }

      // evaluate with a trajectory: the host locates every time on the knot grid (the
      // first refusal in time order is returned) and uploads one DeviceKnotTime per time;
      // the kernel interpolates every (time, row) from the resident knot table.
      Status trajectory_evaluate(Epoch epoch,
                                 std::span<const double> t_s,
                                 std::size_t count,
                                 TensorView state,
                                 const ExecCtx& ctx) const noexcept {
        const std::size_t times = t_s.size();
        const std::size_t bytes = evaluate_layout(times, count).bytes;
        if (ctx.workspace.device != Device::cuda || ctx.workspace.dtype != DType::u8 ||
            ctx.workspace.rank != 1 || ctx.workspace.shape[0] < static_cast<std::int64_t>(bytes))
          return invalid("point scene evaluate workspace is too small");
        try {
          if (staging_.size() < bytes) staging_.resize(bytes);
        } catch (...) {
          return failure(StatusCode::out_of_memory, "point scene staging allocation failed");
        }
        auto* located = reinterpret_cast<detail::DeviceKnotTime*>(staging_.data());
        for (std::size_t t = 0; t < times; ++t) {
          const Status status = locate(epoch, t_s[t], located[t]);
          if (!is_ok(status)) return status;
        }
        auto* device = static_cast<std::byte*>(ctx.workspace.data);
        const Status status = cuda_status(
            cudaMemcpyAsync(device, staging_.data(), bytes, cudaMemcpyHostToDevice, ctx.stream));
        if (!is_ok(status)) return status;
        return detail::launch_trajectory_states(
            static_cast<const detail::DeviceKnot*>(device_knots_.data()),
            knot_capacity_,
            count,
            reinterpret_cast<const detail::DeviceKnotTime*>(device),
            times,
            static_cast<double*>(state.data),
            ctx.stream);
      }

      std::size_t evaluate_workspace_bytes(std::size_t times,
                                           std::size_t count) const noexcept override {
        return evaluate_layout(times, count).bytes;
      }

      // Every bound body's poses at all `t_s` into poses [time, body], with one
      // pose() call per body over every time. Each row is a pure function of
      // its time, so the rows equal those of one-time calls bit for bit.
      Status batch_poses(Epoch epoch,
                         std::span<const double> t_s,
                         DevicePose* poses) const noexcept {
        const std::size_t times = t_s.size(), bodies = bodies_.size();
        const auto view = [times](double* data, std::uint8_t rank, std::int64_t width) {
          TensorView out{data, DType::f64, Device::host, rank, 0, -1, {std::int64_t(times)}};
          if (rank == 2) out.shape[1] = width;
          return out;
        };
        double* position = pose_rows_.data();
        double* velocity = position + 3 * times;
        double* attitude = velocity + 3 * times;
        double* rate = attitude + 4 * times;
        for (std::size_t k = 0; k < bodies; ++k) {
          const Status status = bodies_[k]->pose(epoch,
                                                 view(const_cast<double*>(t_s.data()), 1, 1),
                                                 view(position, 2, 3),
                                                 view(velocity, 2, 3),
                                                 view(attitude, 2, 4),
                                                 view(rate, 2, 3));
          if (!is_ok(status)) return status;
          for (std::size_t t = 0; t < times; ++t) {
            rigid::Quat turn{attitude[4 * t],
                             attitude[4 * t + 1],
                             attitude[4 * t + 2],
                             attitude[4 * t + 3]};
            if (!rigid::normalize(turn))
              return invalid("point scene body attitude is not a finite quaternion");
            DevicePose& out = poses[t * bodies + k];
            for (unsigned d = 0; d < 3; ++d) {
              out.position[d] = position[3 * t + d];
              out.velocity[d] = velocity[3 * t + d];
              out.angular_velocity[d] = rate[3 * t + d];
            }
            for (unsigned d = 0; d < 4; ++d) out.attitude[d] = turn[d];
          }
        }
        return success();
      }

      // elapsed and poses one time at a time with one-time pose() calls
      // (body_poses); the first failure in time order is returned.
      Status poses_by_time(Epoch epoch,
                           std::span<const double> t_s,
                           double base_s,
                           double* elapsed,
                           DevicePose* poses) const noexcept {
        for (std::size_t t = 0; t < t_s.size(); ++t) {
          if (!std::isfinite(t_s[t])) return invalid("point scene is not prepared or time differs");
          elapsed[t] = base_s + t_s[t];
          if (bodies_.empty()) continue;
          const Status status = body_poses(epoch, t_s[t]);
          if (!is_ok(status)) return status;
          for (std::size_t k = 0; k < bodies_.size(); ++k) {
            const BodyPose& pose = poses_[k];
            DevicePose& out = poses[t * bodies_.size() + k];
            for (unsigned d = 0; d < 3; ++d) {
              out.position[d] = pose.position[d];
              out.velocity[d] = pose.velocity[d];
              out.angular_velocity[d] = pose.angular_velocity[d];
            }
            for (unsigned d = 0; d < 4; ++d) out.attitude[d] = pose.attitude[d];
          }
        }
        return success();
      }

      // The host computes each time's elapsed seconds and every body's pose, as
      // snapshot does, and uploads them with the rows in one copy; the kernel
      // places every (time, row). Poses come from one pose() call per body over
      // all times (batch_poses); when anything fails they are evaluated again
      // one time at a time (poses_by_time), so the refusal is the first in time
      // order, as one-time evaluation reports it. The staging is pageable, so
      // the copy has read it when cudaMemcpyAsync returns.
      Status evaluate(Epoch epoch,
                      std::span<const double> t_s,
                      std::size_t count,
                      TensorView state,
                      const ExecCtx& ctx) const noexcept override {
        if (!prepared_) return invalid("point scene is not prepared");
        if (count != dynamic_count_) return invalid("point scene evaluate count differs");
        const std::size_t times = t_s.size();
        if (state.dtype != DType::f64 || state.device != Device::cuda || state.rank != 3 ||
            state.shape[0] != static_cast<std::int64_t>(times) ||
            state.shape[1] != static_cast<std::int64_t>(count) || state.shape[2] != 6)
          return invalid("point scene evaluate state differs");
        Status status = validate_dense_view(state);
        if (!is_ok(status)) return status;
        if (!times || !count) return success();
        if (trajectory_) return trajectory_evaluate(epoch, t_s, count, state, ctx);
        const EvaluateLayout layout = evaluate_layout(times, count);
        if (ctx.workspace.device != Device::cuda || ctx.workspace.dtype != DType::u8 ||
            ctx.workspace.rank != 1 ||
            ctx.workspace.shape[0] < static_cast<std::int64_t>(layout.bytes))
          return invalid("point scene evaluate workspace is too small");
        double base_s = 0;
        status = delta(epoch, anchor_, base_s);
        if (!is_ok(status)) return status;
        try {
          if (staging_.size() < layout.bytes) staging_.resize(layout.bytes);
          if (!bodies_.empty() && pose_rows_.size() < 13 * times) pose_rows_.resize(13 * times);
        } catch (...) {
          return failure(StatusCode::out_of_memory, "point scene staging allocation failed");
        }

        auto* rows = reinterpret_cast<DevicePointRow*>(staging_.data());
        for (std::size_t i = 0; i < count; ++i) {
          const PointState& source = targets_.data()[i].state;
          DevicePointRow& row = rows[i];
          for (unsigned d = 0; d < 3; ++d) {
            row.position[d] = source.position_m[d];
            row.velocity[d] = source.velocity_m_per_s[d];
          }
          row.body = body_of_.data()[i];
        }
        auto* elapsed = reinterpret_cast<double*>(staging_.data() + layout.elapsed);
        auto* poses = reinterpret_cast<DevicePose*>(staging_.data() + layout.poses);
        bool batched = true;
        for (std::size_t t = 0; t < times && batched; ++t) {
          batched = std::isfinite(t_s[t]);
          elapsed[t] = base_s + t_s[t];
        }
        if (batched && !bodies_.empty()) batched = is_ok(batch_poses(epoch, t_s, poses));
        if (!batched) {
          status = poses_by_time(epoch, t_s, base_s, elapsed, poses);
          if (!is_ok(status)) return status;
        }

        auto* device = static_cast<std::byte*>(ctx.workspace.data);
        status = cuda_status(cudaMemcpyAsync(device,
                                             staging_.data(),
                                             layout.bytes,
                                             cudaMemcpyHostToDevice,
                                             ctx.stream));
        if (!is_ok(status)) return status;
        return launch_point_states(reinterpret_cast<const DevicePointRow*>(device),
                                   count,
                                   reinterpret_cast<const double*>(device + layout.elapsed),
                                   reinterpret_cast<const DevicePose*>(device + layout.poses),
                                   bodies_.size(),
                                   times,
                                   static_cast<double*>(state.data),
                                   ctx.stream);
      }

      Status check_targets(Epoch /*epoch*/,
                           std::span<const PointTarget> targets) const noexcept override {
        if (!prepared_) return invalid("point scene is not prepared");
        if (trajectory_)
          return invalid("point scene has trajectory targets; replace them with trajectory knots");
        if (targets.size() > static_cast<std::size_t>(capacity_))
          return failure(StatusCode::work_limit, "point live target count exceeds capacity");
        for (const PointTarget& target : targets)
          if (!valid(target)) return invalid("point live target is invalid");
        return success();
      }

      // Configuration's knot and scattering rules (check_knot_grid, check_knot_row,
      // valid_scattering) on raw arrays, plus the array sizes and the reserved capacities.
      // Velocities are given for every target or for none (configuration takes them per
      // target), and the size and scattering refusals word the flat arrays.
      Status check_trajectories(std::span<const PointTarget> targets,
                                const TrajectoryKnots& knots) const noexcept override {
        if (!prepared_) return invalid("point scene is not prepared");
        if (!trajectory_)
          return invalid("point scene has no trajectory; replace its targets without knots");
        if (targets.size() > static_cast<std::size_t>(capacity_))
          return failure(StatusCode::work_limit, "point trajectory target count exceeds capacity");
        const std::span<const double> arrays[] = {knots.times_s,
                                                  knots.positions_m,
                                                  knots.velocities_m_s};
        for (const std::span<const double>& values : arrays)
          if (!values.data() && !values.empty())
            return invalid("point scene trajectory knot arrays are invalid");
        if ((!targets.data() && !targets.empty()))
          return invalid("point scene trajectory targets are invalid");
        const std::size_t count = knots.times_s.size();
        if (!count) return invalid("point scene trajectory needs at least one knot");
        if (count > knot_capacity_)
          return failure(StatusCode::work_limit,
                         "point scene trajectory knot count exceeds its knot_capacity");
        const std::size_t values = 3 * count * targets.size();
        if (knots.positions_m.size() != values)
          return invalid("point scene trajectory positions need three values per target and knot");
        if (!knots.velocities_m_s.empty() && knots.velocities_m_s.size() != values)
          return invalid("point scene trajectory velocities need three values per target and knot");
        for (const PointTarget& target : targets)
          if (!valid_scattering(target)) return invalid("point live target is invalid");
        Status status = check_knot_grid(knots.epoch, knots.times_s);
        if (!is_ok(status)) return status;
        const double* velocities =
            knots.velocities_m_s.empty() ? nullptr : knots.velocities_m_s.data();
        for (std::size_t i = 0; i < targets.size(); ++i) {
          status = check_knot_row(knots.times_s.data(),
                                  count,
                                  knots.positions_m.data() + 3 * count * i,
                                  velocities ? velocities + 3 * count * i : nullptr);
          if (!is_ok(status)) return status;
        }
        return success();
      }

      // Whether a re-arm's targets have other IDs, in order, than the rows they replace. Rows
      // already checked without a warning hold no shared ID, so the same IDs need no new check
      // (a dwell loop that keeps its targets pays one comparison, not a sort).
      bool rearm_ids_changed(std::span<const PointTarget> targets) const noexcept {
        if (targets.size() != dynamic_count_) return true;
        const PointTarget* rows = targets_.data();
        for (std::size_t i = 0; i < targets.size(); ++i)
          if (targets[i].target_id != rows[i].target_id) return true;
        return false;
      }

      // Overwrite the targets, the knot grid and the first targets.size() table rows, then
      // copy those rows to the device and wait, so later work on any stream reads them. Not
      // atomic: the caller serializes all scene access, and no earlier work still reads the
      // table. The host table differs from the device only after a failed copy, which the
      // Session latches as the run fault.
      Status replace_trajectories(std::span<const PointTarget> targets,
                                  const TrajectoryKnots& knots) noexcept override {
        const Status status = check_trajectories(targets, knots);
        if (!is_ok(status)) return status;
        if (!warned_shared_ids_ && rearm_ids_changed(targets))
          warned_shared_ids_ = warn_shared_ids(targets, "replacement trajectory targets");
        const std::size_t count = knots.times_s.size();
        std::copy(targets.begin(), targets.end(), targets_.data());
        std::copy(knots.times_s.begin(), knots.times_s.end(), knot_times_.data());
        knot_epoch_ = knots.epoch;
        knot_count_ = count;
        dynamic_count_ = targets.size();
        const double* velocities =
            knots.velocities_m_s.empty() ? nullptr : knots.velocities_m_s.data();
        for (std::size_t i = 0; i < targets.size(); ++i)
          fill_knot_row(knot_times_.data(),
                        count,
                        knots.positions_m.data() + 3 * count * i,
                        velocities ? velocities + 3 * count * i : nullptr,
                        knots_.data() + i * knot_row(),
                        knot_capacity_);
        return upload_knots(targets.size());
      }

      // Replaces the points and resets their anchor; replaced points are in the scene
      // frame. Not atomic: the caller serializes all scene access.
      Status replace_targets(Epoch anchor, std::span<const PointTarget> targets) noexcept override {
        const Status status = check_targets(anchor, targets);
        if (!is_ok(status)) return status;
        if (!warned_shared_ids_ && rearm_ids_changed(targets))
          warned_shared_ids_ = warn_shared_ids(targets, "replacement targets");

        std::copy(targets.begin(), targets.end(), targets_.data());
        std::fill_n(body_of_.data(), targets.size(), -1);
        dynamic_count_ = targets.size();
        anchor_ = anchor;
        return success();
      }
    };
  }  // namespace

  Status register_point_scene_models(Registry& registry) noexcept {
    ModelRegistration registration{{kTypeName, "IPointScene", 1, 1, 0, ReusePolicy::block_retired},
                                   &kSceneSchema,
                                   {nullptr,
                                    [](void*, const Params& params, IModel*& output) noexcept {
                                      return create_model<Scene>(output, params);
                                    },
                                    delete_model},
                                   {}};
    registration.models = Scene::kSlots;
    registration.model_count = static_cast<std::int32_t>(std::size(Scene::kSlots));
    return registry.add_model(registration);
  }
}  // namespace curf::scene
