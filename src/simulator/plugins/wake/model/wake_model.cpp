// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf.wake.vessels: binding, the one-sea and span checks, the queried-region
 * union, the producers' horizons and reservations, sampling and the registration. Calls the
 * wake leaves unchanged go to the base; otherwise the base writes its rows into a reserved
 * buffer, the producers write their values, and one kernel composes the caller's columns.
 */
#include "model/wake_model.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <curf/core/diagnostics.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <curf_internal/device_scope.hpp>
#include <iterator>
#include <limits>
#include <new>
#include <string>
#include <utility>

#include "film/film_producer.hpp"
#include "kelvin/kelvin_field.hpp"
#include "model/compose_columns.hpp"
#include "model/json_text.hpp"
#include "sampling/pass_through.hpp"

namespace curf::wake {
  namespace {
    using internal::DeviceScope;

    constexpr std::uint32_t kSeaSlot = 0;
    constexpr std::uint32_t kVesselsSlot = 1;
    constexpr std::uint32_t kTimelineSlot = 2;
    constexpr double kInfinity = std::numeric_limits<double>::infinity();

    // Calls never overlap: sample() writes the reserved base-row buffer on the call stream,
    // and the base seas order their own calls the same way.
    constexpr ModelInfo kWakeInfo{"curf.wake.vessels",
                                  "IEnvironmentModel",
                                  1,
                                  0,
                                  kWakeCapabilities,
                                  ReusePolicy::gpu_complete};

    // k of one EnvField bit (interfaces.hpp).
    constexpr int field_components(std::uint32_t bit) noexcept {
      switch (bit) {
        case kEnvSlope:
        case kEnvWindVelocity:
        case kEnvDisplacement:
        case kEnvAmbientSlope:
          return 2;
        case kEnvOrbitalVelocity:
          return 3;
        default:
          return 1;
      }
    }

    // K of a field mask: the sum of the fields' k.
    constexpr int column_count(std::uint32_t fields) noexcept {
      int columns = 0;
      for (int bit = 0; bit < 32; ++bit)
        if ((fields >> bit) & 1u) columns += field_components(1u << bit);
      return columns;
    }
    static_assert(column_count(kWakeCapabilities) == kMaxColumns,
                  "kMaxColumns is the column count of every field the wake can provide");

    // The base fields one call requests for `fields`: those the base provides, and its slope
    // for an ambient slope it lacks.
    std::uint32_t base_request(std::uint32_t fields, std::uint32_t provided) noexcept {
      std::uint32_t request = fields & provided;
      if ((fields & kEnvAmbientSlope) != 0 && (provided & kEnvAmbientSlope) == 0)
        request |= kEnvSlope;
      return request;
    }

    // The base field whose columns a field's columns start from, in the base's rows of
    // base_fields (a base_request): the field itself, the base's slope for an ambient slope
    // the base lacks, or 0 for a wake column.
    std::uint32_t base_source(std::uint32_t field, std::uint32_t base_fields) noexcept {
      if ((base_fields & field) != 0) return field;
      if (field == kEnvAmbientSlope && (base_fields & kEnvSlope) != 0) return kEnvSlope;
      return 0u;
    }

    // The first column of a base field in the base's rows of base_fields.
    int base_column(std::uint32_t source, std::uint32_t base_fields) noexcept {
      return column_count(base_fields & (source - 1u));
    }

    // The source of each column of `fields` (ascending bit order): the base's rows of
    // base_fields (a base_request), or a wake column.
    ColumnMap column_map(std::uint32_t fields, std::uint32_t base_fields) noexcept {
      ColumnMap map;
      map.base_columns = column_count(base_fields);
      for (int bit = 0; bit < 32; ++bit) {
        const std::uint32_t field = 1u << bit;
        if ((fields & field) == 0) continue;
        const std::uint32_t source = base_source(field, base_fields);
        const int first = source != 0 ? base_column(source, base_fields) : 0;
        for (int component = 0; component < field_components(field); ++component)
          map.source[map.columns++] =
              source != 0 ? static_cast<std::int8_t>(first + component) : ColumnMap::kWakeColumn;
      }
      return map;
    }

    bool device_tensor(const TensorView& view,
                       DType dtype,
                       int rank,
                       std::int32_t device,
                       bool allow_null) noexcept {
      return (allow_null || view.data != nullptr) && view.device == Device::cuda &&
             view.device_id == device && view.dtype == dtype && view.rank == rank;
    }
  }  // namespace

  WakeModel::WakeModel(const Params& params) : parameters_(read_wake_parameters(params)) {
    if (parameters_.components.kelvin) {
      kelvin::KelvinSettings settings;
      settings.k_cap_rad_m = parameters_.kelvin_k_max_rad_m;
      settings.history_s = parameters_.kelvin_history_s;
      settings.refinement = {parameters_.kelvin_refinement.x,
                             parameters_.kelvin_refinement.z,
                             parameters_.kelvin_refinement.t};
      settings.frozen = parameters_.evaluation == Evaluation::frozen;
      settings.frozen_epoch_gps_ns = parameters_.frozen_epoch_gps_ns;
      for (const VesselOverrides& vessel : parameters_.vessels)
        if (const auto& scale = vessel[VesselParameter::kelvin_amplitude_scale])
          settings.amplitude_scales.push_back({vessel.mesh_id, *scale});
      producers_.push_back(std::make_unique<kelvin::KelvinField>(settings));
    }
    const WakeComponents& components = parameters_.components;
    if (components.film || components.bubbles || components.foam) {
      film::FilmOptions options;
      options.film = components.film;
      options.bubbles = components.bubbles;
      options.foam = components.foam;
      options.fade_threshold_db = parameters_.fade_threshold_db;
      options.max_age_s = parameters_.max_age_s;
      options.frozen = parameters_.evaluation == Evaluation::frozen;
      options.frozen_epoch_gps_ns = parameters_.frozen_epoch_gps_ns;
      auto producer = std::make_unique<film::FilmProducer>(options, parameters_.vessels);
      film_ = producer.get();
      producers_.push_back(std::move(producer));
    }
  }

  WakeModel::~WakeModel() {
    producers_.clear();
    if (base_rows_ != nullptr) cudaFree(base_rows_);
    if (values_ != nullptr) cudaFree(values_);
  }

  ModelInfo WakeModel::info() const noexcept { return kWakeInfo; }

  Status WakeModel::bind(const ModelBindings& bindings) noexcept {
    if (bound_) return invalid("curf.wake.vessels binds once");
    auto* sea = dynamic_cast<IEnvironmentModel*>(bindings.at(kSeaSlot));
    const auto* timeline = dynamic_cast<const ITimeline*>(bindings.at(kTimelineSlot));
    if (sea == nullptr)
      return invalid("curf.wake.vessels needs a sea that is an IEnvironmentModel");
    if (timeline == nullptr) return invalid("curf.wake.vessels needs a timeline");
    TimelineDescription description{};
    Status status = timeline->describe(description);
    if (!is_ok(status)) return status;
    if (!description.bounded || timeline->total_windows() < 0)
      return invalid(
          "curf.wake.vessels refuses an open-ended timeline: the span needs the "
          "last window");

    return guarded_setup([&]() -> Status {
      std::vector<VesselTrack> vessels;
      for (std::size_t index = 0; index < bindings.size(kVesselsSlot); ++index) {
        const auto* mesh = dynamic_cast<const IRigidMesh*>(bindings.at(kVesselsSlot, index));
        if (mesh == nullptr)
          return invalid(
              "curf.wake.vessels vessels must be meshes (IRigidMesh), such as "
              "curf.complex_scene.mesh");
        vessels.push_back(VesselTrack{mesh, nullptr});
      }
      // Overrides are keyed by the mesh id; each must name exactly one bound vessel.
      for (const VesselOverrides& overrides : parameters_.vessels) {
        const std::ptrdiff_t matches =
            std::count_if(vessels.begin(), vessels.end(), [&](const VesselTrack& vessel) {
              return vessel.mesh->mesh_label() == overrides.mesh_id;
            });
        if (matches == 0)
          return invalid("curf.wake.vessels vessels names a mesh_id no bound vessel has");
        if (matches > 1)
          return invalid(
              "curf.wake.vessels vessels names a mesh_id that several bound "
              "vessels share");
      }
      base_ = sea;
      timeline_ = timeline;
      vessels_ = std::move(vessels);
      bound_ = true;
      return success();
    });
  }

  Status WakeModel::check_vessel_seas() const noexcept {
    const IEnvironmentModel* root = root_environment(base_);
    for (const VesselTrack& vessel : vessels_) {
      const auto* driven = dynamic_cast<const IEnvironmentSource*>(vessel.mesh->mesh_kinematics());
      if (driven == nullptr || driven->environment() == nullptr) continue;
      if (root_environment(driven->environment()) == root) continue;
      try {
        log(LogLevel::error,
            "curf.wake.vessels: the kinematics of mesh id " +
                std::to_string(vessel.mesh->mesh_label()) +
                " move on another sea than the wake's base sea; bind one sea to both");
      } catch (...) {  // NOLINT(bugprone-empty-catch): logging is best effort
      }
      return invalid(
          "curf.wake.vessels: a vessel's kinematics move on another sea than the wake's base "
          "sea; bind one sea to both (see the log for the mesh id)");
    }
    return success();
  }

  Status WakeModel::prepare(const RunContext& run) noexcept {
    if (!bound_) return invalid("curf.wake.vessels prepare needs bind first");
    if (prepared_) return invalid("curf.wake.vessels is already prepared");
    Status status = check_vessel_seas();
    if (!is_ok(status)) return status;
    if (run.device < 0) return invalid("curf.wake.vessels needs a CUDA device");
    for (VesselTrack& vessel : vessels_) {
      if (vessel.mesh->mesh_kinematics() == nullptr)
        return invalid("curf.wake.vessels vessels need kinematics (a bound track)");
      vessel.track = wake_track(vessel.mesh->mesh_kinematics());
    }

    status = run_span(*timeline_, span_);
    if (!is_ok(status)) return status;
    // With a cap, the largest history any region can need; without one, each reservation
    // checks the history of its regions.
    const double history = parameters_.max_age_s.value_or(0.0);
    status = check_tracks(vessels_, span_, span_.first_s - history, span_.last_s);
    if (!is_ok(status)) return status;

    // The water moves with the root sea's current (ISeaCurrent).
    ProducerSetup setup;
    setup.vessels = &vessels_;
    setup.span = &span_;
    setup.sea = base_;
    if (const auto* current = dynamic_cast<const ISeaCurrent*>(root_environment(base_)))
      current->surface_current_mps(setup.current_mps);
    setup.max_age_s = parameters_.max_age_s;
    setup.device = run.device;
    setup.diagnostics = parameters_.diagnostics;
    if (!producers_.empty()) {
      DeviceScope scope;
      status = scope.enter(run.device);
      for (const std::unique_ptr<WakeProducer>& producer : producers_)
        if (is_ok(status)) status = producer->prepare(setup);
      if (!is_ok(status)) return status;
    }

    device_ = run.device;
    prepared_ = true;
    if (parameters_.diagnostics) log_prepared();
    return success();
  }

  WorkspaceRequirements WakeModel::workspace_requirements(
      std::int32_t pulses_per_block) const noexcept {
    if (base_ != nullptr) return base_->workspace_requirements(pulses_per_block);
    return IEnvironmentModel::workspace_requirements(pulses_per_block);
  }

  std::uint32_t WakeModel::fields() const noexcept {
    if (base_ == nullptr) return 0u;
    const std::uint32_t provided = base_->fields();
    const std::uint32_t ambient = (provided & kEnvSlope) != 0 ? kEnvAmbientSlope : 0u;
    return provided | ambient | kWakeFields;
  }

  Status WakeModel::history_s(const ProducerReservation& reservation,
                              double& history,
                              std::vector<double>& producer_histories) noexcept {
    // Each component's own history for the regions (Kelvin's horizon, the film's, bubbles'
    // and foam's windows), capped by max_age_s; the longest covers them all. With every
    // component off it is 0 over a bounded union; an unbounded union makes the Kelvin reach
    // unbounded.
    const double cap = parameters_.max_age_s.value_or(kInfinity);
    producer_histories.assign(producers_.size(), 0.0);
    if (producers_.empty()) {
      history = std::min(cap, reservation.region.bounded ? 0.0 : kInfinity);
      return success();
    }
    history = 0.0;
    for (std::size_t index = 0; index < producers_.size(); ++index) {
      double producer_s = 0.0;
      const Status status = producers_[index]->horizon(reservation, producer_s);
      if (!is_ok(status)) return status;
      producer_histories[index] = std::min(cap, producer_s);
      history = std::max(history, producer_histories[index]);
    }
    return success();
  }

  Status WakeModel::reserve_samples(const EnvSampleCapacity& capacity,
                                    const ExecCtx& context) noexcept {
    if (!prepared_) return invalid("curf.wake.vessels reserve_samples needs prepare first");
    if (context.device != device_)
      return invalid("curf.wake.vessels call device differs from the prepared device");
    if (capacity.max_points < 0 || capacity.max_times < 0)
      return invalid("curf.wake.vessels reserve_samples max_points and max_times must be >= 0");
    if (capacity.fields == 0 || (capacity.fields & ~fields()) != 0)
      return invalid(
          "curf.wake.vessels reserve_samples fields must be a nonzero subset of "
          "fields()");
    for (int axis = 0; axis < 2; ++axis)
      if (std::isnan(capacity.region_min_m[axis]) || std::isnan(capacity.region_max_m[axis]) ||
          capacity.region_min_m[axis] > capacity.region_max_m[axis])
        return invalid(
            "curf.wake.vessels reserve_samples region needs edges that are not "
            "NaN and min <= max");
    if (!(std::isfinite(capacity.time_before_s) && capacity.time_before_s >= 0.0 &&
          std::isfinite(capacity.time_after_s) && capacity.time_after_s >= 0.0))
      return invalid(
          "curf.wake.vessels reserve_samples time_before_s and time_after_s must be finite "
          "and >= 0");

    // The union with the earlier accepted regions; nothing changes until the call succeeds.
    bool box_bounded = true;
    for (int axis = 0; axis < 2; ++axis)
      box_bounded = box_bounded && std::isfinite(capacity.region_min_m[axis]) &&
                    std::isfinite(capacity.region_max_m[axis]);
    WakeRegion region = region_;
    if (!region.known) {
      region.bounded = box_bounded;
      for (int axis = 0; axis < 2; ++axis) {
        region.min_m[axis] = capacity.region_min_m[axis];
        region.max_m[axis] = capacity.region_max_m[axis];
      }
    } else if (region.bounded && box_bounded) {
      for (int axis = 0; axis < 2; ++axis) {
        region.min_m[axis] = std::min(region.min_m[axis], capacity.region_min_m[axis]);
        region.max_m[axis] = std::max(region.max_m[axis], capacity.region_max_m[axis]);
      }
    } else {
      region.bounded = false;
    }
    // The time reach: the largest any reservation asked for.
    region.time_before_s =
        std::max(region.known ? region.time_before_s : 0.0, capacity.time_before_s);
    region.time_after_s = std::max(region.known ? region.time_after_s : 0.0, capacity.time_after_s);
    region.known = true;
    // Kelvin refuses an unbounded union itself; the film's history does not depend on it.
    if (!region.bounded && !parameters_.max_age_s && !parameters_.components.kelvin)
      return invalid(
          "curf.wake.vessels reserve_samples: an unknown or unbounded region "
          "needs max_age_s");

    // A later reservation keeps what the earlier ones allowed.
    EnvSampleCapacity grown{};
    grown.max_points = capacity.max_points;
    grown.max_times = capacity.max_times;
    grown.fields = capacity.fields;
    if (reserved_) {
      grown.max_points = std::max(grown.max_points, reserved_capacity_.max_points);
      grown.max_times = std::max(grown.max_times, reserved_capacity_.max_times);
      grown.fields |= reserved_capacity_.fields;
    }

    DeviceScope scope;
    Status status = scope.enter(device_);
    if (!is_ok(status)) return status;

    // The larger buffers go into new allocations that replace the old ones only once the
    // whole call has succeeded, so a refused call leaves sample()'s buffers in place.
    // cudaMalloc synchronizes the device; it happens only when a capacity grows.
    const std::uint32_t base_fields = base_->fields();
    const std::size_t base_floats =
        static_cast<std::size_t>(grown.max_points) *
        static_cast<std::size_t>(column_count(base_request(grown.fields, base_fields)));
    const std::size_t value_floats =
        producers_.empty() ? 0 : static_cast<std::size_t>(grown.max_points) * kValueSlots;
    float* grown_rows = nullptr;
    float* grown_values = nullptr;
    const auto release = [&] {
      if (grown_rows != nullptr) cudaFree(grown_rows);
      if (grown_values != nullptr) cudaFree(grown_values);
    };
    if (base_floats > base_rows_capacity_)
      status = cuda_status(
          cudaMalloc(reinterpret_cast<void**>(&grown_rows), base_floats * sizeof(float)));
    if (is_ok(status) && value_floats > values_capacity_)
      status = cuda_status(
          cudaMalloc(reinterpret_cast<void**>(&grown_values), value_floats * sizeof(float)));

    // The base reserves the capacity's base fields (its slope for an ambient slope it lacks)
    // and, before the film's first state, its wind for one point, which the film's fade age
    // reads.
    EnvSampleCapacity forwarded = capacity;
    forwarded.fields = base_request(capacity.fields, base_fields);
    if (film_ != nullptr && !film_->reserved() && (base_fields & kEnvWindVelocity) != 0) {
      forwarded.fields |= kEnvWindVelocity;
      forwarded.max_points = std::max<std::int64_t>(forwarded.max_points, 1);
      forwarded.max_times = std::max<std::int32_t>(forwarded.max_times, 1);
    }
    if (is_ok(status) && forwarded.fields != 0) status = base_->reserve_samples(forwarded, context);
    if (!is_ok(status)) {
      release();
      return status;
    }

    // Each producer's history for the union; the tracks must cover the longest; then each
    // producer's pending state for its own history.
    ProducerReservation reservation;
    reservation.region = region;
    reservation.capacity = grown;
    reservation.max_age_s = parameters_.max_age_s;
    reservation.context = &context;
    double history = 0.0;
    std::vector<double> producer_histories;
    try {
      status = history_s(reservation, history, producer_histories);
    } catch (...) {
      status =
          failure(StatusCode::out_of_memory, "curf.wake.vessels reservation allocation failed");
    }
    if (is_ok(status) && (!parameters_.max_age_s || !producers_.empty()))
      status = check_tracks(vessels_, span_, span_.first_s - history, span_.last_s);
    for (std::size_t index = 0; index < producers_.size() && is_ok(status); ++index) {
      reservation.history_s = producer_histories[index];
      status = producers_[index]->reserve(reservation);
    }
    if (!is_ok(status)) {
      release();
      return status;
    }

    // Everything succeeded: the new buffers and every producer's pending state become current.
    if (grown_rows != nullptr) {
      if (base_rows_ != nullptr) cudaFree(base_rows_);
      base_rows_ = grown_rows;
      base_rows_capacity_ = base_floats;
    }
    if (grown_values != nullptr) {
      if (values_ != nullptr) cudaFree(values_);
      values_ = grown_values;
      values_capacity_ = value_floats;
    }
    for (const std::unique_ptr<WakeProducer>& producer : producers_) producer->commit();

    reserved_capacity_ = grown;
    reserved_ = true;
    region_ = region;
    history_in_use_s_ = history;
    if (parameters_.diagnostics) {
      log_reservation();
      if (film_ != nullptr) film_->log_vessels();
    }
    return success();
  }

  Status WakeModel::check_view_metadata(std::uint32_t fields,
                                        const TensorView& points,
                                        const TensorView& anchor,
                                        const TensorView& times,
                                        const TensorView& time_index,
                                        const EnvSampleOptions& options,
                                        const TensorView& out,
                                        int columns) const noexcept {
    const bool empty = points.rank == 2 && points.shape[0] == 0;
    if (!device_tensor(points, DType::f32, 2, device_, empty) || points.shape[0] < 0 ||
        points.shape[1] != 3)
      return invalid(
          "curf.wake.vessels sample points must be CUDA f32 [N, 3] on the call "
          "device");
    const std::int64_t point_count = points.shape[0];
    if (!device_tensor(anchor, DType::f64, 1, device_, empty) || anchor.shape[0] != 3)
      return invalid("curf.wake.vessels sample anchor must be CUDA f64 [3] on the call device");
    if (!device_tensor(times, DType::f64, 1, device_, empty) || times.shape[0] < 0 ||
        (point_count > 0 && times.shape[0] == 0))
      return invalid(
          "curf.wake.vessels sample times must be CUDA f64 [M] on the call device, "
          "M > 0 when N > 0");
    if (!device_tensor(time_index, DType::u32, 1, device_, empty) ||
        time_index.shape[0] != point_count)
      return invalid(
          "curf.wake.vessels sample time_index must be CUDA u32 [N] on the call "
          "device");
    if (!device_tensor(out, DType::f32, 2, device_, empty) || out.shape[0] != point_count ||
        out.shape[1] != columns)
      return invalid("curf.wake.vessels sample out must be CUDA f32 [N, K] on the call device");
    if (!(options.k_max_rad_m > 0.0)) return invalid("curf.wake.vessels sample k_max must be > 0");
    if ((fields & ~reserved_capacity_.fields) != 0)
      return invalid("curf.wake.vessels sample field was not reserved");
    if (point_count > reserved_capacity_.max_points ||
        times.shape[0] > reserved_capacity_.max_times)
      return failure(StatusCode::work_limit,
                     "curf.wake.vessels sample has more points or times than reserved");
    return success();
  }

  Status WakeModel::sample(std::uint32_t fields,
                           Epoch epoch,
                           const TensorView& points,
                           const TensorView& anchor,
                           const TensorView& times,
                           const TensorView& time_index,
                           const EnvSampleOptions& options,
                           TensorView out,
                           const ExecCtx& context) const noexcept {
    if (!reserved_) return invalid("curf.wake.vessels sample needs reserve_samples first");
    if (fields == 0 || (fields & ~this->fields()) != 0)
      return invalid("curf.wake.vessels sample fields must be a nonzero subset of fields()");
    if ((fields & ~reserved_capacity_.fields) != 0)
      return invalid("curf.wake.vessels sample field was not reserved");
    // An ambient slope the base lacks is copied from its slope, which the base call includes.
    const std::uint32_t base_fields = base_request(fields, base_->fields());
    if (base_fields == fields && (fields & producer_fields()) == 0)
      return base_->sample(fields, epoch, points, anchor, times, time_index, options, out, context);

    if (context.device != device_)
      return invalid("curf.wake.vessels call device differs from the prepared device");
    if (column_count(fields) > kMaxColumns)
      return invalid("curf.wake.vessels sample fields have more columns than the contract's");
    const ColumnMap map = column_map(fields, base_fields);
    Status status =
        check_view_metadata(fields, points, anchor, times, time_index, options, out, map.columns);
    if (!is_ok(status)) return status;

    // With N = 0 the base still runs, so its own refusals reach the caller.
    DeviceScope scope;
    status = scope.enter(device_);
    if (!is_ok(status)) return status;
    const std::int64_t point_count = points.shape[0];
    if (base_fields != 0) {
      const TensorView base_rows{base_rows_,
                                 DType::f32,
                                 Device::cuda,
                                 2,
                                 0,
                                 device_,
                                 {point_count, map.base_columns}};
      status = base_->sample(base_fields,
                             epoch,
                             points,
                             anchor,
                             times,
                             time_index,
                             options,
                             base_rows,
                             context);
      if (!is_ok(status)) return status;
    }
    SampleRows rows;
    rows.points_m = static_cast<const float*>(points.data);
    rows.anchor_m = static_cast<const double*>(anchor.data);
    rows.times_s = static_cast<const double*>(times.data);
    rows.time_index = static_cast<const std::uint32_t*>(time_index.data);
    rows.point_count = point_count;
    rows.time_count = static_cast<std::int32_t>(times.shape[0]);
    if (producers_.empty())
      return spread_columns(rows, base_rows_, map, static_cast<float*>(out.data), context.stream);
    return compose(fields,
                   base_fields,
                   epoch,
                   rows,
                   options.k_max_rad_m,
                   base_rows_,
                   values_,
                   static_cast<float*>(out.data),
                   context.stream);
  }

  std::uint32_t WakeModel::producer_fields() const noexcept {
    std::uint32_t fields = 0;
    for (const std::unique_ptr<WakeProducer>& producer : producers_) fields |= producer->fields();
    return fields;
  }

  Status WakeModel::compose(std::uint32_t fields,
                            std::uint32_t base_fields,
                            Epoch epoch,
                            const SampleRows& rows,
                            double k_max_rad_m,
                            const float* base_rows,
                            float* values,
                            float* out,
                            cudaStream_t stream) const noexcept {
    if (rows.point_count <= 0) return success();
    // Each column: a wake column, the base plus a producer's values (the Jacobian
    // multiplied), or the base unchanged. The ambient slope is always the base unchanged.
    const std::uint32_t produced = producer_fields();
    ComposeMap map;
    map.base_columns = column_count(base_fields);
    for (int bit = 0; bit < 32; ++bit) {
      const std::uint32_t field = 1u << bit;
      if ((fields & field) == 0) continue;
      const std::uint32_t source = base_source(field, base_fields);
      const int first = source != 0 ? base_column(source, base_fields) : 0;
      const int components = field_components(field);
      for (int component = 0; component < components; ++component) {
        ComposeColumn& column = map.column[map.columns++];
        if (source != 0) column.base = static_cast<std::int8_t>(first + component);
        WakeValue value = kValueElevation;
        switch (field) {
          case kEnvElevation:
            value = kValueElevation;
            break;
          case kEnvSlope:
            value = component == 0 ? kValueSlopeX : kValueSlopeY;
            break;
          case kEnvOrbitalVelocity:
            value = component == 0 ? kValueVelocityU
                                   : (component == 1 ? kValueVelocityV : kValueVelocityW);
            break;
          case kEnvDisplacement:
            value = component == 0 ? kValueDisplacementX : kValueDisplacementY;
            break;
          case kEnvVelocityDivergence:
            value = kValueDivergence;
            break;
          case kEnvFilmElasticity:
            value = kValueFilmElasticity;
            break;
          case kEnvBubbleFraction:
            value = kValueBubbleFraction;
            break;
          case kEnvFoamCoverage:
            value = kValueFoamCoverage;
            break;
          default:
            break;
        }
        column.value = static_cast<std::int8_t>(value);
        if (source == 0)
          column.rule = ColumnRule::wake;
        else if (source != field || (produced & field) == 0)
          column.rule = ColumnRule::copy;
        else
          column.rule = field == kEnvJacobian ? ColumnRule::jacobian : ColumnRule::add;
      }
    }

    Status status = cuda_status(
        cudaMemsetAsync(values,
                        0,
                        static_cast<std::size_t>(rows.point_count) * kValueSlots * sizeof(float),
                        stream));
    ProducerSample call;
    call.fields = fields;
    call.epoch_offset_s = static_cast<double>(epoch.gps_ns - span_.epoch.gps_ns) * 1e-9;
    call.points_m = rows.points_m;
    call.anchor_m = rows.anchor_m;
    call.times_s = rows.times_s;
    call.time_index = rows.time_index;
    call.point_count = rows.point_count;
    call.time_count = rows.time_count;
    call.k_max_rad_m = k_max_rad_m;
    call.values = values;
    call.stream = stream;
    for (const std::unique_ptr<WakeProducer>& producer : producers_)
      if (is_ok(status)) status = producer->sample(call);
    if (!is_ok(status)) return status;
    return compose_columns(rows, base_rows, values, kValueSlots, map, out, stream);
  }

  Status WakeModel::grid(EnvField field,
                         const GridSpec& grid_spec,
                         Epoch epoch,
                         double t_s,
                         TensorView out,
                         const ExecCtx& context) const noexcept {
    if (!bound_) return invalid("curf.wake.vessels grid needs bind first");
    const auto bit = static_cast<std::uint32_t>(field);
    if (bit == 0 || (bit & (bit - 1u)) != 0)
      return invalid("curf.wake.vessels grid field must be exactly one field");
    if ((bit & base_->fields()) != 0 && (bit & producer_fields()) != 0)
      return grid_with_producers(field, grid_spec, epoch, t_s, out, context);
    if ((bit & base_->fields()) != 0)
      return base_->grid(field, grid_spec, epoch, t_s, out, context);
    // The ambient slope of a plain base sea is its slope, without the wake's waves.
    if (bit == kEnvAmbientSlope && (base_->fields() & kEnvSlope) != 0)
      return base_->grid(kEnvSlope, grid_spec, epoch, t_s, out, context);
    if ((bit & kWakeFields) == 0)
      return invalid(
          "curf.wake.vessels grid field is provided neither by the wake nor by "
          "its base");

    if (!prepared_) return invalid("curf.wake.vessels grid needs prepare first");
    if (context.device != device_)
      return invalid("curf.wake.vessels call device differs from the prepared device");
    if (grid_spec.nx <= 0 || grid_spec.ny <= 0)
      return invalid("curf.wake.vessels grid nx and ny must be > 0");
    if (!std::isfinite(grid_spec.origin[0]) || !std::isfinite(grid_spec.origin[1]) ||
        !std::isfinite(grid_spec.spacing[0]) || !std::isfinite(grid_spec.spacing[1]) ||
        !std::isfinite(t_s))
      return invalid("curf.wake.vessels grid origin, spacing and time must be finite");
    if (!device_tensor(out, DType::f32, 3, device_, false) || out.shape[0] != grid_spec.ny ||
        out.shape[1] != grid_spec.nx || out.shape[2] != 1)
      return invalid(
          "curf.wake.vessels grid out must be CUDA f32 [ny, nx, 1] on the call "
          "device");

    DeviceScope scope;
    const Status status = scope.enter(device_);
    if (!is_ok(status)) return status;
    if (film_ != nullptr) {
      const double offset_s = static_cast<double>(epoch.gps_ns - span_.epoch.gps_ns) * 1e-9;
      return film_->grid(field,
                         grid_spec,
                         t_s + offset_s,
                         static_cast<float*>(out.data),
                         context.stream);
    }
    const std::size_t cells =
        static_cast<std::size_t>(grid_spec.nx) * static_cast<std::size_t>(grid_spec.ny);
    return cuda_status(cudaMemsetAsync(out.data, 0, cells * sizeof(float), context.stream));
  }

  Status WakeModel::grid_with_producers(EnvField field,
                                        const GridSpec& grid_spec,
                                        Epoch epoch,
                                        double t_s,
                                        TensorView out,
                                        const ExecCtx& context) const noexcept {
    if (!reserved_)
      return invalid(
          "curf.wake.vessels grid of a field the wake changes needs reserve_samples first");
    if (context.device != device_)
      return invalid("curf.wake.vessels call device differs from the prepared device");
    if (grid_spec.nx <= 0 || grid_spec.ny <= 0 || !std::isfinite(grid_spec.origin[0]) ||
        !std::isfinite(grid_spec.origin[1]) || !std::isfinite(grid_spec.spacing[0]) ||
        !std::isfinite(grid_spec.spacing[1]) || !std::isfinite(t_s))
      return invalid(
          "curf.wake.vessels grid needs nx, ny > 0 and a finite origin, spacing and time");
    const auto bit = static_cast<std::uint32_t>(field);
    const int components = field_components(bit);
    if (!device_tensor(out, DType::f32, 3, device_, false) || out.shape[0] != grid_spec.ny ||
        out.shape[1] != grid_spec.nx || out.shape[2] != components)
      return invalid("curf.wake.vessels grid out must be CUDA f32 [ny, nx, k] on the call device");
    Status status = base_->grid(field, grid_spec, epoch, t_s, out, context);
    if (!is_ok(status)) return status;

    // The nodes as sample() points (relative to the grid origin, one time), composed in place.
    DeviceScope scope;
    status = scope.enter(device_);
    if (!is_ok(status)) return status;
    const std::int64_t nodes = static_cast<std::int64_t>(grid_spec.nx) * grid_spec.ny;
    try {
      std::vector<float> offsets(static_cast<std::size_t>(3 * nodes), 0.0f);
      for (std::int64_t row = 0; row < grid_spec.ny; ++row)
        for (std::int64_t column = 0; column < grid_spec.nx; ++column) {
          const auto node = static_cast<std::size_t>(row * grid_spec.nx + column);
          offsets[3 * node] =
              static_cast<float>(grid_spec.spacing[0] * static_cast<double>(column));
          offsets[3 * node + 1] =
              static_cast<float>(grid_spec.spacing[1] * static_cast<double>(row));
        }
      const double stamps[4] = {grid_spec.origin[0], grid_spec.origin[1], 0.0, t_s};
      std::vector<std::uint32_t> index(static_cast<std::size_t>(nodes), 0u);
      float* points = nullptr;
      double* stamp_data = nullptr;
      std::uint32_t* index_data = nullptr;
      float* values = nullptr;
      const auto release = [&] {
        cudaFree(points);
        cudaFree(stamp_data);
        cudaFree(index_data);
        cudaFree(values);
      };
      status = cuda_status(
          cudaMalloc(reinterpret_cast<void**>(&points), offsets.size() * sizeof(float)));
      if (is_ok(status))
        status = cuda_status(cudaMalloc(reinterpret_cast<void**>(&stamp_data), sizeof(stamps)));
      if (is_ok(status))
        status = cuda_status(cudaMalloc(reinterpret_cast<void**>(&index_data),
                                        index.size() * sizeof(std::uint32_t)));
      if (is_ok(status))
        status =
            cuda_status(cudaMalloc(reinterpret_cast<void**>(&values),
                                   static_cast<std::size_t>(nodes) * kValueSlots * sizeof(float)));
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(points,
                                             offsets.data(),
                                             offsets.size() * sizeof(float),
                                             cudaMemcpyHostToDevice,
                                             context.stream));
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(stamp_data,
                                             stamps,
                                             sizeof(stamps),
                                             cudaMemcpyHostToDevice,
                                             context.stream));
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(index_data,
                                             index.data(),
                                             index.size() * sizeof(std::uint32_t),
                                             cudaMemcpyHostToDevice,
                                             context.stream));
      if (is_ok(status)) {
        SampleRows rows;
        rows.points_m = points;
        rows.anchor_m = stamp_data;
        rows.times_s = stamp_data + 3;
        rows.time_index = index_data;
        rows.point_count = nodes;
        rows.time_count = 1;
        auto* grid_values = static_cast<float*>(out.data);
        status = compose(bit,
                         bit,
                         epoch,
                         rows,
                         kInfinity,
                         grid_values,
                         values,
                         grid_values,
                         context.stream);
      }
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(context.stream));
      release();
      return status;
    } catch (...) {
      return failure(StatusCode::out_of_memory, "curf.wake.vessels grid allocation failed");
    }
  }

  Status WakeModel::spectral_moments(const SpectralBand& band,
                                     TensorView out,
                                     const ExecCtx& context) const noexcept {
    if (base_ == nullptr) return invalid("curf.wake.vessels spectral_moments needs bind first");
    return base_->spectral_moments(band, out, context);
  }

  void WakeModel::log_prepared() const noexcept {
    try {
      log(LogLevel::info,
          R"(curf.wake.vessels diagnostics {"event":"prepare","run_span_s":[)" +
              json_number(span_.first_s) + "," + json_number(span_.last_s) +
              "],\"collection_epoch_gps_ns\":" + std::to_string(span_.epoch.gps_ns) +
              ",\"vessels\":" + std::to_string(vessels_.size()) + "}");
    } catch (...) {  // NOLINT(bugprone-empty-catch): logging is best effort
    }
  }

  void WakeModel::log_reservation() const noexcept {
    try {
      const std::string low = region_.bounded ? json_pair(region_.min_m) : "null";
      const std::string high = region_.bounded ? json_pair(region_.max_m) : "null";
      std::string producers;
      for (const std::unique_ptr<WakeProducer>& producer : producers_)
        producers += producer->reservation_record();
      log(LogLevel::info,
          R"(curf.wake.vessels diagnostics {"event":"reserve_samples","region_min_m":)" + low +
              ",\"region_max_m\":" + high +
              ",\"time_before_s\":" + json_number(region_.time_before_s) +
              ",\"time_after_s\":" + json_number(region_.time_after_s) +
              ",\"max_age_s\":" + json_number(history_in_use_s_) +
              ",\"max_points\":" + std::to_string(reserved_capacity_.max_points) +
              ",\"max_times\":" + std::to_string(reserved_capacity_.max_times) + producers + "}");
    } catch (...) {  // NOLINT(bugprone-empty-catch): logging is best effort
    }
  }

  Status register_wake_model(Registry& registry) noexcept {
    ModelRegistration registration{kWakeInfo,
                                   &wake_schema(),
                                   {nullptr,
                                    [](void*, const Params& params, IModel*& out) noexcept {
                                      out = nullptr;
                                      config::Error error{};
                                      const Status status =
                                          config::validate_params(wake_schema(), params, error);
                                      if (!is_ok(status)) return status;
                                      return create_model<WakeModel>(out, params);
                                    },
                                    delete_model},
                                   {}};
    registration.models = WakeModel::kSlots;
    registration.model_count = static_cast<std::int32_t>(std::size(WakeModel::kSlots));
    return registry.add_model(registration);
  }
}  // namespace curf::wake
