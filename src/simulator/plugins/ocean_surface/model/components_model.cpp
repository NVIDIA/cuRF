// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf.ocean_surface.components: schema, construction, the IEnvironmentModel calls and
 * the wave list (components_model.hpp). The sums run in components/wave_sum.cu.
 */
#include "model/components_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <curf/core/constants.hpp>
#include <curf/simulator/config/params.hpp>
#include <iterator>

#include "model/sea_model.hpp"
#include "sampling/sample_inputs.hpp"
#include "spectrum/constants.hpp"

namespace curf::ocean_surface {
  namespace {
    constexpr ParamSchema kEpochSchema{
        .type = ParamType::integer,
        .description =
            param_string("GPS time in nanoseconds at which every phase is given (t = 0).")};
    constexpr ParamSchema kMeanLevelSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Mean water level z in m (default 0).")};
    constexpr ParamSchema kAmplitudeSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Wave amplitude a in m, >= 0."),
        .has_minimum = true,
        .minimum = real_value(0.0)};
    constexpr ParamSchema kDirectionSchema{
        .type = ParamType::real,
        .description =
            param_string("Direction the wave travels toward, in degrees counterclockwise "
                         "from +x.")};
    constexpr ParamSchema kFrequencySchema{
        .type = ParamType::real,
        .description = param_string("Angular frequency omega in rad/s, > 0; the wavenumber is "
                                    "omega^2 / g (deep water).")};
    constexpr ParamSchema kPhaseSchema{
        .type = ParamType::real,
        .description =
            param_string("Phase phi in rad: the elevation is a cos(k.x - omega t + phi).")};
    constexpr ParamField kComponentFields[] = {
        {.name = param_string("amplitude_m"), .schema = &kAmplitudeSchema, .required = true},
        {.name = param_string("direction_deg"), .schema = &kDirectionSchema, .required = true},
        {.name = param_string("angular_frequency_rad_s"),
         .schema = &kFrequencySchema,
         .required = true},
        {.name = param_string("phase_rad"), .schema = &kPhaseSchema, .required = true}};
    constexpr ParamSchema kComponentSchema{.type = ParamType::object,
                                           .fields = kComponentFields,
                                           .field_count = std::size(kComponentFields)};
    constexpr ParamSchema kComponentsSchema{
        .type = ParamType::list,
        .description =
            param_string("The waves, possibly none (an exactly flat sea at the mean level)."),
        .element = &kComponentSchema};
    constexpr ParamField kModelFields[] = {
        {.name = param_string("epoch_gps_ns"), .schema = &kEpochSchema, .required = true},
        {.name = param_string("mean_level_m"), .schema = &kMeanLevelSchema},
        {.name = param_string("components"), .schema = &kComponentsSchema}};
    constexpr ParamSchema kModelSchema{
        .type = ParamType::object,
        .description = param_string("Linear deep-water sea from an explicit list of waves: "
                                    "eta = mean + sum a cos(k.x - omega t + phi), no choppiness."),
        .fields = kModelFields,
        .field_count = std::size(kModelFields)};

    constexpr ModelInfo kComponentsInfo{"curf.ocean_surface.components",
                                        "IEnvironmentModel",
                                        1,
                                        0,
                                        kWaveSumFields,
                                        ReusePolicy::gpu_complete};

    void require(bool condition, const char* message) {
      if (!condition) throw SetupError{message};
    }

    // A finite real or integer field of a component, or SetupError with message.
    double component_number(const Params& component, std::string_view key, const char* message) {
      const Params* value = find(component, key);
      require(
          value != nullptr && (value->kind == ParamKind::real || value->kind == ParamKind::integer),
          message);
      const double result = value->kind == ParamKind::real
                                ? value->value.real
                                : static_cast<double>(value->value.integer);
      require(std::isfinite(result), message);
      return result;
    }

    WaveRow read_wave(const Params& component) {
      require(component.kind == ParamKind::object,
              "curf.ocean_surface.components components must be a list of objects");
      WaveRow wave{};
      wave.amplitude_m =
          component_number(component,
                           "amplitude_m",
                           "curf.ocean_surface.components amplitude_m must be finite and >= 0");
      require(wave.amplitude_m >= 0.0,
              "curf.ocean_surface.components amplitude_m must be finite and >= 0");
      const double direction_deg =
          component_number(component,
                           "direction_deg",
                           "curf.ocean_surface.components direction_deg must be finite");
      wave.omega_rad_s = component_number(
          component,
          "angular_frequency_rad_s",
          "curf.ocean_surface.components angular_frequency_rad_s must be finite and > 0");
      require(wave.omega_rad_s > 0.0,
              "curf.ocean_surface.components angular_frequency_rad_s must be finite and > 0");
      wave.phase_rad = component_number(component,
                                        "phase_rad",
                                        "curf.ocean_surface.components phase_rad must be finite");
      const double direction_rad = direction_deg * kPi / 180.0;
      wave.direction_x = std::cos(direction_rad);
      wave.direction_y = std::sin(direction_rad);
      wave.k_rad_m = wave.omega_rad_s * wave.omega_rad_s / curf::kStandardGravity;
      require(std::isfinite(wave.k_rad_m),
              "curf.ocean_surface.components angular_frequency_rad_s must be finite and > 0");
      return wave;
    }

    bool in_band(const WaveRow& wave, const SpectralBand& band) noexcept {
      return wave.k_rad_m >= band.k_lo_rad_m && wave.k_rad_m < band.k_hi_rad_m;
    }

    // A nonzero mask of provided fields.
    bool provided_mask(std::uint32_t fields) noexcept {
      return fields != 0 && (fields & ~kWaveSumFields) == 0;
    }
  }  // namespace

  ComponentsModel::ComponentsModel(const Params& params) {
    require(params.kind == ParamKind::object,
            "curf.ocean_surface.components parameters must be an object");
    const Params* epoch = find(params, "epoch_gps_ns");
    require(epoch != nullptr && epoch->kind == ParamKind::integer,
            "curf.ocean_surface.components epoch_gps_ns must be an integer");
    epoch_gps_ns_ = epoch->value.integer;
    if (const Params* level = find(params, "mean_level_m");
        level != nullptr && level->kind != ParamKind::null) {
      require(level->kind == ParamKind::real || level->kind == ParamKind::integer,
              "curf.ocean_surface.components mean_level_m must be a finite number");
      mean_level_m_ = level->kind == ParamKind::real ? level->value.real
                                                     : static_cast<double>(level->value.integer);
      require(std::isfinite(mean_level_m_),
              "curf.ocean_surface.components mean_level_m must be a finite number");
    }
    if (const Params* list = find(params, "components");
        list != nullptr && list->kind != ParamKind::null) {
      require(list->kind == ParamKind::list,
              "curf.ocean_surface.components components must be a list of objects");
      waves_.reserve(list->value.list.size);
      for (std::size_t i = 0; i < list->value.list.size; ++i)
        waves_.push_back(read_wave(list->value.list.data[i]));
    }

    // The moments' reference direction: the largest wave, the first on ties.
    std::size_t largest = 0;
    for (std::size_t i = 1; i < waves_.size(); ++i)
      if (waves_[i].amplitude_m > waves_[largest].amplitude_m) largest = i;
    if (!waves_.empty()) {
      reference_direction_[0] = waves_[largest].direction_x;
      reference_direction_[1] = waves_[largest].direction_y;
    }
  }

  ModelInfo ComponentsModel::info() const noexcept { return kComponentsInfo; }

  std::uint32_t ComponentsModel::fields() const noexcept { return kWaveSumFields; }

  Status ComponentsModel::prepare(const RunContext& run) noexcept {
    if (prepared_) return invalid("curf.ocean_surface.components is already prepared");
    if (run.device < 0) return invalid("curf.ocean_surface.components needs a CUDA device");
    DeviceScope scope;
    Status status = scope.enter(run.device);
    if (is_ok(status) && !waves_.empty()) {
      status = device_waves_.reserve(waves_.size() * sizeof(WaveRow));
      if (is_ok(status))
        status = cuda_status(cudaMemcpy(device_waves_.data(),
                                        waves_.data(),
                                        waves_.size() * sizeof(WaveRow),
                                        cudaMemcpyHostToDevice));
      // Setup only, with no stream at hand: later calls read the waves on their own streams,
      // which the copy does not order.
      if (is_ok(status)) status = cuda_status(cudaDeviceSynchronize());
    }
    if (!is_ok(status)) return status;
    prepared_ = true;
    device_ = run.device;
    return success();
  }

  Status ComponentsModel::check_context(const ExecCtx& context) const noexcept {
    if (!prepared_) return invalid("curf.ocean_surface.components is not prepared");
    if (context.device != device_)
      return invalid("curf.ocean_surface.components call device differs from the prepared device");
    return success();
  }

  WaveList ComponentsModel::device_list() const noexcept {
    return {device_waves_.as<WaveRow>(), static_cast<std::int64_t>(waves_.size()), mean_level_m_};
  }

  Status ComponentsModel::reserve_samples(const EnvSampleCapacity& capacity,
                                          const ExecCtx& context) noexcept {
    Status status = check_context(context);
    if (!is_ok(status)) return status;
    if (capacity.max_points < 0 || capacity.max_times < 0)
      return invalid("curf.ocean_surface.components reserve_samples counts must be >= 0");
    if (!provided_mask(capacity.fields))
      return invalid(
          "curf.ocean_surface.components reserve_samples fields must be a nonzero mask of "
          "provided "
          "fields");

    // A later reservation keeps what the earlier ones allowed.
    EnvSampleCapacity grown = capacity;
    if (reserved_) {
      grown.max_points = std::max(grown.max_points, capacity_.max_points);
      grown.max_times = std::max(grown.max_times, capacity_.max_times);
      grown.fields |= capacity_.fields;
    }
    DeviceScope scope;
    status = scope.enter(device_);
    if (is_ok(status))
      status = times_s_.reserve(
          std::max<std::size_t>(static_cast<std::size_t>(grown.max_times), 1) * sizeof(double));
    if (is_ok(status))
      status = positions_xy_m_.reserve(
          std::max<std::size_t>(2 * static_cast<std::size_t>(grown.max_points), 1) *
          sizeof(double));
    if (!is_ok(status)) {
      reserved_ = false;
      capacity_ = EnvSampleCapacity{};
      return status;
    }
    capacity_ = grown;
    reserved_ = true;
    return success();
  }

  Status ComponentsModel::sample(std::uint32_t fields,
                                 Epoch epoch,
                                 const TensorView& points,
                                 const TensorView& anchor,
                                 const TensorView& times,
                                 const TensorView& time_index,
                                 const EnvSampleOptions& options,
                                 TensorView out,
                                 const ExecCtx& context) const noexcept {
    if (!provided_mask(fields))
      return invalid(
          "curf.ocean_surface.components sample fields must be a nonzero mask of provided "
          "fields");
    Status status = check_context(context);
    if (!is_ok(status)) return status;
    if (!reserved_)
      return invalid("curf.ocean_surface.components sample needs reserve_samples first");
    SampleShape shape;
    status = check_sample_views(fields,
                                points,
                                anchor,
                                times,
                                time_index,
                                options,
                                out,
                                wave_sum_columns(fields),
                                capacity_,
                                context.device,
                                shape);
    if (!is_ok(status)) return status;
    double epoch_offset_s = 0.0;
    status = epoch_offset_seconds(epoch_gps_ns_, epoch, epoch_offset_s);
    if (!is_ok(status) || shape.point_count == 0) return status;

    DeviceScope scope;
    status = scope.enter(device_);
    if (!is_ok(status)) return status;
    const SampleInputs inputs{static_cast<const float*>(points.data),
                              static_cast<const double*>(anchor.data),
                              static_cast<const double*>(times.data),
                              static_cast<const std::uint32_t*>(time_index.data),
                              shape.point_count,
                              static_cast<std::int32_t>(shape.time_count),
                              epoch_offset_s};
    const WindColumns no_wind{nullptr, 0, {0.0f, 0.0f}};
    status = form_sample_inputs(inputs,
                                no_wind,
                                times_s_.as<double>(),
                                positions_xy_m_.as<double>(),
                                context.stream);
    if (!is_ok(status)) return status;
    return launch_wave_sample(device_list(),
                              fields,
                              positions_xy_m_.as<double>(),
                              times_s_.as<double>(),
                              inputs.time_index,
                              shape.point_count,
                              inputs.time_count,
                              options.k_max_rad_m,
                              static_cast<float*>(out.data),
                              context.stream);
  }

  Status ComponentsModel::grid(EnvField field,
                               const GridSpec& grid_spec,
                               Epoch epoch,
                               double t_s,
                               TensorView out,
                               const ExecCtx& context) const noexcept {
    const auto bit = static_cast<std::uint32_t>(field);
    if (!provided_mask(bit) || (bit & (bit - 1)) != 0)
      return invalid("curf.ocean_surface.components grid field must be exactly one provided field");
    Status status = check_context(context);
    if (!is_ok(status)) return status;
    if (grid_spec.nx <= 0 || grid_spec.ny <= 0)
      return invalid("curf.ocean_surface.components grid nx and ny must be > 0");
    if (!std::isfinite(grid_spec.origin[0]) || !std::isfinite(grid_spec.origin[1]) ||
        !std::isfinite(grid_spec.spacing[0]) || !std::isfinite(grid_spec.spacing[1]))
      return invalid("curf.ocean_surface.components grid origin and spacing must be finite");
    if (!device_tensor(out, DType::f32, 3, context.device) || out.shape[0] != grid_spec.ny ||
        out.shape[1] != grid_spec.nx || out.shape[2] != wave_sum_columns(bit))
      return invalid(
          "curf.ocean_surface.components grid out must be CUDA f32 [ny, nx, k] on the call "
          "device");
    double time_s = 0.0;
    status = epoch_offset_seconds(epoch_gps_ns_, epoch, time_s);
    if (!is_ok(status)) return status;
    time_s += t_s;
    if (!std::isfinite(time_s))
      return invalid("curf.ocean_surface.components grid time is nonfinite");

    DeviceScope scope;
    status = scope.enter(device_);
    if (!is_ok(status)) return status;
    return launch_wave_grid(device_list(),
                            field,
                            grid_spec,
                            time_s,
                            static_cast<float*>(out.data),
                            context.stream);
  }

  Status ComponentsModel::spectral_moments(const SpectralBand& band,
                                           TensorView out,
                                           const ExecCtx& context) const noexcept {
    Status status = check_moment_arguments(band, out, context.device);
    if (!is_ok(status)) return status;
    if (!waves_.empty()) {
      status = check_context(context);
      if (!is_ok(status)) return status;
    }

    DeviceScope scope;
    status = scope.enter(context.device);
    if (!is_ok(status)) return status;
    return launch_wave_moments(device_list(),
                               reference_direction_,
                               band.k_lo_rad_m,
                               band.k_hi_rad_m,
                               static_cast<double*>(out.data),
                               context.stream);
  }

  Status ComponentsModel::wave_components(const SpectralBand& band,
                                          WaveComponent* out,
                                          std::int64_t capacity,
                                          std::int64_t& count) const noexcept {
    const Status status = check_component_band(band);
    if (!is_ok(status)) return status;
    if (capacity < 0 || (out == nullptr && capacity != 0))
      return invalid(
          "curf.ocean_surface.components wave_components needs out with capacity >= 0, or null "
          "and 0");
    count = std::count_if(waves_.begin(), waves_.end(), [&](const WaveRow& wave) {
      return in_band(wave, band);
    });
    if (out == nullptr) return success();
    if (capacity < count)
      return failure(StatusCode::work_limit,
                     "curf.ocean_surface.components wave_components has more components than the "
                     "capacity");
    std::int64_t row = 0;
    for (const WaveRow& wave : waves_) {
      if (!in_band(wave, band)) continue;
      out[row++] = {{wave.k_rad_m * wave.direction_x, wave.k_rad_m * wave.direction_y},
                    wave.omega_rad_s,
                    c128(wave.amplitude_m * std::cos(wave.phase_rad),
                         wave.amplitude_m * std::sin(wave.phase_rad))};
    }
    return success();
  }

  Status register_components_model(Registry& registry) noexcept {
    return registry.add_model({kComponentsInfo,
                               &kModelSchema,
                               {nullptr,
                                [](void*, const Params& params, IModel*& out) noexcept {
                                  return create_ocean_model<ComponentsModel>(params, out);
                                },
                                [](void*, IModel* model) noexcept { delete model; }},
                               {}});
  }
}  // namespace curf::ocean_surface
