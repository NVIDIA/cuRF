// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Helpers for the curf.ocean_surface.sea model tests
// (docs/reference/simulation/plugins/ocean_surface.md): the built plug-in loaded into a registry,
// model parameters written as YAML from SeaInputs and normalized against the registered schema,
// tensor views, the model's grid(), reserve_samples() and sample() calls with host copies of their
// outputs, the same fields from SeaSurface, and a capture of stderr. Expected values never come
// from the model; it is only measured.

#pragma once

#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <curf/core/allocator.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/plugin.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "evolution_support.hpp"
#include "sampling/sea_surface.hpp"
#include "spectrum/sea_inputs.hpp"
#include "surface_support.hpp"
#include "test_support.hpp"
#include "tile_support.hpp"

namespace ocean_surface_test {

  inline constexpr char kSeaModelName[] = "curf.ocean_surface.sea";
  // The elevation, slope and orbital velocity, with the wind, displacement, jacobian and
  // velocity divergence.
  inline constexpr std::uint32_t kSeaModelFields =
      curf::kEnvElevation | curf::kEnvSlope | curf::kEnvOrbitalVelocity | curf::kEnvWindVelocity |
      curf::kEnvDisplacement | curf::kEnvJacobian | curf::kEnvVelocityDivergence;

  // ---- The environment fields and the surface fields they carry ----

  struct EnvironmentField {
    curf::EnvField field;
    const char* name;
    int components;  // k of the [.., k] output
    std::array<SurfaceField, 3> surface;
  };

  // The fields that SeaSurface also evaluates (SurfaceField), compared with it bitwise.
  inline const std::array<EnvironmentField, 5> kEnvironmentFields{{
      {curf::kEnvElevation, "elevation", 1, {SurfaceField::elevation}},
      {curf::kEnvSlope, "slope", 2, {SurfaceField::slope_x, SurfaceField::slope_y}},
      {curf::kEnvOrbitalVelocity,
       "orbital velocity",
       3,
       {SurfaceField::velocity_u, SurfaceField::velocity_v, SurfaceField::velocity_w}},
      {curf::kEnvDisplacement,
       "displacement",
       2,
       {SurfaceField::displacement_x, SurfaceField::displacement_y}},
      {curf::kEnvJacobian, "jacobian", 1, {SurfaceField::jacobian}},
  }};

  // Fields without a SurfaceField: checked against grid() and FP64 references. The
  // surface entries are unused.
  inline const EnvironmentField kDivergenceField{curf::kEnvVelocityDivergence,
                                                 "velocity divergence",
                                                 1,
                                                 {SurfaceField::elevation}};
  inline const EnvironmentField kWindField{curf::kEnvWindVelocity,
                                           "wind velocity",
                                           2,
                                           {SurfaceField::elevation}};

  // Columns per EnvField bit; 0 for bits the sea does not provide.
  inline int env_components(std::uint32_t bit) {
    switch (bit) {
      case curf::kEnvElevation:
        return 1;
      case curf::kEnvSlope:
        return 2;
      case curf::kEnvOrbitalVelocity:
        return 3;
      case curf::kEnvWindVelocity:
        return 2;
      case curf::kEnvDisplacement:
        return 2;
      case curf::kEnvJacobian:
        return 1;
      case curf::kEnvVelocityDivergence:
        return 1;
      default:
        return 0;
    }
  }

  // K of out [N, K] for a field mask: the requested fields in ascending bit order, each with k.
  inline int env_columns(std::uint32_t mask) {
    int columns = 0;
    for (int bit = 0; bit < 32; ++bit) {
      if (((mask >> bit) & 1u) != 0) {
        columns += env_components(1u << bit);
      }
    }
    return columns;
  }

  // The first column of `bit` in out [N, K] for `mask`; -1 when bit is not in mask.
  inline int env_column_of(std::uint32_t mask, std::uint32_t bit) {
    if ((mask & bit) == 0) {
      return -1;
    }
    int column = 0;
    for (int other = 0; other < 32 && (1u << other) != bit; ++other) {
      if (((mask >> other) & 1u) != 0) {
        column += env_components(1u << other);
      }
    }
    return column;
  }

  inline std::uint32_t surface_mask(const EnvironmentField& field) {
    std::uint32_t mask = 0;
    for (int component = 0; component < field.components; ++component) {
      mask |= surface_bit(field.surface[component]);
    }
    return mask;
  }

  // ---- Time ----

  // Seconds since the model's epoch_gps_ns of a call at (epoch, t_s), integer nanoseconds
  // subtracted first. The bitwise cases use whole or half seconds and binary-exact t_s, where
  // every rounding order of this sum is exact.
  inline double model_time_s(std::int64_t model_epoch_gps_ns, curf::Epoch epoch, double t_s) {
    return static_cast<double>(epoch.gps_ns - model_epoch_gps_ns) * 1e-9 + t_s;
  }

  // ---- Parameters as YAML ----

  // The shortest round-trip text of a double, with a decimal point so YAML reads a real.
  inline std::string yaml_real(double value) {
    char buffer[64];
    const std::to_chars_result result = std::to_chars(buffer, buffer + sizeof(buffer), value);
    std::string text(buffer, result.ptr);
    if (text.find_first_of(".eEn") == std::string::npos) {
      text += ".0";
    }
    return text;
  }

  struct YamlKeys {
    bool cascade = true;       // false omits the cascade key (automatic, like an empty list)
    bool second_order = true;  // false omits the second_order key (its defaults)
  };

  // The model parameters that give inputs. Overrides are written only when set.
  inline std::string sea_yaml(const curf::ocean_surface::SeaInputs& inputs,
                              const YamlKeys& keys = {}) {
    std::string yaml;
    yaml += "epoch_gps_ns: " + std::to_string(inputs.epoch_gps_ns) + "\n";
    yaml += "seed: " + std::to_string(inputs.seed) + "\n";
    yaml += "sea_state: " + std::to_string(inputs.sea_state) + "\n";
    yaml += "direction_deg: " + yaml_real(inputs.direction_deg) + "\n";
    yaml += "current_mps: [" + yaml_real(inputs.current_mps[0]) + ", " +
            yaml_real(inputs.current_mps[1]) + "]\n";
    yaml += "choppiness: " + yaml_real(inputs.choppiness) + "\n";
    yaml += "mean_level_m: " + yaml_real(inputs.mean_level_m) + "\n";

    std::vector<std::string> overrides;
    const auto add_override = [&](const char* name, const std::optional<double>& value) {
      if (value.has_value()) {
        overrides.push_back(std::string(name) + ": " + yaml_real(*value));
      }
    };
    add_override("hs_m", inputs.overrides.hs_m);
    add_override("tp_s", inputs.overrides.tp_s);
    add_override("gamma", inputs.overrides.gamma);
    add_override("spreading_s_max", inputs.overrides.spreading_s_max);
    add_override("wind_speed_mps", inputs.overrides.wind_speed_mps);
    yaml += "overrides: {";
    for (std::size_t index = 0; index < overrides.size(); ++index) {
      yaml += (index == 0 ? "" : ", ") + overrides[index];
    }
    yaml += "}\n";

    const curf::ocean_surface::SeaRegion& region = inputs.region;
    yaml += "region: {center_m: [" + yaml_real(region.center_m[0]) + ", " +
            yaml_real(region.center_m[1]) + "], extent_m: [" + yaml_real(region.extent_m[0]) +
            ", " + yaml_real(region.extent_m[1]) + "], spacing_m: " + yaml_real(region.spacing_m) +
            "}\n";
    if (keys.cascade) {
      yaml += "cascade: [";
      for (std::size_t index = 0; index < inputs.cascade.size(); ++index) {
        yaml += (index == 0 ? "" : ", ") + std::string("{size_m: ") +
                yaml_real(inputs.cascade[index].size_m) +
                ", n: " + std::to_string(inputs.cascade[index].n) + "}";
      }
      yaml += "]\n";
    }
    if (keys.second_order) {
      yaml +=
          "second_order: {enabled: " + std::string(inputs.second_order.enabled ? "true" : "false") +
          ", rank: " + std::to_string(inputs.second_order.rank) + "}\n";
    }
    return yaml;
  }

  // ---- The plug-in, a registry and created models ----

  // A model made by the registered factory from normalized params. The document stays alive
  // until the model is destroyed.
  class CreatedModel {
   public:
    CreatedModel() = default;
    CreatedModel(const CreatedModel&) = delete;
    CreatedModel& operator=(const CreatedModel&) = delete;
    ~CreatedModel() { reset(); }

    void reset() {
      if (handle.object != nullptr) {
        curf::destroy_model(handle);
      }
      handle = curf::ModelObject{};
      if (document != nullptr) {
        curf::config::destroy_document(document);
        document = nullptr;
      }
    }

    curf::IEnvironmentModel* environment() const {
      return dynamic_cast<curf::IEnvironmentModel*>(handle.object);
    }

    curf::ModelObject handle{};
    curf::config::Document* document = nullptr;
  };

  // Where a configuration stopped: the schema normalization (config::parse_yaml) or the factory.
  struct CreateOutcome {
    bool normalized = false;
    curf::Status status{curf::StatusCode::ok, "ok"};
    curf::config::Error error{};

    std::string detail() const {
      return std::string(error.path) + " " + error.message + " " +
             (status.message != nullptr ? status.message : "");
    }
  };

  class SeaModelPlugin {
   public:
    SeaModelPlugin() : loader_(registry_) {}
    SeaModelPlugin(const SeaModelPlugin&) = delete;
    SeaModelPlugin& operator=(const SeaModelPlugin&) = delete;

    // Loads the plug-in at an absolute path and finds the model's registration.
    bool load(CheckLog& log, const std::string& path) {
      curf::PluginError error{};
      const curf::Status loaded = loader_.load({path.c_str()}, error);
      if (!curf::is_ok(loaded)) {
        log.is_true("load the plug-in " + path, false, error.message);
        return false;
      }
      curf::RegisteredType registered{};
      if (!quiet_status_ok(log,
                           std::string("find ") + kSeaModelName,
                           registry_.find(kSeaModelName, registered))) {
        return false;
      }
      if (!log.is_true("the registered type is a model",
                       registered.kind == curf::RegisteredKind::model &&
                           registered.model != nullptr && registered.schema != nullptr)) {
        return false;
      }
      registration_ = registered.model;
      schema_ = registered.schema;
      return true;
    }

    const curf::ModelRegistration& registration() const { return *registration_; }

    // parse_yaml against the registered schema (the composer's normalization), then the factory.
    CreateOutcome create(const std::string& yaml, CreatedModel& model) const {
      model.reset();
      CreateOutcome outcome;
      outcome.status = curf::config::parse_yaml(*schema_,
                                                {yaml.data(), yaml.size()},
                                                model.document,
                                                outcome.error);
      if (!curf::is_ok(outcome.status)) {
        model.document = nullptr;
        return outcome;
      }
      outcome.normalized = true;
      outcome.status = registry_.create_model(kSeaModelName,
                                              curf::config::params(*model.document),
                                              model.handle);
      return outcome;
    }

   private:
    curf::Registry registry_;
    curf::PluginLoader loader_;
    const curf::ModelRegistration* registration_ = nullptr;
    const curf::ParamSchema* schema_ = nullptr;
  };

  // ---- Run and call contexts ----

  inline constexpr std::size_t kPoolBudgetBytes = std::size_t{8} << 30;

  // A CUDA memory pool for RunContext and ExecCtx, a stream, and per-call workspace.
  class ModelRuntime {
   public:
    bool create(CheckLog& log) {
      curf::PoolOptions options;
      options.device = curf::Device::cuda;
      options.device_id = 0;
      options.budget_bytes = kPoolBudgetBytes;
      return quiet_status_ok(log,
                             "create the memory pool",
                             curf::MemoryPool::create(options, pool_)) &&
             stream_.create(log);
    }

    curf::RunContext run_context() { return {1, 0, &pool_, nullptr, nullptr}; }

    // The workspace a model asks for (its minimum, for one receive window), on the device. The
    // largest request of the models made so far is kept, so every one of them can use it.
    bool lease_workspace(CheckLog& log, const curf::IModel& model) {
      const curf::WorkspaceRequirements requirements = model.workspace_requirements(1);
      if (requirements.minimum_bytes == 0 ||
          (workspace_ != nullptr && requirements.minimum_bytes <= workspace_->count())) {
        return true;
      }
      workspace_view_ = curf::TensorView{};
      workspace_ = std::make_unique<DeviceArray<unsigned char>>();
      if (!workspace_->allocate(log, requirements.minimum_bytes)) {
        return false;
      }
      workspace_view_.data = workspace_->data();
      workspace_view_.dtype = curf::DType::u8;
      workspace_view_.device = curf::Device::cuda;
      workspace_view_.rank = 1;
      workspace_view_.device_id = 0;
      workspace_view_.shape[0] = static_cast<std::int64_t>(requirements.minimum_bytes);
      return true;
    }

    curf::ExecCtx context() {
      return {stream_.get(), 0, &pool_, workspace_view_, curf::RngKey{0, 0}, &limits_};
    }

    cudaStream_t stream() const { return stream_.get(); }

   private:
    curf::MemoryPool pool_;
    CudaStream stream_;
    std::unique_ptr<DeviceArray<unsigned char>> workspace_;
    curf::TensorView workspace_view_{};
    curf::WorkLimits limits_{std::numeric_limits<std::int64_t>::max(),
                             std::numeric_limits<std::int64_t>::max(),
                             std::numeric_limits<std::int64_t>::max()};
  };

  // ---- Tensor views ----

  inline curf::TensorView tensor_view(void* data,
                                      curf::DType dtype,
                                      curf::Device device,
                                      std::initializer_list<std::int64_t> shape) {
    curf::TensorView view{};
    view.data = data;
    view.dtype = dtype;
    view.device = device;
    view.rank = static_cast<std::uint8_t>(shape.size());
    view.device_id = device == curf::Device::cuda ? 0 : -1;
    int axis = 0;
    for (const std::int64_t extent : shape) {
      view.shape[axis++] = extent;
    }
    return view;
  }

  inline curf::TensorView device_view(void* data,
                                      curf::DType dtype,
                                      std::initializer_list<std::int64_t> shape) {
    return tensor_view(data, dtype, curf::Device::cuda, shape);
  }

  template <typename Value>
  bool upload(CheckLog& log,
              const std::vector<Value>& host,
              DeviceArray<Value>& device,
              cudaStream_t stream) {
    return device.allocate(log, host.size()) &&
           cuda_ok(log,
                   "upload",
                   cudaMemcpyAsync(device.data(),
                                   host.data(),
                                   host.size() * sizeof(Value),
                                   cudaMemcpyHostToDevice,
                                   stream)) &&
           cuda_ok(log, "synchronize the upload", cudaStreamSynchronize(stream));
  }

  inline bool download(CheckLog& log,
                       const DeviceArray<float>& device,
                       std::size_t count,
                       cudaStream_t stream,
                       std::vector<float>& host) {
    host.assign(count, 0.0F);
    return cuda_ok(log,
                   "download",
                   cudaMemcpyAsync(host.data(),
                                   device.data(),
                                   count * sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   stream)) &&
           cuda_ok(log, "synchronize the download", cudaStreamSynchronize(stream));
  }

  // ---- The model's calls ----

  // grid() of one field, f32 [ny, nx, k] on the device, copied to host.
  inline bool model_grid(CheckLog& log,
                         const curf::IEnvironmentModel& model,
                         ModelRuntime& runtime,
                         const EnvironmentField& field,
                         const curf::GridSpec& grid,
                         curf::Epoch epoch,
                         double t_s,
                         std::vector<float>& host) {
    const std::size_t count = grid_point_count(grid) * static_cast<std::size_t>(field.components);
    DeviceArray<float> output;
    if (!output.allocate(log, count)) {
      return false;
    }
    const curf::TensorView view =
        device_view(output.data(), curf::DType::f32, {grid.ny, grid.nx, field.components});
    return quiet_status_ok(log,
                           std::string("grid(") + field.name + ") at epoch " +
                               std::to_string(epoch.gps_ns) + " ns, t " + format(t_s, 17) + " s",
                           model.grid(field.field, grid, epoch, t_s, view, runtime.context())) &&
           download(log, output, count, runtime.stream(), host);
  }

  // Points relative to an anchor, each with its own time (f64), as sample() takes them.
  struct PointQuery {
    std::array<double, 3> anchor{};
    std::vector<std::array<float, 3>> points;  // relative to the anchor; z is ignored
    std::vector<double> times_s;               // s since the call epoch

    // The absolute scene-frame position of a point, exact in FP64 for the tests' values.
    Position position(std::size_t point) const {
      return {anchor[0] + static_cast<double>(points[point][0]),
              anchor[1] + static_cast<double>(points[point][1])};
    }
  };

  // The device tensors of a query: points f32 [N, 3], anchor f64 [3], the time table
  // f64 [M] and the time index u32 [N], all CUDA. Buffers hold at least one element so that the
  // views are never null unless a test makes them so.
  struct DeviceQuery {
    DeviceArray<float> points;
    DeviceArray<double> anchor;
    DeviceArray<double> times_s;
    DeviceArray<std::uint32_t> time_index;
    std::int64_t point_count = 0;
    std::int64_t time_count = 0;

    // The time table is formed from query.times_s (time_table).
    bool upload_query(CheckLog& log, const PointQuery& query, cudaStream_t stream) {
      const TimeTable table = time_table(query.times_s);
      return upload_table(log, query, table, stream);
    }

    // An explicit table and index (for the time-order and capture checks).
    bool upload_table(CheckLog& log,
                      const PointQuery& query,
                      const TimeTable& table,
                      cudaStream_t stream) {
      std::vector<float> flat;
      flat.reserve(3 * query.points.size());
      for (const std::array<float, 3>& point : query.points) {
        flat.insert(flat.end(), point.begin(), point.end());
      }
      const std::vector<double> anchor_values(query.anchor.begin(), query.anchor.end());
      point_count = static_cast<std::int64_t>(query.points.size());
      time_count = static_cast<std::int64_t>(table.times_s.size());
      return upload_padded(log, flat, points, stream) &&
             upload_padded(log, anchor_values, anchor, stream) &&
             upload_padded(log, table.times_s, times_s, stream) &&
             upload_padded(log, table.index, time_index, stream);
    }

    curf::TensorView points_view() const {
      return device_view(points.data(), curf::DType::f32, {point_count, 3});
    }
    curf::TensorView anchor_view() const {
      return device_view(anchor.data(), curf::DType::f64, {3});
    }
    curf::TensorView times_view() const {
      return device_view(times_s.data(), curf::DType::f64, {time_count});
    }
    curf::TensorView index_view() const {
      return device_view(time_index.data(), curf::DType::u32, {point_count});
    }

   private:
    template <typename Value>
    static bool upload_padded(CheckLog& log,
                              const std::vector<Value>& host,
                              DeviceArray<Value>& device,
                              cudaStream_t stream) {
      std::vector<Value> padded = host;
      if (padded.empty()) {
        padded.push_back(Value{});
      }
      return upload(log, padded, device, stream);
    }
  };

  // ---- reserve_samples ----

  // The capacity the model tests reserve unless a check says otherwise: every model_test query
  // fits (at most 2000 points and 3 distinct times), with every field the sea provides.
  inline constexpr std::int64_t kDefaultMaxPoints = 4096;
  inline constexpr std::int32_t kDefaultMaxTimes = 8;

  inline curf::EnvSampleCapacity default_capacity() {
    return {kDefaultMaxPoints, kDefaultMaxTimes, kSeaModelFields};
  }

  inline bool reserve_samples(CheckLog& log,
                              curf::IEnvironmentModel& model,
                              ModelRuntime& runtime,
                              const curf::EnvSampleCapacity& capacity) {
    return quiet_status_ok(log,
                           "reserve_samples(" + std::to_string(capacity.max_points) + " points, " +
                               std::to_string(capacity.max_times) + " times, fields " +
                               std::to_string(capacity.fields) + ")",
                           model.reserve_samples(capacity, runtime.context())) &&
           cuda_ok(log, "synchronize after reserve", cudaStreamSynchronize(runtime.stream()));
  }

  // sample() of a field mask, f32 [N, K] on the device (K = env_columns(mask)), copied to host.
  inline bool model_sample_mask(CheckLog& log,
                                const curf::IEnvironmentModel& model,
                                ModelRuntime& runtime,
                                std::uint32_t mask,
                                const PointQuery& query,
                                curf::Epoch epoch,
                                const curf::EnvSampleOptions& options,
                                std::vector<float>& host) {
    DeviceQuery device;
    if (!device.upload_query(log, query, runtime.stream())) {
      return false;
    }
    const int columns = env_columns(mask);
    const std::size_t count = query.points.size() * static_cast<std::size_t>(columns);
    DeviceArray<float> output;
    if (!output.allocate(log, std::max<std::size_t>(1, count))) {
      return false;
    }
    const curf::TensorView view =
        device_view(output.data(), curf::DType::f32, {device.point_count, columns});
    return quiet_status_ok(log,
                           "sample(fields " + std::to_string(mask) + ") of " +
                               std::to_string(query.points.size()) + " points, " +
                               std::to_string(device.time_count) + " times, at epoch " +
                               std::to_string(epoch.gps_ns) + " ns",
                           model.sample(mask,
                                        epoch,
                                        device.points_view(),
                                        device.anchor_view(),
                                        device.times_view(),
                                        device.index_view(),
                                        options,
                                        view,
                                        runtime.context())) &&
           download(log, output, count, runtime.stream(), host);
  }

  // sample() of one field, f32 [N, k] on the device, copied to host.
  inline bool model_sample(CheckLog& log,
                           const curf::IEnvironmentModel& model,
                           ModelRuntime& runtime,
                           const EnvironmentField& field,
                           const PointQuery& query,
                           curf::Epoch epoch,
                           std::vector<float>& host,
                           const curf::EnvSampleOptions& options = {}) {
    return model_sample_mask(log, model, runtime, field.field, query, epoch, options, host);
  }

  // ---- The same fields from SeaSurface ----

  // evaluate_grid of the field's surface components at absolute time t_s, interleaved
  // [ny, nx, k] like grid().
  inline bool surface_grid(CheckLog& log,
                           SeaSurface& surface,
                           const EnvironmentField& field,
                           const curf::GridSpec& grid,
                           double t_s,
                           cudaStream_t stream,
                           std::vector<float>& interleaved) {
    SurfaceOutputs outputs;
    HostOutputs host;
    SurfaceStatistics statistics{};
    const std::size_t count = grid_point_count(grid);
    if (!outputs.allocate(log, count, surface_mask(field)) ||
        !evaluate_surface_grid(log, surface, grid, t_s, outputs, statistics, stream, host)) {
      return false;
    }
    interleaved.assign(count * static_cast<std::size_t>(field.components), 0.0F);
    for (std::size_t point = 0; point < count; ++point) {
      for (int component = 0; component < field.components; ++component) {
        interleaved[point * field.components + component] =
            host[index_of(field.surface[component])][point];
      }
    }
    return true;
  }

  // Bit-for-bit comparison of float arrays; prints the first difference.
  inline bool same_floats(CheckLog& log,
                          const std::string& what,
                          const std::vector<float>& measured,
                          const std::vector<float>& expected) {
    std::size_t differing = 0;
    std::size_t first = measured.size();
    if (measured.size() == expected.size()) {
      for (std::size_t index = 0; index < measured.size(); ++index) {
        if (std::memcmp(&measured[index], &expected[index], sizeof(float)) != 0) {
          first = differing == 0 ? index : first;
          ++differing;
        }
      }
    }
    std::string detail =
        std::to_string(measured.size()) + " values, " + std::to_string(differing) + " differ";
    if (measured.size() != expected.size()) {
      detail =
          "sizes " + std::to_string(measured.size()) + " and " + std::to_string(expected.size());
    } else if (differing > 0) {
      detail += " (first at " + std::to_string(first) + ": " + format(measured[first], 9) + " vs " +
                format(expected[first], 9) + ")";
    }
    return log.is_true(what + ": bitwise equal",
                       measured.size() == expected.size() && differing == 0,
                       detail);
  }

  // ---- stderr ----

  // Redirects file descriptor 2 to a temporary file between begin() and end().
  class StderrCapture {
   public:
    StderrCapture() = default;
    StderrCapture(const StderrCapture&) = delete;
    StderrCapture& operator=(const StderrCapture&) = delete;
    ~StderrCapture() { restore(); }

    bool begin() {
      std::fflush(stderr);
      file_ = std::tmpfile();
      if (file_ == nullptr) {
        return false;
      }
      saved_ = ::dup(2);
      return saved_ >= 0 && ::dup2(::fileno(file_), 2) >= 0;
    }

    // The text written to stderr since begin().
    std::string end() {
      std::fflush(stderr);
      restore();
      std::string text;
      if (file_ != nullptr) {
        std::rewind(file_);
        char buffer[4096];
        std::size_t read = 0;
        while ((read = std::fread(buffer, 1, sizeof(buffer), file_)) > 0) {
          text.append(buffer, read);
        }
        std::fclose(file_);
        file_ = nullptr;
      }
      return text;
    }

   private:
    void restore() {
      if (saved_ >= 0) {
        std::fflush(stderr);
        ::dup2(saved_, 2);
        ::close(saved_);
        saved_ = -1;
      }
    }

    std::FILE* file_ = nullptr;
    int saved_ = -1;
  };

}  // namespace ocean_surface_test
