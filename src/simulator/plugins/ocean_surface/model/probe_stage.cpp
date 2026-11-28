// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The curf.ocean_surface.probe stage: one grid() of the bound sea per block.
 *
 * The output lives in storage the stage owns; it is copied to the host and summarized as
 * `ocean_surface_probe: block <i> <field> <nx>x<ny> finite <count> rms <value>` on stderr.
 */
#include "model/probe_stage.hpp"

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <curf/core/diagnostics.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/planning.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <iterator>
#include <new>
#include <string_view>
#include <vector>

namespace curf::ocean_surface {
  namespace {
    struct ProbeField {
      std::string_view name;
      EnvField field;
      int components;  // k
    };
    constexpr ProbeField kProbeFields[] = {{"elevation", kEnvElevation, 1},
                                           {"slope", kEnvSlope, 2},
                                           {"orbital_velocity", kEnvOrbitalVelocity, 3},
                                           {"wind_velocity", kEnvWindVelocity, 2},
                                           {"displacement", kEnvDisplacement, 2},
                                           {"jacobian", kEnvJacobian, 1},
                                           {"velocity_divergence", kEnvVelocityDivergence, 1}};

    constexpr Params kFieldNames[] = {string_value("elevation"),
                                      string_value("slope"),
                                      string_value("orbital_velocity"),
                                      string_value("wind_velocity"),
                                      string_value("displacement"),
                                      string_value("jacobian"),
                                      string_value("velocity_divergence")};
    constexpr ParamSchema kFieldSchema{
        .type = ParamType::string,
        .description = param_string("Environment field to evaluate: elevation, slope, "
                                    "orbital_velocity, wind_velocity, displacement, jacobian or "
                                    "velocity_divergence."),
        .enum_values = kFieldNames,
        .enum_count = std::size(kFieldNames)};
    constexpr ParamSchema kLengthSchema{.type = ParamType::real,
                                        .dimension = ParamDimension::length};
    constexpr ParamSchema kOriginSchema{
        .type = ParamType::list,
        .description = param_string("Scene-frame position [x, y] of the first grid point in m."),
        .element = &kLengthSchema,
        .min_items = 2,
        .has_max_items = true,
        .max_items = 2};
    constexpr ParamSchema kSpacingSchema{.type = ParamType::list,
                                         .description = param_string("Grid spacing [x, y] in m."),
                                         .element = &kLengthSchema,
                                         .min_items = 2,
                                         .has_max_items = true,
                                         .max_items = 2};
    constexpr ParamSchema kCountSchema{
        .type = ParamType::integer,
        .description = param_string("Grid points along the axis, 1..4096."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = integer_value(1),
        .maximum = integer_value(4096)};
    constexpr ParamSchema kTimeSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::time,
        .description = param_string("Time after each block epoch in s (default 0).")};
    constexpr ParamField kProbeParamFields[] = {
        {.name = param_string("field"), .schema = &kFieldSchema, .required = true},
        {.name = param_string("origin_m"), .schema = &kOriginSchema, .required = true},
        {.name = param_string("spacing_m"), .schema = &kSpacingSchema, .required = true},
        {.name = param_string("nx"), .schema = &kCountSchema, .required = true},
        {.name = param_string("ny"), .schema = &kCountSchema, .required = true},
        {.name = param_string("t_s"),
         .schema = &kTimeSchema,
         .has_default = true,
         .default_value = real_value(0.0)}};
    constexpr ParamSchema kProbeSchema{
        .type = ParamType::object,
        .description = param_string("Evaluates one field of the bound sea on a fixed grid at every "
                                    "block epoch and logs its finite count and RMS to stderr."),
        .fields = kProbeParamFields,
        .field_count = std::size(kProbeParamFields)};

    constexpr ModelSlotInfo kModelSlots[] = {{"sea", "IEnvironmentModel", 1, 0, kEnvElevation}};
    constexpr std::uint32_t kSeaSlot = 0;
    constexpr StageInfo kMetadata{"curf.ocean_surface.probe",
                                  nullptr,
                                  0,
                                  nullptr,
                                  0,
                                  kModelSlots,
                                  1,
                                  0,
                                  {},
                                  ReusePolicy::block_retired};

    // The schema has normalized the values; a length or time may still be written as an integer.
    bool number(const Params& value, double& out) noexcept {
      if (value.kind == ParamKind::real)
        out = value.value.real;
      else if (value.kind == ParamKind::integer)
        out = static_cast<double>(value.value.integer);
      else
        return false;
      return std::isfinite(out);
    }

    bool pair(const Params& value, double (&out)[2]) noexcept {
      return value.kind == ParamKind::list && value.value.list.size == 2 &&
             number(value.value.list.data[0], out[0]) && number(value.value.list.data[1], out[1]);
    }

    class ProbeStage final : public IStage {
     public:
      ProbeStage() = default;
      ProbeStage(const ProbeStage&) = delete;
      ProbeStage& operator=(const ProbeStage&) = delete;
      ~ProbeStage() override {
        if (device_values_) cudaFree(device_values_);
      }

      [[nodiscard]] StageInfo info() const noexcept override { return kMetadata; }

      Status configure(const Params& params, const ModelBindings& bindings) noexcept override {
        if (sea_) return invalid("ocean surface probe is already configured");
        if (params.kind != ParamKind::object)
          return invalid("ocean surface probe params must be an object");
        bool has_field = false;
        for (std::size_t i = 0; i < params.value.object.size; ++i) {
          const ParamEntry& entry = params.value.object.data[i];
          const Params& value = entry.value;
          if (equal(entry.name, "field") && value.kind == ParamKind::string) {
            for (const ProbeField& candidate : kProbeFields)
              if (equal(value.value.string, candidate.name)) {
                field_ = candidate;
                has_field = true;
              }
          } else if (equal(entry.name, "origin_m")) {
            if (!pair(value, grid_.origin))
              return invalid("ocean surface probe origin_m must be two finite numbers");
          } else if (equal(entry.name, "spacing_m")) {
            if (!pair(value, grid_.spacing) || grid_.spacing[0] <= 0 || grid_.spacing[1] <= 0)
              return invalid("ocean surface probe spacing_m must be two positive finite numbers");
          } else if (equal(entry.name, "nx") && value.kind == ParamKind::integer) {
            grid_.nx = static_cast<std::int32_t>(value.value.integer);
          } else if (equal(entry.name, "ny") && value.kind == ParamKind::integer) {
            grid_.ny = static_cast<std::int32_t>(value.value.integer);
          } else if (equal(entry.name, "t_s")) {
            if (!number(value, t_s_))
              return invalid("ocean surface probe t_s must be a finite number");
          }
        }
        if (!has_field || grid_.nx <= 0 || grid_.ny <= 0)
          return invalid("ocean surface probe needs field, nx and ny");

        const auto* sea = dynamic_cast<const IEnvironmentModel*>(bindings.at(kSeaSlot));
        if (!sea) return invalid("ocean surface probe slot sea needs an IEnvironmentModel");
        if ((sea->fields() & field_.field) == 0)
          return invalid("ocean surface probe field is not provided by the bound model");
        sea_ = sea;
        return success();
      }

      Status prepare(const RunContext& /*run*/) noexcept override {
        if (!sea_ || device_values_)
          return invalid("ocean surface probe prepare needs configure first and runs once");
        try {
          host_values_.resize(value_count());
        } catch (const std::bad_alloc&) {
          return failure(StatusCode::out_of_memory, "ocean surface probe allocation failed");
        }
        return cuda_status(
            cudaMalloc(reinterpret_cast<void**>(&device_values_), value_count() * sizeof(float)));
      }

      Status execute(BlockContext& context,
                     const Inputs& /*inputs*/,
                     Outputs& /*outputs*/) noexcept override {
        if (!device_values_ || !context.header)
          return invalid("ocean surface probe execute needs prepare and a block header");
        ExecCtx call{};
        Status status = model_call_context(context, *sea_, call);
        if (!is_ok(status)) return status;

        TensorView out{};
        out.data = device_values_;
        out.dtype = DType::f32;
        out.device = Device::cuda;
        out.rank = 3;
        out.device_id = call.device;
        out.shape[0] = grid_.ny;
        out.shape[1] = grid_.nx;
        out.shape[2] = field_.components;
        status = sea_->grid(field_.field, grid_, context.header->epoch, t_s_, out, call);
        if (is_ok(status))
          status = cuda_status(cudaMemcpyAsync(host_values_.data(),
                                               device_values_,
                                               host_values_.size() * sizeof(float),
                                               cudaMemcpyDeviceToHost,
                                               call.stream));
        if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(call.stream));
        if (!is_ok(status)) return status;

        log_summary(context.header->block_index);
        return success();
      }

      Status finish(const RunContext& /*run*/) noexcept override { return success(); }

     private:
      [[nodiscard]] std::size_t value_count() const noexcept {
        return static_cast<std::size_t>(grid_.nx) * grid_.ny * field_.components;
      }

      // RMS over the finite values, every component together.
      void log_summary(std::int64_t block_index) const noexcept {
        std::size_t finite_count = 0;
        double sum_squares = 0;
        for (const float value : host_values_) {
          if (!std::isfinite(value)) continue;
          ++finite_count;
          sum_squares += static_cast<double>(value) * value;
        }
        const double rms =
            finite_count ? std::sqrt(sum_squares / static_cast<double>(finite_count)) : 0.0;
        char line[160];
        std::snprintf(line,
                      sizeof(line),
                      "ocean_surface_probe: block %lld %.*s %dx%d finite %zu rms %.9g",
                      static_cast<long long>(block_index),
                      static_cast<int>(field_.name.size()),
                      field_.name.data(),
                      grid_.nx,
                      grid_.ny,
                      finite_count,
                      rms);
        log(LogLevel::info, line);
      }

      const IEnvironmentModel* sea_ = nullptr;
      ProbeField field_{};
      GridSpec grid_{};
      double t_s_ = 0;
      float* device_values_ = nullptr;  // [ny, nx, k]
      std::vector<float> host_values_;
    };
  }  // namespace

  Status register_probe_stage(Registry& registry) noexcept {
    return registry.add_stage({kMetadata,
                               &kProbeSchema,
                               {nullptr,
                                [](void*, const Params&, IStage*& out) noexcept {
                                  out = nullptr;
                                  try {
                                    out = new ProbeStage;
                                    return success();
                                  } catch (const std::bad_alloc&) {
                                    return failure(StatusCode::out_of_memory,
                                                   "ocean surface probe allocation failed");
                                  }
                                },
                                [](void*, IStage* stage) noexcept { delete stage; }},
                               {}});
  }
}  // namespace curf::ocean_surface
