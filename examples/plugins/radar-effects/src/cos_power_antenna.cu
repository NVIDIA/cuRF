// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief example.antenna.cos_power: a scalar cos^n power pattern (IAntennaPattern).
 *
 * Power gain G(theta) = peak_gain * cos(theta)^exponent for theta < 90 deg off
 * the boresight and zero behind it. The field is the voltage sqrt(G) on the H
 * component and zero on V (a scalar pattern), for each body-frame direction.
 * The boresight is body +x unless a `boresight` vector is given.
 */
#include <array>
#include <cmath>
#include <cstdint>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/contracts/validation.hpp>
#include <curf/core/status.hpp>
#include <curf/core/tensor.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <iterator>

#include "radar_effects.hpp"

namespace example::radar_effects {
  namespace {
    using namespace curf;

    constexpr ParamSchema gain_schema{
        .type = ParamType::real,
        .description = param_string("Peak power gain G0, linear; >= 0."),
        .has_minimum = true,
        .minimum = {ParamKind::real, {.real = 0}}};
    constexpr ParamSchema exponent_schema{
        .type = ParamType::real,
        .description = param_string("Power-pattern exponent n in cos(theta)^n; >= 0."),
        .has_minimum = true,
        .minimum = {ParamKind::real, {.real = 0}}};
    constexpr ParamSchema component_schema{.type = ParamType::real};
    constexpr ParamSchema boresight_schema{
        .type = ParamType::list,
        .description =
            param_string("Boresight [x, y, z] in the platform body frame; default [1, 0, 0]."),
        .element = &component_schema,
        .min_items = 3,
        .has_max_items = true,
        .max_items = 3};
    constexpr ParamField fields[] = {
        {.name = param_string("peak_gain"), .schema = &gain_schema, .required = true},
        {.name = param_string("exponent"), .schema = &exponent_schema, .required = true},
        {.name = param_string("boresight"), .schema = &boresight_schema}};
    constexpr ParamSchema schema{.type = ParamType::object,
                                 .description = param_string("Scalar cos^n power pattern."),
                                 .fields = fields,
                                 .field_count = std::size(fields)};

    constexpr ModelInfo metadata{"example.antenna.cos_power",
                                 "IAntennaPattern",
                                 1,
                                 0,
                                 0,
                                 ReusePolicy::immutable_model};

    Status invalid(const char* message) noexcept {
      return failure(StatusCode::invalid_argument, message);
    }

    struct Pattern {
      double peak_voltage;   // sqrt(peak_gain)
      double half_exponent;  // n / 2: the voltage exponent
      double boresight[3];   // unit, body frame
    };

    // Read the schema-checked params; throws ParamError.
    Pattern read_pattern(const Params& params) {
      Pattern pattern{std::sqrt(number(get(params, "peak_gain"))),
                      number(get(params, "exponent")) / 2,
                      {1, 0, 0}};
      if (const Params* boresight = find(params, "boresight")) {
        const std::array<double, 3> direction = vector3(*boresight);
        double norm = 0;
        for (std::size_t i = 0; i < 3; ++i) {
          pattern.boresight[i] = direction[i];
          norm += pattern.boresight[i] * pattern.boresight[i];
        }
        norm = std::sqrt(norm);
        require(std::isfinite(norm) && norm != 0, "cos_power boresight is zero");
        for (double& component : pattern.boresight) component /= norm;
      }
      require(std::isfinite(pattern.peak_voltage) && std::isfinite(pattern.half_exponent),
              "cos_power peak_gain and exponent must be finite");
      return pattern;
    }

    // One thread per direction: H = sqrt(G0) cos(theta)^(n/2) in front, 0 behind; V = 0.
    __global__ void field_kernel(const double* directions, c64* out, std::size_t count, Pattern p) {
      const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= count) return;
      const double* d = directions + 3 * i;
      const double cosine = d[0] * p.boresight[0] + d[1] * p.boresight[1] + d[2] * p.boresight[2];
      const double voltage = cosine > 0 ? p.peak_voltage * pow(cosine, p.half_exponent) : 0;
      out[2 * i] = {static_cast<float>(voltage), 0};
      out[2 * i + 1] = {0, 0};
    }

    // A dense CUDA tensor of the given type and extents.
    bool dense_cuda(const TensorView& view,
                    DType dtype,
                    std::initializer_list<std::int64_t> dims,
                    std::int32_t device) noexcept {
      if (view.dtype != dtype || view.device != Device::cuda || view.device_id != device ||
          view.rank != dims.size() || !is_ok(validate_dense_view(view)))
        return false;
      std::size_t axis = 0;
      for (const std::int64_t extent : dims)
        if (view.shape[axis++] != extent) return false;
      return true;
    }

    class CosPowerAntenna final : public IAntennaPattern {
     public:
      // Throws ParamError on invalid params.
      explicit CosPowerAntenna(const Params& params) : pattern_(read_pattern(params)) {}

      ModelInfo info() const noexcept override { return metadata; }
      // Scalar, frequency independent and fixed: no capability bits.
      std::uint32_t capabilities() const noexcept override { return 0; }

      Status prepare(const RunContext& run) noexcept override {
        return run.device >= 0 ? success() : invalid("cos_power antenna needs a CUDA device");
      }

      Status field(const TensorView& directions,
                   const TensorView& frequency_hz,
                   const TensorView& beam_cmd_id,
                   TensorView out,
                   const ExecCtx& ctx) const noexcept override {
        if (!ctx.stream || directions.rank != 3) return invalid("cos_power field call differs");
        const std::int64_t rows = directions.shape[0], carriers = directions.shape[1];
        if (!dense_cuda(directions, DType::f64, {rows, carriers, 3}, ctx.device) ||
            !dense_cuda(frequency_hz, DType::f64, {rows}, ctx.device) ||
            !dense_cuda(beam_cmd_id, DType::u32, {rows}, ctx.device) ||
            !dense_cuda(out, DType::c64, {rows, carriers, 2}, ctx.device))
          return invalid("cos_power field tensors differ");
        const std::size_t count =
            static_cast<std::size_t>(rows) * static_cast<std::size_t>(carriers);
        if (count) {
          const std::size_t blocks = (count + 255) / 256;
          field_kernel<<<static_cast<unsigned>(blocks), 256, 0, ctx.stream>>>(
              static_cast<const double*>(directions.data),
              static_cast<c64*>(out.data),
              count,
              pattern_);
        }
        return cuda_status(cudaGetLastError());
      }

     private:
      Pattern pattern_;
    };

    Status create(void*, const Params& params, IModel*& out) noexcept {
      return create_model<CosPowerAntenna>(out, params);
    }
  }  // namespace

  curf::Status register_cos_power_antenna(curf::Registry& registry) noexcept {
    return registry.add_model({metadata, &schema, {nullptr, create, delete_model}, {}});
  }
}  // namespace example::radar_effects
