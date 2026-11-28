// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief example.rcs.scaled: RCS fluctuation that scales every target (IRcsModel).
 *
 * Returns factor * nominal RCS (m^2) for every query, whatever the target's
 * fluctuation model. cuRF's point mechanism binds it in its `rcs` slot in
 * place of the built-in Swerling model. sample_device writes the same values
 * on the device for every (transmission, target).
 */
#include <cmath>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/core/status.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <iterator>
#include <vector>

#include "radar_effects.hpp"

namespace example::radar_effects {
  namespace {
    using namespace curf;

    constexpr ParamSchema factor_schema{.type = ParamType::real,
                                        .description = param_string("RCS scale factor; >= 0."),
                                        .has_minimum = true,
                                        .minimum = {ParamKind::real, {.real = 0}}};
    constexpr ParamField fields[] = {
        {.name = param_string("factor"), .schema = &factor_schema, .required = true}};
    constexpr ParamSchema schema{.type = ParamType::object,
                                 .description = param_string("Scales every nominal RCS."),
                                 .fields = fields,
                                 .field_count = std::size(fields)};

    // IRcsModel 1.2: sample_device with per-query geometry (not used here).
    constexpr ModelInfo metadata{"example.rcs.scaled",
                                 "IRcsModel",
                                 1,
                                 2,
                                 0,
                                 ReusePolicy::immutable_model};

    Status invalid(const char* message) noexcept {
      return failure(StatusCode::invalid_argument, message);
    }

    // One thread per (transmission, target): factor times the target's nominal RCS.
    __global__ void scaled_kernel(const double* nominal,
                                  std::size_t count,
                                  std::size_t total,
                                  double factor,
                                  double* rcs_sqm) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index < total) rcs_sqm[index] = factor * nominal[index % count];
    }

    class ScaledRcs final : public IRcsModel {
     public:
      // Reads factor; throws ParamError.
      explicit ScaledRcs(const Params& params) : factor_(number(get(params, "factor"))) {
        require(factor_ >= 0, "rcs.scaled factor must be finite and nonnegative");
      }

      ModelInfo info() const noexcept override { return metadata; }

      Status prepare(const RunContext&) noexcept override { return success(); }

      Status sample(std::span<const RcsQuery> queries,
                    std::span<double> rcs_sqm) const noexcept override {
        if (queries.size() != rcs_sqm.size()) return invalid("RCS query and output counts differ");
        for (std::size_t i = 0; i < queries.size(); ++i) {
          const double nominal = queries[i].nominal_rcs_sqm;
          if (!std::isfinite(nominal) || nominal < 0) return invalid("nominal RCS is invalid");
          rcs_sqm[i] = factor_ * nominal;
        }
        return success();
      }

      std::size_t sample_workspace_bytes(std::size_t targets, std::size_t) const noexcept override {
        return targets * sizeof(double);
      }

      // Validate on the host, upload the nominal RCS (pageable, so the staging
      // is free on return) and scale every (transmission, target) on the device.
      Status sample_device(std::span<const RcsQuery> targets,
                           std::span<const std::int64_t> transmissions,
                           const RcsGeometry&,
                           TensorView rcs_sqm,
                           const ExecCtx& ctx) const noexcept override {
        const std::size_t count = targets.size(), times = transmissions.size();
        if (rcs_sqm.dtype != DType::f64 || rcs_sqm.device != Device::cuda || rcs_sqm.rank != 2 ||
            rcs_sqm.shape[0] != static_cast<std::int64_t>(times) ||
            rcs_sqm.shape[1] != static_cast<std::int64_t>(count))
          return invalid("RCS query and output counts differ");
        if (!count || !times) return success();
        if (ctx.workspace.device != Device::cuda ||
            ctx.workspace.shape[0] < static_cast<std::int64_t>(count * sizeof(double)))
          return invalid("RCS workspace is too small");
        try {
          staging_.resize(count);
        } catch (...) {
          return failure(StatusCode::out_of_memory, "RCS staging allocation failed");
        }
        for (std::size_t i = 0; i < count; ++i) {
          staging_[i] = targets[i].nominal_rcs_sqm;
          if (!std::isfinite(staging_[i]) || staging_[i] < 0)
            return invalid("nominal RCS is invalid");
        }
        Status status = cuda_status(cudaMemcpyAsync(ctx.workspace.data,
                                                    staging_.data(),
                                                    count * sizeof(double),
                                                    cudaMemcpyHostToDevice,
                                                    ctx.stream));
        if (!is_ok(status)) return status;
        constexpr int threads = 256;
        const std::size_t total = count * times;
        scaled_kernel<<<(total + threads - 1) / threads, threads, 0, ctx.stream>>>(
            static_cast<const double*>(ctx.workspace.data),
            count,
            total,
            factor_,
            static_cast<double*>(rcs_sqm.data));
        return cuda_status(cudaGetLastError());
      }

     private:
      double factor_;
      mutable std::vector<double> staging_;
    };

    Status create(void*, const Params& params, IModel*& out) noexcept {
      return create_model<ScaledRcs>(out, params);
    }
  }  // namespace

  curf::Status register_scaled_rcs(curf::Registry& registry) noexcept {
    return registry.add_model({metadata, &schema, {nullptr, create, delete_model}, {}});
  }
}  // namespace example::radar_effects
