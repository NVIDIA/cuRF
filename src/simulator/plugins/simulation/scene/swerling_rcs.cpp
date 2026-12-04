// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Swerling RCS model (IRcsModel), host and device, and its registration.
 *
 * Point scattering passes nominal RCS plus stable target, coherence and
 * transmission IDs; the model returns realized power area in square meters
 * with the swerling.hpp law. It ignores the queries' geometry.
 */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <curf/core/rng.hpp>
#include <curf/core/status.hpp>
#include <curf/core/tensor.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulation/scene/swerling.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <limits>
#include <new>
#include <vector>

#include "scene/point_kernels.hpp"

namespace curf::scene {
  namespace {
    // The optional nonnegative seed defaults to zero. It fixes the model's
    // root stream; per-query physical IDs choose realizations within it.
    constexpr Params kZero = integer_value(0);
    constexpr ParamSchema kSeedSchema{.type = ParamType::integer,
                                      .description = param_string("Seed of the model's random "
                                                                  "stream, at least 0 (default "
                                                                  "0); the same seed repeats "
                                                                  "every realization."),
                                      .has_minimum = true,
                                      .minimum = kZero};
    constexpr ParamField kFields[]{{.name = param_string("seed"), .schema = &kSeedSchema}};
    constexpr ParamSchema kSchema{.type = ParamType::object, .fields = kFields, .field_count = 1};
    // IRcsModel 1.2: device sample with per-query geometry.
    constexpr ModelInfo kInfo{"curf.simulation.rcs.swerling",
                              "IRcsModel",
                              1,
                              2,
                              0,
                              ReusePolicy::immutable_model};
    // Part of the seed-stream identity: changing it changes every realization.
    // It is not a radar-mode selector; every reader uses the same key.
    constexpr char kRootDomain[] = "fmcw.simulation_in_loop.target_rcs.v1";
    constexpr std::uint64_t kRootNamespace =
        rng::namespace_hash(kRootDomain, sizeof(kRootDomain) - 1);

    // Draws are a pure function of the query, so neither block order nor
    // repeated queries advance another target's random sequence.
    class Swerling final : public IRcsModel,
                           public CollectionIndependent,
                           public IParamUpdateModel {
      RngKey root_{};
      bool prepared_ = false;

     public:
      explicit Swerling(std::uint64_t seed) noexcept
          : root_(rng::make_key(seed, kRootNamespace, 0)) {}

      ModelInfo info() const noexcept override { return kInfo; }

      Status prepare(const RunContext& /*run*/) noexcept override {
        if (prepared_)
          return failure(StatusCode::invalid_argument, "point RCS model is already prepared");
        prepared_ = true;
        return success();
      }

      // Validate every input even when fixed or zero RCS needs no draw.
      Status sample(std::span<const RcsQuery> queries,
                    std::span<double> rcs_sqm) const noexcept override {
        if (queries.size() != rcs_sqm.size())
          return failure(StatusCode::invalid_argument, "RCS query and output counts differ");
        for (std::size_t i = 0; i < queries.size(); ++i) {
          const Status status = sample_one(queries[i], rcs_sqm[i]);
          if (!is_ok(status)) return status;
        }
        return success();
      }

      std::size_t sample_workspace_bytes(std::size_t targets,
                                         std::size_t times) const noexcept override {
        return detail::align_device_bytes(targets * sizeof(detail::DeviceSwerling)) +
               times * sizeof(std::int64_t);
      }

      // Validate every query and transmission ID on the host, derive each
      // target's stream key once, upload the keys and IDs in one copy and draw
      // every (transmission, target) on the device. The staging is pageable, so
      // the copy has read it when cudaMemcpyAsync returns. The geometry is
      // not used.
      Status sample_device(std::span<const RcsQuery> targets,
                           std::span<const std::int64_t> transmissions,
                           const RcsGeometry& /*geometry*/,
                           TensorView rcs_sqm,
                           const ExecCtx& ctx) const noexcept override {
        const std::size_t count = targets.size(), times = transmissions.size();
        if (rcs_sqm.dtype != DType::f64 || rcs_sqm.device != Device::cuda || rcs_sqm.rank != 2 ||
            rcs_sqm.shape[0] != static_cast<std::int64_t>(times) ||
            rcs_sqm.shape[1] != static_cast<std::int64_t>(count))
          return failure(StatusCode::invalid_argument, "RCS query and output counts differ");
        Status status = validate_dense_view(rcs_sqm);
        if (!is_ok(status)) return status;
        for (const RcsQuery& query : targets) {
          RcsQuery checked = query;
          checked.transmission_id = 0;
          if (!valid(checked))
            return failure(StatusCode::invalid_argument, "point RCS query is invalid");
        }
        for (const std::int64_t transmission : transmissions)
          if (transmission < 0)
            return failure(StatusCode::invalid_argument, "point RCS query is invalid");
        if (!count || !times) return success();
        const std::size_t keys = detail::align_device_bytes(count * sizeof(detail::DeviceSwerling));
        const std::size_t bytes = keys + times * sizeof(std::int64_t);
        if (ctx.workspace.device != Device::cuda || ctx.workspace.dtype != DType::u8 ||
            ctx.workspace.rank != 1 || ctx.workspace.shape[0] < static_cast<std::int64_t>(bytes))
          return failure(StatusCode::invalid_argument, "point RCS workspace is too small");
        try {
          if (staging_.size() < bytes) staging_.resize(bytes);
        } catch (...) {
          return failure(StatusCode::out_of_memory, "point RCS staging allocation failed");
        }
        auto* rows = reinterpret_cast<detail::DeviceSwerling*>(staging_.data());
        for (std::size_t i = 0; i < count; ++i) {
          const RcsQuery& query = targets[i];
          // The common physical scene uses point-set identity 1 in every mode.
          rows[i] = {query.fluctuation_model ? swerling_key(root_,
                                                            1,
                                                            query.target_id,
                                                            query.fluctuation_model,
                                                            query.coherence_id)
                                             : RngKey{},
                     query.nominal_rcs_sqm,
                     query.fluctuation_model};
        }
        std::copy(transmissions.begin(),
                  transmissions.end(),
                  reinterpret_cast<std::int64_t*>(staging_.data() + keys));
        auto* device = static_cast<std::byte*>(ctx.workspace.data);
        status = cuda_status(
            cudaMemcpyAsync(device, staging_.data(), bytes, cudaMemcpyHostToDevice, ctx.stream));
        if (!is_ok(status)) return status;
        return detail::launch_swerling(reinterpret_cast<const detail::DeviceSwerling*>(device),
                                       count,
                                       reinterpret_cast<const std::int64_t*>(device + keys),
                                       times,
                                       static_cast<double*>(rcs_sqm.data),
                                       ctx.stream);
      }

     private:
      mutable std::vector<std::byte> staging_;

      bool valid(const RcsQuery& query) const noexcept {
        return prepared_ && query.fluctuation_model <= 4 && query.transmission_id >= 0 &&
               ((query.fluctuation_model != 1 && query.fluctuation_model != 3) ||
                (query.coherence_id != 0u)) &&
               std::isfinite(query.nominal_rcs_sqm) && query.nominal_rcs_sqm >= 0;
      }

      Status sample_one(const RcsQuery& query, double& output) const noexcept {
        if (!prepared_ || query.fluctuation_model > 4 || query.transmission_id < 0 ||
            ((query.fluctuation_model == 1 || query.fluctuation_model == 3) &&
             !query.coherence_id) ||
            !std::isfinite(query.nominal_rcs_sqm) || query.nominal_rcs_sqm < 0)
          return failure(StatusCode::invalid_argument, "point RCS query is invalid");

        if (!query.fluctuation_model || query.nominal_rcs_sqm == 0) {
          output = query.nominal_rcs_sqm;
          return success();
        }

        // The common physical scene uses point-set identity 1 in every mode.
        // The factor has unit mean in power, so nominal RCS stays the mean
        // area. Signal adapters take the square root for voltage amplitude.
        const double factor = swerling_power(root_,
                                             1,
                                             query.target_id,
                                             query.fluctuation_model,
                                             query.coherence_id,
                                             query.transmission_id);
        const double rcs_sqm = query.nominal_rcs_sqm * factor;
        if (!std::isfinite(rcs_sqm))
          return failure(StatusCode::not_supported, "point sampled RCS is nonfinite");
        output = rcs_sqm;
        return success();
      }
    };
  }  // namespace

  // The factory leaves output null unless validation and allocation succeed.
  Status register_point_rcs_models(Registry& registry) noexcept {
    return registry.add_model(
        {kInfo,
         &kSchema,
         {nullptr,
          [](void*, const Params& params, IModel*& output) noexcept -> Status {
            config::Error error{};
            // A large finite node cap: the composition applies the real budget, and the
            // default 65,536 nodes would cap long parameter lists a second time.
            config::Limits limits;
            limits.max_nodes = std::size_t{1} << 26;
            const Status status = config::validate_params(kSchema, params, error, limits);
            if (!is_ok(status)) return status;

            output = nullptr;
            return guarded_setup([&] {
              const auto seed = static_cast<std::uint64_t>(integer(params, "seed", 0));
              // NOLINTNEXTLINE(bugprone-unhandled-exception-at-new): guarded_setup catches it.
              output = new Swerling(seed);
            });
          },
          delete_model},
         {}});
  }
}  // namespace curf::scene
