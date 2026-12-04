// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Forward-scatter RCS model (IRcsModel) on a bound base model, and its registration.
 *
 * curf.simulation.rcs.forward_scatter gives the targets it lists (by ID) a forward lobe
 * (forward_scatter.hpp): realized sigma = mean sigma(beta) * u, with u the base
 * model's unit-mean factor for the same draw keys, u = base(sigma_mono) /
 * sigma_mono, or the base's draw for a unit nominal when sigma_mono is zero.
 * A target it does not list gets the base model's value unchanged.
 */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <curf/core/status.hpp>
#include <curf/core/tensor.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulation/scene/forward_scatter.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>

#include "scene/point_kernels.hpp"

namespace curf::scene {
  namespace {
    constexpr Params kZeroArea = real_value(0.0);
    constexpr Params kZeroId = integer_value(0);
    constexpr ParamSchema kIdSchema{
        .type = ParamType::integer,
        .description = param_string("Target ID, as the point scene's `id` (nonnegative)."),
        .has_minimum = true,
        .minimum = kZeroId};
    constexpr ParamSchema kAreaSchema{
        .type = ParamType::real,
        .description = param_string("Silhouette area A in square meters (unit m^2); finite and "
                                    "greater than 0."),
        .has_minimum = true,
        .minimum = kZeroArea,
        .exclusive_minimum = true};
    constexpr ParamField kEntryFields[]{
        {.name = param_string("id"), .schema = &kIdSchema, .required = true},
        {.name = param_string("silhouette_area_m2"), .schema = &kAreaSchema, .required = true}};
    constexpr ParamSchema kEntrySchema{
        .type = ParamType::object,
        .description = param_string("One target's forward-scatter parameters."),
        .fields = kEntryFields,
        .field_count = std::size(kEntryFields)};
    constexpr ParamSchema kTargetsSchema{
        .type = ParamType::list,
        .description = param_string("The targets with a forward-scatter lobe; IDs are unique."),
        .element = &kEntrySchema,
        .min_items = 1};
    constexpr ParamField kFields[]{
        {.name = param_string("targets"), .schema = &kTargetsSchema, .required = true}};
    constexpr ParamSchema kSchema{
        .type = ParamType::object,
        .description = param_string("Forward-scatter lobe on the bound base RCS model."),
        .fields = kFields,
        .field_count = std::size(kFields)};
    // IRcsModel 1.2: per-query geometry.
    constexpr ModelInfo kInfo{"curf.simulation.rcs.forward_scatter",
                              "IRcsModel",
                              1,
                              2,
                              0,
                              ReusePolicy::immutable_model};

    // The base model's draws scaled by the forward-scatter law for the targets
    // in `areas_` (sorted by ID); see the file comment.
    class ForwardScatter final : public IRcsModel,
                                 public IModelBinder,
                                 public CollectionIndependent,
                                 public IParamUpdateModel {
     public:
      static constexpr ModelSlotInfo kSlots[] = {{"base", "IRcsModel", 1, 2, 0}};

      // Reads the targets list; throws ParamError.
      explicit ForwardScatter(const Params& params) {
        const ParamList targets =
            list(get(params, "targets"), 1, std::numeric_limits<std::size_t>::max());
        for (std::size_t i = 0; i < targets.size; ++i) {
          const std::int64_t id = integer(get(targets.data[i], "id"));
          require(id >= 0, "forward_scatter target id must be nonnegative");
          const double area = number(get(targets.data[i], "silhouette_area_m2"));
          require(area > 0, "forward_scatter silhouette_area_m2 must be finite and above zero");
          areas_.emplace_back(static_cast<std::uint64_t>(id), area);
        }
        std::sort(areas_.begin(), areas_.end());
        for (std::size_t i = 1; i < areas_.size(); ++i)
          require(areas_[i].first != areas_[i - 1].first,
                  "forward_scatter target ids must be unique");
      }

      ModelInfo info() const noexcept override { return kInfo; }

      Status bind(const ModelBindings& bindings) noexcept override {
        const auto* base = dynamic_cast<const IRcsModel*>(bindings.at(0));
        if (prepared_ || base_ || !base)
          return failure(StatusCode::invalid_argument,
                         "forward_scatter needs one base RCS model binding");
        base_ = base;
        return success();
      }

      Status prepare(const RunContext& /*run*/) noexcept override {
        if (prepared_)
          return failure(StatusCode::invalid_argument, "forward_scatter is already prepared");
        if (!base_) return failure(StatusCode::invalid_argument, "forward_scatter has no base");
        prepared_ = true;
        return success();
      }

      // The base fills every output; listed targets are then rescaled. A zero
      // nominal RCS asks the base once more for a unit nominal.
      Status sample(std::span<const RcsQuery> queries,
                    std::span<double> rcs_sqm) const noexcept override {
        if (!prepared_)
          return failure(StatusCode::invalid_argument, "forward_scatter is not prepared");
        Status status = base_->sample(queries, rcs_sqm);
        if (!is_ok(status)) return status;
        for (std::size_t i = 0; i < queries.size(); ++i) {
          const RcsQuery& query = queries[i];
          const double* area = find(query.target_id);
          if (!area) continue;
          if (!valid_geometry(query))
            return failure(StatusCode::invalid_argument, "forward_scatter RCS geometry is invalid");
          double unit = query.nominal_rcs_sqm, draw = rcs_sqm[i];
          if (unit == 0) {
            RcsQuery unit_query = query;
            unit_query.nominal_rcs_sqm = unit = 1;
            status = base_->sample(std::span(&unit_query, 1), std::span(&draw, 1));
            if (!is_ok(status)) return status;
          }
          const double mean = forward_scatter_rcs(query.nominal_rcs_sqm,
                                                  *area,
                                                  query.wavelength_m,
                                                  query.tx_look.data(),
                                                  query.rx_look.data());
          rcs_sqm[i] = mean * (draw / unit);
          if (!std::isfinite(rcs_sqm[i]))
            return failure(StatusCode::not_supported, "point sampled RCS is nonfinite");
        }
        return success();
      }

      // This model's per-target table, then the base model's workspace.
      std::size_t sample_workspace_bytes(std::size_t targets,
                                         std::size_t times) const noexcept override {
        return table_bytes(targets) + (base_ ? base_->sample_workspace_bytes(targets, times) : 0);
      }

      // The base draws into rcs_sqm (with a unit nominal for listed targets of
      // zero RCS), then one kernel rescales the listed targets in place. The
      // table upload is pageable, so the staging is free on return.
      Status sample_device(std::span<const RcsQuery> targets,
                           std::span<const std::int64_t> transmissions,
                           const RcsGeometry& geometry,
                           TensorView rcs_sqm,
                           const ExecCtx& ctx) const noexcept override {
        if (!prepared_)
          return failure(StatusCode::invalid_argument, "forward_scatter is not prepared");
        const std::size_t count = targets.size(), times = transmissions.size();
        const auto looks_valid = [&](const TensorView& look) {
          return look.dtype == DType::f64 && look.device == Device::cuda && look.rank == 3 &&
                 look.shape[0] == static_cast<std::int64_t>(times) &&
                 look.shape[1] == static_cast<std::int64_t>(count) && look.shape[2] == 3 &&
                 is_ok(validate_dense_view(look));
        };
        const TensorView& wavelength = geometry.wavelength_m;
        if (!looks_valid(geometry.tx_look) || !looks_valid(geometry.rx_look) ||
            wavelength.dtype != DType::f64 || wavelength.device != Device::cuda ||
            wavelength.rank != 1 || wavelength.shape[0] != static_cast<std::int64_t>(times) ||
            !is_ok(validate_dense_view(wavelength)))
          return failure(StatusCode::invalid_argument, "forward_scatter RCS geometry is invalid");
        if (!count || !times)
          return base_->sample_device(targets, transmissions, geometry, rcs_sqm, ctx);
        const std::size_t table = table_bytes(count);
        if (ctx.workspace.device != Device::cuda || ctx.workspace.dtype != DType::u8 ||
            ctx.workspace.rank != 1 ||
            ctx.workspace.shape[0] <
                static_cast<std::int64_t>(sample_workspace_bytes(count, times)))
          return failure(StatusCode::invalid_argument,
                         "forward_scatter RCS workspace is too small");
        try {
          if (rows_.size() < count) rows_.resize(count);
        } catch (...) {
          return failure(StatusCode::out_of_memory, "forward_scatter staging allocation failed");
        }
        bool unit_queries = false, active = false;
        for (std::size_t i = 0; i < count; ++i) {
          const double* area = find(targets[i].target_id);
          const double nominal = targets[i].nominal_rcs_sqm;
          rows_[i] = {area ? *area : 0, nominal, nominal == 0 ? 1.0 : nominal, area ? 1u : 0u};
          unit_queries |= (area != nullptr) && nominal == 0;
          active |= area != nullptr;
        }
        std::span<const RcsQuery> base_queries = targets;
        if (unit_queries) {
          try {
            queries_.assign(targets.begin(), targets.end());
          } catch (...) {
            return failure(StatusCode::out_of_memory, "forward_scatter staging allocation failed");
          }
          for (std::size_t i = 0; i < count; ++i)
            if (rows_[i].active && queries_[i].nominal_rcs_sqm == 0)
              queries_[i].nominal_rcs_sqm = 1;
          base_queries = queries_;
        }
        auto* device = static_cast<std::byte*>(ctx.workspace.data);
        ExecCtx base = ctx;
        base.workspace.data = device + table;
        base.workspace.shape[0] = ctx.workspace.shape[0] - static_cast<std::int64_t>(table);
        Status status = base_->sample_device(base_queries, transmissions, geometry, rcs_sqm, base);
        if (!is_ok(status) || !active) return status;
        status = cuda_status(cudaMemcpyAsync(device,
                                             rows_.data(),
                                             count * sizeof(detail::DeviceForwardScatter),
                                             cudaMemcpyHostToDevice,
                                             ctx.stream));
        if (!is_ok(status)) return status;
        return detail::launch_forward_scatter(
            reinterpret_cast<const detail::DeviceForwardScatter*>(device),
            count,
            static_cast<const double*>(geometry.tx_look.data),
            static_cast<const double*>(geometry.rx_look.data),
            static_cast<const double*>(wavelength.data),
            times,
            static_cast<double*>(rcs_sqm.data),
            ctx.stream);
      }

     private:
      std::vector<std::pair<std::uint64_t, double>> areas_;
      const IRcsModel* base_ = nullptr;
      bool prepared_ = false;
      // Host staging for sample_device. IRcsModel's prepare does not give the
      // target count, so these grow on the first call (as Swerling's staging
      // does) and are reused afterward without allocating.
      mutable std::vector<detail::DeviceForwardScatter> rows_;
      mutable std::vector<RcsQuery> queries_;

      static std::size_t table_bytes(std::size_t targets) noexcept {
        return detail::align_device_bytes(targets * sizeof(detail::DeviceForwardScatter));
      }

      // The silhouette area of a listed target, or null.
      const double* find(std::uint64_t id) const noexcept {
        const auto entry = std::lower_bound(areas_.begin(),
                                            areas_.end(),
                                            id,
                                            [](const std::pair<std::uint64_t, double>& row,
                                               std::uint64_t key) { return row.first < key; });
        return entry != areas_.end() && entry->first == id ? &entry->second : nullptr;
      }

      // Finite looks of nonzero length and a finite positive wavelength.
      static bool valid_geometry(const RcsQuery& query) noexcept {
        double tx = 0, rx = 0;
        for (int j = 0; j < 3; ++j) {
          if (!std::isfinite(query.tx_look[j]) || !std::isfinite(query.rx_look[j])) return false;
          tx += query.tx_look[j] * query.tx_look[j];
          rx += query.rx_look[j] * query.rx_look[j];
        }
        return tx > 0 && rx > 0 && std::isfinite(query.wavelength_m) && query.wavelength_m > 0;
      }
    };
  }  // namespace

  // The factory leaves output null unless validation and allocation succeed.
  Status register_forward_scatter_rcs_model(Registry& registry) noexcept {
    ModelRegistration registration{
        kInfo,
        &kSchema,
        {nullptr,
         [](void*, const Params& params, IModel*& output) noexcept -> Status {
           output = nullptr;
           config::Error error{};
           // A large finite node cap: the composition applies the real budget.
           config::Limits limits;
           limits.max_nodes = std::size_t{1} << 26;
           const Status status = config::validate_params(kSchema, params, error, limits);
           if (!is_ok(status)) return status;
           return create_model<ForwardScatter>(output, params);
         },
         delete_model},
        {}};
    registration.models = ForwardScatter::kSlots;
    registration.model_count = static_cast<std::int32_t>(std::size(ForwardScatter::kSlots));
    return registry.add_model(registration);
  }
}  // namespace curf::scene
