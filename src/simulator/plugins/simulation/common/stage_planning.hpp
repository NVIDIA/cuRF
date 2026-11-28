// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Planning metadata shared by the simulation stages.
 *
 * StagePlanning owns the axis and allocation descriptors, not buffers; the
 * runtime borrows them to select a block shape before preparing storage.
 * point_model_context gives each model call its runtime execution context.
 * The field helpers describe output tensors once, for both the derived port
 * capacities (maximum counts) and execute (active counts).
 */
#pragma once
#include <cstddef>
#include <curf/simulator/runtime/capacity.hpp>
#include <utility>

#include "common/models.hpp"

namespace curf::scene::detail {
  // A dense tensor of dtype and device with the given shape.
  inline TensorSpec tensor_spec(DType dtype,
                                Device device,
                                std::initializer_list<std::int64_t> shape) noexcept {
    TensorSpec spec{dtype, device, static_cast<std::uint8_t>(shape.size()), {}};
    std::copy(shape.begin(), shape.end(), spec.shape);
    return spec;
  }

  // The TensorView at byte offset `field_offset` of a contract record.
  template <class Record>
  TensorView& record_field(Record& record, std::size_t field_offset) noexcept {
    return *reinterpret_cast<TensorView*>(reinterpret_cast<std::byte*>(&record) + field_offset);
  }

  // Borrow output tensor `index` of `port` into `out`, narrowed to `active`.
  inline Status output(BlockContext& ctx,
                       std::size_t port,
                       std::size_t index,
                       const TensorSpec& active,
                       TensorView& out) noexcept {
    const Status status = ctx.output_tensor(port, index, out);
    if (!is_ok(status)) return status;
    return view(out, active.dtype, active.device, {active.shape, active.rank});
  }

  // A port's capacity over fields the stage owns.
  inline PortCapacity port_capacity(const FieldCapacity* fields, std::size_t field_count) noexcept {
    return {true, fields, field_count};
  }

  // Leading [T, C] extents of a connected carrier input, from its positions.
  inline Status carrier_extent(const CapacityQuery& query,
                               std::size_t port,
                               std::int64_t& transmissions,
                               std::int64_t& carriers) noexcept {
    const PortCapacity* carrier = query.input(port);
    const TensorSpec* positions =
        carrier ? carrier->field(offsetof(CarrierBatch, arrays.entry_pos)) : nullptr;
    if (!positions || positions->rank != 3)
      return invalid("carrier input has no [T, C, 3] positions");
    transmissions = positions->shape[0];
    carriers = positions->shape[1];
    return success();
  }

  // The seven CUDA fields of a per-TX scalar point CarrierBatch, in contract
  // order, for `transmissions` sources and `carriers` points: one anchor,
  // [T, C] positions, velocities and one amplitude each, and [C] labels.
  inline constexpr std::size_t kPointCarrierFieldCount = 7;

  inline std::array<FieldCapacity, kPointCarrierFieldCount> point_carrier_fields(
      std::int64_t transmissions,
      std::int64_t carriers) noexcept {
    const Device cuda = Device::cuda;
    return {
        {{offsetof(CarrierBatch, arrays.anchor), tensor_spec(DType::f64, cuda, {3})},
         {offsetof(CarrierBatch, arrays.entry_pos),
          tensor_spec(DType::f64, cuda, {transmissions, carriers, 3})},
         {offsetof(CarrierBatch, arrays.velocity),
          tensor_spec(DType::f32, cuda, {transmissions, carriers, 3})},
         {offsetof(CarrierBatch, arrays.amplitude),
          tensor_spec(DType::c64, cuda, {transmissions, carriers, 1})},
         {offsetof(CarrierBatch, arrays.instance_id), tensor_spec(DType::i64, cuda, {carriers})},
         {offsetof(CarrierBatch, arrays.class_id), tensor_spec(DType::u16, cuda, {carriers})},
         {offsetof(CarrierBatch, arrays.bounce_order), tensor_spec(DType::u8, cuda, {carriers})}}};
  }

  // Output-axis scales and private allocations, declared during configure.
  class StagePlanning : public IStagePlanning {
   protected:
    std::array<AxisScale, 64> plan_axes_{};
    std::vector<AllocationScale> plan_allocations_;
    std::size_t plan_axis_count_ = 0, plan_allocation_count_ = 0;
    std::int32_t selected_windows_ = kMaximumWindows;
    // Source transmit rows of the largest planned block; at least the windows.
    std::int32_t selected_transmissions_ = kMaximumWindows;
    bool selected_shape_ = false;
    bool plan_model_contexts_ = false;

    // Scale one output axis by windows and transmissions. Unchecked: derived
    // stages call it a fixed number of times, within plan_axes_ capacity.
    void plan_axis(std::size_t port,
                   std::size_t tensor,
                   std::size_t axis,
                   std::int64_t windows,
                   std::int64_t transmissions = 0) noexcept {
      plan_axes_[plan_axis_count_++] = {port, tensor, axis, 0, windows, transmissions};
    }

    // Declare a private allocation of fixed bytes plus per_tx bytes per
    // source transmission. Nothing is allocated here; may throw bad_alloc.
    void plan_private(Device device, std::size_t fixed, std::size_t per_tx) {
      plan_allocations_.push_back({device, fixed, 0, per_tx});
      ++plan_allocation_count_;
    }

    // The same for storage with per_window bytes per receive window. A block
    // that hears earlier transmissions has more transmit rows than windows,
    // so the two must not be interchanged.
    void plan_private_windows(Device device, std::size_t fixed, std::size_t per_window) {
      plan_allocations_.push_back({device, fixed, per_window, 0});
      ++plan_allocation_count_;
    }

   public:
    Status discover(const RunContext&) noexcept override { return success(); }

    // The descriptor arrays stay owned by this stage.
    Status planning_info(PlanningStageInfo& out) const noexcept override {
      PlanningStageInfo value{};
      value.axes = plan_axes_.data();
      value.axis_count = plan_axis_count_;
      value.private_allocations = plan_allocations_.data();
      value.private_count = plan_allocation_count_;
      value.maximum_windows = kMaximumWindows;
      value.partitions = true;
      value.model_contexts = plan_model_contexts_;
      out = value;
      return success();
    }

    // Accept one shape. Its transmit rows exceed its windows when the blocks
    // hear earlier transmissions (the timeline's look-back).
    Status select_shape(PlanShape shape) noexcept override {
      if (selected_shape_ || shape.windows < 1 ||
          std::cmp_greater(shape.windows, kMaximumWindows) || shape.transmissions < shape.windows)
        return unsupported(
            "point planning requires a bounded shape with a transmit row for "
            "every window");
      selected_windows_ = shape.windows;
      selected_transmissions_ = shape.transmissions;
      selected_shape_ = true;
      return success();
    }
  };

  // Use the runtime's per-model context (workspace and stream). When a stage
  // runs without runtime model state (not_supported), fall back to block.exec,
  // but only for a model that needs no scratch or persistent bytes.
  inline Status point_model_context(const BlockContext& block,
                                    const IModel& model,
                                    ExecCtx& out) noexcept {
    const Status status = model_call_context(block, model, out);
    if (is_ok(status)) return status;

    const WorkspaceRequirements needs =
        model.workspace_requirements(block.header ? block.header->window_count : 0);
    if (status.code != StatusCode::not_supported || needs.minimum_bytes || needs.preferred_bytes ||
        needs.persistent_bytes)
      return status;
    out = block.exec;
    return success();
  }
}  // namespace curf::scene::detail
