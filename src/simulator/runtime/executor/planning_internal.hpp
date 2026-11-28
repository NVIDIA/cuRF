// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Private memory-planning records and overflow-checked byte arithmetic.
 *
 * PlanningData lives in the executor State when preparation uses a memory
 * plan. The planning_* phase functions are called by prepare_impl().
 */
#pragma once

#include <array>
#include <curf/simulator/runtime/executor.hpp>
#include <limits>
#include <vector>

namespace curf::executor_detail {
  struct State;
  struct Node;
  struct NodeRuntime;
  struct OwnedModel;

  // The last GPU use of one model storage domain, and whether a call holds it.
  struct ModelUseTail {
    Event event;
    bool recorded = false;
    bool reserved = false;
  };

  struct PlannedModel {
    OwnedModel* definition = nullptr;
    std::vector<WorkspaceRequirements> requirements;  // Indexed by windows per block.
    Tensor persistent;
    std::vector<Tensor> scratch;  // One per slot, or one when shared_serialized.
    std::vector<ModelUseTail> scratch_uses;
    ModelUseTail persistent_use;
    WorkspaceRequirements selected{};
    std::size_t chosen_bytes = 0;
    // A model that also implements IStagePlanning: its private allocations,
    // re-read after its discover() and charged at the selected shape.
    IStagePlanning* participant = nullptr;
    std::vector<AllocationScale> private_allocations;
  };

  struct PlannedStage {
    Node* definition = nullptr;
    IStagePlanning* participant = nullptr;
    PlanningStageInfo cold{};  // Declarations read before discovery.
    std::vector<std::uint32_t> discovery_models;
    std::vector<AxisScale> axes;
    std::vector<AllocationScale> private_allocations;
    std::vector<std::vector<TensorSpec>> maximum_outputs;
    std::size_t chosen_workspace = 0;
    const char* budget_message = nullptr;  // Post-discovery; borrowed from the stage.
    bool discovery_attempted = false;
  };

  struct PlanningData {
    PlanningOptions options;
    PlanReport report{};
    std::vector<PlanContribution> contributions;  // Stages first, then models.
    std::vector<PlannedStage> stages;
    std::vector<PlannedModel> models;
    std::vector<TimelineUnit> units;
    std::size_t free_device_bytes = 0;
    std::int32_t maximum_windows = 0;
    std::int64_t collection_windows = 0;
    std::size_t total_host_limit = 0, shared_limit = 0;
    // The authored execution.device_budget_bytes, before the planner's
    // allowance replaced it; a device refusal names the cap that bound.
    std::size_t authored_device_budget = 0;
    std::size_t resident_device = 0, resident_pinned = 0, resident_host = 0;
    std::size_t control_heap_reservation = 0;
    // The first stage with a budget_message whose own device share alone
    // exceeded the device budget in the last evaluated candidate, if any, and
    // that share.
    std::size_t alone_over_budget = kNoPlanParticipant, alone_share = 0;
    // The returned budget failure: the stage's text copied here with the
    // planner's numbers, so the Status never borrows stage memory.
    char budget_failure[512] = {};
    bool integrated_memory = false;
  };

  // The node whose stage is executing on this thread, for model_call_context().
  extern thread_local NodeRuntime* active_model_call;

  struct ModelCallScope {
    NodeRuntime* previous;
    explicit ModelCallScope(NodeRuntime& node) noexcept : previous(active_model_call) {
      active_model_call = &node;
    }
    ~ModelCallScope() { active_model_call = previous; }
  };

  namespace planning {
    struct Bytes {
      std::size_t device = 0, pinned = 0, host = 0;
    };

    // Overflow-checked; false leaves `out` unchanged.
    inline bool add(std::size_t first, std::size_t second, std::size_t& out) noexcept {
      if (second > std::numeric_limits<std::size_t>::max() - first) return false;
      out = first + second;
      return true;
    }

    // Overflow-checked; false leaves `out` unchanged.
    inline bool multiply(std::size_t first, std::size_t second, std::size_t& out) noexcept {
      if (first && second > std::numeric_limits<std::size_t>::max() / first) return false;
      out = first * second;
      return true;
    }

    // Round up to the pools' 256-byte allocation granularity.
    inline Status rounded(std::size_t bytes, std::size_t& out) noexcept {
      constexpr auto maximum = static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max());
      if (bytes > maximum || bytes > std::numeric_limits<std::size_t>::max() - 255)
        return invalid("planned allocation byte count overflows");
      out = bytes ? (bytes + 255) & ~std::size_t{255} : 0;
      if (out > maximum) return invalid("planned rounded allocation overflows");
      return success();
    }

    // Add the rounded allocation to the total of its memory category.
    inline Status charge(Bytes& out, Device device, std::size_t bytes) noexcept {
      std::size_t capacity = 0;
      Status status = rounded(bytes, capacity);
      if (!is_ok(status)) return status;
      std::size_t* target = device == Device::cuda          ? &out.device
                            : device == Device::host_pinned ? &out.pinned
                            : device == Device::host        ? &out.host
                                                            : nullptr;
      if (!target) return invalid("unsupported planned memory category");
      if (!add(*target, capacity, *target)) return invalid("planned memory sum overflows");
      return success();
    }

    inline Status tensor_bytes(const TensorSpec& spec, std::size_t& bytes) noexcept {
      if (spec.rank > kMaxTensorRank) return invalid("planned tensor rank is invalid");
      TensorLayout layout;
      const Status status =
          dense_layout(spec.dtype, std::span<const std::int64_t>(spec.shape, spec.rank), layout);
      if (!is_ok(status)) return status;
      bytes = layout.bytes;
      return success();
    }

    // out = fixed + per_window * windows + per_transmission * transmissions.
    inline Status affine(std::size_t fixed,
                         std::size_t per_window,
                         std::size_t per_transmission,
                         PlanShape shape,
                         std::size_t& out) noexcept {
      if (shape.windows <= 0 || shape.transmissions < 0)
        return invalid("planned block shape is invalid");
      std::size_t windows = 0, transmissions = 0, result = 0;
      if (!multiply(per_window, static_cast<std::size_t>(shape.windows), windows) ||
          !multiply(per_transmission,
                    static_cast<std::size_t>(shape.transmissions),
                    transmissions) ||
          !add(fixed, windows, result) || !add(result, transmissions, result))
        return invalid("planned capacity formula overflows");
      out = result;
      return success();
    }

    inline bool same_workspace(const WorkspaceRequirements& left,
                               const WorkspaceRequirements& right) noexcept {
      return left.minimum_bytes == right.minimum_bytes &&
             left.preferred_bytes == right.preferred_bytes &&
             left.persistent_bytes == right.persistent_bytes && left.policy == right.policy;
    }

    inline Status valid_workspace(const WorkspaceRequirements& value) noexcept {
      if (value.minimum_bytes > value.preferred_bytes ||
          value.policy > ScratchPolicy::shared_serialized)
        return invalid("invalid planned workspace requirements");
      std::size_t ignored = 0;
      Status status = rounded(value.preferred_bytes, ignored);
      if (is_ok(status)) status = rounded(value.persistent_bytes, ignored);
      return status;
    }

    inline bool nonzero(const WorkspaceRequirements& value) noexcept {
      return value.minimum_bytes || value.preferred_bytes || value.persistent_bytes;
    }
  }  // namespace planning
}  // namespace curf::executor_detail

namespace curf::executor_detail {
  // Preparation phases, in call order (see OneSlotExecutor::prepare_impl()).
  Status planning_initialize(State&, const PlanningOptions&) noexcept;
  Status planning_allocate_persistent(State&) noexcept;
  Status planning_prepare_model(State&, std::size_t) noexcept;
  // True for a model that implements IStagePlanning: it is prepared after
  // shape selection, by planning_prepare_deferred, not with the other models.
  bool planning_defers_prepare(const State&, std::size_t) noexcept;
  Status planning_discover_and_select(State&) noexcept;
  // Source transmit rows of the block of windows [first, first + count): the
  // largest ITimeline::transmit_count of the bound timelines, or `count`
  // without one. `lookback` (optional) reports whether any timeline has one.
  Status planning_block_transmissions(const State&,
                                      std::int64_t first,
                                      std::int32_t count,
                                      std::int32_t& out,
                                      bool* lookback = nullptr) noexcept;
  Status planning_prepare_deferred(State&) noexcept;
  Status planning_allocate_scratch(State&) noexcept;
  Status planning_check_storage(State&) noexcept;
  Status planning_preflight_allocation(State&, Device, std::size_t) noexcept;
}  // namespace curf::executor_detail
