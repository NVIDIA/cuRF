// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Optional runtime planning declarations and authenticated model views.
 *
 * Stages describe how tensor axes/private allocations scale with receive
 * windows and source transmissions. The runtime combines those declarations
 * with model scratch/persistent requirements and memory budgets before execution.
 * Descriptors below are setup values or borrowed tables, not allocation owners.
 * IStagePlanning is an optional interface, separate from IStage, that a
 * model may also implement for its own allocations.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/simulator/runtime/plugin.hpp>
#include <curf/simulator/stage.hpp>
#include <limits>

namespace curf {
  /** Node or model index of a plan row or report field that names no participant. */
  inline constexpr std::size_t kNoPlanParticipant = std::numeric_limits<std::size_t>::max();

  /** Receive windows and source transmissions per block. */
  struct PlanShape {
    std::int32_t windows = 0, transmissions = 0;
  };

  /**
   * How one output tensor axis (port, tensor ordinal, axis) scales:
   * fixed + per_window * windows + per_transmission * transmissions.
   */
  struct AxisScale {
    std::size_t port = 0, tensor = 0, axis = 0;
    std::int64_t fixed = 0, per_window = 0, per_transmission = 0;
  };

  /** One distinct private pool allocation, charged with the real pool rounding. */
  struct AllocationScale {
    Device device = Device::cuda;  ///< memory kind, which selects the pool
    /// @{
    /** Bytes: fixed_bytes + per_window_bytes * windows + per_transmission_bytes * transmissions. */
    std::size_t fixed_bytes = 0, per_window_bytes = 0, per_transmission_bytes = 0;
    /// @}
  };

  /** Exact source tensor for one connected HostCopySpec, supplied by the caller. */
  struct HostCopyBinding {
    /// @{
    /**
     * Index into the stage's host copies, and the tensor ordinal in the connected
     * producer's output that the copy takes its dtype and scaled shape from.
     */
    std::size_t copy_index = 0, producer_tensor = 0;
    /// @}
  };

  /** Most receive windows one block may hold; every stage and plan limit is bounded by it. */
  inline constexpr std::int32_t kMaximumBlockWindows = 512;

  /**
   * Borrowed cold/post-discovery stage requirements, copied during runtime setup.
   * Non-host stages that bind any nonzero model scratch/persistent storage must
   * declare model_contexts, even if a particular call only reads a host profile.
   * kHostStage bindings may have persistent-only storage with zero scratch when
   * they read immutable HOST profiles only. They must not use that model's
   * device storage or launch model work; this does not prohibit independent
   * host-stage CUDA on stage-owned buffers. Runtime retains models through host
   * completion, without reserving/recording a model GPU-use domain for that read.
   * discovery_models always requires zero scratch AND persistent requirements;
   * the host-profile exception does not change discovery admission.
   */
  struct PlanningStageInfo {
    const AxisScale* axes = nullptr;  ///< output tensor axes that scale with the block shape
    std::size_t axis_count = 0;
    const AllocationScale* private_allocations = nullptr;
    std::size_t private_count = 0;
    std::int32_t maximum_windows =
        kMaximumBlockWindows;  ///< most windows per block the stage accepts, 1 to 512
    /// @{
    /**
     * partitions: the stage accepts any block size up to the plan's maximum; without
     * it every block holds exactly that maximum. model_contexts: the stage resolves
     * bound models' scratch and persistent storage through model_call_context.
     */
    bool partitions = false, model_contexts = false;
    /// @}
    const std::uint32_t* discovery_models = nullptr;  ///< Bound slot indices.
    std::size_t discovery_model_count = 0;
    /// @{
    /** Caps on the plan's device, pinned and host budgets; 0 sets none. */
    std::size_t device_ceiling = 0, pinned_ceiling = 0, host_ceiling = 0;
    /// @}
    /**
     * Optional text that replaces the planner's generic failure when no
     * candidate fits and this stage's own device share alone exceeds the
     * device budget; it names what the stage needs (for example a CPI length
     * and its bytes). Borrowed until planning ends; the planner copies it and
     * adds its own share and budget.
     */
    const char* budget_message = nullptr;
  };

  /**
   * Interface a stage implements alongside IStage to take part in a memory
   * plan (execution.memory_plan). A planned run requires it of every stage
   * and refuses a stage without it with not_supported; a run without a plan
   * never calls it.
   * planning_info is a pure cold and post-discovery query. Ceilings, maximum,
   * partition/context flags and discovery-model identities must stay fixed.
   * Descriptor storage is borrowed during setup and copied by the runtime.
   *
   * A registry-created model may implement it too, for memory it allocates
   * itself. Its planning_info may set only private_allocations and
   * maximum_windows; axes, partitions, model_contexts, discovery models and
   * ceilings are refused at planning. Planning models discover first, in
   * model order (a model's bound models before it), before the stages
   * discover; their re-read rows are charged once at the selected shape, and
   * select_shape receives that shape. Such a model is prepared after
   * select_shape, when every other model and the stage discovery are done:
   * no other model may bind it, and its prepare may not take pool storage.
   * Without a memory plan none of the planning calls happen and the model is
   * prepared with the others.
   */
  class CURF_RUNTIME_EXPORT IStagePlanning {
   public:
    virtual ~IStagePlanning();
    /**
     * Allocate the participant's resident storage (setup tensors through
     * prepare_tensor) before the plan is chosen; the planner charges the pool
     * growth to this participant. Freeing another resident allocation here is
     * refused with invalid_argument.
     */
    virtual Status discover(const RunContext& run) noexcept = 0;
    /** Describe how this participant's storage scales; read again after discovery. */
    virtual Status planning_info(PlanningStageInfo& out) const noexcept = 0;
    /** Once after selection; record checked bounds without allocation/enqueue. */
    virtual Status select_shape(PlanShape shape) noexcept = 0;
  };

  /** Inputs to the automatic memory plan (execution.memory_plan). */
  struct PlanningOptions {
    std::int32_t pulses_per_block = 0;  ///< 0 selects automatically.
    std::size_t blocks_in_flight = 0;   ///< 0 tries 3, then 2, then 1.
    /// @{
    /** 0 is automatic; a positive depth is a checked explicit override. */
    std::size_t completed_queue_depth = 0, host_queue_depth = 0;
    /// @}
    /**
     * A timeline-free participant must supply its natural unit explicitly.
     * When a timeline is bound, a positive value must agree with that timeline.
     */
    std::int32_t natural_unit_windows = 0;
    /// @{
    /** Actual contiguous physical window span; zero count uses timeline total. */
    std::int64_t first_window = 0, window_count = 0;
    /// @}
    std::int64_t first_block_index = 0;  ///< block_index of the first planned block
    std::size_t maximum_blocks = 65536;  ///< most blocks in the selected partition
    /// @{
    /** Most windows per block (1 to 512), and the smallest block the automatic choice prefers. */
    std::int32_t maximum_windows = kMaximumBlockWindows, efficiency_windows = 1;
    /// @}
    /// @{
    /**
     * A positive latency_budget_ns lowers maximum_windows to latency_budget_ns /
     * maximum_window_interval_ns, the longest time between windows (then required).
     */
    std::int64_t latency_budget_ns = 0, maximum_window_interval_ns = 0;
    /// @}
    /// @{
    /**
     * Explicit device and total host budgets, 0 for automatic; the executor pool
     * budgets still apply independently.
     */
    std::size_t memory_budget_bytes = 0, host_memory_budget_bytes = 0;
    /// @}
    /// @{
    /** Memory other users hold, subtracted from the matching budget above when it is nonzero. */
    std::size_t external_device_live_bytes = 0, external_host_live_bytes = 0;
    /// @}
    /// @{
    /** Memory kept free, subtracted from the device allowance and the total host budget. */
    std::size_t external_device_headroom_bytes = 0, external_host_headroom_bytes = 0;
    /// @}
    /** Host memory reserved on a device that shares memory with the host; used only then. */
    std::size_t shared_dram_host_reservation_bytes = 0;
  };

  /**
   * Bytes one stage (node) or model charges to the selected plan: resident
   * discovery storage, private allocations at the selected shape, per-slot
   * storage and model scratch/persistent storage.
   */
  struct PlanContribution {
    /// @{
    /** The stage index or the model index of this row; the other is kNoPlanParticipant. */
    std::size_t node = kNoPlanParticipant, model = kNoPlanParticipant;
    /// @}
    /// @{
    /** Storage allocated during discovery, per pool. */
    std::size_t resident_device = 0, resident_pinned = 0, resident_host = 0;
    /// @}
    /// @{
    /** Private allocations at the selected shape, per pool. */
    std::size_t selected_private_device = 0, selected_private_pinned = 0, selected_private_host = 0;
    /// @}
    /// @{
    /** Storage per block slot, per pool; charged once for each slot. */
    std::size_t slot_device = 0, slot_pinned = 0, slot_host = 0;
    /// @}
    /// @{
    /**
     * Workspace: the declared minimum and the chosen scratch, the persistent bytes,
     * and the scratch copies charged (1 when shared_serialized, else one per slot).
     */
    std::size_t scratch_min = 0, scratch_chosen = 0, persistent = 0, scratch_leases = 0;
    /// @}
    ScratchPolicy policy = ScratchPolicy::shared_serialized;  ///< the workspace's scratch policy
  };

  /** The budget a failed plan exceeds; none for a plan that fits. */
  enum class PlanResource : std::uint8_t { none, device, pinned, host, total_host, shared_memory };

  /**
   * The selected plan: block shape, slot count, queue depths, budgets and
   * requirements per memory category. After a failed plan, failure_resource
   * names the exceeded budget and shortfall the missing bytes.
   */
  struct PlanReport {
    PlanShape shape{};
    std::size_t slots = 0;  ///< blocks in flight
    /// @{
    /** Completed and host queue depths, and the host queue's byte cap. */
    std::size_t completed_queue_depth = 0, host_queue_depth = 0, host_queue_bytes = 0;
    /// @}
    /// @{
    /** Budget per pool, and the budget of pinned plus host memory together. */
    std::size_t device_budget = 0, pinned_budget = 0, host_budget = 0, total_host_budget = 0;
    /// @}
    /// @{
    /** Bytes the plan needs per pool; total_host_required adds the runtime's control heap. */
    std::size_t device_required = 0, pinned_required = 0, host_required = 0,
                total_host_required = 0;
    /// @}
    /// @{
    /** Actual globally budgeted pool reservations after successful preparation. */
    std::size_t device_reserved = 0, pinned_reserved = 0, host_reserved = 0;
    /// @}
    /// @{
    /**
     * total_host_required + device_required, checked only with integrated_memory;
     * and the bytes a failed plan lacks, 0 on success.
     */
    std::size_t shared_memory_required = 0, shortfall = 0;
    /// @}
    /// @{
    /**
     * The participant with the largest share of the failed resource, or of the total;
     * the other field, or both when the runtime's control heap is larger, is
     * kNoPlanParticipant.
     */
    std::size_t largest_node = kNoPlanParticipant, largest_model = kNoPlanParticipant;
    /// @}
    PlanResource failure_resource = PlanResource::none;
    /// @{
    /**
     * Whether the selected block has fewer windows than efficiency_windows, and
     * whether the device shares memory with the host.
     */
    bool below_efficiency_floor = false, integrated_memory = false;
    /// @}
  };

  /**
   * Resolve a bound model only from the actual active runtime execute context.
   * Failure preserves output. Returned scratch is borrowed for this call on
   * its declared stream; it cannot escape or be used on additional streams.
   * Lookup authenticates binding/context and selects planned scratch; it does
   * not create an allocation, retain a new model reference or change the RNG key.
   * Host profile-only bindings remain subject to PlanningStageInfo's restriction
   * against device-model work even if a descriptor is otherwise obtainable.
   * Outside an active runtime stage call, or without a plan for a model that
   * needs workspace, it returns not_supported; a model not bound to the active
   * stage or a context that differs returns invalid_argument.
   */
  CURF_RUNTIME_EXPORT Status model_call_context(const BlockContext& context,
                                                const IModel& model,
                                                ExecCtx& output) noexcept;

  /**
   * Borrow this exact model's planned device persistent store only during its
   * authenticated prepare callback. Runtime owns it until all model/consumer
   * uses, including host completion, finish. A view alone acquires no lease.
   * Zero required bytes return an empty view; failure preserves output.
   * Outside this model's own planned prepare (including any run without
   * execution.memory_plan) it returns not_supported; a RunContext that
   * differs from the run's returns invalid_argument.
   */
  CURF_RUNTIME_EXPORT Status prepare_model_persistent(const RunContext& run,
                                                      const IModel& model,
                                                      TensorView& output) noexcept;
}  // namespace curf
