// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Declares the processing-stage lifecycle and its registration metadata.
 *
 * A stage declares typed ports, model slots, storage needs and reuse limits;
 * src/simulator/runtime/stage_io.hpp supplies the concrete per-call views. Copying a
 * TensorView or model pointer does not transfer ownership; the pipeline
 * retains the configured objects.
 */
#pragma once

#include <curf/simulation/interfaces.hpp>

namespace curf {
  struct Params;
  class ModelBindings;
  class BlockContext;
  class Inputs;
  class Outputs;

  /** Immutable port declaration; optional inputs may be absent at execution. */
  struct PortInfo {
    const char* name;
    ContractId contract;  ///< data contract of the blocks on this port
    bool optional;
    std::uint8_t reserved[7];  ///< zero; registration refuses nonzero bytes
  };

  /**
   * Required model interface version and capabilities for one named binding
   * slot. A configuration may leave an optional slot unbound; the stage then
   * sees null for that slot index in ModelBindings. A repeated slot binds an
   * ordered list of models, possibly empty; ModelBindings keeps that order.
   */
  struct ModelSlotInfo {
    const char* name;
    const char* interface_id;
    /// @{
    /** Lowest accepted version: a bound model has this major and at least this minor. */
    std::uint16_t interface_major, interface_minor;
    /// @}
    std::uint32_t required_capabilities;  ///< ModelInfo::capabilities bits a bound model must set
    bool optional = false;
    bool repeated = false;
  };

  /**
   * Optional interface of a model whose registration declares model slots
   * (ModelRegistration::models). The composer creates bound models first and
   * calls bind once, right after creating this model and before any capacity
   * query or prepare; unbound optional slots are absent, as for a stage. The
   * pipeline prepares bound models before this one. The model borrows them.
   */
  class CURF_CONTRACTS_EXPORT IModelBinder {
   public:
    virtual ~IModelBinder();
    /** Borrow the bound models; a failure aborts composition. */
    virtual Status bind(const ModelBindings& bindings) noexcept = 0;
  };

  /** Execution properties used for worker scheduling, graph capture and planning. */
  enum StageCapabilities : std::uint32_t {
    /**
     * Only prepared single-stream kernel/memset work: no allocation, host I/O,
     * extra streams, stateful accumulation or nonempty output owners. The
     * runtime refreshes CPU publications and captures current arguments once
     * per call; it validates publications and records fences outside capture.
     */
    kGraphCapturable = 1u << 0,
    kHostStage = 1u << 1,  ///< runs on the host worker once prepared input copies are ready
    kStatefulAcrossBlocks = 1u << 2  ///< carries collection state between block calls
  };

  /**
   * A stage's ports, model slots and per-call scratch/persistent storage. The
   * arrays are borrowed; the instance keeps them valid while registration and
   * configuration read them. Reuse is bounded by both this policy and the
   * runtime's completion rules.
   */
  struct StageInfo {
    const char* type_name;
    const PortInfo* inputs;
    std::int32_t input_count;
    const PortInfo* outputs;
    std::int32_t output_count;
    const ModelSlotInfo* models;
    std::int32_t model_count;
    std::uint32_t capabilities;  ///< StageCapabilities bits
    WorkspaceRequirements workspace;
    /**
     * immutable_model is invalid for stages. The conservative default also
     * covers plug-ins that do not opt into overlapping blocks.
     */
    ReusePolicy reuse = ReusePolicy::block_retired;
  };

  /**
   * Installed stage: configure bindings, prepare resources, execute blocks,
   * then finish after work drains. Methods return Status instead of throwing
   * across the plug-in boundary. An error is not a completion signal: a failed
   * call must not let queued GPU storage be reclaimed before its uses complete.
   */
  class CURF_CONTRACTS_EXPORT IStage {
   public:
    virtual ~IStage();
    /** Ports, slots, capabilities and storage; stable for the instance's lifetime. */
    virtual StageInfo info() const noexcept = 0;
    /** Validate parameters and borrow the configured models before prepare. */
    virtual Status configure(const Params& params, const ModelBindings& models) noexcept = 0;
    /** Prepare resources with the run's device, allocator and shared scene. */
    virtual Status prepare(const RunContext& run) noexcept = 0;
    /** Consume ready inputs on the block's call context and publish outputs. */
    virtual Status execute(BlockContext& ctx, const Inputs& inputs, Outputs& outputs) noexcept = 0;
    /**
     * Complete stage-level output and cleanup after all blocks. The executor
     * calls it once per attempted stage, in reverse stage order, also after a
     * run fault.
     */
    virtual Status finish(const RunContext& run) noexcept = 0;
  };
}  // namespace curf
