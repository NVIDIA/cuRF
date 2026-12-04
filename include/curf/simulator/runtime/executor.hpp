// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Declares the pipeline graph, its executors and the carrier sink.
 *
 * A Pipeline is a sealed graph of created stages with declared output
 * capacities. OneSlotExecutor runs it one block at a time; QueuedExecutor
 * overlaps several blocks and queues completed ones. CarrierSink collects
 * carrier batches that stages emit. An executor call that finds another
 * executor operation active returns work_limit (or back pressure with
 * Pressure::progress) instead of waiting for it.
 */
#pragma once

#include <curf/core/stream_pool.hpp>
#include <curf/core/tensor.hpp>
#include <curf/simulator/runtime/planning.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <memory>
#include <span>

namespace curf {
  /**
   * Allocate a setup tensor from the actual executor's globally budgeted pool
   * for `device`, ordered on the stage's existing primary stream. Valid only
   * inside prepare (or planning discovery) with the RunContext the executor
   * passed. The tensor retains its pool and every predeclared stream owner.
   * Refusals: a foreign allocator or an unsupported memory category returns
   * not_supported; a sealed (post-setup) allocator returns work_limit; a stream
   * or device mismatch returns invalid_argument. A planned run also refuses an
   * allocation that would exceed the plan. Failure leaves `output` unchanged.
   */
  CURF_RUNTIME_EXPORT Status prepare_tensor(const RunContext& run,
                                            DType dtype,
                                            Device device,
                                            std::span<const std::int64_t> shape,
                                            Tensor& output) noexcept;
  /**
   * Copy the stage's primary setup stream into `output`, under the same rules
   * and refusals as prepare_tensor. The stream stays owned by the executor.
   */
  CURF_RUNTIME_EXPORT Status prepare_stream(const RunContext& run, Stream& output) noexcept;

  /**
   * Read the actual configured pool and its current tensor-storage accounting
   * for `device`. This excludes factory and configuration C++ heaps. Setup
   * only, with the same refusals as prepare_tensor; failure preserves output.
   */
  CURF_RUNTIME_EXPORT Status prepare_pool_stats(const RunContext& run,
                                                Device device,
                                                PoolStats& output) noexcept;

  /** Maximum dtype, device and shape of one tensor. */
  struct TensorSpec {
    DType dtype = DType::f32;
    Device device = Device::cuda;
    std::uint8_t rank = 0;
    std::int64_t shape[kMaxTensorRank]{};
  };

  /** Capacity of one output port: its POD size and the tensors the executor preallocates. */
  struct OutputCapacity {
    std::size_t view_bytes = 0;
    const TensorSpec* tensors = nullptr;
    std::size_t tensor_count = 0;
  };

  /** Capacity of one externally bound input port (Pipeline::expose_input). */
  struct InputCapacity {
    std::size_t view_bytes = 0;
    const TensorSpec* tensors = nullptr;
    std::size_t tensor_count = 0;
    /**
     * Named TensorView positions in the outer known POD, one per TensorSpec.
     * All present nested views require their own exact offset. Rank-0 absent
     * optional fields need no entry. Indirect/unknown structures are not mapped.
     */
    const std::size_t* tensor_view_offsets = nullptr;
  };

  /** One CUDA input field that a kHostStage reads from a pinned host copy. */
  struct HostCopySpec {
    std::size_t input_port;
    std::size_t tensor_view_offset;  ///< byte offset of the TensorView in the input's POD
    TensorSpec target;               ///< host_pinned, with exactly the source dtype and shape.
  };

  /** Binds one stage model slot. Every required slot needs one; optional slots may have none. */
  struct ModelAttachment {
    std::uint32_t slot;   ///< index into the stage's ModelSlotInfo array
    ModelObject* handle;  ///< created model whose ownership moves to the Pipeline, or null
    IModel* shared_model = nullptr;  ///< Alternative: exact identity already owned by Pipeline.
  };

  /**
   * One stage to add to a Pipeline: its object handle, borrowed parameters,
   * model attachments, stream index, output capacities and host copies. The
   * arrays are borrowed for the add call only.
   */
  struct NodeDefinition {
    StageObject* stage;
    const Params* params;  ///< Immutable borrowed configuration until prepare returns.
    const ModelAttachment* models = nullptr;
    std::size_t model_count = 0;
    std::size_t stream_index = 0;  ///< executor stream that runs the stage; < stream_capacity
    const OutputCapacity* outputs = nullptr;
    std::size_t output_count = 0;
    const HostCopySpec* host_copies = nullptr;
    std::size_t host_copy_count = 0;
  };

  /** Size limits a Pipeline enforces during setup. */
  struct PipelineLimits {
    std::size_t maximum_nodes = 256;
    std::size_t maximum_edges = 4096;
    std::size_t maximum_tensors_per_port = 64;
    std::size_t maximum_view_bytes = 1048576;
  };

  /**
   * A graph of created stages and models. Build it with add_model, add,
   * connect and expose_input, then seal it and pass it to one executor's
   * prepare; a pipeline is prepared at most once. Setup calls need external
   * serialization. Graph changes after seal return invalid_argument, and an
   * allocation failure in the constructor makes every setup call fail.
   */
  class CURF_RUNTIME_EXPORT Pipeline {
   public:
    /** Creates an empty pipeline bounded by `limits`. */
    explicit Pipeline(const PipelineLimits& limits = {}) noexcept;
    ~Pipeline();
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;
    /**
     * Select the truth policy; the default is true. Set it before the first
     * add or add_model; afterwards it returns invalid_argument. False disables
     * derived TruthRecord ports, not physical scene geometry.
     */
    Status set_truth_enabled(bool enabled) noexcept;
    /**
     * Take a model that stages then bind with ModelAttachment::shared_model,
     * or that only other models bind. Models are prepared in the order they
     * are added, before models a stage attachment transfers. Success empties
     * the handle; failure leaves it untouched. An empty handle, a model the
     * pipeline already owns or invalid model metadata returns
     * invalid_argument; a refused truth policy returns the model's status.
     */
    Status add_model(ModelObject& model) noexcept;
    /**
     * Add one stage and return its index in `node_index`. Success transfers
     * the object handles and copies the capacity descriptions. Failure
     * preserves every handle, but may apply the idempotent setup truth policy.
     * Built-ins use an explicit factory destroy callback. Invalid metadata,
     * attachments that do not satisfy the stage's slots, an unbound required
     * slot or invalid capacities return invalid_argument; the node and
     * host-copy limits return work_limit.
     */
    Status add(const NodeDefinition& definition, std::size_t& node_index) noexcept;
    /**
     * Connect a producer output to a consumer input with the same contract.
     * When truth is disabled, an edge from a TruthRecord output is skipped if
     * the input is optional and refused otherwise. A bad index, a contract
     * mismatch or an input that is already connected or externally bound
     * returns invalid_argument; the edge limit returns work_limit.
     */
    Status connect(std::size_t producer,
                   std::size_t output,
                   std::size_t consumer,
                   std::size_t input) noexcept;
    /**
     * Setup only. Copy the capacity and reserve an unconnected input port for
     * InputBinding at submit. Only QueuedExecutor accepts a pipeline with
     * exposed inputs.
     */
    Status expose_input(std::size_t node, std::size_t port, const InputCapacity& capacity) noexcept;
    /**
     * Setup before seal. Copy exact producer-tensor bindings for planned host
     * targets, one per host copy of the node; each source is the actual
     * connected edge/output, not a shape match. seal checks the sources.
     */
    Status plan_host_copies(std::size_t node,
                            const HostCopyBinding* bindings,
                            std::size_t count) noexcept;
    /**
     * Check planned host-copy sources and required inputs, then fix the
     * topological order. A missing required input or a cycle returns
     * invalid_argument. Sealing again succeeds without change. The sealed
     * pipeline is immutable and single-use once preparation starts.
     */
    Status seal() noexcept;
    /**
     * Sealed and never prepared: run every stage's configure in node order and
     * check the metadata configure must keep, on the host only (no executor
     * state, no device). The pipeline cannot be prepared afterwards. On a
     * refusal `node` is the index of the stage that refused.
     */
    Status check_configuration(std::size_t& node) noexcept;
    /** Whether seal has succeeded. */
    bool sealed() const noexcept;
    /** Number of stages added. */
    std::size_t size() const noexcept;

   private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
    friend class OneSlotExecutor;
    friend class QueuedExecutor;
  };

  /** Outcome of a step, submit or poll. */
  enum class StepState : std::uint8_t { accepted, in_flight, completed, back_pressure, failed };

  /** Which resource caused back pressure. */
  enum class Pressure : std::uint8_t {
    none,
    block_slot,
    retained_output,
    host_worker,
    host_queue,
    host_bytes,
    completed_queue,
    reuse_domain,
    stateful,
    pacing,
    progress
  };

  /**
   * Result of step, submit or poll. The default value is the result of a call
   * on an unprepared or closed executor: failed with invalid_argument.
   */
  struct StepResult {
    StepState state = StepState::failed;
    Pressure pressure = Pressure::none;  ///< the resource that caused back pressure
    std::int64_t block_index = -1;       ///< the block the result is about; -1 for none
    Status status{StatusCode::invalid_argument, "executor is not prepared"};
  };

  /**
   * Resources for one executor. device must equal the RunContext's device;
   * stream_capacity is 1..256, and stream_capacity + external_stream_count is
   * at most 256. external_streams are the consumer streams OutputLease accepts.
   */
  struct ExecutorOptions {
    std::int32_t device = 0;
    std::size_t stream_capacity = 1;
    /// @{
    /** Caps on the device, pinned and host memory pools (PoolOptions::budget_bytes). */
    std::size_t device_budget_bytes = 0;
    std::size_t pinned_budget_bytes = 0;
    std::size_t host_budget_bytes = 0;
    /// @}
    const Stream* external_streams = nullptr;
    std::size_t external_stream_count = 0;
    WorkLimits limits{0, 0, 0};  ///< passed to every call as ExecCtx::limits
    RngKey rng{};                ///< the run key, passed to every call as ExecCtx::rng
  };

  /** One external input message for an exposed input port (QueuedExecutor::submit). */
  struct InputBinding {
    std::size_t node, port;
    /**
     * The POD and ALL nested host descriptors/metadata read by validation must
     * be CPU-readable and complete throughout submit. owner covers every nested
     * store. CUDA payloads are ordered separately by that owner's ready/use
     * callbacks on each real consumer stream. No CPU-readiness wait is implied.
     */
    MessageView message;
  };

  /**
   * QueuedExecutor resources and queue depths. blocks_in_flight is 1..64,
   * completed_queue_depth is 1..blocks_in_flight, host_queue_depth is 1..64,
   * host_queue_bytes and maximum_windows_per_block are positive.
   */
  struct QueuedExecutorOptions {
    ExecutorOptions resources{};
    std::size_t blocks_in_flight = 2, completed_queue_depth = 2, host_queue_depth = 2;
    std::size_t host_queue_bytes = 0;  ///< Host-queue byte cap, including PODs and pinned targets.
    std::int32_t maximum_windows_per_block =
        kMaximumBlockWindows;  ///< most windows a submitted block may hold
  };

  /**
   * CUDA graph capture. Only kGraphCapturable single-stream stages are
   * captured. When enabled, maximum_cached_graphs is 1..256 and
   * maximum_nodes_per_graph 1..16384; a pipeline without a capturable stage,
   * or with a capturable host or stateful stage, returns not_supported.
   */
  struct GraphOptions {
    bool enabled = false;
    std::size_t maximum_cached_graphs = 16;  ///< Global across every slot and stage.
    std::size_t maximum_nodes_per_graph = 4096;
  };

  /** Graph-capture counters; they count actual CUDA attempts and successes. */
  struct GraphStats {
    /// @{
    /**
     * warm_calls counts the uncaptured first call of each capturable stage;
     * evictions counts cached graphs destroyed to make room; cached_graphs and
     * cached_nodes are the graphs and graph nodes cached now.
     */
    std::uint64_t warm_calls = 0, capture_attempts = 0, captures = 0;
    std::uint64_t instantiations = 0, update_attempts = 0, updates = 0;
    std::uint64_t launches = 0, evictions = 0;
    std::size_t cached_graphs = 0, cached_nodes = 0;
    /// @}
  };

  namespace executor_detail {
    struct State;
    struct CarrierState;
  }  // namespace executor_detail

  /**
   * Move-only reference to one published output of one block. While live it
   * keeps the block's slot from reuse and keeps the executor's storage alive,
   * even after the executor is drained or destroyed; reset or destruction
   * releases it. Only consumer streams declared at prepare
   * (ExecutorOptions::external_streams) may wait on or use the output.
   */
  class CURF_RUNTIME_EXPORT OutputLease {
   public:
    OutputLease() noexcept = default;
    ~OutputLease();
    /// @{
    /** Moves the output reference; `other` becomes empty. Assignment releases the current one
     * first. */
    OutputLease(OutputLease&& other) noexcept;
    OutputLease& operator=(OutputLease&& other) noexcept;
    /// @}
    OutputLease(const OutputLease&) = delete;
    OutputLease& operator=(const OutputLease&) = delete;
    /** Whether this lease holds an output. */
    bool valid() const noexcept;
    /** The published message; empty for an invalid lease. */
    MessageView view() const noexcept;
    /**
     * Make `stream` wait for the output's producer and its retained owner. An
     * invalid lease, an invalid stream or a stream on another device returns
     * invalid_argument, as does a stream not declared at prepare; a busy
     * executor returns work_limit. This does not block the host.
     */
    Status wait_ready(const Stream& stream) const noexcept;
    /**
     * Record that `stream` uses the output, so the slot is not reused before
     * that work completes. Register before enqueue, or after enqueue while
     * this lease remains live. Keep the lease live through both enqueue and
     * successful registration. Only streams declared during preparation are
     * accepted. The caller retains borrowed raw handles until drain or slot
     * completion. A failed registration prevents reuse and is a run fault.
     * Rejected same-device streams require a failure-only device wait during
     * drain because work may already be queued.
     */
    Status record_use(const Stream& stream) noexcept;
    /** Release the output; a no-op for an invalid lease. */
    void reset() noexcept;

   private:
    std::shared_ptr<executor_detail::State> state_;
    std::size_t node_ = 0, port_ = 0;
    std::size_t slot_ = 0;
    std::uint64_t generation_ = 0;
    friend class OneSlotExecutor;
    friend class CompletedBlock;
  };

  /**
   * Move-only ownership of one completed slot generation, from
   * QueuedExecutor::take. While held, the slot is not reused. Its output()
   * remains valid after QueuedExecutor/Session close, including after facade
   * destruction.
   */
  class CURF_RUNTIME_EXPORT CompletedBlock {
   public:
    CompletedBlock() noexcept = default;
    ~CompletedBlock();
    /// @{
    /** Moves the slot reference; `other` becomes empty. Assignment releases the current one first.
     */
    CompletedBlock(CompletedBlock&& other) noexcept;
    CompletedBlock& operator=(CompletedBlock&& other) noexcept;
    /// @}
    CompletedBlock(const CompletedBlock&) = delete;
    CompletedBlock& operator=(const CompletedBlock&) = delete;
    /** Whether this handle holds a completed block. */
    bool valid() const noexcept;
    /** The block's header; empty for an invalid handle. */
    BlockHeader header() const noexcept;
    /** Admission order of the block; 0 for an invalid handle. */
    std::uint64_t sequence() const noexcept;
    /**
     * A stage may leave an output unpublished for a block; output() then
     * reports invalid_argument. False also for an empty handle or an invalid
     * node or port.
     */
    bool published(std::size_t node, std::size_t port) const noexcept;
    /**
     * Lease one published output into `output`, which must be empty. An empty
     * handle, a bad index or an unpublished output returns invalid_argument;
     * a busy executor returns work_limit.
     */
    Status output(std::size_t node, std::size_t port, OutputLease& output) const noexcept;
    /** Release the block; outputs leased from it stay valid. */
    void reset() noexcept;

   private:
    std::shared_ptr<executor_detail::State> state_;
    std::size_t slot_ = 0;
    std::uint64_t generation_ = 0;
    friend class QueuedExecutor;
  };

  /**
   * Runs a sealed Pipeline with several blocks in flight and a queue of
   * completed blocks. Blocks complete and are taken in admission order. Calls
   * need no external lock but do not block on each other: a concurrent call
   * returns work_limit or back pressure with Pressure::progress. Destruction
   * closes the executor; storage held by leases and completed blocks
   * outlives it.
   */
  class CURF_RUNTIME_EXPORT QueuedExecutor {
   public:
    QueuedExecutor() noexcept = default;
    ~QueuedExecutor();
    QueuedExecutor(const QueuedExecutor&) = delete;
    QueuedExecutor& operator=(const QueuedExecutor&) = delete;
    /**
     * Configure and prepare every stage and model of `pipeline` with these
     * resources. The pipeline must be sealed and never prepared, the executor
     * unprepared, and the options within their documented ranges; otherwise
     * invalid_argument. `scene` must retain run.scene and run.phases until the
     * last lease is released. Any failure shuts down the partial setup and
     * returns the first fault.
     */
    Status prepare(Pipeline& pipeline,
                   const RunContext& run,
                   const QueuedExecutorOptions& options,
                   const ContractOwner& scene_owner = {}) noexcept;
    /** As above, with CUDA graph capture options. */
    Status prepare(Pipeline& pipeline,
                   const RunContext& run,
                   const QueuedExecutorOptions& options,
                   const ContractOwner& scene,
                   const GraphOptions& graphs) noexcept;
    /**
     * As above, with an automatic memory plan that selects the block shape,
     * slot count and queue depths. On failure, `failure_report` (when
     * nonnull) receives the plan as far as it got.
     */
    Status prepare(Pipeline& pipeline,
                   const RunContext& run,
                   const QueuedExecutorOptions& options,
                   const ContractOwner& scene,
                   const GraphOptions& graphs,
                   const PlanningOptions& planning,
                   PlanReport* failure_report = nullptr) noexcept;
    /**
     * Copy the memory plan. An unprepared executor returns invalid_argument,
     * one prepared without a plan not_supported, a busy one work_limit.
     */
    Status plan_report(PlanReport& output) const noexcept;
    /**
     * Number of plan contribution rows (0 without a plan). Nonfallible
     * metadata counts require external serialization with mutation.
     */
    std::size_t plan_contribution_count() const noexcept;
    /** Copy one contribution row; a bad index or no plan returns invalid_argument. */
    Status plan_contribution(std::size_t index, PlanContribution& output) const noexcept;
    /**
     * Uses the run reservation; failure preserves out. No query after facade
     * destruction is promised. Counts distinguish actual CUDA successes/attempts.
     */
    Status graph_stats(GraphStats& out) const noexcept;
    /**
     * Admit one block with its external inputs and progress queued work.
     * Returns accepted, back_pressure (with the Pressure cause and
     * work_limit) when no slot or completion credit is free, or failed. After
     * stop, failed with StatusCode::stopped. A failure after acceptance
     * poisons the run; never retry it.
     */
    StepResult submit(const BlockHeader& header, std::span<const InputBinding> input = {}) noexcept;
    /** Progress queued work without admitting a block. */
    StepResult poll() noexcept;
    /**
     * Take the oldest unread completed block into `output`, which must be
     * empty (else invalid_argument). work_limit when no block is unread or the
     * oldest is still executing; a run fault returns that fault.
     */
    Status take(CompletedBlock& output) noexcept;
    /**
     * Session re-arm. quiescent sets `idle` when every admitted block has
     * been taken (so its work is complete) and no host job is queued; it
     * neither progresses nor retires work. It returns a latched run fault or
     * a busy executor as a failure.
     */
    Status quiescent(bool& idle) noexcept;
    /**
     * Session re-arm of a collection with another window count: whether the memory plan this
     * executor was prepared with runs a collection of `windows` windows from the plan's first
     * window, as blocks of the selected shape (PlanReport::shape) with a shorter last block.
     * Nothing is allocated or resized; the shape, slots, workspaces and allocations stay.
     * Changes no state. Refusals: no plan, a stage that cannot be repartitioned
     * (PlanningStageInfo::partitions false), more blocks than PlanningOptions::maximum_blocks,
     * a declared PlanningOptions::natural_unit_windows the count does not fit (with a timeline,
     * a count other than it; without one, a count that is no multiple of it),
     * or a model whose workspace for the last block differs in policy or persistent size from,
     * or needs more than, the selected one (not_supported); a non-quiescent executor (see
     * quiescent) or an unrepresentable window or block range (invalid_argument); a busy
     * executor (work_limit); a latched run fault (that fault).
     */
    Status check_collection_windows(std::int64_t windows) noexcept;
    /**
     * As check_collection_windows, then admit the blocks of that collection from now on: a
     * submitted block must be the next partition of the new window span, as for the planned
     * collection. Changes nothing on a refusal.
     */
    Status set_collection_windows(std::int64_t windows) noexcept;
    /**
     * Record a failed re-arm step (a drained device fault or an apply failure)
     * as the run fault. An ok status is ignored.
     */
    void latch_fault(Status fault) noexcept;
    /**
     * Declare that the run stops before its last block. Idempotent; later
     * submits fail with StatusCode::stopped, work already admitted completes,
     * and before any finish every IRunFaultObserver stage receives a stopped
     * status unless the run has a fault.
     */
    void stop() noexcept;
    /**
     * Close the executor, complete queued work and finish the stages. Returns
     * the run fault if any; work_limit while outputs or completed blocks are
     * retained (their release completes destruction) or when another call is
     * active (the close is then deferred to that call).
     */
    Status drain() noexcept;
    /** Device pool statistics; empty when unprepared. */
    PoolStats device_stats() const noexcept;
    /** Pinned host pool statistics; empty when unprepared. */
    PoolStats pinned_stats() const noexcept;

   private:
    std::shared_ptr<executor_detail::State> state_;
  };

  /**
   * Runs a sealed Pipeline one block at a time: step admits the next block
   * once the previous one completed and its outputs are released. It refuses
   * a pipeline with exposed inputs. Concurrency and destruction rules are as
   * for QueuedExecutor.
   */
  class CURF_RUNTIME_EXPORT OneSlotExecutor {
   public:
    OneSlotExecutor() noexcept = default;
    ~OneSlotExecutor();
    OneSlotExecutor(const OneSlotExecutor&) = delete;
    OneSlotExecutor& operator=(const OneSlotExecutor&) = delete;
    /** As QueuedExecutor::prepare, with one slot. */
    Status prepare(Pipeline& pipeline,
                   const RunContext& run,
                   const ExecutorOptions& options,
                   const ContractOwner& scene_owner = {}) noexcept;
    /** As above, with CUDA graph capture options. */
    Status prepare(Pipeline& pipeline,
                   const RunContext& run,
                   const ExecutorOptions& options,
                   const ContractOwner& scene,
                   const GraphOptions& graphs) noexcept;
    /**
     * As above, with an automatic memory plan. This facade always plans one
     * slot; a larger explicit PlanningOptions::blocks_in_flight fails.
     */
    Status prepare(Pipeline& pipeline,
                   const RunContext& run,
                   const ExecutorOptions& options,
                   const ContractOwner& scene,
                   const GraphOptions& graphs,
                   const PlanningOptions& planning,
                   PlanReport* failure_report = nullptr) noexcept;
    /** As QueuedExecutor::plan_report. */
    Status plan_report(PlanReport& output) const noexcept;
    /** As QueuedExecutor::plan_contribution_count. */
    std::size_t plan_contribution_count() const noexcept;
    /** As QueuedExecutor::plan_contribution. */
    Status plan_contribution(std::size_t index, PlanContribution& output) const noexcept;
    /** As QueuedExecutor::graph_stats. */
    Status graph_stats(GraphStats& out) const noexcept;
    /**
     * Retire the previous block if it has completed and admit `header`.
     * back_pressure while the previous block runs or its outputs are leased
     * (Pressure block_slot, host_worker or retained_output); failed with
     * StatusCode::stopped after stop, with invalid_argument for a header that
     * fails validation or has another run ID.
     */
    StepResult step(const BlockHeader& header) noexcept;
    /** Progress the active block without admitting another. */
    StepResult poll() noexcept;
    /**
     * Whether the current block published this output. False also while no
     * output() is available: no active block, an invalid node or port, a host
     * output still being written, or another operation in progress.
     */
    bool published(std::size_t node, std::size_t port) const noexcept;
    /**
     * Lease a published output of the current block into the empty `output`.
     * Retention prevents slot reuse. An unpublished output, a bad index or no
     * active block returns invalid_argument; a host output still being
     * written or a busy executor returns work_limit.
     */
    Status output(std::size_t node, std::size_t port, OutputLease& output) noexcept;
    /**
     * Close and wait for queued work. Retained outputs remain valid and defer
     * final object destruction; in that case report work_limit. A prior fault
     * takes precedence. The final output release completes safe destruction.
     */
    Status drain() noexcept;
    /** As QueuedExecutor::stop; later steps fail with StatusCode::stopped. */
    void stop() noexcept;
    /** Device pool statistics; empty when unprepared. */
    PoolStats device_stats() const noexcept;
    /** Pinned host pool statistics; empty when unprepared. */
    PoolStats pinned_stats() const noexcept;

   private:
    std::shared_ptr<executor_detail::State> state_;
    Status prepare_impl(Pipeline& pipeline,
                        const RunContext& run,
                        const QueuedExecutorOptions& requested,
                        const ContractOwner& scene,
                        bool overlap,
                        const GraphOptions& graphs,
                        const PlanningOptions* planning = nullptr,
                        PlanReport* failure_report = nullptr) noexcept;
    friend class QueuedExecutor;
  };

  /** One preallocated carrier batch: its maximum shape and geometry dtype. */
  struct CarrierCapacity {
    CarrierBatchHeader header;          ///< Immutable shape/layout; block_index/sub_batch can vary.
    DType geometry_dtype = DType::f32;  ///< f32 or f64: positions, exit positions, velocities
  };

  /** CarrierSink device, pool budget and the consumer streams allowed to read batches. */
  struct CarrierSinkOptions {
    std::int32_t device = 0;
    std::size_t device_budget_bytes = 0;
    const Stream* external_streams = nullptr;
    std::size_t external_stream_count = 0;
  };

  /**
   * Move-only reference to one submitted carrier batch, from CarrierSink::take.
   * The batch is not reused while the lease is live.
   */
  class CURF_RUNTIME_EXPORT CarrierLease {
   public:
    CarrierLease() noexcept = default;
    ~CarrierLease();
    /// @{
    /** Moves the batch reference; `other` becomes empty. Assignment releases the current one first.
     */
    CarrierLease(CarrierLease&& other) noexcept;
    CarrierLease& operator=(CarrierLease&& other) noexcept;
    /// @}
    CarrierLease(const CarrierLease&) = delete;
    CarrierLease& operator=(const CarrierLease&) = delete;
    /** Whether this lease holds a batch. */
    bool valid() const noexcept;
    /** The batch; null for an invalid lease. */
    const CarrierBatch* batch() const noexcept;
    /**
     * Make `stream` wait for the producer and the spectral store owner. Only
     * a consumer stream named at CarrierSink::prepare may wait; any other
     * stream returns invalid_argument.
     */
    Status wait_ready(const Stream& stream) const noexcept;
    /**
     * Record that `stream` read the batch. Failed registration (an unknown
     * stream may already have used the storage) faults the sink and prevents
     * reuse until safe shutdown, as for OutputLease.
     */
    Status record_use(const Stream& stream) noexcept;
    /** Release the batch; a no-op for an invalid lease. */
    void reset() noexcept;

   private:
    std::shared_ptr<executor_detail::CarrierState> state_;
    std::size_t reservation_ = 0;
    friend class CarrierSink;
  };

  /**
   * ICarrierSink with a fixed pool of device carrier batches, one per prepared
   * capacity. A batch moves free -> reserved -> submitted -> released and
   * returns to free once its leases are gone and every stream that used it
   * has completed. reserve, submit and
   * cancel must run on the producer stream given to prepare.
   */
  class CURF_RUNTIME_EXPORT CarrierSink final : public ICarrierSink {
   public:
    CarrierSink() noexcept = default;
    ~CarrierSink() override;
    /**
     * Allocate `count` (1..256) batches from `capacities` for `producer`.
     * Invalid capacities, a second prepare, or consumer streams that are
     * invalid, repeated or on another device return invalid_argument.
     */
    Status prepare(const CarrierCapacity* capacities,
                   std::size_t count,
                   const Stream& producer,
                   const CarrierSinkOptions& options) noexcept;
    /**
     * Reserve a free batch that fits `header`. work_limit when every fitting
     * batch is occupied; invalid_argument when none fits or the context is not
     * the producer stream and device.
     */
    Status reserve(const CarrierBatchHeader& header,
                   const SpectralCurveBinding& binding,
                   CarrierReservation* out,
                   const ExecCtx& context) noexcept override;
    /** Publish the reserved batch `token`; a stale token or changed header is invalid_argument. */
    Status submit(const CarrierBatchHeader& header,
                  std::uint64_t token,
                  const ExecCtx& context) noexcept override;
    /** Return the reserved batch `token` to the pool without publishing it. */
    Status cancel(std::uint64_t token, const ExecCtx& context) noexcept override;
    /** Lease the submitted batch `token` into the empty `out`; invalid_argument otherwise. */
    Status take(std::uint64_t token, CarrierLease& out) noexcept;
    /** Return completed batches to the pool; reports a recorded fault. */
    Status poll() noexcept;
    /**
     * Synchronize the producer and consumer streams and collect every batch.
     * work_limit while a reservation or lease is still held.
     */
    Status drain() noexcept;
    /** Pool statistics; empty when unprepared. */
    PoolStats stats() const noexcept;

   private:
    std::shared_ptr<executor_detail::CarrierState> state_;
  };
}  // namespace curf
