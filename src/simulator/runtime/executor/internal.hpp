// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Private executor types shared by the executor sources.
 *
 * Pipeline nodes and edges, per-slot runtime messages, the prepared allocator,
 * and the executor State with its fault and quarantine bookkeeping.
 */
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <curf/contracts/validation.hpp>
#include <curf/core/diagnostics.hpp>
#include <curf/simulator/runtime/executor.hpp>
#include <limits>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace curf::executor_detail {
  struct PlanningData;
  struct State;
  Status planning_preflight_allocation(State&, Device, std::size_t) noexcept;

  // A process-lifetime copy of `message` (at most 511 bytes), or null when it is empty or
  // the bounded store is full. The same text always returns the same pointer.
  const char* kept_failure_text(const char* message) noexcept;

  // Callback diagnostics may be owned by a registry that cleanup destroys, so a failure
  // keeps a copy of its text while it is alive. Only when no copy can be kept is the text
  // logged and replaced by a fixed message for its code. Repeating this on its own result
  // returns that result.
  inline Status stable_status(Status value) noexcept {
    if (value.code == StatusCode::ok) return success();
    if (const char* kept = kept_failure_text(value.message)) return {value.code, kept};
    if (value.message) log(LogLevel::error, value.message);
    switch (value.code) {
      case StatusCode::ok:
        return success();
      case StatusCode::invalid_argument:
        return {value.code, "executor invalid argument"};
      case StatusCode::not_supported:
        return {value.code, "executor operation is not supported"};
      case StatusCode::work_limit:
        return {value.code, "executor work limit exceeded"};
      case StatusCode::out_of_memory:
        return {value.code, "executor allocation failed"};
      case StatusCode::cuda_error:
        return {value.code, "executor CUDA operation failed"};
      case StatusCode::io_error:
        return {value.code, "executor input or output failed"};
      case StatusCode::internal:
        return {value.code, "executor internal failure"};
      case StatusCode::stopped:
        return {value.code, "executor run was stopped"};
    }
    return {value.code, "executor callback failed"};
  }

  // A block offered after the run was stopped.
  inline Status stopped_status() noexcept {
    return {StatusCode::stopped, "the run was stopped; no further block is accepted"};
  }

  // Keep the first failure in `target`.
  inline void first_error(Status& target, Status value) noexcept {
    if (is_ok(target) && !is_ok(value)) target = stable_status(value);
  }

  // Synchronize `device`, restoring the caller's current device. A CUDA failure
  // sets `uncertain` because queued work may still be running.
  inline Status synchronize_device(std::int32_t device,
                                   std::atomic<bool>* uncertain = nullptr) noexcept {
    const auto observe = [uncertain](cudaError_t error) noexcept {
      const Status value = cuda_status(error);
      if (uncertain && !is_ok(value)) uncertain->store(true, std::memory_order_release);
      return value;
    };

    int previous = 0;
    Status status = observe(cudaGetDevice(&previous));
    if (!is_ok(status)) return stable_status(status);
    if (previous != device) {
      status = observe(cudaSetDevice(device));
      if (!is_ok(status)) return stable_status(status);
    }

    status = stable_status(observe(cudaDeviceSynchronize()));
    if (previous != device) first_error(status, observe(cudaSetDevice(previous)));
    return status;
  }

  // Null-safe wrappers around the ContractOwner callbacks.
  inline Status retain(const ContractOwner& owner) noexcept {
    Status status = validate(owner);
    if (!is_ok(status)) return status;
    return owner.state ? stable_status(owner.retain(owner.state)) : success();
  }

  inline void release(ContractOwner& owner) noexcept {
    if (owner.state) owner.release(owner.state);
    owner = {};
  }

  inline Status use(const ContractOwner& owner, const Stream& stream) noexcept {
    return owner.state ? stable_status(owner.record_use(owner.state, stream.handle())) : success();
  }

  inline Status ready(const ContractOwner& owner, const Stream& stream) noexcept {
    return owner.state ? stable_status(owner.wait_ready(owner.state, stream.handle())) : success();
  }

  // Capacity of one output port: POD bytes and the tensors behind it.
  struct Capacity {
    std::size_t bytes;
    std::vector<TensorSpec> tensors;
    bool disabled = false;  // No POD or tensor storage for a disabled truth port.
  };

  struct OwnedModel {
    ModelObject handle{};
    ModelInfo info{};
    bool attempted = false;
    ~OwnedModel() { destroy_model(handle); }
  };

  struct Edge {
    std::size_t producer, output, consumer, input;
  };

  // An external input port and the TensorView offsets inside its POD.
  struct Ingress {
    std::size_t node, port;
    Capacity capacity;
    std::vector<std::size_t> offsets;
  };

  // One stage in the pipeline. The original_* arrays are the metadata seen
  // at add(); configure() must not change them.
  struct Node {
    StageObject handle{};
    StageInfo info{};
    std::vector<PortInfo> original_inputs, original_outputs;
    std::vector<ModelSlotInfo> original_models;
    const Params* params = nullptr;
    std::vector<ModelBinding> bindings;
    std::vector<Capacity> capacities;
    std::vector<HostCopySpec> host_copies;
    std::vector<std::size_t> host_copy_indices;  // Authored to active copy index.
    std::vector<HostCopyBinding> planned_host_copies;
    std::size_t stream_index = 0;
    bool attempted = false, discovery_attempted = false;
    ~Node() { destroy_stage(handle); }
  };

  // A published output (or external input) with its POD storage, tensors and
  // retained owner. The input_* fields are set only on a stack proxy used to
  // preflight an external input's tensor fields.
  struct Message {
    AllocationLease storage;
    std::vector<Tensor> tensors;
    MessageView view{};
    ContractOwner retained{};
    bool present = false;
    const Ingress* input_bounds = nullptr;  // Preflight-only proxy; never an owner.
    const void* input_base = nullptr;
    bool* input_seen = nullptr;
    std::int32_t input_device = 0;
    Message() noexcept = default;
    Message(const Message&) = delete;
    Message& operator=(const Message&) = delete;

    Message(Message&& other) noexcept
        : storage(std::move(other.storage)),
          tensors(std::move(other.tensors)),
          view(other.view),
          retained(std::exchange(other.retained, ContractOwner{})),
          present(other.present) {}
    Message& operator=(Message&& other) noexcept {
      if (this != &other) {
        clear();
        storage = std::move(other.storage);
        tensors = std::move(other.tensors);
        view = other.view;
        retained = std::exchange(other.retained, ContractOwner{});
        present = other.present;
      }
      return *this;
    }

    ~Message() { release(retained); }

    void clear() noexcept {
      release(retained);
      view = {};
      present = false;
    }
  };

  // Allocate `spec` from the pool of its memory category.
  inline Status allocate_tensor(const TensorSpec& spec,
                                MemoryPool& device,
                                MemoryPool& pinned,
                                MemoryPool& host,
                                const Stream& stream,
                                Tensor& out) noexcept {
    if (spec.rank > kMaxTensorRank) return invalid("tensor rank exceeds capacity");
    std::span<const std::int64_t> shape(spec.shape, spec.rank);
    switch (spec.device) {
      case Device::cuda:
        return Tensor::allocate(device, spec.dtype, shape, stream, out);
      case Device::host_pinned:
        return Tensor::allocate(pinned, spec.dtype, shape, stream, out);
      case Device::host:
        return Tensor::allocate(host, spec.dtype, shape, stream, out);
      default:
        return invalid("unsupported executor tensor memory category");
    }
  }

  inline Status tensor_view(const Tensor& tensor, TensorView& out) noexcept {
    AllocationLease borrowed;
    return tensor.dense_view(out, borrowed);
  }

  // Declare every stream that may use the tensor, so its storage is not
  // recycled before all of them complete.
  inline Status register_tensor(const Tensor& tensor, const std::vector<Stream>& streams) noexcept {
    if (!tensor.lease().valid()) return success();
    for (const Stream& stream : streams) {
      Status status = tensor.record_use(stream);
      if (!is_ok(status)) return status;
    }

    return success();
  }

  // Per-slot execution state of one Node.
  struct NodeRuntime {
    Node* definition = nullptr;
    Stream stream;
    Event fence;
    bool recorded = false;
    bool attempted = false;
    Tensor scratch, persistent;
    std::vector<Message> outputs;
    std::vector<MessageView> inputs;
    std::vector<AllocationLease> host_views;
    std::vector<Tensor> host_targets;
    BlockContext context;
    Outputs publisher;
    struct State* owner = nullptr;
    std::size_t index = 0;
    std::size_t slot = 0;
    bool issued = false, completed = false;
    bool capturing = false;
    std::size_t graph_entry = 0;
    std::size_t host_charge = 0;  // Host bytes a queued job holds against host_queue_bytes.
    Status publication_status = success();
  };

  // A consumer stream's use of a slot's outputs and its completion fence.
  struct ExternalUse {
    Stream stream;
    Event fence;
    bool used = false;
    bool recorded = false;
  };

  // RunContext allocator during setup: allocates from the executor's pools on
  // the primary stream, subject to the memory plan. Sealed after preparation.
  struct PreparedAllocator final : IAllocator {
    MemoryPool* pool = nullptr;
    MemoryPool* pinned = nullptr;
    MemoryPool* host = nullptr;
    std::vector<Stream> streams;
    std::size_t primary = 0;
    struct State* owner = nullptr;
    const IModel* preparing_model = nullptr;
    bool sealed = false;
    void* allocate(std::size_t bytes, cudaStream_t stream) noexcept override;
    void deallocate(void* pointer, std::size_t bytes, cudaStream_t stream) noexcept override;
  };

  // A host stage's progress: input copies in flight, queued, or on the worker.
  enum class HostPhase { none, copy, queued, running };

  // One block in flight. `next` indexes the stage order; `exports` counts live
  // OutputLeases and `frame` marks a live CompletedBlock.
  struct Slot {
    std::vector<NodeRuntime> nodes;
    std::vector<ExternalUse> external;
    std::vector<Message> ingress;
    BlockHeader header{};
    std::size_t next = 0, exports = 0;
    std::uint64_t sequence = 0, generation = 0;
    bool active = false, done = false, exports_closed = false;
    bool unread = false, frame = false;
    std::size_t pending_releases = 0;  // Applied by State::end().
    bool pending_frame_reset = false;
    HostPhase host_phase = HostPhase::none;
  };

  // Raw handles have no independent RAII cleanup: the State's uncertainty pin
  // must keep the entire graph/buffer/module group on every unsafe path.
  struct GraphEntry {
    cudaGraphExec_t executable = nullptr;
    std::size_t slot = 0, node = 0, nodes = 0;
    std::int32_t windows = 0, transmissions = 0;
    std::uint64_t presence = 0, generation = 0, last_use = 0;
  };

  // Everything a prepared executor owns. A CUDA failure or an uncertain
  // completion sets permanent_quarantine: the State then keeps every resource
  // pinned (via the `quarantine` self pointer) instead of releasing storage
  // that queued work may still use.
  struct State {
    std::shared_ptr<void> pipeline;
    std::vector<Slot> slots;
    std::vector<OwnedModel*> models;
    std::vector<Node*> definitions;
    std::unique_ptr<PlanningData> planning;
    std::size_t pipeline_heap_bytes = 0;
    std::vector<Edge> edges;
    std::vector<Ingress> ingress;
    std::vector<std::size_t> order;
    std::vector<StreamLease> stream_leases;
    std::vector<Stream> streams;
    StreamPool stream_pool;
    MemoryPool device, pinned, host;
    PreparedAllocator allocator;
    RunContext run{};
    ExecutorOptions options;
    QueuedExecutorOptions overlap_options;
    GraphOptions graph_options;
    GraphStats graph_statistics;
    std::vector<GraphEntry> graphs;
    std::vector<cudaGraphNode_t> graph_nodes;
    std::vector<std::uint8_t> graph_warmed;
    cudaGraph_t capture_graph = nullptr;
    cudaError_t first_graph_error = cudaSuccess;
    cudaGraphExecUpdateResult last_update_result = cudaGraphExecUpdateSuccess;
    bool overlap = false;
    ContractOwner scene_owner{};
    bool closed = false, finished = false;
    std::uint64_t next_sequence = 0;
    std::size_t completion_credits = 0;
    std::size_t host_jobs = 0, host_bytes = 0;
    std::vector<NodeRuntime*> host_queue;
    std::size_t queue_head = 0, queue_count = 0;
    NodeRuntime* dispatched = nullptr;
    // Never held across a callback, CUDA operation, or worker join. One active
    // public operation pins all mutable scheduler/use metadata. reset() only
    // updates counts under this lock and defers cleanup to the operation owner.
    mutable std::mutex control;
    bool operation = false;
    bool pending_device_drain = false;
    bool pending_close = false;
    Status pending_fault = success();
    bool safe_to_release = true;
    bool device_drain_required = false;
    std::atomic<bool> permanent_quarantine{false};
    // Set by stop(): no further block is admitted, and finish tells the run
    // fault observers that the run was stopped.
    std::atomic<bool> stopped{false};
    std::atomic<StatusCode> uncertainty_code{StatusCode::ok};
    bool objects_started = false, objects_destroyed = false;
    Status fault = success();
    // Setup callbacks can translate a failed allocator/helper result to OOM,
    // or ignore it. Preserve the first actual runtime helper failure first.
    Status setup_fault = success();
    std::shared_ptr<State> quarantine;
    std::mutex worker_mutex;
    std::condition_variable worker_condition;
    std::thread worker;
    NodeRuntime* job = nullptr;
    bool worker_stop = false, worker_ready = false;
    std::atomic<bool> worker_done{false};
    Status worker_status = success();

    // Quarantine on a CUDA error.
    Status observe_status(Status value) noexcept {
      if (value.code == StatusCode::cuda_error) {
        StatusCode expected = StatusCode::ok;
        uncertainty_code.compare_exchange_strong(expected, value.code);
        permanent_quarantine.store(true, std::memory_order_release);
      }
      return value;
    }

    Status observe_setup(Status value) noexcept {
      first_error(setup_fault, observe_status(value));
      return value;
    }

    Status pool_status() noexcept {
      const Status values[] = {allocator.pool ? allocator.pool->last_status() : success(),
                               allocator.pinned ? allocator.pinned->last_status() : success(),
                               allocator.host ? allocator.host->last_status() : success()};
      Status status = success();
      for (Status value : values) first_error(status, observe_status(value));
      return status;
    }

    Status setup_status(Status value = success()) noexcept {
      // Both observers return their argument; setup_fault holds the result.
      static_cast<void>(observe_status(value));
      static_cast<void>(observe_setup(pool_status()));
      if (!is_ok(setup_fault)) return setup_fault;
      if (stop_submission()) return fault;
      return value;
    }

    // Quarantine on any failure of a completion query or fence: the work's
    // completion is then unknown.
    Status observe_completion(Status value, bool allow_generation_pressure = false) noexcept {
      if (!is_ok(value) && !(allow_generation_pressure && value.code == StatusCode::work_limit)) {
        StatusCode expected = StatusCode::ok;
        uncertainty_code.compare_exchange_strong(expected, value.code);
        permanent_quarantine.store(true, std::memory_order_release);
      }
      return value;
    }

    bool quarantined() const noexcept {
      return permanent_quarantine.load(std::memory_order_acquire);
    }

    void record_fault(Status value) noexcept { first_error(fault, observe_status(value)); }

    Status graph_status(cudaError_t value) noexcept {
      if (value != cudaSuccess && first_graph_error == cudaSuccess) first_graph_error = value;
      // Graph API allocation errors also make graph ownership uncertain.
      return observe_completion(cuda_status(value));
    }

    Status hold_graph(Status value) noexcept {
      // Unsupported captured nodes can own storage even when capture returned
      // success. Preserve that uncertainty without inventing a CUDA status.
      StatusCode expected = StatusCode::ok;
      uncertainty_code.compare_exchange_strong(expected, value.code);
      permanent_quarantine.store(true, std::memory_order_release);
      return value;
    }

    // True when quarantined; also records the uncertainty as the fault.
    bool stop_submission() noexcept {
      if (!quarantined()) return false;
      StatusCode code = uncertainty_code.load(std::memory_order_acquire);
      if (code != StatusCode::ok) record_fault({code, "executor completion is uncertain"});
      return true;
    }

    ~State();
    bool begin() noexcept;
    void end() noexcept;
    std::size_t retained() const noexcept;
    Status setup_worker() noexcept;
    void stop_worker() noexcept;
    Status finish() noexcept;
    Status synchronize() noexcept;
    Status finish_external(Slot&) noexcept;
    StepResult walk(std::size_t) noexcept;
    StepResult progress() noexcept;
    StepResult result(const Slot&, StepState, Pressure = Pressure::none) const noexcept;
    Status collect(Slot&, bool&, bool consumers = true) noexcept;
    Status worker_result() noexcept;
    void dispatch() noexcept;
    Status reuse_gate(std::size_t, std::size_t, Pressure&) noexcept;
    Status graph_gate(NodeRuntime&) noexcept;
    Status execute_stage(NodeRuntime&) noexcept;
    Status clear_graphs() noexcept;
    Status model_workspace_gate(NodeRuntime&) noexcept;
    Status record_model_workspace_uses(NodeRuntime&) noexcept;
    Status planned_header(const BlockHeader&) const noexcept;
    Status admit(const std::shared_ptr<State>&,
                 const BlockHeader&,
                 std::span<const InputBinding>,
                 std::size_t&) noexcept;
    void retire(Slot&) noexcept;
    Status shutdown() noexcept;
  };

  // RAII hold on the one public operation a State allows at a time.
  struct Operation {
    std::shared_ptr<State> state;
    bool acquired;
    explicit Operation(std::shared_ptr<State> value) noexcept
        : state(std::move(value)), acquired(state && state->begin()) {}
    ~Operation() {
      if (acquired) state->end();
    }
  };
}  // namespace curf::executor_detail

#include "planning_internal.hpp"
