// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Automatic memory planning for executor preparation.
 *
 * Reads each stage's and model's declared storage, derives device and host
 * budgets, runs discovery, then picks the largest block shape and slot count
 * whose working set fits. At execution time it hands bound models their planned
 * scratch and tracks each model storage-use domain with a CUDA event.
 */
#include <algorithm>
#include <cstdio>
#include <type_traits>

#include "internal.hpp"

namespace curf {
  IStagePlanning::~IStagePlanning() = default;

  // The returned workspace borrows the model's planned per-slot (or shared)
  // scratch. Failure leaves `output` unchanged.
  Status model_call_context(const BlockContext& context,
                            const IModel& model,
                            ExecCtx& output) noexcept {
    using namespace executor_detail;
    NodeRuntime* node = active_model_call;
    // Foreign/direct adapters also use state. Authenticate the actual callback
    // reference before touching any caller-supplied void pointer.
    if (!node || &context != &node->context)
      return failure(StatusCode::not_supported, "not an active runtime model call");
    if (context.state != node || !node->owner ||
        context.header != &node->owner->slots[node->slot].header)
      return invalid("active model call context differs");
    bool bound = false;
    for (const ModelBinding& binding : node->definition->bindings) bound |= binding.model == &model;
    if (!bound) return invalid("model is not bound to the active stage");
    ExecCtx value = context.exec;
    value.workspace = {};
    if (node->owner->planning) {
      for (const PlannedModel& planned : node->owner->planning->models) {
        if (planned.definition->handle.object != &model) continue;
        const std::size_t index = planned.selected.policy == ScratchPolicy::shared_serialized
                                      ? std::size_t{0}
                                      : node->slot;
        if (planned.chosen_bytes) {
          if (index >= planned.scratch.size())
            return invalid("model workspace is not prepared for this slot");
          Status status = tensor_view(planned.scratch[index], value.workspace);
          if (!is_ok(status)) return status;
        }
        output = value;
        return success();
      }
      return invalid("bound model has no planned workspace record");
    }
    const WorkspaceRequirements requirements =
        model.workspace_requirements(context.header->window_count);
    if (planning::nonzero(requirements))
      return failure(StatusCode::not_supported, "model workspace needs planned preparation");
    output = value;
    return success();
  }

  // Valid only inside this model's own prepare callback. The runtime keeps
  // ownership; zero bytes give an empty view and failure leaves `output` unchanged.
  Status prepare_model_persistent(const RunContext& run,
                                  const IModel& model,
                                  TensorView& output) noexcept {
    using namespace executor_detail;
    auto* allocator = dynamic_cast<PreparedAllocator*>(run.alloc);
    // Persistent model memory comes only from the memory planner.
    if (allocator && allocator->owner && !allocator->sealed &&
        allocator->preparing_model == &model && !allocator->owner->planning) {
      const ModelInfo info = model.info();
      char text[256];
      std::snprintf(text,
                    sizeof(text),
                    "model %s needs runtime-planned persistent memory; it requires "
                    "execution.memory_plan",
                    info.type_name ? info.type_name : "(unnamed)");
      // The status carries the model's name; without a kept copy, log it instead.
      if (const char* kept = kept_failure_text(text))
        return failure(StatusCode::not_supported, kept);
      log(LogLevel::error, text);
      return failure(StatusCode::not_supported,
                     "model persistent memory requires execution.memory_plan");
    }
    if (!allocator || !allocator->owner || allocator->sealed ||
        allocator->preparing_model != &model || !allocator->owner->planning)
      return failure(StatusCode::not_supported, "not this model's planned prepare callback");
    State& state = *allocator->owner;
    if (run.run_id != state.run.run_id || run.device != state.run.device ||
        run.scene != state.run.scene || run.phases != state.run.phases)
      return invalid("model prepare context differs");
    for (const PlannedModel& planned : state.planning->models) {
      if (planned.definition->handle.object != &model) continue;
      TensorView value{};
      if (planned.selected.persistent_bytes) {
        const Status status = tensor_view(planned.persistent, value);
        if (!is_ok(status)) return status;
      }
      output = value;
      return success();
    }
    return invalid("model persistent record is absent");
  }
}  // namespace curf

namespace curf::executor_detail {
  thread_local NodeRuntime* active_model_call = nullptr;

  namespace {
    // Call `function` on each scratch and persistent use domain of the node's
    // bound models for its slot, stopping at the first failure. Host stages
    // only read immutable host profiles of their models, so they have none.
    template <class Function>
    Status model_domains(State& state, NodeRuntime& node, Function function) noexcept {
      if (!state.planning || (node.definition->info.capabilities & kHostStage)) return success();
      for (PlannedModel& model : state.planning->models) {
        bool bound = false;
        for (const ModelBinding& binding : node.definition->bindings)
          bound |= binding.model == model.definition->handle.object;
        if (!bound) continue;
        if (model.chosen_bytes) {
          const std::size_t index = model.selected.policy == ScratchPolicy::shared_serialized
                                        ? std::size_t{0}
                                        : node.slot;
          if (index >= model.scratch_uses.size())
            return invalid("model scratch-use domain is absent");
          const Status status = function(model.scratch_uses[index]);
          if (!is_ok(status)) return status;
        }
        if (model.selected.persistent_bytes) {
          const Status status = function(model.persistent_use);
          if (!is_ok(status)) return status;
        }
      }
      return success();
    }
  }  // namespace

  // Back-pressure while any bound model storage is reserved or still in use
  // on the GPU; otherwise reserve all of it for this call.
  Status State::model_workspace_gate(NodeRuntime& node) noexcept {
    if (stop_submission()) return fault;
    Status status = model_domains(*this, node, [&](ModelUseTail& use) {
      if (use.reserved) return work_limit("model call storage is reserved");
      if (use.recorded) {
        bool complete = false;
        const Status result = observe_completion(use.event.query(complete));
        if (!is_ok(result)) return result;
        if (!complete) return work_limit("model call storage has a pending use");
      }
      return success();
    });
    if (!is_ok(status)) return status;
    // Reserve only after every domain was checked. A pre-call pressure result
    // never leaves a partial set of reservations behind.
    return model_domains(*this, node, [](ModelUseTail& use) {
      use.reserved = true;
      return success();
    });
  }

  // After a device stage was submitted, record its reserved model storage use
  // on the node stream and release the reservation.
  Status State::record_model_workspace_uses(NodeRuntime& node) noexcept {
    if (stop_submission()) return fault;
    return model_domains(*this, node, [&](ModelUseTail& use) {
      if (!use.reserved) return invalid("model call storage was not reserved");
      const Status status = observe_completion(use.event.record_after_completion(node.stream));
      if (!is_ok(status)) return status;
      use.recorded = true;
      use.reserved = false;
      return success();
    });
  }
}  // namespace curf::executor_detail

namespace curf::executor_detail {
  namespace {
    template <class Function>
    Status planning_guard(Function function) noexcept {
      try {
        return function();
      } catch (const std::bad_alloc&) {
        return failure(StatusCode::out_of_memory, "memory planning setup allocation failed");
      } catch (...) {
        return failure(StatusCode::internal, "memory planning setup failed");
      }
    }

    bool has_binding(const Node& node, const IModel* model) noexcept {
      return std::ranges::any_of(node.bindings, [&](const ModelBinding& binding) {
        return binding.model == model;
      });
    }

    Status subtract(std::size_t& value, std::size_t amount) noexcept {
      if (amount > value) return work_limit("external memory reservations exceed the budget");
      value -= amount;
      return success();
    }

    // A zero limit means unlimited.
    void ceiling(std::size_t& value, std::size_t limit) noexcept {
      if (limit) value = std::min(value, limit);
    }

    // Free device memory and whether the device shares DRAM with the host.
    Status snapshot_device(State& state, std::size_t& free_bytes, bool& integrated) noexcept {
      const Status prior = state.setup_status();
      if (!is_ok(prior)) return prior;
      int previous = 0;
      Status status = state.observe_status(cuda_status(cudaGetDevice(&previous)));
      if (!is_ok(status)) return status;
      if (previous != state.options.device) {
        status = state.observe_status(cuda_status(cudaSetDevice(state.options.device)));
        if (!is_ok(status)) return status;
      }
      std::size_t total = 0;
      status = state.observe_status(cuda_status(cudaMemGetInfo(&free_bytes, &total)));
      cudaDeviceProp properties{};
      if (is_ok(status))
        status = state.observe_status(
            cuda_status(cudaGetDeviceProperties(&properties, state.options.device)));
      if (previous != state.options.device)
        first_error(status, state.observe_status(cuda_status(cudaSetDevice(previous))));
      if (is_ok(status)) integrated = properties.integrated != 0;
      return status;
    }

    // Bytes currently reserved by the executor's device, pinned and host pools.
    Status pool_bytes(State& state, planning::Bytes& value) noexcept {
      const Status prior = state.setup_status();
      if (!is_ok(prior)) return prior;
      auto read = [&](MemoryPool& pool, std::size_t& bytes) {
        const PoolStats actual = pool.stats();
        Status status = state.observe_status(pool.last_status());
        if (is_ok(status)) bytes = actual.reserved_bytes;
        return status;
      };
      Status status = read(state.device, value.device);
      if (is_ok(status)) status = read(state.pinned, value.pinned);
      if (is_ok(status)) status = read(state.host, value.host);
      return status;
    }

    Status sync_setup(State& state) noexcept {
      for (const Stream& stream : state.streams) {
        const Status prior = state.setup_status();
        if (!is_ok(prior)) return prior;
        Status status = state.observe_completion(stream.synchronize());
        if (!is_ok(status)) return status;
      }
      return success();
    }

    Status allocate_workspace(State& state,
                              std::size_t bytes,
                              const Stream& stream,
                              Tensor& output) noexcept {
      const Status prior = state.setup_status();
      if (!is_ok(prior)) return prior;
      if (!bytes) return success();
      if (bytes > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
        return invalid("planned workspace exceeds the tensor dimension range");
      TensorSpec spec{DType::u8, Device::cuda, 1, {static_cast<std::int64_t>(bytes)}};
      Status status = allocate_tensor(spec, state.device, state.pinned, state.host, stream, output);
      if (is_ok(status)) status = register_tensor(output, state.allocator.streams);
      return state.observe_setup(status);
    }

    // Check a stage's axis and private-allocation rows against its authored
    // outputs; each row must fit one receive window.
    Status validate_profile_rows(const PlannedStage& stage,
                                 const PlanningStageInfo& info) noexcept {
      std::size_t bound = 0;
      for (const std::vector<TensorSpec>& output : stage.maximum_outputs)
        for (const TensorSpec& tensor : output)
          if (!planning::add(bound, tensor.rank, bound))
            return invalid("planned axis count overflows");
      if (info.axis_count > bound || (info.axis_count && !info.axes) || info.private_count > 4096 ||
          (info.private_count && !info.private_allocations))
        return invalid("invalid planning descriptor arrays");
      for (std::size_t i = 0; i < info.axis_count; ++i) {
        const AxisScale& axis = info.axes[i];
        if (axis.port >= stage.maximum_outputs.size() ||
            axis.tensor >= stage.maximum_outputs[axis.port].size() ||
            axis.axis >= stage.maximum_outputs[axis.port][axis.tensor].rank || axis.fixed < 0 ||
            axis.per_window < 0 || axis.per_transmission < 0)
          return invalid("planning axis does not identify an authored dimension");
        for (std::size_t j = 0; j < i; ++j)
          if (info.axes[j].port == axis.port && info.axes[j].tensor == axis.tensor &&
              info.axes[j].axis == axis.axis)
            return invalid("duplicate planning axis declaration");
        std::size_t value = 0;
        Status status = planning::affine(static_cast<std::size_t>(axis.fixed),
                                         static_cast<std::size_t>(axis.per_window),
                                         static_cast<std::size_t>(axis.per_transmission),
                                         {1, 1},
                                         value);
        if (!is_ok(status) ||
            value > static_cast<std::size_t>(
                        stage.maximum_outputs[axis.port][axis.tensor].shape[axis.axis]))
          return invalid("planning axis cannot fit one authored receive window");
      }
      for (std::size_t i = 0; i < info.private_count; ++i) {
        const AllocationScale& row = info.private_allocations[i];
        std::size_t bytes = 0;
        Status status = planning::affine(row.fixed_bytes,
                                         row.per_window_bytes,
                                         row.per_transmission_bytes,
                                         {1, 1},
                                         bytes);
        planning::Bytes charged;
        if (is_ok(status)) status = planning::charge(charged, row.device, bytes);
        if (!is_ok(status)) return status;
      }
      return success();
    }

    // A model's optional IStagePlanning declaration: only private allocations
    // and a block-size bound. Axes, partitions, model contexts, discovery
    // models and ceilings belong to stages and are refused. On success the
    // rows replace `model.private_allocations`.
    Status read_model_profile(State& state, PlannedModel& model) noexcept {
      PlanningStageInfo info;
      Status status = state.observe_status(model.participant->planning_info(info));
      if (!is_ok(status)) return status;
      if (info.axis_count || info.axes || info.partitions || info.model_contexts ||
          info.discovery_model_count || info.discovery_models || info.device_ceiling ||
          info.pinned_ceiling || info.host_ceiling)
        return invalid(
            "a model's planning declaration may hold only private allocations and "
            "maximum_windows; axes, partitions, model contexts, discovery models and ceilings "
            "are stage declarations");
      if (info.maximum_windows <= 0 || info.maximum_windows > kMaximumBlockWindows ||
          info.private_count > 4096 || (info.private_count && !info.private_allocations))
        return invalid("invalid model memory planning declaration");
      model.private_allocations.clear();
      for (std::size_t i = 0; i < info.private_count; ++i) {
        const AllocationScale& row = info.private_allocations[i];
        if (row.device != Device::cuda && row.device != Device::host &&
            row.device != Device::host_pinned)
          return invalid("unsupported private planned allocation category");
        std::size_t bytes = 0;
        status = planning::affine(row.fixed_bytes,
                                  row.per_window_bytes,
                                  row.per_transmission_bytes,
                                  {1, 1},
                                  bytes);
        planning::Bytes charged;
        if (is_ok(status)) status = planning::charge(charged, row.device, bytes);
        if (!is_ok(status)) return status;
        model.private_allocations.push_back(row);
      }
      state.planning->maximum_windows =
          std::min(state.planning->maximum_windows, info.maximum_windows);
      return success();
    }
    // Copy one stage's cold planning declaration, check its discovery models,
    // output memory categories and profile rows, and add it to the plan.
    Status plan_stage(State& state, PlanningData& plan, Node* definition) {
      PlannedStage stage;
      stage.definition = definition;
      stage.participant = dynamic_cast<IStagePlanning*>(definition->handle.object);
      if (!stage.participant)
        return failure(StatusCode::not_supported, "stage has no explicit memory planning contract");
      Status status = state.observe_status(stage.participant->planning_info(stage.cold));
      if (!is_ok(status)) return status;
      const PlanningStageInfo& info = stage.cold;
      if (info.maximum_windows <= 0 || info.maximum_windows > kMaximumBlockWindows ||
          info.discovery_model_count > definition->bindings.size() ||
          (info.discovery_model_count && !info.discovery_models) || info.private_count > 4096 ||
          (info.private_count && !info.private_allocations) || (info.axis_count && !info.axes))
        return invalid("invalid cold memory planning declaration");
      plan.maximum_windows = std::min(plan.maximum_windows, info.maximum_windows);
      for (std::size_t i = 0; i < info.discovery_model_count; ++i) {
        const std::uint32_t slot = info.discovery_models[i];
        bool found = false;
        for (const ModelBinding& binding : definition->bindings) found |= binding.slot == slot;
        if (!found ||
            std::find(stage.discovery_models.begin(), stage.discovery_models.end(), slot) !=
                stage.discovery_models.end())
          return invalid("invalid discovery model identity");
        stage.discovery_models.push_back(slot);
      }
      for (const Capacity& output : definition->capacities) {
        for (const TensorSpec& tensor : output.tensors) {
          std::size_t bytes = 0;
          status = planning::tensor_bytes(tensor, bytes);
          if (!is_ok(status)) return status;
          if (tensor.device != Device::cuda && tensor.device != Device::host &&
              tensor.device != Device::host_pinned)
            return invalid("unsupported planned output memory category");
        }
        stage.maximum_outputs.push_back(output.tensors);
      }
      status = validate_profile_rows(stage, info);
      if (!is_ok(status)) return status;
      if (definition->planned_host_copies.size() != definition->host_copies.size())
        return invalid("planning needs exact host-copy source bindings");
      plan.stages.push_back(std::move(stage));
      return success();
    }

    // A nonzero model workspace must be bindable by every stage that binds the
    // model, and discovery models and context-free interfaces need none.
    Status check_model_workspace_binding(const PlanningData& plan,
                                         const OwnedModel& definition,
                                         const WorkspaceRequirements& value) {
      for (const PlannedStage& stage : plan.stages) {
        if (!has_binding(*stage.definition, definition.handle.object)) continue;
        const bool host = (stage.definition->info.capabilities & kHostStage) != 0;
        // A host stage may bind only persistent model storage (immutable
        // host profiles); scratch needs a device model call context.
        if ((host && (value.minimum_bytes || value.preferred_bytes)) ||
            (!host && !stage.cold.model_contexts))
          return failure(StatusCode::not_supported,
                         "stage cannot bind a nonzero model call workspace");
        // Model storage does not exist yet during discovery, so discovery
        // models must need no scratch or persistent bytes at all.
        for (const std::uint32_t slot : stage.discovery_models)
          for (const ModelBinding& binding : stage.definition->bindings)
            if (binding.slot == slot && binding.model == definition.handle.object)
              return failure(StatusCode::not_supported,
                             "discovery model calls require zero workspace and persistent bytes");
      }
      if ((value.minimum_bytes || value.preferred_bytes) &&
          (!std::strcmp(definition.info.interface_id, "IKinematics") ||
           !std::strcmp(definition.info.interface_id, "ITimeline") ||
           !std::strcmp(definition.info.interface_id, "IArrayGeometry")))
        return failure(StatusCode::not_supported,
                       "this model interface has no ExecCtx call workspace binding");
      return success();
    }

    // With an explicit block size, the final shorter block must keep the
    // selected policy and persistent size.
    Status check_model_remainder(const State& state,
                                 const PlanningOptions& options,
                                 const PlannedModel& model) {
      std::int64_t count = options.window_count;
      if (!count)
        for (const OwnedModel* item : state.models)
          if (auto* timeline = dynamic_cast<ITimeline*>(item->handle.object))
            count = timeline->total_windows();
      if (count <= 0 && planning::nonzero(model.selected))
        return failure(StatusCode::not_supported,
                       "nonzero model workspace needs a cold collection count");
      const std::int64_t remainder = count > 0 ? count % options.pulses_per_block : 0;
      if (remainder) {
        const WorkspaceRequirements& tail = model.requirements[static_cast<std::size_t>(remainder)];
        if (tail.policy != model.selected.policy ||
            tail.persistent_bytes != model.selected.persistent_bytes)
          return failure(StatusCode::not_supported,
                         "model remainder storage has an incompatible policy or persistent size");
      }
      return success();
    }

    // Cache one model's workspace requirements for every block size, check
    // them against its bindings, and add it to the plan.
    Status plan_model(State& state,
                      PlanningData& plan,
                      const PlanningOptions& options,
                      OwnedModel* definition) {
      PlannedModel model;
      model.definition = definition;
      // Optional: a model may declare its own private allocations.
      model.participant = dynamic_cast<IStagePlanning*>(definition->handle.object);
      if (model.participant) {
        Status status = read_model_profile(state, model);
        if (!is_ok(status)) return status;
        if (options.pulses_per_block > plan.maximum_windows)
          return invalid("explicit block size exceeds a model planning bound");
      }
      model.requirements.resize(static_cast<std::size_t>(plan.maximum_windows) + 1);
      // A final shorter block has no monotone workspace guarantee. Cache
      // every supported call count before the first model is prepared.
      const std::int32_t first = options.pulses_per_block ? options.pulses_per_block : 1;
      model.selected = definition->handle.object->workspace_requirements(first);
      for (std::int32_t windows = 1; windows <= plan.maximum_windows; ++windows) {
        WorkspaceRequirements value = definition->handle.object->workspace_requirements(windows);
        Status status = planning::valid_workspace(value);
        if (!is_ok(status)) return status;
        if (!options.pulses_per_block && value.persistent_bytes != model.selected.persistent_bytes)
          return failure(StatusCode::not_supported,
                         "automatic model persistent storage depends on the block size");
        model.requirements[static_cast<std::size_t>(windows)] = value;
        if (!planning::nonzero(value)) continue;
        status = check_model_workspace_binding(plan, *definition, value);
        if (!is_ok(status)) return status;
      }
      if (options.pulses_per_block) {
        const Status status = check_model_remainder(state, options, model);
        if (!is_ok(status)) return status;
      }
      plan.models.push_back(std::move(model));
      return success();
    }

    // Derive the device, pinned, host and shared budgets from the configured
    // caps, the external reservations and the device's free memory.
    Status derive_budgets(State& state, PlanningData& plan) {
      Status status = success();
      // Device allowance: the explicit budget (or 90% of free memory) minus
      // external reservations, capped by physical memory and every ceiling.
      const PlanningOptions& budgets = plan.options;
      const std::size_t free_fraction =
          plan.free_device_bytes / 10 * 9 + plan.free_device_bytes % 10 * 9 / 10;
      std::size_t allowance =
          budgets.memory_budget_bytes ? budgets.memory_budget_bytes : free_fraction;
      if (budgets.memory_budget_bytes) {
        status = subtract(allowance, budgets.external_device_live_bytes);
        if (!is_ok(status)) return status;
      }
      status = subtract(allowance, budgets.external_device_headroom_bytes);
      if (!is_ok(status)) return status;
      std::size_t physically_available = plan.free_device_bytes;
      status = subtract(physically_available, budgets.external_device_headroom_bytes);
      if (!is_ok(status)) return status;
      allowance = std::min(allowance, physically_available);
      ceiling(allowance, state.options.device_budget_bytes);
      std::size_t pinned = state.options.pinned_budget_bytes;
      std::size_t host = state.options.host_budget_bytes;
      if (!pinned && budgets.host_memory_budget_bytes) pinned = budgets.host_memory_budget_bytes;
      if (!host && budgets.host_memory_budget_bytes) host = budgets.host_memory_budget_bytes;
      for (const PlannedStage& stage : plan.stages) {
        ceiling(allowance, stage.cold.device_ceiling);
        ceiling(pinned, stage.cold.pinned_ceiling);
        ceiling(host, stage.cold.host_ceiling);
      }
      if (budgets.host_memory_budget_bytes) {
        plan.total_host_limit = budgets.host_memory_budget_bytes;
        status = subtract(plan.total_host_limit, budgets.external_host_live_bytes);
      } else if (!planning::add(pinned, host, plan.total_host_limit))
        return invalid("host memory budget sum overflows");
      if (!is_ok(status)) return status;
      status = subtract(plan.total_host_limit, budgets.external_host_headroom_bytes);
      if (!is_ok(status)) return status;
      if (plan.integrated_memory) {
        plan.shared_limit =
            budgets.memory_budget_bytes ? budgets.memory_budget_bytes : free_fraction;
        if (budgets.memory_budget_bytes) {
          status = subtract(plan.shared_limit, budgets.external_device_live_bytes);
          if (is_ok(status)) status = subtract(plan.shared_limit, budgets.external_host_live_bytes);
        }
        if (is_ok(status))
          status = subtract(plan.shared_limit, budgets.external_device_headroom_bytes);
        if (is_ok(status))
          status = subtract(plan.shared_limit, budgets.external_host_headroom_bytes);
        if (is_ok(status))
          status = subtract(plan.shared_limit, budgets.shared_dram_host_reservation_bytes);
        if (!is_ok(status)) return status;
        plan.shared_limit = std::min(plan.shared_limit, physically_available);
      }

      plan.authored_device_budget = state.options.device_budget_bytes;
      state.options.device_budget_bytes = allowance;
      state.options.pinned_budget_bytes = pinned;
      state.options.host_budget_bytes = host;
      state.overlap_options.resources = state.options;
      plan.report.device_budget = allowance;
      plan.report.pinned_budget = pinned;
      plan.report.host_budget = host;
      plan.report.total_host_budget = plan.total_host_limit;
      plan.report.integrated_memory = plan.integrated_memory;
      plan.contributions.resize(plan.stages.size() + plan.models.size());
      for (std::size_t i = 0; i < plan.stages.size(); ++i) plan.contributions[i].node = i;
      for (std::size_t i = 0; i < plan.models.size(); ++i)
        plan.contributions[plan.stages.size() + i].model = i;
      return success();
    }

    // The key that sets the device budget the planner derived.
    const char* device_budget_key(const PlanningData& plan) {
      if (plan.authored_device_budget && plan.report.device_budget == plan.authored_device_budget)
        return "execution.device_budget_bytes";
      if (plan.options.memory_budget_bytes)
        return "execution.memory_plan.memory_budget_bytes (less external_device_live_bytes) or "
               "execution.device_budget_bytes, whichever is lower";
      return "the free device memory (the plan takes 90 % of it, or "
             "execution.memory_plan.memory_budget_bytes), or execution.device_budget_bytes";
    }

    // A budget refusal from plan.report's failure_resource and shortfall: the
    // budget overrun, its size, what `demand` needed, and the execution key
    // that raises it, copied into plan.budget_failure.
    Status budget_refusal(PlanningData& plan, const char* prefix, const char* demand) {
      const PlanReport& report = plan.report;
      const char* name = "unnamed";
      const char* key = "the execution memory budgets";
      std::size_t budget = 0;
      switch (report.failure_resource) {
        case PlanResource::device:
          name = "device";
          budget = report.device_budget;
          key = device_budget_key(plan);
          break;
        case PlanResource::pinned:
          name = "pinned";
          key = "execution.pinned_budget_bytes";
          budget = report.pinned_budget;
          break;
        case PlanResource::host:
          name = "host";
          key = "execution.host_budget_bytes";
          budget = report.host_budget;
          break;
        case PlanResource::total_host:
          if (report.total_host_required > plan.total_host_limit &&
              report.total_host_required - plan.total_host_limit == report.shortfall) {
            name = "total host (pinned plus pageable)";
            key =
                "execution.memory_plan.host_memory_budget_bytes, else "
                "execution.pinned_budget_bytes plus execution.host_budget_bytes";
            budget = plan.total_host_limit;
          } else {
            name = "host queue";
            key = "execution.host_memory_budget (the --overlap host queue)";
            budget = report.host_queue_bytes;
          }
          break;
        case PlanResource::shared_memory:
          name = "shared (integrated) memory";
          key = "execution.memory_plan.memory_budget_bytes";
          budget = plan.shared_limit;
          break;
        case PlanResource::none:
          break;
      }
      std::snprintf(plan.budget_failure,
                    sizeof(plan.budget_failure),
                    "%s: the %s budget is %zu bytes and %s needs %zu (%zu short); raise %s",
                    prefix,
                    name,
                    budget,
                    demand,
                    budget + report.shortfall,
                    report.shortfall,
                    key);
      return work_limit(plan.budget_failure);
    }
  }  // namespace

  // Before any model prepare: copy cold stage declarations, cache each model's
  // workspace requirements for every block size, check binding and discovery
  // rules, and derive the device and host budgets from the configured caps,
  // the external reservations and the device's actual free memory.
  Status planning_initialize(State& state, const PlanningOptions& options) noexcept {
    return planning_guard([&]() -> Status {
      if (options.maximum_windows <= 0 || options.maximum_windows > kMaximumBlockWindows ||
          options.pulses_per_block < 0 || options.pulses_per_block > options.maximum_windows ||
          options.blocks_in_flight > 64 || options.completed_queue_depth > 64 ||
          options.host_queue_depth > 64 || options.efficiency_windows <= 0 ||
          options.natural_unit_windows < 0 || options.latency_budget_ns < 0 ||
          options.maximum_window_interval_ns < 0 || options.first_window < 0 ||
          options.window_count < 0 || options.first_block_index < 0 || !options.maximum_blocks ||
          options.maximum_blocks > 65536 ||
          (options.latency_budget_ns && !options.maximum_window_interval_ns) ||
          (!state.overlap && options.blocks_in_flight > 1))
        return invalid("invalid memory planning options");

      state.planning = std::make_unique<PlanningData>();
      PlanningData& plan = *state.planning;
      plan.options = options;
      plan.maximum_windows = options.maximum_windows;
      plan.stages.reserve(state.definitions.size());
      for (Node* definition : state.definitions) {
        const Status status = plan_stage(state, plan, definition);
        if (!is_ok(status)) return status;
      }

      if (options.pulses_per_block > plan.maximum_windows)
        return invalid("explicit block size exceeds a stage planning bound");
      plan.models.reserve(state.models.size());
      for (OwnedModel* definition : state.models) {
        const Status status = plan_model(state, plan, options, definition);
        if (!is_ok(status)) return status;
      }

      Status status = snapshot_device(state, plan.free_device_bytes, plan.integrated_memory);
      if (!is_ok(status)) return status;

      return derive_budgets(state, plan);
    });
  }

  Status planning_allocate_persistent(State& state) noexcept {
    if (!state.planning) return success();
    PlanningData& plan = *state.planning;
    std::size_t total = 0, largest = 0, largest_index = kNoPlanParticipant;
    for (std::size_t i = 0; i < plan.models.size(); ++i) {
      const PlannedModel& model = plan.models[i];
      std::size_t bytes = 0;
      Status status = planning::rounded(model.selected.persistent_bytes, bytes);
      if (!is_ok(status)) return status;
      if (!planning::add(total, bytes, total)) return invalid("model persistent sum overflows");
      if (bytes > largest) {
        largest = bytes;
        largest_index = i;
      }
    }

    if (total > state.options.device_budget_bytes) {
      plan.report.device_required = total;
      plan.report.shortfall = total - state.options.device_budget_bytes;
      plan.report.failure_resource = PlanResource::device;
      plan.report.largest_model = largest_index;
      return budget_refusal(plan,
                            "model persistent storage exceeds the device budget",
                            "the models' storage");
    }
    // Charge every rounded persistent allocation together before allocating
    // any of them or entering the first model prepare callback.
    Status reservation =
        state.observe_setup(planning_preflight_allocation(state, Device::cuda, total));
    if (!is_ok(reservation)) return reservation;
    for (std::size_t i = 0; i < plan.models.size(); ++i) {
      PlannedModel& model = plan.models[i];
      const Status status = allocate_workspace(state,
                                               model.selected.persistent_bytes,
                                               state.streams.front(),
                                               model.persistent);
      if (!is_ok(status)) return status;
      if (model.selected.persistent_bytes) {
        Status created =
            state.observe_status(Event::create(state.options.device, model.persistent_use.event));
        if (!is_ok(created)) return created;
      }
      plan.contributions[plan.stages.size() + i].persistent = model.selected.persistent_bytes;
    }
    // Persistent allocations use stream0, but a mutable model can prepare on
    // another declared primary. Registration alone is not a ready dependency.
    return sync_setup(state);
  }
}  // namespace curf::executor_detail

namespace curf::executor_detail {
  namespace {
    // An output tensor spec with each declared axis scaled to `shape`.
    Status scaled_tensor(const PlannedStage& stage,
                         std::size_t port,
                         std::size_t tensor,
                         PlanShape shape,
                         TensorSpec& output) noexcept {
      if (port >= stage.maximum_outputs.size() || tensor >= stage.maximum_outputs[port].size())
        return invalid("planned output tensor is absent");
      TensorSpec value = stage.maximum_outputs[port][tensor];
      for (const AxisScale& axis : stage.axes) {
        if (axis.port != port || axis.tensor != tensor) continue;
        if (axis.axis >= value.rank || axis.fixed < 0 || axis.per_window < 0 ||
            axis.per_transmission < 0)
          return invalid("planned axis declaration is invalid");
        std::size_t extent = 0;
        Status status = planning::affine(static_cast<std::size_t>(axis.fixed),
                                         static_cast<std::size_t>(axis.per_window),
                                         static_cast<std::size_t>(axis.per_transmission),
                                         shape,
                                         extent);
        if (!is_ok(status)) return status;
        if (value.shape[axis.axis] < 0 || extent > static_cast<std::size_t>(value.shape[axis.axis]))
          return invalid("selected tensor axis exceeds its authored maximum");
        value.shape[axis.axis] = static_cast<std::int64_t>(extent);
      }
      std::size_t ignored = 0;
      Status status = planning::tensor_bytes(value, ignored);
      if (!is_ok(status)) return status;
      output = value;
      return success();
    }

    const Edge* input_edge(const State& state, std::size_t node, std::size_t port) noexcept {
      for (const Edge& edge : state.edges)
        if (edge.consumer == node && edge.input == port) return &edge;
      return nullptr;
    }

    bool input_bytes(const State& state,
                     std::size_t node,
                     std::size_t port,
                     std::size_t& bytes) noexcept {
      if (const Edge* edge = input_edge(state, node, port)) {
        bytes = state.definitions[edge->producer]->capacities[edge->output].bytes;
        return true;
      }
      for (const Ingress& input : state.ingress)
        if (input.node == node && input.port == port) {
          bytes = input.capacity.bytes;
          return true;
        }
      return false;
    }

    // The pinned host-copy target sized like its scaled source tensor.
    Status selected_copy(const State& state,
                         std::size_t node_index,
                         std::size_t copy_index,
                         PlanShape shape,
                         TensorSpec& target) noexcept {
      const Node& node = *state.definitions[node_index];
      const Edge* edge = input_edge(state, node_index, node.host_copies[copy_index].input_port);
      if (!edge) return invalid("planned host copy has no connected producer");
      for (const HostCopyBinding& mapping : node.planned_host_copies)
        if (mapping.copy_index == copy_index) {
          Status status = scaled_tensor(state.planning->stages[edge->producer],
                                        edge->output,
                                        mapping.producer_tensor,
                                        shape,
                                        target);
          if (is_ok(status)) target.device = Device::host_pinned;
          return status;
        }
      return invalid("planned host copy has no exact source mapping");
    }

    Status add_bytes(planning::Bytes& target,
                     const planning::Bytes& source,
                     std::size_t multiplier = 1) noexcept {
      for (std::pair<std::size_t*, std::size_t> term : {std::pair{&target.device, source.device},
                                                        std::pair{&target.pinned, source.pinned},
                                                        std::pair{&target.host, source.host}}) {
        std::size_t bytes = 0;
        if (!planning::multiply(term.second, multiplier, bytes) ||
            !planning::add(*term.first, bytes, *term.first))
          return invalid("planned concurrent allocation sum overflows");
      }
      return success();
    }

    // Upper bound on the executor's C++ control heap. Before preparation
    // (`prepared` false) the not-yet-built slot vectors are estimated.
    Status runtime_heap_bytes(const State& state,
                              std::size_t slots,
                              bool prepared,
                              std::size_t& output) noexcept {
      std::size_t total = 0;
      const auto count = [&](std::size_t entries, std::size_t width) {
        std::size_t bytes = 0;
        return planning::multiply(entries, width, bytes) && planning::add(total, bytes, total);
      };
      const auto vector = [&](const auto& values) {
        using Value = typename std::decay_t<decltype(values)>::value_type;
        // A vector of pointers stores pointer-sized elements.
        return count(values.capacity(), sizeof(Value));  // NOLINT(bugprone-sizeof-expression)
      };
      const auto future = [&](std::size_t entries, std::size_t width) {
        // New vectors grow only during setup. Reserve a practical two-times
        // element allowance and check the actual capacities before admission.
        std::size_t capacity = 0;
        return planning::multiply(entries, 2, capacity) && count(capacity, width);
      };
      bool valid = count(1, sizeof(State)) && count(1, sizeof(PlanningData)) &&
                   count(1, state.pipeline_heap_bytes) && vector(state.definitions) &&
                   vector(state.models) && vector(state.edges) && vector(state.ingress) &&
                   vector(state.order) && vector(state.stream_leases) && vector(state.streams) &&
                   vector(state.allocator.streams) && vector(state.graphs) &&
                   vector(state.graph_nodes) && vector(state.graph_warmed);
      for (const Ingress& input : state.ingress)
        valid = valid && vector(input.capacity.tensors) && vector(input.offsets);
      const PlanningData& plan = *state.planning;
      valid = valid && vector(plan.stages) && vector(plan.models) && vector(plan.units) &&
              vector(plan.contributions);
      for (const Node* node : state.definitions) {
        valid = valid && count(1, sizeof(Node)) && vector(node->original_inputs) &&
                vector(node->original_outputs) && vector(node->original_models) &&
                vector(node->bindings) && vector(node->capacities) && vector(node->host_copies) &&
                vector(node->host_copy_indices) && vector(node->planned_host_copies);
        for (const Capacity& capacity : node->capacities) valid = valid && vector(capacity.tensors);
      }
      for (const PlannedModel& model : plan.models) {
        valid = valid && count(1, sizeof(OwnedModel)) && vector(model.requirements) &&
                vector(model.private_allocations);
        if (prepared)
          valid = valid && vector(model.scratch) && vector(model.scratch_uses);
        else if (model.chosen_bytes) {
          const std::size_t leases =
              model.selected.policy == ScratchPolicy::shared_serialized ? 1 : slots;
          valid = valid && future(leases, sizeof(Tensor)) && future(leases, sizeof(ModelUseTail));
        }
      }
      for (const PlannedStage& stage : plan.stages) {
        valid = valid && vector(stage.discovery_models) && vector(stage.axes) &&
                vector(stage.private_allocations) && vector(stage.maximum_outputs);
        for (const std::vector<TensorSpec>& tensors : stage.maximum_outputs)
          valid = valid && vector(tensors);
      }
      if (prepared) {
        valid = valid && vector(state.slots) && vector(state.host_queue);
        for (const Slot& slot : state.slots) {
          valid = valid && vector(slot.nodes) && vector(slot.external) && vector(slot.ingress);
          for (const NodeRuntime& node : slot.nodes) {
            valid = valid && vector(node.outputs) && vector(node.inputs) &&
                    vector(node.host_views) && vector(node.host_targets);
            for (const Message& message : node.outputs) valid = valid && vector(message.tensors);
          }
        }
      } else {
        valid = valid && future(slots, sizeof(Slot)) &&
                future(plan.options.host_queue_depth ? plan.options.host_queue_depth
                                                     : std::min<std::size_t>(2, slots),
                       sizeof(NodeRuntime*));
        for (std::size_t slot = 0; slot < slots; ++slot) {
          valid = valid && future(state.definitions.size(), sizeof(NodeRuntime)) &&
                  future(state.allocator.streams.size(), sizeof(ExternalUse)) &&
                  future(state.ingress.size(), sizeof(Message));
          for (const Node* node : state.definitions) {
            valid =
                valid && future(node->capacities.size(), sizeof(Message)) &&
                future(static_cast<std::size_t>(node->info.input_count), sizeof(MessageView)) &&
                future(static_cast<std::size_t>(node->info.input_count), sizeof(AllocationLease)) &&
                future(node->host_copies.size(), sizeof(Tensor));
            for (const Capacity& capacity : node->capacities)
              valid = valid && future(capacity.tensors.size(), sizeof(Tensor));
          }
        }
      }
      if (!valid) return invalid("bounded runtime heap reservation overflows");
      output = total;
      return success();
    }

    // The per-slot bytes of one stage at a block shape: its output PODs and
    // tensors, host-stage input views and host-copy targets. job receives the
    // host bytes one queued job of the stage holds.
    Status stage_slot_bytes(State& state,
                            std::size_t i,
                            PlanShape shape,
                            planning::Bytes& slot_bytes,
                            std::size_t& job) noexcept {
      const PlannedStage& stage = state.planning->stages[i];
      const Node& node = *stage.definition;
      Status status = success();
      for (std::size_t port = 0; port < node.capacities.size(); ++port) {
        if (node.capacities[port].disabled) continue;
        status = planning::charge(slot_bytes,
                                  Device::host,
                                  std::max<std::size_t>(1, node.capacities[port].bytes));
        if (!is_ok(status)) return status;
        for (std::size_t tensor = 0; tensor < stage.maximum_outputs[port].size(); ++tensor) {
          TensorSpec spec;
          status = scaled_tensor(stage, port, tensor, shape, spec);
          std::size_t bytes = 0;
          if (is_ok(status)) status = planning::tensor_bytes(spec, bytes);
          if (is_ok(status)) status = planning::charge(slot_bytes, spec.device, bytes);
          if (!is_ok(status)) return status;
        }
      }
      if (node.info.capabilities & kHostStage)
        for (std::size_t port = 0; port < static_cast<std::size_t>(node.info.input_count); ++port) {
          std::size_t bytes = 0;
          if (!input_bytes(state, i, port, bytes)) continue;
          status = planning::charge(slot_bytes, Device::host, std::max<std::size_t>(1, bytes));
          std::size_t rounded = 0;
          if (is_ok(status)) status = planning::rounded(std::max<std::size_t>(1, bytes), rounded);
          if (!is_ok(status)) return status;
          if (!planning::add(job, rounded, job)) return invalid("planned host job overflows");
        }
      for (std::size_t copy = 0; copy < node.host_copies.size(); ++copy) {
        TensorSpec target;
        status = selected_copy(state, i, copy, shape, target);
        std::size_t bytes = 0, rounded = 0;
        if (is_ok(status)) status = planning::tensor_bytes(target, bytes);
        if (is_ok(status)) status = planning::charge(slot_bytes, target.device, bytes);
        if (is_ok(status)) status = planning::rounded(bytes, rounded);
        if (!is_ok(status)) return status;
        if (!planning::add(job, rounded, job)) return invalid("planned host job overflows");
      }
      return success();
    }

    // Charge one model's call workspace leases and private allocations at a
    // block shape to required, and record its contribution row.
    Status charge_model(PlanningData& plan,
                        std::size_t i,
                        PlanShape shape,
                        std::size_t slots,
                        planning::Bytes& required) noexcept {
      PlannedModel& model = plan.models[i];
      const WorkspaceRequirements& workspace = model.selected;
      const std::size_t leases = workspace.policy == ScratchPolicy::shared_serialized ? 1 : slots;
      std::size_t bytes = 0;
      Status status = planning::rounded(model.chosen_bytes, bytes);
      if (!is_ok(status) || !planning::multiply(bytes, leases, bytes) ||
          !planning::add(required.device, bytes, required.device))
        return is_ok(status) ? invalid("model workspace sum overflows") : status;
      // A planning model's private allocations, once at this shape, as for a stage.
      planning::Bytes private_bytes;
      for (const AllocationScale& allocation : model.private_allocations) {
        std::size_t allocation_bytes = 0;
        status = planning::affine(allocation.fixed_bytes,
                                  allocation.per_window_bytes,
                                  allocation.per_transmission_bytes,
                                  shape,
                                  allocation_bytes);
        if (is_ok(status))
          status = planning::charge(private_bytes, allocation.device, allocation_bytes);
        if (!is_ok(status)) return status;
      }
      status = add_bytes(required, private_bytes);
      if (!is_ok(status)) return status;
      PlanContribution& row = plan.contributions[plan.stages.size() + i];
      row.selected_private_device = private_bytes.device;
      row.selected_private_pinned = private_bytes.pinned;
      row.selected_private_host = private_bytes.host;
      row.scratch_min = workspace.minimum_bytes;
      row.scratch_chosen = model.chosen_bytes;
      row.scratch_leases = leases;
      row.persistent = workspace.persistent_bytes;
      row.policy = workspace.policy;
      return success();
    }

    // One contribution row's total share at a slot count: resident, private,
    // per-slot, rounded scratch leases and rounded persistent bytes.
    Status contribution_share(const PlanContribution& row,
                              std::size_t slots,
                              planning::Bytes& share) noexcept {
      share = {row.resident_device, row.resident_pinned, row.resident_host};
      Status contribution_status = add_bytes(
          share,
          {row.selected_private_device, row.selected_private_pinned, row.selected_private_host});
      if (is_ok(contribution_status))
        contribution_status =
            add_bytes(share, {row.slot_device, row.slot_pinned, row.slot_host}, slots);
      std::size_t scratch = 0, persistent = 0;
      if (is_ok(contribution_status))
        contribution_status = planning::rounded(row.scratch_chosen, scratch);
      if (is_ok(contribution_status))
        contribution_status = planning::rounded(row.persistent, persistent);
      if (!is_ok(contribution_status)) return contribution_status;
      if (!planning::multiply(scratch, row.scratch_leases, scratch) ||
          !planning::add(share.device, scratch, share.device) ||
          !planning::add(share.device, persistent, share.device))
        return invalid("planned contribution diagnostic overflows");
      return success();
    }

    // The share counted against the failing resource; for none or shared
    // memory, the host, pinned and device total.
    Status resource_share(PlanResource resource,
                          const planning::Bytes& share,
                          std::size_t& size) noexcept {
      switch (resource) {
        case PlanResource::pinned:
          size = share.pinned;
          break;
        case PlanResource::host:
          size = share.host;
          break;
        case PlanResource::total_host:
          if (!planning::add(share.host, share.pinned, size))
            return invalid("planned host diagnostic overflows");
          break;
        case PlanResource::shared_memory:
        case PlanResource::none:
          if (!planning::add(share.host, share.pinned, size) ||
              !planning::add(size, share.device, size))
            return invalid("planned aggregate diagnostic overflows");
          break;
        case PlanResource::device:
          size = share.device;
          break;
      }
      return success();
    }

    // Compute the full working set for one block shape and slot count, record
    // it in plan.report and set `fits` when every budget holds.
    Status evaluate_candidate(State& state,
                              PlanShape shape,
                              std::size_t slots,
                              bool& fits) noexcept {
      PlanningData& plan = *state.planning;
      planning::Bytes required{plan.resident_device, plan.resident_pinned, plan.resident_host};
      std::size_t maximum_job = 0;
      for (std::size_t i = 0; i < plan.stages.size(); ++i) {
        const PlannedStage& stage = plan.stages[i];
        const Node& node = *stage.definition;
        planning::Bytes slot_bytes, private_bytes;
        std::size_t job = 0;
        Status status = stage_slot_bytes(state, i, shape, slot_bytes, job);
        if (!is_ok(status)) return status;
        maximum_job = std::max(maximum_job, job);
        for (const AllocationScale& allocation : stage.private_allocations) {
          std::size_t bytes = 0;
          status = planning::affine(allocation.fixed_bytes,
                                    allocation.per_window_bytes,
                                    allocation.per_transmission_bytes,
                                    shape,
                                    bytes);
          if (is_ok(status)) status = planning::charge(private_bytes, allocation.device, bytes);
          if (!is_ok(status)) return status;
        }
        status = add_bytes(required, slot_bytes, slots);
        if (is_ok(status)) status = add_bytes(required, private_bytes);
        if (!is_ok(status)) return status;
        const std::size_t leases =
            node.info.workspace.policy == ScratchPolicy::shared_serialized ? 1 : slots;
        std::size_t scratch = 0, persistent = 0;
        status = planning::rounded(stage.chosen_workspace, scratch);
        if (is_ok(status))
          status = planning::rounded(node.info.workspace.persistent_bytes, persistent);
        if (!is_ok(status) || !planning::multiply(scratch, leases, scratch) ||
            !planning::add(required.device, scratch, required.device) ||
            !planning::add(required.device, persistent, required.device))
          return is_ok(status) ? invalid("stage workspace sum overflows") : status;
        PlanContribution& row = plan.contributions[i];
        row.selected_private_device = private_bytes.device;
        row.selected_private_pinned = private_bytes.pinned;
        row.selected_private_host = private_bytes.host;
        row.slot_device = slot_bytes.device;
        row.slot_pinned = slot_bytes.pinned;
        row.slot_host = slot_bytes.host;
        row.scratch_min = node.info.workspace.minimum_bytes;
        row.scratch_chosen = stage.chosen_workspace;
        row.scratch_leases = leases;
        row.persistent = node.info.workspace.persistent_bytes;
        row.policy = node.info.workspace.policy;
      }

      for (std::size_t i = 0; i < plan.models.size(); ++i) {
        const Status status = charge_model(plan, i, shape, slots, required);
        if (!is_ok(status)) return status;
      }
      for (const Ingress& input : state.ingress) {
        planning::Bytes one;
        Status status =
            planning::charge(one, Device::host, std::max<std::size_t>(1, input.capacity.bytes));
        if (is_ok(status)) status = add_bytes(required, one, slots);
        if (!is_ok(status)) return status;
      }

      PlanReport report = plan.report;
      report.shape = shape;
      report.slots = slots;
      report.completed_queue_depth = plan.options.completed_queue_depth
                                         ? plan.options.completed_queue_depth
                                         : std::min<std::size_t>(2, slots);
      report.host_queue_depth = plan.options.host_queue_depth ? plan.options.host_queue_depth
                                                              : std::min<std::size_t>(2, slots);
      report.host_queue_bytes = state.overlap_options.host_queue_bytes;
      report.device_required = required.device;
      report.pinned_required = required.pinned;
      report.host_required = required.host;
      std::size_t control_heap = 0;
      Status heap_status = runtime_heap_bytes(state, slots, false, control_heap);
      if (!is_ok(heap_status)) return heap_status;
      plan.control_heap_reservation = control_heap;
      if (!planning::add(required.host, required.pinned, report.total_host_required) ||
          !planning::add(report.total_host_required, control_heap, report.total_host_required) ||
          !planning::add(report.total_host_required,
                         required.device,
                         report.shared_memory_required))
        return invalid("planned aggregate budget sum overflows");

      report.shortfall = 0;
      report.failure_resource = PlanResource::none;
      auto limit = [&](std::size_t needed, std::size_t allowed, PlanResource resource) {
        if (needed > allowed && needed - allowed > report.shortfall) {
          report.shortfall = needed - allowed;
          report.failure_resource = resource;
        }
      };
      limit(required.device, report.device_budget, PlanResource::device);
      limit(required.pinned, report.pinned_budget, PlanResource::pinned);
      limit(required.host, report.host_budget, PlanResource::host);
      limit(report.total_host_required, report.total_host_budget, PlanResource::total_host);
      if (plan.integrated_memory)
        limit(report.shared_memory_required, plan.shared_limit, PlanResource::shared_memory);
      if (maximum_job > report.host_queue_bytes)
        limit(maximum_job, report.host_queue_bytes, PlanResource::total_host);
      fits = report.shortfall == 0 && report.completed_queue_depth <= slots &&
             report.host_queue_depth <= slots;
      if (state.graph_options.enabled) {
        std::size_t graph_stages = 0;
        for (const Node* node : state.definitions)
          graph_stages +=
              static_cast<std::size_t>((node->info.capabilities & kGraphCapturable) != 0);
        fits &= graph_stages <= state.graph_options.maximum_cached_graphs / slots;
      }
      report.below_efficiency_floor = shape.windows < plan.options.efficiency_windows;

      std::size_t largest = 0;
      report.largest_node = report.largest_model = kNoPlanParticipant;
      plan.alone_over_budget = kNoPlanParticipant;
      for (const PlanContribution& row : plan.contributions) {
        planning::Bytes share;
        const Status share_status = contribution_share(row, slots, share);
        if (!is_ok(share_status)) return share_status;
        if (plan.alone_over_budget == kNoPlanParticipant && row.node < plan.stages.size() &&
            plan.stages[row.node].budget_message && share.device > report.device_budget) {
          plan.alone_over_budget = row.node;
          plan.alone_share = share.device;
        }
        std::size_t size = 0;
        const Status size_status = resource_share(report.failure_resource, share, size);
        if (!is_ok(size_status)) return size_status;
        if (size > largest) {
          largest = size;
          report.largest_node = row.node;
          report.largest_model = row.model;
        }
      }
      if ((report.failure_resource == PlanResource::total_host ||
           report.failure_resource == PlanResource::shared_memory) &&
          control_heap > largest)
        report.largest_node = report.largest_model = kNoPlanParticipant;
      plan.report = report;
      return success();
    }
  }  // namespace
}  // namespace curf::executor_detail

namespace curf::executor_detail {
  Status planning_prepare_model(State& state, std::size_t index) noexcept {
    const Status prior = state.setup_status();
    if (!is_ok(prior)) return prior;
    if (index >= state.models.size()) return invalid("prepared model index is absent");
    OwnedModel& model = *state.models[index];
    planning::Bytes before;
    if (state.planning) {
      Status status = pool_bytes(state, before);
      if (!is_ok(status)) return status;
    }
    model.attempted = true;
    state.allocator.preparing_model = model.handle.object;
    Status status = state.setup_status(model.handle.object->prepare(state.run));
    state.allocator.preparing_model = nullptr;
    if (!is_ok(status) || !state.planning) return status;
    status = sync_setup(state);
    if (!is_ok(status)) return status;
    planning::Bytes after;
    status = pool_bytes(state, after);
    if (!is_ok(status)) return status;
    if (after.device < before.device || after.pinned < before.pinned || after.host < before.host)
      return invalid("model setup reduced another resident allocation");
    PlanContribution& row = state.planning->contributions[state.definitions.size() + index];
    row.resident_device = after.device - before.device;
    row.resident_pinned = after.pinned - before.pinned;
    row.resident_host = after.host - before.host;
    const PlannedModel& saved = state.planning->models[index];
    for (std::int32_t windows = 1; windows < static_cast<std::int32_t>(saved.requirements.size());
         ++windows)
      if (!planning::same_workspace(model.handle.object->workspace_requirements(windows),
                                    saved.requirements[static_cast<std::size_t>(windows)]))
        return invalid("model workspace declaration changed during prepare");
    return success();
  }

  bool planning_defers_prepare(const State& state, std::size_t index) noexcept {
    return state.planning && index < state.planning->models.size() &&
           (state.planning->models[index].participant != nullptr);
  }

  // Prepare the planning models after select_shape. Their memory is what
  // they declared, so their prepare must not add pool storage the plan did
  // not count.
  Status planning_prepare_deferred(State& state) noexcept {
    if (!state.planning) return success();
    for (std::size_t index = 0; index < state.planning->models.size(); ++index) {
      if (!planning_defers_prepare(state, index)) continue;
      planning::Bytes before, after;
      Status status = pool_bytes(state, before);
      if (is_ok(status)) status = planning_prepare_model(state, index);
      if (is_ok(status)) status = pool_bytes(state, after);
      if (!is_ok(status)) return status;
      if (after.device != before.device || after.pinned != before.pinned ||
          after.host != before.host)
        return invalid(
            "a planning model allocated pool storage in prepare; declare it as a private "
            "allocation instead");
    }
    return success();
  }

  namespace {
    // The collection span is int64 and may cover many bounded execution
    // blocks. The 512-window stage limit belongs to each block, not this span.
    // Natural-unit vector capacity is charged by runtime_heap_bytes; ordinary
    // allocation failures are translated by the surrounding planning guard.
    Status read_units(State& state, std::int32_t& unit) {
      PlanningData& plan = *state.planning;
      const PlanningOptions& options = plan.options;
      if (options.first_window < 0 || options.window_count < 0)
        return invalid("planned collection span is invalid");
      // Several timelines (for example PD pulses and FMCW chirps over one
      // collection) are planned together when they declare identical units.
      std::vector<ITimeline*> timelines;
      for (const OwnedModel* model : state.models)
        if (auto* candidate = dynamic_cast<ITimeline*>(model->handle.object))
          if (std::find(timelines.begin(), timelines.end(), candidate) == timelines.end())
            timelines.push_back(candidate);
      ITimeline* timeline = timelines.empty() ? nullptr : timelines.front();
      std::int64_t count = options.window_count;
      if (!count && timeline) count = timeline->total_windows();
      if (count <= 0 || options.first_window > std::numeric_limits<std::int64_t>::max() - count)
        return failure(StatusCode::not_supported,
                       "planning needs a positive representable collection");
      if (!timeline) {
        if (options.natural_unit_windows <= 0 || count % options.natural_unit_windows)
          return invalid("timeline-free planning needs explicit complete natural units");
        unit = options.natural_unit_windows;
        for (std::int64_t from = options.first_window; from < options.first_window + count;
             from += unit) {
          if (plan.units.size() == plan.units.max_size())
            return failure(StatusCode::work_limit,
                           "natural-unit storage exceeds vector representation");
          plan.units.push_back({from, unit});
        }
      } else {
        std::int64_t from = options.first_window;
        const std::int64_t end = from + count;
        while (from < end) {
          TimelineUnit value{};
          for (ITimeline* other : timelines) {
            TimelineUnit unit_value{};
            std::int32_t returned = 0;
            Status status = state.observe_status(other->units(from, 1, &unit_value, &returned));
            if (!is_ok(status)) return status;
            if (returned != 1 || unit_value.first_window != from || unit_value.windows <= 0 ||
                unit_value.windows > end - from)
              return failure(StatusCode::not_supported,
                             "timeline units do not cover the collection");
            if (other != timeline && unit_value.windows != value.windows)
              return failure(StatusCode::not_supported,
                             "planned timelines declare different units");
            value = unit_value;
          }
          if (plan.units.empty()) unit = value.windows;
          if (unit != value.windows)
            return failure(StatusCode::not_supported, "automatic planning needs uniform units");
          if (plan.units.size() == plan.units.max_size())
            return failure(StatusCode::work_limit,
                           "natural-unit storage exceeds vector representation");
          plan.units.push_back(value);
          from += value.windows;
        }
        if (options.natural_unit_windows && options.natural_unit_windows != unit)
          return invalid("declared natural unit differs from the actual timeline");
      }
      // Bound in the wide collection type before narrowing to the block type.
      plan.maximum_windows =
          static_cast<std::int32_t>(std::min<std::int64_t>(plan.maximum_windows, count));
      plan.collection_windows = count;
      if (plan.options.pulses_per_block > plan.maximum_windows)
        return invalid("explicit block size exceeds the planned collection");
      return success();
    }

    // Re-read a stage's planning info after discovery. Fixed capabilities must
    // not change; the axis rows may lower the maximum block size.
    Status read_stage_profile(State& state, PlannedStage& stage) {
      PlanningStageInfo info;
      Status status = state.observe_status(stage.participant->planning_info(info));
      if (!is_ok(status)) return status;
      status = validate_profile_rows(stage, info);
      if (!is_ok(status)) return status;
      const PlanningStageInfo& cold = stage.cold;
      if (info.maximum_windows != cold.maximum_windows || info.partitions != cold.partitions ||
          info.model_contexts != cold.model_contexts ||
          info.device_ceiling != cold.device_ceiling ||
          info.pinned_ceiling != cold.pinned_ceiling || info.host_ceiling != cold.host_ceiling ||
          info.discovery_model_count != stage.discovery_models.size() ||
          (info.discovery_model_count && !info.discovery_models) || info.private_count > 4096 ||
          (info.private_count && !info.private_allocations) || (info.axis_count && !info.axes))
        return invalid("post-discovery planning capabilities changed");
      for (std::size_t i = 0; i < stage.discovery_models.size(); ++i)
        if (info.discovery_models[i] != stage.discovery_models[i])
          return invalid("post-discovery model identities changed");
      stage.budget_message = info.budget_message;
      std::size_t axes_bound = 0;
      for (const std::vector<TensorSpec>& port : stage.maximum_outputs)
        for (const TensorSpec& tensor : port)
          if (!planning::add(axes_bound, tensor.rank, axes_bound))
            return invalid("planned axis count overflows");
      if (info.axis_count > axes_bound) return invalid("too many planning axis declarations");
      for (std::size_t i = 0; i < info.axis_count; ++i) {
        const AxisScale& axis = info.axes[i];
        if (axis.port >= stage.maximum_outputs.size() ||
            axis.tensor >= stage.maximum_outputs[axis.port].size() ||
            axis.axis >= stage.maximum_outputs[axis.port][axis.tensor].rank || axis.fixed < 0 ||
            axis.per_window < 0 || axis.per_transmission < 0)
          return invalid("planning axis does not identify an authored dimension");
        for (const AxisScale& prior : stage.axes)
          if (prior.port == axis.port && prior.tensor == axis.tensor && prior.axis == axis.axis)
            return invalid("duplicate planning axis declaration");
        stage.axes.push_back(axis);
        const auto base = static_cast<std::size_t>(axis.fixed);
        std::size_t slope = 0;
        if (!planning::add(static_cast<std::size_t>(axis.per_window),
                           static_cast<std::size_t>(axis.per_transmission),
                           slope))
          return invalid("planned axis maximum calculation overflows");
        const std::int64_t maximum = stage.maximum_outputs[axis.port][axis.tensor].shape[axis.axis];
        if (maximum < 0 || base > static_cast<std::size_t>(maximum))
          return invalid("planned fixed axis exceeds its authored maximum");
        if (slope) {
          const std::size_t allowed = (static_cast<std::size_t>(maximum) - base) / slope;
          state.planning->maximum_windows = static_cast<std::int32_t>(
              std::min<std::size_t>(state.planning->maximum_windows, allowed));
        }
      }
      for (std::size_t i = 0; i < info.private_count; ++i) {
        const AllocationScale& allocation = info.private_allocations[i];
        if (allocation.device != Device::cuda && allocation.device != Device::host &&
            allocation.device != Device::host_pinned)
          return invalid("unsupported private planned allocation category");
        stage.private_allocations.push_back(allocation);
      }
      return success();
    }

    // Automatic block sizes: whole units from the first multiple of unit at or
    // above the efficiency floor down to unit, then the unit's other divisors.
    void automatic_block_sizes(std::int32_t floor,
                               std::int32_t unit,
                               std::int32_t maximum,
                               std::vector<std::int32_t>& candidates) {
      std::int32_t start = unit;
      while (start < floor && start <= maximum - unit) start += unit;
      if (start <= maximum && start >= floor)
        for (std::int32_t windows = start; windows >= unit; windows -= unit)
          candidates.push_back(windows);
      for (std::int32_t windows = std::min(maximum, unit); windows > 0; --windows)
        if (unit % windows == 0 &&
            std::find(candidates.begin(), candidates.end(), windows) == candidates.end())
          candidates.push_back(windows);
    }

    // Reset every stage to its minimum workspace. Returns false when a stage
    // that cannot be repartitioned refuses this block size, and records the
    // first such stage in whole_stage.
    bool reset_stage_workspaces(PlanningData& plan,
                                std::int32_t windows,
                                std::size_t& whole_stage) {
      bool partitions = true;
      for (std::size_t index = 0; index < plan.stages.size(); ++index) {
        PlannedStage& stage = plan.stages[index];
        stage.chosen_workspace = stage.definition->info.workspace.minimum_bytes;
        if (!stage.cold.partitions && windows != plan.maximum_windows) {
          if (partitions && whole_stage == kNoPlanParticipant) whole_stage = index;
          partitions = false;
        }
      }
      return partitions;
    }

    // Select each model's workspace for this block size, widened by the final
    // shorter block. Returns false when that block changes the policy or the
    // persistent size.
    bool select_model_workspaces(PlanningData& plan, std::int32_t windows) {
      for (PlannedModel& model : plan.models) {
        model.selected = model.requirements[static_cast<std::size_t>(windows)];
        const std::int64_t remainder = plan.collection_windows % windows;
        if (remainder) {
          const WorkspaceRequirements& tail =
              model.requirements[static_cast<std::size_t>(remainder)];
          if (tail.policy != model.selected.policy ||
              tail.persistent_bytes != model.selected.persistent_bytes)
            return false;
          model.selected.minimum_bytes = std::max(model.selected.minimum_bytes, tail.minimum_bytes);
          model.selected.preferred_bytes =
              std::max(model.selected.preferred_bytes, tail.preferred_bytes);
        }
        model.chosen_bytes = model.selected.minimum_bytes;
      }
      return true;
    }

    // Grow each stage and then each model workspace toward its preferred size
    // by binary search, keeping the largest size at which the plan still fits.
    Status grow_workspaces(State& state, PlanShape shape, std::size_t slots) {
      PlanningData& plan = *state.planning;
      auto preferred = [&](std::size_t& selected, std::size_t target) -> Status {
        std::size_t low = selected, high = target;
        while (low < high) {
          const std::size_t middle = low + (high - low) / 2 + (high - low) % 2;
          selected = middle;
          bool possible = false;
          const Status checked = evaluate_candidate(state, shape, slots, possible);
          if (!is_ok(checked)) return checked;
          if (possible)
            low = middle;
          else
            high = middle - 1;
        }
        selected = low;
        return success();
      };
      for (PlannedStage& stage : plan.stages) {
        const Status status =
            preferred(stage.chosen_workspace, stage.definition->info.workspace.preferred_bytes);
        if (!is_ok(status)) return status;
      }
      for (PlannedModel& model : plan.models) {
        const Status status = preferred(model.chosen_bytes, model.selected.preferred_bytes);
        if (!is_ok(status)) return status;
      }
      return success();
    }

    // The smallest-shortfall candidate's refusal. The text keeps the
    // historical prefix so scripts that match it still do.
    Status working_set_failure(PlanningData& plan) {
      if (plan.report.failure_resource == PlanResource::none)
        return work_limit(
            "minimum working set does not fit the checked plan budgets (no candidate block "
            "size fits the block count, queue depth and graph cache limits)");
      // Blocks that hear earlier transmissions also name their transmit rows,
      // which grow the plan beyond what the window count explains.
      char demand[128];
      if (plan.report.shape.transmissions != plan.report.shape.windows)
        std::snprintf(demand,
                      sizeof(demand),
                      "the closest plan (%d windows and %d transmit rows per block, %zu in flight)",
                      static_cast<int>(plan.report.shape.windows),
                      static_cast<int>(plan.report.shape.transmissions),
                      plan.report.slots);
      else
        std::snprintf(demand,
                      sizeof(demand),
                      "the closest plan (%d windows per block, %zu in flight)",
                      static_cast<int>(plan.report.shape.windows),
                      plan.report.slots);
      return budget_refusal(plan,
                            "minimum working set does not fit the checked plan budgets",
                            demand);
    }

    // Every candidate block size differed from the maximum that a stage
    // which cannot be repartitioned requires, so no budget was evaluated.
    Status whole_stage_failure(PlanningData& plan, std::size_t whole_stage, std::int32_t unit) {
      const char* type = plan.stages[whole_stage].definition->info.type_name;
      const int bound = static_cast<int>(plan.maximum_windows);
      if (plan.options.pulses_per_block)
        std::snprintf(plan.budget_failure,
                      sizeof(plan.budget_failure),
                      "no block size satisfies the %d-window bound: stage %zu (%s) cannot be "
                      "repartitioned, so every block must hold exactly %d windows, and "
                      "pulses_per_block is %d",
                      bound,
                      whole_stage,
                      type ? type : "unnamed",
                      bound,
                      static_cast<int>(plan.options.pulses_per_block));
      else
        std::snprintf(plan.budget_failure,
                      sizeof(plan.budget_failure),
                      "no block size satisfies the %d-window bound: stage %zu (%s) cannot be "
                      "repartitioned, so every block must hold exactly %d windows, and blocks "
                      "are whole multiples or divisors of the %d-window natural unit",
                      bound,
                      whole_stage,
                      type ? type : "unnamed",
                      bound,
                      static_cast<int>(unit));
      return work_limit(plan.budget_failure);
    }

    // The most source transmit rows of any block when the collection is split
    // into blocks of `windows` receive windows (the last one may be shorter).
    Status partition_transmissions(const State& state,
                                   std::int32_t windows,
                                   std::int32_t& out) noexcept {
      const PlanningData& plan = *state.planning;
      out = 0;
      for (std::int64_t offset = 0; offset < plan.collection_windows; offset += windows) {
        const auto count = static_cast<std::int32_t>(
            std::min<std::int64_t>(windows, plan.collection_windows - offset));
        std::int32_t rows = 0;
        const Status status =
            planning_block_transmissions(state, plan.options.first_window + offset, count, rows);
        if (!is_ok(status)) return status;
        out = std::max(out, rows);
      }
      return success();
    }

    // Try block sizes (explicit, else from the efficiency floor down in whole
    // units, then unit divisors) and slot counts (3, 2, 1) until one fits; then
    // grow each workspace toward its preferred size by binary search. Without
    // a fit, report the candidate with the smallest shortfall.
    Status choose_candidate(State& state, std::int32_t unit) {
      PlanningData& plan = *state.planning;
      // The latency bound lowers the plan's maximum exactly as an authored
      // maximum_windows does, so stages that cannot be repartitioned see it.
      if (plan.options.latency_budget_ns) {
        const std::int64_t bound =
            plan.options.latency_budget_ns / plan.options.maximum_window_interval_ns;
        if (bound <= 0) return work_limit("latency budget cannot hold one receive window");
        plan.maximum_windows =
            static_cast<std::int32_t>(std::min<std::int64_t>(plan.maximum_windows, bound));
      }
      const std::int32_t maximum = plan.maximum_windows;

      // A block that hears earlier transmissions has more transmit rows than
      // windows, and how many depends on where the block starts. Only an
      // explicit block size is planned then.
      bool lookback = false;
      std::int32_t first_window_tx = 0;
      Status history = planning_block_transmissions(state,
                                                    plan.options.first_window,
                                                    1,
                                                    first_window_tx,
                                                    &lookback);
      if (!is_ok(history)) return history;
      if (lookback && !plan.options.pulses_per_block)
        return failure(StatusCode::not_supported,
                       "a timeline with a look-back needs an explicit block size; set "
                       "execution.memory_plan.pulses_per_block");

      std::vector<std::int32_t> candidates;
      if (plan.options.pulses_per_block) {
        if (plan.options.pulses_per_block > maximum)
          return work_limit("explicit block size exceeds the latency limit");
        candidates.push_back(plan.options.pulses_per_block);
      } else
        automatic_block_sizes(plan.options.efficiency_windows, unit, maximum, candidates);

      PlanReport budget_failure{};
      std::size_t budget_alone = kNoPlanParticipant, budget_alone_share = 0;
      bool have_budget_failure = false, evaluated = false;
      std::size_t whole_stage = kNoPlanParticipant;  // First stage that refused a block size.
      for (const std::int32_t windows : candidates) {
        const auto blocks = static_cast<std::size_t>(
            plan.collection_windows / windows +
            static_cast<std::int64_t>(plan.collection_windows % windows != 0));
        if (blocks > plan.options.maximum_blocks ||
            blocks - 1 > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max() -
                                                    plan.options.first_block_index))
          continue;
        std::int32_t transmissions = windows;
        if (lookback || first_window_tx > 1) {
          history = partition_transmissions(state, windows, transmissions);
          if (!is_ok(history)) return history;
        }
        for (std::size_t slots = plan.options.blocks_in_flight ? plan.options.blocks_in_flight
                                 : state.overlap               ? 3
                                                               : 1;
             slots > 0;
             slots = plan.options.blocks_in_flight ? 0 : slots - 1) {
          if (!state.overlap && slots != 1) return invalid("OneSlot planning needs one slot");
          if (plan.options.completed_queue_depth > slots || plan.options.host_queue_depth > slots)
            continue;
          if (!reset_stage_workspaces(plan, windows, whole_stage)) continue;
          if (!select_model_workspaces(plan, windows)) continue;
          const PlanShape shape{windows, transmissions};
          bool fits = false;
          evaluated = true;
          Status status = evaluate_candidate(state, shape, slots, fits);
          if (!is_ok(status)) return status;
          if (fits) {
            status = grow_workspaces(state, shape, slots);
            if (!is_ok(status)) return status;
            return evaluate_candidate(state, shape, slots, fits);
          }
          if (plan.report.shortfall &&
              (!have_budget_failure || plan.report.shortfall < budget_failure.shortfall)) {
            budget_failure = plan.report;
            budget_alone = plan.alone_over_budget;
            budget_alone_share = plan.alone_share;
            have_budget_failure = true;
          }
        }
      }
      if (!evaluated && whole_stage < plan.stages.size())
        return whole_stage_failure(plan, whole_stage, unit);
      if (have_budget_failure) {
        plan.report = budget_failure;
        // A stage that cannot fit even alone says what it needs. Its own count
        // is its allocations; the planner's share adds pool rounding, output
        // slots and scratch, so both are reported. The text is copied into
        // planner storage while the stage is alive.
        if (budget_alone < plan.stages.size()) {
          std::snprintf(plan.budget_failure,
                        sizeof(plan.budget_failure),
                        "%s (planned share %zu device bytes, device budget %zu bytes); raise %s",
                        plan.stages[budget_alone].budget_message,
                        budget_alone_share,
                        budget_failure.device_budget,
                        device_budget_key(plan));
          return work_limit(plan.budget_failure);
        }
        return working_set_failure(plan);
      }
      return work_limit(
          "minimum working set does not fit the checked plan budgets (no candidate block size "
          "fits the block count, queue depth and graph cache limits)");
    }
  }  // namespace

  Status planning_block_transmissions(const State& state,
                                      std::int64_t first,
                                      std::int32_t count,
                                      std::int32_t& out,
                                      bool* lookback) noexcept {
    out = count;
    if (lookback) *lookback = false;
    for (const OwnedModel* model : state.models) {
      const auto* timeline = dynamic_cast<const ITimeline*>(model->handle.object);
      if (!timeline) continue;
      if (lookback) {
        TimelineDescription description{};
        const Status described = timeline->describe(description);
        if (!is_ok(described)) return described;
        *lookback = *lookback || description.lookback_s != 0;
      }
      std::int32_t rows = 0;
      const Status status = timeline->transmit_count(first, count, rows);
      if (!is_ok(status)) return status;
      out = std::max(out, rows);
    }
    return success();
  }

  Status planning_discover_and_select(State& state) noexcept {
    if (!state.planning) return success();
    return planning_guard([&]() -> Status {
      PlanningData& plan = *state.planning;
      std::int32_t unit = 0;
      Status status = read_units(state, unit);
      if (!is_ok(status)) return status;
      // Planning models discover first, in model order (bound models before
      // the models that bind them), then re-declare their allocations.
      for (std::size_t index = 0; index < plan.models.size(); ++index) {
        PlannedModel& model = plan.models[index];
        if (!model.participant) continue;
        planning::Bytes before;
        status = pool_bytes(state, before);
        if (!is_ok(status)) return status;
        status = state.setup_status(model.participant->discover(state.run));
        if (!is_ok(status)) return status;
        status = sync_setup(state);
        if (!is_ok(status)) return status;
        planning::Bytes after;
        status = pool_bytes(state, after);
        if (!is_ok(status)) return status;
        if (after.device < before.device || after.pinned < before.pinned ||
            after.host < before.host)
          return invalid("discovery reduced another resident allocation");
        PlanContribution& row = plan.contributions[plan.stages.size() + index];
        row.resident_device = after.device - before.device;
        row.resident_pinned = after.pinned - before.pinned;
        row.resident_host = after.host - before.host;
        status = read_model_profile(state, model);
        if (!is_ok(status)) return status;
      }
      for (const std::size_t index : state.order) {
        PlannedStage& stage = plan.stages[index];
        planning::Bytes before;
        status = pool_bytes(state, before);
        if (!is_ok(status)) return status;
        state.allocator.primary = stage.definition->stream_index;
        stage.discovery_attempted = stage.definition->discovery_attempted = true;
        status = state.setup_status(stage.participant->discover(state.run));
        if (!is_ok(status)) return status;
        status = sync_setup(state);
        if (!is_ok(status)) return status;
        planning::Bytes after;
        status = pool_bytes(state, after);
        if (!is_ok(status)) return status;
        if (after.device < before.device || after.pinned < before.pinned ||
            after.host < before.host)
          return invalid("discovery reduced another resident allocation");
        PlanContribution& row = plan.contributions[index];
        row.resident_device = after.device - before.device;
        row.resident_pinned = after.pinned - before.pinned;
        row.resident_host = after.host - before.host;
        status = read_stage_profile(state, stage);
        if (!is_ok(status)) return status;
      }

      planning::Bytes resident;
      status = pool_bytes(state, resident);
      if (!is_ok(status)) return status;
      plan.resident_device = resident.device;
      plan.resident_pinned = resident.pinned;
      plan.resident_host = resident.host;

      if (!plan.maximum_windows || plan.options.pulses_per_block > plan.maximum_windows)
        return invalid("no selected block fits the authored tensor capacities");
      status = choose_candidate(state, unit);
      if (!is_ok(status)) return status;

      // Fix the chosen shape in every stage and scale its output and host-copy
      // capacities to it.
      for (std::size_t stage_index = 0; stage_index < plan.stages.size(); ++stage_index) {
        PlannedStage& stage = plan.stages[stage_index];
        const Status prior = state.setup_status();
        if (!is_ok(prior)) return prior;
        status = state.setup_status(stage.participant->select_shape(plan.report.shape));
        if (!is_ok(status)) return status;
        for (std::size_t port = 0; port < stage.maximum_outputs.size(); ++port)
          for (std::size_t tensor = 0; tensor < stage.maximum_outputs[port].size(); ++tensor) {
            TensorSpec spec;
            status = scaled_tensor(stage, port, tensor, plan.report.shape, spec);
            if (!is_ok(status)) return status;
            stage.definition->capacities[port].tensors[tensor] = spec;
          }
      }
      for (PlannedModel& model : plan.models) {
        if (!model.participant) continue;
        const Status prior = state.setup_status();
        if (!is_ok(prior)) return prior;
        status = state.setup_status(model.participant->select_shape(plan.report.shape));
        if (!is_ok(status)) return status;
      }
      for (std::size_t stage_index = 0; stage_index < plan.stages.size(); ++stage_index)
        for (std::size_t copy = 0; copy < plan.stages[stage_index].definition->host_copies.size();
             ++copy) {
          TensorSpec target;
          status = selected_copy(state, stage_index, copy, plan.report.shape, target);
          if (!is_ok(status)) return status;
          plan.stages[stage_index].definition->host_copies[copy].target = target;
        }

      state.overlap_options.blocks_in_flight = plan.report.slots;
      state.overlap_options.completed_queue_depth = plan.report.completed_queue_depth;
      state.overlap_options.host_queue_depth = plan.report.host_queue_depth;
      state.overlap_options.maximum_windows_per_block = plan.report.shape.windows;
      state.allocator.primary = 0;
      return success();
    });
  }

  Status planning_allocate_scratch(State& state) noexcept {
    if (!state.planning) return success();
    return planning_guard([&]() -> Status {
      for (PlannedModel& model : state.planning->models) {
        if (!model.chosen_bytes) continue;
        const std::size_t count = model.selected.policy == ScratchPolicy::shared_serialized
                                      ? std::size_t{1}
                                      : state.slots.size();
        model.scratch.resize(count);
        model.scratch_uses.resize(count);
        for (std::size_t i = 0; i < count; ++i) {
          Status status = allocate_workspace(state,
                                             model.chosen_bytes,
                                             state.streams.front(),
                                             model.scratch[i]);
          if (is_ok(status))
            status = state.observe_status(
                Event::create(state.options.device, model.scratch_uses[i].event));
          if (!is_ok(status)) return status;
        }
      }
      return success();
    });
  }

  Status planning_check_storage(State& state) noexcept {
    if (!state.planning) return success();
    planning::Bytes actual;
    Status status = pool_bytes(state, actual);
    if (!is_ok(status)) return status;
    PlanReport& expected = state.planning->report;
    if (actual.device > expected.device_required || actual.pinned > expected.pinned_required ||
        actual.host > expected.host_required)
      return invalid("actual prepare storage exceeds its declared memory plan");

    std::size_t heap = 0, host_total = 0, shared_total = 0;
    status = runtime_heap_bytes(state, state.slots.size(), true, heap);
    if (!is_ok(status)) return status;
    if (heap > state.planning->control_heap_reservation)
      return invalid("actual runtime control capacity exceeds its planned reservation");
    if (!planning::add(actual.host, actual.pinned, host_total) ||
        !planning::add(host_total, heap, host_total) ||
        !planning::add(host_total, actual.device, shared_total))
      return invalid("actual prepared memory sum overflows");
    if (host_total > expected.total_host_budget ||
        (state.planning->integrated_memory && shared_total > state.planning->shared_limit))
      return work_limit("actual prepared runtime storage exceeds the aggregate budget");
    expected.device_reserved = actual.device;
    expected.pinned_reserved = actual.pinned;
    expected.host_reserved = actual.host;
    return success();
  }
}  // namespace curf::executor_detail

namespace curf {
  namespace {
    Status read_plan(const std::shared_ptr<executor_detail::State>& state,
                     PlanReport& output) noexcept {
      if (!state) return invalid("executor is not prepared");
      executor_detail::Operation operation(state);
      if (!operation.acquired) return work_limit("executor operation is active");
      if (!state->planning)
        return failure(StatusCode::not_supported, "executor has no automatic memory plan");
      output = state->planning->report;
      return success();
    }

    // Whether the prepared plan runs a collection of `windows` windows from its first window
    // as blocks of the selected shape (the last one shorter), and with `apply` admit those
    // blocks from now on. Only the plan's collection count changes: the shape, the slots, the
    // workspaces and every allocation stay.
    Status plan_collection(const std::shared_ptr<executor_detail::State>& state,
                           std::int64_t windows,
                           bool apply) noexcept {
      using namespace executor_detail;
      if (!state) return invalid("executor is not prepared");
      Operation operation(state);
      if (!operation.acquired) return work_limit("executor operation is active");
      if (state->closed) return invalid("executor is closed");
      if (!is_ok(state->fault)) return state->fault;
      if (!state->planning)
        return failure(StatusCode::not_supported,
                       "a collection of another window count needs an automatic memory plan");
      bool idle = (state->queue_count == 0u) && (state->dispatched == nullptr);
      for (const Slot& slot : state->slots) idle = idle && !(slot.active && slot.unread);
      if (!idle) return invalid("the collection's window count changes on a quiescent executor");
      PlanningData& plan = *state->planning;
      const std::int32_t shape = plan.report.shape.windows;
      const std::int64_t first = plan.options.first_window;
      if (shape <= 0 || windows < 1 || first > std::numeric_limits<std::int64_t>::max() - windows)
        return invalid("the collection's window span is not representable");
      for (const PlannedStage& stage : plan.stages)
        if (!stage.cold.partitions)
          return failure(StatusCode::not_supported,
                         "a stage that cannot be repartitioned keeps the planned window count");
      // Blocks that hear earlier transmissions were sized for the transmit rows of the
      // prepared partition, which another count changes.
      if (plan.report.shape.transmissions != shape)
        return failure(StatusCode::not_supported,
                       "a plan whose blocks hear earlier transmissions keeps its window count");
      const auto blocks = static_cast<std::uint64_t>(
          windows / shape + static_cast<std::int64_t>(windows % shape != 0));
      if (blocks > plan.options.maximum_blocks ||
          blocks - 1 > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max() -
                                                  plan.options.first_block_index))
        return failure(StatusCode::not_supported,
                       "the collection needs more blocks than the plan allows");
      // The declared natural unit holds for the new count as prepare checked it (read_units):
      // without a timeline the collection is whole units; with one, the declaration equals
      // the timeline's unit, which is taken to be the whole collection, as the shipped
      // timeline declares it. A timeline of another unit is refused here and rebuilt.
      if (const std::int64_t declared = plan.options.natural_unit_windows; declared > 0) {
        bool timeline = false;
        for (const OwnedModel* model : state->models)
          timeline = timeline || dynamic_cast<ITimeline*>(model->handle.object) != nullptr;
        if (timeline ? windows != declared : windows % declared != 0)
          return failure(StatusCode::not_supported,
                         "the declared natural unit does not fit the collection");
      }
      // A final shorter block runs in each model's selected workspace.
      const std::int64_t remainder = windows % shape;
      if (remainder)
        for (const PlannedModel& model : plan.models) {
          if (static_cast<std::size_t>(remainder) >= model.requirements.size())
            return failure(StatusCode::not_supported,
                           "a model has no workspace requirement for the final block");
          const WorkspaceRequirements& tail =
              model.requirements[static_cast<std::size_t>(remainder)];
          if (tail.policy != model.selected.policy ||
              tail.persistent_bytes != model.selected.persistent_bytes ||
              tail.minimum_bytes > model.chosen_bytes)
            return failure(StatusCode::not_supported,
                           "a model's workspace does not fit the collection's final block");
        }
      if (apply) {
        plan.collection_windows = windows;
        plan.options.window_count = windows;
      }
      return success();
    }

    Status read_contribution(const std::shared_ptr<executor_detail::State>& state,
                             std::size_t index,
                             PlanContribution& output) noexcept {
      if (!state) return invalid("executor is not prepared");
      executor_detail::Operation operation(state);
      if (!operation.acquired) return work_limit("executor operation is active");
      if (!state->planning || index >= state->planning->contributions.size())
        return invalid("plan contribution index is absent");
      output = state->planning->contributions[index];
      return success();
    }
  }  // namespace

  Status QueuedExecutor::plan_report(PlanReport& output) const noexcept {
    return read_plan(state_, output);
  }

  Status QueuedExecutor::check_collection_windows(std::int64_t windows) noexcept {
    return plan_collection(state_, windows, false);
  }

  Status QueuedExecutor::set_collection_windows(std::int64_t windows) noexcept {
    return plan_collection(state_, windows, true);
  }

  Status OneSlotExecutor::plan_report(PlanReport& output) const noexcept {
    return read_plan(state_, output);
  }

  std::size_t QueuedExecutor::plan_contribution_count() const noexcept {
    return state_ && state_->planning ? state_->planning->contributions.size() : 0;
  }

  std::size_t OneSlotExecutor::plan_contribution_count() const noexcept {
    return state_ && state_->planning ? state_->planning->contributions.size() : 0;
  }

  Status QueuedExecutor::plan_contribution(std::size_t index,
                                           PlanContribution& output) const noexcept {
    return read_contribution(state_, index, output);
  }

  Status OneSlotExecutor::plan_contribution(std::size_t index,
                                            PlanContribution& output) const noexcept {
    return read_contribution(state_, index, output);
  }
}  // namespace curf

namespace curf::executor_detail {
  // Reject a setup allocation that would push actual pool use plus the
  // control heap past any budget, recording the shortfall in the report.
  Status planning_preflight_allocation(State& state, Device device, std::size_t bytes) noexcept {
    const Status prior = state.setup_status();
    if (!is_ok(prior)) return prior;
    if (!state.planning) return success();
    PlanningData& plan = *state.planning;
    planning::Bytes actual;
    Status status = pool_bytes(state, actual);
    if (!is_ok(status)) return status;
    status = planning::charge(actual, device, bytes);
    if (!is_ok(status)) return status;
    std::size_t heap = 0;
    status = runtime_heap_bytes(state,
                                state.slots.empty() ? 1 : state.slots.size(),
                                !state.slots.empty(),
                                heap);
    if (!is_ok(status)) return status;
    heap = std::max(heap, plan.control_heap_reservation);
    std::size_t host = 0, shared = 0;
    if (!planning::add(actual.host, actual.pinned, host) || !planning::add(host, heap, host) ||
        !planning::add(host, actual.device, shared))
      return invalid("cold setup memory reservation overflows");
    auto reject = [&](std::size_t needed, std::size_t allowed, PlanResource resource) {
      if (needed <= allowed) return false;
      plan.report.device_required = actual.device;
      plan.report.pinned_required = actual.pinned;
      plan.report.host_required = actual.host;
      plan.report.total_host_required = host;
      plan.report.shared_memory_required = shared;
      plan.report.shortfall = needed - allowed;
      plan.report.failure_resource = resource;
      return true;
    };
    if (reject(actual.device, state.options.device_budget_bytes, PlanResource::device) ||
        reject(actual.pinned, state.options.pinned_budget_bytes, PlanResource::pinned) ||
        reject(actual.host, state.options.host_budget_bytes, PlanResource::host) ||
        reject(host, plan.total_host_limit, PlanResource::total_host) ||
        (plan.integrated_memory && reject(shared, plan.shared_limit, PlanResource::shared_memory)))
      return budget_refusal(plan,
                            "cold setup allocation exceeds the aggregate memory budget",
                            "cold setup");
    return success();
  }
}  // namespace curf::executor_detail
