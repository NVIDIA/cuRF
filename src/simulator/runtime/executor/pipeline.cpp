// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Pipeline graph construction and executor preparation.
 *
 * Pipeline validates and owns stage/model handles, edges and external inputs,
 * then seals into a topological order. prepare_impl() turns a sealed pipeline
 * into an executor State: configure stages, create streams and pools, allocate
 * per-slot messages and workspaces, and prepare models and stages.
 */
#include <algorithm>
#include <new>

#include "internal.hpp"

namespace curf::executor_detail {
  void* PreparedAllocator::allocate(std::size_t bytes, cudaStream_t stream) noexcept {
    if (!pool || sealed) return nullptr;
    if (owner && !is_ok(owner->setup_status())) return nullptr;
    if (owner &&
        !is_ok(owner->observe_setup(planning_preflight_allocation(*owner, Device::cuda, bytes))))
      return nullptr;

    void* result = pool->allocate(bytes, stream);
    const Status status = pool->last_status();
    // observe_setup records the failure in setup_fault and returns its argument.
    if (owner) static_cast<void>(owner->observe_setup(status));
    return result;
  }

  void PreparedAllocator::deallocate(void* pointer,
                                     std::size_t bytes,
                                     cudaStream_t stream) noexcept {
    if (!pool) return;
    pool->deallocate(pointer, bytes, stream);
    // observe_setup records the failure in setup_fault and returns its argument.
    if (owner) static_cast<void>(owner->observe_setup(pool->last_status()));
  }
}  // namespace curf::executor_detail

namespace curf {
  namespace {

    // After a stage's configure: require that configuration did not change
    // the metadata add() validated, then keep the configured reuse policy.
    Status configured_stage(executor_detail::Node& definition) noexcept {
      const StageInfo actual = definition.handle.object->info();
      const StageInfo& prior = definition.info;
      if (!actual.type_name || std::strcmp(actual.type_name, prior.type_name) != 0 ||
          actual.input_count != prior.input_count || actual.output_count != prior.output_count ||
          actual.model_count != prior.model_count || actual.capabilities != prior.capabilities ||
          actual.workspace.minimum_bytes != prior.workspace.minimum_bytes ||
          actual.workspace.preferred_bytes != prior.workspace.preferred_bytes ||
          actual.workspace.persistent_bytes != prior.workspace.persistent_bytes ||
          actual.workspace.policy != prior.workspace.policy || actual.reuse > prior.reuse)
        return invalid("configured stage metadata changed");
      // These metadata arrays are part of the unchanged stage definition.
      for (unsigned direction = 0; direction < 2; ++direction) {
        const PortInfo* ports = direction ? actual.outputs : actual.inputs;
        const std::vector<PortInfo>& original =
            direction ? definition.original_outputs : definition.original_inputs;
        if (!original.empty() && !ports) return invalid("configured stage ports are absent");
        for (std::size_t port = 0; port < original.size(); ++port)
          if (!ports[port].name || std::strcmp(ports[port].name, original[port].name) != 0 ||
              ports[port].contract != original[port].contract ||
              ports[port].optional != original[port].optional)
            return invalid("configured stage ports changed");
      }
      if (actual.model_count && !actual.models)
        return invalid("configured stage models are absent");
      for (std::int32_t slot = 0; slot < actual.model_count; ++slot) {
        const ModelSlotInfo& configured = actual.models[slot];
        const ModelSlotInfo& original = definition.original_models[slot];
        if (!configured.name || !configured.interface_id ||
            std::strcmp(configured.name, original.name) != 0 ||
            std::strcmp(configured.interface_id, original.interface_id) != 0 ||
            configured.interface_major != original.interface_major ||
            configured.interface_minor != original.interface_minor ||
            configured.required_capabilities != original.required_capabilities ||
            configured.optional != original.optional || configured.repeated != original.repeated)
          return invalid("configured stage model slots changed");
      }
      definition.info.reuse = actual.reuse;
      return success();
    }

    // After every stage's configure: require that a model's metadata did not
    // change, then keep the configured model metadata.
    Status configured_model(executor_detail::OwnedModel& model) noexcept {
      const ModelInfo actual = model.handle.object->info();
      const ModelInfo& prior = model.info;
      if (!actual.type_name || !actual.interface_id ||
          std::strcmp(actual.type_name, prior.type_name) != 0 ||
          std::strcmp(actual.interface_id, prior.interface_id) != 0 ||
          actual.interface_major != prior.interface_major ||
          actual.interface_minor != prior.interface_minor ||
          actual.capabilities != prior.capabilities || actual.reuse > prior.reuse)
        return invalid("configured model metadata changed");
      model.info = actual;
      return success();
    }

    // Validate a stage's metadata against its node definition: counts, port and
    // model-slot metadata, attachment count, and that a disabled truth policy
    // can omit every truth output and input.
    Status check_stage_metadata(const StageInfo& info,
                                const NodeDefinition& definition,
                                bool truth_enabled,
                                bool truth_controllable) noexcept {
      if (!info.type_name || info.input_count < 0 || info.output_count < 0 ||
          info.model_count < 0 || info.input_count > 256 || info.output_count > 256 ||
          info.model_count > 256 || (info.input_count && !info.inputs) ||
          (info.output_count && !info.outputs) || (info.model_count && !info.models) ||
          definition.output_count != static_cast<std::size_t>(info.output_count) ||
          (definition.host_copy_count && !(info.capabilities & kHostStage)) ||
          info.workspace.preferred_bytes < info.workspace.minimum_bytes ||
          info.workspace.policy > ScratchPolicy::shared_serialized ||
          info.reuse > ReusePolicy::gpu_complete)
        return invalid("invalid stage metadata");
      for (std::pair<const PortInfo*, std::int32_t> direction :
           {std::pair{info.inputs, info.input_count}, std::pair{info.outputs, info.output_count}})
        for (std::int32_t port = 0; port < direction.second; ++port)
          if (!direction.first[port].name || !direction.first[port].contract.id ||
              !direction.first[port].contract.major)
            return invalid("invalid port metadata");
      // Only a repeated slot takes more than one attachment.
      bool repeated = false;
      for (std::int32_t slot = 0; slot < info.model_count; ++slot) {
        if (!info.models[slot].name || !info.models[slot].interface_id ||
            !info.models[slot].interface_major)
          return invalid("invalid model slot metadata");
        repeated |= info.models[slot].repeated;
      }
      if (!repeated && definition.model_count > static_cast<std::size_t>(info.model_count))
        return invalid("invalid stage metadata");
      if (!truth_enabled) {
        for (std::int32_t port = 0; port < info.output_count; ++port)
          if (info.outputs[port].contract == kTruthRecordId &&
              (!truth_controllable || !info.outputs[port].optional))
            return invalid("truth is disabled but producer cannot omit TruthRecord");
        for (std::int32_t port = 0; port < info.input_count; ++port)
          if (info.inputs[port].contract == kTruthRecordId && !info.inputs[port].optional)
            return invalid("truth is disabled but consumer requires TruthRecord");
      }
      return success();
    }

    // Copy each output's declared capacity, checked against the pipeline
    // limits; a truth output under a disabled truth policy gets none.
    Status copy_output_capacities(const NodeDefinition& definition,
                                  const StageInfo& info,
                                  bool truth_enabled,
                                  const PipelineLimits& limits,
                                  std::vector<executor_detail::Capacity>& capacities) {
      for (std::size_t i = 0; i < definition.output_count; ++i) {
        if (!truth_enabled && info.outputs[i].contract == kTruthRecordId) {
          capacities.push_back({0, {}, true});
          continue;
        }
        const OutputCapacity& capacity = definition.outputs[i];
        if (capacity.view_bytes > limits.maximum_view_bytes ||
            capacity.tensor_count > limits.maximum_tensors_per_port ||
            (capacity.tensor_count && !capacity.tensors))
          return invalid("invalid output capacity");
        executor_detail::Capacity copy{capacity.view_bytes, {}};
        for (std::size_t j = 0; j < capacity.tensor_count; ++j)
          copy.tensors.push_back(capacity.tensors[j]);
        capacities.push_back(std::move(copy));
      }
      return success();
    }
  }  // namespace

  Status prepare_tensor(const RunContext& run,
                        DType dtype,
                        Device device,
                        std::span<const std::int64_t> shape,
                        Tensor& output) noexcept {
    using namespace executor_detail;
    auto* allocator = dynamic_cast<PreparedAllocator*>(run.alloc);
    if (!allocator) return failure(StatusCode::not_supported, "foreign setup allocator");
    const auto observed = [&](Status value) {
      return allocator->owner ? allocator->owner->observe_setup(value) : value;
    };
    if (allocator->sealed) return work_limit("setup tensor allocation is closed");
    if (allocator->owner) {
      const Status status = allocator->owner->setup_status();
      if (!is_ok(status)) return status;
    }
    if (allocator->primary >= allocator->streams.size() ||
        allocator->streams[allocator->primary].device_id() != run.device)
      return observed(invalid("setup stream or device is unavailable"));

    MemoryPool* pool = device == Device::cuda          ? allocator->pool
                       : device == Device::host_pinned ? allocator->pinned
                       : device == Device::host        ? allocator->host
                                                       : nullptr;
    if (!pool)
      return observed(failure(StatusCode::not_supported, "unsupported setup memory category"));
    if (allocator->owner && allocator->owner->planning) {
      TensorLayout layout;
      Status status = dense_layout(dtype, shape, layout);
      if (is_ok(status))
        status = planning_preflight_allocation(*allocator->owner, device, layout.bytes);
      if (!is_ok(status)) return observed(status);
    }

    Tensor candidate;
    Status status =
        Tensor::allocate(*pool, dtype, shape, allocator->streams[allocator->primary], candidate);
    status = observed(status);
    if (!is_ok(status)) return status;
    status = observed(register_tensor(candidate, allocator->streams));
    if (!is_ok(status)) return status;
    output = std::move(candidate);
    return success();
  }

  Status prepare_stream(const RunContext& run, Stream& output) noexcept {
    auto* allocator = dynamic_cast<executor_detail::PreparedAllocator*>(run.alloc);
    if (!allocator) return failure(StatusCode::not_supported, "foreign setup allocator");
    if (allocator->sealed) return work_limit("setup stream access is closed");
    if (allocator->owner) {
      const Status status = allocator->owner->setup_status();
      if (!is_ok(status)) return status;
    }
    if (allocator->primary >= allocator->streams.size() ||
        allocator->streams[allocator->primary].device_id() != run.device)
      return invalid("setup stream or device is unavailable");
    output = allocator->streams[allocator->primary];
    return success();
  }

  Status prepare_pool_stats(const RunContext& run, Device device, PoolStats& output) noexcept {
    auto* allocator = dynamic_cast<executor_detail::PreparedAllocator*>(run.alloc);
    if (!allocator) return failure(StatusCode::not_supported, "foreign setup allocator");
    if (allocator->sealed) return work_limit("setup pool access is closed");
    if (allocator->owner) {
      const Status status = allocator->owner->setup_status();
      if (!is_ok(status)) return status;
    }
    if (allocator->streams.empty() || allocator->streams.front().device_id() != run.device)
      return invalid("setup stream or device is unavailable");

    const MemoryPool* pool = device == Device::cuda          ? allocator->pool
                             : device == Device::host_pinned ? allocator->pinned
                             : device == Device::host        ? allocator->host
                                                             : nullptr;
    if (!pool) return failure(StatusCode::not_supported, "unsupported setup memory category");
    const Status before = pool->last_status();
    if (!is_ok(before)) return allocator->owner ? allocator->owner->observe_setup(before) : before;
    const PoolStats value = pool->stats();
    const Status status = pool->last_status();
    if (!is_ok(status)) return allocator->owner ? allocator->owner->observe_setup(status) : status;
    output = value;
    return success();
  }

  struct Pipeline::Impl {
    PipelineLimits limits;
    std::vector<std::unique_ptr<executor_detail::Node>> nodes;
    std::vector<std::unique_ptr<executor_detail::OwnedModel>> models;
    std::vector<executor_detail::Edge> edges;
    std::vector<executor_detail::Ingress> ingress;
    std::vector<std::size_t> order;
    bool sealed = false, prepared = false, truth_enabled = true;
  };

  Pipeline::Pipeline(const PipelineLimits& limits) noexcept {
    try {
      impl_ = std::make_shared<Impl>();
      impl_->limits = limits;
    } catch (...) {
      impl_.reset();  // Every member function checks for a missing Impl.
    }
  }

  Pipeline::~Pipeline() = default;

  Status Pipeline::set_truth_enabled(bool enabled) noexcept {
    if (!impl_ || impl_->sealed || !impl_->nodes.empty() || !impl_->models.empty())
      return invalid("truth policy must be selected before adding nodes");
    impl_->truth_enabled = enabled;
    return success();
  }

  Status Pipeline::add_model(ModelObject& model) noexcept {
    using namespace executor_detail;
    if (!impl_) return failure(StatusCode::out_of_memory, "pipeline setup allocation failed");
    if (impl_->sealed || !model.object || !model.factory.destroy || !owner_valid(model.owner))
      return invalid("empty model handle");
    for (const std::unique_ptr<OwnedModel>& owned : impl_->models)
      if (owned->handle.object == model.object) return invalid("model already belongs to pipeline");
    const ModelInfo metadata = model.object->info();
    if (metadata.reuse > ReusePolicy::immutable_model || !metadata.type_name ||
        !metadata.interface_id || !metadata.interface_major)
      return invalid("invalid model metadata");
    if (auto* control = dynamic_cast<ITruthControl*>(model.object)) {
      const Status status = control->set_truth_enabled(impl_->truth_enabled);
      if (!is_ok(status)) return status;
    }

    try {
      auto owned = std::make_unique<OwnedModel>();
      owned->info = metadata;
      impl_->models.reserve(impl_->models.size() + 1);
      owned->handle = model;
      model = {};
      impl_->models.push_back(std::move(owned));
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "model setup allocation failed");
    }
  }

  // Validate the stage, its model attachments, output capacities and host
  // copies completely before any handle is transferred, so a failure leaves
  // every caller handle untouched.
  Status Pipeline::add(const NodeDefinition& definition, std::size_t& index) noexcept {
    using namespace executor_detail;
    if (!impl_) return failure(StatusCode::out_of_memory, "pipeline setup allocation failed");
    if (impl_->sealed || !definition.stage || !definition.stage->object ||
        !definition.stage->factory.destroy || !owner_valid(definition.stage->owner) ||
        !definition.params || (definition.model_count && !definition.models) ||
        (definition.output_count && !definition.outputs) ||
        (definition.host_copy_count && !definition.host_copies))
      return invalid("invalid node definition");
    if (impl_->nodes.size() >= impl_->limits.maximum_nodes)
      return work_limit("pipeline node limit");

    auto* truth_control = dynamic_cast<ITruthControl*>(definition.stage->object);
    if (truth_control) {
      const Status status = truth_control->set_truth_enabled(impl_->truth_enabled);
      if (!is_ok(status)) return status;
    }

    const StageInfo info = definition.stage->object->info();
    const Status metadata_status =
        check_stage_metadata(info, definition, impl_->truth_enabled, truth_control != nullptr);
    if (!is_ok(metadata_status)) return metadata_status;
    for (const std::unique_ptr<Node>& node : impl_->nodes)
      if (node->handle.object == definition.stage->object)
        return invalid("stage already belongs to pipeline");

    try {
      auto node = std::make_unique<Node>();
      node->info = info;
      if (info.input_count)
        node->original_inputs.assign(info.inputs, info.inputs + info.input_count);
      if (info.output_count)
        node->original_outputs.assign(info.outputs, info.outputs + info.output_count);
      if (info.model_count)
        node->original_models.assign(info.models, info.models + info.model_count);
      node->params = definition.params;
      node->stream_index = definition.stream_index;

      // Model attachments: a handle transfers ownership, a shared_model aliases
      // a model the pipeline (or an earlier attachment of this node) owns.
      std::vector<std::unique_ptr<OwnedModel>> acquired;
      for (std::size_t i = 0; i < definition.model_count; ++i) {
        const ModelAttachment& binding = definition.models[i];
        if (binding.slot >= static_cast<std::size_t>(info.model_count) ||
            (binding.handle == nullptr) == (binding.shared_model == nullptr))
          return invalid("invalid model attachment");
        if (!info.models[binding.slot].repeated)
          for (const ModelBinding& prior : node->bindings)
            if (prior.slot == binding.slot) return invalid("duplicate model slot");

        IModel* model = binding.shared_model;
        if (binding.handle) {
          if (!binding.handle->object || !binding.handle->factory.destroy ||
              !owner_valid(binding.handle->owner))
            return invalid("empty model handle");
          model = binding.handle->object;
          for (const std::unique_ptr<OwnedModel>& owned : impl_->models)
            if (owned->handle.object == model)
              return invalid("model must use an explicit shared alias");
          for (std::size_t j = 0; j < i; ++j)
            if (definition.models[j].handle == binding.handle ||
                (definition.models[j].handle && definition.models[j].handle->object == model))
              return invalid("duplicate model transfer");
          acquired.push_back(std::make_unique<OwnedModel>());
          acquired.back()->info = model->info();
        } else {
          bool found = false;
          for (const std::unique_ptr<OwnedModel>& owned : impl_->models)
            found |= owned->handle.object == model;
          // Earlier transfers in this node are validated but not committed yet.
          // Permit their aliases without transferring handles on a later failure.
          for (std::size_t j = 0; j < i; ++j)
            found |= (definition.models[j].handle != nullptr) &&
                     definition.models[j].handle->object == model;
          if (!found) return invalid("shared model is not owned by pipeline");
        }

        if (auto* control = dynamic_cast<ITruthControl*>(model)) {
          const Status status = control->set_truth_enabled(impl_->truth_enabled);
          if (!is_ok(status)) return status;
        }
        const ModelInfo metadata = model->info();
        const ModelSlotInfo& slot = info.models[binding.slot];
        if (metadata.reuse > ReusePolicy::immutable_model || !metadata.type_name ||
            !metadata.interface_id || !metadata.interface_major || !slot.interface_id ||
            !slot.interface_major || std::strcmp(metadata.interface_id, slot.interface_id) != 0 ||
            metadata.interface_major != slot.interface_major ||
            metadata.interface_minor < slot.interface_minor ||
            (metadata.capabilities & slot.required_capabilities) != slot.required_capabilities)
          return invalid("model does not satisfy stage slot");
        node->bindings.push_back({binding.slot, model});
      }

      // A missing slot is unbound; only optional and repeated (empty list) ones may be.
      for (std::int32_t slot = 0; slot < info.model_count; ++slot) {
        bool bound = false;
        for (const ModelBinding& binding : node->bindings)
          bound |= binding.slot == static_cast<std::uint32_t>(slot);
        if (!bound && !info.models[slot].optional && !info.models[slot].repeated)
          return invalid("required model slot is unbound");
      }

      const Status capacities = copy_output_capacities(definition,
                                                       info,
                                                       impl_->truth_enabled,
                                                       impl_->limits,
                                                       node->capacities);
      if (!is_ok(capacities)) return capacities;

      // A host copy into a disabled truth input maps to kNoPlanParticipant.
      if (definition.host_copy_count > impl_->limits.maximum_tensors_per_port)
        return work_limit("host copy field limit");
      for (std::size_t i = 0; i < definition.host_copy_count; ++i) {
        const HostCopySpec& copy = definition.host_copies[i];
        if (copy.input_port >= static_cast<std::size_t>(info.input_count) ||
            copy.tensor_view_offset % alignof(TensorView) != 0 ||
            copy.target.device != Device::host_pinned)
          return invalid("invalid host copy field");
        if (!impl_->truth_enabled && info.inputs[copy.input_port].contract == kTruthRecordId) {
          node->host_copy_indices.push_back(kNoPlanParticipant);
          continue;
        }
        for (const HostCopySpec& prior : node->host_copies)
          if (prior.input_port == copy.input_port &&
              prior.tensor_view_offset == copy.tensor_view_offset)
            return invalid("duplicate host copy field");
        node->host_copy_indices.push_back(node->host_copies.size());
        node->host_copies.push_back(copy);
      }

      // Reserve first so the handle transfers below cannot throw halfway.
      impl_->nodes.reserve(impl_->nodes.size() + 1);
      impl_->models.reserve(impl_->models.size() + acquired.size());
      std::size_t transfer = 0;
      for (std::size_t i = 0; i < definition.model_count; ++i)
        if (definition.models[i].handle) {
          acquired[transfer]->handle = *definition.models[i].handle;
          *definition.models[i].handle = {};
          impl_->models.push_back(std::move(acquired[transfer++]));
        }
      node->handle = *definition.stage;
      *definition.stage = {};
      index = impl_->nodes.size();
      impl_->nodes.push_back(std::move(node));
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "node setup allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "node setup failed");
    }
  }

  Status Pipeline::connect(std::size_t producer,
                           std::size_t output,
                           std::size_t consumer,
                           std::size_t input) noexcept {
    using namespace executor_detail;
    if (!impl_ || impl_->sealed || producer >= impl_->nodes.size() ||
        consumer >= impl_->nodes.size() ||
        output >= static_cast<std::size_t>(impl_->nodes[producer]->info.output_count) ||
        input >= static_cast<std::size_t>(impl_->nodes[consumer]->info.input_count))
      return invalid("invalid edge index");
    if (impl_->nodes[producer]->info.outputs[output].contract !=
        impl_->nodes[consumer]->info.inputs[input].contract)
      return invalid("edge contract identity or version differs");
    // A disabled truth output silently leaves an optional consumer unconnected.
    if (impl_->nodes[producer]->capacities[output].disabled)
      return impl_->nodes[consumer]->info.inputs[input].optional
                 ? success()
                 : invalid("truth is disabled but consumer requires TruthRecord");
    for (const Edge& edge : impl_->edges)
      if (edge.consumer == consumer && edge.input == input)
        return invalid("input already connected");
    for (const Ingress& ingress : impl_->ingress)
      if (ingress.node == consumer && ingress.port == input)
        return invalid("input is externally bound");
    if (impl_->edges.size() >= impl_->limits.maximum_edges)
      return work_limit("pipeline edge limit");

    try {
      impl_->edges.push_back({producer, output, consumer, input});
      return success();
    } catch (...) {
      return failure(StatusCode::out_of_memory, "edge setup allocation failed");
    }
  }

  Status Pipeline::expose_input(std::size_t node,
                                std::size_t port,
                                const InputCapacity& capacity) noexcept {
    using namespace executor_detail;
    if (!impl_ || impl_->sealed || node >= impl_->nodes.size() ||
        port >= static_cast<std::size_t>(impl_->nodes[node]->info.input_count) ||
        capacity.view_bytes > impl_->limits.maximum_view_bytes ||
        capacity.tensor_count > impl_->limits.maximum_tensors_per_port ||
        capacity.tensor_count > 256 ||
        (capacity.tensor_count && (!capacity.tensors || !capacity.tensor_view_offsets)))
      return invalid("invalid external input");
    if (!impl_->truth_enabled && impl_->nodes[node]->info.inputs[port].contract == kTruthRecordId)
      return invalid("truth is disabled; external TruthRecord input is unavailable");
    for (const Edge& edge : impl_->edges)
      if (edge.consumer == node && edge.input == port) return invalid("input already connected");
    for (const Ingress& input : impl_->ingress)
      if (input.node == node && input.port == port) return invalid("duplicate external input");

    try {
      Capacity copy{capacity.view_bytes, {}};
      if (capacity.tensor_count)
        copy.tensors.assign(capacity.tensors, capacity.tensors + capacity.tensor_count);
      for (const TensorSpec& tensor : copy.tensors) {
        if (tensor.rank > kMaxTensorRank ||
            (tensor.device != Device::cuda && tensor.device != Device::host &&
             tensor.device != Device::host_pinned))
          return invalid("invalid external tensor capacity");
        TensorLayout layout;
        Status status = dense_layout(tensor.dtype,
                                     std::span<const std::int64_t>(tensor.shape, tensor.rank),
                                     layout);
        if (!is_ok(status)) return status;
      }

      // Each offset names a whole, aligned TensorView inside the POD.
      std::vector<std::size_t> offsets;
      for (std::size_t i = 0; i < capacity.tensor_count; ++i) {
        const std::size_t offset = capacity.tensor_view_offsets[i];
        if (offset % alignof(TensorView) || offset > capacity.view_bytes ||
            sizeof(TensorView) > capacity.view_bytes - offset)
          return invalid("external tensor offset exceeds the POD");
        if (std::find(offsets.begin(), offsets.end(), offset) != offsets.end())
          return invalid("duplicate external tensor offset");
        offsets.push_back(offset);
      }
      impl_->ingress.push_back({node, port, std::move(copy), std::move(offsets)});
      return success();
    } catch (...) {
      return failure(StatusCode::out_of_memory, "external input setup failed");
    }
  }

  // Bindings index authored host copies; copies dropped for disabled truth
  // are skipped and the rest are renumbered to active copy indices.
  Status Pipeline::plan_host_copies(std::size_t node_index,
                                    const HostCopyBinding* bindings,
                                    std::size_t count) noexcept {
    using namespace executor_detail;
    if (!impl_ || impl_->sealed || node_index >= impl_->nodes.size() || (count && !bindings))
      return invalid("invalid planned host-copy bindings");
    Node& node = *impl_->nodes[node_index];
    if (!node.planned_host_copies.empty() || count != node.host_copy_indices.size() ||
        count > impl_->limits.maximum_tensors_per_port)
      return invalid("planned host copies need one exact binding per copy");
    for (std::size_t i = 0; i < count; ++i) {
      if (bindings[i].copy_index >= node.host_copy_indices.size() ||
          bindings[i].producer_tensor >= impl_->limits.maximum_tensors_per_port)
        return invalid("planned host-copy binding is out of range");
      for (std::size_t j = 0; j < i; ++j)
        if (bindings[j].copy_index == bindings[i].copy_index)
          return invalid("duplicate planned host-copy binding");
    }

    try {
      std::vector<HostCopyBinding> active;
      for (std::size_t i = 0; i < count; ++i) {
        const std::size_t mapped = node.host_copy_indices[bindings[i].copy_index];
        if (mapped != kNoPlanParticipant) active.push_back({mapped, bindings[i].producer_tensor});
      }
      node.planned_host_copies = std::move(active);
      return success();
    } catch (...) {
      return failure(StatusCode::out_of_memory, "planned host-copy setup allocation failed");
    }
  }

  // Check planned host-copy sources and required inputs, then order the
  // nodes topologically (Kahn's algorithm); a leftover node means a cycle.
  Status Pipeline::seal() noexcept {
    using namespace executor_detail;
    if (!impl_) return invalid("empty pipeline");
    if (impl_->sealed) return success();

    try {
      std::vector<std::size_t> indegree(impl_->nodes.size(), 0), order;
      for (std::size_t node_index = 0; node_index < impl_->nodes.size(); ++node_index) {
        const Node& node = *impl_->nodes[node_index];
        for (const HostCopyBinding& binding : node.planned_host_copies) {
          const HostCopySpec& copy = node.host_copies[binding.copy_index];
          const Edge* source = nullptr;
          for (const Edge& edge : impl_->edges)
            if (edge.consumer == node_index && edge.input == copy.input_port) source = &edge;
          if (!source) return invalid("planned host copy needs a connected producer");
          const std::vector<TensorSpec>& tensors =
              impl_->nodes[source->producer]->capacities[source->output].tensors;
          if (binding.producer_tensor >= tensors.size())
            return invalid("planned host-copy source tensor is absent");
          const TensorSpec& tensor = tensors[binding.producer_tensor];
          if (tensor.device != Device::cuda || tensor.dtype != copy.target.dtype ||
              tensor.rank != copy.target.rank || tensor.rank > kMaxTensorRank)
            return invalid("planned host-copy source type differs");
          for (std::size_t axis = 0; axis < tensor.rank; ++axis)
            if (tensor.shape[axis] != copy.target.shape[axis])
              return invalid("planned host-copy source shape differs");
        }
        for (std::size_t port = 0;
             port < static_cast<std::size_t>(impl_->nodes[node_index]->info.input_count);
             ++port) {
          bool connected = false;
          for (const Edge& edge : impl_->edges)
            connected |= edge.consumer == node_index && edge.input == port;
          for (const Ingress& input : impl_->ingress)
            connected |= input.node == node_index && input.port == port;
          if (!connected && !impl_->nodes[node_index]->info.inputs[port].optional)
            return invalid("required input is missing");
        }
      }

      for (const Edge& edge : impl_->edges) ++indegree[edge.consumer];
      order.reserve(impl_->nodes.size());
      for (std::size_t node_index = 0; node_index < indegree.size(); ++node_index)
        if (!indegree[node_index]) order.push_back(node_index);
      for (std::size_t i = 0; i < order.size(); ++i)
        for (const Edge& edge : impl_->edges)
          if (edge.producer == order[i] && --indegree[edge.consumer] == 0)
            order.push_back(edge.consumer);
      if (order.size() != impl_->nodes.size()) return invalid("pipeline has a cycle");

      impl_->order = std::move(order);
      impl_->sealed = true;
      return success();
    } catch (...) {
      return failure(StatusCode::out_of_memory, "pipeline validation allocation failed");
    }
  }

  bool Pipeline::sealed() const noexcept { return impl_ && impl_->sealed; }

  std::size_t Pipeline::size() const noexcept { return impl_ ? impl_->nodes.size() : 0; }

  Status Pipeline::check_configuration(std::size_t& node) noexcept {
    if (!impl_ || !impl_->sealed || impl_->prepared)
      return invalid("pipeline is not ready for a configuration check");
    // Configure is one-shot, so the checked pipeline is spent.
    impl_->prepared = true;
    for (node = 0; node < impl_->nodes.size(); ++node) {
      executor_detail::Node& definition = *impl_->nodes[node];
      const ModelBindings bindings{definition.bindings.data(), definition.bindings.size()};
      Status status = definition.handle.object->configure(*definition.params, bindings);
      if (is_ok(status)) status = configured_stage(definition);
      if (!is_ok(status)) return status;
    }
    for (const std::unique_ptr<executor_detail::OwnedModel>& model : impl_->models) {
      const Status status = configured_model(*model);
      if (!is_ok(status)) return status;
    }
    return success();
  }

  Status OneSlotExecutor::prepare(Pipeline& pipeline,
                                  const RunContext& run,
                                  const ExecutorOptions& options,
                                  const ContractOwner& scene) noexcept {
    return prepare(pipeline, run, options, scene, GraphOptions{});
  }

  Status OneSlotExecutor::prepare(Pipeline& pipeline,
                                  const RunContext& run,
                                  const ExecutorOptions& options,
                                  const ContractOwner& scene,
                                  const GraphOptions& graphs) noexcept {
    QueuedExecutorOptions setup;
    setup.resources = options;
    setup.blocks_in_flight = setup.completed_queue_depth = setup.host_queue_depth = 1;
    setup.host_queue_bytes = std::numeric_limits<std::size_t>::max();
    return prepare_impl(pipeline, run, setup, scene, false, graphs);
  }

  Status QueuedExecutor::prepare(Pipeline& pipeline,
                                 const RunContext& run,
                                 const QueuedExecutorOptions& options,
                                 const ContractOwner& scene) noexcept {
    return prepare(pipeline, run, options, scene, GraphOptions{});
  }

  Status QueuedExecutor::prepare(Pipeline& pipeline,
                                 const RunContext& run,
                                 const QueuedExecutorOptions& options,
                                 const ContractOwner& scene,
                                 const GraphOptions& graphs) noexcept {
    if (state_) return invalid("executor is already prepared");
    OneSlotExecutor setup;
    Status status = setup.prepare_impl(pipeline, run, options, scene, true, graphs);
    if (is_ok(status)) state_ = std::move(setup.state_);
    return status;
  }

  Status OneSlotExecutor::prepare(Pipeline& pipeline,
                                  const RunContext& run,
                                  const ExecutorOptions& options,
                                  const ContractOwner& scene,
                                  const GraphOptions& graphs,
                                  const PlanningOptions& planning,
                                  PlanReport* failure_report) noexcept {
    QueuedExecutorOptions setup;
    setup.resources = options;
    setup.blocks_in_flight = setup.completed_queue_depth = setup.host_queue_depth = 1;
    setup.host_queue_bytes = std::numeric_limits<std::size_t>::max();
    return prepare_impl(pipeline, run, setup, scene, false, graphs, &planning, failure_report);
  }

  Status QueuedExecutor::prepare(Pipeline& pipeline,
                                 const RunContext& run,
                                 const QueuedExecutorOptions& options,
                                 const ContractOwner& scene,
                                 const GraphOptions& graphs,
                                 const PlanningOptions& planning,
                                 PlanReport* failure_report) noexcept {
    if (state_) return invalid("executor is already prepared");
    OneSlotExecutor setup;
    Status status =
        setup.prepare_impl(pipeline, run, options, scene, true, graphs, &planning, failure_report);
    if (is_ok(status)) state_ = std::move(setup.state_);
    return status;
  }

  namespace {
    // What object configuration and slot allocation read from prepare_impl.
    struct SetupContext {
      executor_detail::State& state;
      const std::vector<std::unique_ptr<executor_detail::Node>>& nodes;
      const ExecutorOptions& options;
      const QueuedExecutorOptions& settings;
      bool overlap;
      bool planning;
    };

    // Record a setup failure in the State and throw it.
    void check_setup(executor_detail::State& state, Status value) {
      value = state.setup_status(value);
      if (!is_ok(value)) throw executor_detail::stable_status(value);
    }

    // Configure every stage and model, then require that configuration did
    // not change the metadata add() validated. Also picks each mutable
    // model's primary stream for its prepare allocations.
    void configure_objects(const SetupContext& setup) {
      using namespace executor_detail;
      State& state = setup.state;
      const ExecutorOptions& options = setup.options;
      const QueuedExecutorOptions& settings = setup.settings;
      const bool overlap = setup.overlap;
      const bool planning = setup.planning;
      for (Node* definition : state.definitions) {
        if (definition->stream_index >= options.stream_capacity)
          throw invalid("stage stream index exceeds capacity");
        NodeRuntime node;
        node.definition = definition;
        node.attempted = true;
        node.definition->attempted = true;
        const ModelBindings bindings{node.definition->bindings.data(),
                                     node.definition->bindings.size()};
        check_setup(state,
                    node.definition->handle.object->configure(*node.definition->params, bindings));

        const Status metadata = configured_stage(*node.definition);
        if (!is_ok(metadata)) throw metadata;
      }

      for (OwnedModel* model : state.models) {
        const Status metadata = configured_model(*model);
        if (!is_ok(metadata)) throw metadata;
        const ModelInfo& actual = model->info;
        if (overlap && !planning) {
          const WorkspaceRequirements workspace =
              model->handle.object->workspace_requirements(settings.maximum_windows_per_block);
          if (workspace.preferred_bytes < workspace.minimum_bytes ||
              workspace.policy > ScratchPolicy::shared_serialized)
            throw invalid("invalid model workspace requirements");
          if (workspace.minimum_bytes || workspace.preferred_bytes || workspace.persistent_bytes)
            throw failure(StatusCode::not_supported,
                          "nonzero model workspace needs an explicit call binding");
        }
        state.allocator.primary = 0;
        if (overlap && actual.reuse != ReusePolicy::immutable_model) {
          std::size_t primary = options.stream_capacity;
          for (const Node* node : state.definitions)
            for (const ModelBinding& binding : node->bindings)
              if (binding.model == model->handle.object) {
                if (primary != options.stream_capacity && primary != node->stream_index)
                  throw invalid("refined mutable model aliases use different prepared streams");
                primary = node->stream_index;
              }
          if (primary != options.stream_capacity) state.allocator.primary = primary;
        }
      }
    }

    // One node of one slot: its output messages, host-stage input views,
    // host-copy targets and workspaces. Shared-serialized scratch and
    // persistent workspace live in slot 0 and are shared by every later slot.
    void allocate_slot_node(const SetupContext& setup,
                            const std::vector<Stream>& all_streams,
                            std::size_t slot_index,
                            std::size_t i) {
      using namespace executor_detail;
      State& state = setup.state;
      const std::vector<std::unique_ptr<Node>>& nodes = setup.nodes;
      const ExecutorOptions& options = setup.options;
      const QueuedExecutorOptions& settings = setup.settings;
      const bool overlap = setup.overlap;
      const bool planning = setup.planning;
      Slot& slot = state.slots[slot_index];
      NodeRuntime& node = slot.nodes[i];
      node.owner = &state;
      node.index = i;
      node.slot = slot_index;
      node.definition = nodes[i].get();
      const Node& definition = *node.definition;
      if (definition.stream_index >= state.streams.size())
        throw invalid("stage stream index exceeds capacity");
      node.stream = state.streams[definition.stream_index];
      check_setup(state, Event::create(options.device, node.fence));
      node.outputs.resize(definition.capacities.size());
      node.inputs.resize(static_cast<std::size_t>(definition.info.input_count));
      node.host_views.resize(node.inputs.size());

      for (std::size_t port = 0; port < definition.capacities.size(); ++port) {
        Message& message = node.outputs[port];
        const Capacity& capacity = definition.capacities[port];
        if (capacity.disabled) continue;
        check_setup(state,
                    state.host.acquire(std::max<std::size_t>(1, capacity.bytes), message.storage));
        message.tensors.resize(capacity.tensors.size());
        for (std::size_t tensor_index = 0; tensor_index < capacity.tensors.size(); ++tensor_index) {
          check_setup(state,
                      allocate_tensor(capacity.tensors[tensor_index],
                                      state.device,
                                      state.pinned,
                                      state.host,
                                      node.stream,
                                      message.tensors[tensor_index]));
          check_setup(state, register_tensor(message.tensors[tensor_index], all_streams));
        }
      }

      // POD bytes reaching an input port from its edge or ingress, else 0.
      auto input_capacity = [&](std::size_t port) -> std::size_t {
        for (const Edge& edge : state.edges)
          if (edge.consumer == i && edge.input == port)
            return nodes[edge.producer]->capacities[edge.output].bytes;
        for (const Ingress& input : state.ingress)
          if (input.node == i && input.port == port) return input.capacity.bytes;
        return 0;
      };
      // Host bytes one queued job of this node holds against host_queue_bytes.
      auto charge = [&](std::size_t bytes) {
        if (bytes > std::numeric_limits<std::size_t>::max() - node.host_charge)
          throw invalid("host job byte charge overflows");
        node.host_charge += bytes;
      };
      if (definition.info.capabilities & kHostStage)
        for (std::size_t port = 0; port < node.inputs.size(); ++port) {
          const std::size_t bytes = input_capacity(port);
          bool connected = false;
          for (const Edge& edge : state.edges)
            connected |= edge.consumer == i && edge.input == port;
          for (const Ingress& input : state.ingress)
            connected |= input.node == i && input.port == port;
          if (!connected) continue;
          check_setup(state,
                      state.host.acquire(std::max<std::size_t>(1, bytes), node.host_views[port]));
          charge(node.host_views[port].capacity_bytes());
        }
      for (const HostCopySpec& copy : definition.host_copies) {
        const std::size_t bytes = input_capacity(copy.input_port);
        if (copy.tensor_view_offset > bytes || sizeof(TensorView) > bytes - copy.tensor_view_offset)
          throw invalid("host copy field exceeds contract storage");
        node.host_targets.emplace_back();
        check_setup(state,
                    allocate_tensor(copy.target,
                                    state.device,
                                    state.pinned,
                                    state.host,
                                    node.stream,
                                    node.host_targets.back()));
        check_setup(state, register_tensor(node.host_targets.back(), all_streams));
        charge(node.host_targets.back().lease().capacity_bytes());
      }
      if (overlap && node.host_charge > settings.host_queue_bytes)
        throw invalid("host job exceeds the queue byte capacity");

      const WorkspaceRequirements workspace = definition.info.workspace;
      auto allocate_workspace = [&](std::size_t bytes, Tensor& target) {
        if (!bytes) return;
        if (bytes > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
          throw invalid("workspace is too large");
        TensorSpec spec{DType::u8, Device::cuda, 1, {static_cast<std::int64_t>(bytes)}};
        check_setup(
            state,
            allocate_tensor(spec, state.device, state.pinned, state.host, node.stream, target));
        check_setup(state, register_tensor(target, all_streams));
      };
      if (slot_index && workspace.policy == ScratchPolicy::shared_serialized)
        node.scratch = state.slots[0].nodes[i].scratch;
      else
        allocate_workspace(
            planning ? state.planning->stages[i].chosen_workspace : workspace.preferred_bytes,
            node.scratch);
      if (slot_index)
        node.persistent = state.slots[0].nodes[i].persistent;
      else
        allocate_workspace(workspace.persistent_bytes, node.persistent);
    }

    // Per slot: external-use fences, ingress PODs, and every node's storage.
    void allocate_slots(const SetupContext& setup, const std::vector<Stream>& all_streams) {
      using namespace executor_detail;
      State& state = setup.state;
      const std::vector<std::unique_ptr<Node>>& nodes = setup.nodes;
      const ExecutorOptions& options = setup.options;
      const QueuedExecutorOptions& settings = setup.settings;
      state.slots.resize(settings.blocks_in_flight);
      state.host_queue.resize(settings.host_queue_depth);
      for (std::size_t slot_index = 0; slot_index < state.slots.size(); ++slot_index) {
        Slot& slot = state.slots[slot_index];
        slot.nodes.resize(nodes.size());
        slot.ingress.resize(state.ingress.size());
        slot.external.resize(all_streams.size());
        for (std::size_t i = 0; i < all_streams.size(); ++i) {
          slot.external[i].stream = all_streams[i];
          check_setup(state, Event::create(options.device, slot.external[i].fence));
        }
        for (std::size_t i = 0; i < slot.ingress.size(); ++i)
          check_setup(state,
                      state.host.acquire(std::max<std::size_t>(1, state.ingress[i].capacity.bytes),
                                         slot.ingress[i].storage));

        for (std::size_t i = 0; i < slot.nodes.size(); ++i)
          allocate_slot_node(setup, all_streams, slot_index, i);
      }
    }

    // Mutable aliases need the same prepared primary, including every bound node.
    void check_mutable_alias_streams(const executor_detail::State& state,
                                     std::size_t stream_capacity) {
      using namespace executor_detail;
      for (OwnedModel* model : state.models) {
        std::size_t primary = stream_capacity;
        for (const NodeRuntime& node : state.slots[0].nodes)
          for (const ModelBinding& binding : node.definition->bindings)
            if (binding.model == model->handle.object) {
              if (primary != stream_capacity && primary != node.definition->stream_index &&
                  model->info.reuse != ReusePolicy::immutable_model)
                throw invalid("mutable model aliases use different prepared streams");
              primary = node.definition->stream_index;
            }
      }
    }
  }  // namespace

  // Preparation order: validate options, build the State, configure stages
  // and models, create streams and pools, allocate slots, prepare models and
  // stages, then fence every slot. With planning, configuration and model
  // persistent storage come first so the planner can size the slots. Any
  // failure shuts the partial State down and reports the first setup fault.
  Status OneSlotExecutor::prepare_impl(Pipeline& pipeline,
                                       const RunContext& run,
                                       const QueuedExecutorOptions& requested,
                                       const ContractOwner& scene,
                                       bool overlap,
                                       const GraphOptions& graphs,
                                       const PlanningOptions* planning,
                                       PlanReport* failure_report) noexcept {
    using namespace executor_detail;
    QueuedExecutorOptions settings = requested;
    if (planning) {
      settings.blocks_in_flight = settings.completed_queue_depth = settings.host_queue_depth = 1;
      settings.maximum_windows_per_block = planning->maximum_windows;
    }
    ExecutorOptions& options = settings.resources;
    if (state_ || !pipeline.impl_ || !pipeline.impl_->sealed || pipeline.impl_->prepared ||
        options.device != run.device ||
        (options.external_stream_count && !options.external_streams) || !options.stream_capacity ||
        options.stream_capacity > 256 ||
        options.external_stream_count > 256 - options.stream_capacity ||
        !settings.blocks_in_flight || settings.blocks_in_flight > 64 ||
        !settings.completed_queue_depth ||
        settings.completed_queue_depth > settings.blocks_in_flight || !settings.host_queue_depth ||
        settings.host_queue_depth > 64 || !settings.host_queue_bytes ||
        (overlap && settings.maximum_windows_per_block <= 0) ||
        (!overlap && !pipeline.impl_->ingress.empty()))
      return invalid("invalid executor preparation");

    std::size_t graph_stages = 0;
    if (graphs.enabled) {
      if (!graphs.maximum_cached_graphs || graphs.maximum_cached_graphs > 256 ||
          !graphs.maximum_nodes_per_graph || graphs.maximum_nodes_per_graph > 16384)
        return invalid("invalid graph cache limits");
      for (const std::unique_ptr<Node>& node : pipeline.impl_->nodes) {
        if (!(node->info.capabilities & kGraphCapturable)) continue;
        if (node->info.capabilities & (kHostStage | kStatefulAcrossBlocks))
          return failure(StatusCode::not_supported, "graph stage is host or stateful");
        ++graph_stages;
      }
      if (!graph_stages)
        return failure(StatusCode::not_supported, "pipeline has no graph-capable stage");
      if (!planning && graph_stages > graphs.maximum_cached_graphs / settings.blocks_in_flight)
        return invalid("graph cache cannot cover every live stage and slot");
    }

    Status status = validate(scene);
    if (!is_ok(status)) return status;
    status = check_work_limits(options.limits, 0, 0, 0);
    if (!is_ok(status)) return status;
    if ((run.scene || run.phases) && !scene.state)
      return invalid("scene/phases require a retained owner");

    std::shared_ptr<State> state;
    try {
      state = std::make_shared<State>();
      state->pipeline = pipeline.impl_;
      if (planning) {
        // The planner charges the shared pipeline's control heap against the
        // host budget.
        std::size_t bytes = sizeof(Pipeline::Impl);
        const auto charge = [&](std::size_t count, std::size_t width) {
          std::size_t amount = 0;
          if (!executor_detail::planning::multiply(count, width, amount) ||
              !executor_detail::planning::add(bytes, amount, bytes))
            throw invalid("pipeline control storage overflows");
        };
        charge(pipeline.impl_->nodes.capacity(),
               sizeof(decltype(pipeline.impl_->nodes)::value_type));
        charge(pipeline.impl_->models.capacity(),
               sizeof(decltype(pipeline.impl_->models)::value_type));
        charge(pipeline.impl_->edges.capacity(), sizeof(Edge));
        charge(pipeline.impl_->ingress.capacity(), sizeof(Ingress));
        charge(pipeline.impl_->order.capacity(), sizeof(std::size_t));
        for (const Ingress& input : pipeline.impl_->ingress) {
          charge(input.capacity.tensors.capacity(), sizeof(TensorSpec));
          charge(input.offsets.capacity(), sizeof(std::size_t));
        }
        state->pipeline_heap_bytes = bytes;
      }
      for (std::unique_ptr<Node>& node : pipeline.impl_->nodes)
        state->definitions.push_back(node.get());
      state->run = run;
      state->options = options;
      state->overlap_options = settings;
      state->graph_options = graphs;
      if (graphs.enabled) {
        state->graphs.resize(graphs.maximum_cached_graphs);
        state->graph_nodes.resize(graphs.maximum_nodes_per_graph);
        state->graph_warmed.resize(pipeline.impl_->nodes.size(), 0);
      }
      state->overlap = overlap;
      state->edges = pipeline.impl_->edges;
      state->ingress = pipeline.impl_->ingress;
      state->order = pipeline.impl_->order;
      for (std::unique_ptr<OwnedModel>& model : pipeline.impl_->models)
        state->models.push_back(model.get());
      // The self pin exists before any owner callback or CUDA setup operation.
      state->quarantine = state;

      auto checked = [&](Status value) { check_setup(*state, value); };

      const SetupContext setup{*state,
                               pipeline.impl_->nodes,
                               options,
                               settings,
                               overlap,
                               planning != nullptr};
      // Mark the objects started, then configure every stage and model.
      auto configure_all = [&] {
        state->objects_started = true;
        pipeline.impl_->prepared = true;
        configure_objects(setup);
      };

      checked(retain(scene));
      state->scene_owner = scene;
      if (planning) {
        configure_all();
        checked(planning_initialize(*state, *planning));
        settings.resources = state->options;
      }

      // Streams and pools. External consumer streams must be distinct from
      // the prepared streams and from each other.
      checked(StreamPool::create(options.device, options.stream_capacity, state->stream_pool));
      state->stream_leases.resize(options.stream_capacity);
      for (StreamLease& lease : state->stream_leases) {
        checked(state->stream_pool.acquire(lease));
        state->streams.push_back(lease.stream());
      }
      std::vector<Stream> all_streams = state->streams;
      for (std::size_t i = 0; i < options.external_stream_count; ++i) {
        const Stream& stream = options.external_streams[i];
        if (!stream.valid() || stream.device_id() != options.device)
          throw invalid("invalid external stream");
        for (const Stream& prior : all_streams)
          if (prior.handle() == stream.handle()) throw invalid("duplicate consumer stream");
        all_streams.push_back(stream);
      }
      checked(MemoryPool::create({Device::cuda, options.device, options.device_budget_bytes},
                                 state->device));
      checked(MemoryPool::create({Device::host_pinned, -1, options.pinned_budget_bytes},
                                 state->pinned));
      checked(MemoryPool::create({Device::host, -1, options.host_budget_bytes}, state->host));
      state->allocator.pool = &state->device;
      state->allocator.owner = state.get();
      state->allocator.pinned = &state->pinned;
      state->allocator.host = &state->host;
      state->allocator.streams = all_streams;
      state->run.alloc = &state->allocator;

      if (!planning) allocate_slots(setup, all_streams);
      if (overlap && !planning) check_mutable_alias_streams(*state, options.stream_capacity);
      if (!planning) configure_all();

      // Every binding and workspace declaration was checked before any model prepare.
      if (planning) checked(planning_allocate_persistent(*state));
      for (std::size_t model_index = 0; model_index < state->models.size(); ++model_index) {
        if (planning_defers_prepare(*state, model_index)) continue;
        OwnedModel* model = state->models[model_index];
        state->allocator.primary = 0;
        if (overlap && model->info.reuse != ReusePolicy::immutable_model)
          for (const Node* node : state->definitions)
            for (const ModelBinding& binding : node->bindings)
              if (binding.model == model->handle.object)
                state->allocator.primary = node->stream_index;
        checked(planning_prepare_model(*state, model_index));
      }
      if (planning) {
        checked(planning_discover_and_select(*state));
        settings = state->overlap_options;
        allocate_slots(setup, all_streams);
        checked(planning_allocate_scratch(*state));
        checked(planning_prepare_deferred(*state));
      }
      for (NodeRuntime& node : state->slots[0].nodes) {
        state->allocator.primary = overlap ? node.definition->stream_index : 0;
        checked(node.definition->handle.object->prepare(state->run));
      }
      state->allocator.primary = 0;

      // Fence all setup work so every slot starts idle.
      for (Slot& slot : state->slots) {
        for (NodeRuntime& node : slot.nodes)
          checked(state->observe_completion(node.fence.record(node.stream)));
        for (ExternalUse& use : slot.external)
          checked(state->observe_completion(use.fence.record(use.stream)));
      }
      for (Slot& slot : state->slots) {
        for (NodeRuntime& node : slot.nodes)
          checked(state->observe_completion(node.fence.synchronize()));
        for (ExternalUse& use : slot.external)
          checked(state->observe_completion(use.fence.synchronize()));
      }

      checked(planning_check_storage(*state));
      state->allocator.sealed = true;
      checked(state->setup_worker());
      state_ = state;
      state->quarantine.reset();
      return success();
    } catch (Status value) {
      status = value;
    } catch (const std::bad_alloc&) {
      status = failure(StatusCode::out_of_memory, "executor preparation allocation failed");
    } catch (...) {
      status = failure(StatusCode::internal, "executor preparation failed");
    }

    if (state) {
      status = state->setup_status(status);
      if (failure_report && state->planning) *failure_report = state->planning->report;
      state->record_fault(status);
      // Cleanup after a failed preparation; status already holds the failure.
      static_cast<void>(state->shutdown());
    }
    return status;
  }
}  // namespace curf
