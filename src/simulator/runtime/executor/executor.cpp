// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Block scheduling for the prepared executor State.
 *
 * Validates stage publications and external inputs, walks each block slot
 * through the stage order (host stages on one worker thread, graph-capturable
 * stages through a CUDA graph cache), retires completed slots, and shuts the
 * State down. The public QueuedExecutor/OneSlotExecutor/lease methods are thin
 * wrappers that take the one-operation lock and call into State.
 */
#include <algorithm>
#include <array>
#include <curf/simulator/runtime/run_outcome.hpp>
#include <initializer_list>
#include <new>
#include <ranges>

#include "internal.hpp"

namespace curf::executor_detail {
  namespace {
    // True when a published view lies inside one of the message's prepared
    // tensors. In preflight mode (input_bounds set) the view's address inside
    // the caller POD must match a declared offset and fit its declared spec.
    bool owned_tensor(const Message& message, const TensorView& view) noexcept {
      if (view.rank > kMaxTensorRank) return false;
      TensorLayout layout;
      if (!is_ok(dense_layout(view.dtype,
                              std::span<const std::int64_t>(view.shape, view.rank),
                              layout)))
        return false;
      if (message.input_bounds) {
        if (view.device == Device::cuda && view.device_id != message.input_device) return false;
        const auto base = reinterpret_cast<std::uintptr_t>(message.input_base);
        const auto address = reinterpret_cast<std::uintptr_t>(&view);
        if (address < base) return false;
        const Ingress& input = *message.input_bounds;
        for (std::size_t i = 0; i < input.offsets.size(); ++i) {
          if (input.offsets[i] != address - base) continue;
          if (message.input_seen) message.input_seen[i] = true;
          const TensorSpec& spec = input.capacity.tensors[i];
          bool fits =
              spec.dtype == view.dtype && spec.device == view.device && spec.rank == view.rank;
          for (std::size_t axis = 0; axis < view.rank; ++axis)
            fits &= view.shape[axis] <= spec.shape[axis];
          return fits;
        }
        return false;
      }
      if (!layout.bytes) return true;
      const auto address = reinterpret_cast<std::uintptr_t>(view.data);
      return std::ranges::any_of(message.tensors, [&](const Tensor& tensor) {
        const auto base = reinterpret_cast<std::uintptr_t>(tensor.data());
        return tensor.dtype() == view.dtype && tensor.device() == view.device &&
               tensor.device_id() == view.device_id && address >= base &&
               address - base <= tensor.layout().bytes &&
               layout.bytes <= tensor.layout().bytes - (address - base);
      });
    }

    bool owned_field(const Message& message, const TensorView& view) noexcept {
      if (view.rank) return owned_tensor(message, view);
      // A declared optional role may be absent. Still recognize its actual
      // field address, so an unrelated aligned interior offset cannot pass.
      if (message.input_bounds && message.input_seen) {
        const auto base = reinterpret_cast<std::uintptr_t>(message.input_base);
        const auto address = reinterpret_cast<std::uintptr_t>(&view);
        if (address >= base)
          for (std::size_t i = 0; i < message.input_bounds->offsets.size(); ++i)
            if (message.input_bounds->offsets[i] == address - base) message.input_seen[i] = true;
      }
      return true;
    }

    bool owned_pulse(const Message& message, const PulseBlock& block) noexcept {
      bool owned = true;
      for_each_view(block,
                    [&](const TensorView& view) { owned = owned && owned_field(message, view); });
      return owned;
    }

    bool owned_truth(const Message& message, const TruthRecord& block) noexcept {
      const InstanceTrack& tracks = block.tracks;
      const EnergyTable& energy = block.energy;
      const PointTargetTruth& targets = block.point_targets;
      const Provenance& provenance = block.provenance;
      const std::initializer_list<const TensorView*> views = {&tracks.instance_id,
                                                              &tracks.class_id,
                                                              &tracks.time,
                                                              &tracks.position,
                                                              &tracks.velocity,
                                                              &energy.instance_id,
                                                              &energy.mechanism_id,
                                                              &energy.bounce_order,
                                                              &energy.external_rf_id,
                                                              &energy.energy_j,
                                                              &targets.instance_id,
                                                              &targets.window_index,
                                                              &targets.range_m,
                                                              &targets.doppler_hz,
                                                              &targets.azimuth_rad,
                                                              &targets.elevation_rad,
                                                              &targets.signal_power_w,
                                                              &targets.tx_range_m,
                                                              &targets.rx_range_m,
                                                              &targets.bistatic_angle_rad,
                                                              &targets.rcs_sqm,
                                                              &provenance.plugin_names,
                                                              &provenance.plugin_versions,
                                                              &provenance.plugin_sha256,
                                                              &provenance.rng_namespaces};
      return std::ranges::all_of(views, [&](const TensorView* view) {
        return owned_field(message, *view);
      });
    }

    bool owned_raster(const Message& message, const ComplexRasterBlock& block) noexcept {
      const std::initializer_list<const TensorView*> views = {&block.data,
                                                              &block.axis_x.values,
                                                              &block.axis_y.values,
                                                              &block.source_window_index,
                                                              &block.source_transmission_id,
                                                              &block.source_time_s,
                                                              &block.source_srp,
                                                              &block.window_x,
                                                              &block.window_y};
      return std::ranges::all_of(views, [&](const TensorView* view) {
        return owned_field(message, *view);
      });
    }

    // Validate a published raster. Its payload is checked for an owner before
    // validate reads any host metadata through it.
    Status raster_publication_view(const Message& output,
                                   const void* data,
                                   std::size_t bytes,
                                   const ContractOwner& owner,
                                   const BlockHeader& current) noexcept {
      if (bytes != sizeof(ComplexRasterBlock) || !data)
        return invalid("raster output has an invalid view size");
      ComplexRasterBlock block;
      std::memcpy(&block, data, sizeof(block));
      if (block.header.block_index != current.block_index ||
          block.header.window_begin != current.window_begin ||
          block.header.window_count != current.window_count ||
          block.header.receiver_id != current.receiver_id ||
          block.header.run_id != current.run_id ||
          block.header.scenario_id != current.scenario_id ||
          block.header.tx_count != current.tx_count ||
          block.header.epoch.gps_ns != current.epoch.gps_ns ||
          block.header.scene_version != current.scene_version ||
          block.header.provenance_hash != current.provenance_hash)
        return invalid("raster output has another block identity");
      if (!owner.state)
        for (const TensorView* view : {&block.data,
                                       &block.axis_x.values,
                                       &block.axis_y.values,
                                       &block.source_window_index,
                                       &block.source_transmission_id,
                                       &block.source_time_s,
                                       &block.source_srp,
                                       &block.window_x,
                                       &block.window_y})
          if (view->rank && !owned_tensor(output, *view))
            return invalid("raster payload has no owner");
      // Only read host metadata after the owner or prepared ranges establish
      // its storage lifetime. An invalid ownerless pointer must not be read.
      return validate(block);
    }

    // Validate a published carrier batch; without an owner its spectra must be
    // absent and its arrays must lie in the prepared output tensors.
    Status carrier_publication_view(const Message& output,
                                    const void* data,
                                    std::size_t bytes,
                                    const ContractOwner& owner,
                                    const BlockHeader& current) noexcept {
      if (bytes != sizeof(CarrierBatch) || !data)
        return invalid("carrier output has an invalid view size");
      CarrierBatch batch;
      std::memcpy(&batch, data, sizeof(batch));
      const Status status = validate(batch);
      if (!is_ok(status)) return status;
      if (batch.header.block_index != static_cast<std::uint64_t>(current.block_index))
        return invalid("carrier output has another block identity");
      if (!owner.state) {
        if (batch.spectra) return invalid("carrier spectra have no owner");
        bool owned = true;
        for_each_view(batch.arrays, [&](const TensorView& view) {
          owned = owned && ((view.rank == 0u) || owned_tensor(output, view));
        });
        if (!owned) return invalid("carrier payload has no owner");
      }
      return success();
    }

    // Validate one published contract POD. A payload without an owner must
    // lie inside the node's prepared output tensors; `proposed` replaces the
    // slot header when an external input is checked before admission.
    Status publication_view(NodeRuntime& node,
                            std::size_t port,
                            ContractId id,
                            const void* data,
                            std::size_t bytes,
                            const ContractOwner& owner,
                            const BlockHeader* proposed = nullptr) noexcept {
      const BlockHeader& current = proposed ? *proposed : node.owner->slots[node.slot].header;
      Status status = validate(owner);
      if (!is_ok(status)) return status;
      if (id == kDetectionClustersBlockId) {
        if (bytes != sizeof(DetectionClustersBlock) || !data)
          return invalid("detection-cluster output has an invalid view size");
        DetectionClustersBlock block;
        std::memcpy(&block, data, sizeof(block));
        status = validate(block);
        if (!is_ok(status)) return status;
        if (!same_acquisition(block.header, current))
          return invalid("detection-cluster output has another block identity");
        if (!owner.state)
          for (const TensorView* view : {&block.samples,
                                         &block.labels,
                                         &block.weights,
                                         &block.noise_estimate,
                                         &block.phase,
                                         &block.core_indices,
                                         &block.physical_coordinates})
            if (!owned_field(node.outputs[port], *view))
              return invalid("detection-cluster output payload has no owner");
      } else if (id == kDetectionMapBlockId) {
        if (bytes != sizeof(DetectionMapBlock) || !data)
          return invalid("detection-map output has an invalid view size");
        DetectionMapBlock block;
        std::memcpy(&block, data, sizeof(block));
        status = validate(block);
        if (!is_ok(status)) return status;
        if (!same_acquisition(block.header, current))
          return invalid("detection-map output has another block identity");
        if (!owner.state)
          for (const TensorView* view :
               {&block.rdmap, &block.power, &block.noise_estimate, &block.rdmap_detects})
            if (!owned_field(node.outputs[port], *view))
              return invalid("detection-map output payload has no owner");
      } else if (id == kPulseArrayBlockId) {
        if (bytes != sizeof(PulseArrayBlock) || !data)
          return invalid("pulse-array output has an invalid view size");
        PulseArrayBlock block;
        std::memcpy(&block, data, sizeof(block));
        status = validate(block);
        if (!is_ok(status)) return status;
        if (!same_acquisition(block.header, current))
          return invalid("pulse-array output has another block identity");
        if (!owner.state && !owned_tensor(node.outputs[port], block.data))
          return invalid("pulse-array output payload has no owner");
      } else if (id == kSignalBlockId) {
        if (bytes != sizeof(SignalBlock) || !data)
          return invalid("signal output has an invalid view size");
        SignalBlock block;
        std::memcpy(&block, data, sizeof(block));
        status = validate(block);
        if (!is_ok(status)) return status;
        if (block.header.block_index != static_cast<std::uint64_t>(current.block_index))
          return invalid("signal output has another block identity");
        if (!owner.state && !owned_tensor(node.outputs[port], block.data))
          return invalid("signal output payload has no owner");
      } else if (id == kComplexRasterBlockId) {
        status = raster_publication_view(node.outputs[port], data, bytes, owner, current);
        if (!is_ok(status)) return status;
      } else if (id == kCarrierBatchId) {
        status = carrier_publication_view(node.outputs[port], data, bytes, owner, current);
        if (!is_ok(status)) return status;
      } else if (id == kPulseBlockId) {
        if (bytes != sizeof(PulseBlock) || !data)
          return invalid("pulse output requires its full view");
        PulseBlock block;
        std::memcpy(&block, data, sizeof(block));
        if (!same_acquisition(block.header, current))
          return invalid("pulse output has another block identity");
        if (block.header.presence != current.presence)
          return invalid("pulse output presence differs");
        if (!owner.state && !owned_pulse(node.outputs[port], block))
          return invalid("pulse output payload has no owner");
        status = validate(block);
        if (!is_ok(status)) return status;
      } else if (id == kTruthRecordId) {
        if (bytes != sizeof(TruthRecord) || !data)
          return invalid("truth output requires its full view");
        TruthRecord block;
        std::memcpy(&block, data, sizeof(block));
        if (!same_acquisition(block.header, current))
          return invalid("truth output has another block identity");
        if (!owner.state && !owned_truth(node.outputs[port], block))
          return invalid("truth output payload has no owner");
        status = validate(block);
        if (!is_ok(status)) return status;
      } else if (id == kSceneSnapshotId) {
        if (bytes != sizeof(SceneSnapshot) || !data || !owner.state)
          return invalid("scene output requires its full view and owner");
        SceneSnapshot scene;
        std::memcpy(&scene, data, sizeof(scene));
        status = validate(scene);
        if (!is_ok(status)) return status;
      } else if (bytes && !owner.state) {
        // Unknown PODs can contain arbitrary nested pointers. A caller must supply
        // their storage owner; a borrowed struct cannot establish ownership.
        return invalid("contract payload requires an explicit owner");
      }
      return success();
    }

    Status output_tensor(void* pointer,
                         std::size_t port,
                         std::size_t tensor,
                         TensorView& out) noexcept {
      NodeRuntime& node = *static_cast<NodeRuntime*>(pointer);
      if (port >= node.outputs.size() || tensor >= node.outputs[port].tensors.size())
        return invalid("output tensor index exceeds capacity");
      return tensor_view(node.outputs[port].tensors[tensor], out);
    }

    // Preflight an external input against its declared tensor capacities: every
    // tensor field must fit, and every declared offset must name a known field.
    Status input_capacity(const Ingress& endpoint, const MessageView& view, int device) noexcept {
      Message proxy;
      std::array<bool, 256> seen{};
      proxy.input_bounds = &endpoint;
      proxy.input_device = device;
      proxy.input_seen = seen.data();
      // Caller POD alignment is not assumed. Offsets are measured in a full
      // aligned copy of the SAME logical outer record, never candidate pointers.
      auto check = [&]<class T>(const T*, auto grade) {
        T value;
        std::memcpy(&value, view.data, sizeof(value));
        proxy.input_base = &value;
        const bool result = grade(value);
        proxy.input_base = nullptr;  // `value` ends here; leave no dangling pointer.
        return result;
      };
      bool fits = true;
      if (view.contract == kPulseBlockId)
        fits = check(static_cast<const PulseBlock*>(nullptr),
                     [&](const PulseBlock& value) { return owned_pulse(proxy, value); });
      else if (view.contract == kDetectionClustersBlockId)
        fits = check(static_cast<const DetectionClustersBlock*>(nullptr),
                     [&](const DetectionClustersBlock& value) {
                       return owned_field(proxy, value.samples) &&
                              owned_field(proxy, value.labels) &&
                              owned_field(proxy, value.weights) &&
                              owned_field(proxy, value.noise_estimate) &&
                              owned_field(proxy, value.phase) &&
                              owned_field(proxy, value.core_indices) &&
                              owned_field(proxy, value.physical_coordinates);
                     });
      else if (view.contract == kDetectionMapBlockId)
        fits = check(static_cast<const DetectionMapBlock*>(nullptr),
                     [&](const DetectionMapBlock& value) {
                       return owned_field(proxy, value.rdmap) && owned_field(proxy, value.power) &&
                              owned_field(proxy, value.noise_estimate) &&
                              owned_field(proxy, value.rdmap_detects);
                     });
      else if (view.contract == kPulseArrayBlockId)
        fits = check(static_cast<const PulseArrayBlock*>(nullptr),
                     [&](const PulseArrayBlock& value) { return owned_tensor(proxy, value.data); });
      else if (view.contract == kSignalBlockId)
        fits = check(static_cast<const SignalBlock*>(nullptr),
                     [&](const SignalBlock& value) { return owned_tensor(proxy, value.data); });
      else if (view.contract == kComplexRasterBlockId)
        fits = check(static_cast<const ComplexRasterBlock*>(nullptr),
                     [&](const ComplexRasterBlock& value) { return owned_raster(proxy, value); });
      else if (view.contract == kTruthRecordId)
        fits = check(static_cast<const TruthRecord*>(nullptr),
                     [&](const TruthRecord& value) { return owned_truth(proxy, value); });
      else if (view.contract == kCarrierBatchId) {
        fits = check(static_cast<const CarrierBatch*>(nullptr), [&](const CarrierBatch& batch) {
          bool valid = true;
          for_each_view(batch.arrays,
                        [&](const TensorView& field) { valid &= owned_field(proxy, field); });
          return valid;
        });
      } else if (view.contract == kSceneSnapshotId) {
        fits = check(static_cast<const SceneSnapshot*>(nullptr), [&](const SceneSnapshot& value) {
          bool valid = true;
          for (const TensorView* field : {&value.instances.instance_id,
                                          &value.instances.class_id,
                                          &value.instances.kinematics_entity,
                                          &value.instances.pose,
                                          &value.clouds,
                                          &value.materials})
            valid &= owned_field(proxy, *field);
          return valid;
        });
      } else if (!endpoint.capacity.tensors.empty())
        return failure(StatusCode::not_supported,
                       "unknown input contract has no tensor-field mapping");
      if (fits)
        for (std::size_t i = 0; i < endpoint.offsets.size(); ++i)
          if (!seen[i]) return invalid("external tensor offset is not a known field");
      return fits ? success() : invalid("external tensor exceeds its declared capacity");
    }

    // Outputs::publish callback. During graph capture only the POD is copied;
    // execute_stage() validates it after capture ends.
    Status publish(void* pointer,
                   std::size_t port,
                   ContractId id,
                   const void* data,
                   std::size_t bytes,
                   const ContractOwner& owner) noexcept {
      NodeRuntime& node = *static_cast<NodeRuntime*>(pointer);
      if (node.owner->quarantined()) {
        StatusCode code = node.owner->uncertainty_code.load(std::memory_order_acquire);
        const Status status{code == StatusCode::ok ? StatusCode::internal : code,
                            "publication stopped after uncertain completion"};
        first_error(node.publication_status, status);
        return status;
      }
      if (!is_ok(node.publication_status)) return node.publication_status;
      if (port < node.definition->capacities.size() && node.definition->capacities[port].disabled) {
        const Status status = invalid("truth is disabled; TruthRecord publication is unavailable");
        if (node.capturing) first_error(node.publication_status, status);
        return status;
      }
      if (port >= node.outputs.size() || (!data && bytes) ||
          id != node.definition->info.outputs[port].contract ||
          bytes > node.definition->capacities[port].bytes || node.outputs[port].present) {
        const Status status = invalid("invalid output publication");
        if (node.capturing) first_error(node.publication_status, status);
        return status;
      }
      if (node.capturing) {
        if (owner.state || owner.retain || owner.release || owner.wait_ready || owner.record_use) {
          const Status status =
              failure(StatusCode::not_supported, "captured publication requires an empty owner");
          first_error(node.publication_status, status);
          return status;
        }
        // Preserve the live caller POD now. Deep validation (which can query
        // CUDA) runs after EndCapture and before any launch or downstream use.
        Message& message = node.outputs[port];
        if (bytes) std::memcpy(message.storage.data(), data, bytes);
        message.view = {id, message.storage.data(), bytes, {}};
        message.present = true;
        return success();
      }

      Status status =
          node.owner->observe_status(publication_view(node, port, id, data, bytes, owner));
      if (!is_ok(status)) {
        if (status.code == StatusCode::cuda_error) first_error(node.publication_status, status);
        return status;
      }
      status = node.owner->observe_status(retain(owner));
      if (!is_ok(status)) {
        if (status.code == StatusCode::cuda_error) first_error(node.publication_status, status);
        return status;
      }
      // Keep the acquired reference even if registration fails after queued work.
      // The failed output remains absent and cannot replace this retained owner.
      Message& message = node.outputs[port];
      message.retained = owner;
      status = node.owner->observe_status(use(owner, node.stream));
      if (!is_ok(status)) {
        first_error(node.publication_status, status);
        return status;
      }
      if (bytes) std::memcpy(message.storage.data(), data, bytes);
      message.view = {id, message.storage.data(), bytes, owner};
      message.present = true;
      return success();
    }

    // Order the node's stream after each producer and external input owner,
    // then point its inputs at the published views.
    Status bind_inputs(State& state, NodeRuntime& node) noexcept {
      std::fill(node.inputs.begin(), node.inputs.end(), MessageView{});
      for (const Edge& edge : state.edges)
        if (edge.consumer == node.index) {
          if (state.stop_submission()) return state.fault;
          NodeRuntime& producer = state.slots[node.slot].nodes[edge.producer];
          Message& message = producer.outputs[edge.output];
          if (!message.present) {
            if (node.definition->info.inputs[edge.input].optional) continue;
            return invalid("required producer output was not published");
          }
          if (message.view.contract != node.definition->info.inputs[edge.input].contract)
            return invalid("input contract identity differs");
          Status status = state.observe_completion(producer.fence.wait(node.stream));
          if (!is_ok(status)) return status;
          status = state.observe_status(ready(message.retained, node.stream));
          if (!is_ok(status)) return status;
          if (state.stop_submission()) return state.fault;
          status = state.observe_status(use(message.retained, node.stream));
          if (!is_ok(status)) return status;
          node.inputs[edge.input] = message.view;
        }
      for (std::size_t i = 0; i < state.ingress.size(); ++i) {
        const Ingress& endpoint = state.ingress[i];
        if (endpoint.node != node.index) continue;
        if (state.stop_submission()) return state.fault;
        const Message& message = state.slots[node.slot].ingress[i];
        if (!message.present) return invalid("external input was not supplied");
        Status status = state.observe_status(ready(message.retained, node.stream));
        if (is_ok(status) && !state.stop_submission())
          status = state.observe_status(use(message.retained, node.stream));
        else if (state.quarantined())
          return state.fault;
        if (!is_ok(status)) return status;
        node.inputs[endpoint.port] = message.view;
      }
      return success();
    }

    // Copy a host stage's input PODs into prepared host views and enqueue the
    // device-to-host copy of each declared tensor field into its pinned target,
    // rewriting the field in the host POD to point at that target.
    Status host_copies(State& state, NodeRuntime& node) noexcept {
      // The executor has already reserved its one worker job. Input POD storage
      // and each pinned target were allocated before any block was accepted.
      for (std::size_t i = 0; i < node.inputs.size(); ++i) {
        MessageView& input = node.inputs[i];
        if (!input.data) continue;
        if (!node.host_views[i].valid() || input.bytes > node.host_views[i].requested_bytes())
          return invalid("host input exceeds prepared contract storage");
        if (input.bytes) std::memcpy(node.host_views[i].data(), input.data, input.bytes);
        input.data = node.host_views[i].data();
      }
      for (std::size_t i = 0; i < node.definition->host_copies.size(); ++i) {
        const HostCopySpec& spec = node.definition->host_copies[i];
        MessageView& input = node.inputs[spec.input_port];
        if (!input.data) continue;  // Absent optional input.
        if (spec.tensor_view_offset > input.bytes ||
            sizeof(TensorView) > input.bytes - spec.tensor_view_offset)
          return invalid("host tensor field exceeds active contract view");
        TensorView source{};
        std::memcpy(&source,
                    static_cast<const std::byte*>(input.data) + spec.tensor_view_offset,
                    sizeof(source));
        Status status = validate_dense_view(source);
        if (!is_ok(status)) return status;
        if (source.device != Device::cuda || source.device_id != state.options.device ||
            source.dtype != spec.target.dtype || source.rank != spec.target.rank)
          return invalid("host copy dtype or device differs");
        for (std::size_t axis = 0; axis < source.rank; ++axis)
          if (source.shape[axis] > spec.target.shape[axis])
            return invalid("host copy shape exceeds capacity");
        TensorLayout active;
        status = dense_layout(source.dtype,
                              std::span<const std::int64_t>(source.shape, source.rank),
                              active);
        if (!is_ok(status)) return status;
        bool owned = active.bytes == 0;
        const auto address = reinterpret_cast<std::uintptr_t>(source.data);
        for (const Edge& edge : state.edges)
          if (edge.consumer == node.index && edge.input == spec.input_port) {
            for (const Tensor& tensor :
                 state.slots[node.slot].nodes[edge.producer].outputs[edge.output].tensors) {
              const auto base = reinterpret_cast<std::uintptr_t>(tensor.data());
              if (tensor.dtype() == source.dtype && tensor.device() == Device::cuda &&
                  address >= base && address - base <= tensor.layout().bytes &&
                  active.bytes <= tensor.layout().bytes - (address - base))
                owned = true;
            }
          }
        // External payloads have an explicit retained owner. The declared host
        // target still bounds the complete copy, and readiness/use was recorded.
        for (const Ingress& endpoint : state.ingress)
          if (endpoint.node == node.index && endpoint.port == spec.input_port && input.owner.state)
            owned = true;
        if (!owned) return invalid("host source is not inside a prepared tensor allocation");
        TensorView target{};
        status = tensor_view(node.host_targets[i], target);
        if (!is_ok(status)) return status;
        std::copy(std::begin(source.shape), std::end(source.shape), std::begin(target.shape));
        if (active.bytes) {
          if (state.stop_submission()) return state.fault;
          status = state.observe_status(cuda_status(cudaMemcpyAsync(target.data,
                                                                    source.data,
                                                                    active.bytes,
                                                                    cudaMemcpyDeviceToHost,
                                                                    node.stream.handle())));
          if (!is_ok(status)) return status;
        }
        std::memcpy(static_cast<std::byte*>(node.host_views[spec.input_port].data()) +
                        spec.tensor_view_offset,
                    &target,
                    sizeof(target));
      }
      return success();
    }

    Status configure_call(State& state, NodeRuntime& node) noexcept {
      node.context = {};
      node.context.header = &state.slots[node.slot].header;
      node.context.exec = {node.stream.handle(),
                           state.options.device,
                           &state.allocator,
                           {},
                           state.options.rng,
                           &state.options.limits};
      Status status = success();
      if (node.scratch.valid()) status = tensor_view(node.scratch, node.context.exec.workspace);
      if (is_ok(status) && node.persistent.valid())
        status = tensor_view(node.persistent, node.context.persistent);
      node.context.state = &node;
      node.context.output_tensor_fn = output_tensor;
      node.publisher = {&node, publish};
      node.publication_status = success();
      return status;
    }

    // Collect every active slot once without running consumers. Returns
    // whether a slot is still pending; a collection failure is recorded in the
    // state's fault and stops the pass.
    bool collect_active_slots(State& state) noexcept {
      bool pending = false;
      for (Slot& slot : state.slots) {
        if (!slot.active) continue;
        bool complete = false;
        const Status status = state.collect(slot, complete, false);
        if (!is_ok(status)) {
          state.record_fault(status);
          break;
        }
        if (complete) slot.unread = false;
        if (!slot.done) pending = true;
      }
      return pending;
    }
  }  // namespace

  // Pick the graph cache entry for a warmed, capturable node: reuse the entry
  // for the same slot, node and block shape, else evict a free or least
  // recently used entry. Live-generation entries cause back-pressure.
  Status State::graph_gate(NodeRuntime& node) noexcept {
    if (stop_submission()) return fault;
    if (!graph_options.enabled || !(node.definition->info.capabilities & kGraphCapturable) ||
        !graph_warmed[node.index])
      return success();
    if (dispatched && !worker_done.load(std::memory_order_acquire) &&
        dispatched->stream.handle() == node.stream.handle())
      return work_limit("host worker owns the capture stream");

    const BlockHeader& header = slots[node.slot].header;
    auto available = [this](const GraphEntry& entry) noexcept {
      return (entry.executable == nullptr) || !slots[entry.slot].active ||
             slots[entry.slot].generation != entry.generation;
    };
    std::size_t selected = graphs.size();
    std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t i = 0; i < graphs.size(); ++i) {
      const GraphEntry& entry = graphs[i];
      if (entry.executable && entry.slot == node.slot && entry.node == node.index &&
          entry.windows == header.window_count && entry.transmissions == header.tx_count &&
          entry.presence == header.presence) {
        if (!available(entry)) return work_limit("graph executable belongs to a live generation");
        node.graph_entry = i;
        return success();
      }
      if (!entry.executable) {
        selected = i;
        oldest = 0;
      } else if (available(entry) && entry.last_use < oldest) {
        selected = i;
        oldest = entry.last_use;
      }
    }

    if (selected == graphs.size()) return work_limit("graph cache entries belong to live outputs");
    GraphEntry& entry = graphs[selected];
    if (entry.executable) {
      if (stop_submission()) return fault;
      Status status = graph_status(cudaGraphExecDestroy(entry.executable));
      if (!is_ok(status)) return status;
      --graph_statistics.cached_graphs;
      graph_statistics.cached_nodes -= entry.nodes;
      ++graph_statistics.evictions;
    }
    entry = {};
    entry.slot = node.slot;
    entry.node = node.index;
    entry.windows = header.window_count;
    entry.transmissions = header.tx_count;
    entry.presence = header.presence;
    node.graph_entry = selected;
    return success();
  }

  // Run a stage. A capturable stage runs once uncaptured to warm up, then is
  // captured, validated (kernel and memset nodes only), instantiated or
  // updated in its cache entry, and launched.
  Status State::execute_stage(NodeRuntime& node) noexcept {
    if (stop_submission()) return fault;
    ModelCallScope call(node);
    const Inputs input{node.inputs.data(), node.inputs.size()};
    if (!graph_options.enabled || !(node.definition->info.capabilities & kGraphCapturable))
      return node.definition->handle.object->execute(node.context, input, node.publisher);
    if (!graph_warmed[node.index]) {
      const Status status =
          node.definition->handle.object->execute(node.context, input, node.publisher);
      if (is_ok(status) && is_ok(node.publication_status) && !quarantined()) {
        graph_warmed[node.index] = 1;
        ++graph_statistics.warm_calls;
      }
      return status;
    }

    if (capture_graph)
      return hold_graph(failure(StatusCode::internal, "a prior captured graph is still held"));
    if (stop_submission()) return fault;
    ++graph_statistics.capture_attempts;
    Status status = graph_status(
        cudaStreamBeginCapture(node.stream.handle(), cudaStreamCaptureModeThreadLocal));
    if (!is_ok(status)) return status;
    node.capturing = true;
    status = node.definition->handle.object->execute(node.context, input, node.publisher);
    record_fault(status);
    record_fault(node.publication_status);
    // End the actual capture even if execute failed. The output handle is
    // already in the self-pinned State before inspection or error aggregation.
    const Status ended = graph_status(cudaStreamEndCapture(node.stream.handle(), &capture_graph));
    node.capturing = false;
    record_fault(ended);
    if (is_ok(ended) && capture_graph) ++graph_statistics.captures;
    if (!is_ok(fault) || quarantined()) {
      // hold_graph returns its argument; fault is returned below.
      if (!quarantined()) static_cast<void>(hold_graph(fault));
      return fault;
    }
    if (!capture_graph)
      return hold_graph(failure(StatusCode::internal, "capture returned no graph"));

    std::size_t count = 0;
    status = graph_status(cudaGraphGetNodes(capture_graph, nullptr, &count));
    if (!is_ok(status)) return status;
    if (count > graph_nodes.size())
      return hold_graph(work_limit("captured graph exceeds its node bound"));
    const std::size_t expected = count;
    if (count) {
      status = graph_status(cudaGraphGetNodes(capture_graph, graph_nodes.data(), &count));
      if (!is_ok(status)) return status;
    }
    if (count != expected)
      return hold_graph(failure(StatusCode::internal, "captured graph node count changed"));
    for (std::size_t i = 0; i < count; ++i) {
      cudaGraphNodeType type;
      status = graph_status(cudaGraphNodeGetType(graph_nodes[i], &type));
      if (!is_ok(status)) return status;
      if (type != cudaGraphNodeTypeKernel && type != cudaGraphNodeTypeMemset)
        return hold_graph(
            failure(StatusCode::not_supported, "captured graph contains an unsupported node"));
    }

    for (std::size_t port = 0; port < node.outputs.size(); ++port) {
      const Message& message = node.outputs[port];
      if (!message.present) continue;
      status = observe_status(publication_view(node,
                                               port,
                                               message.view.contract,
                                               message.view.data,
                                               message.view.bytes,
                                               {}));
      if (!is_ok(status)) return status;
    }

    if (stop_submission()) return fault;
    GraphEntry& entry = graphs[node.graph_entry];
    if (count) {
      if (!entry.executable) {
        if (stop_submission()) return fault;
        status = graph_status(cudaGraphInstantiate(&entry.executable, capture_graph, 0));
        if (!is_ok(status)) return status;
        ++graph_statistics.instantiations;
        ++graph_statistics.cached_graphs;
        entry.nodes = count;
        graph_statistics.cached_nodes += count;
      } else {
        if (stop_submission()) return fault;
        cudaGraphExecUpdateResultInfo info{};
        info.result = cudaGraphExecUpdateError;
        ++graph_statistics.update_attempts;
        const cudaError_t raw = cudaGraphExecUpdate(entry.executable, capture_graph, &info);
        last_update_result = info.result;
        status = graph_status(raw);
        if (!is_ok(status)) return status;
        if (info.result != cudaGraphExecUpdateSuccess)
          return hold_graph(failure(StatusCode::internal, "graph update result is not success"));
        ++graph_statistics.updates;
        graph_statistics.cached_nodes -= entry.nodes;
        entry.nodes = count;
        graph_statistics.cached_nodes += count;
      }
    }
    if (stop_submission()) return fault;
    status = graph_status(cudaGraphDestroy(capture_graph));
    if (!is_ok(status)) return status;
    capture_graph = nullptr;
    if (stop_submission()) return fault;
    if (count) {
      entry.generation = slots[node.slot].generation;
      status = graph_status(cudaGraphLaunch(entry.executable, node.stream.handle()));
      if (!is_ok(status)) return status;
      entry.last_use = ++graph_statistics.launches;
    }
    return success();
  }

  Status State::clear_graphs() noexcept {
    if (stop_submission()) return fault;
    if (capture_graph) {
      if (stop_submission()) return fault;
      Status status = graph_status(cudaGraphDestroy(capture_graph));
      if (!is_ok(status)) return status;
      capture_graph = nullptr;
    }
    for (GraphEntry& entry : graphs) {
      if (!entry.executable) continue;
      if (stop_submission()) return fault;
      Status status = graph_status(cudaGraphExecDestroy(entry.executable));
      if (!is_ok(status)) return status;
      --graph_statistics.cached_graphs;
      graph_statistics.cached_nodes -= entry.nodes;
      entry = {};
    }
    return success();
  }

  State::~State() {
    stop_worker();
    release(scene_owner);
  }

  bool State::begin() noexcept {
    std::lock_guard lock(control);
    if (operation) return false;
    operation = true;
    return true;
  }

  std::size_t State::retained() const noexcept {
    std::size_t count = 0;
    for (const Slot& slot : slots) count += slot.exports + static_cast<std::size_t>(slot.frame);
    return count;
  }

  // Release the operation lock after applying releases deferred by reset().
  // A closed State with nothing retained shuts down here.
  void State::end() noexcept {
    auto apply = [this] {
      for (Slot& slot : slots) {
        slot.exports -= slot.pending_releases;
        slot.pending_releases = 0;
        if (slot.pending_frame_reset) slot.frame = false;
        slot.pending_frame_reset = false;
      }
      device_drain_required |= pending_device_drain;
      pending_device_drain = false;
      closed |= pending_close;
      pending_close = false;
      record_fault(pending_fault);
      pending_fault = success();
    };
    for (;;) {
      {
        std::lock_guard lock(control);
        apply();
        if (!closed || retained() || objects_destroyed || quarantined()) {
          // The decision and release of scheduler ownership are one transition.
          // A later last reset can now acquire its own operation and finalize.
          operation = false;
          return;
        }
      }
      // Still reserved, but callbacks, CUDA waits and joins run without control.
      // end() cannot report; shutdown records its failure in fault.
      static_cast<void>(shutdown());
    }
  }

  // Start the host worker thread when any stage is a host stage. The worker
  // binds the device, then runs one dispatched job at a time.
  Status State::setup_worker() noexcept {
    bool needed = false;
    for (const NodeRuntime& node : slots[0].nodes)
      needed |= (node.definition->info.capabilities & kHostStage) != 0;
    if (!needed) return success();
    try {
      worker = std::thread([this] {
        Status startup = observe_status(cuda_status(cudaSetDevice(options.device)));
        if (is_ok(startup)) startup = observe_status(cuda_status(cudaFree(nullptr)));
        if (is_ok(startup) && !slots[0].nodes.empty()) {
          bool complete = false;
          startup = observe_completion(slots[0].nodes.front().fence.query(complete));
        }
        {
          std::lock_guard lock(worker_mutex);
          worker_status = stable_status(startup);
          worker_ready = true;
        }
        worker_condition.notify_all();
        if (!is_ok(startup)) return;
        for (;;) {
          NodeRuntime* current = nullptr;
          {
            std::unique_lock lock(worker_mutex);
            worker_condition.wait(lock, [this] { return worker_stop || job != nullptr; });
            if (worker_stop && !job) break;
            current = job;
          }
          const Inputs input{current->inputs.data(), current->inputs.size()};
          ModelCallScope call(*current);
          const StatusCode code = uncertainty_code.load(std::memory_order_acquire);
          const Status status =
              quarantined()
                  ? Status{code == StatusCode::ok ? StatusCode::internal : code,
                           "host call stopped after uncertain completion"}
                  : observe_status(current->definition->handle.object->execute(current->context,
                                                                               input,
                                                                               current->publisher));
          {
            std::lock_guard lock(worker_mutex);
            worker_status = stable_status(status);
            job = nullptr;
          }
          worker_done.store(true, std::memory_order_release);
          worker_condition.notify_all();
        }
      });
      std::unique_lock lock(worker_mutex);
      worker_condition.wait(lock, [this] { return worker_ready; });
      const Status startup = worker_status;
      lock.unlock();
      if (!is_ok(startup)) worker.join();
      return startup;
    } catch (...) {
      return failure(StatusCode::out_of_memory, "host worker setup failed");
    }
  }

  void State::stop_worker() noexcept {
    if (!worker.joinable()) return;
    {
      std::lock_guard lock(worker_mutex);
      worker_stop = true;
    }
    worker_condition.notify_all();
    worker.join();
  }

  // Three phases (curf/simulator/runtime/run_outcome.hpp): drained faults, then the run's
  // first fault to output stages, then every stage's finish in reverse order.
  Status State::finish() noexcept {
    if (finished || quarantined()) return success();
    finished = true;
    Status status = success();
    for (const auto& definition : definitions)
      if (definition->attempted || definition->discovery_attempted)
        if (const auto* drained = dynamic_cast<const IStageDrainStatus*>(definition->handle.object))
          first_error(status, observe_status(drained->drained_status()));
    Status run_fault = !is_ok(fault) ? fault : status;
    if (is_ok(run_fault) && stopped.load(std::memory_order_acquire))
      run_fault = {StatusCode::stopped, "the run was stopped before its last block"};
    if (!is_ok(run_fault))
      for (const auto& definition : definitions)
        if (definition->attempted || definition->discovery_attempted)
          if (auto* observer = dynamic_cast<IRunFaultObserver*>(definition->handle.object))
            observer->run_faulted(run_fault);
    for (auto& definition : std::ranges::reverse_view(definitions)) {
      if (definition->attempted || definition->discovery_attempted) {
        first_error(status, observe_status(definition->handle.object->finish(run)));
        first_error(status, pool_status());
      }
      if (quarantined()) break;
    }
    return status;
  }

  Status State::synchronize() noexcept {
    if (stop_submission()) return fault;
    for (const Stream& stream : streams) {
      Status status = observe_completion(stream.synchronize());
      if (!is_ok(status)) return status;
    }
    for (const Slot& slot : slots)
      for (const ExternalUse& use : slot.external)
        if (use.used) {
          Status status = observe_completion(use.stream.synchronize());
          if (!is_ok(status)) return status;
        }
    if (device_drain_required)
      return observe_completion(synchronize_device(options.device, &permanent_quarantine));
    return success();
  }

  // Record the completion fence of every external stream that used the slot.
  Status State::finish_external(Slot& slot) noexcept {
    if (slot.exports || slot.frame || slot.unread) return work_limit("runtime output is retained");
    if (slot.exports_closed) return success();
    for (ExternalUse& use : slot.external)
      if (use.used && !use.recorded) {
        Status status = observe_completion(use.fence.record_after_completion(use.stream), true);
        if (!is_ok(status)) return status;
        use.recorded = true;
      }
    for (const ExternalUse& use : slot.external)
      if (use.used) slot.exports_closed = true;
    return success();
  }

  StepResult State::result(const Slot& slot, StepState kind, Pressure source) const noexcept {
    return {kind,
            source,
            slot.active ? slot.header.block_index : -1,
            kind == StepState::failed          ? fault
            : kind == StepState::back_pressure ? work_limit("executor capacity is occupied")
                                               : success()};
  }

  // `complete` becomes true once every recorded node fence (and, with
  // `consumers`, every external-use fence) of a finished slot has completed.
  Status State::collect(Slot& slot, bool& complete, bool consumers) noexcept {
    complete = false;
    if (!slot.done) return success();
    if (consumers) {
      if (slot.exports || slot.frame || slot.unread) return success();
      Status status = finish_external(slot);
      if (!is_ok(status)) return status;
    }
    for (const NodeRuntime& node : slot.nodes)
      if (node.recorded) {
        bool ready_now = false;
        Status status = observe_completion(node.fence.query(ready_now));
        if (!is_ok(status) || !ready_now) return status;
      }
    if (consumers)
      for (const ExternalUse& use : slot.external)
        if (use.used && use.recorded) {
          bool ready_now = false;
          Status status = observe_completion(use.fence.query(ready_now));
          if (!is_ok(status) || !ready_now) return status;
        }
    complete = true;
    return success();
  }

  void State::retire(Slot& slot) noexcept {
    record_fault(setup_fault);
    if (stop_submission() || !is_ok(fault)) return;
    for (NodeRuntime& node : slot.nodes)
      for (Message& message : node.outputs) {
        message.clear();
        record_fault(setup_fault);
        if (stop_submission() || !is_ok(fault)) return;
      }
    for (Message& message : slot.ingress) {
      message.clear();
      record_fault(setup_fault);
      if (stop_submission() || !is_ok(fault)) return;
    }
    slot.active = false;
    slot.done = false;
    if (overlap) --completion_credits;
  }

  void State::dispatch() noexcept {
    if (dispatched || !queue_count || !is_ok(fault) || quarantined()) return;
    dispatched = host_queue[queue_head];
    queue_head = (queue_head + 1) % host_queue.size();
    --queue_count;
    slots[dispatched->slot].host_phase = HostPhase::running;
    worker_done.store(false, std::memory_order_relaxed);
    {
      std::lock_guard lock(worker_mutex);
      job = dispatched;
    }
    worker_condition.notify_one();
  }

  Status State::worker_result() noexcept {
    if (!dispatched || !worker_done.load(std::memory_order_acquire)) return success();
    NodeRuntime& node = *dispatched;
    Slot& slot = slots[node.slot];
    record_fault(worker_status);
    record_fault(node.publication_status);
    stop_submission();
    if (!quarantined()) {
      record_fault(observe_completion(node.fence.record_after_completion(node.stream), true));
      node.recorded = true;
    }
    if (is_ok(fault)) {
      node.completed = true;
      ++slot.next;
    }
    slot.host_phase = HostPhase::none;
    --host_jobs;
    host_bytes -= node.host_charge;
    dispatched = nullptr;
    return fault;
  }

  // Back-pressure a node while an earlier or concurrent call still owns state
  // it reuses: a stateful stage's previous block, a block-retired reuse
  // domain, or GPU-complete storage whose prior use has not finished.
  Status State::reuse_gate(std::size_t slot_index, std::size_t index, Pressure& cause) noexcept {
    if (!overlap) return success();
    const Slot& current = slots[slot_index];
    const NodeRuntime& target = current.nodes[index];
    for (std::size_t prior_slot = 0; prior_slot < slots.size(); ++prior_slot) {
      const Slot& prior = slots[prior_slot];
      if (!prior.active || prior.sequence > current.sequence) continue;
      for (std::size_t prior_node = 0; prior_node < prior.nodes.size(); ++prior_node) {
        const NodeRuntime& previous = prior.nodes[prior_node];
        if (prior_slot == slot_index && prior_node == index) continue;
        const bool earlier_block = prior.sequence < current.sequence;
        if (earlier_block && prior_node == index &&
            (target.definition->info.capabilities & kStatefulAcrossBlocks) && !previous.completed) {
          cause = Pressure::stateful;
          return work_limit("earlier stateful call is not complete");
        }
        bool retired = false, gpu = false;
        if (earlier_block && prior_node == index) {
          retired = target.definition->info.reuse == ReusePolicy::block_retired;
          gpu = target.definition->info.reuse == ReusePolicy::gpu_complete ||
                target.definition->info.workspace.policy == ScratchPolicy::shared_serialized;
        }
        for (const ModelBinding& binding : target.definition->bindings)
          for (const ModelBinding& other : previous.definition->bindings)
            if (binding.model == other.model)
              for (const OwnedModel* model : models)
                if (model->handle.object == binding.model) {
                  retired |= earlier_block && model->info.reuse == ReusePolicy::block_retired;
                  gpu |= model->info.reuse == ReusePolicy::gpu_complete;
                }
        if (retired) {
          cause = Pressure::reuse_domain;
          return work_limit("earlier block owns a mutable reuse domain");
        }
        if (gpu && previous.issued) {
          if (!previous.completed) {
            cause = Pressure::reuse_domain;
            return work_limit("prior call has not completed");
          }
          bool complete = false;
          Status status = observe_completion(previous.fence.query(complete));
          if (!is_ok(status)) return status;
          if (!complete) {
            cause = Pressure::reuse_domain;
            return work_limit("prior GPU use has not completed");
          }
        }
      }
    }
    return success();
  }

  // Advance one slot through the stage order until it finishes or blocks.
  // Host stages go through phases copy -> queued -> running on the worker.
  StepResult State::walk(std::size_t slot_index) noexcept {
    Slot& slot = slots[slot_index];
    stop_submission();
    if (!is_ok(fault)) return result(slot, StepState::failed);
    while (slot.next < order.size()) {
      if (stop_submission()) return result(slot, StepState::failed);
      NodeRuntime& node = slot.nodes[order[slot.next]];
      if (slot.host_phase == HostPhase::running || slot.host_phase == HostPhase::queued)
        return result(slot, StepState::in_flight, Pressure::host_worker);
      if (slot.host_phase == HostPhase::copy) {
        bool ready_now = false;
        Status status = observe_completion(node.fence.query(ready_now));
        if (!is_ok(status)) {
          record_fault(status);
          return result(slot, StepState::failed);
        }
        if (!ready_now) return result(slot, StepState::in_flight, Pressure::host_worker);
        host_queue[(queue_head + queue_count) % host_queue.size()] = &node;
        ++queue_count;
        slot.host_phase = HostPhase::queued;
        dispatch();
        return result(slot, StepState::in_flight, Pressure::host_worker);
      }

      Pressure cause = Pressure::none;
      Status status = reuse_gate(slot_index, node.index, cause);
      if (!is_ok(status)) {
        if (status.code == StatusCode::work_limit && !quarantined())
          return result(slot, StepState::in_flight, cause);
        record_fault(status);
        return result(slot, StepState::failed);
      }
      status = graph_gate(node);
      if (!is_ok(status)) {
        if (status.code == StatusCode::work_limit && !quarantined())
          return result(slot, StepState::in_flight, Pressure::progress);
        record_fault(status);
        return result(slot, StepState::failed);
      }
      status = model_workspace_gate(node);
      if (!is_ok(status)) {
        if (status.code == StatusCode::work_limit && !quarantined())
          return result(slot, StepState::in_flight, Pressure::reuse_domain);
        record_fault(status);
        return result(slot, StepState::failed);
      }

      const bool host_node = (node.definition->info.capabilities & kHostStage) != 0;
      if (host_node) {
        if (host_jobs == overlap_options.host_queue_depth)
          return result(slot,
                        StepState::in_flight,
                        overlap ? Pressure::host_queue : Pressure::host_worker);
        if (node.host_charge > overlap_options.host_queue_bytes - host_bytes)
          return result(slot, StepState::in_flight, Pressure::host_bytes);
        ++host_jobs;
        host_bytes += node.host_charge;
      }

      status = bind_inputs(*this, node);
      if (!is_ok(status)) {
        record_fault(status);
        return result(slot, StepState::failed);
      }
      status = configure_call(*this, node);
      if (!is_ok(status)) {
        record_fault(status);
        return result(slot, StepState::failed);
      }
      node.issued = true;
      if (stop_submission()) return result(slot, StepState::failed);
      if (host_node) {
        status = host_copies(*this, node);
        if (is_ok(status))
          status = observe_completion(node.fence.record_after_completion(node.stream), true);
        if (!is_ok(status)) {
          record_fault(status);
          return result(slot, StepState::failed);
        }
        node.recorded = true;
        slot.host_phase = HostPhase::copy;
        return result(slot, StepState::in_flight, Pressure::host_worker);
      }

      record_fault(execute_stage(node));
      record_fault(node.publication_status);
      stop_submission();
      if (!quarantined()) {
        record_fault(observe_completion(node.fence.record_after_completion(node.stream), true));
        node.recorded = true;
        if (is_ok(fault)) record_fault(record_model_workspace_uses(node));
      }
      if (!is_ok(fault)) return result(slot, StepState::failed);
      node.completed = true;
      ++slot.next;
    }

    slot.done = true;
    bool complete = false;
    Status status = collect(slot, complete, !overlap);
    if (!is_ok(status)) {
      record_fault(status);
      return result(slot, StepState::failed);
    }
    return result(slot,
                  complete ? StepState::completed : StepState::in_flight,
                  slot.exports ? Pressure::retained_output : Pressure::none);
  }

  // Walk active slots in admission order and retire completed overlap slots.
  StepResult State::progress() noexcept {
    stop_submission();
    if (!is_ok(fault)) return {StepState::failed, Pressure::none, -1, fault};
    if (!is_ok(worker_result())) return {StepState::failed, Pressure::none, -1, fault};
    dispatch();
    StepResult answer{StepState::completed, Pressure::none, -1, success()};
    std::uint64_t from = 0;
    for (std::size_t visit = 0; visit < slots.size(); ++visit) {
      std::size_t selected = slots.size();
      std::uint64_t sequence = std::numeric_limits<std::uint64_t>::max();
      for (std::size_t slot_index = 0; slot_index < slots.size(); ++slot_index)
        if (slots[slot_index].active && slots[slot_index].sequence >= from &&
            slots[slot_index].sequence < sequence) {
          selected = slot_index;
          sequence = slots[slot_index].sequence;
        }
      if (selected == slots.size()) break;
      Slot& slot = slots[selected];
      StepResult value = walk(selected);
      if (value.state == StepState::failed) return value;
      if (value.state != StepState::completed || answer.block_index == -1) answer = value;
      if (overlap && !slot.unread && !slot.frame && !slot.exports) {
        bool complete = false;
        Status status = collect(slot, complete);
        if (!is_ok(status)) {
          record_fault(status);
          return result(slot, StepState::failed);
        }
        if (complete) {
          retire(slot);
          if (!is_ok(fault)) return result(slot, StepState::failed);
        }
      }
      from = sequence + 1;
    }
    return answer;
  }

  // With planning, a block must be the next partition of the planned window
  // span: aligned to the selected window count, with the transmit rows its
  // windows hear, which never exceed the planned rows.
  Status State::planned_header(const BlockHeader& header) const noexcept {
    if (!planning) return success();
    const PlanningData& plan = *planning;
    const std::int64_t first = plan.options.first_window;
    const std::int64_t count = plan.collection_windows;
    const std::int32_t windows = plan.report.shape.windows;
    if (windows <= 0 || header.window_begin < first || header.window_begin - first >= count)
      return invalid("block is outside the planned window span");
    const std::int64_t offset = header.window_begin - first;
    const std::int64_t actual = std::min<std::int64_t>(windows, count - offset);
    if (offset % windows || header.window_count != actual)
      return invalid("block shape differs from the selected physical partition");
    std::int32_t transmissions = 0;
    const Status status = planning_block_transmissions(*this,
                                                       header.window_begin,
                                                       header.window_count,
                                                       transmissions);
    if (!is_ok(status)) return status;
    if (header.tx_count != transmissions)
      return invalid("block transmit rows differ from the timeline's history");
    if (transmissions > plan.report.shape.transmissions)
      return failure(StatusCode::work_limit, "block transmit rows exceed the memory plan");
    return success();
  }

  // Admit a block into a free slot. External inputs are fully checked before
  // any owner callback; then the slot is reset, inputs retained and the scene
  // owner ordered on every prepared stream.
  Status State::admit(const std::shared_ptr<State>& self,
                      const BlockHeader& header,
                      std::span<const InputBinding> input,
                      std::size_t& selected) noexcept {
    if (stop_submission() || !is_ok(fault)) return fault;
    Status status = validate(header, kPulseBlockId);
    if (!is_ok(status)) return status;
    status = planned_header(header);
    if (!is_ok(status)) return status;
    if (header.run_id != run.run_id ||
        (overlap && header.window_count > overlap_options.maximum_windows_per_block))
      return invalid("block run identity or window bound differs");
    if (input.size() != ingress.size()) return invalid("external input set differs");

    selected = slots.size();
    for (std::size_t slot_index = 0; slot_index < slots.size(); ++slot_index)
      if (!slots[slot_index].active) {
        selected = slot_index;
        break;
      }
    if (selected == slots.size()) return work_limit("block slots are occupied");
    Slot& slot = slots[selected];
    // Complete type/size/duplicate preflight before any owner callback.
    for (std::size_t i = 0; i < input.size(); ++i) {
      const InputBinding& binding = input[i];
      const Ingress* endpoint = nullptr;
      for (const Ingress& candidate : ingress)
        if (candidate.node == binding.node && candidate.port == binding.port) endpoint = &candidate;
      if (!endpoint || !binding.message.data || binding.message.bytes > endpoint->capacity.bytes ||
          !binding.message.owner.state ||
          binding.message.contract !=
              slot.nodes[binding.node].definition->info.inputs[binding.port].contract)
        return invalid("external input contract, owner or capacity differs");
      for (std::size_t j = 0; j < i; ++j)
        if (input[j].node == binding.node && input[j].port == binding.port)
          return invalid("duplicate external input");
      status = publication_view(slot.nodes[binding.node],
                                0,
                                binding.message.contract,
                                binding.message.data,
                                binding.message.bytes,
                                binding.message.owner,
                                &header);
      static_cast<void>(observe_status(status));  // Returns its argument.
      if (!is_ok(status)) {
        if (quarantined()) {
          quarantine = self;
          record_fault(status);
        }
        return status;
      }
      status = input_capacity(*endpoint, binding.message, options.device);
      static_cast<void>(observe_status(status));  // Returns its argument.
      if (!is_ok(status)) {
        if (quarantined()) {
          quarantine = self;
          record_fault(status);
        }
        return status;
      }
    }

    if (next_sequence == std::numeric_limits<std::uint64_t>::max() ||
        slot.generation == std::numeric_limits<std::uint64_t>::max())
      return work_limit("slot generation exhausted");
    if (stop_submission()) return fault;
    quarantine = self;
    safe_to_release = false;
    slot.header = header;
    slot.active = true;
    slot.done = false;
    slot.next = 0;
    slot.sequence = next_sequence++;
    ++slot.generation;
    slot.exports_closed = false;
    slot.unread = overlap;
    if (overlap) ++completion_credits;
    for (NodeRuntime& node : slot.nodes) {
      node.recorded = node.issued = node.completed = false;
      for (Message& message : node.outputs) {
        message.clear();
        record_fault(setup_fault);
        if (stop_submission() || !is_ok(fault)) return fault;
      }
    }
    for (ExternalUse& use : slot.external) {
      use.used = false;
      use.recorded = false;
    }

    for (const InputBinding& binding : input)
      for (std::size_t i = 0; i < ingress.size(); ++i)
        if (ingress[i].node == binding.node && ingress[i].port == binding.port) {
          Message& message = slot.ingress[i];
          if (stop_submission()) return fault;
          status = observe_status(retain(binding.message.owner));
          if (!is_ok(status)) {
            record_fault(status);
            return status;
          }
          message.retained = binding.message.owner;
          std::memcpy(message.storage.data(), binding.message.data, binding.message.bytes);
          message.view = {binding.message.contract,
                          message.storage.data(),
                          binding.message.bytes,
                          message.retained};
          message.present = true;
        }

    if (stop_submission()) return fault;
    status = observe_status(ready(scene_owner, streams.front()));
    if (is_ok(status))
      for (const Stream& stream : streams) {
        if (stop_submission()) return fault;
        status = observe_status(ready(scene_owner, stream));
        if (!is_ok(status)) break;
        if (stop_submission()) return fault;
        status = observe_status(use(scene_owner, stream));
        if (!is_ok(status)) break;
      }
    if (!is_ok(status)) record_fault(status);
    return status;
  }

  // Drain in-flight work, finish stages, and destroy stage and model objects.
  // Any uncertain completion keeps everything pinned in quarantine instead.
  Status State::shutdown() noexcept {
    closed = true;
    const auto release_safe = [&] {
      // A callback can retire a typed lease without using PreparedAllocator.
      const Status pools = pool_status();
      record_fault(setup_fault);
      record_fault(pools);
      stop_submission();
      if (!quarantined()) return true;
      safe_to_release = false;
      return false;
    };

    if (!release_safe()) {
      stop_worker();
      static_cast<void>(worker_result());  // Records its failure in fault.
      return fault;
    }
    if (objects_destroyed) {
      // A repeated drain or facade destructor can install a fresh self pin.
      // Its caller already retains State, so retire that pin here too.
      quarantine.reset();
      return fault;
    }

    while (is_ok(fault) && !quarantined()) {
      StepResult value = progress();
      if (value.state == StepState::failed) break;
      const bool pending = collect_active_slots(*this);
      if (!pending || !is_ok(fault)) break;
      if (retained()) return work_limit("runtime output is retained");
      record_fault(synchronize());
      if (dispatched && !worker_done.load(std::memory_order_acquire)) {
        std::unique_lock lock(worker_mutex);
        worker_condition.wait(lock, [this] { return worker_done.load(std::memory_order_acquire); });
      }
    }

    stop_worker();
    static_cast<void>(worker_result());  // Records its failure in fault.
    if (!release_safe()) return fault;
    Status sync_status = synchronize();
    record_fault(sync_status);
    safe_to_release = is_ok(sync_status) && !quarantined();
    if (!release_safe()) return fault;
    if (retained()) return is_ok(fault) ? work_limit("runtime output is retained") : fault;
    if (safe_to_release) record_fault(clear_graphs());
    if (!release_safe()) return fault;
    record_fault(finish());
    if (!release_safe()) return fault;
    sync_status = synchronize();
    record_fault(sync_status);
    safe_to_release &= is_ok(sync_status) && !quarantined();

    if (safe_to_release) {
      if (!release_safe()) return fault;
      for (Slot& slot : slots) {
        for (NodeRuntime& node : slot.nodes)
          for (Message& message : node.outputs) {
            message.clear();
            if (!release_safe()) return fault;
          }
        for (Message& message : slot.ingress) {
          message.clear();
          if (!release_safe()) return fault;
        }
      }
      if (objects_started) {
        const auto destroy = [&](auto& handle) {
          if (handle.object) {
            auto* object = std::exchange(handle.object, nullptr);
            handle.factory.destroy(handle.factory.state, object);
            // Pipeline owns this exact module-owner reference. Keep it held
            // if destruction latched a fault before its release callback.
            if (!release_safe()) return false;
          }
          RegistryOwner owner = std::exchange(handle.owner, RegistryOwner{});
          if (owner.release) owner.release(owner.state);
          if (!release_safe()) return false;
          handle = {};
          return true;
        };
        for (auto& definition : std::ranges::reverse_view(definitions)) {
          if (!destroy(definition->handle)) return fault;
        }
        for (auto& model : std::ranges::reverse_view(models)) {
          if (!destroy(model->handle)) return fault;
        }
      }
      if (!release_safe()) return fault;
      // The final retained caller owner can itself use the saved allocator.
      // Release it while this operation and self pin still own State/pools.
      ContractOwner retired_scene = std::exchange(scene_owner, ContractOwner{});
      release(retired_scene);
      if (!release_safe()) return fault;
      objects_destroyed = true;
      quarantine.reset();
    }
    return fault;
  }
}  // namespace curf::executor_detail

namespace curf {
  namespace {
    StepResult busy() noexcept {
      return {StepState::back_pressure,
              Pressure::progress,
              -1,
              work_limit("executor operation is active")};
    }

    // Takes over the caller's reference (`reference` is left empty) and drops
    // it after the operation below ends.
    void release_reference(std::shared_ptr<executor_detail::State>& reference,
                           std::size_t index,
                           bool frame) noexcept {
      const std::shared_ptr<executor_detail::State> state = std::move(reference);
      {
        std::lock_guard lock(state->control);
        if (frame)
          state->slots[index].pending_frame_reset = true;
        else
          ++state->slots[index].pending_releases;
      }
      executor_detail::Operation operation(state);
      // end() applies pending releases and finalizes a closed run if safe.
    }
  }  // namespace

  Status QueuedExecutor::graph_stats(GraphStats& output) const noexcept {
    executor_detail::Operation operation(state_);
    if (!state_) return invalid("executor is not prepared");
    if (!operation.acquired) return work_limit("executor operation is active");
    output = state_->graph_statistics;
    return success();
  }

  Status OneSlotExecutor::graph_stats(GraphStats& output) const noexcept {
    executor_detail::Operation operation(state_);
    if (!state_) return invalid("executor is not prepared");
    if (!operation.acquired) return work_limit("executor operation is active");
    output = state_->graph_statistics;
    return success();
  }

  OneSlotExecutor::~OneSlotExecutor() {
    if (state_) {
      executor_detail::Operation operation(state_);
      if (operation.acquired) {
        state_->quarantine = state_;
        // A destructor cannot report a failure.
        static_cast<void>(state_->shutdown());
      } else {
        std::lock_guard lock(state_->control);
        state_->pending_close = true;
      }
    }
  }

  QueuedExecutor::~QueuedExecutor() {
    if (state_) {
      executor_detail::Operation operation(state_);
      if (operation.acquired) {
        state_->quarantine = state_;
        // A destructor cannot report a failure.
        static_cast<void>(state_->shutdown());
      } else {
        std::lock_guard lock(state_->control);
        state_->pending_close = true;
      }
    }
  }

  StepResult OneSlotExecutor::step(const BlockHeader& header) noexcept {
    using namespace executor_detail;
    Operation operation(state_);
    if (!state_) return {};
    if (!operation.acquired) return busy();
    if (state_->closed) return {};
    State& state = *state_;
    Slot& slot = state.slots[0];
    if (!is_ok(state.fault)) return state.result(slot, StepState::failed);
    if (state.stopped.load(std::memory_order_acquire))
      return {StepState::failed, Pressure::none, header.block_index, stopped_status()};
    Status status = validate(header, kPulseBlockId);
    if (!is_ok(status) || header.run_id != state.run.run_id)
      return {StepState::failed,
              Pressure::none,
              header.block_index,
              is_ok(status) ? invalid("block run identity differs") : status};
    status = state.planned_header(header);
    if (!is_ok(status)) return {StepState::failed, Pressure::none, header.block_index, status};
    if (slot.active) {
      StepResult previous = state.progress();
      if (previous.state == StepState::failed) return previous;
      if (previous.state != StepState::completed)
        return state.result(slot,
                            StepState::back_pressure,
                            slot.exports                         ? Pressure::retained_output
                            : slot.host_phase != HostPhase::none ? Pressure::host_worker
                                                                 : Pressure::block_slot);
      state.retire(slot);
      if (!is_ok(state.fault)) return state.result(slot, StepState::failed);
    }

    std::size_t selected = 0;
    status = state.admit(state_, header, {}, selected);
    if (!is_ok(status)) return {StepState::failed, Pressure::none, header.block_index, status};
    StepResult value = state.progress();
    if (value.state != StepState::failed) value.state = StepState::accepted;
    return value;
  }

  StepResult OneSlotExecutor::poll() noexcept {
    executor_detail::Operation operation(state_);
    if (!state_) return {};
    if (!operation.acquired) return busy();
    return state_->progress();
  }

  StepResult QueuedExecutor::submit(const BlockHeader& header,
                                    std::span<const InputBinding> input) noexcept {
    using namespace executor_detail;
    Operation operation(state_);
    if (!state_) return {};
    if (!operation.acquired) return busy();
    if (state_->closed) return {};
    State& state = *state_;
    if (state.stopped.load(std::memory_order_acquire))
      return {StepState::failed, Pressure::none, header.block_index, stopped_status()};
    if (state.planning) {
      Status status = validate(header, kPulseBlockId);
      if (is_ok(status) && header.run_id != state.run.run_id)
        status = invalid("block run identity differs");
      if (is_ok(status)) status = state.planned_header(header);
      if (!is_ok(status)) return {StepState::failed, Pressure::none, header.block_index, status};
    }
    StepResult previous = state.progress();
    if (previous.state == StepState::failed) return previous;
    if (state.completion_credits == state.overlap_options.completed_queue_depth) {
      bool unread = false, retained = false;
      for (const Slot& slot : state.slots) {
        unread |= slot.unread;
        retained |= slot.frame || slot.exports != 0;
      }
      const Pressure cause = unread     ? Pressure::completed_queue
                             : retained ? Pressure::retained_output
                                        : Pressure::block_slot;
      return {StepState::back_pressure,
              cause,
              header.block_index,
              work_limit(
                  "completion credit is held by unread output, a live export, or a pending tail")};
    }

    bool available = false;
    for (const Slot& slot : state.slots) available |= !slot.active;
    if (!available)
      return {StepState::back_pressure,
              Pressure::block_slot,
              header.block_index,
              work_limit("block slots are occupied")};
    std::size_t selected = 0;
    Status status = state.admit(state_, header, input, selected);
    if (!is_ok(status)) return {StepState::failed, Pressure::none, header.block_index, status};
    StepResult value = state.progress();
    if (value.state == StepState::failed)
      return value;  // Accepted work is poisoned; never retry it.
    return state.result(state.slots[selected], StepState::accepted);
  }

  StepResult QueuedExecutor::poll() noexcept {
    executor_detail::Operation operation(state_);
    if (!state_) return {};
    if (!operation.acquired) return busy();
    return state_->progress();
  }

  Status QueuedExecutor::take(CompletedBlock& output) noexcept {
    using namespace executor_detail;
    Operation operation(state_);
    if (!state_ || output.valid()) return invalid("completed output is unavailable");
    if (!operation.acquired) return work_limit("executor operation is active");
    if (state_->closed) return invalid("completed output is unavailable");
    StepResult value = state_->progress();
    if (value.state == StepState::failed) return value.status;
    std::size_t first = state_->slots.size();
    std::uint64_t sequence = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t i = 0; i < state_->slots.size(); ++i) {
      const Slot& slot = state_->slots[i];
      if (slot.unread && slot.sequence < sequence) {
        first = i;
        sequence = slot.sequence;
      }
    }

    if (first == state_->slots.size()) return work_limit("no unread completed block");
    Slot& slot = state_->slots[first];
    bool complete = false;
    Status status = state_->collect(slot, complete, false);
    if (!is_ok(status)) {
      state_->record_fault(status);
      return status;
    }
    if (!complete) return work_limit("oldest block is still executing");
    slot.unread = false;
    slot.frame = true;
    output.state_ = state_;
    output.slot_ = first;
    output.generation_ = slot.generation;
    return success();
  }

  Status QueuedExecutor::quiescent(bool& idle) noexcept {
    using namespace executor_detail;
    idle = false;
    Operation operation(state_);
    if (!state_) return invalid("executor is not prepared");
    if (!operation.acquired) return work_limit("executor operation is active");
    if (state_->closed) return invalid("executor is closed");
    if (!is_ok(state_->fault)) return state_->fault;
    // A query only: taken blocks have completed, so nothing needs to progress.
    idle = (state_->queue_count == 0u) && (state_->dispatched == nullptr);
    for (const Slot& slot : state_->slots) idle = idle && !(slot.active && slot.unread);
    return success();
  }

  void QueuedExecutor::latch_fault(Status fault) noexcept {
    using namespace executor_detail;
    if (!state_ || is_ok(fault)) return;
    Operation operation(state_);
    if (operation.acquired) {
      state_->record_fault(fault);
      return;
    }
    std::lock_guard lock(state_->control);
    first_error(state_->pending_fault, fault);
  }

  bool OneSlotExecutor::published(std::size_t node, std::size_t port) const noexcept {
    using namespace executor_detail;
    Operation operation(state_);
    if (!state_ || !operation.acquired) return false;
    const Slot& slot = state_->slots[0];
    if (!slot.active || state_->closed || slot.exports_closed || node >= slot.nodes.size() ||
        port >= slot.nodes[node].outputs.size())
      return false;
    if ((slot.nodes[node].definition->info.capabilities & kHostStage) &&
        (slot.host_phase != HostPhase::none || !slot.nodes[node].recorded))
      return false;
    return slot.nodes[node].outputs[port].present;
  }

  Status OneSlotExecutor::output(std::size_t node, std::size_t port, OutputLease& output) noexcept {
    using namespace executor_detail;
    Operation operation(state_);
    if (!state_) return invalid("output is unavailable");
    if (!operation.acquired) return work_limit("executor operation is active");
    Slot& slot = state_->slots[0];
    if (output.valid() || !slot.active || state_->closed || slot.exports_closed ||
        node >= slot.nodes.size() || port >= slot.nodes[node].outputs.size())
      return invalid("output is unavailable");
    if ((slot.nodes[node].definition->info.capabilities & kHostStage) &&
        (slot.host_phase != HostPhase::none || !slot.nodes[node].recorded))
      return work_limit("host output is still being written");
    if (!slot.nodes[node].outputs[port].present) return invalid("output was not published");
    ++slot.exports;
    output.state_ = state_;
    output.node_ = node;
    output.port_ = port;
    output.slot_ = 0;
    output.generation_ = slot.generation;
    return success();
  }

  void OneSlotExecutor::stop() noexcept {
    if (state_) state_->stopped.store(true, std::memory_order_release);
  }

  void QueuedExecutor::stop() noexcept {
    if (state_) state_->stopped.store(true, std::memory_order_release);
  }

  Status OneSlotExecutor::drain() noexcept {
    executor_detail::Operation operation(state_);
    if (!state_) return invalid("executor is not prepared");
    if (!operation.acquired) {
      std::lock_guard lock(state_->control);
      state_->pending_close = true;
      return work_limit("executor operation is active");
    }
    state_->quarantine = state_;
    return state_->shutdown();
  }

  Status QueuedExecutor::drain() noexcept {
    executor_detail::Operation operation(state_);
    if (!state_) return invalid("executor is not prepared");
    if (!operation.acquired) {
      std::lock_guard lock(state_->control);
      state_->pending_close = true;
      return work_limit("executor operation is active");
    }
    state_->quarantine = state_;
    return state_->shutdown();
  }

  PoolStats OneSlotExecutor::device_stats() const noexcept {
    return state_ ? state_->device.stats() : PoolStats{};
  }

  PoolStats OneSlotExecutor::pinned_stats() const noexcept {
    return state_ ? state_->pinned.stats() : PoolStats{};
  }

  PoolStats QueuedExecutor::device_stats() const noexcept {
    return state_ ? state_->device.stats() : PoolStats{};
  }

  PoolStats QueuedExecutor::pinned_stats() const noexcept {
    return state_ ? state_->pinned.stats() : PoolStats{};
  }

  OutputLease::~OutputLease() { reset(); }

  OutputLease::OutputLease(OutputLease&& other) noexcept
      : state_(std::move(other.state_)),
        node_(other.node_),
        port_(other.port_),
        slot_(other.slot_),
        generation_(other.generation_) {}

  OutputLease& OutputLease::operator=(OutputLease&& other) noexcept {
    if (this != &other) {
      reset();
      state_ = std::move(other.state_);
      node_ = other.node_;
      port_ = other.port_;
      slot_ = other.slot_;
      generation_ = other.generation_;
    }
    return *this;
  }

  bool OutputLease::valid() const noexcept { return static_cast<bool>(state_); }

  MessageView OutputLease::view() const noexcept {
    return state_ ? state_->slots[slot_].nodes[node_].outputs[port_].view : MessageView{};
  }

  Status OutputLease::wait_ready(const Stream& stream) const noexcept {
    using namespace executor_detail;
    Operation operation(state_);
    if (!state_ || !stream.valid() || stream.device_id() != state_->options.device)
      return invalid("invalid output readiness stream");
    if (!operation.acquired) return work_limit("executor operation is active");
    Slot& slot = state_->slots[slot_];
    for (ExternalUse& consumer : slot.external)
      if (consumer.stream.handle() == stream.handle()) {
        consumer.used = true;
        state_->safe_to_release = false;
        state_->quarantine = state_;
        Status status = state_->observe_completion(slot.nodes[node_].fence.wait(stream));
        if (is_ok(status))
          status = state_->observe_status(ready(slot.nodes[node_].outputs[port_].retained, stream));
        state_->record_fault(status);
        return status;
      }
    return invalid("output stream was not prepared");
  }

  Status OutputLease::record_use(const Stream& stream) noexcept {
    using namespace executor_detail;
    Operation operation(state_);
    if (!state_) return invalid("invalid output consumer stream");
    if (!operation.acquired) {
      std::lock_guard lock(state_->control);
      if (stream.valid() && stream.device_id() != state_->options.device) {
        StatusCode expected = StatusCode::ok;
        state_->uncertainty_code.compare_exchange_strong(expected, StatusCode::invalid_argument);
        state_->permanent_quarantine.store(true, std::memory_order_release);
      }
      state_->pending_device_drain = true;
      first_error(state_->pending_fault, work_limit("output registration collided with progress"));
      return work_limit("executor operation is active");
    }
    if (!stream.valid() || stream.device_id() != state_->options.device) {
      Status status = invalid("invalid output consumer stream");
      if (stream.valid()) {
        StatusCode expected = StatusCode::ok;
        state_->uncertainty_code.compare_exchange_strong(expected, status.code);
        state_->permanent_quarantine = true;
      } else
        state_->device_drain_required = true;
      state_->safe_to_release = false;
      state_->quarantine = state_;
      state_->record_fault(status);
      return status;
    }
    Slot& slot = state_->slots[slot_];
    for (ExternalUse& consumer : slot.external)
      if (consumer.stream.handle() == stream.handle()) {
        consumer.used = true;
        state_->safe_to_release = false;
        state_->quarantine = state_;
        Status status =
            state_->observe_status(use(slot.nodes[node_].outputs[port_].retained, stream));
        if (!is_ok(status)) state_->record_fault(status);
        return status;
      }
    Status status = invalid("output consumer stream was not prepared");
    state_->device_drain_required = true;
    state_->safe_to_release = false;
    state_->quarantine = state_;
    state_->record_fault(status);
    return status;
  }

  void OutputLease::reset() noexcept {
    if (!state_) return;
    release_reference(state_, slot_, false);
  }

  CompletedBlock::~CompletedBlock() { reset(); }

  CompletedBlock::CompletedBlock(CompletedBlock&& other) noexcept
      : state_(std::move(other.state_)), slot_(other.slot_), generation_(other.generation_) {}

  CompletedBlock& CompletedBlock::operator=(CompletedBlock&& other) noexcept {
    if (this != &other) {
      reset();
      state_ = std::move(other.state_);
      slot_ = other.slot_;
      generation_ = other.generation_;
    }
    return *this;
  }

  bool CompletedBlock::valid() const noexcept { return static_cast<bool>(state_); }

  BlockHeader CompletedBlock::header() const noexcept {
    return state_ ? state_->slots[slot_].header : BlockHeader{};
  }

  std::uint64_t CompletedBlock::sequence() const noexcept {
    return state_ ? state_->slots[slot_].sequence : 0;
  }

  // Needs no operation guard: the held frame keeps this slot generation from
  // reuse, and its publications are final once the block completed.
  bool CompletedBlock::published(std::size_t node, std::size_t port) const noexcept {
    if (!state_) return false;
    const executor_detail::Slot& slot = state_->slots[slot_];
    return slot.generation == generation_ && slot.frame && node < slot.nodes.size() &&
           port < slot.nodes[node].outputs.size() && slot.nodes[node].outputs[port].present;
  }

  Status CompletedBlock::output(std::size_t node,
                                std::size_t port,
                                OutputLease& output) const noexcept {
    using namespace executor_detail;
    Operation operation(state_);
    if (!state_ || output.valid()) return invalid("completed output is unavailable");
    if (!operation.acquired) return work_limit("executor operation is active");
    Slot& slot = state_->slots[slot_];
    if (slot.generation != generation_ || !slot.frame || node >= slot.nodes.size() ||
        port >= slot.nodes[node].outputs.size())
      return invalid("completed output is unavailable");
    if (!slot.nodes[node].outputs[port].present) return invalid("output was not published");
    ++slot.exports;
    output.state_ = state_;
    output.slot_ = slot_;
    output.generation_ = generation_;
    output.node_ = node;
    output.port_ = port;
    return success();
  }

  void CompletedBlock::reset() noexcept {
    if (!state_) return;
    release_reference(state_, slot_, true);
  }
}  // namespace curf
