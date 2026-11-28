// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Checks that outputs and caller buffers outlive the runtime that wrote them.
 *
 * Stages run in a one-slot Pipeline; a delayed GPU consumer and a host
 * consumer then read the retained output leases after runtime teardown.
 * Caller-buffer models (receiver effects) are torn down
 * and their caller tensors read afterwards. Any unproven completion keeps all
 * backing alive (quarantine) instead of freeing memory a queue may still use.
 */
#include "harness.hpp"

namespace curf::testing::detail {
  namespace {
    // Pipeline source that publishes copies of the variant's fixture inputs.
    class FixtureInputStage final : public IStage {
      ProviderLease provider_;
      const CaseVariant& variant_;
      std::vector<PortInfo> ports_;
      static Status retain(void* /*state*/) noexcept { return success(); }
      static void release(void* /*state*/) noexcept {}
      static Status stream_callback(void* /*state*/, cudaStream_t /*stream*/) noexcept {
        return success();
      }

     public:
      FixtureInputStage(const CaseVariant& variant,
                        const StageInfo& subject,
                        ProviderStorage* provider)
          : provider_(provider), variant_(variant) {
        ports_.assign(subject.inputs, subject.inputs + subject.input_count);
      }

      [[nodiscard]] StageInfo info() const noexcept override {
        return {"curf.testing.fixture_input",
                nullptr,
                0,
                ports_.data(),
                static_cast<std::int32_t>(ports_.size()),
                nullptr,
                0,
                0,
                {}};
      }

      Status configure(const Params& /*params*/,
                       const ModelBindings& /*models*/) noexcept override {
        return success();
      }

      Status prepare(const RunContext& /*run*/) noexcept override { return success(); }

      Status execute(BlockContext& context,
                     const Inputs& /*inputs*/,
                     Outputs& outputs) noexcept override {
        try {
          for (std::size_t port = 0; port < variant_.input_count; ++port) {
            const InputFixture& input = variant_.inputs[port];
            PlainBytes view;
            view.resize(input.view_bytes);
            std::memcpy(view.data(), input.view, input.view_bytes);
            for (std::size_t tensor_index = 0; tensor_index < input.tensor_count; ++tensor_index) {
              TensorView target{};
              need(context.output_tensor(port, tensor_index, target));
              const TensorFixture& source = input.tensors[tensor_index];
              if (target.device == Device::cuda)
                need(cuda_status(cudaMemcpyAsync(target.data,
                                                 source.values,
                                                 source.value_bytes,
                                                 cudaMemcpyHostToDevice,
                                                 context.stream())));
              else
                std::memcpy(target.data, source.values, source.value_bytes);
              std::memcpy(view.data() + source.view_offset, &target, sizeof(target));
            }
            need(outputs.publish(port,
                                 input.contract,
                                 view.data(),
                                 input.view_bytes,
                                 {this, retain, release, stream_callback, stream_callback}));
          }
          return success();
        } catch (const Problem& problem) {
          return problem.status;
        } catch (...) {
          return failure(StatusCode::out_of_memory, "fixture input copy failed");
        }
      }

      Status finish(const RunContext& /*run*/) noexcept override { return success(); }
    };
  }  // namespace

  ContractOwner make_prepared_provider_owner(ProviderStorage* storage) {
    return (new RuntimeProviderOwner(storage))->owner();
  }

  namespace {
    // A caller-buffer check needs a successful variant whose every output
    // tensor has a full-size independent reference.
    bool complete_caller_references(const CaseVariant& variant) noexcept {
      if (!variant.outputs || !variant.output_count || !variant.expected ||
          !variant.expected_count || variant.expected_prepare != StatusCode::ok ||
          variant.expected_execute != StatusCode::ok || variant.expected_finish != StatusCode::ok ||
          variant.expected_wait_ready != StatusCode::ok ||
          variant.expected_record_use != StatusCode::ok || variant.expected_owner_on_error)
        return false;
      for (std::size_t port = 0; port < variant.output_count; ++port) {
        const OutputFixture& output = variant.outputs[port];
        if (!output.tensors || !output.tensor_count) return false;
        for (std::size_t tensor_index = 0; tensor_index < output.tensor_count; ++tensor_index) {
          TensorLayout layout;
          const TensorSpec& spec = output.tensors[tensor_index];
          if (!is_ok(dense_layout(spec.dtype, {spec.shape, spec.rank}, layout)) || !layout.bytes)
            return false;
          bool covered = false;
          for (std::size_t expected_index = 0; expected_index < variant.expected_count;
               ++expected_index) {
            const ExpectedTensor& expected = variant.expected[expected_index];
            if (expected.port == port && expected.tensor == tensor_index && expected.values &&
                expected.value_bytes == layout.bytes)
              covered = true;
          }
          if (!covered) return false;
        }
      }
      return true;
    }

    bool caller_buffer_subject(const RegisteredType& type,
                               const CaseDefinition& definition,
                               const CaseVariant& variant) noexcept {
      return type.kind == RegisteredKind::model && (type.model != nullptr) &&
             (definition.invoke_model != nullptr) &&
             (((definition.checks & kPreparedRunContext) != 0u) || definition.model_count != 0) &&
             same_text(type.model->info.interface_id, "IReceiverEffect") &&
             complete_caller_references(variant);
    }

    // Caller-buffer proof for a model: invoke once, tear the model and runtime
    // down, then read the caller's tensors from delayed GPU and host readers.
    // Heap-allocated so an unproven completion can leak it whole.
    struct ModelCallerRun {
      ProviderLease provider;
      HarnessLifetime lifetime;
      ModelCallerStorage storage;
      ContractOwner runtime_guard{};

      ModelCallerRun(const RegisteredType& type,
                     const CaseDefinition& definition,
                     const CaseVariant& variant,
                     const RunOptions& options,
                     Providers& providers)
          : provider(providers.storage),
            lifetime(type, definition, variant, options, providers.quarantined, providers.storage),
            storage(options.timeout_ms) {
        lifetime.get().model_caller = &storage;
      }

      Harness& harness() noexcept { return lifetime.get(); }

      // Invoke the model and record the caller's input bytes before teardown.
      void before(Registry& registry, Emitter& emit) {
        Harness& caller = harness();
        caller.create(registry);
        if (caller.preparation_status.code == StatusCode::cuda_error)
          caller.fail_completion(caller.preparation_status);
        emit.grade(CheckId::ownership,
                   "ownership.caller_prepare_status",
                   is_ok(caller.preparation_status),
                   caller.preparation_status,
                   static_cast<double>(caller.preparation_status.code),
                   0,
                   "actual same model prepares in its real bound runtime context");
        need(caller.preparation_status);

        caller.load_inputs();
        need(caller.wait(caller.producer, "caller.inputs.complete"));
        const Status status = caller.execute();
        if (status.code == StatusCode::cuda_error) caller.fail_completion(status);
        emit.grade(CheckId::ownership,
                   "ownership.caller_enqueue_status",
                   is_ok(status),
                   status,
                   static_cast<double>(status.code),
                   0,
                   "one actual caller-buffer invocation succeeds");
        // Even a failed method can have queued work. Prove completion before cleanup.
        need(caller.wait(caller.stream, "caller.before_teardown.complete"));
        need(status);

        require(caller.copy_outputs(emit), "caller output copy failed");
        for (ModelCallerStorage::Buffer& buffer : storage.buffers) {
          if (buffer.output || !buffer.source.layout().bytes) continue;
          if (buffer.source.device() == Device::cuda)
            need(cuda_status(cudaMemcpyAsync(buffer.before.data(),
                                             buffer.source.data(),
                                             buffer.source.layout().bytes,
                                             cudaMemcpyDeviceToHost,
                                             caller.stream.handle())));
          else
            std::memcpy(buffer.before.data(), buffer.source.data(), buffer.source.layout().bytes);
        }
        need(caller.wait(caller.stream, "caller.before_reference.complete"));
        require(
            grade_outputs(caller, emit, CheckId::ownership, "ownership.caller_before_reference"),
            "caller full independent pre-teardown reference failed");
      }

      // Destroy the model and runtime; keep only the caller's source tensors.
      void detach(Emitter& emit) {
        Harness& caller = harness();
        require((caller.prepared_provider_owner.state != nullptr) && caller.prepared_context(),
                "caller-buffer teardown needs its real prepared provider guard");
        const ContractOwner guard_owner = caller.prepared_provider_owner;
        need(guard_owner.retain(guard_owner.state));
        runtime_guard = guard_owner;
        const Status status = caller.close();
        need(status);
        caller.prepared_executor.reset();
        caller.prepared_pipeline.reset();

        // Only our guard may still reference the runtime provider owner.
        const auto* guard = static_cast<const RuntimeProviderOwner*>(runtime_guard.state);
        bool gone = caller.prepared_adapter_destroyed && (caller.model.object == nullptr) &&
                    (caller.stage.object == nullptr) && (caller.binding_stage.object == nullptr) &&
                    guard->references.load(std::memory_order_acquire) == 1;
        for (const ModelObject& model : caller.models) gone &= model.object == nullptr;
        if (!gone)
          caller.fail_completion(
              failure(StatusCode::io_error,
                      "caller-buffer runtime still retains actual model backing"));
        need(caller.completion_status);
        emit.grade(
            CheckId::ownership,
            "ownership.caller_runtime_destroyed",
            gone,
            success(),
            gone ? 1 : 0,
            1,
            "actual model destroy callbacks and runtime teardown complete before delayed reads");

        // The retained source tensors are now the caller's only tensor references.
        caller.input.clear();
        caller.input_views.clear();
        caller.output.clear();
        caller.output_views.clear();
        caller.workspace.reset();
        caller.persistent.reset();
        storage.detached = true;
      }

      // Read every caller buffer after teardown from a gated GPU stream and a
      // host thread, proving both readers were really delayed.
      void copy_after(Emitter& emit) {
        Harness& caller = harness();
        require(storage.detached && storage.consumer.valid() && storage.consumer.owns_handle() &&
                    storage.primary.valid() && storage.primary.owns_handle(),
                "caller-buffer delayed copy lost its owning stream or teardown proof");
        for (const ModelCallerStorage::Buffer& buffer : storage.buffers)
          require(buffer.source.valid() &&
                      ((buffer.source.layout().bytes == 0u) || buffer.source.lease().valid()),
                  "caller-buffer delayed copy lost its actual source lease");

        Status status = storage.gate.arm(storage.consumer.handle());
        if (!is_ok(status)) caller.fail_completion(status);
        need(status);
        if (!storage.gate.wait()) {
          caller.fail_completion(failure(StatusCode::io_error,
                                         "caller-buffer GPU consumer did not enter its real gate"));
          need(caller.completion_status);
        }
        for (const ModelCallerStorage::Buffer& buffer : storage.buffers)
          if (buffer.source.device() == Device::cuda && buffer.source.layout().bytes) {
            const Status copy_status = cuda_status(cudaMemcpyAsync(buffer.after.data(),
                                                                   buffer.source.data(),
                                                                   buffer.source.layout().bytes,
                                                                   cudaMemcpyDeviceToHost,
                                                                   storage.consumer.handle()));
            if (!is_ok(copy_status)) caller.fail_completion(copy_status);
            need(copy_status);
          }
        status = storage.copied.record_after_completion(storage.consumer);
        if (!is_ok(status)) caller.fail_completion(status);
        need(status);
        bool done = false;
        status = storage.copied.query(done);
        if (!is_ok(status)) caller.fail_completion(status);
        need(status);
        require(!done, "caller-buffer consumer was not actually delayed after teardown");

        storage.host_reader = std::thread([this] {
          try {
            std::unique_lock lock(storage.mutex);
            storage.host_entered = true;
            storage.condition.notify_all();
            if (!storage.condition.wait_for(lock,
                                            std::chrono::milliseconds(harness().options.timeout_ms),
                                            [&] { return storage.release_host; }))
              storage.host_timeout = true;
            lock.unlock();
            for (const ModelCallerStorage::Buffer& buffer : storage.buffers)
              if (buffer.source.device() != Device::cuda && buffer.source.layout().bytes)
                std::memcpy(buffer.after.data(),
                            buffer.source.data(),
                            buffer.source.layout().bytes);
          } catch (...) {
            std::lock_guard lock(storage.mutex);
            storage.host_timeout = true;
          }
        });
        {
          std::unique_lock lock(storage.mutex);
          if (!storage.condition.wait_for(lock,
                                          std::chrono::milliseconds(caller.options.timeout_ms),
                                          [&] { return storage.host_entered; })) {
            caller.fail_completion(
                failure(StatusCode::io_error,
                        "caller-buffer host consumer did not enter its real gate"));
            need(caller.completion_status);
          }
        }

        storage.open();
        need(caller.wait(storage.consumer, "caller.consumer.complete"));
        storage.host_reader.join();
        require(!storage.gate.timed_out() && !storage.host_timeout,
                "caller-buffer delayed consumer exceeded its deadline");
        storage.copied_all = true;
        emit.grade(
            CheckId::ownership,
            "ownership.caller_delayed_copy",
            true,
            success(),
            1,
            1,
            "real delayed GPU and host reads complete after actual model/runtime destruction");
      }

      bool grade_after(Emitter& emit) {
        require(storage.copied_all, "caller-buffer contents were not actually copied");
        bool passed = true;
        for (const ModelCallerStorage::Buffer& buffer : storage.buffers) {
          if (buffer.output)
            for (std::size_t expected_index = 0; expected_index < harness().variant.expected_count;
                 ++expected_index) {
              const ExpectedTensor& expected = harness().variant.expected[expected_index];
              if (expected.port != buffer.port || expected.tensor != buffer.tensor) continue;
              const ComparisonResult result = compare(buffer.after, expected);
              passed &= result.passed;
              emit.grade(
                  CheckId::ownership,
                  "ownership.caller_after_reference",
                  result.passed,
                  result.status,
                  result.measured,
                  result.expected,
                  "post-teardown caller tensor meets its unchanged full independent reference");
            }
          const std::size_t bytes = buffer.before.layout().bytes;
          const bool same =
              (bytes == 0u) || std::memcmp(buffer.before.data(), buffer.after.data(), bytes) == 0;
          passed &= same;
          emit.grade(CheckId::ownership,
                     "ownership.caller_buffers_unchanged",
                     same,
                     success(),
                     same ? 0 : 1,
                     0,
                     "actual post-call caller input/output bytes survive teardown, including alias "
                     "inputs");
        }
        return passed;
      }

      // Release the readers and close the harness; the first completion
      // failure wins over the close status.
      Status finish() noexcept {
        Harness& caller = harness();
        if (!is_ok(caller.completion_status)) return caller.completion_status;
        storage.open();
        Status status = caller.wait(storage.consumer, "caller.cleanup.consumer");
        if (!is_ok(status)) return status;
        if (storage.host_reader.joinable()) {
          try {
            storage.host_reader.join();
          } catch (...) {
            status = failure(StatusCode::internal, "caller-buffer host reader join failed");
            caller.fail_completion(status);
            return status;
          }
        }
        status = caller.close();
        if (!is_ok(caller.completion_status)) return caller.completion_status;
        return status;
      }

      void release_completed_buffers(Emitter& emit) {
        Harness& caller = harness();
        require(is_ok(caller.completion_status) && caller.closed && storage.detached &&
                    !storage.host_reader.joinable(),
                "caller-buffer release requires proved completion and joined readers");
        storage.buffers.clear();
        bool released = true;
        for (const MemoryPool* pool : {&caller.device, &caller.pinned, &caller.host}) {
          const PoolStats stats = pool->stats();
          released &= (stats.leased_bytes == 0u) && (stats.live_allocations == 0u) &&
                      (stats.quarantined_bytes == 0u);
        }
        emit.grade(CheckId::ownership,
                   "ownership.caller_leases_released",
                   released,
                   success(),
                   released ? 0 : 1,
                   0,
                   "actual caller tensor leases release after completed reads; pool cache is not a "
                   "live lease");
      }

      ~ModelCallerRun() {
        if (runtime_guard.state) runtime_guard.release(runtime_guard.state);
      }
    };

    void run_model_caller_ownership(Registry& registry,
                                    const RegisteredType& type,
                                    const CaseDefinition& definition,
                                    const CaseVariant& variant,
                                    const RunOptions& options,
                                    Emitter& emit,
                                    Providers& providers) {
      auto owner = std::make_unique<ModelCallerRun>(type, definition, variant, options, providers);
      Status fault = success();
      try {
        owner->before(registry, emit);
        owner->detach(emit);
        owner->copy_after(emit);
        require(owner->grade_after(emit), "caller-buffer delayed contents differ");
      } catch (const Problem& problem) {
        fault = problem.status;
        if (fault.code == StatusCode::cuda_error) owner->harness().fail_completion(fault);
      } catch (...) {
        fault = failure(StatusCode::internal, "caller-buffer observation threw");
      }

      const Status closed = owner->finish();
      if (!is_ok(owner->harness().completion_status)) {
        providers.quarantined = true;
        owner->storage.open();
        const Status first = owner->harness().completion_status;
        // Quarantine leak: all live worker/tensor/runtime/provider backing stays together.
        owner.release();  // NOLINT(bugprone-unused-return-value)
        emit.grade(CheckId::ownership,
                   "ownership.caller_unproven_completion",
                   false,
                   first,
                   static_cast<double>(first.code),
                   0,
                   "first uncertain wait retains complete caller backing");
        return;
      }
      if (is_ok(fault)) fault = closed;
      if (owner->storage.detached) owner->release_completed_buffers(emit);
      emit.grade(CheckId::ownership,
                 "ownership.caller_completion",
                 is_ok(fault),
                 fault,
                 static_cast<double>(fault.code),
                 0,
                 "caller-buffer proof completes safely; no returned diagnostic owner credit");
    }

    // Leaks the OwnershipState and quarantines the providers when close
    // cannot prove completion, so queued work never touches freed memory.
    struct OwnershipLifetime {
      bool& quarantine;
      std::unique_ptr<OwnershipState> owned;

      OwnershipLifetime(const RegisteredType& type,
                        const CaseDefinition& definition,
                        const CaseVariant& variant,
                        const RunOptions& options,
                        Providers& providers)
          : quarantine(providers.quarantined),
            owned(std::make_unique<OwnershipState>(type,
                                                   definition,
                                                   variant,
                                                   options,
                                                   providers.storage)) {}

      Status close() noexcept {
        if (!owned) return success();
        const Status status = owned->close();
        if (!is_ok(owned->completion_status)) {
          quarantine = true;
          // Quarantine leak: unproven completion may still read the storage.
          owned.release();  // NOLINT(bugprone-unused-return-value)
        }
        return status;
      }

      // A destructor cannot report a failure.
      ~OwnershipLifetime() { static_cast<void>(close()); }
    };
  }  // namespace

  void run_ownership(Registry& registry,
                     const RegisteredType& type,
                     const CaseDefinition& definition,
                     const CaseVariant& variant,
                     const RunOptions& options,
                     Emitter& emit,
                     Providers& providers) {
    if (type.kind != RegisteredKind::stage) {
      if (caller_buffer_subject(type, definition, variant)) {
        run_model_caller_ownership(registry, type, definition, variant, options, emit, providers);
        return;
      }
      emit.pending(CheckId::ownership,
                   "ownership.retained_output",
                   type.model && same_text(type.model->info.interface_id, "IReceiverEffect")
                       ? "caller-buffer ownership needs a prepared successful invocation and "
                         "complete independent references for every destination; unreferenced "
                         "failure/scratch buffers remain required"
                       : "model provider needs a contract-specific ownership case");
      return;
    }

    OwnershipLifetime lifetime(type, definition, variant, options, providers);
    OwnershipState& state = *lifetime.owned;
    FactoryPhase& factory_phase = state.factory_phase;
    const auto close = [&] {
      const Status status = lifetime.close();
      if (!is_ok(state.completion_status))
        emit.grade(
            CheckId::ownership,
            "ownership.consumer_unproven_completion",
            false,
            state.completion_status,
            static_cast<double>(state.completion_status.code),
            0,
            "failed consumer/runtime completion retains ownership backing and provider storage");
      return status;
    };

    try {
      require(variant.input_count == static_cast<std::size_t>(type.stage->info.input_count) &&
                  variant.output_count == static_cast<std::size_t>(type.stage->info.output_count),
              "ownership fixture port counts differ from subject ports");

      // Pinned host copies that the delayed consumer fills after teardown.
      Stream& consumer = state.consumer;
      need(Stream::create(options.device, consumer));
      MemoryPool& pinned = state.pinned;
      need(MemoryPool::create({Device::host_pinned, -1, options.pinned_budget_bytes}, pinned));
      std::vector<OutputLease>& leases = state.leases;
      std::vector<std::vector<Tensor>>& copied = state.copied;
      leases.resize(variant.output_count);
      copied.resize(variant.output_count);
      for (std::size_t port = 0; port < variant.output_count; ++port) {
        copied[port].resize(variant.outputs[port].tensor_count);
        for (std::size_t tensor_index = 0; tensor_index < copied[port].size(); ++tensor_index) {
          const TensorSpec& spec = variant.outputs[port].tensors[tensor_index];
          need(Tensor::allocate(pinned,
                                spec.dtype,
                                std::span<const std::int64_t>(spec.shape, spec.rank),
                                consumer,
                                copied[port][tensor_index]));
        }
      }

      {
        // Build the subject, its models and a one-slot Pipeline, run one
        // block and keep its output leases while the runtime is torn down.
        state.pipeline = std::make_unique<Pipeline>();
        Pipeline& pipeline = *state.pipeline;
        StageObject& subject = state.subject;
        StageObject& input = state.input;
        config::Document*& document = state.document;
        config::Error detail;
        need(config::normalize_params(*type.schema, definition.params, document, detail));
        factory_phase = FactoryPhase::stage;
        const Status created = registry.create_stage(type.name, config::params(*document), subject);
        need(created);
        // Heap backing owns all handles and documents until transfer or a
        // proven safe close; no stack guard can drop asynchronous backing.
        require(stage_identity(subject.object->info(), type.stage->info),
                "ownership subject factory identity differs");
        factory_phase = FactoryPhase::none;

        std::vector<OutputCapacity> input_capacities, subject_capacities;
        std::vector<ModelObject>& bound = state.models;
        std::vector<config::Document*>& model_documents = state.model_documents;
        std::vector<ModelAttachment> attachments;
        std::vector<ModelAttachment> setup_attachments;
        std::vector<ModelBinding> borrowed;
        const bool explicit_path = explicit_setup_selected(definition);
        if (explicit_path) {
          const ExplicitStageTypes types =
              validate_explicit_setup(registry, type, definition, options);
          const std::vector<IModel*> indexed = create_explicit_models(registry,
                                                                      types,
                                                                      bound,
                                                                      model_documents,
                                                                      borrowed,
                                                                      factory_phase);
          state.auxiliary = make_explicit_auxiliary(registry, types, indexed, factory_phase);
          setup_attachments.reserve(bound.size());
          for (std::size_t model_index = 0; model_index < bound.size(); ++model_index)
            setup_attachments.push_back(
                {static_cast<std::uint32_t>(model_index), &bound[model_index], nullptr});
          attachments.reserve(borrowed.size());
          for (const ModelBinding& edge : borrowed)
            attachments.push_back({edge.slot, nullptr, edge.model});
        } else {
          const std::vector<RegisteredType> fixture_types =
              stage_fixture_types(registry, type, definition);
          bound.resize(definition.model_count);
          attachments.reserve(definition.model_count);
          for (std::size_t model_index = 0; model_index < definition.model_count; ++model_index) {
            const ModelFixture& model = definition.models[model_index];
            RegisteredType metadata{};
            need(registry.find(model.type_name, metadata));
            if (metadata.kind == RegisteredKind::stage) continue;
            model_documents.push_back(nullptr);
            config::Document*& parameters = model_documents.back();
            need(config::normalize_params(*metadata.schema, model.params, parameters, detail));
            factory_phase = FactoryPhase::bound_model;
            need(registry.create_model(model.type_name,
                                       config::params(*parameters),
                                       bound[model_index]));
            require(
                model_identity(bound[model_index].object, metadata.model->info) &&
                    model_interface(bound[model_index].object, metadata.model->info.interface_id),
                "ownership bound model factory identity differs");
            factory_phase = FactoryPhase::none;
            attachments.push_back({model.slot, &bound[model_index], nullptr});
            borrowed.push_back({model.slot, bound[model_index].object});
          }
          state.auxiliary =
              make_auxiliary_stages(registry, definition, fixture_types, borrowed, factory_phase);
        }

        std::vector<std::vector<TensorSpec>> input_specs(variant.input_count);
        for (std::size_t port = 0; port < variant.input_count; ++port) {
          for (std::size_t tensor_index = 0; tensor_index < variant.inputs[port].tensor_count;
               ++tensor_index)
            input_specs[port].push_back(variant.inputs[port].tensors[tensor_index].spec);
          input_capacities.push_back({variant.inputs[port].view_bytes,
                                      input_specs[port].data(),
                                      input_specs[port].size()});
        }
        for (std::size_t port = 0; port < variant.output_count; ++port)
          subject_capacities.push_back({variant.outputs[port].view_bytes,
                                        variant.outputs[port].tensors,
                                        variant.outputs[port].tensor_count});

        std::size_t input_node = 0, subject_node = 0;
        // A prepared module keeps the primary stream (0) it was given during
        // prepare, so its fixture producer runs on stream 1. Other subjects
        // use the opposite assignment.
        const bool primary_subject = (definition.checks & kPreparedRunContext) != 0;
        if (state.auxiliary) {
          state.setup = {new AuxiliaryConfigureStage(state.auxiliary, providers.storage),
                         {nullptr, nullptr, [](void*, IStage* stage) noexcept { delete stage; }},
                         {}};
          std::size_t setup_node = 0;
          need(pipeline.add({&state.setup,
                             &config::params(*document),
                             setup_attachments.data(),
                             setup_attachments.size()},
                            setup_node));
        }
        if (variant.input_count) {
          input = {new FixtureInputStage(variant, type.stage->info, providers.storage),
                   {nullptr, nullptr, [](void*, IStage* stage) noexcept { delete stage; }},
                   {}};
          need(pipeline.add({&input,
                             &config::params(*document),
                             nullptr,
                             0,
                             primary_subject ? 1u : 0u,
                             input_capacities.data(),
                             input_capacities.size(),
                             nullptr,
                             0},
                            input_node));
        }
        need(pipeline.add({&subject,
                           &config::params(*document),
                           attachments.data(),
                           attachments.size(),
                           primary_subject ? 0u : 1u,
                           subject_capacities.data(),
                           subject_capacities.size(),
                           nullptr,
                           0},
                          subject_node));
        // Output `port` of the input node feeds the subject input with the same index.
        for (std::size_t port = 0; port < variant.input_count; ++port)
          // NOLINTNEXTLINE(readability-suspicious-call-argument)
          need(pipeline.connect(input_node, port, subject_node, port));
        need(pipeline.seal());

        state.executor = std::make_unique<OneSlotExecutor>();
        OneSlotExecutor& executor = *state.executor;
        ExecutorOptions execution;
        execution.device = options.device;
        execution.stream_capacity = 2;
        execution.device_budget_bytes = options.device_budget_bytes;
        execution.pinned_budget_bytes = options.pinned_budget_bytes;
        execution.host_budget_bytes = options.host_budget_bytes;
        execution.external_streams = &consumer;
        execution.external_stream_count = 1;
        execution.limits = variant.limits;
        execution.rng = variant.rng;
        const Status prepared = executor.prepare(
            pipeline,
            {variant.header.run_id, options.device, nullptr, definition.scene, definition.phases},
            execution,
            state.runtime_owner->owner());
        state.executor_prepared = is_ok(prepared);
        state.runtime_status = prepared;
        state.observe("ownership.prepared");
        need(prepared);

        StepResult result = executor.step(variant.header);
        const bool accepted =
            result.state == StepState::accepted || result.state == StepState::in_flight;
        emit.grade(CheckId::ownership,
                   "ownership.enqueue_status",
                   accepted,
                   result.status,
                   static_cast<double>(result.status.code),
                   0,
                   "one-slot execution accepts the supplied fixture");
        if (!accepted) {
          need(is_ok(result.status) ? invalid("ownership enqueue was not accepted")
                                    : result.status);
        }
        const Clock::time_point deadline =
            Clock::now() + std::chrono::milliseconds(options.timeout_ms);
        while (result.state != StepState::completed && Clock::now() < deadline) {
          result = executor.poll();
          if (result.state == StepState::failed) need(result.status);
          std::this_thread::yield();
        }
        require(result.state == StepState::completed, "ownership execution exceeded deadline");

        if (primary_subject && variant.output_count == 0) {
          emit.pending(CheckId::ownership,
                       "ownership.retained_output",
                       "actual zero-output stage completed; no output lease exists to retain");
          const Status closed = close();
          const Status finished = is_ok(closed) ? state.runtime_status : closed;
          emit.grade(CheckId::ownership,
                     "ownership.no_output_shutdown",
                     finished.code == variant.expected_finish && is_ok(state.completion_status),
                     finished,
                     static_cast<double>(finished.code),
                     static_cast<double>(variant.expected_finish),
                     "real zero-output Pipeline completes once and safely finishes/drains; "
                     "no retained-output or tensor observation is claimed");
          return;
        }

        // Live leases must block slot reuse and make shutdown defer destruction.
        for (std::size_t port = 0; port < leases.size(); ++port)
          need(executor.output(subject_node, port, leases[port]));
        state.observe("ownership.leases_acquired");
        result = executor.step(variant.header);
        emit.grade(CheckId::ownership,
                   "ownership.retained_slot",
                   result.state == StepState::back_pressure,
                   result.status,
                   static_cast<double>(result.state),
                   static_cast<double>(StepState::back_pressure),
                   "live output lease prevents block slot reuse");
        const Status drained = state.drain_executor();
        emit.grade(CheckId::ownership,
                   "ownership.retained_shutdown",
                   drained.code == StatusCode::work_limit,
                   drained,
                   static_cast<double>(drained.code),
                   static_cast<double>(StatusCode::work_limit),
                   "shutdown reports retained outputs and defers object destruction");
        state.detach_runtime();
      }

      // Queue the delayed GPU copies of every retained output tensor.
      Gate& gate = state.gate;
      need(gate.arm(consumer.handle()));
      require(gate.wait(), "delayed output consumer did not start before deadline");
      for (std::size_t port = 0; port < leases.size(); ++port) {
        require(leases[port].valid(), "retained output expired at runtime teardown");
        need(leases[port].wait_ready(consumer));
        need(leases[port].record_use(consumer));
        const MessageView view = leases[port].view();
        for (std::size_t tensor_index = 0; tensor_index < copied[port].size(); ++tensor_index) {
          TensorView source{};
          std::memcpy(&source,
                      static_cast<const std::byte*>(view.data) +
                          variant.outputs[port].tensor_view_offsets[tensor_index],
                      sizeof(source));
          if (source.device == Device::cuda)
            need(cuda_status(cudaMemcpyAsync(copied[port][tensor_index].data(),
                                             source.data,
                                             copied[port][tensor_index].layout().bytes,
                                             cudaMemcpyDeviceToHost,
                                             consumer.handle())));
          else
            std::memcpy(copied[port][tensor_index].data(),
                        source.data,
                        copied[port][tensor_index].layout().bytes);
        }
      }

      // Host consumers borrow metadata while the corresponding output leases are live.
      bool& host_valid = state.host_valid;
      bool& host_entered = state.host_entered;
      bool& release_host = state.release_host;
      bool& host_timeout = state.host_timeout;
      std::mutex& host_mutex = state.host_mutex;
      std::condition_variable& host_condition = state.host_condition;
      std::thread& host_consumer = state.host_consumer;
      host_consumer = std::thread([&state] {
        {
          std::unique_lock lock(state.host_mutex);
          state.host_entered = true;
          state.host_condition.notify_all();
          if (!state.host_condition.wait_for(lock,
                                             std::chrono::milliseconds(state.options.timeout_ms),
                                             [&] { return state.release_host; }))
            state.host_timeout = true;
        }
        state.host_valid =
            std::all_of(state.leases.begin(), state.leases.end(), [](const OutputLease& lease) {
              return lease.valid() && (lease.view().data != nullptr) && (lease.view().bytes != 0u);
            });
      });
      {
        std::unique_lock lock(host_mutex);
        const bool entered = host_condition.wait_for(lock,
                                                     std::chrono::milliseconds(options.timeout_ms),
                                                     [&] { return host_entered; });
        host_timeout |= !entered;
        release_host = true;
        host_condition.notify_all();
      }
      host_consumer.join();
      emit.grade(CheckId::ownership,
                 "ownership.host_consumer",
                 host_valid && !host_timeout,
                 host_valid && !host_timeout
                     ? success()
                     : invalid("delayed host consumer lost metadata or timed out"),
                 host_valid && !host_timeout ? 1 : 0,
                 1,
                 "delayed host consumer keeps its output lease live while it reads metadata "
                 "before deadline");

      gate.open();
      // Release before the queued copy completes; recorded use retains backing storage.
      for (OutputLease& lease : leases) lease.reset();
      need(state.wait_consumer("ownership.consumer.complete"));
      require(!gate.timed_out(), "output consumer delay timed out");
      for (std::size_t expected_index = 0; expected_index < variant.expected_count;
           ++expected_index) {
        const ExpectedTensor& expected = variant.expected[expected_index];
        if (scalar_marker(expected)) continue;
        Tensor& tensor = copied[expected.port][expected.tensor];
        const ComparisonResult result = compare(tensor, expected);
        emit.grade(
            CheckId::ownership,
            "ownership.delayed_consumer_arithmetic",
            result.passed,
            result.status,
            result.measured,
            result.expected,
            "delayed GPU consumer equals independent expected output after runtime teardown");
      }
      need(close());
    } catch (const Problem& problem) {
      const Status closed = close();
      if (factory_failed(factory_phase))
        emit.grade(CheckId::abi,
                   "abi.factory_interface_identity",
                   false,
                   problem.status,
                   0,
                   1,
                   "stage, model and bound model factory creation and identity match registration");
      emit.grade(CheckId::ownership,
                 "ownership.retained_output",
                 false,
                 problem.status,
                 static_cast<double>(problem.status.code),
                 0,
                 "retained output and consumers remain safe until completion");
      if (!is_ok(closed))
        emit.grade(CheckId::ownership,
                   "ownership.consumer_failure_cleanup",
                   false,
                   closed,
                   static_cast<double>(closed.code),
                   0,
                   "ownership cleanup requires proven completion");
    } catch (...) {
      const Status closed = close();
      const Status fault =
          is_ok(closed) ? failure(StatusCode::internal, "ownership caller failed") : closed;
      emit.grade(CheckId::ownership,
                 "ownership.retained_output",
                 false,
                 fault,
                 static_cast<double>(fault.code),
                 0,
                 "ownership exceptions retain backing until completion is proven");
    }
  }
}  // namespace curf::testing::detail
