// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Owns the per-case harness that prepares and runs one subject.
 *
 * The inline Harness members in harness.hpp cover the direct route. This file
 * holds the prepared-context route, where the subject is configured and
 * prepared through a real OneSlotExecutor, plus the signal and caller-buffer
 * probe storage the harness allocates during setup.
 */
#include "harness.hpp"

#include <ranges>

namespace curf::testing::detail {
  namespace {
    Status register_model_caller_primary(Harness& /*harness*/) noexcept;
  }  // namespace

  void prepare_signal_probe(Harness& harness) {
    require(signal_selected(harness.definition), "signal baseline has no declaration");
    const SignalVariantEvidenceV1& entry = signal_entry(harness.definition, harness.variant);
    harness.signal_probe = std::make_unique<SignalProbe>();
    SignalProbe& probe = *harness.signal_probe;
    const auto allocate =
        [&](DType dtype, Device device, std::initializer_list<std::int64_t> shape, Tensor& tensor) {
          TensorSpec spec{dtype, device, static_cast<std::uint8_t>(shape.size()), {}};
          std::copy(shape.begin(), shape.end(), spec.shape);
          need(harness.allocate(spec, tensor));
        };
    allocate(DType::u8, Device::host_pinned, {4096}, probe.raw);
    allocate(DType::u8, Device::host, {8192}, probe.expected);
    allocate(DType::u8, Device::host, {8192}, probe.actual);

    // Pulse fields are packed into probe.raw at 8-byte alignment; the signal
    // input (port 1) gets its own pinned copy.
    std::size_t offset = 0;
    probe.copies.reserve(67);
    for (std::size_t port = 0; port < 2; ++port)
      for (std::size_t tensor = 0; tensor < harness.variant.inputs[port].tensor_count; ++tensor) {
        const TensorFixture& field = harness.variant.inputs[port].tensors[tensor];
        if (port == 1) {
          TensorSpec copy = field.spec;
          copy.device = Device::host_pinned;
          need(harness.allocate(copy, probe.signal));
        } else {
          offset = (offset + 7) & ~std::size_t{7};
          require(offset <= 4096 && field.value_bytes <= 4096 - offset,
                  "signal prepared copy exceeds 4096 bytes");
          probe.copies.push_back({port, tensor, offset});
          offset += field.value_bytes;
        }
      }

    SignalPack pack{static_cast<std::byte*>(probe.expected.data())};
    pack_signal_sources(
        harness.variant,
        entry,
        pack,
        [&](std::size_t port) { return harness.variant.inputs[port].view; },
        [&](std::size_t port, std::size_t field_offset) {
          return immutable_signal_field(harness.variant, port, field_offset);
        },
        probe.alias_begin,
        probe.alias_bytes);
    probe.expected_bytes = pack.size;
  }

  SignalRead actual_signal_field(Harness& harness, std::size_t port, std::size_t offset) {
    SignalProbe& probe = *harness.signal_probe;
    const InputFixture& fixture = harness.variant.inputs[port];
    TensorView view{};
    std::memcpy(&view, harness.input[port].bytes.data() + offset, sizeof(view));
    const TensorFixture* field = signal_fixture_field(fixture, offset);
    if (!field) return {view, nullptr, 0};

    const auto tensor = static_cast<std::size_t>(field - fixture.tensors);
    if (fixture.contract == kSignalBlockId) return {view, probe.signal.data(), field->value_bytes};
    for (const SignalCopy& copy : probe.copies)
      if (copy.port == port && copy.tensor == tensor)
        return {view,
                static_cast<const std::byte*>(probe.raw.data()) + copy.offset,
                field->value_bytes};
    throw Problem{invalid("signal actual copy field was not prepared")};
  }

  bool guard_signal_inputs(Harness& harness) {
    // True when the subject left this source view exactly as the kit wrote it.
    const auto guard = [&](std::size_t port, std::size_t offset) {
      const InputFixture& fixture = harness.variant.inputs[port];
      const TensorView expected = signal_fixture_view(fixture, offset);
      TensorView actual{};
      std::memcpy(&actual, harness.input[port].bytes.data() + offset, sizeof(actual));
      const TensorFixture* field = signal_fixture_field(fixture, offset);
      const void* pointer = nullptr;
      if (field)
        pointer =
            harness.input[port].tensors[static_cast<std::size_t>(field - fixture.tensors)].data();
      return actual.data == pointer && actual.dtype == expected.dtype &&
             actual.device == expected.device && actual.device_id == expected.device_id &&
             actual.rank == expected.rank && (actual.reserved == 0u) &&
             std::equal(std::begin(actual.shape),
                        std::end(actual.shape),
                        std::begin(expected.shape));
    };
    for (const std::size_t offset : kSignalPulseOffsets)
      if (!guard(0, offset)) return false;
    return guard(1, offsetof(SignalBlock, data));
  }

  void prepare_model_caller_storage(Harness& harness) {
    ModelCallerStorage& caller = *harness.model_caller;
    caller.primary = harness.stream;
    caller.consumer = harness.producer;
    require(caller.primary.owns_handle() && caller.consumer.owns_handle(),
            "caller-buffer proof needs real owning streams");

    std::size_t count = 0;
    for (const InputStore& input : harness.input) count += input.tensors.size();
    for (const OutputStore& output : harness.output) count += output.tensors.size();
    caller.buffers.reserve(count);
    // Each buffer pairs a caller tensor with pinned before/after snapshots;
    // an output reuses the harness's existing host copy as its "before".
    const auto add = [&](const Tensor& tensor,
                         const Tensor* before,
                         bool output,
                         std::size_t port,
                         std::size_t tensor_index) {
      ModelCallerStorage::Buffer buffer;
      buffer.source = tensor;
      buffer.output = output;
      buffer.port = port;
      buffer.tensor = tensor_index;
      TensorSpec spec{tensor.dtype(), Device::host_pinned, tensor.layout().rank, {}};
      std::copy(std::begin(tensor.layout().shape),
                std::end(tensor.layout().shape),
                std::begin(spec.shape));
      if (before)
        buffer.before = *before;
      else
        need(harness.allocate(spec, buffer.before));
      need(harness.allocate(spec, buffer.after));
      for (const Tensor* owned : {&buffer.source, &buffer.before, &buffer.after})
        if (owned->layout().bytes) need(owned->record_use(caller.consumer));
      caller.buffers.push_back(std::move(buffer));
    };
    for (std::size_t port = 0; port < harness.input.size(); ++port)
      for (std::size_t i = 0; i < harness.input[port].tensors.size(); ++i)
        add(harness.input[port].tensors[i], nullptr, false, port, i);
    for (std::size_t port = 0; port < harness.output.size(); ++port)
      for (std::size_t i = 0; i < harness.output[port].tensors.size(); ++i)
        add(harness.output[port].tensors[i], &harness.output[port].copies[i], true, port, i);

    need(Event::create(harness.options.device, caller.copied));
    need(caller.copied.record(caller.consumer));
    need(harness.wait(caller.consumer, "caller.setup.complete"));
  }

  namespace {
    // The executor's prepared stream replaces the setup stream, so every
    // caller buffer predeclares use on it too.
    Status register_model_caller_primary(Harness& harness) noexcept {
      if (!harness.model_caller) return success();
      ModelCallerStorage& caller = *harness.model_caller;
      caller.primary = harness.stream;
      for (const ModelCallerStorage::Buffer& buffer : caller.buffers)
        for (const Tensor* owned : {&buffer.source, &buffer.before, &buffer.after})
          if (owned->layout().bytes) {
            const Status status = owned->record_use(caller.primary);
            if (!is_ok(status)) return status;
          }
      return success();
    }

    // Records use of each nonempty tensor on `stream`, then on `second` if given.
    Status record_tensors(std::vector<Tensor>& tensors,
                          const Stream& stream,
                          const Stream* second = nullptr) noexcept {
      for (Tensor& tensor : tensors)
        if (tensor.layout().bytes) {
          Status status = tensor.record_use(stream);
          if (is_ok(status) && second) status = tensor.record_use(*second);
          if (!is_ok(status)) return status;
        }
      return success();
    }

    // Every bound model must fill exactly one declared slot and meet its
    // interface version and required capabilities.
    void require_prepared_bindings(const std::vector<ModelBinding>& bindings,
                                   const StageInfo& info) {
      require(bindings.size() == static_cast<std::size_t>(info.model_count),
              "prepared binding must supply exactly the declared model slots");
      for (std::size_t i = 0; i < bindings.size(); ++i) {
        const ModelBinding& binding = bindings[i];
        require(binding.slot < static_cast<std::uint32_t>(info.model_count),
                "prepared model slot is out of range");
        for (std::size_t j = 0; j < i; ++j)
          require(bindings[j].slot != binding.slot, "duplicate prepared model slot");
        const ModelSlotInfo& required = info.models[binding.slot];
        const ModelInfo metadata = binding.model->info();
        require(same_text(required.interface_id, metadata.interface_id) &&
                    required.interface_major == metadata.interface_major &&
                    metadata.interface_minor >= required.interface_minor &&
                    (metadata.capabilities & required.required_capabilities) ==
                        required.required_capabilities,
                "prepared model binding interface or capabilities differ");
      }
    }

    // Builds the fixture-only harness that drives the one producer stage of a
    // kOneProducerStageSetup case. It shares the subject's pools and streams
    // and borrows the auxiliary stage that the explicit setup already created.
    void create_setup_producer(Harness& harness, const ExplicitStageTypes& explicit_types) {
      const OneProducerStageSetupV1& record = one_producer_record(harness.definition);
      const std::uint32_t index = record.producer_stage_index;
      CaseVariant& variant = harness.setup_producer_variant;
      variant = harness.variant;
      variant.inputs = record.inputs;
      variant.input_count = record.input_count;
      variant.outputs = record.outputs;
      variant.output_count = record.output_count;
      variant.expected = record.expected;
      variant.expected_count = record.expected_count;
      CaseDefinition& definition = harness.setup_producer_definition;
      definition = harness.definition;
      definition.type_name = record.setup.stages[index].type_name;
      definition.params = record.setup.stages[index].params;
      definition.checks = 0;
      definition.state = nullptr;
      definition.variants = &variant;
      definition.reference_rule = nullptr;

      harness.setup_producer = std::make_shared<Harness>(explicit_types.stages[index],
                                                         definition,
                                                         variant,
                                                         harness.options);
      Harness& producer = *harness.setup_producer;
      producer.fixture_only = true;
      producer.completion_parent = &harness;
      producer.setup(&harness);
      producer.borrowed_stage = harness.auxiliary->entries[index]->handle.object;

      const WorkspaceRequirements requirements = explicit_types.stages[index].stage->info.workspace;
      for (const auto& [size_bytes, target] :
           {std::pair{requirements.preferred_bytes, &producer.workspace},
            std::pair{requirements.persistent_bytes, &producer.persistent}}) {
        require(size_bytes <= harness.options.device_budget_bytes &&
                    size_bytes <= static_cast<std::size_t>(INT64_MAX),
                "producer workspace exceeds explicit device capacity");
        if (size_bytes)
          need(producer.allocate(
              {DType::u8, Device::cuda, 1, {static_cast<std::int64_t>(size_bytes)}},
              *target));
      }
      AllocationLease lease;
      if (producer.workspace.valid())
        need(producer.workspace.dense_view(producer.context.exec.workspace, lease));
      if (producer.persistent.valid())
        need(producer.persistent.dense_view(producer.context.persistent, lease));
    }

    // Runtime node that routes executor prepare/finish to the harness's actual subject.
    class PreparedSetupStage final : public IStage {
      std::shared_ptr<Harness> harness_;

     public:
      explicit PreparedSetupStage(std::shared_ptr<Harness> harness) noexcept
          : harness_(std::move(harness)) {}

      ~PreparedSetupStage() override {
        // Runtime destroys this only after its actual streams have completed.
        harness_->destroy_prepared_objects();
        harness_->prepared_adapter_destroyed = true;
      }

      [[nodiscard]] StageInfo info() const noexcept override {
        return {"curf.testing.prepared_setup", nullptr, 0, nullptr, 0, nullptr, 0, 0, {}};
      }

      Status configure(const Params& /*params*/,
                       const ModelBindings& /*models*/) noexcept override {
        return success();
      }

      Status prepare(const RunContext& run) noexcept override {
        return harness_->prepare_actual(run);
      }

      Status execute(BlockContext& /*ctx*/,
                     const Inputs& /*inputs*/,
                     Outputs& /*outputs*/) noexcept override {
        return invalid("prepared setup adapter has no execution path");
      }

      Status finish(const RunContext& /*run*/) noexcept override {
        return harness_->finish_actual();
      }
    };
  }  // namespace

  void Harness::destroy_prepared_objects() noexcept {
    if (setup_producer) {
      if (!is_ok(completion_status)) return;
      setup_producer->borrowed_stage = nullptr;
      // All supplied-stream work was proved complete before adapter teardown.
      // Release real producer publications while their bound models still live.
      // This teardown cannot report a failure.
      static_cast<void>(setup_producer->close(true));
    }

    destroy_stage(stage);
    destroy_stage(binding_stage);
    if (auxiliary) auxiliary->destroy_stages();
    destroy_model(model);
    for (auto& model : std::ranges::reverse_view(models)) destroy_model(model);
    auxiliary.reset();
    for (config::Document* parameters : model_documents) config::destroy_document(parameters);
    model_documents.clear();
    config::destroy_document(binding_document);
    binding_document = nullptr;
    config::destroy_document(document);
    document = nullptr;
  }

  Status Harness::finish_actual() noexcept {
    if (setup_producer && !is_ok(completion_status)) return completion_status;
    if (prepared_adapter_destroyed)
      return setup_producer && is_ok(finish_status) ? setup_producer_finish_status : finish_status;

    // The subject finishes before its producer; every step waits for the
    // shared stream so neither finish overlaps queued work.
    if (setup_producer) {
      Status status = wait(stream, "setup.producer.before_finish.subject");
      if (is_ok(status)) status = setup_producer->drain_streams();
      if (!is_ok(status)) return status;
    }
    if (stage.object && prepare_attempted && !finish_attempted) {
      finish_attempted = true;
      finish_status = stage.object->finish(run);
    }
    if (setup_producer) {
      Status status = wait(stream, "setup.producer.after_subject_finish");
      if (!is_ok(status)) return status;
      if (setup_producer_prepare_attempted && !setup_producer_finish_attempted) {
        setup_producer_finish_attempted = true;
        setup_producer_finish_status = setup_producer->borrowed_stage->finish(run);
      }
      status = wait(stream, "setup.producer.after_producer_finish");
      if (!is_ok(status)) return status;
      if (is_ok(finish_status)) return setup_producer_finish_status;
    }
    return finish_status;
  }

  Status Harness::prepare_actual(const RunContext& actual) noexcept {
    prepared_entered = true;
    run = actual;
    Status status = prepare_stream(actual, stream);
    if (!is_ok(status)) return status;
    context.exec.stream = stream.handle();
    status = register_model_caller_primary(*this);
    if (!is_ok(status)) return status;

    // Fixture pools stay separate. Predeclare their use on the real primary
    // stream during setup; no stream-registration allocation occurs in execute.
    for (InputStore& entry : input) {
      status = record_tensors(entry.tensors, stream);
      if (!is_ok(status)) return status;
      status = record_tensors(entry.sources, stream);
      if (!is_ok(status)) return status;
    }
    for (OutputStore& entry : output) {
      status = record_tensors(entry.tensors, stream);
      if (!is_ok(status)) return status;
      status = record_tensors(entry.copies, stream);
      if (!is_ok(status)) return status;
    }
    for (Tensor* tensor : {&workspace, &persistent})
      if (tensor->valid()) {
        status = tensor->record_use(stream);
        if (!is_ok(status)) return status;
      }

    // The setup producer runs on the same prepared stream; its inputs are
    // also loaded on its own producer stream.
    if (setup_producer) {
      Harness& actual_producer = *setup_producer;
      actual_producer.stream = stream;
      actual_producer.run = actual;
      actual_producer.context.exec.stream = stream.handle();
      actual_producer.context.exec.alloc = &allocator;
      for (InputStore& entry : actual_producer.input) {
        status = record_tensors(entry.tensors, stream, &actual_producer.producer);
        if (!is_ok(status)) return status;
        status = record_tensors(entry.sources, stream, &actual_producer.producer);
        if (!is_ok(status)) return status;
      }
      for (OutputStore& entry : actual_producer.output) {
        status = record_tensors(entry.tensors, stream);
        if (!is_ok(status)) return status;
        status = record_tensors(entry.copies, stream);
        if (!is_ok(status)) return status;
      }
      for (Tensor* tensor : {&actual_producer.workspace, &actual_producer.persistent})
        if (tensor->layout().bytes) {
          status = tensor->record_use(stream);
          if (!is_ok(status)) return status;
        }
      // Prime the actual prepared fence generation before allocator sealing.
      status = actual_producer.input_ready.record(stream);
      if (!is_ok(status)) return status;
    }

    // Configure auxiliaries, then the subject (or its binding stage), then
    // prepare bound models, the producer and finally the subject.
    if (auxiliary) status = auxiliary->configure();
    if (is_ok(status) && stage.object)
      status = stage.object->configure(config::params(*document),
                                       {model_bindings.data(), model_bindings.size()});
    else if (is_ok(status) && binding_stage.object)
      status = binding_stage.object->configure(config::params(*binding_document),
                                               {model_bindings.data(), model_bindings.size()});
    if (is_ok(status))
      for (ModelObject& bound : models) {
        status = bound.object->prepare(actual);
        if (!is_ok(status)) break;
      }
    if (is_ok(status) && setup_producer) {
      setup_producer_prepare_attempted = true;
      setup_producer_prepare_status = setup_producer->borrowed_stage->prepare(actual);
      status = setup_producer_prepare_status;
    }
    if (is_ok(status)) {
      prepare_attempted = true;
      preparation_status =
          stage.object ? stage.object->prepare(actual) : model.object->prepare(actual);
      status = preparation_status;
    }

    prepared_stats_valid = true;
    std::size_t index = 0;
    for (const Device device : {Device::cuda, Device::host_pinned, Device::host}) {
      const Status measured = prepare_pool_stats(actual, device, prepared_stats[index++]);
      if (!is_ok(measured)) {
        prepared_stats_valid = false;
        if (is_ok(status)) status = measured;
      }
    }
    return status;
  }

  void Harness::create_prepared(Registry& registry) {
    require(prepared_provider != nullptr, "prepared context needs the complete provider owner");
    require(definition.model_count <= options.maximum_ports,
            "prepared model binding capacity exceeded");
    setup();
    models.reserve(definition.model_count);
    model_documents.reserve(definition.model_count);
    model_bindings.reserve(definition.model_count);
    prepared_provider_owner = make_prepared_provider_owner(prepared_provider);

    // Create the subject. A model subject may name one registered binding
    // stage among its fixtures; that stage's slot holds the subject itself.
    WorkspaceRequirements requirements{};
    const StageInfo* binding_info = nullptr;
    std::size_t binding_stage_index = definition.model_count;
    std::vector<RegisteredType> fixture_types;
    const bool explicit_path = explicit_setup_selected(definition);
    ExplicitStageTypes explicit_types;
    if (explicit_path)
      explicit_types = validate_explicit_setup(registry, type, definition, options);
    if (type.kind == RegisteredKind::stage) {
      if (!explicit_path) fixture_types = stage_fixture_types(registry, type, definition);
      require(variant.output_count == static_cast<std::size_t>(type.stage->info.output_count),
              "prepared stage fixture must declare every actual output port");
      factory_phase = FactoryPhase::stage;
      need(registry.create_stage(type.name, config::params(*document), stage));
      require((stage.object != nullptr) && stage_identity(stage.object->info(), type.stage->info),
              "stage factory identity differs from registered metadata");
      factory_phase = FactoryPhase::none;
      binding_info = &type.stage->info;
      requirements = type.stage->info.workspace;
    } else {
      factory_phase = FactoryPhase::model;
      need(registry.create_model(type.name, config::params(*document), model));
      require(model_identity(model.object, type.model->info) &&
                  model_interface(model.object, type.model->info.interface_id),
              "model factory identity or public interface differs from registered metadata");
      factory_phase = FactoryPhase::none;
      require(definition.invoke_model != nullptr, "model case has no typed invocation");
      requirements = model.object->workspace_requirements(variant.header.window_count);
      for (std::size_t i = 0; i < definition.model_count; ++i) {
        RegisteredType registered{};
        need(registry.find(definition.models[i].type_name, registered));
        if (registered.kind != RegisteredKind::stage) continue;
        require(binding_stage_index == definition.model_count,
                "model case has multiple binding stages");
        binding_stage_index = i;
        binding_info = &registered.stage->info;
        config::Error error;
        need(config::normalize_params(*registered.schema,
                                      definition.models[i].params,
                                      binding_document,
                                      error));
        factory_phase = FactoryPhase::stage;
        need(registry.create_stage(registered.name,
                                   config::params(*binding_document),
                                   binding_stage));
        require((binding_stage.object != nullptr) &&
                    stage_identity(binding_stage.object->info(), *binding_info),
                "binding stage factory identity differs");
        factory_phase = FactoryPhase::none;
        model_bindings.push_back({definition.models[i].slot, model.object});
      }
      require(definition.model_count == 0 || binding_stage_index != definition.model_count,
              "model siblings need exactly one registered binding stage");
    }

    // Create the bound models, either from the explicit setup or from the
    // fixture model entries.
    std::vector<IModel*> explicit_models;
    if (explicit_path)
      explicit_models = create_explicit_models(registry,
                                               explicit_types,
                                               models,
                                               model_documents,
                                               model_bindings,
                                               factory_phase);
    for (std::size_t i = 0; i < definition.model_count; ++i) {
      if (i == binding_stage_index) continue;
      const ModelFixture& fixture = definition.models[i];
      RegisteredType registered{};
      need(registry.find(fixture.type_name, registered));
      if (type.kind == RegisteredKind::stage && registered.kind == RegisteredKind::stage) continue;
      require(registered.kind == RegisteredKind::model, "stage binding names another stage");
      config::Document* parameters = nullptr;
      config::Error error;
      need(config::normalize_params(*registered.schema, fixture.params, parameters, error));
      model_documents.push_back(parameters);
      models.push_back({});
      factory_phase = FactoryPhase::bound_model;
      need(registry.create_model(registered.name, config::params(*parameters), models.back()));
      require(model_identity(models.back().object, registered.model->info) &&
                  model_interface(models.back().object, registered.model->info.interface_id),
              "bound model factory identity differs");
      factory_phase = FactoryPhase::none;
      model_bindings.push_back({fixture.slot, models.back().object});
    }
    if (binding_info) require_prepared_bindings(model_bindings, *binding_info);

    if (type.kind == RegisteredKind::stage) {
      if (explicit_path)
        auxiliary =
            make_explicit_auxiliary(registry, explicit_types, explicit_models, factory_phase);
      else
        auxiliary = make_auxiliary_stages(registry,
                                          definition,
                                          fixture_types,
                                          model_bindings,
                                          factory_phase);
    }
    if (one_producer_selected(definition)) create_setup_producer(*this, explicit_types);
    identity_verified = true;
    factory_phase = FactoryPhase::complete;

    // Allocate fixture workspace for the subject and, if present, for the
    // concurrent companion that shares this subject.
    const std::size_t bytes =
        variant.override_workspace ? variant.workspace_bytes : requirements.preferred_bytes;
    require(bytes <= options.device_budget_bytes && bytes <= static_cast<std::size_t>(INT64_MAX),
            "workspace exceeds explicit device capacity");
    for (const auto& [size_bytes, target] :
         {std::pair{bytes, &workspace}, std::pair{requirements.persistent_bytes, &persistent}})
      if (size_bytes)
        need(allocate({DType::u8, Device::cuda, 1, {static_cast<std::int64_t>(size_bytes)}},
                      *target));
    AllocationLease lease;
    if (workspace.valid()) need(workspace.dense_view(context.exec.workspace, lease));
    if (persistent.valid()) need(persistent.dense_view(context.persistent, lease));
    if (concurrent_fixture) {
      Harness& other = *concurrent_fixture;
      for (const auto& [size_bytes, target] :
           {std::pair{bytes, &other.workspace},
            std::pair{requirements.persistent_bytes, &other.persistent}})
        if (size_bytes)
          need(other.allocate({DType::u8, Device::cuda, 1, {static_cast<std::int64_t>(size_bytes)}},
                              *target));
      if (other.workspace.valid())
        need(other.workspace.dense_view(other.context.exec.workspace, lease));
      if (other.persistent.valid())
        need(other.persistent.dense_view(other.context.persistent, lease));
      other.allocator.seal();
    }

    if (no_tensor_protocol()) {
      require(definition.reference_area == CheckId::resources,
              "no-output prepared protocol uses the resources reference area");
      require(
          ((definition.checks & (kRepeatability | kChunkInvariance)) == 0u) &&
              (definition.applicability != nullptr) &&
              definition.applicability[static_cast<std::size_t>(CheckId::resources)].applicable &&
              !definition.applicability[static_cast<std::size_t>(CheckId::repeatability)]
                   .applicable &&
              text_ok(definition.applicability[static_cast<std::size_t>(CheckId::repeatability)]
                          .reason) &&
              !definition.applicability[static_cast<std::size_t>(CheckId::chunk_invariance)]
                   .applicable &&
              text_ok(definition.applicability[static_cast<std::size_t>(CheckId::chunk_invariance)]
                          .reason),
          "no-output protocol needs explicit repetition and partition reasons");
    }

    // Wrap the subject in a one-node pipeline and prepare it through a real
    // executor, budgeted with whatever the fixture pools have not reserved.
    prepared_pipeline = std::make_unique<Pipeline>();
    StageObject adapter{new PreparedSetupStage(shared_from_this()),
                        {nullptr, nullptr, [](void*, IStage* value) noexcept { delete value; }},
                        {}};
    std::size_t node = 0;
    const Status added = prepared_pipeline->add({&adapter, &config::params(*document)}, node);
    if (!is_ok(added)) {
      destroy_stage(adapter);
      need(added);
    }
    need(prepared_pipeline->seal());

    ExecutorOptions execution;
    execution.device = options.device;
    execution.stream_capacity = 1;
    const auto remaining = [](std::size_t limit, std::size_t fixture, std::size_t counted) {
      if (fixture > limit || counted > limit - fixture)
        throw Problem{failure(StatusCode::work_limit, "combined fixture capacity exceeds limit")};
      return limit - fixture - counted;
    };
    execution.device_budget_bytes = remaining(options.device_budget_bytes,
                                              device.stats().reserved_bytes,
                                              allocator.stats().reserved_bytes);
    execution.pinned_budget_bytes =
        remaining(options.pinned_budget_bytes, pinned.stats().reserved_bytes, 0);
    execution.host_budget_bytes =
        remaining(options.host_budget_bytes, host.stats().reserved_bytes, 0);
    if (concurrent_fixture) {
      const Harness& other = *concurrent_fixture;
      execution.device_budget_bytes = remaining(execution.device_budget_bytes,
                                                other.device.stats().reserved_bytes,
                                                other.allocator.stats().reserved_bytes);
      execution.pinned_budget_bytes =
          remaining(execution.pinned_budget_bytes, other.pinned.stats().reserved_bytes, 0);
      execution.host_budget_bytes =
          remaining(execution.host_budget_bytes, other.host.stats().reserved_bytes, 0);
    }
    fixture_stream = stream;
    const Stream consumers[] = {fixture_stream,
                                producer,
                                concurrent_fixture ? concurrent_fixture->stream : Stream{},
                                concurrent_fixture ? concurrent_fixture->producer : Stream{}};
    execution.external_streams = consumers;
    execution.external_stream_count = concurrent_fixture ? 4 : 2;
    execution.rng = variant.rng;
    execution.limits = variant.limits;
    prepared_executor = std::make_unique<OneSlotExecutor>();
    const Status status = prepared_executor->prepare(
        *prepared_pipeline,
        {variant.header.run_id, options.device, nullptr, definition.scene, definition.phases},
        execution,
        prepared_provider_owner);
    prepared_executor_ready = is_ok(status);
    if (!is_ok(status) && !prepared_entered) prepared_pipeline.reset();
    need(status);
    allocator.seal();
  }
}  // namespace curf::testing::detail
