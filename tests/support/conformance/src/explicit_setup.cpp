// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Validates explicit stage setups and builds auxiliary stages.
 *
 * A case can bind its stage subject to real models either through fixture
 * model entries or through an explicit StageSetupV1 record. This file checks
 * both forms against the registry and creates the models and the
 * configure-only helper stages they name.
 */
#include "harness.hpp"

namespace curf::testing::detail {
  bool factory_failed(FactoryPhase phase) noexcept {
    return phase == FactoryPhase::stage || phase == FactoryPhase::model ||
           phase == FactoryPhase::bound_model;
  }

  namespace {
    void require_slot(const ModelInfo& model, const ModelSlotInfo& slot) {
      require(same_text(model.interface_id, slot.interface_id) &&
                  model.interface_major == slot.interface_major &&
                  model.interface_minor >= slot.interface_minor &&
                  (model.capabilities & slot.required_capabilities) == slot.required_capabilities,
              "fixture model does not satisfy its actual stage slot");
    }

    // An empty array must be null; a nonempty one must be aligned and fit.
    template <class T>
    void setup_array(const T* data, std::size_t count, std::size_t limit) {
      require(count <= limit && count <= SIZE_MAX / sizeof(T) &&
                  ((count == 0 && data == nullptr) ||
                   (count != 0 && data != nullptr &&
                    reinterpret_cast<std::uintptr_t>(data) % alignof(T) == 0)),
              "explicit stage setup array pointer, alignment or count is invalid");
    }
  }  // namespace

  ExplicitStageTypes validate_explicit_setup(Registry& registry,
                                             const RegisteredType& type,
                                             const CaseDefinition& definition,
                                             const RunOptions& options) {
    const std::size_t limit = std::min<std::size_t>(options.maximum_ports, 256);
    require(type.kind == RegisteredKind::stage && (type.stage != nullptr) &&
                type.stage->info.model_count > 0 &&
                static_cast<std::size_t>(type.stage->info.model_count) <= limit &&
                (type.stage->info.models != nullptr),
            "explicit setup requires a real model-bound stage");
    const StageSetupV1& setup = explicit_setup_record(definition);
    require(setup.model_count > 0 && setup.stage_count > 0,
            "explicit setup requires declared models and configure helpers");
    setup_array(setup.models, setup.model_count, limit);
    setup_array(setup.subject_bindings, setup.subject_binding_count, limit);
    setup_array(setup.stages, setup.stage_count, limit);
    setup_array(setup.prepare_model_indices, setup.prepare_model_count, limit);
    require(setup.prepare_model_count == setup.model_count,
            "explicit model prepare order is not a complete permutation");

    ExplicitStageTypes result;
    result.setup = &setup;
    result.models.resize(setup.model_count);
    result.stages.resize(setup.stage_count);
    const auto valid_params = [](const RegisteredType& metadata, const Params& params) {
      require(metadata.schema != nullptr, "explicit setup type has no parameter schema");
      config::Document* raw = nullptr;
      config::Error error{};
      const Status status = config::normalize_params(*metadata.schema, params, raw, error);
      std::unique_ptr<config::Document, decltype(&config::destroy_document)> normalized(
          raw,
          config::destroy_document);
      need(status);
    };
    for (std::size_t i = 0; i < setup.model_count; ++i) {
      require(text_ok(setup.models[i].type_name), "explicit setup model name is missing");
      need(registry.find(setup.models[i].type_name, result.models[i]));
      require(result.models[i].kind == RegisteredKind::model && (result.models[i].model != nullptr),
              "explicit model table names a non-model type");
      valid_params(result.models[i], setup.models[i].params);
    }

    // Every model must be bound at least once and prepared exactly once.
    std::vector<bool> used(setup.model_count, false), prepared(setup.model_count, false);
    const auto check_bindings = [&](const SetupBindingV1* data,
                                    std::size_t count,
                                    const StageInfo& info) {
      require(info.model_count > 0 && static_cast<std::size_t>(info.model_count) <= limit &&
                  (info.models != nullptr) && count == static_cast<std::size_t>(info.model_count),
              "explicit binding count differs from actual stage slots");
      setup_array(data, count, limit);
      std::vector<bool> slots(count, false);
      for (std::size_t i = 0; i < count; ++i) {
        const SetupBindingV1& edge = data[i];
        require(edge.slot < count && !slots[edge.slot] && edge.model_index < setup.model_count,
                "explicit binding has duplicate slot or invalid model index");
        slots[edge.slot] = true;
        used[edge.model_index] = true;
        require_slot(result.models[edge.model_index].model->info, info.models[edge.slot]);
      }
    };
    check_bindings(setup.subject_bindings, setup.subject_binding_count, type.stage->info);

    std::size_t helper_bindings = 0;
    for (std::size_t i = 0; i < setup.stage_count; ++i) {
      const SetupStageV1& helper = setup.stages[i];
      require(text_ok(helper.type_name), "explicit helper stage name is missing");
      need(registry.find(helper.type_name, result.stages[i]));
      require(result.stages[i].kind == RegisteredKind::stage && (result.stages[i].stage != nullptr),
              "explicit helper table names a non-stage type");
      require(helper.binding_count <= limit - helper_bindings,
              "explicit helper binding capacity is exceeded");
      helper_bindings += helper.binding_count;
      check_bindings(helper.bindings, helper.binding_count, result.stages[i].stage->info);
      valid_params(result.stages[i], helper.params);
    }

    for (std::size_t i = 0; i < setup.prepare_model_count; ++i) {
      const std::uint32_t index = setup.prepare_model_indices[i];
      require(index < setup.model_count && !prepared[index],
              "explicit prepare order has duplicate or invalid model index");
      prepared[index] = true;
    }
    for (std::size_t i = 0; i < setup.model_count; ++i)
      require(used[i] && prepared[i], "explicit setup has unused or unprepared model");
    return result;
  }

  std::vector<RegisteredType> stage_fixture_types(Registry& registry,
                                                  const RegisteredType& type,
                                                  const CaseDefinition& definition) {
    require(type.kind == RegisteredKind::stage && (type.stage != nullptr) &&
                type.stage->info.model_count >= 0 &&
                ((type.stage->info.model_count == 0) || (type.stage->info.models != nullptr)),
            "fixture subject stage metadata differs");

    // slot_owner[slot] is the fixture index bound there; model_count marks an empty slot.
    const std::size_t model_count = definition.model_count;
    std::vector<RegisteredType> types(model_count);
    std::vector<std::size_t> slot_owner(static_cast<std::size_t>(type.stage->info.model_count),
                                        model_count);
    for (std::size_t i = 0; i < model_count; ++i) {
      const ModelFixture& fixture = definition.models[i];
      need(registry.find(fixture.type_name, types[i]));
      require(fixture.slot < slot_owner.size(), "fixture target slot is out of range");
      if (types[i].kind == RegisteredKind::model) {
        require((types[i].model != nullptr) && slot_owner[fixture.slot] == model_count,
                "duplicate actual fixture model slot");
        slot_owner[fixture.slot] = i;
        require_slot(types[i].model->info, type.stage->info.models[fixture.slot]);
      } else {
        require(((definition.checks & kPreparedRunContext) != 0u) && (types[i].stage != nullptr) &&
                    types[i].stage->info.model_count == 1 &&
                    (types[i].stage->info.models != nullptr),
                "auxiliary fixture needs a prepared stage subject and one actual model slot");
      }
    }
    for (const std::size_t owner : slot_owner)
      require(owner != model_count, "required actual fixture model slot is missing");

    for (std::size_t i = 0; i < model_count; ++i)
      if (types[i].kind == RegisteredKind::stage)
        require_slot(types[slot_owner[definition.models[i].slot]].model->info,
                     types[i].stage->info.models[0]);
    return types;
  }

  std::shared_ptr<AuxiliaryStages> make_auxiliary_stages(Registry& registry,
                                                         const CaseDefinition& definition,
                                                         const std::vector<RegisteredType>& types,
                                                         const std::vector<ModelBinding>& bindings,
                                                         FactoryPhase& phase) {
    std::shared_ptr<AuxiliaryStages> result;
    for (std::size_t i = 0; i < types.size(); ++i) {
      if (types[i].kind != RegisteredKind::stage) continue;
      if (!result) result = std::make_shared<AuxiliaryStages>();
      result->entries.push_back(std::make_unique<AuxiliaryStages::Entry>());
      AuxiliaryStages::Entry& entry = *result->entries.back();

      const ModelFixture& fixture = definition.models[i];
      for (const ModelBinding& bound : bindings)
        if (bound.slot == fixture.slot) entry.target = bound.model;
      require(entry.target != nullptr, "auxiliary actual model is absent");
      require_slot(entry.target->info(), types[i].stage->info.models[0]);

      config::Error error{};
      need(config::normalize_params(*types[i].schema, fixture.params, entry.parameters, error));
      phase = FactoryPhase::stage;
      need(registry.create_stage(fixture.type_name,
                                 config::params(*entry.parameters),
                                 entry.handle));
      require((entry.handle.object != nullptr) &&
                  stage_identity(entry.handle.object->info(), types[i].stage->info),
              "auxiliary factory identity differs from registration");
      phase = FactoryPhase::none;
    }
    return result;
  }

  std::vector<IModel*> create_explicit_models(Registry& registry,
                                              const ExplicitStageTypes& types,
                                              std::vector<ModelObject>& objects,
                                              std::vector<config::Document*>& documents,
                                              std::vector<ModelBinding>& subject,
                                              FactoryPhase& phase) {
    const StageSetupV1& setup = *types.setup;
    objects.reserve(setup.model_count);
    documents.reserve(setup.model_count);
    subject.reserve(setup.subject_binding_count);
    std::vector<IModel*> indexed(setup.model_count, nullptr);

    // Creation/ownership order also defines prepare and reverse destroy order.
    for (std::size_t i = 0; i < setup.prepare_model_count; ++i) {
      const std::uint32_t index = setup.prepare_model_indices[i];
      const SetupModelV1& fixture = setup.models[index];
      documents.push_back(nullptr);
      config::Error error{};
      need(config::normalize_params(*types.models[index].schema,
                                    fixture.params,
                                    documents.back(),
                                    error));
      objects.push_back({});
      phase = FactoryPhase::bound_model;
      need(registry.create_model(fixture.type_name,
                                 config::params(*documents.back()),
                                 objects.back()));
      IModel* actual = objects.back().object;
      require(model_identity(actual, types.models[index].model->info) &&
                  model_interface(actual, types.models[index].model->info.interface_id),
              "explicit model factory identity or interface differs");
      for (const IModel* prior : indexed)
        if (prior && prior == actual) {
          // A faulty factory returned an already owned object. Release only
          // its extra registry lease, never destroy that same object twice.
          const RegistryOwner owner = objects.back().owner;
          objects.back() = {};
          if (owner.state) owner.release(owner.state);
          need(invalid("distinct explicit models share a factory object"));
        }
      indexed[index] = actual;
      phase = FactoryPhase::none;
    }

    for (std::size_t i = 0; i < setup.subject_binding_count; ++i) {
      const SetupBindingV1& edge = setup.subject_bindings[i];
      subject.push_back({edge.slot, indexed[edge.model_index]});
    }
    return indexed;
  }

  std::shared_ptr<AuxiliaryStages> make_explicit_auxiliary(Registry& registry,
                                                           const ExplicitStageTypes& types,
                                                           const std::vector<IModel*>& indexed,
                                                           FactoryPhase& phase) {
    const StageSetupV1& setup = *types.setup;
    std::shared_ptr<AuxiliaryStages> result = std::make_shared<AuxiliaryStages>();
    result->model_names.reserve(setup.model_count);
    result->model_slots.reserve(setup.model_count);
    result->owned_bindings.reserve(setup.model_count);

    // The ownership setup node exposes one slot per model, in prepare order.
    for (std::size_t i = 0; i < setup.prepare_model_count; ++i) {
      const std::uint32_t index = setup.prepare_model_indices[i];
      const ModelInfo& info = types.models[index].model->info;
      result->model_names.push_back("model_" + std::to_string(index));
      result->model_slots.push_back({result->model_names.back().c_str(),
                                     info.interface_id,
                                     info.interface_major,
                                     info.interface_minor,
                                     info.capabilities});
      result->owned_bindings.push_back({static_cast<std::uint32_t>(i), indexed[index]});
    }

    for (std::size_t i = 0; i < setup.stage_count; ++i) {
      result->entries.push_back(std::make_unique<AuxiliaryStages::Entry>());
      AuxiliaryStages::Entry& entry = *result->entries.back();
      const SetupStageV1& helper = setup.stages[i];
      entry.bindings.reserve(helper.binding_count);
      for (std::size_t j = 0; j < helper.binding_count; ++j) {
        const SetupBindingV1& edge = helper.bindings[j];
        entry.bindings.push_back({edge.slot, indexed[edge.model_index]});
      }

      config::Error error{};
      need(config::normalize_params(*types.stages[i].schema,
                                    helper.params,
                                    entry.parameters,
                                    error));
      phase = FactoryPhase::stage;
      need(
          registry.create_stage(helper.type_name, config::params(*entry.parameters), entry.handle));
      require((entry.handle.object != nullptr) &&
                  stage_identity(entry.handle.object->info(), types.stages[i].stage->info),
              "explicit helper factory identity differs");
      phase = FactoryPhase::none;
    }
    return result;
  }
}  // namespace curf::testing::detail
