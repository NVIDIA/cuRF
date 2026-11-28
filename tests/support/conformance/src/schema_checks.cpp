// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Checks registered schemas, interfaces and stage identity.
 *
 * schema_checks emits the per-type schema rows (validity, documentation and
 * unknown-key rejection); the identity helpers compare factory objects with
 * their registered metadata.
 */
#include "harness.hpp"

namespace curf::testing::detail {
  namespace {
    bool fully_documented(const ParamSchema& schema, std::size_t depth = 0) {
      if (depth > 64 || !schema.description.data || !schema.description.size) return false;
      if (schema.element && !fully_documented(*schema.element, depth + 1)) return false;
      for (std::size_t i = 0; i < schema.field_count; ++i)
        if (!fully_documented(*schema.fields[i].schema, depth + 1)) return false;
      for (std::size_t i = 0; i < schema.variant_count; ++i)
        if (!fully_documented(*schema.variants[i].schema, depth + 1)) return false;
      return true;
    }

    // A probe key grown until it collides with no declared field of an object schema.
    std::string unknown_object_key(const ParamSchema& schema) {
      std::string key = "__curf_conformance_unknown__";
      bool collision = true;
      while (collision) {
        collision = false;
        for (std::size_t i = 0; i < schema.field_count; ++i) {
          const ParamString name = schema.fields[i].name;
          if (name.size == key.size() && !std::memcmp(name.data, key.data(), key.size())) {
            key += '_';
            collision = true;
            break;
          }
        }
      }
      return key;
    }
  }  // namespace

  void schema_checks(const RegisteredType& type,
                     Emitter& emit,
                     const std::vector<const CaseDefinition*>& cases) {
    config::Error detail;
    Status status =
        type.schema ? config::validate_schema(*type.schema, detail) : invalid("type has no schema");
    emit.grade(CheckId::schema,
               "schema.definition_and_defaults",
               is_ok(status),
               status,
               static_cast<double>(status.code),
               0,
               "schema and every declared default validate");
    if (!is_ok(status)) return;

    const bool documented = fully_documented(*type.schema);
    emit.grade(CheckId::schema,
               "schema.documentation",
               documented,
               documented ? success() : invalid("schema node has no documentation"),
               documented ? 1 : 0,
               1,
               "every schema node has documentation");

    if (type.schema->type == ParamType::object) {
      const std::string key = unknown_object_key(*type.schema);
      ParamEntry entry{{key.data(), key.size()}, {ParamKind::null, {}}};
      Params value{ParamKind::object, {.object = {&entry, 1}}};
      status = config::validate_params(*type.schema, value, detail);
      emit.grade(CheckId::schema,
                 "schema.unknown_key",
                 status.code == StatusCode::invalid_argument &&
                     (std::strstr(detail.message, "unknown object key") != nullptr),
                 status,
                 static_cast<double>(status.code),
                 static_cast<double>(StatusCode::invalid_argument),
                 "unknown object key is rejected");
    } else if (type.schema->type == ParamType::tagged_union) {
      // A tagged union has no fixed key set, so each tag is probed through a
      // provider-supplied valid parameter object that selects it.
      const ParamSchema& root = *type.schema;
      std::vector<bool> covered(root.variant_count, false);
      const auto same_string = [](ParamString left, ParamString right) {
        return left.size == right.size &&
               ((left.size == 0u) || (std::memcmp(left.data, right.data, left.size) == 0));
      };
      const auto supplied = [&](const Params& authored) {
        config::Document* raw = nullptr;
        config::Error positive_error;
        const Status positive = config::normalize_params(root, authored, raw, positive_error);
        std::unique_ptr<config::Document, decltype(&config::destroy_document)> normalized(
            raw,
            config::destroy_document);
        if (!is_ok(positive)) {
          emit.emit(CheckId::schema,
                    "schema.tagged_input",
                    EvidenceState::failed,
                    positive,
                    static_cast<double>(positive.code),
                    0,
                    "supplied matching parameters must normalize unchanged before key injection",
                    positive_error.message);
          return;
        }

        const Params& value = config::params(*normalized);
        need(config::validate_params(root, value, positive_error));
        const Params* discriminator = nullptr;
        for (std::size_t i = 0; i < value.value.object.size; ++i)
          if (same_string(value.value.object.data[i].name, root.discriminator))
            discriminator = &value.value.object.data[i].value;
        require((discriminator != nullptr) && discriminator->kind == ParamKind::string,
                "normalized tagged object has no string discriminator");

        for (std::size_t variant_index = 0; variant_index < root.variant_count; ++variant_index) {
          const ParamVariant& variant = root.variants[variant_index];
          if (!same_string(discriminator->value.string, variant.tag) || covered[variant_index])
            continue;
          if (variant.schema->type != ParamType::object) return;
          covered[variant_index] = true;
          const std::string tag(variant.tag.data, variant.tag.size);
          const std::string check = "schema.unknown_key." + tag;

          std::string key = "__curf_conformance_unknown__";
          for (;;) {
            const ParamString candidate{key.data(), key.size()};
            bool collision = same_string(candidate, root.discriminator);
            for (std::size_t i = 0; i < variant.schema->field_count; ++i)
              collision |= same_string(candidate, variant.schema->fields[i].name);
            for (std::size_t i = 0; i < value.value.object.size; ++i)
              collision |= same_string(candidate, value.value.object.data[i].name);
            if (!collision) break;
            key += '_';
          }

          std::vector<ParamEntry> entries(value.value.object.data,
                                          value.value.object.data + value.value.object.size);
          entries.push_back({{key.data(), key.size()}, {ParamKind::null, {}}});
          const Params injected{ParamKind::object, {.object = {entries.data(), entries.size()}}};
          config::Error injected_error;
          const Status rejected = config::validate_params(root, injected, injected_error);
          const std::string expected_path = "$." + key;
          const bool passed =
              rejected.code == StatusCode::invalid_argument &&
              (std::strstr(injected_error.message, "unknown object key") != nullptr) &&
              expected_path == injected_error.path;
          emit.grade(CheckId::schema,
                     check.c_str(),
                     passed,
                     rejected,
                     static_cast<double>(rejected.code),
                     static_cast<double>(StatusCode::invalid_argument),
                     "unchanged valid supplied tag rejects only the injected unknown key at "
                     "its exact root object path");
        }
      };

      for (const CaseDefinition* definition : cases) {
        if (same_text(definition->type_name, type.name)) supplied(definition->params);
        for (std::size_t i = 0; i < definition->model_count; ++i)
          if (same_text(definition->models[i].type_name, type.name))
            supplied(definition->models[i].params);
        if (explicit_setup_selected(*definition)) {
          const StageSetupV1& setup = explicit_setup_record(*definition);
          for (std::size_t i = 0; i < setup.model_count; ++i)
            if (same_text(setup.models[i].type_name, type.name)) supplied(setup.models[i].params);
          for (std::size_t i = 0; i < setup.stage_count; ++i)
            if (same_text(setup.stages[i].type_name, type.name)) supplied(setup.stages[i].params);
        }
      }

      for (std::size_t variant_index = 0; variant_index < root.variant_count; ++variant_index)
        if (!covered[variant_index]) {
          const ParamVariant& variant = root.variants[variant_index];
          const std::string tag(variant.tag.data, variant.tag.size);
          const std::string check = "schema.unknown_key." + tag;
          emit.pending(CheckId::schema,
                       check.c_str(),
                       "tag has no supplied valid matching parameter object");
        }
    } else
      emit.pending(CheckId::schema,
                   "schema.unknown_key",
                   "non-object schema has no object keys",
                   false);
  }

  bool model_interface(IModel* model, const char* id) noexcept {
    if (same_text(id, "IModel")) return model != nullptr;
// `name` is a type in a cast, so it cannot be parenthesized.
// NOLINTBEGIN(bugprone-macro-parentheses)
#define CURF_CHECK_INTERFACE(name) \
  if (same_text(id, #name)) return dynamic_cast<name*>(model) != nullptr
    // NOLINTEND(bugprone-macro-parentheses)
    CURF_CHECK_INTERFACE(ITimeline);
    CURF_CHECK_INTERFACE(IKinematics);
    CURF_CHECK_INTERFACE(IAntennaPattern);
    CURF_CHECK_INTERFACE(IArrayGeometry);
    CURF_CHECK_INTERFACE(IWaveform);
    CURF_CHECK_INTERFACE(IEnvironmentModel);
    CURF_CHECK_INTERFACE(IPointScene);
    CURF_CHECK_INTERFACE(IRcsModel);
    CURF_CHECK_INTERFACE(IScatteringMechanism);
    CURF_CHECK_INTERFACE(IPropagation);
    CURF_CHECK_INTERFACE(IReceiverEffect);
#undef CURF_CHECK_INTERFACE
    return false;
  }

  bool stage_identity(const StageInfo& left, const StageInfo& right) noexcept {
    if (!same_text(left.type_name, right.type_name) || left.input_count != right.input_count ||
        left.output_count != right.output_count || left.model_count != right.model_count ||
        left.capabilities != right.capabilities ||
        left.workspace.minimum_bytes != right.workspace.minimum_bytes ||
        left.workspace.preferred_bytes != right.workspace.preferred_bytes ||
        left.workspace.persistent_bytes != right.workspace.persistent_bytes ||
        left.workspace.policy != right.workspace.policy)
      return false;

    const std::array<std::int32_t, 2> counts{left.input_count, left.output_count};
    const std::array<std::pair<const PortInfo*, const PortInfo*>, 2> directions{
        std::pair{left.inputs, right.inputs},
        std::pair{left.outputs, right.outputs}};
    for (std::size_t direction = 0; direction < directions.size(); ++direction) {
      const std::pair<const PortInfo*, const PortInfo*> ports = directions[direction];
      const std::int32_t count = counts[direction];
      if (count && (!ports.first || !ports.second)) return false;
      for (std::int32_t i = 0; i < count; ++i)
        if (!same_text(ports.first[i].name, ports.second[i].name) ||
            ports.first[i].contract != ports.second[i].contract ||
            ports.first[i].optional != ports.second[i].optional)
          return false;
    }

    for (std::int32_t i = 0; i < left.model_count; ++i)
      if (!left.models || !right.models || !same_text(left.models[i].name, right.models[i].name) ||
          !same_text(left.models[i].interface_id, right.models[i].interface_id) ||
          left.models[i].interface_major != right.models[i].interface_major ||
          left.models[i].interface_minor != right.models[i].interface_minor ||
          left.models[i].required_capabilities != right.models[i].required_capabilities)
        return false;
    return true;
  }
}  // namespace curf::testing::detail
