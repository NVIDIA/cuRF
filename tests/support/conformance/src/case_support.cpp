// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Small helpers shared by every check family.
 *
 * Text and identity comparisons, the Problem-throwing need/require helpers,
 * and accessors that validate the optional setup records a case can select.
 */
#include "harness.hpp"

namespace curf::testing::detail {
  bool text_ok(const char* text) noexcept {
    return (text != nullptr) && (text[0] != 0) && ::strnlen(text, 4097) <= 4096;
  }

  bool same_text(const char* left, const char* right) noexcept {
    return (left != nullptr) && (right != nullptr) && std::strcmp(left, right) == 0;
  }

  bool model_identity(IModel* object, const ModelInfo& registered) noexcept {
    if (!object) return false;
    const ModelInfo actual = object->info();
    return same_text(actual.type_name, registered.type_name) &&
           same_text(actual.interface_id, registered.interface_id) &&
           actual.interface_major == registered.interface_major &&
           actual.interface_minor == registered.interface_minor &&
           actual.capabilities == registered.capabilities;
  }

  bool signal_selected(const CaseDefinition& definition) noexcept {
    return (definition.checks & kSignalEvidence) != 0;
  }

  const SignalEvidenceV1& signal_record(const CaseDefinition& definition) {
    require((definition.state != nullptr) &&
                reinterpret_cast<std::uintptr_t>(definition.state) % alignof(SignalEvidenceV1) == 0,
            "signal evidence state is absent or unaligned");
    const SignalEvidenceV1& record = *static_cast<const SignalEvidenceV1*>(definition.state);
    require(
        record.struct_size == sizeof(record) && record.major == 1 && (record.minor == 0u) &&
            record.variant_count == definition.variant_count && record.variant_count <= 5 &&
            (record.variant_count != 0u) && (record.variants != nullptr) &&
            reinterpret_cast<std::uintptr_t>(record.variants) % alignof(SignalVariantEvidenceV1) ==
                0,
        "signal evidence size, version or variant array differs");
    return record;
  }

  void* model_callback_state(const CaseDefinition& definition) noexcept {
    return signal_selected(definition)
               ? static_cast<const SignalEvidenceV1*>(definition.state)->callback_state
               : definition.state;
  }

  const SignalVariantEvidenceV1& signal_entry(const CaseDefinition& definition,
                                              const CaseVariant& variant) {
    const SignalEvidenceV1& record = signal_record(definition);
    for (std::size_t i = 0; i < definition.variant_count; ++i)
      if (&definition.variants[i] == &variant) return record.variants[i];
    throw Problem{invalid("signal variant does not belong to the immutable case")};
  }

  bool one_producer_selected(const CaseDefinition& definition) noexcept {
    return (definition.checks & kOneProducerStageSetup) != 0;
  }

  const OneProducerStageSetupV1& one_producer_record(const CaseDefinition& definition) {
    require(
        definition.checks == (kOneProducerStageSetup | kPreparedRunContext | kResources) &&
            (definition.invoke_model == nullptr) && (definition.observe_owner == nullptr) &&
            (definition.models == nullptr) && (definition.model_count == 0u) &&
            (definition.state != nullptr) &&
            reinterpret_cast<std::uintptr_t>(definition.state) % alignof(OneProducerStageSetupV1) ==
                0,
        "one-producer selection, callbacks or state are invalid");
    const OneProducerStageSetupV1& record =
        *static_cast<const OneProducerStageSetupV1*>(definition.state);
    require(record.struct_size == sizeof(OneProducerStageSetupV1) && record.major == 1 &&
                record.minor == 0 && record.setup.struct_size == sizeof(StageSetupV1) &&
                record.setup.major == 1 && record.setup.minor == 0,
            "one-producer setup size or version differs");
    return record;
  }

  bool explicit_setup_selected(const CaseDefinition& definition) noexcept {
    return (definition.checks & (kExplicitStageModelSetup | kOneProducerStageSetup)) != 0;
  }

  const StageSetupV1& explicit_setup_record(const CaseDefinition& definition) {
    if (one_producer_selected(definition)) return one_producer_record(definition).setup;

    // Explicit setup accepts no check bits above kExplicitStageModelSetup.
    require(explicit_setup_selected(definition) &&
                ((definition.checks & kPreparedRunContext) != 0u) &&
                ((definition.checks & kOrderedChunkReplay) == 0u) &&
                ((definition.checks & ~((1u << 13) - 1)) == 0u) &&
                (definition.invoke_model == nullptr) && (definition.observe_owner == nullptr) &&
                (definition.models == nullptr) && (definition.model_count == 0u) &&
                (definition.state != nullptr) &&
                reinterpret_cast<std::uintptr_t>(definition.state) % alignof(StageSetupV1) == 0,
            "explicit stage setup selection, callbacks or state are invalid");
    const StageSetupV1& setup = *static_cast<const StageSetupV1*>(definition.state);
    require(setup.struct_size == sizeof(StageSetupV1) && setup.major == 1 && setup.minor == 0,
            "explicit stage setup size or version differs");
    return setup;
  }
}  // namespace curf::testing::detail
