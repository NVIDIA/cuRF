// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Public API of the conformance kit.
 *
 * Providers describe cases (inputs, expected outputs and setup) through
 * IConformanceProvider; run() executes them against registered candidate types
 * and reports one evidence row per check to a ReportSink.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/simulator/runtime/executor.hpp>
#include <type_traits>

#if defined(_WIN32)
#if defined(CURF_TESTING_BUILD)
#define CURF_TESTING_EXPORT __declspec(dllexport)
#else
#define CURF_TESTING_EXPORT __declspec(dllimport)
#endif
#else
#define CURF_TESTING_EXPORT __attribute__((visibility("default")))
#endif

namespace curf::testing {
  inline constexpr const char* kProviderInterface = "curf.testing.IConformanceProvider";
  inline constexpr std::uint16_t kProviderMajor = 1, kProviderMinor = 1;

  enum class CheckId : std::uint8_t {
    schema,
    repeatability,
    chunk_invariance,
    domain,
    block_overlap,
    streams,
    resources,
    ownership,
    concurrency,
    abi,
    single_source,
    time_identity,
    phase_spectra,
    hooks,
    external_rf,
    power,
    polarization,
    count
  };
  inline constexpr std::size_t kCheckCount = static_cast<std::size_t>(CheckId::count);

  enum class EvidenceState : std::uint8_t { passed, failed, pending };

  enum class Comparison : std::uint8_t { exact_bytes, maximum_absolute, minimum_ser_db };

  // Bits of CaseDefinition::checks.
  enum CaseChecks : std::uint32_t {
    kRepeatability = 1u << 0,
    kChunkInvariance = 1u << 1,
    kDelayedInput = 1u << 2,
    kResources = 1u << 3,
    kOwnership = 1u << 4,
    kConcurrency = 1u << 5,
    kModelGraphCapturable = 1u << 6,
    // Use a real executor prepare context. ExecCtx still uses the sealed
    // CountingAllocator; actual setup pool snapshots are reported separately.
    kPreparedRunContext = 1u << 7,
    // Reuse the case's numeric expected comparison as evidence for another
    // area. Not a separate observation; requires an actual numeric tensor.
    kReferencePower = 1u << 8,
    kReferencePolarization = 1u << 9,
    kReferencePhaseSpectra = 1u << 10,
    // Variant0 is a whole collection; the remaining variants run in order on
    // one second prepared stateful Pulse1/Signal3 -> ComplexRaster6 subject.
    kOrderedChunkReplay = 1u << 11,
    // Prepared stage only: state points to immutable StageSetupV1; both
    // callbacks and the models table must be null.
    kExplicitStageModelSetup = 1u << 12
  };

  // Prepared, one-variant stage only. state is OneProducerStageSetupV1;
  // mutually exclusive with kExplicitStageModelSetup.
  inline constexpr std::uint32_t kOneProducerStageSetup = 1u << 13;

  // Provider 1.1 only. Immutable SignalEvidenceV1 state; ordinary prepared
  // signal cases only. This bit declares observations, never completion.
  inline constexpr std::uint32_t kSignalEvidence = 1u << 14;

  inline constexpr std::size_t kNoSignalEvidenceIndex = static_cast<std::size_t>(-1);

  // The subject: an IReceiverEffect model or the receive stage. Either reads
  // the Pulse input and one Signal input.
  enum class SignalEvidenceMode : std::uint8_t { effect, receive_stage };

  enum class SignalAliasPolicy : std::uint8_t { const_inputs, post_apply_signal };

  struct SignalVariantEvidenceV1 {
    SignalEvidenceMode mode = SignalEvidenceMode::effect;
    Domain domain = Domain::fast_time;
    SignalAliasPolicy alias = SignalAliasPolicy::const_inputs;
    // Existing ExpectedTensor indexes, not extra references or outputs.
    const std::size_t* iq_expected = nullptr;
    std::size_t iq_expected_count = 0;
    std::size_t header_expected = kNoSignalEvidenceIndex;
    std::size_t axis0_expected = kNoSignalEvidenceIndex;
    std::size_t axis_step_expected = kNoSignalEvidenceIndex;
    std::size_t noise_expected = kNoSignalEvidenceIndex;
    std::size_t capability_expected = kNoSignalEvidenceIndex;
    std::size_t epoch_peer = kNoSignalEvidenceIndex;
    // Receive-stage scalar noise profile only; independent public formula.
    double receive_noise_power = 0, receive_noise_absolute = 0;
  };

  struct SignalEvidenceV1 {
    std::uint32_t struct_size = sizeof(SignalEvidenceV1);
    std::uint16_t major = 1, minor = 0;
    void* callback_state = nullptr;
    const SignalVariantEvidenceV1* variants = nullptr;
    std::size_t variant_count = 0;
  };

  struct Applicability {
    // An applicable check without evidence stays pending and makes the run incomplete.
    bool applicable = true;
    const char* reason = nullptr;  // Required for an inapplicable check.
  };

  struct TensorFixture {
    std::size_t view_offset;  // TensorView offset in the immutable input record.
    TensorSpec spec;
    const void* values;  // Independent dense host input bytes; copied by the kit.
    std::size_t value_bytes;
  };

  struct InputFixture {
    ContractId contract;
    const void* view;
    std::size_t view_bytes;
    const TensorFixture* tensors;
    std::size_t tensor_count;
  };

  struct OutputFixture {
    ContractId contract;
    std::size_t view_bytes;
    const TensorSpec* tensors;
    const std::size_t* tensor_view_offsets;
    std::size_t tensor_count;
  };

  struct ExpectedTensor {
    std::size_t port, tensor;
    const void* values;  // Independent host reference bytes, never candidate output.
    std::size_t value_bytes;
    Comparison comparison = Comparison::exact_bytes;
    double maximum_absolute = 0;
    double minimum_ser_db = 0;
  };

  // Opt-in ordered replay only: independent scalar-only ComplexRasterBlock,
  // port0, exact_bytes, sizeof(record), every TensorView canonical absent.
  // The kit compares documented logical fields, never padding or pointers.
  inline constexpr std::size_t kExpectedComplexRasterScalars = static_cast<std::size_t>(-1);

  struct OwnerObservation {
    std::int64_t references, retain_calls, release_calls, ready_calls, use_calls;
  };

  struct CaseVariant {
    const char* name;
    BlockHeader header;
    RngKey rng;
    WorkLimits limits;
    const InputFixture* inputs;
    std::size_t input_count;
    const OutputFixture* outputs;
    std::size_t output_count;
    const ExpectedTensor* expected;
    std::size_t expected_count;
    StatusCode expected_execute = StatusCode::ok;
    bool override_workspace = false;
    std::size_t workspace_bytes = 0;
    const OwnerObservation* expected_owner_on_error = nullptr;
    StatusCode expected_prepare = StatusCode::ok;
    StatusCode expected_wait_ready = StatusCode::ok;
    StatusCode expected_record_use = StatusCode::ok;
    StatusCode expected_finish = StatusCode::ok;
  };

  struct ModelInvocation {
    IModel* subject;  // Exact factory object selected by the kit; borrowed during the call.
    const BlockHeader* header;
    const Inputs* inputs;
    const TensorView* outputs;  // Flattened in port/tensor order, kit-owned storage.
    std::size_t output_count;
    ExecCtx exec;
  };

  struct ModelFixture {
    // Model subject: at most one fixture names a registered stage. Its slot
    // binds the subject in that stage and params configure it; the other
    // fixtures fill the stage's remaining slots. Implies kPreparedRunContext.
    // Stage subject with kPreparedRunContext: model entries bind subject slots.
    // Stage entries are configure-only one-slot auxiliaries; slot selects the
    // subject's bound model, borrowed at auxiliary slot 0. Auxiliaries are
    // configured in table order before the subject and are never prepared,
    // executed or finished. Model slots stay unique.
    std::uint32_t slot;
    const char* type_name;
    Params params;
  };

  struct SetupModelV1 {
    const char* type_name;
    Params params;
  };

  struct SetupBindingV1 {
    std::uint32_t slot, model_index;
  };

  struct SetupStageV1 {
    const char* type_name;
    Params params;
    const SetupBindingV1* bindings = nullptr;
    std::size_t binding_count = 0;
  };

  struct StageSetupV1 {
    // Borrowed immutable arrays/Params, retained with the complete provider
    // owner through all queued work. All model indexes address models below.
    std::uint32_t struct_size = sizeof(StageSetupV1);
    std::uint16_t major = 1, minor = 0;
    const SetupModelV1* models = nullptr;
    std::size_t model_count = 0;
    const SetupBindingV1* subject_bindings = nullptr;
    std::size_t subject_binding_count = 0;
    const SetupStageV1* stages = nullptr;  // Configure in this explicit order.
    std::size_t stage_count = 0;
    const std::uint32_t* prepare_model_indices = nullptr;
    std::size_t prepare_model_count = 0;  // Complete permutation, one prepare each.
  };

  struct OneProducerStageSetupV1 {
    std::uint32_t struct_size = sizeof(OneProducerStageSetupV1);
    std::uint16_t major = 1, minor = 0;
    StageSetupV1 setup{};  // Unchanged model/configure order; no graph or callbacks.
    std::uint32_t producer_stage_index = 0;  // One existing setup.stages entry.
    const InputFixture* inputs = nullptr;
    std::size_t input_count = 0;
    const OutputFixture* outputs = nullptr;
    std::size_t output_count = 0;
    const ExpectedTensor* expected = nullptr;
    std::size_t expected_count = 0;
  };

  struct CaseDefinition {
    const char* type_name;
    const char* case_name;
    Params params;
    const CaseVariant* variants;
    std::size_t variant_count;
    std::uint32_t checks;
    const Applicability* applicability;  // Exactly kCheckCount records, or null (all required).
    std::size_t maximum_setup_allocations;
    // Bit12: immutable StageSetupV1. Bit13: immutable OneProducerStageSetupV1.
    // Bit14: immutable SignalEvidenceV1; model calls receive callback_state.
    // Otherwise callback state. Keep all setup/provider backing through completion.
    void* state;
    // Interface-specific enqueue only. The kit copies and grades output itself.
    Status (*invoke_model)(void*, const ModelInvocation&) noexcept;
    // Raw callback counters only. The kit grades them against public expected
    // counts; this callback cannot return a conformance verdict.
    Status (*observe_owner)(void*, const MessageView&, OwnerObservation&) noexcept = nullptr;
    const ModelFixture* models = nullptr;
    std::size_t model_count = 0;
    const SceneSnapshot* scene = nullptr;
    const PhaseReferenceStore* phases = nullptr;
    CheckId reference_area = CheckId::repeatability;
    const char* reference_rule = nullptr;
    const char* reference_provenance = nullptr;
  };

  struct ProviderV1 {
    std::uint32_t struct_size = sizeof(ProviderV1);
    std::uint16_t abi_major = kProviderMajor, abi_minor = kProviderMinor;
    RegistryOwner owner{};
    const CaseDefinition* cases = nullptr;
    std::size_t case_count = 0;
  };

  class CURF_TESTING_EXPORT IConformanceProvider : public IModel {
   public:
    ~IConformanceProvider() override;
    // Borrowed table, input/reference bytes and callbacks. The kit retains owner
    // and this factory object until queued work and callbacks have completed.
    virtual ProviderV1 cases() const noexcept = 0;
  };

  struct AllocatorCounts {
    std::size_t setup_attempts = 0, setup_allocations = 0, setup_bytes = 0;
    std::size_t execution_attempts = 0, execution_allocations = 0;
    std::size_t live_bytes = 0, peak_bytes = 0;
  };

  // Measures only the IAllocator supplied in RunContext and ExecCtx. It does not
  // observe hidden malloc/new/CUDA calls. Execution allocations are refused.
  class CURF_TESTING_EXPORT CountingAllocator final : public IAllocator {
   public:
    CountingAllocator() noexcept;
    ~CountingAllocator() override;
    CountingAllocator(const CountingAllocator&) = delete;
    CountingAllocator& operator=(const CountingAllocator&) = delete;
    Status prepare(std::int32_t device, std::size_t budget_bytes) noexcept;
    void seal() noexcept;
    void* allocate(std::size_t, cudaStream_t) noexcept override;
    void deallocate(void*, std::size_t, cudaStream_t) noexcept override;
    AllocatorCounts counts() const noexcept;
    PoolStats stats() const noexcept;
    Status drain() noexcept;

   private:
    struct Impl;
    Impl* impl_ = nullptr;
  };

  struct RunOptions {
    const char* type_name = nullptr;
    const char* case_name = nullptr;
    std::int32_t device = 0;
    std::uint64_t timeout_ms = 10000;
    std::size_t device_budget_bytes = 1048576;
    std::size_t pinned_budget_bytes = 1048576;
    std::size_t host_budget_bytes = 1048576;
    std::size_t maximum_cases = 4096;
    std::size_t maximum_variants = 64;
    std::size_t maximum_ports = 64;
    std::size_t maximum_tensors = 64;
    std::size_t maximum_view_bytes = 1048576;
  };

  struct ReportRow {
    const char* type_name;
    const char* case_name;
    CheckId area;
    const char* check_name;
    EvidenceState state;
    bool applicable;
    StatusCode status_code;
    double measured, expected;
    const char* rule;
    const char* reason;
    const char* variant_name = nullptr;
    std::int64_t block_index = -1, semantic_id = -1;
    const char* reference_provenance = nullptr;
  };

  struct ReportTotals {
    std::size_t passed = 0, failed = 0, pending = 0, required_pending = 0;
    bool complete = false;
  };

  struct ReportSink {
    void* state;
    Status (*row)(void*, const ReportRow&) noexcept;  // Borrowed strings, copy during callback.
  };

  // Provider Registry must be distinct from the candidate Registry. Provider
  // ModelObjects and table owners remain live through all tests and safe drain.
  CURF_TESTING_EXPORT Status run(Registry& candidates,
                                 Registry& providers,
                                 const RunOptions&,
                                 const ReportSink&,
                                 ReportTotals&) noexcept;
  CURF_TESTING_EXPORT const char* check_name(CheckId) noexcept;
  CURF_TESTING_EXPORT const char* state_name(EvidenceState) noexcept;
  CURF_TESTING_EXPORT const char* status_name(StatusCode) noexcept;

  static_assert(std::is_standard_layout_v<ProviderV1> && std::is_trivially_copyable_v<ProviderV1>);
  static_assert(std::is_standard_layout_v<SignalEvidenceV1> &&
                std::is_trivially_copyable_v<SignalEvidenceV1>);
  static_assert(std::is_standard_layout_v<SignalVariantEvidenceV1> &&
                std::is_trivially_copyable_v<SignalVariantEvidenceV1>);
  static_assert(std::is_standard_layout_v<CaseDefinition> &&
                std::is_trivially_copyable_v<CaseDefinition>);
  static_assert(std::is_standard_layout_v<StageSetupV1> &&
                std::is_trivially_copyable_v<StageSetupV1>);
  static_assert(std::is_standard_layout_v<OneProducerStageSetupV1> &&
                std::is_trivially_copyable_v<OneProducerStageSetupV1>);
  static_assert(offsetof(OneProducerStageSetupV1, struct_size) == 0 &&
                offsetof(OneProducerStageSetupV1, major) == 4 &&
                offsetof(OneProducerStageSetupV1, minor) == 6 &&
                offsetof(OneProducerStageSetupV1, setup) == 8);
}  // namespace curf::testing
