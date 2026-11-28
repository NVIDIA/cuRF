// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <new>

#include "public_fixture.hpp"

namespace acceptance {
  using namespace curf::testing;
  // These values are independent, literal acceptance data. Never update them from
  // candidate output. Integer arithmetic is exact in binary32 for these inputs.
  constexpr float kInput4[]{-3, 0, 2, 9};
  constexpr float kInputLeft[]{-3, 0};
  constexpr float kInputRight[]{2, 9};
  constexpr float kExpected4[]{-2, 7, 13, 34};
  constexpr float kExpectedLeft[]{-2, 7};
  constexpr float kExpectedRight[]{13, 34};
  const c64 kSignalInput4[]{c64{kInput4[0], 0},
                            c64{kInput4[1], 0},
                            c64{kInput4[2], 0},
                            c64{kInput4[3], 0}};
  const c64 kSignalInputLeft[]{c64{kInputLeft[0], 0}, c64{kInputLeft[1], 0}};
  const c64 kSignalInputRight[]{c64{kInputRight[0], 0}, c64{kInputRight[1], 0}};
  const c64 kSignalExpected4[]{c64{kExpected4[0], 0},
                               c64{kExpected4[1], 0},
                               c64{kExpected4[2], 0},
                               c64{kExpected4[3], 0}};
  const c64 kSignalExpectedLeft[]{c64{kExpectedLeft[0], 0}, c64{kExpectedLeft[1], 0}};
  const c64 kSignalExpectedRight[]{c64{kExpectedRight[0], 0}, c64{kExpectedRight[1], 0}};
  const c64 kExpectedModel4[]{c64{3, 0}, c64{3, 0}, c64{3, 0}, c64{3, 0}};
  const c64 kExpectedModel2[]{c64{3, 0}, c64{3, 0}};
  constexpr Record kRecordWhole = signal_record(19, 5, 4);
  constexpr Record kRecordNewBlock = signal_record(20, 5, 4);
  constexpr Record kRecordLeft = signal_record(21, 5, 2);
  constexpr Record kRecordRight = signal_record(22, 5, 2);
  constexpr Record kRecordWorkspace = signal_record(23, 5, 4);
  constexpr Record kRecordLimited = signal_record(24, 5, 4);
  constexpr TensorSpec kComplex4{DType::c64, Device::cuda, 3, {1, 4, 1}};
  constexpr TensorSpec kComplex2{DType::c64, Device::cuda, 3, {1, 2, 1}};
  constexpr std::size_t kTensorOffset[]{offsetof(Record, data)};
  const TensorFixture kTensor4{offsetof(Record, data),
                               kComplex4,
                               kSignalInput4,
                               sizeof(kSignalInput4)};
  const TensorFixture kTensorLeft{offsetof(Record, data),
                                  kComplex2,
                                  kSignalInputLeft,
                                  sizeof(kSignalInputLeft)};
  const TensorFixture kTensorRight{offsetof(Record, data),
                                   kComplex2,
                                   kSignalInputRight,
                                   sizeof(kSignalInputRight)};
  const InputFixture kIn4{kContract, &kRecordWhole, sizeof(Record), &kTensor4, 1};
  const InputFixture kInNewBlock{kContract, &kRecordNewBlock, sizeof(Record), &kTensor4, 1};
  const InputFixture kInLeft{kContract, &kRecordLeft, sizeof(Record), &kTensorLeft, 1};
  const InputFixture kInRight{kContract, &kRecordRight, sizeof(Record), &kTensorRight, 1};
  const InputFixture kInWorkspace{kContract, &kRecordWorkspace, sizeof(Record), &kTensor4, 1};
  const InputFixture kInLimited{kContract, &kRecordLimited, sizeof(Record), &kTensor4, 1};
  constexpr OutputFixture kOut4{kContract, sizeof(Record), &kComplex4, kTensorOffset, 1};
  constexpr OutputFixture kOut2{kContract, sizeof(Record), &kComplex2, kTensorOffset, 1};
  constexpr OutputFixture kModelOut4{kContract, sizeof(Record), &kComplex4, kTensorOffset, 1};
  constexpr OutputFixture kModelOut2{kContract, sizeof(Record), &kComplex2, kTensorOffset, 1};
  const ExpectedTensor kRef4{0,
                             0,
                             kSignalExpected4,
                             sizeof(kSignalExpected4),
                             Comparison::exact_bytes};
  const ExpectedTensor kRefLeft{0,
                                0,
                                kSignalExpectedLeft,
                                sizeof(kSignalExpectedLeft),
                                Comparison::exact_bytes};
  const ExpectedTensor kRefRight{0,
                                 0,
                                 kSignalExpectedRight,
                                 sizeof(kSignalExpectedRight),
                                 Comparison::exact_bytes};
  const ExpectedTensor kRefModel4{0,
                                  0,
                                  kExpectedModel4,
                                  sizeof(kExpectedModel4),
                                  Comparison::exact_bytes};
  const ExpectedTensor kRefModel2{0,
                                  0,
                                  kExpectedModel2,
                                  sizeof(kExpectedModel2),
                                  Comparison::exact_bytes};
  const ExpectedTensor kRefModelSer{0,
                                    0,
                                    kExpectedModel4,
                                    sizeof(kExpectedModel4),
                                    Comparison::minimum_ser_db,
                                    0,
                                    90};
  const ExpectedTensor kRefModelAbsolute{0,
                                         0,
                                         kExpectedModel2,
                                         sizeof(kExpectedModel2),
                                         Comparison::maximum_absolute,
                                         0,
                                         0};
  constexpr ModelFixture kBinding{0, kGain, kEmpty};

  constexpr BlockHeader header(std::int64_t block, std::int64_t first, std::int32_t count) {
    BlockHeader result{};
    result.contract = kPulseBlockId;
    result.run_id = 17;
    result.scenario_id = 23;
    result.receiver_id = 5;
    result.block_index = block;
    result.window_begin = first;
    result.window_count = count;
    result.tx_count = count;
    result.epoch = {1000000007};
    result.scene_version = 1;
    result.provenance_hash = 0x694E646570656E64ULL;
    return result;
  }
  constexpr CaseVariant variant(const char* name,
                                BlockHeader h,
                                const InputFixture* input,
                                const OutputFixture* output,
                                const ExpectedTensor* expected) {
    CaseVariant result{};
    result.name = name;
    result.header = h;
    result.rng = {17, 29};
    result.limits = {64, 64, 4096};
    result.inputs = input;
    result.input_count = input ? 1 : 0;
    result.outputs = output;
    result.output_count = 1;
    result.expected = expected;
    result.expected_count = expected ? 1 : 0;
    return result;
  }
  const std::array<CaseVariant, 6> kStageVariants = [] {
    std::array<CaseVariant, 6> result{
        variant("whole", header(19, 71, 4), &kIn4, &kOut4, &kRef4),
        variant("repeat", header(19, 71, 4), &kIn4, &kOut4, &kRef4),
        variant("new-block-same-semantic", header(20, 71, 4), &kInNewBlock, &kOut4, &kRef4),
        variant("left-partition", header(21, 71, 2), &kInLeft, &kOut2, &kRefLeft),
        variant("right-partition", header(22, 73, 2), &kInRight, &kOut2, &kRefRight),
        variant("minimum-workspace", header(23, 71, 4), &kInWorkspace, &kOut4, &kRef4)};
    result[5].override_workspace = true;
    result[5].workspace_bytes = 256;
    return result;
  }();
  const CaseVariant kLimited = [] {
    auto result = variant("expected-work-limit", header(24, 71, 4), &kInLimited, &kOut4, nullptr);
    result.limits.max_paths = 3;
    result.expected_execute = StatusCode::work_limit;
    return result;
  }();
  const std::array<CaseVariant, 4> kModelVariants{
      variant("literal-four", header(31, 71, 4), nullptr, &kModelOut4, &kRefModel4),
      variant("literal-two", header(32, 71, 2), nullptr, &kModelOut2, &kRefModel2),
      variant("literal-four-raw-ser", header(33, 71, 4), nullptr, &kModelOut4, &kRefModelSer),
      variant("literal-two-maximum-absolute",
              header(34, 71, 2),
              nullptr,
              &kModelOut2,
              &kRefModelAbsolute)};
  const std::array<Applicability, kCheckCount> kStageApplicability = [] {
    std::array<Applicability, kCheckCount> result{};
    result.fill(Applicability{true, nullptr});
    result[static_cast<std::size_t>(CheckId::domain)] = {
        false,
        "Affine arithmetic has no domain conversion interface."};
    result[static_cast<std::size_t>(CheckId::block_overlap)] = {
        false,
        "Affine arithmetic has no halo or overlapping history."};
    result[static_cast<std::size_t>(CheckId::concurrency)] = {
        false,
        "This stage stores an output descriptor and is tested with serialized calls."};
    result[static_cast<std::size_t>(CheckId::single_source)] = {
        false,
        "No physical source or synthesis contract is present."};
    result[static_cast<std::size_t>(CheckId::time_identity)] = {
        false,
        "Header identities are fixed metadata; no physical time conversion is implemented."};
    result[static_cast<std::size_t>(CheckId::phase_spectra)] = {
        false,
        "No phase or spectral interface is invoked."};
    result[static_cast<std::size_t>(CheckId::hooks)] = {false,
                                                        "No device hook interface is registered."};
    result[static_cast<std::size_t>(CheckId::external_rf)] = {
        false,
        "No external RF source is registered."};
    result[static_cast<std::size_t>(CheckId::power)] = {
        false,
        "This arithmetic transport fixture supplies no physical power calibration evidence."};
    result[static_cast<std::size_t>(CheckId::polarization)] = {
        false,
        "The affine output has no polarization axes."};
    return result;
  }();
  const std::array<Applicability, kCheckCount> kModelApplicability = [] {
    auto result = kStageApplicability;
    result[static_cast<std::size_t>(CheckId::ownership)] = {
        false,
        "The literal model has no borrowed input owner or published message."};
    result[static_cast<std::size_t>(CheckId::chunk_invariance)] = {
        false,
        "Literal model output capacities are separate shapes; no chunk reconstruction contract is "
        "claimed."};
    return result;
  }();
  Status invoke_literal(void*, const ModelInvocation& invocation) noexcept {
    auto* model = dynamic_cast<IWaveform*>(invocation.subject);
    if (!model || invocation.output_count != 1 || !invocation.outputs || !invocation.header ||
        std::strcmp(model->info().type_name, kGain) != 0)
      return {StatusCode::invalid_argument, "factory-selected literal waveform"};
    const auto context_valid = validate(*invocation.header, kPulseBlockId);
    if (!is_ok(context_valid)) return context_valid;
    const auto record = signal_record(*invocation.header, invocation.outputs[0]);
    const auto valid = validate(record);
    if (!is_ok(valid)) return valid;
    auto samples = record.data;
    if (samples.rank != 3 || samples.shape[0] != 1 || samples.shape[2] != 1)
      return {StatusCode::invalid_argument, "literal signal shape"};
    samples.rank = 1;
    samples.shape[0] = record.data.shape[1];
    for (std::size_t i = 1; i < kMaxTensorRank; ++i) samples.shape[i] = 0;
    return model->samples(0, 1, samples, invocation.exec);
  }
  const std::array<CaseDefinition, 10> kCases = [] {
    std::array<CaseDefinition, 10> result{};
    constexpr const char* names[]{kStage,
                                  "acceptance.allocate_during_execute",
                                  "acceptance.refuse_capture",
                                  "acceptance.omit_ownership",
                                  "acceptance.omit_ready",
                                  "acceptance.wrong_metadata",
                                  "acceptance.wrong_factory_type",
                                  "acceptance.wrong_arithmetic"};
    for (std::size_t i = 0; i < 8; ++i) {
      result[i].type_name = names[i];
      result[i].case_name = "affine";
      result[i].params = kEmpty;
      result[i].variants = kStageVariants.data();
      result[i].variant_count = kStageVariants.size();
      result[i].checks =
          kRepeatability | kChunkInvariance | kDelayedInput | kResources | kOwnership;
      result[i].applicability = kStageApplicability.data();
      result[i].maximum_setup_allocations = 1;
      result[i].models = &kBinding;
      result[i].model_count = 1;
      result[i].reference_rule =
          "Exact binary32 real y=3*x+7 with unchanged literal references and exact positive-zero "
          "imaginary bytes.";
      result[i].reference_provenance = "independent-public-contract-v1";
    }
    result[8] = result[0];
    result[8].case_name = "expected-work-limit";
    result[8].variants = &kLimited;
    result[8].variant_count = 1;
    result[8].checks = kResources;
    // No numerical result is expected when the public work bound rejects a call.
    result[8].applicability = nullptr;
    result[9].type_name = kGain;
    result[9].case_name = "literal-model";
    result[9].params = kEmpty;
    result[9].variants = kModelVariants.data();
    result[9].variant_count = kModelVariants.size();
    result[9].checks = kRepeatability | kResources | kModelGraphCapturable;
    result[9].applicability = kModelApplicability.data();
    result[9].maximum_setup_allocations = 0;
    result[9].invoke_model = invoke_literal;
    result[9].reference_rule =
        "Each complex output is literal (3,0); exact bytes plus raw SER >=90 dB and maximum "
        "absolute error <=0 variants.";
    result[9].reference_provenance = "independent-public-contract-v1";
    return result;
  }();

  constexpr ReadinessVectorRecord kReadinessRecord{};
  constexpr TensorSpec kReadiness4{DType::f64, Device::cuda, 1, {4}};
  constexpr TensorSpec kReadiness2{DType::f64, Device::cuda, 1, {2}};
  constexpr std::size_t kReadinessOffset[]{offsetof(ReadinessVectorRecord, values)};
  constexpr std::array<double, 4> kReadinessInput4{kInput4[0], kInput4[1], kInput4[2], kInput4[3]};
  constexpr std::array<double, 2> kReadinessInputLeft{kInputLeft[0], kInputLeft[1]};
  constexpr std::array<double, 2> kReadinessInputRight{kInputRight[0], kInputRight[1]};
  constexpr std::array<double, 4> kReadinessExpected4{kExpected4[0],
                                                      kExpected4[1],
                                                      kExpected4[2],
                                                      kExpected4[3]};
  constexpr std::array<double, 2> kReadinessExpectedLeft{kExpectedLeft[0], kExpectedLeft[1]};
  constexpr std::array<double, 2> kReadinessExpectedRight{kExpectedRight[0], kExpectedRight[1]};
  const TensorFixture kReadinessTensor4{kReadinessOffset[0],
                                        kReadiness4,
                                        kReadinessInput4.data(),
                                        sizeof(kReadinessInput4)};
  const TensorFixture kReadinessTensorLeft{kReadinessOffset[0],
                                           kReadiness2,
                                           kReadinessInputLeft.data(),
                                           sizeof(kReadinessInputLeft)};
  const TensorFixture kReadinessTensorRight{kReadinessOffset[0],
                                            kReadiness2,
                                            kReadinessInputRight.data(),
                                            sizeof(kReadinessInputRight)};
  const InputFixture kReadinessIn4{kReadinessVectorId,
                                   &kReadinessRecord,
                                   sizeof(kReadinessRecord),
                                   &kReadinessTensor4,
                                   1};
  const InputFixture kReadinessInLeft{kReadinessVectorId,
                                      &kReadinessRecord,
                                      sizeof(kReadinessRecord),
                                      &kReadinessTensorLeft,
                                      1};
  const InputFixture kReadinessInRight{kReadinessVectorId,
                                       &kReadinessRecord,
                                       sizeof(kReadinessRecord),
                                       &kReadinessTensorRight,
                                       1};
  constexpr OutputFixture kReadinessOut4{kReadinessVectorId,
                                         sizeof(ReadinessVectorRecord),
                                         &kReadiness4,
                                         kReadinessOffset,
                                         1};
  constexpr OutputFixture kReadinessOut2{kReadinessVectorId,
                                         sizeof(ReadinessVectorRecord),
                                         &kReadiness2,
                                         kReadinessOffset,
                                         1};
  const ExpectedTensor kReadinessRef4{0,
                                      0,
                                      kReadinessExpected4.data(),
                                      sizeof(kReadinessExpected4),
                                      Comparison::exact_bytes};
  const ExpectedTensor kReadinessRefLeft{0,
                                         0,
                                         kReadinessExpectedLeft.data(),
                                         sizeof(kReadinessExpectedLeft),
                                         Comparison::exact_bytes};
  const ExpectedTensor kReadinessRefRight{0,
                                          0,
                                          kReadinessExpectedRight.data(),
                                          sizeof(kReadinessExpectedRight),
                                          Comparison::exact_bytes};
  const std::array<CaseVariant, 6> kReadinessVariants = [] {
    auto result = kStageVariants;
    const InputFixture* inputs[]{&kReadinessIn4,
                                 &kReadinessIn4,
                                 &kReadinessIn4,
                                 &kReadinessInLeft,
                                 &kReadinessInRight,
                                 &kReadinessIn4};
    const OutputFixture* outputs[]{&kReadinessOut4,
                                   &kReadinessOut4,
                                   &kReadinessOut4,
                                   &kReadinessOut2,
                                   &kReadinessOut2,
                                   &kReadinessOut4};
    const ExpectedTensor* expected[]{&kReadinessRef4,
                                     &kReadinessRef4,
                                     &kReadinessRef4,
                                     &kReadinessRefLeft,
                                     &kReadinessRefRight,
                                     &kReadinessRef4};
    for (std::size_t i = 0; i < result.size(); ++i) {
      result[i].inputs = inputs[i];
      result[i].outputs = outputs[i];
      result[i].expected = expected[i];
    }
    return result;
  }();
  const std::array<Applicability, kCheckCount> kReadinessApplicability = [] {
    auto result = kStageApplicability;
    result[static_cast<std::size_t>(CheckId::phase_spectra)] = {true, nullptr};
    result[static_cast<std::size_t>(CheckId::concurrency)] = {true, nullptr};
    return result;
  }();
  struct ReadinessCaller {
    const bool wait_ready;
  };
  ReadinessCaller kOmittedWait{false}, kWaitedControl{true};
  Status invoke_readiness(void* state, const ModelInvocation& call) noexcept {
    auto* waveform = dynamic_cast<IWaveform*>(call.subject);
    const auto* input = call.inputs ? call.inputs->at(0) : nullptr;
    if (!state || !waveform || !call.header || !call.inputs || call.inputs->count != 1 || !input ||
        !input->data || input->bytes != sizeof(ReadinessVectorRecord) ||
        input->contract.id != kReadinessVectorId.id ||
        input->contract.major != kReadinessVectorId.major ||
        input->contract.minor != kReadinessVectorId.minor || call.output_count != 1 ||
        !call.outputs || !input->owner.state || !input->owner.retain || !input->owner.release ||
        !input->owner.wait_ready || !input->owner.record_use)
      return {StatusCode::invalid_argument, "typed readiness input/subject"};
    const auto info = waveform->info();
    if (!info.type_name || std::strcmp(info.type_name, kReadinessWaveform) || !info.interface_id ||
        std::strcmp(info.interface_id, kWaveformInterface) || info.interface_major != 1 ||
        info.interface_minor != 0 || info.capabilities != 0)
      return {StatusCode::invalid_argument, "exact readiness waveform identity"};
    auto status = validate(*call.header, kPulseBlockId);
    if (!is_ok(status)) return status;
    const auto& times = static_cast<const ReadinessVectorRecord*>(input->data)->values;
    const auto& output = call.outputs[0];
    if (times.dtype != DType::f64 || output.dtype != DType::f64 || times.rank != 1 ||
        output.rank != 1 || times.device != Device::cuda || output.device != Device::cuda ||
        times.device_id != call.exec.device || output.device_id != call.exec.device ||
        times.shape[0] != call.header->window_count || output.shape[0] != times.shape[0])
      return {StatusCode::invalid_argument, "typed readiness dimensions"};
    status = validate_dense_view(times);
    if (is_ok(status)) status = validate_dense_view(output);
    if (!is_ok(status)) return status;
    if (static_cast<const ReadinessCaller*>(state)->wait_ready) {
      status = input->owner.wait_ready(input->owner.state, call.exec.stream);
      if (!is_ok(status)) return status;
    }
    status = input->owner.record_use(input->owner.state, call.exec.stream);
    if (!is_ok(status)) return status;
    return waveform->phase(0, times, output, call.exec);
  }
  const std::array<CaseDefinition, 11> kExportedCases = [] {
    std::array<CaseDefinition, 11> result{};
    for (std::size_t i = 0; i < kCases.size(); ++i) result[i] = kCases[i];
    auto readiness = kCases[4];
    readiness.variants = kReadinessVariants.data();
    readiness.models = nullptr;
    readiness.model_count = 0;
    readiness.invoke_model = invoke_readiness;
    readiness.state = &kOmittedWait;
    readiness.checks |= kModelGraphCapturable;
    readiness.applicability = kReadinessApplicability.data();
    readiness.reference_area = CheckId::phase_spectra;
    readiness.reference_rule =
        "Exact f64 phase 3*t+7 cycles from unchanged scalar literal hi values and exact "
        "positive-zero lo components.";
    result[4] = readiness;
    readiness.case_name = "waited_control";
    readiness.state = &kWaitedControl;
    result[10] = readiness;
    return result;
  }();

  ProviderCounters kProviderCounters;
  Status retain_table(void* state) noexcept {
    auto& counters = *static_cast<ProviderCounters*>(state);
    ++counters.retains;
    ++counters.references;
    return success();
  }
  void release_table(void* state) noexcept {
    auto& counters = *static_cast<ProviderCounters*>(state);
    ++counters.releases;
    --counters.references;
  }
  class Provider final : public IConformanceProvider {
   public:
    Provider() noexcept { ++kProviderCounters.created; }
    ~Provider() override { ++kProviderCounters.destroyed; }
    ModelInfo info() const noexcept override {
      return {kProvider, kProviderInterface, kProviderMajor, kProviderMinor, 0};
    }
    Status prepare(const RunContext&) noexcept override { return success(); }
    ProviderV1 cases() const noexcept override {
      ProviderV1 out{};
      out.owner = {&kProviderCounters, retain_table, release_table};
      out.cases = kExportedCases.data();
      out.case_count = kExportedCases.size();
      if (ACCEPTANCE_MODE == 1) out.abi_major = 2;
      if (ACCEPTANCE_MODE == 2) out.struct_size = 1;
      if (ACCEPTANCE_MODE == 3) out.cases = nullptr;
      return out;
    }
  };
  Status create_provider(void*, const Params&, IModel*& out) noexcept {
    out = new (std::nothrow) Provider;
    return out ? success() : Status{StatusCode::out_of_memory, "provider factory"};
  }
  void destroy_provider(void*, IModel* model) noexcept { delete model; }
}  // namespace acceptance

extern "C" CURF_PLUGIN_ENTRY const struct curf_plugin_manifest* curf_plugin_manifest() {
  static const auto value = acceptance::manifest();
  return &value;
}
extern "C" CURF_PLUGIN_ENTRY int curf_plugin_register(curf_registry* registry,
                                                      const curf_host_info*) {
  using namespace acceptance;
  if (!registry) return 1;
  const ModelRegistration registration{
      {kProvider, kProviderInterface, kProviderMajor, kProviderMinor, 0},
      &kModelSchema,
      {nullptr, create_provider, destroy_provider},
      {}};
  return is_ok(registry->add_model(registration)) ? 0 : 1;
}
