// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Validates one-producer cases and runs their setup producer.
 *
 * A one-producer case pairs a zero-output subject stage with one helper
 * stage that writes a public record during setup. These checks hold every
 * fixture record to the public TensorView member maps of the three contracts
 * the route uses. Also holds the shared byte-size and spec helpers.
 */
#include "harness.hpp"

namespace curf::testing::detail {
  namespace {
    std::size_t producer_record_bytes(ContractId id) {
      if (id == kPulseBlockId) return sizeof(PulseBlock);
      if (id == kSignalBlockId) return sizeof(SignalBlock);
      if (id == kComplexRasterBlockId) return sizeof(ComplexRasterBlock);
      throw Problem{invalid("one-producer record contract is unsupported")};
    }

    void validate_producer_record(const MessageView& view, ContractLocation location) {
      require((view.data != nullptr) && view.bytes == producer_record_bytes(view.contract),
              "one-producer record size differs from its public contract");
      if (view.contract == kPulseBlockId)
        need(validate(*static_cast<const PulseBlock*>(view.data), location));
      else if (view.contract == kSignalBlockId)
        need(validate(*static_cast<const SignalBlock*>(view.data),
                      location == ContractLocation::internal_device));
      else
        need(validate(*static_cast<const ComplexRasterBlock*>(view.data), location));
    }
  }  // namespace

  void run_setup_producer(Harness& harness, Emitter& emit) {
    if (!harness.setup_producer) return;
    Harness& producer = *harness.setup_producer;
    // These rows observe setup, not numerical/RF behavior of the writer, so
    // only the resources area is marked as seen afterwards.
    const std::array<bool, kCheckCount> seen = emit.seen;

    producer.load_inputs();
    need(producer.wait(producer.producer, "setup.producer.inputs_ready"));
    for (const MessageView& input : producer.input_views)
      validate_producer_record(input, ContractLocation::internal_device);

    const Status status = producer.execute();
    emit.grade(CheckId::resources,
               "setup.producer.execution_status",
               is_ok(status),
               status,
               static_cast<double>(status.code),
               0,
               "one actual configured producer succeeds before subject execute");
    need(status);

    const bool copied = producer.copy_outputs(emit, true);
    need(producer.wait(producer.stream, "setup.producer.outputs_complete"));
    require(copied, "producer output owner readiness/use failed");
    for (const OutputStore& output : producer.output)
      validate_producer_record(output.view, ContractLocation::internal_device);
    const bool passed =
        grade_outputs(producer, emit, CheckId::resources, "setup.producer.independent_reference");

    emit.seen = seen;
    emit.seen[static_cast<std::size_t>(CheckId::resources)] = true;
    require(passed, "producer independent reference failed; subject execute skipped");
  }

  std::size_t checked_sum(std::size_t total, std::size_t addend) {
    require(addend <= std::numeric_limits<std::size_t>::max() - total, "fixture byte sum overflow");
    return total + addend;
  }

  bool same_spec(const TensorSpec& first, const TensorSpec& second) noexcept {
    return first.dtype == second.dtype && first.device == second.device &&
           first.rank == second.rank &&
           std::equal(std::begin(first.shape), std::end(first.shape), std::begin(second.shape));
  }

  std::size_t checked_tensor_bytes(const TensorSpec& spec) {
    require(spec.rank > 0 && spec.rank <= kMaxTensorRank &&
                (spec.device == Device::cuda || spec.device == Device::host_pinned ||
                 spec.device == Device::host),
            "ordered tensor category/rank is invalid");
    for (std::size_t i = 0; i < kMaxTensorRank; ++i)
      require(i < spec.rank ? spec.shape[i] > 0 : spec.shape[i] == 0,
              "ordered tensor shape is invalid");
    TensorLayout layout;
    need(dense_layout(spec.dtype, {spec.shape, spec.rank}, layout));
    return layout.bytes;
  }

  namespace {
    // Byte offsets of every public TensorView member of the five records this
    // route uses. Keep the table consistent with composer/layout.cpp.
    std::span<const std::size_t> producer_tensor_members(ContractId id) noexcept {
#define NR_PRODUCER_PULSE(group, type, field) (offsetof(PulseBlock, group) + offsetof(type, field))
      static constexpr std::size_t pulse[] = {
          NR_PRODUCER_PULSE(tx, TransmitSlice, transmission_id),
          NR_PRODUCER_PULSE(tx, TransmitSlice, transmitter_id),
          NR_PRODUCER_PULSE(tx, TransmitSlice, kind),
          NR_PRODUCER_PULSE(tx, TransmitSlice, TxTime),
          NR_PRODUCER_PULSE(tx, TransmitSlice, TxPos),
          NR_PRODUCER_PULSE(tx, TransmitSlice, TxVel),
          NR_PRODUCER_PULSE(tx, TransmitSlice, TxAtt),
          NR_PRODUCER_PULSE(tx, TransmitSlice, tx_config_id),
          NR_PRODUCER_PULSE(tx, TransmitSlice, waveform_id),
          NR_PRODUCER_PULSE(tx, TransmitSlice, beam_cmd_id),
          NR_PRODUCER_PULSE(tx, TransmitSlice, tx_pattern_id),
          NR_PRODUCER_PULSE(tx, TransmitSlice, tx_phase_ref_id),
          NR_PRODUCER_PULSE(tx, TransmitSlice, carrier_hz),
          NR_PRODUCER_PULSE(tx, TransmitSlice, peak_power_w),
          NR_PRODUCER_PULSE(tx, TransmitSlice, TxPosReported),
          NR_PRODUCER_PULSE(tx, TransmitSlice, TxVelReported),
          NR_PRODUCER_PULSE(tx, TransmitSlice, TxAttReported),
          NR_PRODUCER_PULSE(windows, Windows, NominalTx),
          NR_PRODUCER_PULSE(windows, Windows, RcvTime),
          NR_PRODUCER_PULSE(windows, Windows, RcvPos),
          NR_PRODUCER_PULSE(windows, Windows, RcvVel),
          NR_PRODUCER_PULSE(windows, Windows, RcvAtt),
          NR_PRODUCER_PULSE(windows, Windows, SC0),
          NR_PRODUCER_PULSE(windows, Windows, SCSS),
          NR_PRODUCER_PULSE(windows, Windows, RxBeamId),
          NR_PRODUCER_PULSE(windows, Windows, RxPhaseRefId),
          NR_PRODUCER_PULSE(windows, Windows, AmpSF),
          NR_PRODUCER_PULSE(windows, Windows, BlankBegin),
          NR_PRODUCER_PULSE(windows, Windows, BlankEnd),
          NR_PRODUCER_PULSE(windows_reported, WindowsReported, RcvPos),
          NR_PRODUCER_PULSE(windows_reported, WindowsReported, RcvVel),
          NR_PRODUCER_PULSE(windows_reported, WindowsReported, RcvAtt),
          NR_PRODUCER_PULSE(sar, WindowSar, SRPPos),
          NR_PRODUCER_PULSE(sar, WindowSar, aFDOP),
          NR_PRODUCER_PULSE(sar, WindowSar, aFRR1),
          NR_PRODUCER_PULSE(sar, WindowSar, aFRR2),
          NR_PRODUCER_PULSE(sar, WindowSar, TOA1),
          NR_PRODUCER_PULSE(sar, WindowSar, TOA2),
          NR_PRODUCER_PULSE(sar, WindowSar, TDTropoSRP),
          NR_PRODUCER_PULSE(sar, WindowSar, SIGNAL),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, anchor),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, transmission_id),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, tx_time),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, tx_pos),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, tx_vel),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, tx_att),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, carrier_hz),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, waveform_id),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, beam_cmd_id),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, tx_pattern_id),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, tx_phase_ref_id),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, peak_power_w),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, nominal_tx),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, rcv_time),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, rcv_pos),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, rcv_vel),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, rcv_att),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, rx_phase_ref_id),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, sc0),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, scss),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, srp),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, blank_begin),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, blank_end),
          NR_PRODUCER_PULSE(device, PulseBlockDevice, rx_phase_center),
          offsetof(PulseBlock, channels),
          offsetof(PulseBlock, pol_channels),
          offsetof(PulseBlock, tx_antennas)};
#undef NR_PRODUCER_PULSE
      static constexpr std::size_t raster[] = {
          offsetof(ComplexRasterBlock, data),
          offsetof(ComplexRasterBlock, axis_x) + offsetof(RasterAxis, values),
          offsetof(ComplexRasterBlock, axis_y) + offsetof(RasterAxis, values),
          offsetof(ComplexRasterBlock, source_window_index),
          offsetof(ComplexRasterBlock, source_transmission_id),
          offsetof(ComplexRasterBlock, source_time_s),
          offsetof(ComplexRasterBlock, source_srp),
          offsetof(ComplexRasterBlock, window_x),
          offsetof(ComplexRasterBlock, window_y)};
      static constexpr std::size_t signal[]{offsetof(SignalBlock, data)};

      if (id == kPulseBlockId) return pulse;
      if (id == kSignalBlockId) return signal;
      if (id == kComplexRasterBlockId) return raster;
      return {};
    }

    bool producer_tensor_member(ContractId id, std::size_t offset) noexcept {
      const std::span<const std::size_t> members = producer_tensor_members(id);
      return offset % alignof(TensorView) == 0 &&
             std::find(members.begin(), members.end(), offset) != members.end();
    }

    bool producer_offsets_disjoint(std::size_t first_offset, std::size_t second_offset) noexcept {
      return (first_offset < second_offset ? second_offset - first_offset
                                           : first_offset - second_offset) >= sizeof(TensorView);
    }

    // Device of a public member: the Pulse device group and each record's
    // main data tensor are CUDA; everything else, and any host export, is
    // pinned host memory.
    Device producer_member_device(ContractId id, std::size_t offset, bool host_export) noexcept {
      if (host_export) return Device::host_pinned;
      if (id == kPulseBlockId)
        return offset >= offsetof(PulseBlock, device) &&
                       offset < offsetof(PulseBlock, device) + sizeof(PulseBlockDevice)
                   ? Device::cuda
                   : Device::host_pinned;
      const std::size_t data_offset =
          id == kSignalBlockId ? offsetof(SignalBlock, data) : offsetof(ComplexRasterBlock, data);
      return offset == data_offset ? Device::cuda : Device::host_pinned;
    }

    void validate_producer_input(const InputFixture& input,
                                 bool host_export,
                                 const RunOptions& options) {
      // Raw record pointers are metadata only. Public validators read only our
      // aligned record and owned copies of the declared independent host bytes.
      std::size_t bytes = checked_sum(input.view_bytes, 255);
      for (std::size_t tensor_index = 0; tensor_index < input.tensor_count; ++tensor_index) {
        const TensorFixture& tensor = input.tensors[tensor_index];
        require(tensor.spec.device ==
                    producer_member_device(input.contract, tensor.view_offset, host_export),
                "one-producer input tensor location differs from its public member");
        bytes = checked_sum(bytes, sizeof(PlainBytes));
        bytes = checked_sum(bytes, checked_sum(tensor.value_bytes, 255));
      }
      require(bytes <= options.host_budget_bytes,
              "one-producer preflight owned host copies exceed the host budget");

      // Point every declared member at a host copy; undeclared members must
      // already be canonically absent.
      PlainBytes record;
      record.resize(input.view_bytes);
      std::memcpy(record.data(), input.view, input.view_bytes);
      std::vector<PlainBytes> payloads(input.tensor_count);
      for (const std::size_t offset : producer_tensor_members(input.contract)) {
        std::size_t index = 0;
        while (index < input.tensor_count && input.tensors[index].view_offset != offset) ++index;
        if (index == input.tensor_count) {
          TensorView absent;
          std::memcpy(&absent, record.data() + offset, sizeof absent);
          require(canonical_absent(absent),
                  "one-producer undeclared input field is not canonically absent");
          continue;
        }
        const TensorFixture& tensor = input.tensors[index];
        payloads[index].resize(tensor.value_bytes);
        std::memcpy(payloads[index].data(), tensor.values, tensor.value_bytes);
        TensorView patched{};
        patched.data = payloads[index].data();
        patched.dtype = tensor.spec.dtype;
        patched.device = Device::host_pinned;
        patched.device_id = -1;
        patched.rank = tensor.spec.rank;
        std::copy(std::begin(tensor.spec.shape),
                  std::end(tensor.spec.shape),
                  std::begin(patched.shape));
        std::memcpy(record.data() + offset, &patched, sizeof patched);
      }

      validate_producer_record({input.contract, record.data(), input.view_bytes, {}},
                               ContractLocation::host_export);
      if (input.contract == kSignalBlockId)
        need(validate(*reinterpret_cast<const SignalBlock*>(record.data()), true));
    }

    // True when an output capacity must reserve this member: unconditional
    // members only. Pulse optional groups depend on scalar presence bits,
    // which an output capacity does not supply.
    bool producer_output_required(ContractId id, std::size_t offset) noexcept {
      if (id == kSignalBlockId) return true;
      if (id == kComplexRasterBlockId) {
        const std::size_t relative = offset;
        return relative == offsetof(ComplexRasterBlock, data) ||
               relative == offsetof(ComplexRasterBlock, axis_x) + offsetof(RasterAxis, values) ||
               relative == offsetof(ComplexRasterBlock, axis_y) + offsetof(RasterAxis, values) ||
               relative == offsetof(ComplexRasterBlock, source_window_index) ||
               relative == offsetof(ComplexRasterBlock, source_transmission_id) ||
               relative == offsetof(ComplexRasterBlock, source_time_s);
      }

      const std::size_t tx = offsetof(PulseBlock, tx);
      const std::size_t windows = offsetof(PulseBlock, windows);
      const std::size_t device = offsetof(PulseBlock, device);
      if ((offset >= tx + offsetof(TransmitSlice, TxPosReported) &&
           offset <= tx + offsetof(TransmitSlice, TxAttReported)) ||
          (offset >= offsetof(PulseBlock, windows_reported) &&
           offset < offsetof(PulseBlock, windows_reported) + sizeof(WindowsReported)) ||
          (offset >= offsetof(PulseBlock, sar) &&
           offset < offsetof(PulseBlock, sar) + sizeof(WindowSar)))
        return false;
      const std::initializer_list<std::size_t> optional_members = {
          windows + offsetof(Windows, AmpSF),
          windows + offsetof(Windows, BlankBegin),
          windows + offsetof(Windows, BlankEnd),
          device + offsetof(PulseBlockDevice, srp),
          device + offsetof(PulseBlockDevice, blank_begin),
          device + offsetof(PulseBlockDevice, blank_end),
          device + offsetof(PulseBlockDevice, rx_phase_center)};
      return std::ranges::none_of(optional_members,
                                  [&](std::size_t optional) { return offset == optional; });
    }

    void validate_producer_output(const OutputFixture& output, const StageInfo& /*info*/) {
      for (const std::size_t member : producer_tensor_members(output.contract)) {
        bool found = false;
        for (std::size_t tensor_index = 0; tensor_index < output.tensor_count; ++tensor_index) {
          if (output.tensor_view_offsets[tensor_index] == member) {
            require(output.tensors[tensor_index].device ==
                        producer_member_device(output.contract, member, false),
                    "one-producer output tensor location differs from its public member");
            found = true;
          }
        }
        require(found || !producer_output_required(output.contract, member),
                "one-producer output omits an unconditional public TensorView member");
      }
    }
  }  // namespace

  void validate_one_producer(Registry& registry,
                             const RegisteredType& type,
                             const CaseDefinition& definition,
                             const RunOptions& options) {
    const OneProducerStageSetupV1& record = one_producer_record(definition);
    const ExplicitStageTypes types = validate_explicit_setup(registry, type, definition, options);
    require(definition.variant_count == 1 && (definition.variants != nullptr) &&
                type.stage->info.input_count == 3 && type.stage->info.output_count == 0 &&
                (type.stage->info.inputs != nullptr) &&
                ((type.stage->info.capabilities & kGraphCapturable) == 0u) &&
                record.producer_stage_index < types.stages.size(),
            "one-producer needs one three-input zero-output stage and a valid helper index");

    // The helper stage writes the record; it must share its model with the subject.
    const StageInfo& helper = types.stages[record.producer_stage_index].stage->info;
    const SetupStageV1& bindings = record.setup.stages[record.producer_stage_index];
    require(helper.input_count == 2 && helper.output_count == 1 && (helper.inputs != nullptr) &&
                (helper.outputs != nullptr) && helper.model_count == 1 &&
                bindings.binding_count == 1,
            "one-producer helper must declare two inputs, one output and one model slot");
    bool shared = false;
    for (std::size_t i = 0; i < record.setup.subject_binding_count; ++i)
      shared |= record.setup.subject_bindings[i].model_index == bindings.bindings[0].model_index;
    require(shared, "producer model index is not also bound by the actual subject");

    const CaseVariant& variant = definition.variants[0];
    require(variant.input_count == 3 && variant.output_count == 0 &&
                (variant.expected_count == 0u) && !variant.override_workspace &&
                (variant.expected_owner_on_error == nullptr) &&
                variant.expected_prepare == StatusCode::ok &&
                variant.expected_execute == StatusCode::ok &&
                variant.expected_wait_ready == StatusCode::ok &&
                variant.expected_record_use == StatusCode::ok &&
                variant.expected_finish == StatusCode::ok,
            "one-producer subject requires a single success-intent zero-output invocation");
    require(record.input_count == 2 && record.output_count == 1 && (record.inputs != nullptr) &&
                (record.outputs != nullptr) && (record.expected != nullptr) &&
                record.expected_count > 0 && options.maximum_tensors <= SIZE_MAX / 4 &&
                record.expected_count <= options.maximum_tensors * 4,
            "one-producer fixture arrays or reference capacity differ");

    // Validate the helper's fixtures as a variant of their own.
    CaseVariant producer = variant;
    producer.inputs = record.inputs;
    producer.input_count = record.input_count;
    producer.outputs = record.outputs;
    producer.output_count = record.output_count;
    producer.expected = record.expected;
    producer.expected_count = record.expected_count;
    validate_variant(producer, options);
    validate_variant(variant, options);

    const CaseVariant* fixture_variants[]{&producer, &variant};
    for (const CaseVariant* current : fixture_variants) {
      const StageInfo& ports = current == &producer ? helper : type.stage->info;
      for (std::size_t port = 0; port < current->input_count; ++port) {
        const InputFixture& input = current->inputs[port];
        require(input.contract == ports.inputs[port].contract &&
                    input.view_bytes == producer_record_bytes(input.contract),
                "one-producer input contract or complete record size differs");
        for (std::size_t tensor_index = 0; tensor_index < input.tensor_count; ++tensor_index) {
          require(producer_tensor_member(input.contract, input.tensors[tensor_index].view_offset),
                  "one-producer input offset is not an aligned public TensorView member");
          require(checked_tensor_bytes(input.tensors[tensor_index].spec) ==
                      input.tensors[tensor_index].value_bytes,
                  "one-producer input bytes differ from dense shape");
          for (std::size_t earlier = 0; earlier < tensor_index; ++earlier)
            require(producer_offsets_disjoint(input.tensors[earlier].view_offset,
                                              input.tensors[tensor_index].view_offset),
                    "one-producer input TensorView members overlap");
        }
        validate_producer_input(input, current == &variant, options);
      }
    }

    const OutputFixture& output = record.outputs[0];
    require(output.contract == helper.outputs[0].contract && output.tensor_count > 0 &&
                output.view_bytes == producer_record_bytes(output.contract),
            "one-producer output contract or complete record size differs");
    for (std::size_t tensor_index = 0; tensor_index < output.tensor_count; ++tensor_index) {
      require(producer_tensor_member(output.contract, output.tensor_view_offsets[tensor_index]),
              "one-producer output offset is not an aligned public TensorView member");
      const std::size_t bytes = checked_tensor_bytes(output.tensors[tensor_index]);
      bool covered = false;
      for (std::size_t expected_index = 0; expected_index < record.expected_count;
           ++expected_index) {
        const ExpectedTensor& expected = record.expected[expected_index];
        if (expected.port == 0 && expected.tensor == tensor_index) {
          require(expected.value_bytes == bytes,
                  "one-producer reference bytes differ from actual output capacity");
          covered = true;
        }
      }
      require(covered, "one-producer output tensor lacks a complete independent reference");
      for (std::size_t earlier = 0; earlier < tensor_index; ++earlier)
        require(producer_offsets_disjoint(output.tensor_view_offsets[earlier],
                                          output.tensor_view_offsets[tensor_index]),
                "one-producer output TensorView members overlap");
    }
    validate_producer_output(output, helper);

    require(
        definition.reference_area == CheckId::resources && (definition.applicability != nullptr) &&
            definition.applicability[static_cast<std::size_t>(CheckId::resources)].applicable &&
            !definition.applicability[static_cast<std::size_t>(CheckId::repeatability)]
                 .applicable &&
            text_ok(definition.applicability[static_cast<std::size_t>(CheckId::repeatability)]
                        .reason) &&
            !definition.applicability[static_cast<std::size_t>(CheckId::chunk_invariance)]
                 .applicable &&
            text_ok(definition.applicability[static_cast<std::size_t>(CheckId::chunk_invariance)]
                        .reason),
        "one-producer no-output protocol needs resources and explicit tensor-scope reasons");
  }
}  // namespace curf::testing::detail
