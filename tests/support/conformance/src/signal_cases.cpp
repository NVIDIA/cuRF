// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Validates authored signal fixtures and their declared sources.
 *
 * A case that selects kSignalEvidence must supply a fixed, complete map of
 * Pulse and signal source tensors with known types and shapes, and
 * name which expected tensors play each IQ and metadata role. These checks
 * run before any subject is created.
 */
#include "harness.hpp"

namespace curf::testing::detail {
  const TensorFixture* signal_fixture_field(const InputFixture& fixture, std::size_t offset) {
    const TensorFixture* result = nullptr;
    for (std::size_t i = 0; i < fixture.tensor_count; ++i)
      if (fixture.tensors[i].view_offset == offset) {
        require(result == nullptr, "duplicate signal source field offset");
        result = &fixture.tensors[i];
      }
    return result;
  }

  // The authored view at offset, with a backed field's data pointing at its
  // host values and its device id normalized.
  TensorView signal_fixture_view(const InputFixture& fixture, std::size_t offset) {
    require((fixture.view != nullptr) && offset <= fixture.view_bytes &&
                sizeof(TensorView) <= fixture.view_bytes - offset,
            "signal source view offset differs");
    TensorView view{};
    std::memcpy(&view, static_cast<const std::byte*>(fixture.view) + offset, sizeof(view));
    if (const TensorFixture* field = signal_fixture_field(fixture, offset)) {
      view = {};
      view.data = const_cast<void*>(field->values);
      view.dtype = field->spec.dtype;
      view.device = field->spec.device;
      view.device_id = view.device == Device::cuda ? 0 : -1;
      view.rank = field->spec.rank;
      std::copy(std::begin(field->spec.shape), std::end(field->spec.shape), view.shape);
    }
    return view;
  }

  namespace {
    void signal_field_shape(const InputFixture& fixture,
                            std::size_t offset,
                            DType dtype,
                            Device device,
                            std::initializer_list<std::int64_t> shape,
                            bool typed_empty = false) {
      const TensorView view = signal_fixture_view(fixture, offset);
      require(view.dtype == dtype && view.device == device &&
                  view.device_id == (device == Device::cuda ? 0 : -1) && (view.reserved == 0u) &&
                  view.rank == shape.size() && std::equal(shape.begin(), shape.end(), view.shape),
              "signal fixed source type or shape differs");
      for (std::size_t i = shape.size(); i < kMaxTensorRank; ++i)
        require(view.shape[i] == 0, "signal source has nonzero unused dimensions");
      if (typed_empty)
        require((view.data == nullptr) && (signal_fixture_field(fixture, offset) == nullptr),
                "typed empty source has backing");
      else
        require((signal_fixture_field(fixture, offset) != nullptr) && (view.data != nullptr),
                "signal source map has a missing field");
    }

    void signal_absent_field(const InputFixture& fixture, std::size_t offset) {
      const TensorView view = signal_fixture_view(fixture, offset);
      require((signal_fixture_field(fixture, offset) == nullptr) && (view.data == nullptr) &&
                  view.dtype == DType::f32 && view.device == Device::host &&
                  (view.device_id == 0) && (view.rank == 0u) && (view.reserved == 0u) &&
                  std::all_of(std::begin(view.shape),
                              std::end(view.shape),
                              [](auto extent) { return extent == 0; }),
              "signal optional source is not canonical absent");
    }

    // Field numbers below index kSignalPulseOffsets.
    void validate_signal_sources(const CaseVariant& variant, const SignalVariantEvidenceV1& entry) {
      const bool fd_stepped = entry.domain == Domain::fd_stepped;
      require(fd_stepped || entry.domain == Domain::fast_time,
              "signal evidence supports only FAST or FD");
      require(entry.mode <= SignalEvidenceMode::receive_stage &&
                  entry.alias <= SignalAliasPolicy::post_apply_signal,
              "signal evidence mode differs");
      const bool receive_stage = entry.mode == SignalEvidenceMode::receive_stage;
      require(entry.alias == SignalAliasPolicy::const_inputs ||
                  entry.mode == SignalEvidenceMode::effect,
              "signal alias does not match the public interface");
      require(variant.input_count == 2 + (receive_stage ? 0 : 1) && variant.output_count == 1 &&
                  (variant.inputs != nullptr) && variant.expected_prepare == StatusCode::ok &&
                  variant.expected_execute == StatusCode::ok &&
                  variant.expected_finish == StatusCode::ok &&
                  variant.expected_wait_ready == StatusCode::ok &&
                  variant.expected_record_use == StatusCode::ok &&
                  (variant.expected_owner_on_error == nullptr),
              "signal evidence needs complete successful ordinary fixtures");

      const InputFixture& fixture = variant.inputs[0];
      require(fixture.contract == kPulseBlockId && fixture.view_bytes == sizeof(PulseBlock) &&
                  fixture.tensor_count == (fd_stepped ? 53u : 45u),
              "signal Pulse source map is incomplete");
      PulseBlock pulse{};
      std::memcpy(&pulse, fixture.view, sizeof(pulse));
      const std::int32_t tx_count = pulse.header.tx_count;
      const std::int32_t window_count = pulse.header.window_count;
      require((tx_count == 2 || tx_count == 4) && window_count == tx_count &&
                  pulse.tx.count == tx_count && pulse.header.contract == kPulseBlockId &&
                  pulse.header.presence ==
                      (fd_stepped ? static_cast<std::uint32_t>(kHasSarGroup) : 0u) &&
                  pulse.header.epoch.gps_ns == variant.header.epoch.gps_ns &&
                  pulse.header.run_id == variant.header.run_id &&
                  pulse.header.scenario_id == variant.header.scenario_id &&
                  pulse.header.block_index == variant.header.block_index &&
                  pulse.header.receiver_id == variant.header.receiver_id &&
                  pulse.header.window_begin == variant.header.window_begin &&
                  window_count == variant.header.window_count &&
                  tx_count == variant.header.tx_count,
              "signal Pulse identity or bounded count differs");

      // Pulse fields: host transmit (0-16), host windows and SAR (17-39),
      // channel profiles (40-41), then the device mirror (42-65).
      const Device pinned = Device::host_pinned;
      const Device gpu = Device::cuda;
      const auto field = [&](std::size_t i,
                             DType dtype,
                             Device device,
                             std::initializer_list<std::int64_t> shape) {
        signal_field_shape(fixture, kSignalPulseOffsets[i], dtype, device, shape);
      };
      field(0, DType::i64, pinned, {tx_count});
      field(1, DType::u32, pinned, {tx_count});
      field(2, DType::u8, pinned, {tx_count});
      field(3, DType::f64, pinned, {tx_count});
      field(4, DType::f64, pinned, {tx_count, 3});
      field(5, DType::f64, pinned, {tx_count, 3});
      field(6, DType::f64, pinned, {tx_count, 4});
      for (std::size_t i = 7; i <= 11; ++i) field(i, DType::u32, pinned, {tx_count});
      field(12, DType::f64, pinned, {tx_count});
      field(13, DType::f32, pinned, {tx_count});
      for (std::size_t i = 14; i <= 16; ++i) signal_absent_field(fixture, kSignalPulseOffsets[i]);
      field(17, DType::i64, pinned, {window_count});
      field(18, DType::f64, pinned, {window_count});
      field(19, DType::f64, pinned, {window_count, 3});
      field(20, DType::f64, pinned, {window_count, 3});
      field(21, DType::f64, pinned, {window_count, 4});
      field(22, DType::f64, pinned, {window_count});
      field(23, DType::f64, pinned, {window_count});
      field(24, DType::u32, pinned, {window_count});
      field(25, DType::u32, pinned, {window_count});
      // FD collections also carry the SAR group (SRPPos through TDTropoSRP).
      for (std::size_t i = 26; i < 40; ++i) {
        if (fd_stepped && i >= 32 && i <= 38) {
          if (i == 32)
            field(i, DType::f64, pinned, {window_count, 3});
          else
            field(i, DType::f64, pinned, {window_count});
        } else
          signal_absent_field(fixture, kSignalPulseOffsets[i]);
      }
      field(40, DType::u8, pinned, {1, sizeof(ChannelInfo)});
      field(41, DType::u8, pinned, {1, sizeof(PolChannelInfo)});
      field(42, DType::f64, gpu, {3});
      field(43, DType::i64, gpu, {tx_count});
      field(44, DType::f64, gpu, {tx_count});
      field(45, DType::f64, gpu, {tx_count, 3});
      field(46, DType::f32, gpu, {tx_count, 3});
      field(47, DType::f32, gpu, {tx_count, 4});
      field(48, DType::f64, gpu, {tx_count});
      for (std::size_t i = 49; i <= 52; ++i) field(i, DType::u32, gpu, {tx_count});
      field(53, DType::f32, gpu, {tx_count});
      field(54, DType::i32, gpu, {window_count});
      field(55, DType::f64, gpu, {window_count});
      field(56, DType::f64, gpu, {window_count, 3});
      field(57, DType::f32, gpu, {window_count, 3});
      field(58, DType::f32, gpu, {window_count, 4});
      field(59, DType::u32, gpu, {window_count});
      field(60, DType::f64, gpu, {window_count});
      field(61, DType::f64, gpu, {window_count});
      if (fd_stepped)
        field(62, DType::f64, gpu, {window_count, 3});
      else
        signal_absent_field(fixture, kSignalPulseOffsets[62]);
      for (std::size_t i = 63; i < 66; ++i) signal_absent_field(fixture, kSignalPulseOffsets[i]);

      {
        const InputFixture& source = variant.inputs[1];
        require(source.contract == kSignalBlockId && source.view_bytes == sizeof(SignalBlock) &&
                    source.tensor_count == 1,
                "signal input source map differs");
        SignalBlock signal{};
        std::memcpy(&signal, source.view, sizeof(signal));
        require(
            signal.header.contract == kSignalBlockId && signal.header.domain == entry.domain &&
                signal.header.n_ch == 1 && signal.header.n_win == window_count &&
                signal.header.n_samp == (fd_stepped ? 5 : 32) &&
                signal.header.block_index == static_cast<std::uint64_t>(pulse.header.block_index) &&
                signal.header.receiver_id == pulse.header.receiver_id,
            "signal input scalar roles differ");
        signal_field_shape(source,
                           offsetof(SignalBlock, data),
                           DType::c64,
                           gpu,
                           {1, window_count, fd_stepped ? 5 : 32});
      }

      // The last direct input is only the unchanged callback adapter, never a source oracle.
      if (!receive_stage) {
        const InputFixture& adapter = variant.inputs[variant.input_count - 1];
        require((adapter.tensor_count == 0u) && adapter.contract != kPulseBlockId &&
                    adapter.contract != kCarrierBatchId && adapter.contract != kSignalBlockId,
                "signal adapter input cannot hide public source fields");
      }
    }
  }  // namespace

  bool signal_roles_complete(const CaseVariant& variant, const SignalVariantEvidenceV1& entry) {
    // Complete means every output tensor has a full-size reference and every
    // required role is named; a malformed role table throws instead.
    bool complete = entry.iq_expected_count != 0;
    for (std::size_t port = 0; port < variant.output_count; ++port)
      for (std::size_t tensor = 0; tensor < variant.outputs[port].tensor_count; ++tensor) {
        const TensorSpec& spec = variant.outputs[port].tensors[tensor];
        TensorLayout layout{};
        need(dense_layout(spec.dtype, {spec.shape, spec.rank}, layout));
        bool covered = false;
        for (std::size_t i = 0; i < variant.expected_count; ++i) {
          const ExpectedTensor& expected = variant.expected[i];
          covered |= expected.port == port && expected.tensor == tensor &&
                     (expected.values != nullptr) && expected.value_bytes == layout.bytes;
        }
        complete &= (layout.bytes != 0u) && covered;
      }

    const auto role = [&](std::size_t index, std::size_t tensor) {
      if (index == kNoSignalEvidenceIndex) {
        complete = false;
        return;
      }
      require(index < variant.expected_count && variant.expected[index].port == 0 &&
                  variant.expected[index].tensor == tensor,
              "signal named reference role differs");
    };
    require(entry.iq_expected_count <= 2 &&
                ((entry.iq_expected_count == 0u) || (entry.iq_expected != nullptr)) &&
                ((entry.iq_expected == nullptr) ||
                 reinterpret_cast<std::uintptr_t>(entry.iq_expected) % alignof(std::size_t) == 0),
            "signal IQ reference index array differs");
    std::size_t actual_iq = 0;
    for (std::size_t i = 0; i < variant.expected_count; ++i)
      if (variant.expected[i].port == 0 && variant.expected[i].tensor == 0) {
        ++actual_iq;
        bool named = false;
        for (std::size_t j = 0; j < entry.iq_expected_count; ++j)
          named |= entry.iq_expected[j] == i;
        if (!named) complete = false;
      }
    for (std::size_t i = 0; i < entry.iq_expected_count; ++i) {
      role(entry.iq_expected[i], 0);
      for (std::size_t j = 0; j < i; ++j)
        require(entry.iq_expected[j] != entry.iq_expected[i], "duplicate signal IQ role");
    }
    complete &= actual_iq == entry.iq_expected_count;

    const OutputFixture& output = variant.outputs[0];
    require((output.tensor_count != 0u) && output.tensors[0].dtype == DType::c64 &&
                output.tensors[0].rank == 3 && output.tensors[0].shape[0] == 1 &&
                output.tensors[0].shape[1] == variant.header.window_count &&
                output.tensors[0].shape[2] == (entry.domain == Domain::fd_stepped ? 5 : 32),
            "signal evidence IQ output capacity differs");
    if (entry.mode == SignalEvidenceMode::receive_stage) {
      require(output.contract == kSignalBlockId && output.view_bytes == sizeof(SignalBlock) &&
                  output.tensor_count == 1 &&
                  output.tensor_view_offsets[0] == offsetof(SignalBlock, data) &&
                  entry.header_expected == kNoSignalEvidenceIndex &&
                  entry.axis0_expected == kNoSignalEvidenceIndex &&
                  entry.axis_step_expected == kNoSignalEvidenceIndex &&
                  entry.noise_expected == kNoSignalEvidenceIndex &&
                  entry.capability_expected == kNoSignalEvidenceIndex &&
                  std::isfinite(entry.receive_noise_power) && entry.receive_noise_power >= 0 &&
                  std::isfinite(entry.receive_noise_absolute) && entry.receive_noise_absolute >= 0,
              "signal receive publication or noise expectation differs");
    } else {
      // Direct model outputs: IQ, header, axis0, axis step, noise, capability.
      require(output.tensor_count == 6, "direct signal output map differs");
      role(entry.header_expected, 1);
      role(entry.axis0_expected, 2);
      role(entry.axis_step_expected, 3);
      role(entry.noise_expected, 4);
      role(entry.capability_expected, 5);
      const std::array<std::size_t, 5> indexes{entry.header_expected,
                                               entry.axis0_expected,
                                               entry.axis_step_expected,
                                               entry.noise_expected,
                                               entry.capability_expected};
      for (std::size_t i = 0; i < indexes.size(); ++i)
        if (indexes[i] != kNoSignalEvidenceIndex)
          for (std::size_t j = 0; j < i; ++j)
            require(indexes[i] != indexes[j], "duplicate signal metadata role");
      require(output.tensors[1].dtype == DType::i64 && output.tensors[1].rank == 1 &&
                  output.tensors[1].shape[0] == 13 && output.tensors[2].dtype == DType::f64 &&
                  output.tensors[2].rank == 1 && output.tensors[2].shape[0] == 1 &&
                  output.tensors[3].dtype == DType::f64 && output.tensors[3].rank == 1 &&
                  output.tensors[3].shape[0] == 1 && output.tensors[4].dtype == DType::f64 &&
                  output.tensors[4].rank == 1 && output.tensors[4].shape[0] == 1 &&
                  output.tensors[5].dtype == DType::u32 && output.tensors[5].rank == 1 &&
                  output.tensors[5].shape[0] == 1,
              "direct signal metadata role type differs");
    }
    return complete;
  }

  namespace {
    void validate_signal_peers(const CaseDefinition& /*definition*/);
  }  // namespace

  void validate_signal_case(const RegisteredType& type, const CaseDefinition& definition) {
    const SignalEvidenceV1& record = signal_record(definition);
    require(((definition.checks & kPreparedRunContext) != 0u) &&
                ((definition.checks & (kOrderedChunkReplay | kExplicitStageModelSetup |
                                       kOneProducerStageSetup | kModelGraphCapturable)) == 0u) &&
                (definition.observe_owner == nullptr),
            "signal evidence conflicts with setup or callbacks");
    for (const CheckId area : {CheckId::domain, CheckId::single_source, CheckId::time_identity})
      require((definition.applicability == nullptr) ||
                  definition.applicability[static_cast<std::size_t>(area)].applicable,
              "signal evidence duties cannot be declared inapplicable");

    std::size_t peers = 0;
    for (std::size_t i = 0; i < record.variant_count; ++i) {
      const SignalVariantEvidenceV1& entry = record.variants[i];
      const CaseVariant& variant = definition.variants[i];
      const bool receive_stage = entry.mode == SignalEvidenceMode::receive_stage;
      require(receive_stage
                  ? type.kind == RegisteredKind::stage && type.stage && !definition.invoke_model
                  : type.kind == RegisteredKind::model && type.model && definition.invoke_model &&
                        record.callback_state &&
                        same_text(type.model->info.interface_id, "IReceiverEffect"),
              "signal evidence interface differs");
      if (receive_stage)
        require(type.stage->info.input_count == 2 && type.stage->info.output_count == 1 &&
                    (type.stage->info.inputs != nullptr) && (type.stage->info.outputs != nullptr) &&
                    type.stage->info.inputs[0].contract == kPulseBlockId &&
                    type.stage->info.inputs[1].contract == kSignalBlockId &&
                    type.stage->info.outputs[0].contract == kSignalBlockId,
                "signal receive stage public ports differ");
      require(entry.epoch_peer == kNoSignalEvidenceIndex ||
                  (entry.epoch_peer < i &&
                   record.variants[entry.epoch_peer].epoch_peer == kNoSignalEvidenceIndex),
              "signal epoch peer is not a prior ordinary variant");
      if (entry.epoch_peer != kNoSignalEvidenceIndex) ++peers;
      validate_signal_sources(variant, entry);
      signal_roles_complete(variant, entry);
    }
    require(peers <= 1, "signal case declares more than one bounded epoch experiment");
    validate_signal_peers(definition);
  }

  SignalRead immutable_signal_field(const CaseVariant& variant,
                                    std::size_t port,
                                    std::size_t offset) {
    const InputFixture& input = variant.inputs[port];
    const TensorFixture* field = signal_fixture_field(input, offset);
    return {signal_fixture_view(input, offset),
            field ? field->values : nullptr,
            field ? field->value_bytes : 0};
  }

  namespace {
    // Epoch peers differ only in time: their canonical source maps must match
    // once the epoch and every transmit/receive time field are zeroed.
    void validate_signal_peers(const CaseDefinition& definition) {
      const SignalEvidenceV1& record = signal_record(definition);
      for (std::size_t i = 0; i < record.variant_count; ++i) {
        const std::size_t peer = record.variants[i].epoch_peer;
        if (peer == kNoSignalEvidenceIndex) continue;
        const SignalVariantEvidenceV1& earlier = record.variants[peer];
        const SignalVariantEvidenceV1& later = record.variants[i];
        require(earlier.mode == later.mode && earlier.domain == later.domain &&
                    earlier.alias == later.alias,
                "signal peer operation or source roles differ");

        // Full successful post-call maps establish these immutable relationships
        // for the observed inputs. No freed actual map is compared later.
        std::array<std::byte, 8192> first{}, second{};
        const auto normalized = [&](std::size_t index, std::byte* target) {
          const CaseVariant& variant = definition.variants[index];
          const SignalVariantEvidenceV1& entry = record.variants[index];
          PulseBlock pulse{};
          std::memcpy(&pulse, variant.inputs[0].view, sizeof(pulse));
          pulse.header.epoch.gps_ns = 0;
          std::array<std::byte, 128> zero{};
          SignalPack pack{target};
          std::size_t alias_begin = 0, alias_bytes = 0;
          pack_signal_sources(
              variant,
              entry,
              pack,
              [&](std::size_t port) -> const void* {
                return port ? variant.inputs[port].view : &pulse;
              },
              [&](std::size_t port, std::size_t offset) {
                SignalRead read = immutable_signal_field(variant, port, offset);
                // Pulse fields 3, 18, 44 and 55 hold transmit and receive times.
                if (!port &&
                    (offset == kSignalPulseOffsets[3] || offset == kSignalPulseOffsets[18] ||
                     offset == kSignalPulseOffsets[44] || offset == kSignalPulseOffsets[55])) {
                  require(read.bytes <= zero.size(), "signal normalized time bound differs");
                  read.data = zero.data();
                }
                return read;
              },
              alias_begin,
              alias_bytes);
          return pack.size;
        };
        const std::size_t first_size = normalized(peer, first.data());
        const std::size_t second_size = normalized(i, second.data());
        require(first_size == second_size &&
                    (std::memcmp(first.data(), second.data(), first_size) == 0),
                "signal peer immutable geometry, source IDs or non-time metadata differ");
      }
    }
  }  // namespace
}  // namespace curf::testing::detail
