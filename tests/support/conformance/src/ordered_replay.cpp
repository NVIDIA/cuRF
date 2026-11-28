// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Validates ordered (chunked) cases and replays them through a stateful stage.
 *
 * Variant 0 is a whole collection; the remaining variants split the same
 * collection into consecutive blocks for a second prepared copy of the
 * stage. Validation proves each split is an exact slice of the original
 * fixture. The replay feeds each block through a fixture input stage, grades
 * every prefix against its own references and finally compares whole and split.
 */
#include "harness.hpp"

namespace curf::testing::detail {
  namespace {
    bool same_block_header(const BlockHeader& first, const BlockHeader& second) noexcept {
      return first.contract == second.contract && first.run_id == second.run_id &&
             first.scenario_id == second.scenario_id && first.receiver_id == second.receiver_id &&
             first.presence == second.presence && first.block_index == second.block_index &&
             first.window_begin == second.window_begin &&
             first.window_count == second.window_count && first.tx_count == second.tx_count &&
             first.reserved0 == second.reserved0 && first.epoch.gps_ns == second.epoch.gps_ns &&
             first.scene_version == second.scene_version &&
             first.provenance_hash == second.provenance_hash &&
             scalar_array_equal(first.reserved, second.reserved);
    }

    // The rank-1 input field at `offset`, which must have `count` elements.
    const TensorFixture& ordered_input_field(const InputFixture& input,
                                             std::size_t offset,
                                             DType dtype,
                                             std::int64_t count) {
      for (std::size_t i = 0; i < input.tensor_count; ++i) {
        const TensorFixture& tensor = input.tensors[i];
        if (tensor.view_offset != offset) continue;
        require(
            tensor.spec.dtype == dtype && tensor.spec.rank == 1 && tensor.spec.shape[0] == count,
            "ordered source field has wrong shape or dtype");
        return tensor;
      }
      throw Problem{invalid("ordered input omits a required identity field")};
    }

    // Unaligned read of element `index` from fixture bytes.
    template <class T>
    T fixture_element(const void* values, std::size_t index) noexcept {
      T value;
      std::memcpy(&value, static_cast<const std::byte*>(values) + index * sizeof(T), sizeof(T));
      return value;
    }

    // The baseline's independent reference for output tensor `index`.
    const ExpectedTensor& ordered_tensor_reference(const CaseVariant& whole, std::size_t index) {
      for (std::size_t i = 0; i < whole.expected_count; ++i)
        if (whole.expected[i].port == 0 && whole.expected[i].tensor == index)
          return whole.expected[i];
      throw Problem{invalid("ordered baseline omits independent source identity tensors")};
    }

    // An SAR Pulse input must carry exactly the 53 point fields with fixed
    // offsets, devices, dtypes and shapes.
    void validate_ordered_sar_fields(const InputFixture& input, std::int32_t count) {
      struct Field {
        std::size_t offset;
        TensorSpec spec;
      };
      std::array<Field, 53> fields{};
      std::size_t used = 0;
      const auto add = [&](std::size_t offset,
                           DType dtype,
                           Device device,
                           std::int64_t rows,
                           std::int64_t width = 0) {
        require(used < fields.size(), "ordered SAR field table capacity exceeded");
        fields[used++] = {offset,
                          {dtype, device, static_cast<std::uint8_t>(width ? 2 : 1), {rows, width}}};
      };

      const Device pinned = Device::host_pinned;
      const Device cuda = Device::cuda;
      const std::size_t tx = offsetof(PulseBlock, tx);
      const std::size_t windows = offsetof(PulseBlock, windows);
      const std::size_t device = offsetof(PulseBlock, device);
      const std::size_t sar = offsetof(PulseBlock, sar);
      add(tx + offsetof(TransmitSlice, transmission_id), DType::i64, pinned, count);
      add(tx + offsetof(TransmitSlice, transmitter_id), DType::u32, pinned, count);
      add(tx + offsetof(TransmitSlice, kind), DType::u8, pinned, count);
      add(tx + offsetof(TransmitSlice, TxTime), DType::f64, pinned, count);
      for (std::size_t offset : {offsetof(TransmitSlice, TxPos), offsetof(TransmitSlice, TxVel)})
        add(tx + offset, DType::f64, pinned, count, 3);
      add(tx + offsetof(TransmitSlice, TxAtt), DType::f64, pinned, count, 4);
      for (std::size_t offset : {offsetof(TransmitSlice, tx_config_id),
                                 offsetof(TransmitSlice, waveform_id),
                                 offsetof(TransmitSlice, beam_cmd_id),
                                 offsetof(TransmitSlice, tx_pattern_id),
                                 offsetof(TransmitSlice, tx_phase_ref_id)})
        add(tx + offset, DType::u32, pinned, count);
      add(tx + offsetof(TransmitSlice, carrier_hz), DType::f64, pinned, count);
      add(tx + offsetof(TransmitSlice, peak_power_w), DType::f32, pinned, count);
      add(windows + offsetof(Windows, NominalTx), DType::i64, pinned, count);
      add(windows + offsetof(Windows, RcvTime), DType::f64, pinned, count);
      for (std::size_t offset : {offsetof(Windows, RcvPos), offsetof(Windows, RcvVel)})
        add(windows + offset, DType::f64, pinned, count, 3);
      add(windows + offsetof(Windows, RcvAtt), DType::f64, pinned, count, 4);
      for (std::size_t offset : {offsetof(Windows, SC0), offsetof(Windows, SCSS)})
        add(windows + offset, DType::f64, pinned, count);
      for (std::size_t offset : {offsetof(Windows, RxBeamId), offsetof(Windows, RxPhaseRefId)})
        add(windows + offset, DType::u32, pinned, count);
      add(offsetof(PulseBlock, channels), DType::u8, pinned, 1, sizeof(ChannelInfo));
      add(offsetof(PulseBlock, pol_channels), DType::u8, pinned, 1, sizeof(PolChannelInfo));
      add(device + offsetof(PulseBlockDevice, anchor), DType::f64, cuda, 3);
      add(device + offsetof(PulseBlockDevice, transmission_id), DType::i64, cuda, count);
      add(device + offsetof(PulseBlockDevice, tx_time), DType::f64, cuda, count);
      add(device + offsetof(PulseBlockDevice, tx_pos), DType::f64, cuda, count, 3);
      add(device + offsetof(PulseBlockDevice, tx_vel), DType::f32, cuda, count, 3);
      add(device + offsetof(PulseBlockDevice, tx_att), DType::f32, cuda, count, 4);
      add(device + offsetof(PulseBlockDevice, carrier_hz), DType::f64, cuda, count);
      for (std::size_t offset : {offsetof(PulseBlockDevice, waveform_id),
                                 offsetof(PulseBlockDevice, beam_cmd_id),
                                 offsetof(PulseBlockDevice, tx_pattern_id),
                                 offsetof(PulseBlockDevice, tx_phase_ref_id)})
        add(device + offset, DType::u32, cuda, count);
      add(device + offsetof(PulseBlockDevice, peak_power_w), DType::f32, cuda, count);
      add(device + offsetof(PulseBlockDevice, nominal_tx), DType::i32, cuda, count);
      add(device + offsetof(PulseBlockDevice, rcv_time), DType::f64, cuda, count);
      add(device + offsetof(PulseBlockDevice, rcv_pos), DType::f64, cuda, count, 3);
      add(device + offsetof(PulseBlockDevice, rcv_vel), DType::f32, cuda, count, 3);
      add(device + offsetof(PulseBlockDevice, rcv_att), DType::f32, cuda, count, 4);
      add(device + offsetof(PulseBlockDevice, rx_phase_ref_id), DType::u32, cuda, count);
      for (std::size_t offset : {offsetof(PulseBlockDevice, sc0), offsetof(PulseBlockDevice, scss)})
        add(device + offset, DType::f64, cuda, count);
      add(sar + offsetof(WindowSar, SRPPos), DType::f64, pinned, count, 3);
      for (std::size_t offset : {offsetof(WindowSar, aFDOP),
                                 offsetof(WindowSar, aFRR1),
                                 offsetof(WindowSar, aFRR2),
                                 offsetof(WindowSar, TOA1),
                                 offsetof(WindowSar, TOA2),
                                 offsetof(WindowSar, TDTropoSRP)})
        add(sar + offset, DType::f64, pinned, count);
      add(device + offsetof(PulseBlockDevice, srp), DType::f64, cuda, count, 3);

      require(used == fields.size() && input.tensor_count == fields.size(),
              "ordered SAR input requires the complete physical FD53 point field map");
      for (const Field& field : fields) {
        const TensorFixture* found = nullptr;
        for (std::size_t i = 0; i < input.tensor_count; ++i)
          if (input.tensors[i].view_offset == field.offset) found = &input.tensors[i];
        require((found != nullptr) && same_spec(found->spec, field.spec),
                "ordered SAR input field offset, device, dtype or shape differs");
      }
    }

    // The host SRP rows must equal the original f64 rows and the device
    // cache must hold each row relative to the frame anchor as f64.
    void validate_ordered_srp(const InputFixture& input,
                              const CaseVariant& whole,
                              const ComplexRasterBlock& planned,
                              std::int64_t relative,
                              std::int32_t count) {
      const TensorFixture *host = nullptr, *cache = nullptr, *anchor = nullptr;
      for (std::size_t i = 0; i < input.tensor_count; ++i) {
        const TensorFixture& field = input.tensors[i];
        if (field.view_offset == offsetof(PulseBlock, sar) + offsetof(WindowSar, SRPPos))
          host = &field;
        if (field.view_offset == offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, srp))
          cache = &field;
        if (field.view_offset == offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, anchor))
          anchor = &field;
      }
      require((host != nullptr) && (cache != nullptr) && (anchor != nullptr),
              "ordered SAR input omits SRP or original anchor cache");

      const ExpectedTensor& reference = ordered_tensor_reference(whole, 6);
      for (std::size_t axis = 0; axis < 3; ++axis) {
        const double expected = planned.frame.reference_anchor[axis];
        const auto actual = fixture_element<double>(anchor->values, axis);
        require(std::isfinite(expected) && actual == expected,
                "ordered SAR anchor cache differs from the original f64 frame anchor");
      }
      for (std::int32_t window = 0; window < count; ++window)
        for (std::size_t axis = 0; axis < 3; ++axis) {
          const auto original =
              fixture_element<double>(reference.values, (relative + window) * 3 + axis);
          const auto supplied =
              fixture_element<double>(host->values, static_cast<std::size_t>(window) * 3 + axis);
          const double expected = original - planned.frame.reference_anchor[axis];
          const auto actual =
              fixture_element<double>(cache->values, static_cast<std::size_t>(window) * 3 + axis);
          require(std::isfinite(original) && std::isfinite(supplied) && supplied == original &&
                      std::isfinite(expected) && actual == expected,
                  "ordered SAR host/cache SRP differs from independent original f64 rows");
        }
    }
  }  // namespace

  void validate_ordered_case(Registry& registry, const CaseDefinition& definition) {
    RegisteredType type{};
    need(registry.find(definition.type_name, type));
    require(((definition.checks & kPreparedRunContext) != 0u) &&
                type.kind == RegisteredKind::stage && (type.stage != nullptr) &&
                ((type.stage->info.capabilities & kStatefulAcrossBlocks) != 0u) &&
                ((definition.checks & (kConcurrency | kModelGraphCapturable)) == 0u) &&
                definition.variant_count >= 2 &&
                definition.variant_count <=
                    std::numeric_limits<std::size_t>::max() / sizeof(ComplexRasterBlock),
            "ordered replay requires a prepared stateful stage and whole/split variants");
    const StageInfo& info = type.stage->info;
    require(info.input_count == 2 && info.output_count == 1 && (info.inputs != nullptr) &&
                (info.outputs != nullptr) && info.inputs[0].contract == kPulseBlockId &&
                info.inputs[1].contract == kSignalBlockId &&
                info.outputs[0].contract == kComplexRasterBlockId,
            "ordered replay needs the public Pulse1/Signal3 to ComplexRaster6 port map");
    const CaseVariant& whole = definition.variants[0];
    require(successful_variant(whole), "ordered baseline must succeed with independent tensors");
    const ComplexRasterBlock planned = expected_raster(whole);
    require(planned.kind == RasterKind::sar_image,
            "ordered replay does not support this raster kind");
    require(planned.source_signal.domain == Domain::fd_stepped &&
                planned.source_signal.unit == SampleUnit::sqrt_w &&
                planned.source_signal.dtype == DType::c64,
            "ordered SAR replay requires its physical FD_STEPPED source");
    require(planned.collection_windows == whole.header.window_count &&
                planned.collection_first_window == whole.header.window_begin &&
                planned.collection_windows > 0 && planned.complete == 1 &&
                planned.contributing_windows == planned.collection_windows,
            "ordered baseline does not cover its independently declared full collection");

    // A negative case ends with one failing call.
    const CaseVariant& tail = definition.variants[definition.variant_count - 1];
    const bool negative =
        tail.expected_execute != StatusCode::ok || tail.expected_finish != StatusCode::ok;
    std::int64_t next = whole.header.window_begin;
    std::int64_t contributed = 0;

    // Fixed output map at full collection capacity: nine tensors.
    const std::size_t output_offsets[] = {
        offsetof(ComplexRasterBlock, data),
        offsetof(ComplexRasterBlock, axis_x) + offsetof(RasterAxis, values),
        offsetof(ComplexRasterBlock, axis_y) + offsetof(RasterAxis, values),
        offsetof(ComplexRasterBlock, source_window_index),
        offsetof(ComplexRasterBlock, source_transmission_id),
        offsetof(ComplexRasterBlock, source_time_s),
        offsetof(ComplexRasterBlock, source_srp),
        offsetof(ComplexRasterBlock, window_x),
        offsetof(ComplexRasterBlock, window_y)};
    const Device pinned = Device::host_pinned;
    const TensorSpec output_specs[] = {{DType::c64, Device::cuda, 3, {1, planned.n_y, planned.n_x}},
                                       {DType::f64, pinned, 1, {planned.n_x}},
                                       {DType::f64, pinned, 1, {planned.n_y}},
                                       {DType::i64, pinned, 1, {planned.collection_windows}},
                                       {DType::i64, pinned, 1, {planned.collection_windows}},
                                       {DType::f64, pinned, 1, {planned.collection_windows}},
                                       {DType::f64, pinned, 2, {planned.collection_windows, 3}},
                                       {DType::f64, pinned, 1, {planned.source_signal.n_samp}},
                                       {DType::f64, pinned, 1, {planned.collection_windows}}};
    const std::size_t output_count = std::size(output_offsets);

    const ExpectedTensor& ids = ordered_tensor_reference(whole, 4);
    const ExpectedTensor& times = ordered_tensor_reference(whole, 5);
    for (std::size_t variant_index = 0; variant_index < definition.variant_count; ++variant_index) {
      const CaseVariant& current = definition.variants[variant_index];
      need(validate(current.header, kPulseBlockId));
      require(current.input_count == 2 && current.output_count == 1 &&
                  current.inputs[0].contract == kPulseBlockId &&
                  current.inputs[0].view_bytes == sizeof(PulseBlock) &&
                  current.inputs[1].contract == kSignalBlockId &&
                  current.inputs[1].view_bytes == sizeof(SignalBlock) &&
                  current.outputs[0].contract == kComplexRasterBlockId &&
                  current.outputs[0].view_bytes == sizeof(ComplexRasterBlock) &&
                  current.outputs[0].tensor_count == output_count && !current.override_workspace &&
                  (current.expected_owner_on_error == nullptr) &&
                  current.expected_prepare == StatusCode::ok &&
                  current.expected_wait_ready == StatusCode::ok &&
                  current.expected_record_use == StatusCode::ok,
              "ordered variant has unsupported ports, capacities or failure controls");
      require(current.header.run_id == whole.header.run_id &&
                  current.header.scenario_id == whole.header.scenario_id &&
                  current.header.receiver_id == whole.header.receiver_id &&
                  current.header.epoch.gps_ns == whole.header.epoch.gps_ns &&
                  current.header.scene_version == whole.header.scene_version &&
                  current.header.provenance_hash == whole.header.provenance_hash &&
                  current.rng.k0 == whole.rng.k0 && current.rng.k1 == whole.rng.k1 &&
                  current.limits.max_carriers == whole.limits.max_carriers &&
                  current.limits.max_paths == whole.limits.max_paths &&
                  current.limits.max_bytes == whole.limits.max_bytes &&
                  current.limits.max_bytes >= 0 && current.header.window_count > 0 &&
                  current.header.tx_count == current.header.window_count,
              "ordered variant changes physical identity, limits or TX/window pairing");

      PulseBlock pulse{};
      SignalBlock signal{};
      std::memcpy(&pulse, current.inputs[0].view, sizeof(pulse));
      std::memcpy(&signal, current.inputs[1].view, sizeof(signal));
      require(
          pulse.tx.count == current.header.tx_count &&
              same_block_header(pulse.header, current.header) &&
              signal.header.contract == kSignalBlockId &&
              signal.header.block_index == static_cast<std::uint64_t>(current.header.block_index) &&
              signal.header.receiver_id == current.header.receiver_id &&
              signal.header.n_win == current.header.window_count && signal.header.n_ch == 1 &&
              signal.header.n_samp == planned.source_signal.n_samp,
          "ordered input POD does not match its declared current block");
      for (std::size_t port = 0; port < current.input_count; ++port) {
        const InputFixture& input = current.inputs[port];
        std::size_t bytes = 0;
        for (std::size_t tensor_index = 0; tensor_index < input.tensor_count; ++tensor_index) {
          const TensorFixture& tensor = input.tensors[tensor_index];
          require(tensor.view_offset % alignof(TensorView) == 0 &&
                      tensor.value_bytes == checked_tensor_bytes(tensor.spec),
                  "ordered input tensor bytes or offset are invalid");
          bytes = checked_sum(bytes, tensor.value_bytes);
          for (std::size_t prior = 0; prior < tensor_index; ++prior)
            require(tensor.view_offset != input.tensors[prior].view_offset,
                    "ordered input repeats a TensorView field");
        }
        require(bytes <= static_cast<std::uint64_t>(current.limits.max_bytes),
                "ordered input bytes exceed declared work capacity");
      }

      // Validate a CPU export of the immutable fixture descriptors. These host
      // addresses are never published as CUDA inputs.
      for (std::size_t port = 0; port < current.input_count; ++port) {
        std::byte* record =
            port ? reinterpret_cast<std::byte*>(&signal) : reinterpret_cast<std::byte*>(&pulse);
        for (std::size_t tensor_index = 0; tensor_index < current.inputs[port].tensor_count;
             ++tensor_index) {
          const TensorFixture& tensor = current.inputs[port].tensors[tensor_index];
          TensorView hosted{const_cast<void*>(tensor.values),
                            tensor.spec.dtype,
                            Device::host_pinned,
                            tensor.spec.rank,
                            0,
                            -1,
                            {}};
          std::copy(std::begin(tensor.spec.shape),
                    std::end(tensor.spec.shape),
                    std::begin(hosted.shape));
          std::memcpy(record + tensor.view_offset, &hosted, sizeof(hosted));
        }
      }
      need(validate(pulse, ContractLocation::host_export));
      need(validate(signal, false));
      require(signal.header.domain == Domain::fd_stepped &&
                  signal.header.unit == SampleUnit::sqrt_w && signal.header.dtype == DType::c64 &&
                  signal.header.phase_sgn == -1,
              "ordered input must retain its physical FD_STEPPED c64 sqrt(W) convention");
      require(
          pulse.header.presence == kHasSarGroup && current.inputs[1].tensor_count == 1 &&
              current.inputs[1].tensors[0].view_offset == offsetof(SignalBlock, data) &&
              same_spec(current.inputs[1].tensors[0].spec,
                        {DType::c64,
                         Device::cuda,
                         3,
                         {1, current.header.window_count, planned.source_signal.n_samp}}) &&
              signal.header.axis0 == planned.source_signal.axis0 &&
              signal.header.axis_step == planned.source_signal.axis_step &&
              signal.header.window_order == planned.source_signal.window_order &&
              signal.header.noise_power == planned.source_signal.noise_power &&
              signal.header.cal_constant == planned.source_signal.cal_constant &&
              (signal.header.nesz_m2 == planned.source_signal.nesz_m2 ||
               (std::isnan(signal.header.nesz_m2) && std::isnan(planned.source_signal.nesz_m2))),
          "ordered SAR input changes presence, raw capacity or fixed FD source metadata");
      validate_ordered_sar_fields(current.inputs[0], current.header.window_count);
      for (const TensorView* unused : {&pulse.tx.TxPosReported,
                                       &pulse.tx.TxVelReported,
                                       &pulse.tx.TxAttReported,
                                       &pulse.windows_reported.RcvPos,
                                       &pulse.windows_reported.RcvVel,
                                       &pulse.windows_reported.RcvAtt,
                                       &pulse.windows.AmpSF,
                                       &pulse.windows.BlankBegin,
                                       &pulse.windows.BlankEnd,
                                       &pulse.sar.SIGNAL,
                                       &pulse.device.blank_begin,
                                       &pulse.device.blank_end,
                                       &pulse.device.rx_phase_center})
        require(canonical_absent(*unused),
                "ordered SAR point subset has an undeclared optional field");

      for (std::size_t tensor_index = 0; tensor_index < current.outputs[0].tensor_count;
           ++tensor_index) {
        checked_tensor_bytes(current.outputs[0].tensors[tensor_index]);
        require(
            current.outputs[0].tensor_view_offsets[tensor_index] == output_offsets[tensor_index] &&
                same_spec(current.outputs[0].tensors[tensor_index], output_specs[tensor_index]),
            "ordered output capacity changes across calls");
        if (current.expected_execute == StatusCode::ok) {
          bool referenced = false;
          for (std::size_t expected_index = 0; expected_index < current.expected_count;
               ++expected_index)
            referenced |= current.expected[expected_index].port == 0 &&
                          current.expected[expected_index].tensor == tensor_index;
          require(referenced, "ordered successful call omits an independent tensor expectation");
        }
      }

      // Source IDs and times must be the matching rows of the whole collection.
      const std::int64_t relative = current.header.window_begin - whole.header.window_begin;
      require(relative >= 0 && relative <= planned.collection_windows &&
                  current.header.window_count <= planned.collection_windows - relative,
              "ordered input window is outside the independently planned collection");
      validate_ordered_srp(current.inputs[0],
                           whole,
                           planned,
                           relative,
                           current.header.window_count);
      const TensorFixture& host_ids =
          ordered_input_field(current.inputs[0],
                              offsetof(PulseBlock, tx) + offsetof(TransmitSlice, transmission_id),
                              DType::i64,
                              current.header.tx_count);
      const TensorFixture& device_ids = ordered_input_field(
          current.inputs[0],
          offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, transmission_id),
          DType::i64,
          current.header.tx_count);
      const TensorFixture& nominal =
          ordered_input_field(current.inputs[0],
                              offsetof(PulseBlock, windows) + offsetof(Windows, NominalTx),
                              DType::i64,
                              current.header.window_count);
      const TensorFixture& local =
          ordered_input_field(current.inputs[0],
                              offsetof(PulseBlock, device) + offsetof(PulseBlockDevice, nominal_tx),
                              DType::i32,
                              current.header.window_count);
      const TensorFixture& tx_times =
          ordered_input_field(current.inputs[0],
                              offsetof(PulseBlock, tx) + offsetof(TransmitSlice, TxTime),
                              DType::f64,
                              current.header.tx_count);
      const TensorFixture& rx_times =
          ordered_input_field(current.inputs[0],
                              offsetof(PulseBlock, windows) + offsetof(Windows, RcvTime),
                              DType::f64,
                              current.header.window_count);
      for (std::int32_t window = 0; window < current.header.window_count; ++window) {
        const auto id = fixture_element<std::int64_t>(ids.values, relative + window);
        const auto time = fixture_element<double>(times.values, relative + window);
        require(fixture_element<std::int64_t>(host_ids.values, window) == id &&
                    fixture_element<std::int64_t>(device_ids.values, window) == id &&
                    fixture_element<std::int64_t>(nominal.values, window) == id &&
                    fixture_element<std::int32_t>(local.values, window) == window &&
                    fixture_element<double>(tx_times.values, window) == time &&
                    fixture_element<double>(rx_times.values, window) == time,
                "ordered source IDs, local pairing or pulse times differ from fixed profile");
      }

      // Split calls share one prepared capacity, so their input maps match.
      if (variant_index > 1)
        for (std::size_t port = 0; port < current.input_count; ++port) {
          const InputFixture& prior = definition.variants[1].inputs[port];
          const InputFixture& input = current.inputs[port];
          require(input.tensor_count == prior.tensor_count, "ordered input field count changes");
          for (std::size_t tensor_index = 0; tensor_index < input.tensor_count; ++tensor_index)
            require(
                input.tensors[tensor_index].view_offset ==
                        prior.tensors[tensor_index].view_offset &&
                    same_spec(input.tensors[tensor_index].spec, prior.tensors[tensor_index].spec),
                "ordered split input capacity changes");
        }
      if (variant_index == 0) continue;

      // Split calls: consecutive block indexes and contiguous windows; only
      // the final call may fail.
      require(
          variant_index - 1 <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max() -
                                                          whole.header.block_index) &&
              current.header.block_index ==
                  whole.header.block_index + static_cast<std::int64_t>(variant_index - 1),
          "ordered current block indexes do not follow the declared sequence");
      const bool rejected = current.expected_execute != StatusCode::ok;
      require(!rejected || (negative && variant_index + 1 == definition.variant_count),
              "only the final ordered call may declare an execute failure");
      require(current.expected_finish == StatusCode::ok ||
                  variant_index + 1 == definition.variant_count,
              "only the final ordered variant supplies the collection finish expectation");
      if (rejected) continue;
      require(current.header.window_begin == next &&
                  current.header.window_count <= planned.collection_windows - contributed,
              "successful ordered windows are not contiguous within the original collection");
      next += current.header.window_count;
      contributed += current.header.window_count;
      const ComplexRasterBlock expected = expected_raster(current);
      require(tensor_expectations(current) > 0 && expected.kind == planned.kind &&
                  expected.collection_id == planned.collection_id &&
                  expected.collection_epoch.gps_ns == planned.collection_epoch.gps_ns &&
                  expected.collection_first_window == planned.collection_first_window &&
                  expected.collection_windows == planned.collection_windows &&
                  expected.n_ch == planned.n_ch && expected.n_y == planned.n_y &&
                  expected.n_x == planned.n_x && expected.contributing_windows == contributed &&
                  expected.complete == (contributed == planned.collection_windows ? 1 : 0),
              "ordered prefix lacks its own fixed complete/contribution expectation");
    }
    require(
        negative || (contributed == planned.collection_windows && definition.variant_count >= 3 &&
                     ((definition.checks & kChunkInvariance) != 0u)),
        "positive ordered replay must complete a changed partition and request chunk duty");
  }

  namespace {
    // Pipeline source that publishes the selected variant's fixture inputs.
    class OrderedInputStage final : public IStage {
      ProviderLease provider_;
      const CaseDefinition& definition_;
      std::size_t active_;
      std::vector<PortInfo> ports_;
      std::vector<PlainBytes> records_;
      static Status retain(void* /*state*/) noexcept { return success(); }
      static void release(void* /*state*/) noexcept {}
      static Status use(void* /*state*/, cudaStream_t /*stream*/) noexcept { return success(); }

     public:
      OrderedInputStage(const CaseDefinition& definition,
                        const StageInfo& subject,
                        std::size_t first,
                        ProviderStorage* provider)
          : provider_(provider), definition_(definition), active_(first) {
        ports_.assign(subject.inputs, subject.inputs + subject.input_count);
        records_.resize(ports_.size());
        for (std::size_t port = 0; port < records_.size(); ++port)
          records_[port].resize(definition.variants[first].inputs[port].view_bytes);
      }

      void select(std::size_t index) noexcept { active_ = index; }

      [[nodiscard]] StageInfo info() const noexcept override {
        return {"curf.testing.ordered_input",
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

      Status finish(const RunContext& /*run*/) noexcept override { return success(); }

      Status execute(BlockContext& context,
                     const Inputs& /*inputs*/,
                     Outputs& outputs) noexcept override {
        const CaseVariant& variant = definition_.variants[active_];
        if (!context.header || context.header->block_index != variant.header.block_index ||
            context.header->window_begin != variant.header.window_begin)
          return invalid("ordered input selector differs from the submitted block");

        for (std::size_t port = 0; port < variant.input_count; ++port) {
          const InputFixture& source = variant.inputs[port];
          PlainBytes& record = records_[port];
          std::memcpy(record.data(), source.view, source.view_bytes);
          for (std::size_t tensor_index = 0; tensor_index < source.tensor_count; ++tensor_index) {
            TensorView target{};
            Status status = context.output_tensor(port, tensor_index, target);
            if (!is_ok(status)) return status;
            const TensorFixture& tensor = source.tensors[tensor_index];
            if (target.device == Device::cuda)
              status = cuda_status(cudaMemcpyAsync(target.data,
                                                   tensor.values,
                                                   tensor.value_bytes,
                                                   cudaMemcpyHostToDevice,
                                                   context.stream()));
            else
              std::memcpy(target.data, tensor.values, tensor.value_bytes);
            if (!is_ok(status)) return status;
            std::memcpy(record.data() + tensor.view_offset, &target, sizeof(target));
          }
          const Status publish_status = outputs.publish(port,
                                                        source.contract,
                                                        record.data(),
                                                        source.view_bytes,
                                                        {this, retain, release, use, use});
          if (!is_ok(publish_status)) return publish_status;
        }
        return success();
      }
    };

    // Sink stage that snapshots the device, pinned and host pools of the
    // actual prepared run context.
    class OrderedPoolObserver final : public IStage {
      std::array<PoolStats, 3>& stats_;
      bool& seen_;
      static constexpr PortInfo kInput[] = {{"product", kComplexRasterBlockId, false, {}}};

     public:
      OrderedPoolObserver(std::array<PoolStats, 3>& stats, bool& seen) noexcept
          : stats_(stats), seen_(seen) {}

      [[nodiscard]] StageInfo info() const noexcept override {
        return {"curf.testing.ordered_pools", kInput, 1, nullptr, 0, nullptr, 0, 0, {}};
      }

      Status configure(const Params& /*params*/,
                       const ModelBindings& /*models*/) noexcept override {
        return success();
      }

      Status prepare(const RunContext& run) noexcept override {
        std::size_t i = 0;
        for (Device device : {Device::cuda, Device::host_pinned, Device::host}) {
          const Status status = prepare_pool_stats(run, device, stats_[i++]);
          if (!is_ok(status)) return status;
        }
        seen_ = true;
        return success();
      }

      Status execute(BlockContext& /*ctx*/,
                     const Inputs& /*inputs*/,
                     Outputs& /*outputs*/) noexcept override {
        return success();
      }

      Status finish(const RunContext& /*run*/) noexcept override { return success(); }
    };

    // Both collections (whole and split) and their host copies, owned
    // together so an uncertain completion can keep all of them alive.
    struct OrderedJoint {
      std::unique_ptr<OwnershipState> whole, split;
      std::vector<ComplexRasterBlock> records;
      std::array<std::size_t, 2> subject_nodes{};
      std::array<std::array<PoolStats, 3>, 2> prepared_stats{};
      std::array<bool, 2> prepared_stats_seen{};
      std::size_t host_copy_bytes = 0;
      bool closed = false;
      Status completion = success();

      OrderedJoint(const RegisteredType& type,
                   const CaseDefinition& definition,
                   const RunOptions& options,
                   ProviderStorage* provider)
          : whole(std::make_unique<OwnershipState>(type,
                                                   definition,
                                                   definition.variants[0],
                                                   options,
                                                   provider)),
            split(std::make_unique<OwnershipState>(type,
                                                   definition,
                                                   definition.variants[1],
                                                   options,
                                                   provider)),
            records(definition.variant_count) {
        // Host bytes for the scalar copies and both input stages' aligned records.
        require(records.size() <= std::numeric_limits<std::size_t>::max() / sizeof(records[0]),
                "ordered scalar copy capacity overflows");
        host_copy_bytes = records.size() * sizeof(records[0]);
        for (std::size_t first : {std::size_t{0}, std::size_t{1}})
          for (std::size_t port = 0; port < definition.variants[first].input_count; ++port)
            host_copy_bytes =
                checked_sum(host_copy_bytes,
                            checked_sum(definition.variants[first].inputs[port].view_bytes, 255));
      }

      Status close() noexcept {
        if (closed) return completion;
        // Open both delayed consumers before either executor is asked to drain.
        whole->gate.open();
        split->gate.open();
        // A returned prepare may already have cleaned its runtime internally.
        // Keep all remaining kit backing. After a successful prepare, do not
        // enter destructive runtime drain/finish/reset for a saved uncertainty.
        const Status whole_status = whole->close();
        const Status split_status = split->close();
        if (!is_ok(whole_status) && is_ok(completion)) completion = whole_status;
        if (!is_ok(split_status) && is_ok(completion)) completion = split_status;
        if (is_ok(completion)) closed = true;
        return completion;
      }
    };

    // Leaks the OrderedJoint and quarantines the providers when close cannot
    // prove completion.
    struct OrderedLifetime {
      bool& quarantine;
      std::unique_ptr<OrderedJoint> owned;

      OrderedLifetime(const RegisteredType& type,
                      const CaseDefinition& definition,
                      const RunOptions& options,
                      Providers& providers)
          : quarantine(providers.quarantined),
            owned(std::make_unique<OrderedJoint>(type, definition, options, providers.storage)) {}

      Status close() noexcept {
        if (!owned) return success();
        const Status status = owned->close();
        if (!is_ok(status)) {
          quarantine = true;
          // Quarantine leak: the complete joint owner was allocated before any queued work.
          owned.release();  // NOLINT(bugprone-unused-return-value)
        }
        return status;
      }

      ~OrderedLifetime() { static_cast<void>(close()); }  // A destructor cannot report a failure.
    };

    // Consumer stream, pinned pool and one pinned host copy per output tensor.
    void prepare_ordered_copies(OwnershipState& state) {
      need(Stream::create(state.options.device, state.consumer));
      need(MemoryPool::create({Device::host_pinned, -1, state.options.pinned_budget_bytes},
                              state.pinned));
      state.leases.resize(1);
      state.copied.resize(1);
      const OutputFixture& output = state.variant.outputs[0];
      state.copied[0].resize(output.tensor_count);
      for (std::size_t tensor_index = 0; tensor_index < output.tensor_count; ++tensor_index) {
        const TensorSpec& spec = output.tensors[tensor_index];
        need(Tensor::allocate(state.pinned,
                              spec.dtype,
                              {spec.shape, spec.rank},
                              state.consumer,
                              state.copied[0][tensor_index]));
      }
    }

    // Builds input -> subject -> pool observer for one collection and prepares
    // it once, so the executor's budget leaves room for every consumer copy.
    // `first` is 0 for the whole collection and 1 for the split one.
    OrderedInputStage* prepare_ordered_subject(Registry& registry,
                                               OwnershipState& state,
                                               const CaseDefinition& definition,
                                               std::size_t first,
                                               OrderedJoint& joint,
                                               Providers& providers,
                                               Emitter& emit) {
      const CaseVariant& variant = definition.variants[first];
      const std::size_t collection = first ? 1 : 0;
      state.pipeline = std::make_unique<Pipeline>();
      config::Error detail;
      need(config::normalize_params(*state.type.schema, definition.params, state.document, detail));
      state.factory_phase = FactoryPhase::stage;
      need(registry.create_stage(state.type.name, config::params(*state.document), state.subject));
      require(stage_identity(state.subject.object->info(), state.type.stage->info),
              "ordered subject factory identity differs");

      // Sibling models.
      std::vector<ModelAttachment> attachments;
      state.models.resize(definition.model_count);
      for (std::size_t model_index = 0; model_index < definition.model_count; ++model_index) {
        const ModelFixture& fixture = definition.models[model_index];
        RegisteredType metadata{};
        need(registry.find(fixture.type_name, metadata));
        require(metadata.kind == RegisteredKind::model, "ordered sibling fixture names a stage");
        state.model_documents.push_back(nullptr);
        config::Document*& document = state.model_documents.back();
        need(config::normalize_params(*metadata.schema, fixture.params, document, detail));
        state.factory_phase = FactoryPhase::bound_model;
        need(registry.create_model(fixture.type_name,
                                   config::params(*document),
                                   state.models[model_index]));
        require(model_identity(state.models[model_index].object, metadata.model->info) &&
                    model_interface(state.models[model_index].object,
                                    metadata.model->info.interface_id),
                "ordered sibling factory identity differs");
        attachments.push_back({fixture.slot, &state.models[model_index], nullptr});
      }
      state.factory_phase = FactoryPhase::none;

      auto* source =
          new OrderedInputStage(definition, state.type.stage->info, first, providers.storage);
      state.input = {source,
                     {nullptr, nullptr, [](void*, IStage* stage) noexcept { delete stage; }},
                     {}};
      std::vector<std::vector<TensorSpec>> input_specs(variant.input_count);
      std::vector<OutputCapacity> input_capacities;
      for (std::size_t port = 0; port < variant.input_count; ++port) {
        for (std::size_t tensor_index = 0; tensor_index < variant.inputs[port].tensor_count;
             ++tensor_index)
          input_specs[port].push_back(variant.inputs[port].tensors[tensor_index].spec);
        input_capacities.push_back(
            {variant.inputs[port].view_bytes, input_specs[port].data(), input_specs[port].size()});
      }
      const OutputFixture& output = variant.outputs[0];
      const OutputCapacity capacity{output.view_bytes, output.tensors, output.tensor_count};

      std::size_t input_node = 0, subject_node = 0, observer_node = 0;
      Pipeline& pipeline = *state.pipeline;
      need(pipeline.add({&state.input,
                         &config::params(*state.document),
                         nullptr,
                         0,
                         1,
                         input_capacities.data(),
                         input_capacities.size()},
                        input_node));
      need(pipeline.add({&state.subject,
                         &config::params(*state.document),
                         attachments.data(),
                         attachments.size(),
                         0,
                         &capacity,
                         1},
                        subject_node));
      // The observer handle stays local until the pipeline accepts it.
      StageObject observer{new OrderedPoolObserver(joint.prepared_stats[collection],
                                                   joint.prepared_stats_seen[collection]),
                           {nullptr, nullptr, [](void*, IStage* stage) noexcept { delete stage; }},
                           {}};
      const Status added =
          pipeline.add({&observer, &config::params(*state.document)}, observer_node);
      if (!is_ok(added)) {
        destroy_stage(observer);
        need(added);
      }
      // Output `port` of the input node feeds the subject input with the same index.
      for (std::size_t port = 0; port < variant.input_count; ++port)
        // NOLINTNEXTLINE(readability-suspicious-call-argument)
        need(pipeline.connect(input_node, port, subject_node, port));
      need(pipeline.connect(subject_node, 0, observer_node, 0));
      need(pipeline.seal());
      require(subject_node == 1, "ordered pipeline subject index differs");
      joint.subject_nodes[collection] = subject_node;

      // The executor gets what is left after both collections' pinned pools
      // and every host copy.
      const std::size_t pinned = checked_sum(joint.whole->pinned.stats().reserved_bytes,
                                             joint.split->pinned.stats().reserved_bytes);
      require(pinned <= state.options.pinned_budget_bytes &&
                  joint.host_copy_bytes <= state.options.host_budget_bytes,
              "ordered consumer capacity exceeds declared combined budget");
      ExecutorOptions options;
      options.device = state.options.device;
      options.stream_capacity = 2;
      options.device_budget_bytes = state.options.device_budget_bytes;
      options.pinned_budget_bytes = state.options.pinned_budget_bytes - pinned;
      options.host_budget_bytes = state.options.host_budget_bytes - joint.host_copy_bytes;
      options.external_streams = &state.consumer;
      options.external_stream_count = 1;
      options.limits = variant.limits;
      options.rng = variant.rng;
      state.executor = std::make_unique<OneSlotExecutor>();
      const Status prepared = state.executor->prepare(pipeline,
                                                      {variant.header.run_id,
                                                       state.options.device,
                                                       nullptr,
                                                       definition.scene,
                                                       definition.phases},
                                                      options,
                                                      state.runtime_owner->owner());
      state.executor_prepared = is_ok(prepared);
      state.runtime_status = prepared;
      emit.grade(CheckId::resources,
                 "resources.ordered_prepare_status",
                 is_ok(prepared),
                 prepared,
                 static_cast<double>(prepared.code),
                 0,
                 "actual ordered executor prepares once per collection");
      need(prepared);
      require(joint.prepared_stats_seen[collection],
              "ordered actual pool observer did not prepare");
      emit.grade(CheckId::abi,
                 "abi.factory_interface_identity",
                 true,
                 success(),
                 1,
                 1,
                 "actual ordered subject and sibling factories match public registration");

      // Index 0 is device, 1 pinned and 2 host.
      const std::array<PoolStats, 3>& snapshots = joint.prepared_stats[collection];
      const std::size_t consumers[] = {0, pinned, joint.host_copy_bytes};
      const std::size_t ceilings[] = {state.options.device_budget_bytes,
                                      state.options.pinned_budget_bytes,
                                      state.options.host_budget_bytes};
      const char* names[] = {"resources.ordered_combined_device_capacity",
                             "resources.ordered_combined_pinned_capacity",
                             "resources.ordered_combined_host_capacity"};
      for (std::size_t i = 0; i < 3; ++i) {
        const std::size_t used = checked_sum(snapshots[i].reserved_bytes, consumers[i]);
        emit.grade(CheckId::resources,
                   names[i],
                   used <= ceilings[i],
                   success(),
                   static_cast<double>(used),
                   static_cast<double>(ceilings[i]),
                   "actual prepared requested capacity plus distinct consumer buffers fits "
                   "declared ceiling");
      }
      if (snapshots[0].cuda_stats_valid) {
        emit.emit(CheckId::resources,
                  "resources.ordered_cuda_backend_reserved",
                  EvidenceState::passed,
                  success(),
                  static_cast<double>(snapshots[0].cuda_reserved_bytes),
                  0,
                  "diagnostic bytes only; no tensor-capacity threshold",
                  "actual backend page reservation is separate",
                  false);
        emit.emit(CheckId::resources,
                  "resources.ordered_cuda_backend_used",
                  EvidenceState::passed,
                  success(),
                  static_cast<double>(snapshots[0].cuda_used_bytes),
                  0,
                  "diagnostic bytes only; no tensor-capacity threshold",
                  "actual backend used pages are separate",
                  false);
      }
      emit.pending(
          CheckId::resources,
          "resources.ordered_allocator_call_counts",
          "actual sealed executor allocator calls are not counted by fixture CountingAllocator",
          false);
      emit.pending(
          CheckId::resources,
          "resources.ordered_backend_reservations",
          "requested tensor capacity excludes cold C++ heaps and vendor backend page reservations",
          false);
      return source;
    }

    // Copies one call's output record and tensors to the host and grades them
    // against the call's own independent references.
    bool copy_grade_ordered(OwnershipState& state,
                            const CaseDefinition& definition,
                            const CaseVariant& variant,
                            ComplexRasterBlock& record,
                            Emitter& emit,
                            std::size_t subject_node) {
      need(state.executor->output(subject_node, 0, state.leases[0]));
      OutputLease& lease = state.leases[0];
      need(lease.wait_ready(state.consumer));
      need(lease.record_use(state.consumer));
      need(state.wait_consumer("ordered.record.ready"));

      const MessageView view = lease.view();
      require(view.contract == kComplexRasterBlockId && (view.data != nullptr) &&
                  view.bytes == sizeof(record),
              "ordered output record differs from public raster");
      std::memcpy(&record, view.data, sizeof(record));
      need(validate(record));

      for (std::size_t tensor_index = 0; tensor_index < variant.outputs[0].tensor_count;
           ++tensor_index) {
        TensorView actual{};
        std::memcpy(&actual,
                    static_cast<const std::byte*>(view.data) +
                        variant.outputs[0].tensor_view_offsets[tensor_index],
                    sizeof(actual));
        need(validate_dense_view(actual));
        const TensorSpec& spec = variant.outputs[0].tensors[tensor_index];
        require(
            actual.dtype == spec.dtype && actual.device == spec.device &&
                actual.rank == spec.rank &&
                actual.device_id == (actual.device == Device::cuda ? state.options.device : -1) &&
                std::equal(std::begin(actual.shape),
                           std::end(actual.shape),
                           std::begin(spec.shape)),
            "ordered output tensor differs from declared capacity");
        Tensor& target = state.copied[0][tensor_index];
        if (actual.device == Device::cuda)
          need(cuda_status(cudaMemcpyAsync(target.data(),
                                           actual.data,
                                           target.layout().bytes,
                                           cudaMemcpyDeviceToHost,
                                           state.consumer.handle())));
        else
          std::memcpy(target.data(), actual.data, target.layout().bytes);
      }
      need(state.wait_consumer("ordered.output.complete"));

      bool passed = grade_raster_scalars(record, definition, variant, emit);
      for (std::size_t expected_index = 0; expected_index < variant.expected_count;
           ++expected_index) {
        const ExpectedTensor& expected = variant.expected[expected_index];
        if (scalar_marker(expected)) continue;
        const ComparisonResult result =
            compare(state.copied[expected.port][expected.tensor], expected);
        passed &= result.passed;
        emit.grade(definition.reference_area,
                   "arithmetic.ordered_independent_reference",
                   result.passed,
                   result.status,
                   result.measured,
                   result.expected,
                   definition.reference_rule ? definition.reference_rule : result.rule);
        if (raster_source_reference(definition, variant, expected))
          emit.grade(CheckId::single_source,
                     "single_source.raster_source_array_shared",
                     result.passed,
                     result.status,
                     result.measured,
                     result.expected,
                     "shared observation of this independently compared public source-index, "
                     "transmission-ID, time or SRP tensor; no IQ or second reference");
        for (const std::pair<CaseChecks, CheckId>& area :
             {std::pair{kReferencePower, CheckId::power},
              std::pair{kReferencePolarization, CheckId::polarization},
              std::pair{kReferencePhaseSpectra, CheckId::phase_spectra}}) {
          const DType dtype = state.copied[expected.port][expected.tensor].dtype();
          if ((definition.checks & area.first) && (dtype == DType::f32 || dtype == DType::f64 ||
                                                   dtype == DType::c64 || dtype == DType::c128))
            emit.grade(area.second,
                       "reference.same_numeric_observation",
                       result.passed,
                       result.status,
                       result.measured,
                       result.expected,
                       "predeclared named use of the same independent numeric tensor comparison");
        }
      }

      return passed;
    }
  }  // namespace

  // Runs the whole collection on one prepared subject and the split calls on
  // a second one, then compares the final split result with the whole one.
  bool run_ordered_replay(Registry& registry,
                          const RegisteredType& type,
                          const CaseDefinition& definition,
                          const RunOptions& options,
                          Emitter& emit,
                          Providers& providers,
                          VariantEvidence& whole_evidence) {
    OrderedLifetime lifetime(type, definition, options, providers);
    OrderedJoint& joint = *lifetime.owned;
    bool passed = true;
    const auto close = [&] {
      const Status status = lifetime.close();
      if (!is_ok(status))
        emit.grade(
            CheckId::ownership,
            "ownership.ordered_unproven_completion",
            false,
            status,
            static_cast<double>(status.code),
            0,
            "uncertain completion retains both complete collection owners and provider backing");
      return status;
    };

    try {
      prepare_ordered_copies(*joint.whole);
      prepare_ordered_copies(*joint.split);

      for (std::size_t collection = 0; collection < 2; ++collection) {
        OwnershipState& state = collection ? *joint.split : *joint.whole;
        const std::size_t first = collection ? 1 : 0;
        const std::size_t end = collection ? definition.variant_count : 1;
        emit.variant = &definition.variants[first];
        OrderedInputStage* source =
            prepare_ordered_subject(registry, state, definition, first, joint, providers, emit);

        bool execute_failed = false;
        for (std::size_t variant_index = first; variant_index < end; ++variant_index) {
          const CaseVariant& variant = definition.variants[variant_index];
          emit.variant = &variant;
          source->select(variant_index);
          StepResult result = state.executor->step(variant.header);
          const Clock::time_point deadline =
              Clock::now() + std::chrono::milliseconds(options.timeout_ms);
          while (result.state != StepState::completed && result.state != StepState::failed &&
                 Clock::now() < deadline) {
            require(result.state != StepState::back_pressure,
                    "ordered step was blocked after all previous leases were released");
            result = state.executor->poll();
            std::this_thread::yield();
          }
          require(result.state == StepState::completed || result.state == StepState::failed,
                  "ordered collection poll exceeded deadline");

          const Status status = result.state == StepState::completed ? success() : result.status;
          const bool matches = status.code == variant.expected_execute;
          emit.grade(variant.expected_execute == StatusCode::ok ? definition.reference_area
                                                                : CheckId::domain,
                     "ordered.execution_status",
                     matches,
                     status,
                     static_cast<double>(status.code),
                     static_cast<double>(variant.expected_execute),
                     "actual ordered execute status equals its predeclared expectation");
          passed &= matches;
          if (!is_ok(status)) {
            execute_failed = true;
            state.runtime_status = status;
            // A sticky failure must reject a later call without publishing success.
            const StepResult rejected = state.executor->step(variant.header);
            const bool sticky =
                rejected.state == StepState::failed && rejected.status.code == status.code;
            emit.grade(CheckId::domain,
                       "ordered.failure_sticky",
                       sticky,
                       rejected.status,
                       static_cast<double>(rejected.status.code),
                       static_cast<double>(status.code),
                       "failed collection forbids successful reuse and preserves its first fault");
            passed &= sticky;
            break;
          }
          if (!matches) break;

          const bool observed = copy_grade_ordered(state,
                                                   definition,
                                                   variant,
                                                   joint.records[variant_index],
                                                   emit,
                                                   joint.subject_nodes[collection]);
          passed &= observed;
          if (!observed) {
            state.leases[0].reset();
            break;
          }
          // While this prefix's output lease is live the next step must wait.
          if (variant_index + 1 < end) {
            const StepResult blocked =
                state.executor->step(definition.variants[variant_index + 1].header);
            const bool retained = blocked.state == StepState::back_pressure;
            emit.grade(
                CheckId::ownership,
                "ownership.ordered_prefix_retained_slot",
                retained,
                blocked.status,
                static_cast<double>(blocked.state),
                static_cast<double>(StepState::back_pressure),
                "real prefix output lease blocks next step before input cursor or subject reuse");
            passed &= retained;
            require(retained, "ordered slot reused while its real prefix lease was live");
          }
          state.leases[0].reset();
        }

        // Drain must report the first execute error, or else the declared finish.
        const Status drained = state.executor->drain();
        const CaseVariant& last = definition.variants[end - 1];
        const StatusCode expected =
            execute_failed ? state.runtime_status.code : last.expected_finish;
        const bool finish = drained.code == expected;
        emit.grade(CheckId::ownership,
                   "ownership.ordered_finish_status",
                   finish,
                   drained,
                   static_cast<double>(drained.code),
                   static_cast<double>(expected),
                   "collection finish/drain equals fixed expectation and preserves first "
                   "execution error");
        if (!execute_failed && expected != StatusCode::ok)
          emit.grade(CheckId::domain,
                     "ordered.incomplete_finish",
                     finish,
                     drained,
                     static_cast<double>(drained.code),
                     static_cast<double>(expected),
                     "incomplete planned collection finish returns its predeclared failure");
        passed &= finish;
        need(state.close());

        if (!collection && passed) {
          whole_evidence.observed = true;
          const CaseVariant& baseline = definition.variants[0];
          for (std::size_t expected_index = 0; expected_index < baseline.expected_count;
               ++expected_index) {
            const ExpectedTensor& expected_tensor = baseline.expected[expected_index];
            if (!scalar_marker(expected_tensor))
              whole_evidence.copies.push_back(
                  state.copied[expected_tensor.port][expected_tensor.tensor]);
          }
        }
        if (execute_failed || !finish || !passed) break;
      }

      // Whole and final split must agree on every tensor and on all scalars
      // except the current-block fields.
      const CaseVariant& tail = definition.variants[definition.variant_count - 1];
      const bool positive =
          tail.expected_execute == StatusCode::ok && tail.expected_finish == StatusCode::ok;
      if (passed && positive) {
        bool pair = true;
        for (std::size_t expected_index = 0; expected_index < tail.expected_count;
             ++expected_index) {
          ExpectedTensor expected = tail.expected[expected_index];
          if (scalar_marker(expected)) continue;
          expected.values = joint.whole->copied[expected.port][expected.tensor].data();
          const ComparisonResult result =
              compare(joint.split->copied[expected.port][expected.tensor], expected);
          pair &= result.passed;
          emit.grade(CheckId::chunk_invariance,
                     "chunk_invariance.ordered_final_pair",
                     result.passed,
                     result.status,
                     result.measured,
                     result.expected,
                     "whole and final split agree at original gates after both independent "
                     "references pass");
        }
        ComplexRasterBlock whole = joint.records.front();
        const ComplexRasterBlock& split = joint.records.back();
        whole.header.block_index = split.header.block_index;
        whole.header.window_begin = split.header.window_begin;
        whole.header.window_count = split.header.window_count;
        whole.header.tx_count = split.header.tx_count;
        whole.source_signal.block_index = split.source_signal.block_index;
        whole.source_signal.n_win = split.source_signal.n_win;
        const char* difference = raster_scalar_difference(whole, split);
        pair &= difference == nullptr;
        emit.grade(CheckId::time_identity,
                   "time_identity.ordered_final_invariants",
                   difference == nullptr,
                   difference ? invalid(difference) : success(),
                   difference ? 1 : 0,
                   0,
                   "independently checked whole/split collection scalars agree; only declared "
                   "current fields differ");
        passed &= pair;
        emit.grade(CheckId::block_overlap,
                   "ordered.contiguous_collection",
                   passed,
                   success(),
                   passed ? 1 : 0,
                   1,
                   "one prepared split subject produced each independent prefix and completed "
                   "all planned windows");
      }
      const Status closed = close();
      return passed && positive && is_ok(closed);
    } catch (const Problem& problem) {
      static_cast<void>(close());  // close grades its own failure.
      emit.grade(
          CheckId::chunk_invariance,
          "chunk_invariance.ordered_replay",
          false,
          problem.status,
          static_cast<double>(problem.status.code),
          0,
          "ordered public runtime execution, independent observations and completion succeed");
    } catch (...) {
      static_cast<void>(close());  // close grades its own failure.
      emit.grade(CheckId::chunk_invariance,
                 "chunk_invariance.ordered_replay",
                 false,
                 failure(StatusCode::internal, "ordered replay caller failed"),
                 1,
                 0,
                 "ordered caller exceptions retain backing until completion is proved");
    }
    return false;
  }
}  // namespace curf::testing::detail
