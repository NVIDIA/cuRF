// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Grades copied outputs against independent references.
 *
 * Holds the tensor comparison (exact bytes, maximum absolute error or
 * minimum SER), the raster scalar-field comparison, the signal source and
 * epoch-pair observations, and the prepared-resource capacity rows.
 */
#include "harness.hpp"

namespace curf::testing::detail {
  namespace {
    // Largest |actual - expected| over the real components; infinity for a
    // nonfinite error or an unsupported dtype.
    double absolute_error(DType dtype,
                          const void* actual,
                          const void* expected,
                          std::size_t bytes) {
      double result = 0;
      auto real = [&](auto tag) {
        using T = decltype(tag);
        const T* actual_values = static_cast<const T*>(actual);
        const T* expected_values = static_cast<const T*>(expected);
        for (std::size_t i = 0; i < bytes / sizeof(T); ++i) {
          const double error = std::abs(static_cast<double>(actual_values[i]) -
                                        static_cast<double>(expected_values[i]));
          if (!std::isfinite(error)) return std::numeric_limits<double>::infinity();
          result = std::max(result, error);
        }
        return result;
      };
      if (dtype == DType::f32 || dtype == DType::c64) return real(float{});
      if (dtype == DType::f64 || dtype == DType::c128) return real(double{});
      return std::numeric_limits<double>::infinity();
    }
  }  // namespace

  bool scalar_marker(const ExpectedTensor& expected) noexcept {
    return expected.tensor == kExpectedComplexRasterScalars;
  }

  std::size_t tensor_expectations(const CaseVariant& variant) noexcept {
    std::size_t count = 0;
    for (std::size_t i = 0; i < variant.expected_count; ++i)
      count += static_cast<std::size_t>(!scalar_marker(variant.expected[i]));
    return count;
  }

  namespace {
    // Both strings must be NUL-terminated inside their fixed arrays.
    template <std::size_t N>
    bool scalar_string_equal(const char (&first)[N], const char (&second)[N]) noexcept {
      const std::size_t first_length = ::strnlen(first, N);
      const std::size_t second_length = ::strnlen(second, N);
      return first_length < N && second_length < N && first_length == second_length &&
             std::strncmp(first, second, first_length) == 0;
    }
  }  // namespace

  // Returns the first differing scalar field, or nullptr. Floating values
  // must be finite and equal, except a NESZ that is NaN on both sides where
  // the contract leaves it unavailable.
  const char* raster_scalar_difference(const ComplexRasterBlock& left,
                                       const ComplexRasterBlock& right) noexcept {
#define NR_SCALAR(field) \
  if (!scalar_equal(left.field, right.field)) return "raster scalar differs: " #field
#define NR_ARRAY(field) \
  if (!scalar_array_equal(left.field, right.field)) return "raster scalar differs: " #field
#define NR_STRING(field) \
  if (!scalar_string_equal(left.field, right.field)) return "raster scalar differs: " #field
    if (left.header.contract != right.header.contract) return "raster header contract differs";
    NR_SCALAR(header.run_id);
    NR_SCALAR(header.scenario_id);
    NR_SCALAR(header.receiver_id);
    NR_SCALAR(header.presence);
    NR_SCALAR(header.block_index);
    NR_SCALAR(header.window_begin);
    NR_SCALAR(header.window_count);
    NR_SCALAR(header.tx_count);
    NR_SCALAR(header.reserved0);
    NR_SCALAR(header.epoch.gps_ns);
    NR_SCALAR(header.scene_version);
    NR_SCALAR(header.provenance_hash);
    NR_ARRAY(header.reserved);

    if (left.source_signal.contract != right.source_signal.contract)
      return "raster source signal contract differs";
    NR_SCALAR(source_signal.block_index);
    NR_SCALAR(source_signal.receiver_id);
    NR_SCALAR(source_signal.domain);
    NR_SCALAR(source_signal.unit);
    NR_SCALAR(source_signal.dtype);
    NR_SCALAR(source_signal.window_order);
    NR_SCALAR(source_signal.n_ch);
    NR_SCALAR(source_signal.n_win);
    NR_SCALAR(source_signal.n_samp);
    NR_SCALAR(source_signal.reserved1);
    NR_SCALAR(source_signal.axis0);
    NR_SCALAR(source_signal.axis_step);
    NR_SCALAR(source_signal.noise_power);

    // NESZ is NaN by contract for physical fast-time sources, uncalibrated
    // FD-stepped sources and normalized sources.
    const bool physical = left.source_signal.unit == SampleUnit::sqrt_w &&
                          right.source_signal.unit == SampleUnit::sqrt_w &&
                          left.source_signal.dtype == DType::c64 &&
                          right.source_signal.dtype == DType::c64;
    const bool unavailable =
        (left.source_signal.domain == Domain::fast_time &&
         right.source_signal.domain == Domain::fast_time) ||
        (left.source_signal.domain == Domain::fd_stepped &&
         right.source_signal.domain == Domain::fd_stepped && left.source_signal.cal_constant == 1 &&
         right.source_signal.cal_constant == 1);
    const bool physical_nesz_absent = physical && unavailable &&
                                      std::isnan(left.source_signal.nesz_m2) &&
                                      std::isnan(right.source_signal.nesz_m2);
    const bool normalized_nesz_absent =
        left.source_signal.unit == SampleUnit::normalized &&
        right.source_signal.unit == SampleUnit::normalized &&
        left.source_signal.dtype == DType::c128 && right.source_signal.dtype == DType::c128 &&
        left.source_signal.cal_constant == 0 && right.source_signal.cal_constant == 0 &&
        std::isnan(left.source_signal.nesz_m2) && std::isnan(right.source_signal.nesz_m2);
    if (!physical_nesz_absent && !normalized_nesz_absent &&
        !scalar_equal(left.source_signal.nesz_m2, right.source_signal.nesz_m2))
      return "raster scalar differs: source_signal.nesz_m2";
    NR_SCALAR(source_signal.cal_constant);
    NR_SCALAR(source_signal.phase_sgn);
    NR_ARRAY(source_signal.reserved0);
    NR_SCALAR(source_signal.chirps_per_loop);
    NR_SCALAR(source_signal.loops);
    NR_ARRAY(source_signal.reserved);

    NR_SCALAR(collection_id);
    NR_SCALAR(collection_epoch.gps_ns);
    NR_SCALAR(collection_first_window);
    NR_SCALAR(collection_windows);
    NR_SCALAR(contributing_windows);
    NR_SCALAR(n_ch);
    NR_SCALAR(n_y);
    NR_SCALAR(n_x);
    NR_SCALAR(kind);
    NR_SCALAR(unit);
    NR_SCALAR(phase_reference);
    NR_SCALAR(dtype);
    NR_SCALAR(complete);
    NR_ARRAY(reserved0);
    NR_STRING(frame.crs);
    NR_ARRAY(frame.reference_anchor);
    NR_ARRAY(frame.recenter_origin);
    NR_SCALAR(tx_phase_ref_id);
    NR_SCALAR(rx_phase_ref_id);
    NR_ARRAY(grid_origin_scene);
    NR_ARRAY(grid_x_direction);
    NR_ARRAY(grid_y_direction);
    NR_SCALAR(axis_x.kind);
    NR_SCALAR(axis_x.unit);
    NR_ARRAY(axis_x.reserved);
    NR_SCALAR(axis_y.kind);
    NR_SCALAR(axis_y.unit);
    NR_ARRAY(axis_y.reserved);
    NR_SCALAR(processing.fft_length_x);
    NR_SCALAR(processing.fft_length_y);
    NR_SCALAR(processing.window_length_x);
    NR_SCALAR(processing.window_length_y);
    NR_SCALAR(processing.window_x);
    NR_SCALAR(processing.window_y);
    NR_ARRAY(processing.reserved);
    NR_SCALAR(processing.fft_scale_x);
    NR_SCALAR(processing.fft_scale_y);
    NR_SCALAR(processing.sum_scale);
    NR_STRING(processing.normalization_id);
    NR_SCALAR(noise_power);
    NR_ARRAY(reserved1);
#undef NR_SCALAR
#undef NR_ARRAY
#undef NR_STRING
    return nullptr;
  }

  bool canonical_absent(const TensorView& view) noexcept {
    return (view.data == nullptr) && view.dtype == DType{} && view.device == Device{} &&
           (view.rank == 0u) && (view.reserved == 0u) && view.device_id == 0 &&
           std::all_of(std::begin(view.shape), std::end(view.shape), [](std::int64_t extent) {
             return extent == 0;
           });
  }

  namespace {
    const ExpectedTensor* scalar_expectation(const CaseVariant& variant) noexcept {
      for (std::size_t i = 0; i < variant.expected_count; ++i)
        if (scalar_marker(variant.expected[i])) return &variant.expected[i];
      return nullptr;
    }
  }  // namespace

  ComplexRasterBlock expected_raster(const CaseVariant& variant) {
    const ExpectedTensor* entry = scalar_expectation(variant);
    require((entry != nullptr) && (entry->values != nullptr) &&
                entry->value_bytes == sizeof(ComplexRasterBlock),
            "ordered replay requires independent raster scalars");
    ComplexRasterBlock value{};
    std::memcpy(&value, entry->values, sizeof(value));
    return value;
  }

  bool grade_raster_scalars(const ComplexRasterBlock& actual,
                            const CaseDefinition& definition,
                            const CaseVariant& variant,
                            Emitter& emit) {
    const ComplexRasterBlock expected = expected_raster(variant);
    const char* difference = raster_scalar_difference(actual, expected);
    emit.grade(CheckId::time_identity,
               "time_identity.raster_scalars",
               difference == nullptr,
               difference ? invalid(difference) : success(),
               difference ? 1 : 0,
               0,
               "independent public raster scalar fields equal fixed expected values; "
               "no padding, pointers or numeric tensor credit");
    for (const std::pair<CheckId, const char*>& area :
         {std::pair{CheckId::domain, "domain.raster_scalar_metadata_shared"},
          std::pair{CheckId::single_source, "single_source.raster_scalar_metadata_shared"}})
      if (!definition.applicability ||
          definition.applicability[static_cast<std::size_t>(area.first)].applicable)
        emit.grade(area.first,
                   area.second,
                   difference == nullptr,
                   difference ? invalid(difference) : success(),
                   difference ? 1 : 0,
                   0,
                   "shared observation of the same independent public raster scalar comparison; "
                   "metadata preservation only, not another reference or input rejection");
    return difference == nullptr;
  }

  // True when the expected tensor is one of the raster's source-index,
  // transmission-ID, time or SRP arrays.
  bool raster_source_reference(const CaseDefinition& definition,
                               const CaseVariant& variant,
                               const ExpectedTensor& expected) noexcept {
    if ((definition.applicability &&
         !definition.applicability[static_cast<std::size_t>(CheckId::single_source)].applicable) ||
        !scalar_expectation(variant) || scalar_marker(expected) ||
        expected.port >= variant.output_count)
      return false;
    const OutputFixture& output = variant.outputs[expected.port];
    if (output.contract != kComplexRasterBlockId ||
        output.view_bytes != sizeof(ComplexRasterBlock) || expected.tensor >= output.tensor_count ||
        !output.tensor_view_offsets)
      return false;

    const std::size_t offset = output.tensor_view_offsets[expected.tensor];
    return offset == offsetof(ComplexRasterBlock, source_window_index) ||
           offset == offsetof(ComplexRasterBlock, source_transmission_id) ||
           offset == offsetof(ComplexRasterBlock, source_time_s) ||
           offset == offsetof(ComplexRasterBlock, source_srp);
  }

  ComparisonResult compare(const Tensor& actual, const ExpectedTensor& expected) {
    const std::size_t bytes = actual.layout().bytes;
    require(bytes == expected.value_bytes, "reference bytes differ from output shape");
    if (expected.comparison == Comparison::minimum_ser_db) {
      validation::ComplexComparison measured;
      Status status;
      if (actual.dtype() == DType::c64)
        status = validation::compare_complex(
            std::span<const c64>(static_cast<const c64*>(expected.values), bytes / sizeof(c64)),
            std::span<const c64>(static_cast<const c64*>(actual.data()), bytes / sizeof(c64)),
            {},
            measured);
      else if (actual.dtype() == DType::c128)
        status = validation::compare_complex(
            std::span<const c128>(static_cast<const c128*>(expected.values), bytes / sizeof(c128)),
            std::span<const c128>(static_cast<const c128*>(actual.data()), bytes / sizeof(c128)),
            {},
            measured);
      else
        status = failure(StatusCode::not_supported, "SER comparison requires c64 or c128 tensors");
      return {is_ok(status) && measured.raw.ser_db >= expected.minimum_ser_db,
              status,
              measured.raw.ser_db,
              expected.minimum_ser_db,
              "raw SER from accepted cuRF::validation >= independently supplied fixed "
              "threshold; no fitted scale"};
    }

    const double error =
        expected.comparison == Comparison::exact_bytes
            ? (std::memcmp(actual.data(), expected.values, bytes) == 0 ? 0 : 1)
            : absolute_error(actual.dtype(), actual.data(), expected.values, bytes);
    const double limit =
        expected.comparison == Comparison::exact_bytes ? 0 : expected.maximum_absolute;
    return {
        error <= limit,
        error <= limit ? success() : invalid("observed tensor differs from independent reference"),
        error,
        limit,
        expected.comparison == Comparison::exact_bytes
            ? "copied output equals independent reference bytes"
            : "maximum absolute error <= supplied fixed limit"};
  }

  // Copies the actual source inputs the subject saw and compares their
  // canonical public map with the immutable fixture. Returns the identity and
  // time facts read from the actual Pulse record for the epoch-pair check.
  // The rows here never mark an area as seen.
  SignalFacts observe_signal_inputs(Harness& harness, Emitter& emit, bool references_passed) {
    SignalFacts facts{};
    const SignalVariantEvidenceV1& entry = signal_entry(harness.definition, harness.variant);
    SignalProbe& probe = *harness.signal_probe;
    const std::array<bool, kCheckCount> seen = emit.seen;
    const bool guarded = guard_signal_inputs(harness);
    if (!guarded) {
      emit.grade(CheckId::single_source,
                 "single_source.signal_backing_bounds",
                 false,
                 invalid("actual source view changed its known backing or metadata"),
                 1,
                 0,
                 "changed backing is rejected before any payload dereference or copy");
      emit.seen = seen;
      return facts;
    }

    // Device inputs are copied on the stream first; host inputs only after
    // the stream completes.
    const auto copy = [&](Tensor& source, void* destination, std::size_t bytes) {
      if (source.device() == Device::cuda) {
        const Status status = cuda_status(cudaMemcpyAsync(destination,
                                                          source.data(),
                                                          bytes,
                                                          cudaMemcpyDeviceToHost,
                                                          harness.stream.handle()));
        if (!is_ok(status)) harness.fail_completion(status);
        need(status);
      }
    };
    for (const SignalCopy& item : probe.copies) {
      Tensor& source = harness.input[item.port].tensors[item.tensor];
      copy(source, static_cast<std::byte*>(probe.raw.data()) + item.offset, source.layout().bytes);
    }
    copy(harness.input[1].tensors[0], probe.signal.data(), probe.signal.layout().bytes);
    need(harness.wait(harness.stream, "signal.source_copies"));
    emit.grade(CheckId::single_source,
               "single_source.signal_backing_bounds",
               true,
               success(),
               0,
               0,
               "every actual source view matched retained Tensor bounds before copies; "
               "completion is now proved");
    for (const SignalCopy& item : probe.copies) {
      Tensor& source = harness.input[item.port].tensors[item.tensor];
      if (source.device() != Device::cuda)
        std::memcpy(static_cast<std::byte*>(probe.raw.data()) + item.offset,
                    source.data(),
                    source.layout().bytes);
    }

    PulseBlock pulse{};
    std::memcpy(&pulse, harness.input[0].bytes.data(), sizeof(pulse));
    Status valid = validate(pulse);
    if (is_ok(valid)) {
      SignalBlock signal{};
      std::memcpy(&signal, harness.input[1].bytes.data(), sizeof(signal));
      valid = validate(signal);
    }
    emit.grade(CheckId::single_source,
               "single_source.signal_record_validation",
               is_ok(valid),
               valid,
               static_cast<double>(valid.code),
               0,
               "actual complete public source records validate after bounded reads");
    if (!is_ok(valid)) {
      emit.seen = seen;
      return facts;
    }

    // Compare the packed actual map with the expected one, skipping the IQ
    // range an aliasing receiver effect may legally overwrite.
    SignalPack pack{static_cast<std::byte*>(probe.actual.data())};
    std::size_t alias_begin = 0, alias_bytes = 0;
    pack_signal_sources(
        harness.variant,
        entry,
        pack,
        [&](std::size_t port) { return harness.input[port].bytes.data(); },
        [&](std::size_t port, std::size_t offset) {
          return actual_signal_field(harness, port, offset);
        },
        alias_begin,
        alias_bytes);
    bool source = pack.size == probe.expected_bytes && alias_begin == probe.alias_begin &&
                  alias_bytes == probe.alias_bytes;
    const auto* actual = static_cast<const std::byte*>(probe.actual.data());
    const auto* expected = static_cast<const std::byte*>(probe.expected.data());
    if (source && alias_bytes)
      source = (std::memcmp(actual, expected, alias_begin) == 0) &&
               (std::memcmp(actual + alias_begin + alias_bytes,
                            expected + alias_begin + alias_bytes,
                            pack.size - alias_begin - alias_bytes) == 0);
    else if (source)
      source = (std::memcmp(actual, expected, pack.size) == 0);
    emit.grade(
        CheckId::single_source,
        "single_source.signal_input_map_reference",
        source,
        source ? success() : invalid("actual logical source differs from immutable InputFixture"),
        source ? 0 : 1,
        0,
        "complete canonical public source map; padding, addresses and permitted alias IQ range "
        "excluded");
    if (entry.alias == SignalAliasPolicy::post_apply_signal) {
      bool alias = entry.iq_expected_count != 0;
      for (std::size_t i = 0; i < entry.iq_expected_count; ++i) {
        const ComparisonResult result =
            compare(probe.signal, harness.variant.expected[entry.iq_expected[i]]);
        alias &= result.passed;
        emit.grade(
            CheckId::single_source,
            "single_source.signal_alias_post_apply_reference",
            result.passed,
            result.status,
            result.measured,
            result.expected,
            "actual post-apply input data use every original independent output IQ comparison");
      }
      source &= alias;
    }

    bool metadata = true;
    if (entry.mode == SignalEvidenceMode::receive_stage) {
      // The receive stage must carry the input Signal header through and
      // apply the independent noise formula.
      SignalBlock input{}, output{};
      std::memcpy(&input, harness.variant.inputs[1].view, sizeof(input));
      std::memcpy(&output, harness.output[0].bytes.data(), sizeof(output));
      const SignalBlockHeader& out_header = output.header;
      const SignalBlockHeader& in_header = input.header;
      const Status status = validate(output);
      metadata = is_ok(status) && out_header.contract == in_header.contract &&
                 out_header.block_index == in_header.block_index &&
                 out_header.receiver_id == in_header.receiver_id &&
                 out_header.domain == in_header.domain && out_header.unit == in_header.unit &&
                 out_header.dtype == in_header.dtype &&
                 out_header.window_order == in_header.window_order &&
                 out_header.n_ch == in_header.n_ch && out_header.n_win == in_header.n_win &&
                 out_header.n_samp == in_header.n_samp && out_header.axis0 == in_header.axis0 &&
                 out_header.axis_step == in_header.axis_step &&
                 out_header.phase_sgn == in_header.phase_sgn &&
                 out_header.block_index == static_cast<std::uint64_t>(pulse.header.block_index) &&
                 out_header.receiver_id == pulse.header.receiver_id &&
                 out_header.n_win == pulse.header.window_count &&
                 std::abs(out_header.noise_power - entry.receive_noise_power) <=
                     entry.receive_noise_absolute;
      emit.grade(CheckId::domain,
                 "domain.signal_received_scalars_shared",
                 metadata,
                 metadata        ? success()
                 : is_ok(status) ? invalid("actual received Signal scalars differ")
                                 : status,
                 metadata ? 0 : 1,
                 0,
                 "actual retained Signal3 publication preserves declared scalar receiver fields "
                 "and independent noise formula");
    } else {
      const std::array<std::size_t, 5> indexes{entry.header_expected,
                                               entry.axis0_expected,
                                               entry.axis_step_expected,
                                               entry.noise_expected,
                                               entry.capability_expected};
      for (const std::size_t index : indexes)
        if (index != kNoSignalEvidenceIndex) {
          const ExpectedTensor& reference = harness.variant.expected[index];
          const ComparisonResult result =
              compare(harness.output[reference.port].copies[reference.tensor], reference);
          metadata &= result.passed;
          emit.grade(CheckId::domain,
                     "domain.signal_metadata_shared",
                     result.passed,
                     result.status,
                     result.measured,
                     result.expected,
                     "declared use of the same original actual header/capability reference; not "
                     "rejection evidence");
        } else
          metadata = false;
    }

    // Read actual bounded facts, not a peer index or expected values.
    facts.epoch = pulse.header.epoch.gps_ns;
    facts.run = pulse.header.run_id;
    facts.scenario = pulse.header.scenario_id;
    facts.receiver = pulse.header.receiver_id;
    facts.block = pulse.header.block_index;
    facts.first = pulse.header.window_begin;
    facts.scene = pulse.header.scene_version;
    facts.provenance = pulse.header.provenance_hash;
    facts.count = pulse.header.window_count;
    facts.rng = harness.context.exec.rng;
    // Copies Pulse field number `field` of kSignalPulseOffsets into one
    // facts array.
    const auto fact = [&](std::size_t field, auto& destination) {
      const SignalRead read = actual_signal_field(harness, 0, kSignalPulseOffsets[field]);
      const std::size_t bytes = static_cast<std::size_t>(facts.count) * sizeof(destination[0]);
      require(facts.count > 0 && facts.count <= 4 && read.bytes == bytes,
              "signal identity fact extent differs");
      std::memcpy(destination.data(), read.data, bytes);
    };
    fact(0, facts.tx_ids);
    fact(17, facts.nominal_ids);
    fact(43, facts.device_ids);
    fact(54, facts.local_ids);
    fact(3, facts.tx_times);
    fact(18, facts.rx_times);
    fact(44, facts.device_tx);
    fact(55, facts.device_rx);
    fact(11, facts.tx_phase);
    fact(25, facts.rx_phase);
    facts.source = source && metadata && references_passed;
    facts.complete = signal_roles_complete(harness.variant, entry);
    emit.seen = seen;
    return facts;
  }

  // Grades source completeness over all variants and the epoch-pair check:
  // two peers whose epochs differ by exactly 0.125 s and whose time offsets
  // differ by the opposite amount must describe the same physical instants.
  SignalCompletion grade_signal_completion(const CaseDefinition& definition,
                                           const std::array<SignalFacts, 5>& facts,
                                           Emitter& emit) {
    const SignalEvidenceV1& record = signal_record(definition);
    bool source = true, time = false;
    for (std::size_t i = 0; i < record.variant_count; ++i)
      source &= facts[i].observed && facts[i].source && facts[i].complete;
    if (source)
      emit.grade(CheckId::single_source,
                 "single_source.signal_complete",
                 true,
                 success(),
                 1,
                 1,
                 "every declared variant has actual completed full source, output and metadata "
                 "observations");
    else
      emit.pending(
          CheckId::single_source,
          "single_source.signal_map_required",
          "complete actual source/reference observations for every variant are still required");

    for (std::size_t i = 0; i < record.variant_count; ++i) {
      const std::size_t peer = record.variants[i].epoch_peer;
      if (peer == kNoSignalEvidenceIndex) continue;
      const SignalFacts& earlier = facts[peer];
      const SignalFacts& later = facts[i];
      if (!(earlier.observed && later.observed && earlier.source && later.source &&
            earlier.complete && later.complete))
        continue;
      // 125000000 ns = 0.125 s epoch shift.
      bool same = earlier.count == later.count && earlier.count == 4 &&
                  earlier.epoch <= INT64_MAX - 125000000 &&
                  later.epoch == earlier.epoch + 125000000 && earlier.run == later.run &&
                  earlier.scenario == later.scenario && earlier.receiver == later.receiver &&
                  earlier.block == later.block && earlier.first == later.first &&
                  earlier.scene == later.scene && earlier.provenance == later.provenance &&
                  earlier.rng.k0 == later.rng.k0 && earlier.rng.k1 == later.rng.k1;
      for (int window = 0; window < earlier.count && window < 4; ++window) {
        same &= earlier.tx_ids[window] == later.tx_ids[window] &&
                earlier.tx_ids[window] == earlier.nominal_ids[window] &&
                later.tx_ids[window] == later.nominal_ids[window] &&
                earlier.tx_ids[window] == earlier.device_ids[window] &&
                later.tx_ids[window] == later.device_ids[window] &&
                earlier.local_ids[window] == window && later.local_ids[window] == window &&
                earlier.tx_phase[window] == later.tx_phase[window] &&
                earlier.rx_phase[window] == later.rx_phase[window] &&
                earlier.tx_times[window] - later.tx_times[window] == 0.125 &&
                earlier.rx_times[window] - later.rx_times[window] == 0.125 &&
                earlier.device_tx[window] == earlier.tx_times[window] &&
                earlier.device_rx[window] == earlier.rx_times[window] &&
                later.device_tx[window] == later.tx_times[window] &&
                later.device_rx[window] == later.rx_times[window];
      }
      emit.grade(
          CheckId::time_identity,
          "time_identity.signal_epoch_pair",
          same,
          same ? success() : invalid("actual observed epoch, times, IDs or full key differ"),
          same ? 0 : 1,
          0,
          "two actual completed peers preserve physical time through exact integer epoch and "
          "opposite offset deltas");
      time |= same && source;
    }
    if (!time)
      emit.pending(CheckId::time_identity,
                   "time_identity.signal_peer_required",
                   "an actually observed complete physical epoch peer pair is still required");
    return {source, time};
  }

  bool grade_outputs(Harness& harness, Emitter& emit, CheckId area, const char* check) {
    if (!harness.variant.expected_count) {
      emit.pending(area, check, "case has no independent expected tensor");
      return false;
    }
    bool passed = true;
    for (std::size_t i = 0; i < harness.variant.expected_count; ++i) {
      const ExpectedTensor& expected = harness.variant.expected[i];
      if (scalar_marker(expected)) {
        ComplexRasterBlock actual{};
        std::memcpy(&actual, harness.output[expected.port].bytes.data(), sizeof(actual));
        need(validate(actual));
        passed &= grade_raster_scalars(actual, harness.definition, harness.variant, emit);
        continue;
      }
      Tensor& copied = harness.output[expected.port].copies[expected.tensor];
      const ComparisonResult result = compare(copied, expected);
      passed &= result.passed;
      emit.grade(
          area,
          check,
          result.passed,
          result.status,
          result.measured,
          result.expected,
          harness.definition.reference_rule ? harness.definition.reference_rule : result.rule);
      if (raster_source_reference(harness.definition, harness.variant, expected))
        emit.grade(CheckId::single_source,
                   "single_source.raster_source_array_shared",
                   result.passed,
                   result.status,
                   result.measured,
                   result.expected,
                   "shared observation of this independently compared public source-index, "
                   "transmission-ID, time or SRP tensor; no IQ or second reference");
    }
    return passed;
  }

  // Re-reports each numeric comparison under every reference area the case
  // names (power, polarization, phase spectra).
  void grade_reference_areas(Harness& harness, Emitter& emit) {
    for (const std::pair<CaseChecks, CheckId>& entry :
         {std::pair{kReferencePower, CheckId::power},
          std::pair{kReferencePolarization, CheckId::polarization},
          std::pair{kReferencePhaseSpectra, CheckId::phase_spectra}}) {
      if (!(harness.definition.checks & entry.first)) continue;
      bool compared = false;
      for (std::size_t i = 0; i < harness.variant.expected_count; ++i) {
        const ExpectedTensor& expected = harness.variant.expected[i];
        if (scalar_marker(expected)) continue;
        Tensor& copied = harness.output[expected.port].copies[expected.tensor];
        if (copied.dtype() != DType::f32 && copied.dtype() != DType::f64 &&
            copied.dtype() != DType::c64 && copied.dtype() != DType::c128)
          continue;
        const ComparisonResult result = compare(copied, expected);
        compared = true;
        emit.grade(entry.second,
                   "reference.same_numeric_observation",
                   result.passed,
                   result.status,
                   result.measured,
                   result.expected,
                   "predeclared named use of the same kit-owned numeric expected-tensor "
                   "comparison; not another independent observation");
      }
      if (!compared)
        emit.pending(entry.second,
                     "reference.numeric_tensor_required",
                     "named reference area has no completed numeric expected comparison");
    }
  }

  // Fixture pools, the counting allocator, the concurrent companion and the
  // actual prepared pool snapshot must together fit each budget.
  void grade_prepared_resources(Harness& harness, Emitter& emit) {
    const AllocatorCounts counted = harness.allocator.counts();
    emit.grade(CheckId::resources,
               "resources.fixture_allocator_setup_calls",
               counted.setup_allocations <= harness.definition.maximum_setup_allocations,
               success(),
               static_cast<double>(counted.setup_allocations),
               static_cast<double>(harness.definition.maximum_setup_allocations),
               "fixture CountingAllocator calls only; actual RunContext setup uses another "
               "allocator and is not counted here");
    emit.grade(CheckId::resources,
               "resources.fixture_allocator_execution_attempts",
               counted.execution_attempts == 0,
               success(),
               static_cast<double>(counted.execution_attempts),
               0,
               "no allocation attempt through the sealed ExecCtx CountingAllocator; "
               "cached or hidden allocator calls are outside this count");
    emit.grade(CheckId::resources,
               "resources.actual_prepared_pool_snapshot",
               harness.prepared_stats_valid,
               success(),
               harness.prepared_stats_valid ? 1 : 0,
               1,
               "all three actual prepared pool snapshots were obtained before setup sealed");

    // Index 0 is device, 1 pinned and 2 host throughout.
    const PoolStats fixture[] = {harness.device.stats(),
                                 harness.pinned.stats(),
                                 harness.host.stats()};
    const Harness* other = harness.concurrent_fixture.get();
    const PoolStats second[] = {other ? other->device.stats() : PoolStats{},
                                other ? other->pinned.stats() : PoolStats{},
                                other ? other->host.stats() : PoolStats{}};
    const std::size_t limits[] = {harness.options.device_budget_bytes,
                                  harness.options.pinned_budget_bytes,
                                  harness.options.host_budget_bytes};
    const char* names[] = {"resources.combined_device_requested_capacity",
                           "resources.combined_pinned_requested_capacity",
                           "resources.combined_host_requested_capacity"};
    for (std::size_t i = 0; i < 3; ++i) {
      const std::size_t counter = i == 0 ? harness.allocator.stats().reserved_bytes : 0;
      const std::size_t own = fixture[i].reserved_bytes;
      const std::size_t companion = second[i].reserved_bytes;
      const std::size_t companion_counter =
          i == 0 && other ? other->allocator.stats().reserved_bytes : 0;
      const std::size_t actual = harness.prepared_stats[i].reserved_bytes;
      // Subtract step by step so no sum can overflow.
      const bool fits = own <= limits[i] && counter <= limits[i] - own &&
                        companion <= limits[i] - own - counter &&
                        companion_counter <= limits[i] - own - counter - companion &&
                        actual <= limits[i] - own - counter - companion - companion_counter;
      emit.grade(CheckId::resources,
                 names[i],
                 harness.prepared_stats_valid && fits,
                 success(),
                 static_cast<double>(own) + static_cast<double>(counter) +
                     static_cast<double>(companion) + static_cast<double>(companion_counter) +
                     static_cast<double>(actual),
                 static_cast<double>(limits[i]),
                 "separate fixture/counter reservations plus the actual setup pool snapshot "
                 "fit the declared consumer ceiling; not a production single-pool claim");
    }

    // CUDA backend page counts are reported as observations only.
    const auto backend = [&](const char* name, const PoolStats& value) {
      emit.emit(CheckId::resources,
                name,
                EvidenceState::pending,
                failure(StatusCode::not_supported, "backend reservation is an observation"),
                static_cast<double>(value.cuda_reserved_bytes),
                static_cast<double>(value.cuda_used_bytes),
                "measured=CUDA backend reserved bytes; expected=CUDA backend used bytes; "
                "neither is added to requested capacity",
                value.cuda_stats_valid ? "backend counters available; no backend limit claimed"
                                       : "CUDA backend counters unavailable",
                false);
    };
    backend("resources.fixture_device_backend_bytes", fixture[0]);
    backend("resources.counting_allocator_backend_bytes", harness.allocator.stats());
    backend("resources.actual_prepared_backend_bytes", harness.prepared_stats[0]);
    if (other) {
      backend("resources.concurrent_fixture_device_backend_bytes", second[0]);
      backend("resources.concurrent_counting_allocator_backend_bytes", other->allocator.stats());
      const AllocatorCounts counts = other->allocator.counts();
      emit.grade(CheckId::resources,
                 "resources.concurrent_fixture_setup_calls",
                 counts.setup_allocations <= harness.definition.maximum_setup_allocations,
                 success(),
                 static_cast<double>(counts.setup_allocations),
                 static_cast<double>(harness.definition.maximum_setup_allocations),
                 "second fixture CountingAllocator setup calls only; the one actual model "
                 "setup uses its genuine prepared allocator and is not counted here");
      emit.grade(CheckId::resources,
                 "resources.concurrent_fixture_execution_attempts",
                 counts.execution_attempts == 0,
                 success(),
                 static_cast<double>(counts.execution_attempts),
                 0,
                 "second caller's sealed fixture CountingAllocator only; actual setup and "
                 "hidden allocations remain separate");
    }
    emit.pending(CheckId::resources,
                 "resources.actual_setup_call_counts",
                 "actual PreparedAllocator setup call counts and cold C++/parser/vendor heaps "
                 "are not observed by CountingAllocator; use separate process evidence",
                 false);
  }
}  // namespace curf::testing::detail
