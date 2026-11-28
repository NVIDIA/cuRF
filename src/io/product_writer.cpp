// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <curf/contracts/validation.hpp>
#include <curf/core/diagnostics.hpp>
#include <curf/core/tensor.hpp>
#include <curf/io/product_writer.hpp>
#include <curf/simulation/interfaces.hpp>
#include <utility>
namespace curf::io {
  namespace {
    void axis_json(radio::JsonBuffer& json,
                   const char* key,
                   double start,
                   double step,
                   std::int64_t count) noexcept {
      json.key(key);
      json.add("{\"start\":");
      json.real(start);
      json.add(",\"step\":");
      json.real(step);
      json.add(",\"count\":");
      json.integer(count);
      json.add("}");
    }

    // A window record as JSON: null when no stage reported it; otherwise its
    // family, that family's parameters and its gains (ENBW null when the
    // weights sum to zero).
    void taper_json(radio::JsonBuffer& json, const TaperRecord& record) noexcept {
      if (record.family == TaperFamily::unreported) {
        json.add("null");
        return;
      }
      json.add("{\"family\":");
      json.quote(taper_family_name(record.family));
      if (record.family == TaperFamily::taylor) {
        json.add(",\"nbar\":");
        json.integer(record.nbar);
      }
      if (record.family == TaperFamily::taylor || record.family == TaperFamily::chebyshev) {
        json.add(",\"sidelobe_db\":");
        json.real(record.sidelobe_db);
      }
      if (record.family == TaperFamily::kaiser) {
        json.add(",\"beta\":");
        json.real(record.beta);
      }
      json.add(",\"coherent_gain\":");
      json.real(record.coherent_gain);
      json.add(",\"enbw_bins\":");
      json.real(record.enbw_bins, true);
      json.add("}");
    }

    // The sizes behind a frame cap refusal go to the log; a Status holds
    // static text only.
    void frame_limit_detail(const char* writer, std::size_t bytes, std::size_t cap) noexcept {
      char detail[256];
      std::snprintf(detail,
                    sizeof(detail),
                    "%s frame needs %zu bytes; the %s writer's max_frame_bytes is %zu",
                    writer,
                    bytes,
                    writer,
                    cap);
      log(LogLevel::error, detail);
    }
    constexpr const char* kDdmDescriptionFile = "ddm-collection.json";
    constexpr const char* kDdmPhaseFile = "ddm-phase-codes.f64le";

    void array_json(radio::JsonBuffer& json, std::span<const double> values) noexcept {
      json.add("[");
      for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) json.add(",");
        json.real(values[i]);
      }
      json.add("]");
    }

    template <class Antenna>
    void offsets_json(radio::JsonBuffer& json, const TensorView& table) noexcept {
      const auto* rows = static_cast<const std::byte*>(table.data);
      const std::int64_t count = table.rank ? table.shape[0] : 1;
      json.add("[");
      for (std::int64_t i = 0; i < count; ++i) {
        Antenna antenna{};
        if (table.rank) std::memcpy(&antenna, rows + i * sizeof(Antenna), sizeof(Antenna));
        if (i) json.add(",");
        array_json(json, antenna.phase_center_body);
      }
      json.add("]");
    }
  }  // namespace

  Status write_ddm_description(OutputDirectory& output,
                               const DdmCodeDescription& code,
                               const PulseBlock& pulse,
                               std::span<char> storage) noexcept {
    if (!is_ok(output.fault())) return output.fault();
    if (code.num_tx != transmitters_per_ramp(pulse) || code.first_ramp_id < 0 || code.ramps < 1 ||
        (code.ramps_per_code != 1 && code.ramps_per_code != 2) ||
        code.ramps % code.ramps_per_code != 0)
      return output.fail(invalid("DDM description differs from the capture"));
    const auto num_tx = static_cast<std::size_t>(code.num_tx);
    const auto codes_per_tx = static_cast<std::size_t>(code.ramps / code.ramps_per_code);
    const bool linear = !code.doppler_offsets.empty();
    if (linear ? (code.doppler_offsets.size() != num_tx ||
                  (!code.initial_phase_rad.empty() && code.initial_phase_rad.size() != num_tx) ||
                  !code.phase_codes_rad.empty())
               : (!code.initial_phase_rad.empty() ||
                  code.phase_codes_rad.size() / codes_per_tx != num_tx ||
                  code.phase_codes_rad.size() % codes_per_tx != 0))
      return output.fail(invalid("DDM code table shape differs from the collection"));
    if (!std::ranges::all_of(code.doppler_offsets, [](double offset) {
          return std::isfinite(offset) && offset >= 0 && offset < 1;
        }))
      return output.fail(invalid("DDM offsets must be finite cycles per code sample in [0, 1)"));
    const auto phases = linear ? code.initial_phase_rad : code.phase_codes_rad;
    if (!std::ranges::all_of(phases, [](double phase) { return std::isfinite(phase); }))
      return output.fail(invalid("DDM phase angles must be finite"));

    radio::JsonBuffer json{storage.data(), storage.size()};
    json.add(R"({"schema":1,"mode":)");
    json.quote(linear ? "linear" : "nonlinear");
    json.add(R"(,"num_tx":)");
    json.integer(code.num_tx);
    json.add(R"(,"ramps":)");
    json.integer(code.ramps);
    json.add(R"(,"ramps_per_code":)");
    json.integer(code.ramps_per_code);
    json.add(R"(,"first_ramp_id":)");
    json.integer(code.first_ramp_id);
    json.add(R"(,"native_iq":"lo_times_conjugate_rx","native_code_phase_sign":-1)");
    if (linear) {
      json.add(R"(,"doppler_offsets":)");
      array_json(json, code.doppler_offsets);
      json.add(R"(,"initial_phase_rad":)");
      array_json(json, code.initial_phase_rad);
    } else {
      json.add(R"(,"phase_codes_rad":{"file":)");
      json.quote(kDdmPhaseFile);
      json.add(R"(,"dtype":"<f8","shape":[)");
      json.integer(code.num_tx);
      json.add(",");
      json.integer(code.ramps / code.ramps_per_code);
      json.add("]}");
    }
    json.add(R"(,"tx_offsets_body_m":)");
    offsets_json<TxAntennaInfo>(json, pulse.tx_antennas);
    json.add(R"(,"rx_offsets_body_m":)");
    offsets_json<ChannelInfo>(json, pulse.channels);
    json.add("}\n");
    if (!json.valid)
      return output.fail(work_limit("DDM description exceeds writer metadata budget"));
    if (!linear) {
      const Status status = output.write_file(kDdmPhaseFile,
                                              code.phase_codes_rad.data(),
                                              code.phase_codes_rad.size_bytes());
      if (!is_ok(status)) return status;
    }
    return output.write_file(kDdmDescriptionFile, storage.data(), json.used);
  }

  Status write_signal_record(OutputDirectory& output_,
                             const BlockHeader* block_header,
                             const SignalBlock& signal,
                             std::size_t maximum_frame_bytes_,
                             std::span<char> row_storage_,
                             bool described_,
                             const SignalDescription& signal_,
                             bool ddm) noexcept {
    if (!is_ok(output_.fault())) return output_.fault();
    if (!block_header) return output_.fail(invalid("writer block header is absent"));
    Status status = validate(*block_header, kPulseBlockId);
    if (!is_ok(status)) return output_.fail(status);
    if (signal.header.dtype != DType::c64 || signal.data.device_id != -1 ||
        (signal.data.device != Device::host && signal.data.device != Device::host_pinned))
      return output_.fail(invalid("signal writer requires runtime host copy of c64 input"));
    status = validate(signal);
    if (!is_ok(status)) return output_.fail(status);
    if (std::cmp_not_equal(signal.header.block_index, block_header->block_index) ||
        signal.header.receiver_id != block_header->receiver_id ||
        signal.header.n_win != block_header->window_count)
      return output_.fail(invalid("signal writer block identity differs"));
    TensorLayout layout;
    status = dense_layout(signal.data.dtype, {signal.data.shape, signal.data.rank}, layout);
    if (!is_ok(status)) return output_.fail(status);
    if (layout.bytes > maximum_frame_bytes_) {
      frame_limit_detail("signal", layout.bytes, maximum_frame_bytes_);
      return output_.fail(failure(StatusCode::work_limit,
                                  "signal frame exceeds writer byte limit: raise the signal "
                                  "writer's max_frame_bytes stage parameter, or leave it out "
                                  "to size it from the input"));
    }
    if (described_ &&
        (signal.header.domain != signal_.domain || signal.header.unit != signal_.unit ||
         signal.header.noise_power != signal_.noise_power))
      return output_.fail(invalid("signal writer block differs from its described signal"));

    std::string filename;
    try {
      filename = "block-" + std::to_string(block_header->block_index) + ".c64";
    } catch (...) {
      return output_.fail(failure(StatusCode::out_of_memory, "signal filename allocation failed"));
    }
    const SignalBlockHeader& header = signal.header;
    radio::JsonBuffer json{row_storage_.data(), row_storage_.size()};
    json.add(R"({"schema":1,"file":)");
    json.quote(filename);
    json.add(R"(,"dtype":"<c8","shape":[)");
    json.integer(header.n_ch);
    json.add(",");
    json.integer(header.n_win);
    json.add(",");
    json.integer(header.n_samp);
    json.add("],\"element_strides\":[");
    json.integer(layout.strides[0]);
    json.add(",");
    json.integer(layout.strides[1]);
    json.add(",");
    json.integer(layout.strides[2]);
    json.add("],\"payload_bytes\":");
    json.unsigned_integer(layout.bytes);
    json.add(R"(,"byte_order":"little","block_header":)");
    radio::block_header_json(json, *block_header);
    json.add(",\"signal_header\":");
    radio::signal_header_json(json, header);
    if (described_) {
      json.add(",\"signal_description\":");
      radio::signal_description_json(json, signal_);
    }
    if (described_ && (signal_.gate_enabled || signal_.blank_count)) {
      json.add(",\"receive_controls\":");
      radio::receive_controls_json(json, signal_);
    }
    if (ddm) {
      json.add(R"(,"ddm_metadata":)");
      json.quote(kDdmDescriptionFile);
    }
    json.add("}\n");
    // Check the budget before the sample file is created.
    if (!json.valid)
      return output_.fail(failure(StatusCode::work_limit, "signal metadata exceeds writer budget"));

    status = output_.write_file(filename, signal.data.data, layout.bytes);
    if (is_ok(status)) status = output_.append_row(json);
    return status;
  }
  Status write_detection_record(OutputDirectory& output_,
                                const BlockHeader* block_header,
                                const DetectionMapBlock& frame,
                                const MapAxes& axes_,
                                std::size_t maximum_bytes_,
                                std::span<char> row_storage_) noexcept {
    if (!is_ok(output_.fault())) return output_.fault();
    if (!block_header) return output_.fail(invalid("writer block header is absent"));
    Status status = validate(*block_header, kPulseBlockId);
    if (!is_ok(status)) return output_.fail(status);
    const TensorView* maps[] = {&frame.rdmap,
                                &frame.power,
                                &frame.noise_estimate,
                                &frame.rdmap_detects};
    for (std::size_t i = 0; i < 4; ++i) {
      const TensorView& map = *maps[i];
      if ((map.device != Device::host && map.device != Device::host_pinned) ||
          map.device_id != -1 || map.dtype != (i ? DType::f32 : DType::c64))
        return output_.fail(invalid("detection writer requires all four runtime host copies"));
    }
    status = validate(frame, ContractLocation::host_export);
    if (!is_ok(status)) return output_.fail(status);
    if (frame.header.presence != kDetectionMapsPresent ||
        !same_acquisition(frame.header, *block_header))
      return output_.fail(invalid("detection writer block identity or presence differs"));

    std::array<TensorLayout, 4> layouts{};
    std::size_t total_bytes = 0;
    bool over = false;
    for (std::size_t i = 0; i < 4; ++i) {
      status = dense_layout(maps[i]->dtype, {maps[i]->shape, maps[i]->rank}, layouts[i]);
      if (!is_ok(status)) return output_.fail(status);
      over = over || layouts[i].bytes > maximum_bytes_ - std::min(total_bytes, maximum_bytes_);
      total_bytes =
          layouts[i].bytes > SIZE_MAX - total_bytes ? SIZE_MAX : total_bytes + layouts[i].bytes;
    }
    if (over) {
      frame_limit_detail("detection", total_bytes, maximum_bytes_);
      return output_.fail(failure(StatusCode::work_limit,
                                  "detection frame byte limit exceeded: raise the detection "
                                  "writer's max_frame_bytes stage parameter, or leave it out "
                                  "to size it from the input"));
    }

    // Axes are affine in the stored bin index: range_origin + r*dr and
    // (d - zero_bin)*dd. The velocity step keeps its upstream sign; maps are
    // never shifted, reordered or conjugated here.
    const std::int64_t doppler_bins = frame.rdmap.shape[1], range_bins = frame.rdmap.shape[2],
                       zero_bin = axes_.doppler_zero_bin;
    const double range_origin_m = axes_.range_origin_m, range_step_m = axes_.range_bin_spacing_m,
                 doppler_step_hz = axes_.doppler_bin_spacing_hz,
                 velocity_step_mps = axes_.velocity_bin_spacing_mps;
    if (!std::isfinite(range_origin_m + double(range_bins - 1) * range_step_m))
      return output_.fail(invalid("detection range axis overflows"));
    if (doppler_bins <= 0 || range_bins <= 0 || zero_bin >= doppler_bins ||
        !std::isfinite(double(zero_bin) * doppler_step_hz) ||
        !std::isfinite(double(zero_bin) * velocity_step_mps) ||
        !std::isfinite(double(range_bins - 1) * range_step_m) ||
        !std::isfinite(double(doppler_bins - 1 - zero_bin) * doppler_step_hz) ||
        !std::isfinite(double(doppler_bins - 1 - zero_bin) * velocity_step_mps))
      return output_.fail(invalid("detection axes overflow or zero bin differs"));

    constexpr const char* roles[] = {"rdmap", "power", "noise_estimate", "rdmap_detects"};
    std::array<std::string, 4> files;
    try {
      for (std::size_t i = 0; i < 4; ++i)
        files[i] = "block-" + std::to_string(block_header->block_index) + "-" + roles[i] +
                   (i ? ".f32" : ".c64");
    } catch (...) {
      return output_.fail(failure(StatusCode::out_of_memory, "detection record allocation failed"));
    }
    for (std::size_t i = 0; i < 4; ++i) {
      status = output_.write_file(files[i], maps[i]->data, layouts[i].bytes);
      if (!is_ok(status)) return status;
    }

    // tnow is an opaque caller clock: a nonfinite value becomes null, and
    // tnow_bits always keeps the raw 64-bit pattern.
    radio::JsonBuffer json{row_storage_.data(), row_storage_.size()};
    json.add(R"({"schema":1,"doppler_zero_bin":)");
    json.integer(zero_bin);
    json.add(",\"shape\":[");
    json.integer(frame.rdmap.shape[0]);
    json.add(",");
    json.integer(doppler_bins);
    json.add(",");
    json.integer(range_bins);
    json.add("],\"block_header\":");
    radio::block_header_json(json, frame.header);
    json.add(",\"tnow\":");
    if (std::isfinite(frame.tnow))
      json.real(frame.tnow);
    else
      json.add("null");
    char tnow_bits[17];
    std::snprintf(tnow_bits,
                  sizeof(tnow_bits),
                  "%016llx",
                  static_cast<unsigned long long>(std::bit_cast<std::uint64_t>(frame.tnow)));
    json.add(",\"tnow_bits\":");
    json.quote(tnow_bits);
    json.add(",\"policy\":");
    json.quote(frame.policy == DetectionMapPolicy::strict ? "strict" : "inclusive");
    // Every row carries both window records; null when no stage reported one.
    json.add(",\"doppler_window\":");
    taper_json(json, frame.doppler_window);
    json.add(",\"range_taper\":");
    taper_json(json, frame.range_taper);
    // Bistatic maps measure the range sum and the range-rate sum.
    const bool bistatic = axes_.geometry == LinkGeometry::bistatic;
    json.add(",\"axes\":{");
    axis_json(json, bistatic ? "range_sum_m" : "range_m", range_origin_m, range_step_m, range_bins);
    json.add(",");
    axis_json(json,
              "doppler_hz",
              -double(zero_bin) * doppler_step_hz,
              doppler_step_hz,
              doppler_bins);
    json.add(",");
    axis_json(json,
              bistatic ? "range_rate_sum_m_s" : "velocity_mps",
              -double(zero_bin) * velocity_step_mps,
              velocity_step_mps,
              doppler_bins);
    json.add("},\"files\":{");
    for (std::size_t i = 0; i < 4; ++i) {
      if (i) json.add(",");
      json.key(roles[i]);
      json.add("{\"file\":");
      json.quote(files[i]);
      json.add(",\"dtype\":");
      json.quote(i ? "<f4" : "<c8");
      json.add(",\"bytes\":");
      json.unsigned_integer(layouts[i].bytes);
      json.add("}");
    }
    json.add("}}\n");
    if (!json.valid) return output_.fail(invalid("detection record exceeds its row bound"));
    return output_.append_row(json);
  }
}  // namespace curf::io
