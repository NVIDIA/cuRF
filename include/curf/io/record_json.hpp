// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief JSON serialization of block headers and receive controls for writers.
 *
 * The signal, detection and block writers record the same headers, so they
 * share one bounded JSON builder and one field order: each header's fields in
 * declaration order, reserved bytes included, so a record reads back exactly.
 */
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <curf/contracts/data.hpp>
#include <curf/simulation/radio/receive_control.hpp>
#include <string_view>

namespace curf::radio {
  /** JSON builder over a borrowed fixed buffer. An overflow or a value JSON
   * cannot hold clears valid for good, and the caller then refuses the record.
   * Numbers use the classic locale; doubles keep 17 significant digits, so
   * they round-trip exactly.
   */
  struct JsonBuffer {
    char* data;
    /** Buffer size and bytes written so far, in bytes; no terminating NUL is written. */
    std::size_t capacity, used = 0;
    bool valid = true;

    /** Append `value` only if the whole fragment fits; otherwise clear valid. */
    void add(std::string_view value) noexcept {
      if (!valid || value.size() > capacity - used) {
        valid = false;
        return;
      }
      std::memcpy(data + used, value.data(), value.size());
      used += value.size();
    }

    /** Append `value` quoted, escaping quotes, backslashes and control bytes. */
    void quote(std::string_view value) noexcept {
      add("\"");
      static constexpr char digits[] = "0123456789abcdef";
      for (const char c : value) {
        const auto byte = static_cast<unsigned char>(c);
        if (c == '"' || c == '\\') {
          const char escaped[] = {'\\', c};
          add({escaped, 2});
        } else if (byte < 0x20) {
          const char escaped[] = {'\\', 'u', '0', '0', digits[byte >> 4], digits[byte & 15]};
          add({escaped, 6});
        } else
          add({&c, 1});
      }
      add("\"");
    }

    /**
     * Quote a NUL-terminated string from a fixed array of `count` bytes; an
     * unterminated one invalidates the record.
     */
    void bounded_text(const char* value, std::size_t count) noexcept {
      const char* end = static_cast<const char*>(std::memchr(value, 0, count));
      if (!end) {
        valid = false;
        return;
      }
      quote({value, static_cast<std::size_t>(end - value)});
    }

    /** Append a signed decimal integer. */
    void integer(std::int64_t value) noexcept {
      char buffer[32];
      const int count =
          std::snprintf(buffer, sizeof(buffer), "%lld", static_cast<long long>(value));
      if (count < 0 || static_cast<std::size_t>(count) >= sizeof(buffer)) {
        valid = false;
        return;
      }
      add({buffer, static_cast<std::size_t>(count)});
    }

    /** Append an unsigned decimal integer. */
    void unsigned_integer(std::uint64_t value) noexcept {
      char buffer[32];
      const int count =
          std::snprintf(buffer, sizeof(buffer), "%llu", static_cast<unsigned long long>(value));
      if (count < 0 || static_cast<std::size_t>(count) >= sizeof(buffer)) {
        valid = false;
        return;
      }
      add({buffer, static_cast<std::size_t>(count)});
    }

    /**
     * Append a finite double with 17 significant digits. With absent_nan a NaN
     * becomes null; any other nonfinite value invalidates the record.
     */
    void real(double value, bool absent_nan = false) noexcept {
      if (absent_nan && std::isnan(value)) {
        add("null");
        return;
      }
      if (!std::isfinite(value)) {
        valid = false;
        return;
      }
      char buffer[64];
      const int count = std::snprintf(buffer, sizeof(buffer), "%.17g", value);
      if (count < 0 || static_cast<std::size_t>(count) >= sizeof(buffer)) {
        valid = false;
        return;
      }
      add({buffer, static_cast<std::size_t>(count)});
    }

    /** Append true or false. */
    void boolean(bool value) noexcept { add(value ? "true" : "false"); }

    /** Write the quoted key and a colon; the caller writes the value next. */
    void key(const char* value) noexcept {
      quote(value);
      add(":");
    }

    /** Append `count` doubles as a JSON array, each as real() writes it. */
    void vector(const double* values, std::size_t count) noexcept {
      add("[");
      for (std::size_t i = 0; i < count; ++i) {
        if (i) add(",");
        real(values[i]);
      }
      add("]");
    }

    /** Append a fixed ABI byte array in full, reserved bytes included. */
    template <std::size_t N>
    void bytes(const std::uint8_t (&values)[N]) noexcept {
      add("[");
      for (std::size_t i = 0; i < N; ++i) {
        if (i) add(",");
        unsigned_integer(values[i]);
      }
      add("]");
    }
  };

  /** Append a contract ID as {"id", "major", "minor"}. */
  inline void contract_json(JsonBuffer& json, ContractId id) noexcept {
    json.add("{\"id\":");
    json.unsigned_integer(id.id);
    json.add(",\"major\":");
    json.unsigned_integer(id.major);
    json.add(",\"minor\":");
    json.unsigned_integer(id.minor);
    json.add("}");
  }

  /** Append every BlockHeader field in declaration order, reserved bytes included. */
  inline void block_header_json(JsonBuffer& json, const BlockHeader& header) noexcept {
    json.add("{\"contract\":");
    contract_json(json, header.contract);
    json.add(",\"run_id\":");
    json.unsigned_integer(header.run_id);
    json.add(",\"scenario_id\":");
    json.unsigned_integer(header.scenario_id);
    json.add(",\"receiver_id\":");
    json.unsigned_integer(header.receiver_id);
    json.add(",\"presence\":");
    json.unsigned_integer(header.presence);
    json.add(",\"block_index\":");
    json.integer(header.block_index);
    json.add(",\"window_begin\":");
    json.integer(header.window_begin);
    json.add(",\"window_count\":");
    json.integer(header.window_count);
    json.add(",\"tx_count\":");
    json.integer(header.tx_count);
    json.add(",\"reserved0\":");
    json.unsigned_integer(header.reserved0);
    json.add(",\"epoch\":{\"gps_ns\":");
    json.integer(header.epoch.gps_ns);
    json.add("},\"scene_version\":");
    json.unsigned_integer(header.scene_version);
    json.add(",\"provenance_hash\":");
    json.unsigned_integer(header.provenance_hash);
    json.add(",\"reserved\":");
    json.bytes(header.reserved);
    json.add("}");
  }

  /**
   * Append every SignalBlockHeader field in declaration order, reserved bytes
   * included; a NaN nesz_m2 is written as null. With receive controls active,
   * noise_power is the unblanked variance.
   */
  inline void signal_header_json(JsonBuffer& json, const SignalBlockHeader& header) noexcept {
    json.add("{\"contract\":");
    contract_json(json, header.contract);
    json.add(",\"block_index\":");
    json.unsigned_integer(header.block_index);
    json.add(",\"receiver_id\":");
    json.unsigned_integer(header.receiver_id);
    json.add(",\"domain\":");
    json.unsigned_integer(static_cast<unsigned>(header.domain));
    json.add(",\"unit\":");
    json.unsigned_integer(static_cast<unsigned>(header.unit));
    json.add(",\"dtype\":");
    json.unsigned_integer(static_cast<unsigned>(header.dtype));
    json.add(",\"window_order\":");
    json.unsigned_integer(static_cast<unsigned>(header.window_order));
    json.add(",\"n_ch\":");
    json.integer(header.n_ch);
    json.add(",\"n_win\":");
    json.integer(header.n_win);
    json.add(",\"n_samp\":");
    json.integer(header.n_samp);
    json.add(",\"reserved1\":");
    json.unsigned_integer(header.reserved1);
    json.add(",\"axis0\":");
    json.real(header.axis0);
    json.add(",\"axis_step\":");
    json.real(header.axis_step);
    json.add(",\"noise_power\":");
    json.real(header.noise_power);
    json.add(",\"nesz_m2\":");
    json.real(header.nesz_m2, true);
    json.add(",\"cal_constant\":");
    json.real(header.cal_constant);
    json.add(",\"phase_sgn\":");
    json.integer(header.phase_sgn);
    json.add(",\"reserved0\":");
    json.bytes(header.reserved0);
    json.add(",\"chirps_per_loop\":");
    json.unsigned_integer(header.chirps_per_loop);
    json.add(",\"loops\":");
    json.unsigned_integer(header.loops);
    json.add(",\"reserved\":");
    json.bytes(header.reserved);
    json.add("}");
  }

  /** The composition-time description of a written signal stream: its domain,
   * unit, dtype, noise power, noise bandwidth, sample rate, quantization step
   * and noise properties after every receiver effect. Both signal writers
   * record this one object.
   */
  inline void signal_description_json(JsonBuffer& json, const SignalDescription& signal) noexcept {
    json.add("{\"version\":1,\"domain\":");
    json.quote(signal.domain == Domain::fast_time   ? "fast_time"
               : signal.domain == Domain::dechirped ? "dechirped"
                                                    : "fd_stepped");
    json.add(",\"unit\":");
    json.unsigned_integer(static_cast<std::uint64_t>(signal.unit));
    json.add(",\"dtype\":");
    json.unsigned_integer(static_cast<std::uint64_t>(signal.dtype));
    json.add(",\"noise_power\":");
    json.real(signal.noise_power);
    json.add(",\"noise_bandwidth_hz\":");
    json.real(signal.noise_bandwidth_hz);
    json.add(",\"sample_rate_hz\":");
    json.real(signal.sample_rate_hz);
    json.add(",\"quantization_step\":");
    json.real(signal.quantization_step);
    json.add(",\"proper_noise\":");
    json.boolean(signal.proper_noise);
    json.add(",\"complex_linear\":");
    json.boolean(signal.complex_linear);
    json.add(",\"dc_free\":");
    json.boolean(signal.dc_free);
    json.add(",\"truth_reference\":\"peak_receiver_input_before_receiver_effects\"}");
  }

  /** The receive gate and blank intervals of a described signal with the rule
   * that maps them to samples. Times are relative to the receive-window
   * reference of the domain: the LO start for dechirped IQ, the receive time
   * otherwise. noise_power covers every unblanked sample, including those
   * behind a closed gate; hard-blanked zeros are not averaged in.
   */
  inline void receive_controls_json(JsonBuffer& json, const SignalDescription& signal) noexcept {
    json.add("{\"receive_gate_s\":");
    if (signal.gate_enabled) {
      const double gate_s[] = {signal.gate_s.begin_s, signal.gate_s.end_s};
      json.vector(gate_s, 2);
    } else
      json.add("null");
    json.add(",\"blank_intervals_s\":[");
    for (std::size_t i = 0; i < signal.blank_count; ++i) {
      if (i) json.add(",");
      const TimeInterval interval = signal.blanks_s[i];
      const double interval_s[] = {interval.begin_s, interval.end_s};
      json.vector(interval_s, 2);
    }
    json.add("],\"half_open\":true,\"time_reference\":");
    json.quote(signal.domain == Domain::dechirped ? "lo_start" : "RcvTime");
    json.add(
        ",\"sample_time\":\"axis0 + sample * axis_step\","
        "\"time_arithmetic\":\"binary64_multiply_then_add_round_to_nearest\","
        "\"noise_power_scope\":\"unblanked\",\"gate_closed_retains_noise\":true,"
        "\"blanked_noise_power\":0,\"proper_noise\":");
    json.boolean(signal.proper_noise);
    json.add("}");
  }
}  // namespace curf::radio
