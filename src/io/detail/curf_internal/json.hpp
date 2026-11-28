// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief A small JSON value with a strict RFC 8259 reader and a writer. Numbers keep their
 * literal text, so 64-bit integers such as seeds round-trip exactly, and doubles are written in
 * the shortest text that reads back to the same value.
 */
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace curf::internal {
  struct JsonMember;

  struct JsonValue {
    enum class Kind : std::uint8_t { null, boolean, number, string, array, object };

    Kind kind = Kind::null;
    bool boolean = false;
    double number = 0.0;
    std::string text;  // a string's value (UTF-8), or a number's literal
    std::vector<JsonValue> items;
    std::vector<JsonMember> members;  // in document order

    bool is(Kind other) const noexcept { return kind == other; }
    // The first member named `key` of an object; null when absent or not an object.
    const JsonValue* find(std::string_view key) const noexcept;
    // A number literal that is a decimal integer without sign, fraction or exponent.
    bool as_u64(std::uint64_t& value) const noexcept;

    // Builders. Doubles must be finite (JSON has no NaN or infinity).
    static JsonValue of_bool(bool value);
    static JsonValue of_double(double value);
    static JsonValue of_u64(std::uint64_t value);
    static JsonValue of_i64(std::int64_t value);
    static JsonValue of_string(std::string_view value);
    static JsonValue array();
    static JsonValue object();
    // Appends to an array or an object.
    JsonValue& push(JsonValue item);
    JsonValue& add(std::string key, JsonValue value);
  };

  // One object member: its key and its value.
  struct JsonMember {
    std::string first;
    JsonValue second;
  };

  // Parses one complete RFC 8259 document with arrays and objects nested at most `max_depth`
  // deep. Numbers follow the JSON grammar and must be finite as doubles; \u escapes, including
  // surrogate pairs, become UTF-8. False with "<what> at offset N" in `error` otherwise.
  bool parse_json(std::string_view source, JsonValue& value, std::string& error, int max_depth);

  // The document with two-space indentation and a final newline.
  std::string write_json(const JsonValue& value);

  // A number as "%.17g" text, which strtod reads back to the same double; "null" when the
  // value is not finite.
  std::string json_number(double value);
}  // namespace curf::internal
