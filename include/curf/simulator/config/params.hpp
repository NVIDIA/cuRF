// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Parameter accessors, literal value builders and schema text for plug-in authors.
 *
 * A model or stage constructor reads its Params with these accessors. They
 * throw ParamError on a missing or malformed value; the factory helpers in
 * curf/simulator/runtime/factory.hpp turn it into an invalid_argument Status. Header
 * only, so the exception never leaves the plug-in's own library.
 */
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <curf/simulator/config/schema.hpp>
#include <string_view>

namespace curf {
  /** A missing or malformed parameter; `message` is static text. */
  struct ParamError {
    const char* message;
  };

  /** Throws ParamError{message} unless `condition` holds; `message` must be static text. */
  inline void require(bool condition, const char* message) {
    if (!condition) throw ParamError{message};
  }

  /**
   * Schema text such as a field name or description; borrows `text`. The text
   * must outlive the schema; a string literal always does.
   */
  constexpr ParamString param_string(std::string_view text) noexcept {
    return {text.data(), text.size()};
  }

  /** Integer literal for schema defaults, bounds and enumerations. */
  constexpr Params integer_value(std::int64_t value) noexcept {
    Params result{};
    result.kind = ParamKind::integer;
    result.value.integer = value;
    return result;
  }

  /** Real literal for schema defaults, bounds and enumerations. */
  constexpr Params real_value(double value) noexcept {
    Params result{};
    result.kind = ParamKind::real;
    result.value.real = value;
    return result;
  }

  /** Boolean literal for schema defaults and enumerations. */
  constexpr Params boolean_value(bool value) noexcept {
    Params result{};
    result.kind = ParamKind::boolean;
    result.value.boolean = value;
    return result;
  }

  /**
   * String literal for schema defaults and enumerations; borrows `text`. The
   * text must outlive the schema; a string literal always does.
   */
  constexpr Params string_value(std::string_view text) noexcept {
    Params result{};
    result.kind = ParamKind::string;
    result.value.string = param_string(text);
    return result;
  }

  /** Compares length-delimited parameter text; no NUL terminator is required. */
  inline bool equal(ParamString text, std::string_view expected) noexcept {
    return text.size == expected.size() &&
           (!text.size || (text.data && std::memcmp(text.data, expected.data(), text.size) == 0));
  }

  /**
   * Borrows an optional object field, or null when absent; the Params must
   * outlive its use. Throws ParamError when `object` is not an object.
   */
  inline const Params* find(const Params& object, std::string_view name) {
    require(object.kind == ParamKind::object, "parameters must be an object");
    for (std::size_t i = 0; i < object.value.object.size; ++i)
      if (equal(object.value.object.data[i].name, name)) return &object.value.object.data[i].value;
    return nullptr;
  }

  /** Like find, but a field set to null counts as absent. */
  inline const Params* find_present(const Params& object, std::string_view name) {
    const Params* value = find(object, name);
    return value && value->kind != ParamKind::null ? value : nullptr;
  }

  /** A required field (a null value counts as present); throws ParamError when absent. */
  inline const Params& get(const Params& object, std::string_view name) {
    const Params* value = find(object, name);
    require(value != nullptr, "required parameter is absent");
    return *value;
  }

  /**
   * A finite real or integer as double; throws ParamError for other kinds or a
   * non-finite value.
   */
  inline double number(const Params& value) {
    require(value.kind == ParamKind::real || value.kind == ParamKind::integer,
            "parameter must be a number");
    const double result =
        value.kind == ParamKind::real ? value.value.real : static_cast<double>(value.value.integer);
    require(std::isfinite(result), "numeric parameter must be finite");
    return result;
  }

  /** number() of an optional field, or `fallback` when absent. */
  inline double real(const Params& object, std::string_view name, double fallback) {
    const Params* value = find(object, name);
    return value ? number(*value) : fallback;
  }

  /**
   * Exact signed IDs and counts, never converted through double; throws
   * ParamError unless `value` is an integer.
   */
  inline std::int64_t integer(const Params& value) {
    require(value.kind == ParamKind::integer, "parameter must be an exact integer");
    return value.value.integer;
  }

  /** integer() of an optional field, or `fallback` when absent. */
  inline std::int64_t integer(const Params& object, std::string_view name, std::int64_t fallback) {
    const Params* value = find(object, name);
    return value ? integer(*value) : fallback;
  }

  /**
   * An optional boolean field, or `fallback` when absent; throws ParamError for
   * numbers and strings in place of a boolean.
   */
  inline bool boolean(const Params& object, std::string_view name, bool fallback = false) {
    const Params* value = find(object, name);
    if (!value) return fallback;
    require(value->kind == ParamKind::boolean, "parameter must be boolean");
    return value->value.boolean;
  }

  /** Borrows string text; throws ParamError for other kinds. */
  inline ParamString text(const Params& value) {
    require(value.kind == ParamKind::string, "parameter must be text");
    return value.value.string;
  }

  /**
   * Borrows a list with minimum..maximum items; a nonempty list has storage.
   * Throws ParamError otherwise.
   */
  inline ParamList list(const Params& value, std::size_t minimum, std::size_t maximum) {
    require(value.kind == ParamKind::list && value.value.list.size >= minimum &&
                value.value.list.size <= maximum &&
                (!value.value.list.size || value.value.list.data),
            "parameter list length is unsupported");
    return value.value.list;
  }

  /** A finite Cartesian [x, y, z] row with exactly three values. */
  inline std::array<double, 3> vector3(const Params& value) {
    const ParamList values = list(value, 3, 3);
    return {number(values.data[0]), number(values.data[1]), number(values.data[2])};
  }

  /**
   * A quaternion [w, x, y, z]; absent means identity. A norm within 1e-3 of 1
   * is accepted and the result is scaled to unit norm, so a value typed to a
   * few digits is usable. A value already unit to 1e-12 is returned as given.
   * Throws ParamError otherwise.
   */
  inline std::array<double, 4> quaternion(const Params* value) {
    if (!value) return {1, 0, 0, 0};
    const ParamList values = list(*value, 4, 4);
    std::array<double, 4> result{};
    double norm_squared = 0;
    for (std::size_t i = 0; i < 4; ++i) {
      result[i] = number(values.data[i]);
      norm_squared += result[i] * result[i];
    }
    const double norm = std::sqrt(norm_squared);
    require(std::abs(norm - 1) <= 1e-3, "attitude quaternion norm must be within 1e-3 of 1");
    if (std::abs(norm_squared - 1) > 1e-12)
      for (double& component : result) component /= norm;
    return result;
  }
}  // namespace curf
