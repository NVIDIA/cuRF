// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Checked scenario value reads and unknown-key rejection.
 */
#include "reader.hpp"

#include <cmath>

namespace curf::scenario_detail {
  void reject(const std::string& path, const std::string& message) {
    throw ScenarioError(path, message);
  }

  namespace {
    std::string_view view(ParamString value) { return {value.data, value.size}; }
  }  // namespace

  double number_value(const Params& value, const std::string& path) {
    double result = 0;
    if (value.kind == ParamKind::real)
      result = value.value.real;
    else if (value.kind == ParamKind::integer)
      result = static_cast<double>(value.value.integer);
    else
      reject(path, "expected a number");
    if (!std::isfinite(result)) reject(path, "expected a finite number");
    return result;
  }

  std::int64_t integer_value(const Params& value, const std::string& path) {
    if (value.kind != ParamKind::integer) reject(path, "expected an integer");
    return value.value.integer;
  }

  std::string text_value(const Params& value, const std::string& path) {
    if (value.kind != ParamKind::string) reject(path, "expected a string");
    return std::string(view(value.value.string));
  }

  bool boolean_value(const Params& value, const std::string& path) {
    if (value.kind != ParamKind::boolean) reject(path, "expected true or false");
    return value.value.boolean;
  }

  ParamList list_value(const Params& value, const std::string& path) {
    if (value.kind != ParamKind::list) reject(path, "expected a list");
    return value.value.list;
  }

  Vector3 vector3_value(const Params& value, const std::string& path) {
    const ParamList items = list_value(value, path);
    if (items.size != 3) reject(path, "expected three numbers");
    Vector3 result{};
    for (std::size_t i = 0; i < 3; ++i)
      result[i] = number_value(items.data[i], path + "[" + std::to_string(i) + "]");
    return result;
  }

  Reader::Reader(const Params& value, std::string path) : path_(std::move(path)) {
    if (value.kind != ParamKind::object) reject(path_, "expected a mapping");
    object_ = &value.value.object;
    used_.assign(object_->size, false);
  }

  const Params* Reader::find(std::string_view key) {
    for (std::size_t i = 0; i < object_->size; ++i)
      if (view(object_->data[i].name) == key) {
        used_[i] = true;
        return &object_->data[i].value;
      }
    return nullptr;
  }

  const Params& Reader::get(std::string_view key) {
    const Params* value = find(key);
    if (!value) reject(path(key), "required key is missing");
    return *value;
  }

  bool Reader::has(std::string_view key) const {
    for (std::size_t i = 0; i < object_->size; ++i)
      if (view(object_->data[i].name) == key) return true;
    return false;
  }

  double Reader::number(std::string_view key) { return number_value(get(key), path(key)); }

  double Reader::number(std::string_view key, double fallback) {
    const Params* value = find(key);
    return value ? number_value(*value, path(key)) : fallback;
  }

  double Reader::positive(std::string_view key) {
    const double value = number(key);
    if (!(value > 0)) reject(path(key), "must be greater than zero");
    return value;
  }

  std::int64_t Reader::integer(std::string_view key) { return integer_value(get(key), path(key)); }

  std::int64_t Reader::integer(std::string_view key, std::int64_t fallback) {
    const Params* value = find(key);
    return value ? integer_value(*value, path(key)) : fallback;
  }

  std::int64_t Reader::count(std::string_view key, std::int64_t minimum) {
    const std::int64_t value = integer(key);
    if (value < minimum) reject(path(key), "must be at least " + std::to_string(minimum));
    return value;
  }

  std::int64_t Reader::count(std::string_view key, std::int64_t minimum, std::int64_t fallback) {
    if (!has(key)) return fallback;
    return count(key, minimum);
  }

  std::string Reader::text(std::string_view key) { return text_value(get(key), path(key)); }

  std::string Reader::text(std::string_view key, std::string_view fallback) {
    const Params* value = find(key);
    return value ? text_value(*value, path(key)) : std::string(fallback);
  }

  std::string Reader::choice(std::string_view key,
                             std::initializer_list<std::string_view> choices) {
    const std::string value = text(key);
    std::string names;
    for (const std::string_view candidate : choices) {
      if (candidate == value) return value;
      names += names.empty() ? "" : ", ";
      names += candidate;
    }
    reject(path(key), "expected one of: " + names);
  }

  std::string Reader::choice(std::string_view key,
                             std::initializer_list<std::string_view> choices,
                             std::string_view fallback) {
    if (!has(key)) return std::string(fallback);
    return choice(key, choices);
  }

  bool Reader::boolean(std::string_view key, bool fallback) {
    const Params* value = find(key);
    return value ? boolean_value(*value, path(key)) : fallback;
  }

  Vector3 Reader::vector3(std::string_view key) { return vector3_value(get(key), path(key)); }

  Vector3 Reader::vector3(std::string_view key, const Vector3& fallback) {
    const Params* value = find(key);
    return value ? vector3_value(*value, path(key)) : fallback;
  }

  Reader Reader::child(std::string_view key) { return {get(key), path(key)}; }

  std::optional<Reader> Reader::optional_child(std::string_view key) {
    const Params* value = find(key);
    if (!value) return std::nullopt;
    return Reader(*value, path(key));
  }

  Node Reader::passthrough(std::string_view key) {
    const Params* value = find(key);
    if (!value) return Node::map().from(path(key));
    if (value->kind != ParamKind::object) reject(path(key), "expected a mapping");
    return Node::from_params(*value, path(key));
  }

  void Reader::finish() const {
    for (std::size_t i = 0; i < object_->size; ++i)
      if (!used_[i]) reject(path(view(object_->data[i].name)), "unknown scenario key");
  }
}  // namespace curf::scenario_detail
