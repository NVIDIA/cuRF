// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Check counter, structural Params comparison and Document helpers for the config tests.
 */
#pragma once

#include <cstring>
#include <curf/simulator/config/schema.hpp>
#include <iostream>
#include <string>
#include <string_view>

namespace config_compare {
  using namespace curf;
  using namespace curf::config;

  inline int failures = 0;

  /** Records a failed check by name. */
  inline void check(bool condition, const std::string& name) {
    if (!condition) {
      std::cerr << "FAIL " << name << '\n';
      ++failures;
    }
  }

  inline std::string_view view(ParamString text) {
    return text.data ? std::string_view(text.data, text.size) : std::string_view();
  }

  /**
   * Same kinds, values, names and order throughout; reals compare bit for
   * bit so -0.0 and 0.0 differ.
   */
  inline bool same(const Params& lhs, const Params& rhs) {
    if (lhs.kind != rhs.kind) return false;
    switch (lhs.kind) {
      case ParamKind::null:
        return true;
      case ParamKind::boolean:
        return lhs.value.boolean == rhs.value.boolean;
      case ParamKind::integer:
        return lhs.value.integer == rhs.value.integer;
      case ParamKind::real:
        return std::memcmp(&lhs.value.real, &rhs.value.real, sizeof(double)) == 0;
      case ParamKind::string:
        return view(lhs.value.string) == view(rhs.value.string);
      case ParamKind::list:
        if (lhs.value.list.size != rhs.value.list.size) return false;
        for (std::size_t index = 0; index < lhs.value.list.size; ++index)
          if (!same(lhs.value.list.data[index], rhs.value.list.data[index])) return false;
        return true;
      case ParamKind::object:
        if (lhs.value.object.size != rhs.value.object.size) return false;
        for (std::size_t index = 0; index < lhs.value.object.size; ++index) {
          const ParamEntry& left = lhs.value.object.data[index];
          const ParamEntry& right = rhs.value.object.data[index];
          if (view(left.name) != view(right.name) || !same(left.value, right.value)) return false;
        }
        return true;
    }
    return false;
  }

  /** normalized_json of a document, or "<error>" when it fails. */
  inline std::string json(const Document& document) {
    Error error{};
    Text* text = nullptr;
    if (!is_ok(normalized_json(document, text, error))) return "<error>";
    const ParamString value = config::text(*text);
    std::string result(value.data, value.size);
    destroy_text(text);
    return result;
  }

  /** Owns a Document for the duration of a scope. */
  struct Owned {
    Document* document = nullptr;
    Owned() = default;
    Owned(const Owned&) = delete;
    Owned& operator=(const Owned&) = delete;
    ~Owned() { destroy_document(document); }
  };

  /** A document from YAML text through parse_yaml_tree; check fails when it does not parse. */
  inline Document* parse_tree(std::string_view yaml, const Limits& limits = {}) {
    Error error{};
    Document* document = nullptr;
    const Status status = parse_yaml_tree({yaml.data(), yaml.size()}, document, error, limits);
    check(is_ok(status), std::string("parse_yaml_tree: ") + error.path + ": " + error.message);
    return document;
  }
}  // namespace config_compare
