// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Checked reads from one scenario mapping, with `$.path` errors.
 *
 * A Reader records which keys were read; finish() rejects the rest, so every
 * unknown scenario key is an error at its own path.
 */
#pragma once

#include <array>
#include <cstdint>
#include <curf/simulator/config/schema.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "node.hpp"

namespace curf::scenario_detail {
  // A scenario error at a `$.path`; expand() turns it into a Status.
  struct ScenarioError : std::runtime_error {
    std::string path;
    ScenarioError(std::string error_path, const std::string& message)
        : std::runtime_error(message), path(std::move(error_path)) {}
  };

  using Vector3 = std::array<double, 3>;

  // Values below are checked conversions of one authored value at `path`.
  double number_value(const Params& value, const std::string& path);
  std::int64_t integer_value(const Params& value, const std::string& path);
  std::string text_value(const Params& value, const std::string& path);
  bool boolean_value(const Params& value, const std::string& path);
  Vector3 vector3_value(const Params& value, const std::string& path);
  ParamList list_value(const Params& value, const std::string& path);

  class Reader {
   public:
    Reader(const Params& value, std::string path);

    const std::string& path() const { return path_; }
    std::string path(std::string_view key) const { return path_ + "." + std::string(key); }

    // Marks `key` read; null when absent.
    const Params* find(std::string_view key);
    // Marks `key` read; rejects a missing key.
    const Params& get(std::string_view key);
    bool has(std::string_view key) const;

    double number(std::string_view key);
    double number(std::string_view key, double fallback);
    // Rejects a value that is not finite and greater than zero.
    double positive(std::string_view key);
    std::int64_t integer(std::string_view key);
    std::int64_t integer(std::string_view key, std::int64_t fallback);
    // Rejects a value below `minimum`.
    std::int64_t count(std::string_view key, std::int64_t minimum);
    std::int64_t count(std::string_view key, std::int64_t minimum, std::int64_t fallback);
    std::string text(std::string_view key);
    std::string text(std::string_view key, std::string_view fallback);
    // One of `choices`.
    std::string choice(std::string_view key, std::initializer_list<std::string_view> choices);
    std::string choice(std::string_view key,
                       std::initializer_list<std::string_view> choices,
                       std::string_view fallback);
    bool boolean(std::string_view key, bool fallback);
    Vector3 vector3(std::string_view key);
    Vector3 vector3(std::string_view key, const Vector3& fallback);
    Reader child(std::string_view key);
    std::optional<Reader> optional_child(std::string_view key);
    // An authored mapping copied as is, for parameters that the receiving
    // model or stage validates itself. Absent keys give an empty map.
    Node passthrough(std::string_view key);

    // Rejects the first key that was not read.
    void finish() const;

   private:
    const ParamObject* object_ = nullptr;
    std::string path_;
    std::vector<bool> used_;
  };

  [[noreturn]] void reject(const std::string& path, const std::string& message);
}  // namespace curf::scenario_detail
