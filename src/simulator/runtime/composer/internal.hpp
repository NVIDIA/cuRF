// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Shared helpers for the composer translation units. Authored YAML is read as
// a Params tree; each helper validates one node and throws a Problem carrying
// the JSON-path location. `guarded` turns that exception into a Status and a
// caller-owned config::Error at the public API boundary.
#pragma once

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <curf/contracts/validation.hpp>
#include <curf/simulator/runtime/composer.hpp>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace curf::composer_detail {
  struct Problem {
    StatusCode code;
    std::string path;
    std::string message;
  };

  [[noreturn]] inline void reject(const std::string& path,
                                  const std::string& message,
                                  StatusCode code = StatusCode::invalid_argument) {
    throw Problem{code, path, message};
  }

  inline std::string_view raw(ParamString text) {
    if (text.size && !text.data) reject("$", "nonempty string has no storage");
    return {text.data ? text.data : "", text.size};
  }

  // Copy into a fixed diagnostic buffer, marking truncation with "...".
  template <std::size_t N>
  void diagnostic(char (&out)[N], std::string_view value) noexcept {
    const std::size_t copied = std::min(value.size(), N - 1);
    std::memcpy(out, value.data(), copied);
    out[copied] = '\0';
    if (value.size() > copied && N > 4) std::memcpy(out + N - 4, "...", 4);
  }

  // Run a throwing composer step and report its first Problem through `error`.
  template <typename Function>
  Status guarded(config::Error& error, Function&& function) noexcept {
    error = {};
    try {
      function();
      return success();
    } catch (const Problem& problem) {
      diagnostic(error.path, problem.path);
      diagnostic(error.message, problem.message);
      return {problem.code, "composition failed; see configuration error"};
    } catch (const std::bad_alloc&) {
      diagnostic(error.path, "$");
      diagnostic(error.message, "composition allocation failed");
      return {StatusCode::out_of_memory, "composition allocation failed"};
    } catch (...) {
      diagnostic(error.path, "$");
      diagnostic(error.message, "composition internal failure");
      return {StatusCode::internal, "composition internal failure"};
    }
  }

  // Throw for a failed Status. A config detail path ("$...") is appended to
  // `path` so nested parser locations stay relative to the authored node.
  inline void checked(Status status,
                      const std::string& path,
                      const config::Error* detail = nullptr) {
    if (!is_ok(status)) {
      const std::string suffix =
          detail && detail->path[0] == '$' ? std::string(detail->path + 1) : "";
      reject(path + suffix,
             detail && detail->message[0] ? detail->message : status.message,
             status.code);
    }
  }

  // Throw for a failed model factory or bind Status. A model may name a path relative to
  // itself with a message "$.<relative>: <text>" (for example
  // "$.params.regions[2]: ..."); it is reported at model_path + <relative> with <text>.
  // Any other message is reported at `fallback`.
  inline void checked_model(Status status,
                            const std::string& model_path,
                            const std::string& fallback) {
    if (is_ok(status)) return;
    const std::string_view message = status.message ? status.message : "";
    const std::size_t separator = message.find(": ");
    if (message.size() > 2 && message[0] == '$' && message[1] == '.' &&
        separator != std::string_view::npos && separator > 2)
      reject(model_path + std::string(message.substr(1, separator - 1)),
             std::string(message.substr(separator + 2)),
             status.code);
    reject(fallback, std::string(message), status.code);
  }

  struct DocumentDelete {
    void operator()(config::Document* document) const noexcept {
      config::destroy_document(document);
    }
  };
  using DocumentPtr = std::unique_ptr<config::Document, DocumentDelete>;

  // Composer identifiers: [A-Za-z_][A-Za-z0-9_-]{0,126}.
  inline bool identifier(std::string_view text) {
    const auto alpha = [](char c) {
      return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    };
    return !text.empty() && text.size() <= 127 && alpha(text[0]) &&
           std::all_of(text.begin() + 1, text.end(), [&](char c) {
             return alpha(c) || (c >= '0' && c <= '9') || c == '-';
           });
  }

  inline ParamObject object(const Params& node, const std::string& path) {
    if (node.kind != ParamKind::object || (node.value.object.size && !node.value.object.data))
      reject(path, "expected mapping");
    return node.value.object;
  }

  inline ParamList list(const Params& node, const std::string& path) {
    if (node.kind != ParamKind::list || (node.value.list.size && !node.value.list.data))
      reject(path, "expected list");
    return node.value.list;
  }

  inline const Params* find(const Params& node, std::string_view name, const std::string& path) {
    const ParamObject entries = object(node, path);
    for (std::size_t i = 0; i < entries.size; ++i)
      if (raw(entries.data[i].name) == name) return &entries.data[i].value;
    return nullptr;
  }

  // The result refers into `node`. `path` is a view, not a std::string, so a
  // literal path does not create a temporary that GCC's -Wdangling-reference
  // would mistake for the referenced object.
  inline const Params& required(const Params& node, std::string_view name, std::string_view path) {
    const std::string parent(path);
    const Params* value = find(node, name, parent);
    if (!value) reject(parent + "." + std::string(name), "required field is missing");
    return *value;
  }

  // Reject any mapping key that is not in `allowed`.
  inline void keys(const Params& node,
                   std::initializer_list<std::string_view> allowed,
                   const std::string& path) {
    const ParamObject entries = object(node, path);
    for (std::size_t i = 0; i < entries.size; ++i) {
      const std::string_view name = raw(entries.data[i].name);
      if (std::find(allowed.begin(), allowed.end(), name) == allowed.end())
        reject(path + "." + std::string(name), "unknown key");
    }
  }

  inline std::string string(const Params& node, const std::string& path) {
    if (node.kind != ParamKind::string) reject(path, "expected string");
    return std::string(raw(node.value.string));
  }

  // A string that is passed on to C APIs, so it must not contain NUL.
  inline std::string c_string(const Params& node, const std::string& path) {
    std::string value = string(node, path);
    if (value.find('\0') != std::string::npos)
      reject(path, "NUL is not allowed in a native identity or path");
    return value;
  }

  inline std::int64_t integer(const Params& node,
                              const std::string& path,
                              std::int64_t minimum = 0,
                              std::int64_t maximum = std::numeric_limits<std::int64_t>::max()) {
    if (node.kind != ParamKind::integer) reject(path, "expected integer");
    if (node.value.integer < minimum || node.value.integer > maximum)
      reject(path, "integer is outside the allowed range");
    return node.value.integer;
  }

  // Optional integer field; an absent key yields `fallback` without a range check.
  inline std::int64_t int_field(const Params& node,
                                const char* key,
                                const std::string& path,
                                std::int64_t fallback = 0,
                                std::int64_t maximum = std::numeric_limits<std::int64_t>::max(),
                                std::int64_t minimum = 0) {
    const Params* value = find(node, key, path);
    return value ? integer(*value, path + "." + key, minimum, maximum) : fallback;
  }

  inline bool boolean(const Params& node, const std::string& path) {
    if (node.kind != ParamKind::boolean) reject(path, "expected boolean");
    return node.value.boolean;
  }

  inline bool bool_field(const Params& node,
                         const char* key,
                         const std::string& path,
                         bool fallback = false) {
    const Params* value = find(node, key, path);
    return value ? boolean(*value, path + "." + key) : fallback;
  }

  // One named TensorView inside a known contract POD.
  struct Field {
    const char* name;
    std::size_t offset;
  };

  // Byte size and named TensorView fields of one known contract POD.
  struct Layout {
    ContractId contract;
    std::size_t bytes;
    const Field* fields;
    std::size_t count;
  };

  // Null for a contract without a known layout.
  const Layout* layout(ContractId contract) noexcept;
  // Rejects with `path` unless `name` is a TensorView field of `description`.
  const Field& tensor_field(const Layout* description,
                            std::string_view name,
                            const std::string& path);
  // JSON string literal for `text`, with quotes and control characters escaped.
  std::string quoted(std::string_view text);
}  // namespace curf::composer_detail
