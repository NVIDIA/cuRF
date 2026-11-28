// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_CPHD_XML_HPP_
#define CURF_SRC_DETAIL_CPHD_XML_HPP_
#include <tinyxml2.h>

#include <array>
#include <charconv>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

#include "io/cphd/reader.hpp"

namespace curf::detail::cphd::xml {
  inline constexpr std::string_view xml_namespace = "http://api.nsgreg.nga.mil/schema/cphd/1.1.0";

  /** @brief Separate calculated/security headers from user extension key/value pairs. */
  inline bool reserved_header_key(std::string_view name) {
    constexpr std::array keys{"XML_BLOCK_SIZE",
                              "XML_BLOCK_BYTE_OFFSET",
                              "SUPPORT_BLOCK_SIZE",
                              "SUPPORT_BLOCK_BYTE_OFFSET",
                              "PVP_BLOCK_SIZE",
                              "PVP_BLOCK_BYTE_OFFSET",
                              "SIGNAL_BLOCK_SIZE",
                              "SIGNAL_BLOCK_BYTE_OFFSET",
                              "CLASSIFICATION",
                              "RELEASE_INFO"};
    for (const auto* key : keys)
      if (name == key) return true;
    return false;
  }

  /// @brief Trim XML/header whitespace without changing identifier contents.
  inline std::string_view trim(std::string_view value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    return first == value.npos ? std::string_view{}
                               : value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
  }

  /// @brief Parse complete signed decimal XML/header integers without locale conversion.
  inline std::int64_t integer(std::string_view value) {
    value = trim(value);
    if (!value.empty() && value.front() == '+') {
      value.remove_prefix(1);
      if (value.empty() || value.front() == '-') io_failure("Invalid CPHD integer sign");
    }
    if (value.empty()) io_failure("Empty CPHD integer");
    std::int64_t result = 0;
    const auto converted = std::from_chars(value.data(), value.data() + value.size(), result);
    if (converted.ec != std::errc() || converted.ptr != value.data() + value.size())
      io_failure("Invalid or overflowing CPHD integer");
    return result;
  }

  /// @brief Keep nonnegative serialized counts within signed positional-read limits.
  inline std::uint64_t number(std::string_view value) {
    const auto result = integer(value);
    if (result < 0) io_failure("Negative CPHD size or offset");
    return static_cast<std::uint64_t>(result);
  }

  /// @brief Resolve an element's declared namespace rather than accepting local-name collisions.
  inline std::pair<std::string_view, std::string_view> qualified(const tinyxml2::XMLElement* node) {
    const std::string_view name(node->Name());
    const auto colon = name.find(':');
    const std::string key =
        colon == name.npos ? "xmlns" : "xmlns:" + std::string(name.substr(0, colon));
    for (const auto* scope = node; scope;
         scope = scope->Parent() ? scope->Parent()->ToElement() : nullptr)
      if (const auto* uri = scope->Attribute(key.c_str()))
        return {colon == name.npos ? name : name.substr(colon + 1), uri};
    return {name, {}};
  }

  /// @brief Find one child in the CPHD namespace, rejecting duplicate semantic elements.
  inline const tinyxml2::XMLElement* child(const tinyxml2::XMLElement* parent,
                                           std::string_view name) {
    const tinyxml2::XMLElement* found = nullptr;
    if (parent) {
      for (const auto* node = parent->FirstChildElement(); node; node = node->NextSiblingElement())
        if (qualified(node) == std::make_pair(name, xml_namespace)) {
          if (found) io_failure("Duplicate CPHD XML element");
          found = node;
        }
    }
    return found;
  }

  /// @brief Require scalar metadata; explicitly permit empty text for schema-valid string fields.
  inline std::string required(const tinyxml2::XMLElement* parent,
                              std::string_view name,
                              bool allow_empty = false) {
    const auto* node = child(parent, name);
    if (!node) io_failure("Missing required CPHD XML value: " + std::string(name));
    std::string content;
    for (const auto* part = node->FirstChild(); part; part = part->NextSibling()) {
      if (part->ToElement()) io_failure("CPHD scalar metadata contains a nested element");
      if (part->ToText()) content += part->Value();
    }
    if (!allow_empty && trim(content).empty())
      io_failure("Empty required CPHD XML value: " + std::string(name));
    return std::string(trim(content));
  }

}  // namespace curf::detail::cphd::xml
#endif  // CURF_SRC_DETAIL_CPHD_XML_HPP_
