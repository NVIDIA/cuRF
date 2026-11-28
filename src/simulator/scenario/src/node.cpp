// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Node construction and the YAML writer for generated pipelines.
 */
#include "node.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace curf::scenario_detail {
  Node::Node(bool value) : kind_(Kind::boolean), boolean_(value) {}
  Node::Node(int value) : kind_(Kind::integer), integer_(value) {}
  Node::Node(std::int64_t value) : kind_(Kind::integer), integer_(value) {}

  Node::Node(std::uint64_t value) : kind_(Kind::integer) {
    if (value > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
      throw std::logic_error("generated integer exceeds the YAML integer range");
    integer_ = static_cast<std::int64_t>(value);
  }

  Node::Node(double value) : kind_(Kind::real), real_(value) {}
  Node::Node(const char* value) : kind_(Kind::string), string_(value) {}
  Node::Node(std::string value) : kind_(Kind::string), string_(std::move(value)) {}

  Node Node::list(std::initializer_list<Node> items) {
    Node node;
    node.kind_ = Kind::list;
    node.items_.assign(items.begin(), items.end());
    return node;
  }

  Node Node::map() {
    Node node;
    node.kind_ = Kind::map;
    return node;
  }

  Node Node::from_params(const Params& value) {
    switch (value.kind) {
      case ParamKind::null:
        return {};
      case ParamKind::boolean:
        return {value.value.boolean};
      case ParamKind::integer:
        return {value.value.integer};
      case ParamKind::real:
        return {value.value.real};
      case ParamKind::string:
        return {std::string(value.value.string.data, value.value.string.size)};
      case ParamKind::list: {
        Node node = list();
        for (std::size_t i = 0; i < value.value.list.size; ++i)
          node.push(from_params(value.value.list.data[i]));
        return node;
      }
      case ParamKind::object: {
        Node node = map();
        for (std::size_t i = 0; i < value.value.object.size; ++i) {
          const ParamEntry& entry = value.value.object.data[i];
          node.set(std::string(entry.name.data, entry.name.size), from_params(entry.value));
        }
        return node;
      }
    }
    return {};
  }

  Node Node::from_params(const Params& value, const std::string& origin) {
    Node node;
    switch (value.kind) {
      case ParamKind::list:
        node = list();
        for (std::size_t i = 0; i < value.value.list.size; ++i)
          node.push(from_params(value.value.list.data[i], index_path(origin, i)));
        break;
      case ParamKind::object:
        node = map();
        for (std::size_t i = 0; i < value.value.object.size; ++i) {
          const ParamEntry& entry = value.value.object.data[i];
          const std::string name(entry.name.data, entry.name.size);
          node.set(name, from_params(entry.value, field_path(origin, name)));
        }
        break;
      default:
        node = from_params(value);
    }
    node.from(origin);
    return node;
  }

  Node& Node::from(std::string origin, Origin kind) {
    origin_ = std::move(origin);
    origin_kind_ = kind;
    return *this;
  }

  Node& Node::push(Node item) {
    items_.push_back(std::move(item));
    return items_.back();
  }

  Node& Node::set(const std::string& key, Node value) {
    for (std::pair<std::string, Node>& entry : entries_)
      if (entry.first == key) {
        entry.second = std::move(value);
        return entry.second;
      }
    entries_.emplace_back(key, std::move(value));
    return entries_.back().second;
  }

  const Node* Node::find(const std::string& key) const {
    for (const std::pair<std::string, Node>& entry : entries_)
      if (entry.first == key) return &entry.second;
    return nullptr;
  }

  Node* Node::find(const std::string& key) {
    for (std::pair<std::string, Node>& entry : entries_)
      if (entry.first == key) return &entry.second;
    return nullptr;
  }

  void Node::merge(const Node& overrides) {
    for (const std::pair<std::string, Node>& entry : overrides.entries()) {
      Node& value = set(entry.first, entry.second);
      if (value.origin_kind_ == Origin::none && overrides.origin_kind_ == Origin::authored)
        value.from(field_path(overrides.origin_, entry.first));
    }
  }

  std::string field_path(const std::string& parent, const std::string& name) {
    const bool simple = !name.empty() && std::all_of(name.begin(), name.end(), [](char value) {
      return (value >= 'a' && value <= 'z') || (value >= 'A' && value <= 'Z') ||
             (value >= '0' && value <= '9') || value == '_';
    });
    if (simple) return parent + "." + name;
    std::string path = parent + "[\"";
    for (const unsigned char byte : name) {
      if (byte == '"' || byte == '\\') {
        path += '\\';
        path += static_cast<char>(byte);
      } else if (byte < 0x20) {
        constexpr char digits[] = "0123456789abcdef";
        path += "\\u00";
        path += digits[byte >> 4];
        path += digits[byte & 15];
      } else
        path += static_cast<char>(byte);
    }
    return path + "\"]";
  }

  std::string index_path(const std::string& parent, std::size_t index) {
    return parent + "[" + std::to_string(index) + "]";
  }

  namespace {
    void collect(const Node& node, const std::string& path, std::vector<OriginEntry>& out) {
      if (node.origin_kind() != Node::Origin::none)
        out.push_back({path, node.origin(), node.origin_kind()});
      for (const std::pair<std::string, Node>& entry : node.entries())
        collect(entry.second, field_path(path, entry.first), out);
      for (std::size_t i = 0; i < node.items().size(); ++i)
        collect(node.items()[i], index_path(path, i), out);
    }
  }  // namespace

  std::vector<OriginEntry> origins(const Node& root) {
    std::vector<OriginEntry> out;
    collect(root, "$", out);
    return out;
  }

  namespace {
    // Shortest round-trip text that YAML still reads as a real: it always
    // carries a decimal point or an exponent with a point.
    std::string real_text(double value) {
      if (std::isnan(value)) return ".nan";
      if (std::isinf(value)) return value > 0 ? ".inf" : "-.inf";
      char buffer[64];
      const std::to_chars_result result = std::to_chars(buffer, buffer + sizeof(buffer), value);
      std::string text(buffer, result.ptr);
      if (text.find('.') != std::string::npos) return text;
      const std::size_t exponent = text.find('e');
      if (exponent == std::string::npos) return text + ".0";
      return text.insert(exponent, ".0");
    }

    std::string quoted(std::string_view value) {
      constexpr char digits[] = "0123456789abcdef";
      std::string result = "\"";
      for (const unsigned char byte : value) {
        if (byte == '"' || byte == '\\') {
          result += '\\';
          result += static_cast<char>(byte);
        } else if (byte < 32) {
          result += "\\x";
          result += digits[byte >> 4];
          result += digits[byte & 15];
        } else
          result += static_cast<char>(byte);
      }
      return result + '"';
    }

    void write_inline(const Node& node, std::string& out);

    // Scalars, empty maps and lists of scalars go on one line; a list of
    // lists does too while it stays short, so matrices stay readable.
    bool is_inline(const Node& node) {
      if (node.kind() == Node::Kind::map) return node.entries().empty();
      if (node.kind() != Node::Kind::list) return true;
      bool nested = false;
      for (const Node& item : node.items()) {
        if (item.kind() == Node::Kind::map || !is_inline(item)) return false;
        nested = nested || item.kind() == Node::Kind::list;
      }
      if (!nested) return true;
      std::string text;
      write_inline(node, text);
      return text.size() <= 80;
    }

    void write_inline(const Node& node, std::string& out) {
      switch (node.kind()) {
        case Node::Kind::null:
          out += "null";
          return;
        case Node::Kind::boolean:
          out += node.boolean() ? "true" : "false";
          return;
        case Node::Kind::integer:
          out += std::to_string(node.integer());
          return;
        case Node::Kind::real:
          out += real_text(node.real());
          return;
        case Node::Kind::string:
          out += quoted(node.string());
          return;
        case Node::Kind::list: {
          out += '[';
          for (std::size_t i = 0; i < node.items().size(); ++i) {
            if (i) out += ", ";
            write_inline(node.items()[i], out);
          }
          out += ']';
          return;
        }
        case Node::Kind::map:
          out += "{}";
          return;
      }
    }

    void write_block(const Node& node,
                     std::size_t indent,
                     bool first_line_indented,
                     std::string& out);

    // One "key: value" or "- value" line, or its header line and nested block.
    void write_value(const Node& value, std::size_t indent, std::string& out) {
      if (is_inline(value)) {
        out += ' ';
        write_inline(value, out);
        out += '\n';
        return;
      }
      out += '\n';
      write_block(value, indent + 2, true, out);
    }

    void write_block(const Node& node,
                     std::size_t indent,
                     bool first_line_indented,
                     std::string& out) {
      bool first = true;
      const auto line_start = [&]() {
        if (!first || first_line_indented) out.append(indent, ' ');
        first = false;
      };

      if (node.kind() == Node::Kind::map) {
        for (const std::pair<std::string, Node>& entry : node.entries()) {
          line_start();
          out += entry.first;
          out += ':';
          write_value(entry.second, indent, out);
        }
        return;
      }

      // A list item that is a map starts on the dash line.
      for (const Node& item : node.items()) {
        line_start();
        out += '-';
        if (item.kind() == Node::Kind::map && !item.entries().empty()) {
          out += ' ';
          write_block(item, indent + 2, false, out);
        } else
          write_value(item, indent, out);
      }
    }
  }  // namespace

  std::string to_yaml(const Node& root) {
    std::string out;
    write_block(root, 0, true, out);
    return out;
  }
}  // namespace curf::scenario_detail
