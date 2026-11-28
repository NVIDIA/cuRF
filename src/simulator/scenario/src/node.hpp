// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Ordered YAML value tree that the expansion builds, and its YAML writer.
 *
 * Maps keep insertion order so the generated pipeline reads in the order it
 * was built. Reals are written in shortest round-trip form, so a parsed
 * pipeline holds exactly the doubles the expansion computed.
 *
 * A node may carry its origin: the scenario `$.path` it was copied or derived
 * from. origins() lists them by pipeline path, so an error that validating the
 * pipeline reports can be traced back to the key the user wrote.
 */
#pragma once

#include <cstdint>
#include <curf/simulator/config/schema.hpp>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace curf::scenario_detail {
  class Node {
   public:
    enum class Kind { null, boolean, integer, real, string, list, map };

    Node() = default;
    Node(bool value);
    Node(int value);
    Node(std::int64_t value);
    Node(std::uint64_t value);
    Node(double value);
    Node(const char* value);
    Node(std::string value);

    static Node list(std::initializer_list<Node> items = {});
    static Node map();
    // Copies an authored value, keeping its integer, real or string kind. With
    // `origin`, the copy and every value in it are tagged authored at their own
    // scenario path below `origin`.
    static Node from_params(const Params& value);
    static Node from_params(const Params& value, const std::string& origin);

    // How an origin maps a pipeline path below its node: `authored` nodes keep
    // the scenario's own key names, so a deeper path appends below the origin;
    // `section` nodes were generated, so any deeper path maps to the origin;
    // `pipeline` nodes are the expansion's own choice (a model or stage type),
    // so an error there keeps its pipeline path.
    enum class Origin { none, authored, section, pipeline };
    Origin origin_kind() const { return origin_kind_; }
    const std::string& origin() const { return origin_; }
    // Tags this node; returns it for chaining.
    Node& from(std::string origin, Origin kind = Origin::authored);

    Kind kind() const { return kind_; }
    bool is_map() const { return kind_ == Kind::map; }

    // List append.
    Node& push(Node item);

    // Map insert or replace; a replaced key keeps its position.
    Node& set(const std::string& key, Node value);
    const Node* find(const std::string& key) const;
    Node* find(const std::string& key);

    // Copies every entry of `overrides` (a map) over this map. Entries of an
    // authored map keep their path below it as their origin.
    void merge(const Node& overrides);

    const std::vector<Node>& items() const { return items_; }
    const std::vector<std::pair<std::string, Node>>& entries() const { return entries_; }
    bool boolean() const { return boolean_; }
    std::int64_t integer() const { return integer_; }
    double real() const { return real_; }
    const std::string& string() const { return string_; }

   private:
    Kind kind_ = Kind::null;
    bool boolean_ = false;
    std::int64_t integer_ = 0;
    double real_ = 0;
    std::string string_;
    std::vector<Node> items_;
    std::vector<std::pair<std::string, Node>> entries_;
    std::string origin_;
    Origin origin_kind_ = Origin::none;
  };

  // `value` tagged with the scenario key it was copied or derived from.
  inline Node authored(Node value, std::string origin) {
    value.from(std::move(origin));
    return value;
  }

  // The pipeline paths of `root`'s tagged nodes ($.models.x.params.y, as the
  // config errors spell them) with their origins, in document order.
  struct OriginEntry {
    std::string path, origin;
    Node::Origin kind = Node::Origin::none;
  };
  std::vector<OriginEntry> origins(const Node& root);

  // The child paths config errors use: parent.name for identifier names,
  // parent["name"] otherwise, and parent[index].
  std::string field_path(const std::string& parent, const std::string& name);
  std::string index_path(const std::string& parent, std::size_t index);

  // Block-style YAML for a map root; scalar-only lists are written inline.
  std::string to_yaml(const Node& root);
}  // namespace curf::scenario_detail
