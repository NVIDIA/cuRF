// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief config.copy_params: schema-free copies, their refusals and limits, the agreement of
 * normalize_params with normalize_authored_params on plain values, and the YAML use counter.
 */
#include <cstdint>
#include <cstring>
#include <curf/simulator/config/tree.hpp>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "compare.hpp"
#include "fixture.hpp"

namespace {
  using namespace curf;
  using namespace curf::config;
  using config_compare::check;
  using config_compare::json;
  using config_compare::Owned;
  using config_compare::same;

  Params text_value(std::string_view text) {
    Params result{};
    result.kind = ParamKind::string;
    result.value.string = {text.data(), text.size()};
    return result;
  }

  Params list_value(const Params* data, std::size_t size) {
    Params result{};
    result.kind = ParamKind::list;
    result.value.list = {data, size};
    return result;
  }

  Params object_value(const ParamEntry* data, std::size_t size) {
    Params result{};
    result.kind = ParamKind::object;
    result.value.object = {data, size};
    return result;
  }

  ParamEntry entry(std::string_view name, Params value) {
    return {{name.data(), name.size()}, value};
  }

  // copy_params must refuse `value` with `code` at `path` (and `message` when given), leaving
  // `output` untouched.
  void refused(const std::string& name,
               const Params& value,
               StatusCode code,
               std::string_view path,
               std::string_view message = {},
               const Limits& limits = {}) {
    Error error{};
    Document* const sentinel = reinterpret_cast<Document*>(std::uintptr_t{1});
    Document* output = sentinel;
    const Status status = copy_params(value, output, error, limits);
    check(status.code == code, name + ": status code");
    check(output == sentinel, name + ": output unchanged");
    check(std::string_view(error.path) == path,
          name + ": path " + error.path + " != " + std::string(path));
    if (!message.empty())
      check(std::string_view(error.message) == message, name + ": message " + error.message);
  }

  // copy_params of `value` succeeds and equals it structurally.
  void copied(const std::string& name, const Params& value, const Limits& limits = {}) {
    Error error{};
    Owned copy;
    check(is_ok(copy_params(value, copy.document, error, limits)),
          name + ": " + error.path + ": " + error.message);
    if (copy.document) check(same(params(*copy.document), value), name + ": structure");
  }

  void round_trips() {
    copied("null", Params{});
    copied("boolean", ParamTree(true).view());
    copied("integer minimum", ParamTree(std::numeric_limits<std::int64_t>::min()).view());
    copied("integer maximum", ParamTree(std::numeric_limits<std::int64_t>::max()).view());
    copied("real", ParamTree(-2.5e-300).view());
    copied("negative zero", ParamTree(-0.0).view());
    copied("denormal", ParamTree(std::numeric_limits<double>::denorm_min()).view());
    copied("string", ParamTree("text \u03a9").view());
    copied("empty string", ParamTree("").view());
    copied("empty string without storage", text_value({}));
    copied("empty list", ParamTree::list().view());
    copied("empty object", ParamTree::object().view());
    copied("empty list without storage", list_value(nullptr, 0));
    copied("empty object without storage", object_value(nullptr, 0));

    ParamTree nested =
        ParamTree::object()
            .set("z", 1)
            .set("a", ParamTree::list({1, 2.5, "x", ParamTree(), false}))
            .set("m", ParamTree::object().set("q", ParamTree::list()).set("b", ""))
            .set("odd key\"", ParamTree::list({ParamTree::list({ParamTree::list()})}));
    copied("nested lists and objects", nested.view());

    // Field order is kept as given, not sorted.
    Error error{};
    Owned copy;
    check(is_ok(copy_params(nested.view(), copy.document, error)), "ordered copy");
    if (copy.document) {
      const Params& root = params(*copy.document);
      check(root.value.object.size == 4 &&
                config_compare::view(root.value.object.data[0].name) == "z" &&
                config_compare::view(root.value.object.data[1].name) == "a" &&
                config_compare::view(root.value.object.data[3].name) == "odd key\"",
            "field order preserved");
      check(json(*copy.document) ==
                R"({"z":1,"a":[1,2.5,"x",null,false],"m":{"q":[],"b":""},"odd key\"":[[[]]]})",
            "copied JSON");
    }

    // The copy owns its storage: the input may change or go away afterwards.
    std::string text = "before";
    std::vector<Params> items{text_value(text), ParamTree(7).view()};
    Owned owned;
    check(is_ok(copy_params(list_value(items.data(), items.size()), owned.document, error)),
          "copy of caller storage");
    text = "after!";
    items.clear();
    items.shrink_to_fit();
    if (owned.document) check(json(*owned.document) == R"(["before",7])", "copy owns storage");

    // Scalars carry only the member their kind names.
    Params scalar{};
    std::memset(&scalar, 0xab, sizeof(scalar));
    scalar.kind = ParamKind::boolean;
    scalar.value.boolean = true;
    Owned clean;
    check(is_ok(copy_params(scalar, clean.document, error)), "copy of dirty boolean");
    if (clean.document) {
      Params expected{};
      expected.kind = ParamKind::boolean;
      expected.value.boolean = true;
      check(std::memcmp(&params(*clean.document).value, &expected.value, sizeof(ParamPayload)) == 0,
            "boolean payload has no stray bytes");
    }
    Params null_value{};
    std::memset(&null_value, 0xcd, sizeof(null_value));
    null_value.kind = ParamKind::null;
    Owned null_copy;
    check(is_ok(copy_params(null_value, null_copy.document, error)), "copy of dirty null");
    if (null_copy.document) {
      const ParamPayload zero{};
      check(std::memcmp(&params(*null_copy.document).value, &zero, sizeof(ParamPayload)) == 0,
            "null payload is zero");
    }
  }

  void matches_yaml_tree() {
    constexpr std::string_view yaml =
        "name: radar\n"
        "count: 3\n"
        "big: -9223372036854775808\n"
        "gain: -1.5\n"
        "tiny: 4.9406564584124654e-324\n"
        "enabled: true\n"
        "nothing: null\n"
        "empty_list: []\n"
        "empty_map: {}\n"
        "empty_text: ''\n"
        "quoted_number: '42'\n"
        "quantity: 77 GHz\n"
        "pair: {value: 1.5, unit: km}\n"
        "nested: {b: [1, 2.5, x, {c: false}, [[]]], a: {}}\n"
        "order: {z: 1, y: 2, x: 3}\n"
        "\"odd key\": \"\\u03a9\"\n";
    Owned parsed;
    parsed.document = config_compare::parse_tree(yaml);
    if (!parsed.document) return;
    const Params& source = params(*parsed.document);
    Error error{};
    Owned copy;
    check(is_ok(copy_params(source, copy.document, error)), "copy of parsed tree");
    if (!copy.document) return;
    check(same(params(*copy.document), source), "copy equals parse_yaml_tree structurally");
    check(json(*copy.document) == json(*parsed.document), "copy equals parse_yaml_tree as JSON");
    // A tree built in memory with the same content gives the same document.
    const ParamTree built =
        ParamTree::object()
            .set("name", "radar")
            .set("count", 3)
            .set("big", std::numeric_limits<std::int64_t>::min())
            .set("gain", -1.5)
            .set("tiny", std::numeric_limits<double>::denorm_min())
            .set("enabled", true)
            .set("nothing", ParamTree())
            .set("empty_list", ParamTree::list())
            .set("empty_map", ParamTree::object())
            .set("empty_text", "")
            .set("quoted_number", "42")
            .set("quantity", "77 GHz")
            .set("pair", ParamTree::object().set("value", 1.5).set("unit", "km"))
            .set("nested",
                 ParamTree::object()
                     .set("b",
                          ParamTree::list({1,
                                           2.5,
                                           "x",
                                           ParamTree::object().set("c", false),
                                           ParamTree::list({ParamTree::list()})}))
                     .set("a", ParamTree::object()))
            .set("order", ParamTree::object().set("z", 1).set("y", 2).set("x", 3))
            .set("odd key", "\u03a9");
    Owned from_tree;
    check(is_ok(copy_params(built.view(), from_tree.document, error)), "copy of built tree");
    if (from_tree.document)
      check(same(params(*from_tree.document), source), "built tree equals parsed YAML");
  }

  void refusals() {
    const Params one = ParamTree(1).view();
    const Params two = ParamTree(2).view();
    {
      const ParamEntry fields[] = {entry("a", one), entry("b", one), entry("a", two)};
      refused("duplicate key",
              object_value(fields, 3),
              StatusCode::invalid_argument,
              "$.a",
              "duplicate object key");
      const Params inner = object_value(fields, 3);
      const Params items[] = {one, inner};
      const ParamEntry outer[] = {entry("outer", list_value(items, 2))};
      refused("nested duplicate key",
              object_value(outer, 1),
              StatusCode::invalid_argument,
              "$.outer[1].a",
              "duplicate object key");
    }
    {
      const ParamEntry fields[] = {entry("a", one), entry("<<", one)};
      refused("merge key",
              object_value(fields, 2),
              StatusCode::invalid_argument,
              "$[\"<<\"]",
              "merge keys are not supported");
    }
    {
      const ParamEntry fields[] = {
          entry("x", ParamTree(std::numeric_limits<double>::quiet_NaN()).view())};
      refused("NaN",
              object_value(fields, 1),
              StatusCode::invalid_argument,
              "$.x",
              "nonfinite real value");
      const Params items[] = {one, ParamTree(-std::numeric_limits<double>::infinity()).view()};
      refused("infinity",
              list_value(items, 2),
              StatusCode::invalid_argument,
              "$[1]",
              "nonfinite real value");
    }
    {
      Params string{};
      string.kind = ParamKind::string;
      string.value.string = {nullptr, 3};
      refused("string without storage",
              string,
              StatusCode::invalid_argument,
              "$",
              "nonempty string has no storage");
      refused("list without storage",
              list_value(nullptr, 2),
              StatusCode::invalid_argument,
              "$",
              "nonempty array has no storage");
      const ParamEntry fields[] = {entry("o", object_value(nullptr, 1))};
      refused("object without storage",
              object_value(fields, 1),
              StatusCode::invalid_argument,
              "$.o",
              "nonempty array has no storage");
      const ParamEntry unnamed[] = {{{nullptr, 2}, one}};
      const ParamEntry holder[] = {entry("k", object_value(unnamed, 1))};
      refused("key without storage",
              object_value(holder, 1),
              StatusCode::invalid_argument,
              "$.k",
              "nonempty string has no storage");
    }
    {
      constexpr char bad[] = "ok\xff";
      const Params items[] = {one, text_value({bad, 3})};
      refused("invalid UTF-8 string",
              list_value(items, 2),
              StatusCode::invalid_argument,
              "$[1]",
              "string is not valid UTF-8");
      constexpr char overlong[] = "\xc0\xaf";
      const ParamEntry fields[] = {entry({overlong, 2}, one)};
      const ParamEntry holder[] = {entry("m", object_value(fields, 1))};
      refused("invalid UTF-8 key",
              object_value(holder, 1),
              StatusCode::invalid_argument,
              "$.m",
              "string is not valid UTF-8");
    }
    {
      Params unknown{};
      unknown.kind = static_cast<ParamKind>(42);
      const ParamEntry fields[] = {entry("u", unknown)};
      refused("unknown kind",
              object_value(fields, 1),
              StatusCode::invalid_argument,
              "$.u",
              "unknown parameter kind");
    }
    {
      Limits limits;
      limits.max_depth = 0;
      refused("invalid limits", one, StatusCode::invalid_argument, "$", {}, limits);
    }
  }

  void limits() {
    // [[[1]]]: four nodes, the deepest at depth 4.
    const Params leaf[] = {ParamTree(1).view()};
    const Params level3[] = {list_value(leaf, 1)};
    const Params level2[] = {list_value(level3, 1)};
    const Params deep = list_value(level2, 1);
    Limits limits;
    limits.max_depth = 4;
    copied("depth at limit", deep, limits);
    limits.max_depth = 3;
    refused("depth over limit",
            deep,
            StatusCode::work_limit,
            "$[0][0][0]",
            "expanded value depth or node limit exceeded",
            limits);
    limits = {};
    limits.max_nodes = 4;
    copied("nodes at limit", deep, limits);
    limits.max_nodes = 3;
    refused("nodes over limit",
            deep,
            StatusCode::work_limit,
            "$[0][0][0]",
            "expanded value depth or node limit exceeded",
            limits);

    // The same bounds hold for parse_yaml_tree on the same content.
    constexpr std::string_view yaml = "[[[1]]]";
    for (const auto& [depth, nodes, accepted] :
         {std::tuple{std::size_t{4}, std::size_t{4}, true},
          std::tuple{std::size_t{3}, std::size_t{4}, false},
          std::tuple{std::size_t{4}, std::size_t{3}, false}}) {
      Limits bound;
      bound.max_depth = depth;
      bound.max_nodes = nodes;
      Error error{};
      Document* parsed = nullptr;
      const bool yaml_ok = is_ok(parse_yaml_tree({yaml.data(), yaml.size()}, parsed, error, bound));
      destroy_document(parsed);
      Document* copy = nullptr;
      const Status status = copy_params(deep, copy, error, bound);
      destroy_document(copy);
      check(yaml_ok == accepted && is_ok(status) == accepted,
            "copy_params and parse_yaml_tree agree on depth " + std::to_string(depth) + " nodes " +
                std::to_string(nodes));
    }

    // A list longer than max_nodes is refused before its items are walked.
    const Params items[] = {leaf[0], leaf[0], leaf[0], leaf[0], leaf[0]};
    limits = {};
    limits.max_nodes = 4;
    refused("list count over node limit",
            list_value(items, 5),
            StatusCode::work_limit,
            "$",
            "array count exceeds limit",
            limits);

    limits = {};
    limits.max_string_bytes = 4;
    const ParamEntry fit[] = {entry("abcd", text_value("wxyz"))};
    copied("strings at byte limit", object_value(fit, 1), limits);
    const ParamEntry long_value[] = {entry("abcd", text_value("vwxyz"))};
    refused("string over byte limit",
            object_value(long_value, 1),
            StatusCode::work_limit,
            "$.abcd",
            "string byte limit exceeded",
            limits);
    const ParamEntry long_key[] = {entry("abcde", text_value("x"))};
    refused("key over byte limit",
            object_value(long_key, 1),
            StatusCode::work_limit,
            "$",
            "string byte limit exceeded",
            limits);
  }

  // A plain-value tree for the fixture schema, with every field present unless `minimal`.
  ParamTree fixture_input(bool bistatic, bool minimal) {
    ParamTree mode =
        ParamTree::object().set("type", bistatic ? "bi" : "mono").set("distance", 2000);
    if (bistatic) mode.set("receiver", "rx");
    ParamTree root = ParamTree::object().set("frequency", 6e8).set("mode", mode);
    if (minimal) return root;
    root.set("count", 4)
        .set("enabled", false)
        .set("color", "blue")
        .set("samples", ParamTree::list({1, 2, 3}))
        .set("note", "001")
        .set("backup_frequency", 7)
        .set("odd-key\"\\\n", "text")
        .set("nested",
             ParamTree::object()
                 .set("inner", ParamTree::object().set("level", 5).set("optional", "here"))
                 .set("enabled", false))
        .set("integer_enum", 7)
        .set("real_enum", 2.5)
        .set("exact_integer", std::int64_t{9007199254740995});
    return root;
  }

  void normalizers_agree() {
    const ParamSchema& schema = config_fixture::kRoot;
    struct Case {
      const char* name;
      ParamTree input;
    };
    const Case cases[] = {
        {"minimal monostatic", fixture_input(false, true)},
        {"minimal bistatic", fixture_input(true, true)},
        {"full monostatic", fixture_input(false, false)},
        {"full bistatic", fixture_input(true, false)},
        {"fields out of schema order",
         ParamTree::object()
             .set("mode", ParamTree::object().set("distance", 1.5).set("type", "mono"))
             .set("count", 1)
             .set("frequency", 1)},
    };
    for (const Case& test : cases) {
      const Params value = test.input.view();
      Error error{};
      Owned plain;
      Owned authored;
      check(is_ok(normalize_params(schema, value, plain.document, error)),
            std::string(test.name) + ": normalize_params: " + error.path + ": " + error.message);
      check(is_ok(normalize_authored_params(schema, value, authored.document, error)),
            std::string(test.name) + ": normalize_authored_params: " + error.path + ": " +
                error.message);
      if (!plain.document || !authored.document) continue;
      check(same(params(*plain.document), params(*authored.document)),
            std::string(test.name) + ": structurally identical");
      check(json(*plain.document) == json(*authored.document),
            std::string(test.name) + ": identical JSON");
    }

    // Both normalizers refuse the same plain-value errors.
    const ParamTree bad[] = {
        fixture_input(false, true).set("count", 9),
        fixture_input(false, true).set("count", 2.0),
        fixture_input(false, true).set("color", "green"),
        fixture_input(false, true).set("note", ParamTree()),
        fixture_input(false, true).set("extra", 1),
        fixture_input(false, true).set("samples", ParamTree::list()),
        fixture_input(false, true).set("mode", ParamTree::object().set("distance", 1)),
    };
    for (const ParamTree& input : bad) {
      Error error{};
      Document* plain = nullptr;
      Document* authored = nullptr;
      const Status first = normalize_params(schema, input.view(), plain, error);
      const std::string first_path = error.path;
      const Status second = normalize_authored_params(schema, input.view(), authored, error);
      check(first.code == StatusCode::invalid_argument && second.code == first.code &&
                first_path == error.path && plain == nullptr && authored == nullptr,
            "both normalizers refuse at " + first_path);
      destroy_document(plain);
      destroy_document(authored);
    }

    // Quantities are authored syntax: only normalize_authored_params converts them.
    const ParamTree quantities[] = {
        fixture_input(false, true).set("frequency", "600 MHz"),
        fixture_input(false, true)
            .set("frequency", ParamTree::object().set("value", 600).set("unit", "MHz")),
    };
    for (const ParamTree& input : quantities) {
      Error error{};
      Owned authored;
      check(is_ok(normalize_authored_params(schema, input.view(), authored.document, error)),
            "authored quantity accepted");
      if (authored.document) {
        const ParamTree normalized = ParamTree::from_params(params(*authored.document));
        check(normalized.find("frequency") && normalized.find("frequency")->real() == 6e8,
              "authored quantity converted to SI");
      }
      Document* const sentinel = reinterpret_cast<Document*>(std::uintptr_t{1});
      Document* plain = sentinel;
      check(normalize_params(schema, input.view(), plain, error).code ==
                    StatusCode::invalid_argument &&
                plain == sentinel && std::string_view(error.path) == "$.frequency",
            "normalize_params refuses a quantity at its field");
    }
  }

  void yaml_use_counter() {
    using config::detail::yaml_use_count;
    const ParamSchema& schema = config_fixture::kRoot;
    const ParamTree input = fixture_input(true, false);
    const std::uint64_t start = yaml_use_count();
    {
      Error error{};
      const Params value = input.view();
      Owned copy;
      Owned normalized;
      check(is_ok(copy_params(value, copy.document, error)), "counter: copy_params");
      check(is_ok(normalize_params(schema, value, normalized.document, error)),
            "counter: normalize_params");
      check(is_ok(validate_params(schema, value, error)), "counter: validate_params");
      check(is_ok(validate_schema(schema, error)), "counter: validate_schema");
      Document* refused_copy = nullptr;
      check(!is_ok(copy_params(ParamTree("\xff").view(), refused_copy, error)),
            "counter: refused copy_params");
      check(copy.document != nullptr, "counter: copy_params document");
      if (copy.document) {
        const ParamTree round_trip = ParamTree::from_params(params(*copy.document));
        check(same(round_trip.view(), value), "counter: tree round trip");
      }
      check(normalized.document != nullptr, "counter: normalize_params document");
      if (normalized.document)
        check(json(*normalized.document).size() > 2, "counter: normalized_json");
      Text* text = nullptr;
      check(is_ok(json_schema(schema, text, error)), "counter: json_schema");
      destroy_text(text);
      text = nullptr;
      check(is_ok(authored_json_schema(schema, text, error)), "counter: authored_json_schema");
      destroy_text(text);
      text = nullptr;
      check(is_ok(pydantic_source(schema, config_fixture::string("Config"), text, error)),
            "counter: pydantic_source");
      destroy_text(text);
    }
    check(yaml_use_count() == start, "no YAML use outside the YAML entry points");

    Error error{};
    Owned tree;
    constexpr std::string_view yaml = "a: 1\n";
    check(is_ok(parse_yaml_tree({yaml.data(), yaml.size()}, tree.document, error)),
          "counter: parse_yaml_tree");
    check(yaml_use_count() == start + 1, "parse_yaml_tree counts once");
    Owned authored;
    check(is_ok(normalize_authored_params(schema, input.view(), authored.document, error)),
          "counter: normalize_authored_params");
    check(yaml_use_count() == start + 2, "normalize_authored_params counts once");
    Document* failed = nullptr;
    check(!is_ok(parse_yaml(schema, {yaml.data(), yaml.size()}, failed, error)),
          "counter: refused parse_yaml");
    check(yaml_use_count() == start + 3, "a refused parse_yaml counts once");
    Owned changed;
    check(is_ok(override_yaml(*tree.document,
                              config_fixture::string("a"),
                              config_fixture::string("2"),
                              changed.document,
                              error)),
          "counter: override_yaml");
    check(yaml_use_count() == start + 4, "override_yaml counts once");
  }
}  // namespace

int main() {
  round_trips();
  matches_yaml_tree();
  refusals();
  limits();
  normalizers_agree();
  yaml_use_counter();
  std::cout << "copy_params checks: " << (config_compare::failures == 0 ? "PASS" : "FAIL") << '\n';
  return config_compare::failures == 0 ? 0 : 1;
}
