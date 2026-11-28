// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief config.param_tree: ParamTree construction, editing, copies, views and conversion.
 */
#include <cstddef>
#include <cstdint>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/config/tree.hpp>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "compare.hpp"

namespace {
  using namespace curf;
  using namespace curf::config;
  using config_compare::check;
  using config_compare::json;
  using config_compare::Owned;
  using config_compare::same;

  // Integer conversions that could lose a value, and characters, do not compile.
  static_assert(std::is_convertible_v<int, ParamTree>);
  static_assert(std::is_convertible_v<std::int64_t, ParamTree>);
  static_assert(std::is_convertible_v<std::uint32_t, ParamTree>);
  static_assert(std::is_convertible_v<double, ParamTree>);
  static_assert(std::is_convertible_v<const char*, ParamTree>);
  static_assert(std::is_convertible_v<std::string, ParamTree>);
  static_assert(std::is_convertible_v<std::string_view, ParamTree>);
  static_assert(!std::is_constructible_v<ParamTree, std::uint64_t>);
  static_assert(!std::is_constructible_v<ParamTree, unsigned long long>);
  static_assert(!std::is_constructible_v<ParamTree, std::size_t>);
  static_assert(!std::is_constructible_v<ParamTree, char>);
  static_assert(!std::is_constructible_v<ParamTree, std::nullptr_t>);
  // Pointers other than text would convert to bool; they are refused.
  static_assert(!std::is_constructible_v<ParamTree, const char8_t*>);
  static_assert(!std::is_constructible_v<ParamTree, const wchar_t*>);
  static_assert(!std::is_constructible_v<ParamTree, const int*>);
  static_assert(!std::is_constructible_v<ParamTree, int*>);
  static_assert(!std::is_constructible_v<ParamTree, const void*>);
  static_assert(std::is_convertible_v<bool, ParamTree>);
  static_assert(std::is_convertible_v<char*, ParamTree>);
  static_assert(std::is_convertible_v<float, ParamTree>);
  static_assert(std::is_convertible_v<long long, ParamTree>);
  static_assert(std::is_convertible_v<std::uint8_t, ParamTree>);
  // set and push on a temporary return the tree by value, so no reference can dangle.
  static_assert(std::is_same_v<decltype(ParamTree::object().set("k", 1)), ParamTree>);
  static_assert(std::is_same_v<decltype(ParamTree::list().push(1)), ParamTree>);
  static_assert(std::is_same_v<decltype(std::declval<ParamTree&>().set("k", 1)), ParamTree&>);
  static_assert(std::is_same_v<decltype(std::declval<ParamTree&>().push(1)), ParamTree&>);
  static_assert(std::is_nothrow_move_constructible_v<ParamTree>);
  static_assert(std::is_nothrow_move_assignable_v<ParamTree>);

  // copy_params of a tree's view, as normalized JSON.
  std::string copied_json(const ParamTree& tree) {
    Error error{};
    Owned copy;
    if (!is_ok(copy_params(tree.view(), copy.document, error)))
      return std::string("<") + error.path + ": " + error.message + ">";
    return json(*copy.document);
  }

  void constructors() {
    check(ParamTree().kind() == ParamKind::null, "default is null");
    check(ParamTree(0).kind() == ParamKind::integer && ParamTree(0).integer() == 0, "0 is integer");
    check(ParamTree(1).kind() == ParamKind::integer && ParamTree(1).integer() == 1, "1 is integer");
    check(ParamTree(-7L).integer() == -7, "long is integer");
    check(ParamTree(std::numeric_limits<std::int64_t>::min()).integer() ==
              std::numeric_limits<std::int64_t>::min(),
          "int64 minimum");
    check(ParamTree(std::numeric_limits<std::uint32_t>::max()).integer() == 4294967295LL,
          "uint32 maximum is integer");
    check(ParamTree(static_cast<short>(-3)).integer() == -3, "short is integer");
    check(ParamTree(static_cast<std::uint8_t>(255)).integer() == 255, "uint8 is integer");
    check(ParamTree(true).kind() == ParamKind::boolean && ParamTree(true).boolean(),
          "true is boolean");
    check(ParamTree(false).kind() == ParamKind::boolean && !ParamTree(false).boolean(),
          "false is boolean");
    check(ParamTree(1.0).kind() == ParamKind::real && ParamTree(1.0).real() == 1.0, "1.0 is real");
    check(ParamTree(1.5f).kind() == ParamKind::real && ParamTree(1.5f).real() == 1.5,
          "float is real");
    check(ParamTree("x").kind() == ParamKind::string && ParamTree("x").string() == "x",
          "literal is string");
    check(ParamTree("").kind() == ParamKind::string && ParamTree("").string().empty(),
          "empty literal is string");
    const char* null_text = nullptr;
    check(ParamTree(null_text).kind() == ParamKind::string && ParamTree(null_text).string().empty(),
          "null text is an empty string");
    std::string owned = "owned";
    const ParamTree from_string(owned);
    owned[0] = 'X';
    check(from_string.string() == "owned", "std::string is copied");
    std::string_view part = std::string_view("partial text").substr(0, 7);
    check(ParamTree(part).string() == "partial", "string_view keeps its length");
    const std::string embedded("a\0b", 3);
    check(ParamTree(embedded).string().size() == 3, "embedded NUL kept");
    check(ParamTree::list().kind() == ParamKind::list && ParamTree::list().size() == 0,
          "empty list");
    check(ParamTree::object().kind() == ParamKind::object && ParamTree::object().size() == 0,
          "empty object");
    const ParamTree items = ParamTree::list({0, 1, true, 1.0, "x"});
    check(items.size() == 5 && items.items()[0].kind() == ParamKind::integer &&
              items.items()[1].kind() == ParamKind::integer &&
              items.items()[2].kind() == ParamKind::boolean &&
              items.items()[3].kind() == ParamKind::real &&
              items.items()[4].kind() == ParamKind::string,
          "list items keep their kinds");
    // Accessors of another kind give the documented neutral value.
    check(ParamTree("1").integer() == 0 && ParamTree(1).real() == 0.0 && !ParamTree(1).boolean() &&
              ParamTree(1).string().empty() && ParamTree(1).size() == 0,
          "accessors of another kind");
  }

  void editing() {
    ParamTree map = ParamTree::object();
    ParamTree& same_map = map.set("a", 1).set("b", 2).set("c", 3);
    check(&same_map == &map, "set chains on the same tree");
    map.set("b", "two");
    check(map.size() == 3 && map.entries()[0].first == "a" && map.entries()[1].first == "b" &&
              map.entries()[2].first == "c" && map.entries()[1].second.string() == "two",
          "replacing a key keeps its position");
    check(map.find("c") && map.find("c")->integer() == 3, "find present");
    check(map.find("missing") == nullptr, "find absent");
    check(ParamTree(1).find("a") == nullptr && ParamTree::list().find("a") == nullptr,
          "find on a non-object");
    map.find("c")->set("inner", true);
    check(copied_json(map) == R"({"a":1,"b":"two","c":{"inner":true}})", "edit through find");

    ParamTree list = ParamTree::list();
    ParamTree& same_list = list.push(1).push("x").push(ParamTree::list({2}));
    check(&same_list == &list && list.size() == 3, "push chains on the same tree");
    check(copied_json(list) == R"([1,"x",[2]])", "pushed items in order");

    // Documented misuse: the node first becomes an empty object or list.
    ParamTree scalar = 5;
    scalar.set("k", 1);
    check(scalar.kind() == ParamKind::object && scalar.size() == 1 && scalar.integer() == 0,
          "set on a scalar makes an object");
    ParamTree null_node;
    null_node.set("k", 1);
    check(copied_json(null_node) == R"({"k":1})", "set on null makes an object");
    ParamTree from_list = ParamTree::list({1, 2});
    from_list.set("k", 3);
    check(copied_json(from_list) == R"({"k":3})", "set on a list discards the items");
    ParamTree from_object = ParamTree::object().set("x", 1);
    from_object.push(2);
    check(copied_json(from_object) == R"([2])", "push on an object discards the entries");
    ParamTree text = "text";
    text.push(true);
    check(copied_json(text) == R"([true])", "push on a string makes a list");

    // A key that points into the node being converted is copied first.
    ParamTree aliasing = "key";
    aliasing.set(aliasing.string(), 1);
    check(aliasing.size() == 1 && aliasing.entries()[0].first == "key", "aliased key");

    // A tree set or pushed into itself takes a copy of its earlier value.
    ParamTree self = ParamTree::object().set("a", 1);
    self.set("k", self);
    check(copied_json(self) == R"({"a":1,"k":{"a":1}})", "set a tree into itself");
    ParamTree items = ParamTree::list({1});
    items.push(items);
    check(copied_json(items) == R"([1,[1]])", "push a tree into itself");
    ParamTree scalar_self = 4;
    scalar_self.set("k", scalar_self);
    check(copied_json(scalar_self) == R"({"k":4})", "set a scalar into itself");

    // A chain on a temporary moves the tree along instead of copying it.
    ParamTree inner = ParamTree::list({1, 2, 3});
    const ParamTree* storage = &inner.items()[0];
    ParamTree chained = ParamTree::object().set("x", std::move(inner)).set("y", 2);
    check(&chained.find("x")->items()[0] == storage, "a chain on a temporary moves");
    check(copied_json(chained) == R"({"x":[1,2,3],"y":2})", "chained temporary");
    ParamTree pushed = ParamTree::list().push(1).push("two");
    check(copied_json(pushed) == R"([1,"two"])", "push chain on a temporary");
  }

  void copies() {
    ParamTree original = ParamTree::object()
                             .set("list", ParamTree::list({1, 2}))
                             .set("map", ParamTree::object().set("x", "y"));
    ParamTree copy = original;
    copy.find("list")->push(3);
    copy.find("map")->set("x", "changed");
    check(copied_json(original) == R"({"list":[1,2],"map":{"x":"y"}})", "copy is independent");
    check(copied_json(copy) == R"({"list":[1,2,3],"map":{"x":"changed"}})", "copy changed");

    ParamTree assigned = 7;
    assigned = original;
    check(copied_json(assigned) == copied_json(original), "copy assignment");
    const ParamTree& alias = assigned;
    assigned = alias;
    check(copied_json(assigned) == copied_json(original), "self copy assignment");

    ParamTree moved = std::move(copy);
    check(copy.kind() == ParamKind::null && copy.size() == 0, "moved-from tree is null");
    check(copied_json(moved) == R"({"list":[1,2,3],"map":{"x":"changed"}})", "move construct");
    ParamTree target = "old";
    target = std::move(moved);
    check(moved.kind() == ParamKind::null, "move-assigned-from tree is null");
    check(target.kind() == ParamKind::object && target.size() == 2, "move assignment");
    ParamTree& same_target = target;
    target = std::move(same_target);
    check(copied_json(target) == R"({"list":[1,2,3],"map":{"x":"changed"}})",
          "self move assignment keeps the tree");
    // A child moved into its parent replaces the parent with the child.
    ParamTree parent = ParamTree::object().set("k", ParamTree::list({1, 2})).set("other", 3);
    parent = std::move(*parent.find("k"));
    check(copied_json(parent) == R"([1,2])", "assigning a child into its parent");
    ParamTree copied_parent = ParamTree::object().set("k", ParamTree::object().set("z", 1));
    copied_parent = *copied_parent.find("k");
    check(copied_json(copied_parent) == R"({"z":1})", "copying a child into its parent");
    // Viewing an unchanged tree again reuses the storage of the first view.
    ParamTree element = ParamTree::list({"a", "b"});
    const Params before = element.view();
    const Params again = element.view();
    check(before.value.list.data == again.value.list.data && same(before, again),
          "repeated view reuses its storage");
  }

  void views() {
    const ParamTree tree = ParamTree::object()
                               .set("n", ParamTree())
                               .set("b", true)
                               .set("i", -4)
                               .set("r", 0.25)
                               .set("s", "text")
                               .set("l", ParamTree::list({1, ParamTree::list()}))
                               .set("o", ParamTree::object().set("z", 1).set("a", 2));
    const Params root = tree.view();
    check(root.kind == ParamKind::object && root.value.object.size == 7, "root object");
    if (root.kind != ParamKind::object || root.value.object.size != 7) return;
    const ParamEntry* fields = root.value.object.data;
    const char* names[] = {"n", "b", "i", "r", "s", "l", "o"};
    for (std::size_t index = 0; index < 7; ++index)
      check(config_compare::view(fields[index].name) == names[index], "view keeps order");
    check(fields[0].value.kind == ParamKind::null, "view null");
    check(fields[1].value.kind == ParamKind::boolean && fields[1].value.value.boolean,
          "view boolean");
    check(fields[2].value.kind == ParamKind::integer && fields[2].value.value.integer == -4,
          "view integer");
    check(fields[3].value.kind == ParamKind::real && fields[3].value.value.real == 0.25,
          "view real");
    check(fields[4].value.kind == ParamKind::string &&
              config_compare::view(fields[4].value.value.string) == "text",
          "view string");
    const ParamList list = fields[5].value.value.list;
    check(fields[5].value.kind == ParamKind::list && list.size == 2 &&
              list.data[0].value.integer == 1 && list.data[1].kind == ParamKind::list &&
              list.data[1].value.list.size == 0,
          "view list");
    const ParamObject object = fields[6].value.value.object;
    check(fields[6].value.kind == ParamKind::object && object.size == 2 &&
              config_compare::view(object.data[0].name) == "z" &&
              config_compare::view(object.data[1].name) == "a",
          "view object order");

    // The view is accepted by the params.hpp accessors.
    check(integer(root, "i", 0) == -4 && real(root, "r", 0) == 0.25 && boolean(root, "b"),
          "view through params.hpp accessors");
    // The view feeds copy_params unchanged.
    Error error{};
    Owned copy;
    check(is_ok(copy_params(root, copy.document, error)), "copy_params of view");
    if (copy.document) {
      check(same(params(*copy.document), root), "copy equals the view");
      check(json(*copy.document) ==
                R"({"n":null,"b":true,"i":-4,"r":0.25,"s":"text","l":[1,[]],"o":{"z":1,"a":2}})",
            "view JSON");
    }
  }

  void normalization() {
    static constexpr char kGainName[] = "gain";
    static constexpr char kLabelName[] = "label";
    static constexpr char kTagsName[] = "tags";
    static const ParamSchema kReal{.type = ParamType::real};
    static const ParamSchema kText{.type = ParamType::string};
    static const ParamSchema kTags{.type = ParamType::list, .element = &kText};
    static const ParamField kFields[] = {
        {{kGainName, 4}, &kReal, true, false, {}},
        {{kLabelName, 5}, &kText, false, true, string_value("none")},
        {{kTagsName, 4}, &kTags, false, false, {}},
    };
    static const ParamSchema kSchema{.type = ParamType::object,
                                     .fields = kFields,
                                     .field_count = 3};
    const ParamTree input =
        ParamTree::object().set("tags", ParamTree::list({"a", "b"})).set("gain", 2);
    Error error{};
    check(is_ok(validate_params(kSchema, input.view(), error)), "validate_params of a view");
    Owned normalized;
    check(is_ok(normalize_params(kSchema, input.view(), normalized.document, error)),
          "normalize_params of a view");
    if (normalized.document)
      check(json(*normalized.document) == R"({"gain":2,"label":"none","tags":["a","b"]})",
            "normalized in schema order with default and widened real");
    if (normalized.document)
      check(params(*normalized.document).value.object.data[0].value.kind == ParamKind::real,
            "integer widened to real");
    const ParamTree wrong = ParamTree::object().set("gain", "2 dB");
    Document* const sentinel = reinterpret_cast<Document*>(std::uintptr_t{1});
    Document* output = sentinel;
    check(normalize_params(kSchema, wrong.view(), output, error).code ==
                  StatusCode::invalid_argument &&
              output == sentinel && std::string_view(error.path) == "$.gain",
          "normalize_params refuses text for a real");
  }

  void conversion() {
    constexpr std::string_view yaml =
        "a: [1, 2.5, x, true, null, {}, []]\n"
        "b: {z: '7', y: 77 GHz}\n"
        "c: -0.0\n";
    Owned parsed;
    parsed.document = config_compare::parse_tree(yaml);
    if (!parsed.document) return;
    const ParamTree tree = ParamTree::from_params(params(*parsed.document));
    check(same(tree.view(), params(*parsed.document)), "from_params equals the source");
    check(tree.find("b")->find("z")->kind() == ParamKind::string &&
              tree.find("b")->find("y")->string() == "77 GHz",
          "from_params keeps authored text");
    ParamTree edited = tree;
    edited.find("b")->set("z", 7);
    check(tree.find("b")->find("z")->kind() == ParamKind::string,
          "from_params result is independent");

    // Malformed borrowed input converts defensively.
    Params missing{};
    missing.kind = ParamKind::list;
    missing.value.list = {nullptr, 3};
    check(ParamTree::from_params(missing).kind() == ParamKind::list &&
              ParamTree::from_params(missing).size() == 0,
          "list without storage converts as empty");
    Params unknown{};
    unknown.kind = static_cast<ParamKind>(42);
    check(ParamTree::from_params(unknown).kind() == ParamKind::null,
          "unknown kind converts as null");
  }
}  // namespace

int main() {
  constructors();
  editing();
  copies();
  views();
  normalization();
  conversion();
  std::cout << "ParamTree checks: " << (config_compare::failures == 0 ? "PASS" : "FAIL") << '\n';
  return config_compare::failures == 0 ? 0 : 1;
}
