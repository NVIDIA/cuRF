// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cmath>
#include <curf/simulator/config/params.hpp>
#include <iostream>
#include <limits>
#include <numbers>
#include <string>

#include "fixture.hpp"

namespace {
  using namespace curf;
  using namespace curf::config;
  int failures = 0;
  void check(bool condition, const char* name) {
    if (!condition) {
      std::cerr << "FAIL " << name << '\n';
      ++failures;
    }
  }
  std::string contents(Text* value) {
    const auto view = text(*value);
    std::string result(view.data, view.size);
    destroy_text(value);
    return result;
  }
  std::string normalized(const std::string& input, bool expect, const char* path = nullptr) {
    Error error{};
    Document* document = nullptr;
    const auto status =
        parse_yaml(config_fixture::kRoot, {input.data(), input.size()}, document, error);
    check(is_ok(status) == expect, input.c_str());
    if (!is_ok(status)) {
      if (path != nullptr)
        check(std::string(error.path).find(path) != std::string::npos, "field error path");
      check(document == nullptr, "failure leaves output untouched");
      return {};
    }
    Text* result = nullptr;
    check(is_ok(normalized_json(*document, result, error)), "normalized JSON");
    const auto value = contents(result);
    destroy_document(document);
    return value;
  }
  double quantity(ParamDimension dimension, const std::string& input, bool expect = true) {
    ParamSchema schema{.type = ParamType::real, .dimension = dimension};
    Error error{};
    Document* document = nullptr;
    const auto status = parse_yaml(schema, {input.data(), input.size()}, document, error);
    check(is_ok(status) == expect, input.c_str());
    if (!is_ok(status)) return 0;
    const auto result = params(*document).value.real;
    destroy_document(document);
    return result;
  }
}  // namespace

int main() {
  using namespace config_fixture;
  Error error{};
  check(is_ok(validate_schema(kRoot, error)), "fixture schema");
  const std::string base = "frequency: 600 MHz\nmode: {type: mono, distance: 2 km}\n";
  const auto value = normalized(base, true);
  check(value.find("\"frequency\":600000000") != std::string::npos, "frequency SI");
  check(value.find("\"distance\":2000") != std::string::npos, "distance SI");
  check(value.find("\"count\":2") != std::string::npos &&
            value.find("\"enabled\":true") != std::string::npos,
        "typed defaults");
  check(value.find("\"note\"") == std::string::npos, "missing optional field stays absent");
  check(value.find("\\u000a") != std::string::npos && value.find("\\\"") != std::string::npos,
        "escaped controls and quotes");
  normalized(base + "count: 4\nsamples: [1, 2, 3]\nnote: '001'\n", true);
  normalized("frequency: {value: 600, unit: MHz}\nmode: {distance: 2, type: bi, receiver: rx}\n",
             true);
  normalized("frequency: !!map {value: 600, unit: MHz}\nmode: {type: mono, distance: 2}\n", true);
  normalized("frequency: !!str {value: 600, unit: MHz}\nmode: {type: mono, distance: 2}\n",
             false,
             "frequency");
  normalized("frequency: !custom {value: 600, unit: MHz}\nmode: {type: mono, distance: 2}\n",
             false,
             "frequency");
  normalized("frequency: &f 600 MHz\nbackup_frequency: *f\nmode: {type: mono, distance: 2}\n",
             true);
  normalized(base + "count: '4'\n", false, "count");
  normalized("frequency: '600000000'\nmode: {type: mono, distance: 2}\n", false, "frequency");
  normalized(base + "enabled: 'true'\n", false, "enabled");
  normalized(base + "enabled: 1\n", false, "enabled");
  normalized(base + "note: 123\n", false, "note");
  normalized(base + "note: true\n", false, "note");
  normalized(base + "note: !!str 123\n", true);
  normalized(base + "count: 4.0\n", false, "count");
  normalized(base + "count: true\n", false, "count");
  normalized(base + "count: 0\n", false, "count");
  normalized(base + "count: 9\n", false, "count");
  normalized(base + "samples: []\n", false, "samples");
  normalized(base + "samples: [1, 2, 3, 4]\n", false, "samples");
  normalized(base + "samples: [1, '2']\n", false, "samples[1]");
  normalized(base + "color: green\n", false, "color");
  normalized(base + "note: null\n", false, "note");
  normalized(base + "extra: 1\n", false, "extra");
  normalized(base + "count: 2\ncount: 3\n", false, "count");
  normalized("frequency: 600 MHz\nmode: {type: mono, distance: 2, distance: 3}\n",
             false,
             "mode.distance");
  normalized("frequency: 600 MHz\nmode: {type: mono, distance: 2, typo: 1}\n", false, "mode.typo");
  normalized("frequency: 600 MHz\nmode: {type: unknown, distance: 2}\n", false, "mode.type");
  normalized("frequency: 600 MHz\nmode: {distance: 2}\n", false, "mode.type");
  normalized("frequency: 600 MHz\nmode: {type: bi, distance: 2}\n", false, "mode.receiver");
  normalized("mode: {type: mono, distance: 2}\n", false, "frequency");
  normalized("frequency: 2 km\nmode: {type: mono, distance: 2}\n", false, "frequency");
  normalized("frequency: .inf\nmode: {type: mono, distance: 2}\n", false, "frequency");
  normalized("frequency: 1e400\nmode: {type: mono, distance: 2}\n", false, "frequency");
  normalized("frequency: 600 MHz\nmode: {type: mono, distance: 2}\n---\n{}", false);
  normalized(base + "<<: {count: 3}\n", false, "<<");
  normalized(base + "? [a, b]\n: 1\n", false);
  normalized("frequency: !!bool true\nmode: {type: mono, distance: 2}\n", false, "frequency");

  check(std::abs(quantity(ParamDimension::time, "2 ms") - 0.002) < 1e-15, "time conversion");
  check(quantity(ParamDimension::length, "3 km") == 3000, "length conversion");
  check(quantity(ParamDimension::frequency, "2 GHz") == 2e9, "frequency conversion");
  check(quantity(ParamDimension::speed, "36 km/h") == 10, "speed conversion");
  check(quantity(ParamDimension::acceleration, "2 m/s^2") == 2, "acceleration conversion");
  check(std::abs(quantity(ParamDimension::angle, "180 deg") - std::numbers::pi) < 1e-15,
        "angle conversion");
  check(quantity(ParamDimension::power, "30 dBm") == 1, "dBm reference");
  check(quantity(ParamDimension::power, "0 dBW") == 1, "dBW reference");
  check(std::abs(quantity(ParamDimension::power, "3100 dBm") / 1e307 - 1) < 1e-14,
        "finite dBm result despite overflowing unscaled exponent");
  check(quantity(ParamDimension::power_gain, "20 dB") == 100, "power gain");
  check(quantity(ParamDimension::amplitude_gain, "20 dB") == 10, "amplitude gain");
  quantity(ParamDimension::power, "20 dB", false);
  quantity(ParamDimension::power_gain, "20 dBW", false);
  quantity(ParamDimension::amplitude_gain, "20 dBm", false);
  quantity(ParamDimension::none, "2 m", false);
  quantity(ParamDimension::power, "10000 dBW", false);
  quantity(ParamDimension::frequency, "'2'", false);

  ParamSchema invalid = kCount;
  invalid.minimum = integer(9);
  check(!is_ok(validate_schema(invalid, error)), "invalid interval");
  invalid = kCount;
  invalid.minimum = real(1);
  check(!is_ok(validate_schema(invalid, error)), "range type");
  invalid = config_fixture::kText;
  invalid.dimension = ParamDimension::time;
  check(!is_ok(validate_schema(invalid, error)), "dimension on wrong type");
  invalid = kFrequency;
  invalid.minimum = real(std::numeric_limits<double>::infinity());
  check(!is_ok(validate_schema(invalid, error)), "nonfinite bound");
  invalid = kCount;
  invalid.exclusive_minimum = true;
  check(!is_ok(validate_schema(invalid, error)), "exclusive bound on an integer");
  invalid = ParamSchema{.type = ParamType::real, .exclusive_maximum = true};
  check(!is_ok(validate_schema(invalid, error)), "exclusive bound without a bound");
  const ParamSchema open_unit{.type = ParamType::real,
                              .has_minimum = true,
                              .has_maximum = true,
                              .minimum = real(0),
                              .maximum = real(1),
                              .exclusive_minimum = true,
                              .exclusive_maximum = true};
  check(is_ok(validate_schema(open_unit, error)), "open interval schema");
  check(is_ok(validate_params(open_unit, real(0.5), error)), "open interval accepts interior");
  check(is_ok(validate_params(open_unit, real(std::numeric_limits<double>::denorm_min()), error)),
        "open interval accepts the smallest positive value");
  check(!is_ok(validate_params(open_unit, real(0), error)) &&
            std::string(error.message) == "value must be greater than the minimum",
        "open interval refuses its minimum");
  check(!is_ok(validate_params(open_unit, real(1), error)) &&
            std::string(error.message) == "value must be less than the maximum",
        "open interval refuses its maximum");
  check(!is_ok(validate_params(open_unit, real(-1), error)), "open interval refuses below");
  invalid = open_unit;
  invalid.maximum = real(0);
  check(!is_ok(validate_schema(invalid, error)), "empty exclusive range");
  {
    Text* schema_text = nullptr;
    check(is_ok(json_schema(open_unit, schema_text, error)), "open interval JSON schema");
    const std::string json = schema_text ? contents(schema_text) : std::string();
    check(json.find("\"exclusiveMinimum\":0") != std::string::npos &&
              json.find("\"exclusiveMaximum\":1") != std::string::npos &&
              json.find("\"minimum\"") == std::string::npos,
          "exclusive bounds in JSON schema");
  }
  {
    const auto components = [](double w, double x, double y, double z) {
      static Params storage[4];
      storage[0] = real(w), storage[1] = real(x), storage[2] = real(y), storage[3] = real(z);
      return Params{ParamKind::list, {.list = {storage, 4}}};
    };
    const auto norm = [](const std::array<double, 4>& q) {
      return std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    };
    const Params exact = components(1, 0, 0, 0);
    check(quaternion(&exact) == std::array<double, 4>{1, 0, 0, 0}, "unit quaternion as given");
    const Params rounded = components(0.99985, 0, 0.01745, 0);
    const std::array<double, 4> scaled = quaternion(&rounded);
    check(std::abs(norm(scaled) - 1) <= 1e-15 &&
              std::abs(scaled[2] / scaled[0] - 0.01745 / 0.99985) <= 1e-15,
          "five-digit quaternion is scaled to unit norm");
    bool refused = false;
    try {
      const Params far = components(0.99, 0, 0, 0);
      (void)quaternion(&far);
    } catch (const ParamError&) {
      refused = true;
    }
    check(refused, "quaternion with a norm 1e-2 from 1 is refused");
    check(quaternion(nullptr) == std::array<double, 4>{1, 0, 0, 0},
          "absent quaternion is identity");
  }
  ParamSchema cycle{.type = ParamType::list};
  cycle.element = &cycle;
  check(!is_ok(validate_schema(cycle, error)), "schema cycle");
  ParamField bad_fields[] = {{string("x"), &kCount, false, true, scalar_string(string("bad"))}};
  ParamSchema bad_default{.type = ParamType::object, .fields = bad_fields, .field_count = 1};
  check(!is_ok(validate_schema(bad_default, error)) &&
            std::string(error.path).find("default") != std::string::npos,
        "invalid typed default");
  bad_fields[0] = {string("x"), &kCount, true, true, integer(2)};
  check(!is_ok(validate_schema(bad_default, error)), "required with default");
  ParamField duplicate[] = {{string("x"), &config_fixture::kText, false, false, {}},
                            {string("x"), &config_fixture::kText, false, false, {}}};
  ParamSchema duplicate_schema{.type = ParamType::object, .fields = duplicate, .field_count = 2};
  check(!is_ok(validate_schema(duplicate_schema, error)), "duplicate schema fields");
  ParamSchema malformed_union = kMode;
  malformed_union.discriminator = string("missing");
  check(!is_ok(validate_schema(malformed_union, error)), "invalid discriminator");

  Document* unchanged = reinterpret_cast<Document*>(std::uintptr_t{1});
  const auto sentinel = unchanged;
  const std::string bad = "count: 2";
  check(!is_ok(parse_yaml(kRoot, {bad.data(), bad.size()}, unchanged, error)) &&
            unchanged == sentinel,
        "pointer unchanged on failure");
  Limits limited;
  limited.max_input_bytes = 4;
  check(parse_yaml(kRoot, {base.data(), base.size()}, unchanged, error, limited).code ==
                StatusCode::work_limit &&
            unchanged == sentinel,
        "input byte limit");
  limited = {};
  limited.max_depth = 2;
  check(!is_ok(validate_schema(kRoot, error, limited)), "schema depth limit");
  limited = {};
  limited.max_output_bytes = 4;
  Text* output_sentinel = reinterpret_cast<Text*>(std::uintptr_t{1});
  check(json_schema(kRoot, output_sentinel, error, limited).code == StatusCode::work_limit &&
            output_sentinel == reinterpret_cast<Text*>(std::uintptr_t{1}),
        "output byte limit");
  ParamSchema list_scalar{.type = ParamType::list, .element = &kCount};
  const std::string deep = std::string(100, '[') + "1" + std::string(100, ']');
  limited = {};
  limited.max_depth = 8;
  check(parse_yaml(list_scalar, {deep.data(), deep.size()}, unchanged, error, limited).code ==
            StatusCode::work_limit,
        "preparse nesting limit");

  Document* existing = nullptr;
  check(is_ok(parse_yaml(kRoot, {base.data(), base.size()}, existing, error)),
        "document for export bounds");
  if (existing != nullptr) {
    limited = {};
    limited.max_nodes = 2;
    check(normalized_json(*existing, output_sentinel, error, limited).code ==
                  StatusCode::work_limit &&
              output_sentinel == reinterpret_cast<Text*>(std::uintptr_t{1}),
          "existing document export node limit");
    limited = {};
    limited.max_depth = 2;
    check(normalized_json(*existing, output_sentinel, error, limited).code ==
                  StatusCode::work_limit &&
              output_sentinel == reinterpret_cast<Text*>(std::uintptr_t{1}),
          "existing document export depth limit");
    destroy_document(existing);
  }
  constexpr char long_string[] = "'a string longer than the later export limit'";
  existing = nullptr;
  check(is_ok(parse_yaml(config_fixture::kText,
                         {long_string, sizeof(long_string) - 1},
                         existing,
                         error)),
        "string document for export bounds");
  if (existing != nullptr) {
    limited = {};
    limited.max_string_bytes = 4;
    check(normalized_json(*existing, output_sentinel, error, limited).code ==
                  StatusCode::work_limit &&
              output_sentinel == reinterpret_cast<Text*>(std::uintptr_t{1}),
          "existing document export string limit");
    destroy_document(existing);
  }

  ParamSchema full_integer{.type = ParamType::integer};
  for (const std::string input : {"9223372036854775807", "-9223372036854775808"}) {
    Document* document = nullptr;
    check(is_ok(parse_yaml(full_integer, {input.data(), input.size()}, document, error)),
          "int64 boundary");
    destroy_document(document);
  }
  const std::string overflow = "9223372036854775808";
  check(!is_ok(parse_yaml(full_integer, {overflow.data(), overflow.size()}, unchanged, error)),
        "int64 overflow");
  const ParamSchema alias_list{.type = ParamType::list, .element = &full_integer};
  const ParamSchema alias_outer{.type = ParamType::list, .element = &alias_list};
  constexpr char cyclic_alias[] = "&self [*self]";
  check(parse_yaml(alias_outer, {cyclic_alias, sizeof(cyclic_alias) - 1}, unchanged, error).code ==
                StatusCode::invalid_argument &&
            unchanged == sentinel,
        "alias cycle rejects without retaining output");
  const ParamField alias_fields[] = {{string("a"), &alias_list, true, false, {}},
                                     {string("b"), &alias_list, true, false, {}},
                                     {string("c"), &alias_list, true, false, {}}};
  const ParamSchema alias_schema{.type = ParamType::object,
                                 .fields = alias_fields,
                                 .field_count = 3};
  constexpr char expanded_alias[] = "a: &a [1, 2, 3, 4, 5]\nb: *a\nc: *a\n";
  limited = {};
  limited.max_nodes = 15;
  check(parse_yaml(alias_schema,
                   {expanded_alias, sizeof(expanded_alias) - 1},
                   unchanged,
                   error,
                   limited)
                    .code == StatusCode::work_limit &&
            unchanged == sentinel && std::string(error.path) == "$.c[1]",
        "expanded aliases exceed node budget after authored input passes");
  limited.max_nodes = 19;
  existing = nullptr;
  check(is_ok(parse_yaml(alias_schema,
                         {expanded_alias, sizeof(expanded_alias) - 1},
                         existing,
                         error,
                         limited)),
        "same aliases fit exact expanded-node budget");
  destroy_document(existing);
  for (std::int64_t value : {9007199254740993LL, 9007199254740994LL, 9007199254740997LL})
    check(is_ok(validate_params(kExactInteger, integer(value), error)),
          "exact range above binary64 integer precision");
  for (std::int64_t value : {9007199254740992LL, 9007199254740998LL})
    check(!is_ok(validate_params(kExactInteger, integer(value), error)),
          "exact range excludes adjacent integer");
  check(is_ok(validate_params(kIntegerEnum, integer(3), error)), "integer enum accepts member");
  check(!is_ok(validate_params(kIntegerEnum, integer(2), error)), "integer enum rejects nonmember");
  check(!is_ok(validate_params(kIntegerEnum, boolean(true), error)), "integer enum rejects bool");
  check(is_ok(validate_params(kRealEnum, real(1.25), error)), "real enum accepts member");
  check(!is_ok(validate_params(kRealEnum, real(1.5), error)), "real enum rejects nonmember");
  const auto nested_json = normalized(base, true);
  check(nested_json.find(
            "\"nested\":{\"inner\":{\"label\":\"child\",\"level\":3},\"enabled\":true}") !=
            std::string::npos,
        "nested object defaults are inserted recursively");
  Params real_from_integer = integer(5);
  check(is_ok(validate_params(kFrequency, real_from_integer, error)),
        "normalized integer accepted by real");
  Params nonfinite = real(std::numeric_limits<double>::quiet_NaN());
  check(!is_ok(validate_params(kFrequency, nonfinite, error)), "normalized NaN rejected");

  Text* first = nullptr;
  Text* second = nullptr;
  check(is_ok(json_schema(kRoot, first, error)) && is_ok(describe(kRoot, second, error)),
        "schema and description export");
  const auto schema_text = contents(first);
  check(schema_text == contents(second) && schema_text.find("2020-12") != std::string::npos,
        "deterministic schema dialect");
  first = nullptr;
  check(is_ok(pydantic_source(kRoot, string("Config"), first, error)), "pydantic source export");
  check(contents(first).find("validate_config") != std::string::npos,
        "executable generator function");
  check(!is_ok(pydantic_source(kRoot, string("invalid-name"), output_sentinel, error)),
        "invalid generated identifier");
  Document* authored = nullptr;
  const std::string authored_input = "stage-main: {params: {factor-gain: 1}}";
  check(is_ok(parse_yaml_tree({authored_input.data(), authored_input.size()}, authored, error)),
        "authored hyphenated names parse");
  if (authored) {
    Document* changed = nullptr;
    check(is_ok(override_yaml(*authored,
                              string("stage-main.params.factor-gain"),
                              string("4"),
                              changed,
                              error)),
          "hyphenated existing override succeeds");
    if (changed) {
      first = nullptr;
      check(is_ok(normalized_json(*changed, first, error)), "hyphenated override serializes");
      if (first)
        check(contents(first) == "{\"stage-main\":{\"params\":{\"factor-gain\":4}}}",
              "hyphenated override changes expected leaf");
      destroy_document(changed);
    }
    first = nullptr;
    check(is_ok(normalized_json(*authored, first, error)), "original authored tree serializes");
    if (first)
      check(contents(first) == "{\"stage-main\":{\"params\":{\"factor-gain\":1}}}",
            "hyphenated override preserves original tree");
    destroy_document(authored);
  }
  std::cout << "configuration checks: " << (failures == 0 ? "PASS" : "FAIL") << '\n';
  return failures == 0 ? 0 : 1;
}
