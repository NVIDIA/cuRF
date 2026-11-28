// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Parameter schemas: validation, YAML parsing with unit conversion, overrides and export.
 *
 * Validation errors are thrown internally as Problem and turned into a Status
 * plus a caller-owned Error (path and message) at the public boundary. Every
 * walk is bounded by Limits. Exports produce JSON Schema and a generated
 * Pydantic module.
 */
#include <yaml-cpp/eventhandler.h>
#include <yaml-cpp/parser.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <curf/simulator/config/schema.hpp>
#include <limits>
#include <memory>
#include <new>
#include <numbers>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace curf::config {
  namespace {
    // Calls into the YAML-reading entry points; see detail::yaml_use_count.
    std::atomic<std::uint64_t> yaml_uses{0};

    void count_yaml_use() noexcept { yaml_uses.fetch_add(1, std::memory_order_relaxed); }

    using YamlField = std::pair<std::string, YAML::Node>;
    using YamlFields = std::vector<YamlField>;

    // A Params tree that owns its strings and arrays. Call bind() after the
    // tree is complete to point every view at the owned storage.
    struct OwnedValue {
      Params view{};
      std::string string;
      std::vector<OwnedValue> children;
      std::vector<std::string> names;
      std::vector<Params> list;
      std::vector<ParamEntry> object;

      void bind() {
        for (OwnedValue& child : children) child.bind();
        if (view.kind == ParamKind::string) view.value.string = {string.data(), string.size()};
        if (view.kind == ParamKind::list) {
          list.reserve(children.size());
          for (const OwnedValue& child : children) list.push_back(child.view);
          view.value.list = {list.data(), list.size()};
        }
        if (view.kind == ParamKind::object) {
          object.reserve(children.size());
          for (std::size_t index = 0; index < children.size(); ++index)
            object.push_back({{names[index].data(), names[index].size()}, children[index].view});
          view.value.object = {object.data(), object.size()};
        }
      }
    };

    // Thrown by reject() and caught by guarded() at the public API boundary.
    struct Problem {
      StatusCode code;
      std::string path;
      std::string message;
    };

    [[noreturn]] void reject(const std::string& path,
                             const std::string& message,
                             StatusCode code = StatusCode::invalid_argument) {
      throw Problem{code, path, message};
    }

    std::string_view raw(ParamString value) {
      return {value.data == nullptr ? "" : value.data, value.size};
    }

    // Strict UTF-8: rejects overlong forms, surrogates and code points above U+10FFFF.
    bool utf8(std::string_view value) {
      for (std::size_t index = 0; index < value.size();) {
        const auto first = static_cast<unsigned char>(value[index++]);
        if (first < 0x80) continue;
        unsigned count = 0;
        std::uint32_t code = 0;
        std::uint32_t minimum = 0;
        if (first >= 0xc2 && first <= 0xdf) {
          count = 1;
          code = first & 0x1f;
          minimum = 0x80;
        } else if (first >= 0xe0 && first <= 0xef) {
          count = 2;
          code = first & 0xf;
          minimum = 0x800;
        } else if (first >= 0xf0 && first <= 0xf4) {
          count = 3;
          code = first & 7;
          minimum = 0x10000;
        } else
          return false;
        if (count > value.size() - index) return false;
        for (unsigned part = 0; part < count; ++part) {
          const auto byte = static_cast<unsigned char>(value[index++]);
          if ((byte & 0xc0) != 0x80) return false;
          code = (code << 6) | (byte & 0x3f);
        }
        if (code < minimum || code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff)) return false;
      }
      return true;
    }

    std::string string_value(ParamString value, const Limits& limits, const std::string& path) {
      if (value.size != 0 && value.data == nullptr) reject(path, "nonempty string has no storage");
      if (value.size > limits.max_string_bytes)
        reject(path, "string byte limit exceeded", StatusCode::work_limit);
      if (!utf8(raw(value))) reject(path, "string is not valid UTF-8");
      return std::string(raw(value));
    }

    // JSON string literal.
    std::string quoted(std::string_view input) {
      static constexpr char digits[] = "0123456789abcdef";
      std::string output = "\"";
      for (const char character : input) {
        const auto byte = static_cast<unsigned char>(character);
        if (character == '"' || character == '\\') {
          output += '\\';
          output += character;
        } else if (byte < 0x20) {
          output += "\\u00";
          output += digits[byte >> 4];
          output += digits[byte & 15];
        } else
          output += character;
      }
      output += '"';
      return output;
    }

    std::string python_quoted(std::string_view input) {
      // Pick the delimiter that needs fewer escapes, as the Python formatter does.
      const char delimiter =
          std::count(input.begin(), input.end(), '"') > std::count(input.begin(), input.end(), '\'')
              ? '\''
              : '"';
      std::string result(1, delimiter);
      for (const char character : input) {
        if (character == '\\' || character == delimiter) result += '\\';
        result += character;
      }
      result += delimiter;
      return result;
    }

    // parent.name for identifier-like names, parent["name"] otherwise.
    std::string field_path(const std::string& parent, std::string_view name) {
      const bool simple = !name.empty() && std::all_of(name.begin(), name.end(), [](char value) {
        return (value >= 'a' && value <= 'z') || (value >= 'A' && value <= 'Z') ||
               (value >= '0' && value <= '9') || value == '_';
      });
      return parent + (simple ? "." + std::string(name) : "[" + quoted(name) + "]");
    }

    // Counts value nodes against Limits while a tree is walked.
    struct Budget {
      const Limits& limits;
      std::size_t nodes = 0;

      void enter(std::size_t depth, const std::string& path) {
        if (depth > limits.max_depth || ++nodes > limits.max_nodes)
          reject(path, "expanded value depth or node limit exceeded", StatusCode::work_limit);
      }
    };

    void check_limits(const Limits& limits) {
      if (limits.max_input_bytes == 0 || limits.max_nodes == 0 || limits.max_depth == 0 ||
          limits.max_depth > 256 || limits.max_string_bytes == 0 || limits.max_schema_nodes == 0 ||
          limits.max_output_bytes == 0)
        reject("$", "limits must be positive; maximum depth cannot exceed 256");
    }

    template <typename T>
    void check_array(const T* pointer,
                     std::size_t count,
                     std::size_t limit,
                     const std::string& path) {
      if (count != 0 && pointer == nullptr) reject(path, "nonempty array has no storage");
      if (count > limit) reject(path, "array count exceeds limit", StatusCode::work_limit);
    }

    bool equal_scalar(const Params& lhs, const Params& rhs) {
      if (lhs.kind != rhs.kind) return false;
      switch (lhs.kind) {
        case ParamKind::boolean:
          return lhs.value.boolean == rhs.value.boolean;
        case ParamKind::integer:
          return lhs.value.integer == rhs.value.integer;
        case ParamKind::real:
          return lhs.value.real == rhs.value.real;
        case ParamKind::string:
          return raw(lhs.value.string) == raw(rhs.value.string);
        default:
          return false;
      }
    }

    ParamKind scalar_kind(ParamType type) {
      switch (type) {
        case ParamType::boolean:
          return ParamKind::boolean;
        case ParamType::integer:
          return ParamKind::integer;
        case ParamType::real:
          return ParamKind::real;
        case ParamType::string:
          return ParamKind::string;
        default:
          return ParamKind::null;
      }
    }

    OwnedValue build_value(const ParamSchema& schema,
                           const Params& input,
                           Budget& budget,
                           std::size_t depth,
                           const std::string& path);

    // Checks a schema tree for cycles, inconsistent members and invalid
    // defaults. Each default is also validated against its own schema.
    struct SchemaCheck {
      const Limits& limits;
      std::size_t nodes = 0;
      std::vector<const ParamSchema*> ancestors;
      Budget default_budget;

      explicit SchemaCheck(const Limits& value) : limits(value), default_budget{value} {}

      void walk(const ParamSchema& schema, std::size_t depth, const std::string& path) {
        if (depth > limits.max_depth || ++nodes > limits.max_schema_nodes)
          reject(path, "schema depth or node limit exceeded", StatusCode::work_limit);
        if (std::find(ancestors.begin(), ancestors.end(), &schema) != ancestors.end())
          reject(path, "schema cycle");
        ancestors.push_back(&schema);
        string_value(schema.description, limits, path);
        check_range(schema, path);
        check_enum(schema, path);
        if (schema.type != ParamType::list && (schema.element != nullptr || schema.min_items != 0 ||
                                               schema.has_max_items || schema.max_items != 0))
          reject(path, "list members on nonlist schema");
        if (schema.type != ParamType::object &&
            (schema.fields != nullptr || schema.field_count != 0))
          reject(path, "object members on nonobject schema");
        if (schema.type != ParamType::tagged_union &&
            (schema.discriminator.size != 0 || schema.discriminator.data != nullptr ||
             schema.variants != nullptr || schema.variant_count != 0))
          reject(path, "union members on nonunion schema");
        switch (schema.type) {
          case ParamType::boolean:
          case ParamType::integer:
          case ParamType::real:
          case ParamType::string:
            break;
          case ParamType::list:
            if (schema.element == nullptr) reject(path, "list element schema is missing");
            if ((!schema.has_max_items && schema.max_items != 0) ||
                (schema.has_max_items && schema.min_items > schema.max_items))
              reject(path, "invalid list length bounds");
            walk(*schema.element, depth + 1, path + "[]");
            break;
          case ParamType::object:
            walk_object_fields(schema, depth, path);
            break;
          case ParamType::tagged_union:
            walk_union_variants(schema, depth, path);
            break;
          default:
            reject(path, "unknown schema type");
        }
        ancestors.pop_back();
      }

      // Checks the numeric range bounds and their consistency with the schema type.
      static void check_range(const ParamSchema& schema, const std::string& path) {
        const bool numeric = schema.type == ParamType::integer || schema.type == ParamType::real;
        if (schema.dimension < ParamDimension::none ||
            schema.dimension > ParamDimension::amplitude_gain)
          reject(path, "unknown dimension");
        if (schema.type != ParamType::real && schema.dimension != ParamDimension::none)
          reject(path, "only real schemas can carry dimensions");
        if (!numeric && (schema.has_minimum || schema.has_maximum))
          reject(path, "range on nonnumeric schema");
        if (!schema.has_minimum && schema.minimum.kind != ParamKind::null)
          reject(path, "inactive minimum is not null");
        if (!schema.has_maximum && schema.maximum.kind != ParamKind::null)
          reject(path, "inactive maximum is not null");
        for (const std::pair<bool, const Params*>& bound :
             {std::pair{schema.has_minimum, &schema.minimum},
              std::pair{schema.has_maximum, &schema.maximum}}) {
          if (bound.first &&
              (bound.second->kind != scalar_kind(schema.type) ||
               (schema.type == ParamType::real && !std::isfinite(bound.second->value.real))))
            reject(path, "range bound has wrong type or is nonfinite");
        }
        if ((schema.exclusive_minimum && (!schema.has_minimum || schema.type != ParamType::real)) ||
            (schema.exclusive_maximum && (!schema.has_maximum || schema.type != ParamType::real)))
          reject(path, "exclusive bound needs an active real bound");
        if (schema.has_minimum && schema.has_maximum &&
            (schema.type == ParamType::integer
                 ? schema.minimum.value.integer > schema.maximum.value.integer
                 : schema.minimum.value.real > schema.maximum.value.real))
          reject(path, "minimum exceeds maximum");
        if (schema.has_minimum && schema.has_maximum && schema.type == ParamType::real &&
            (schema.exclusive_minimum || schema.exclusive_maximum) &&
            schema.minimum.value.real >= schema.maximum.value.real)
          reject(path, "exclusive range is empty");
      }

      // Checks the enum values: type, finiteness, range and uniqueness.
      void check_enum(const ParamSchema& schema, const std::string& path) const {
        const bool numeric = schema.type == ParamType::integer || schema.type == ParamType::real;
        const bool scalar = scalar_kind(schema.type) != ParamKind::null;
        check_array(schema.enum_values, schema.enum_count, limits.max_schema_nodes, path);
        if (!scalar && (schema.enum_count != 0 || schema.enum_values != nullptr))
          reject(path, "enum on nonscalar schema");
        for (std::size_t index = 0; index < schema.enum_count; ++index) {
          const Params& value = schema.enum_values[index];
          if (value.kind != scalar_kind(schema.type)) reject(path, "enum value has wrong type");
          if (value.kind == ParamKind::real && !std::isfinite(value.value.real))
            reject(path, "nonfinite enum");
          if (value.kind == ParamKind::string) string_value(value.value.string, limits, path);
          if (numeric &&
              ((schema.has_minimum &&
                (value.kind == ParamKind::integer
                     ? value.value.integer < schema.minimum.value.integer
                     : value.value.real < schema.minimum.value.real ||
                           (schema.exclusive_minimum &&
                            value.value.real == schema.minimum.value.real))) ||
               (schema.has_maximum && (value.kind == ParamKind::integer
                                           ? value.value.integer > schema.maximum.value.integer
                                           : value.value.real > schema.maximum.value.real ||
                                                 (schema.exclusive_maximum &&
                                                  value.value.real == schema.maximum.value.real)))))
            reject(path, "enum value outside range");
          for (std::size_t prior = 0; prior < index; ++prior)
            if (equal_scalar(value, schema.enum_values[prior]))
              reject(path, "duplicate enum value");
        }
      }

      void walk_object_fields(const ParamSchema& schema,
                              std::size_t depth,
                              const std::string& path) {
        check_array(schema.fields, schema.field_count, limits.max_schema_nodes, path);
        for (std::size_t index = 0; index < schema.field_count; ++index) {
          const ParamField& field = schema.fields[index];
          const std::string name = string_value(field.name, limits, path);
          const std::string next = field_path(path, name);
          if (name.empty() || name == "<<") reject(next, "empty or reserved field name");
          if (field.schema == nullptr) reject(next, "field schema is missing");
          if (field.required && field.has_default) reject(next, "required field has a default");
          if (!field.has_default && field.default_value.kind != ParamKind::null)
            reject(next, "inactive default is not null");
          for (std::size_t prior = 0; prior < index; ++prior)
            if (raw(schema.fields[prior].name) == name) reject(next, "duplicate schema field");
          walk(*field.schema, depth + 1, next);
          if (field.has_default)
            build_value(*field.schema,
                        field.default_value,
                        default_budget,
                        depth + 1,
                        next + "<default>");
        }
      }

      void walk_union_variants(const ParamSchema& schema,
                               std::size_t depth,
                               const std::string& path) {
        const std::string discriminator = string_value(schema.discriminator, limits, path);
        if (discriminator.empty() || discriminator == "<<")
          reject(path, "union discriminator is missing or reserved");
        check_array(schema.variants, schema.variant_count, limits.max_schema_nodes, path);
        if (schema.variant_count < 2) reject(path, "union requires at least two variants");
        for (std::size_t index = 0; index < schema.variant_count; ++index) {
          const ParamVariant& variant = schema.variants[index];
          const std::string tag = string_value(variant.tag, limits, path);
          if (tag.empty() || variant.schema == nullptr || variant.schema->type != ParamType::object)
            reject(path, "invalid union variant");
          for (std::size_t prior = 0; prior < index; ++prior)
            if (raw(schema.variants[prior].tag) == tag) reject(path, "duplicate union tag");
          std::string variant_path = path;
          variant_path += "<";
          variant_path += tag;
          variant_path += ">";
          walk(*variant.schema, depth + 1, variant_path);
          const ParamField* field = nullptr;
          for (std::size_t child = 0; child < variant.schema->field_count; ++child)
            if (raw(variant.schema->fields[child].name) == discriminator)
              field = &variant.schema->fields[child];
          if (field == nullptr || !field->required || field->has_default ||
              field->schema->type != ParamType::string || field->schema->enum_count != 1 ||
              raw(field->schema->enum_values[0].value.string) != tag)
            reject(path, "variant discriminator must be a required singleton string enum");
        }
      }
    };

    void check_schema(const ParamSchema& schema, const Limits& limits) {
      check_limits(limits);
      SchemaCheck check(limits);
      check.walk(schema, 1, "$");
    }

    // Validates an SI-normalized value against the schema and returns an owned
    // copy with defaults filled in. Integers are widened where a real is expected.
    OwnedValue build_value(const ParamSchema& schema,
                           const Params& input,
                           Budget& budget,
                           std::size_t depth,
                           const std::string& path) {
      budget.enter(depth, path);
      OwnedValue result;
      const ParamKind expected = scalar_kind(schema.type);
      if (expected != ParamKind::null) {
        result.view = input;
        if (expected == ParamKind::real && input.kind == ParamKind::integer) {
          result.view.kind = ParamKind::real;
          result.view.value.real = static_cast<double>(input.value.integer);
        } else if (input.kind != expected)
          reject(path, "wrong scalar type");
        if (expected == ParamKind::real && !std::isfinite(result.view.value.real))
          reject(path, "nonfinite real value");
        if (expected == ParamKind::string)
          result.string = string_value(input.value.string, budget.limits, path);
        if (schema.has_minimum && (expected == ParamKind::integer
                                       ? result.view.value.integer < schema.minimum.value.integer
                                       : result.view.value.real < schema.minimum.value.real))
          reject(path, "value below minimum");
        if (schema.exclusive_minimum && result.view.value.real == schema.minimum.value.real)
          reject(path, "value must be greater than the minimum");
        if (schema.has_maximum && (expected == ParamKind::integer
                                       ? result.view.value.integer > schema.maximum.value.integer
                                       : result.view.value.real > schema.maximum.value.real))
          reject(path, "value above maximum");
        if (schema.exclusive_maximum && result.view.value.real == schema.maximum.value.real)
          reject(path, "value must be less than the maximum");
        if (schema.enum_count != 0) {
          bool found = false;
          for (std::size_t index = 0; index < schema.enum_count; ++index)
            found |= equal_scalar(result.view, schema.enum_values[index]);
          if (!found) reject(path, "value is not in enum");
        }
        return result;
      }
      if (schema.type == ParamType::list) {
        if (input.kind != ParamKind::list) reject(path, "expected list");
        check_array(input.value.list.data, input.value.list.size, budget.limits.max_nodes, path);
        if (input.value.list.size < schema.min_items ||
            (schema.has_max_items && input.value.list.size > schema.max_items))
          reject(path, "list length outside bounds");
        result.view.kind = ParamKind::list;
        result.children.reserve(input.value.list.size);
        for (std::size_t index = 0; index < input.value.list.size; ++index)
          result.children.push_back(build_value(*schema.element,
                                                input.value.list.data[index],
                                                budget,
                                                depth + 1,
                                                path + "[" + std::to_string(index) + "]"));
        return result;
      }
      if (input.kind != ParamKind::object) reject(path, "expected object");
      check_array(input.value.object.data, input.value.object.size, budget.limits.max_nodes, path);
      for (std::size_t index = 0; index < input.value.object.size; ++index) {
        const std::string name =
            string_value(input.value.object.data[index].name, budget.limits, path);
        if (name == "<<") reject(field_path(path, name), "merge keys are not supported");
        for (std::size_t prior = 0; prior < index; ++prior)
          if (raw(input.value.object.data[prior].name) == name)
            reject(field_path(path, name), "duplicate object key");
      }
      if (schema.type == ParamType::tagged_union) {
        const Params* discriminator = nullptr;
        for (std::size_t index = 0; index < input.value.object.size; ++index)
          if (raw(input.value.object.data[index].name) == raw(schema.discriminator))
            discriminator = &input.value.object.data[index].value;
        const std::string next = field_path(path, raw(schema.discriminator));
        if (discriminator == nullptr || discriminator->kind != ParamKind::string)
          reject(next, "union tag is missing or has wrong type");
        string_value(discriminator->value.string, budget.limits, next);
        for (std::size_t index = 0; index < schema.variant_count; ++index)
          if (raw(discriminator->value.string) == raw(schema.variants[index].tag))
            return build_value(*schema.variants[index].schema, input, budget, depth + 1, path);
        reject(next, "unknown union tag");
      }
      for (std::size_t index = 0; index < input.value.object.size; ++index) {
        const std::string_view name = raw(input.value.object.data[index].name);
        bool found = false;
        for (std::size_t field = 0; field < schema.field_count; ++field)
          found |= raw(schema.fields[field].name) == name;
        if (!found) reject(field_path(path, name), "unknown object key");
      }
      result.view.kind = ParamKind::object;
      result.children.reserve(schema.field_count);
      result.names.reserve(schema.field_count);
      for (std::size_t field = 0; field < schema.field_count; ++field) {
        const ParamField& definition = schema.fields[field];
        const Params* value = nullptr;
        for (std::size_t index = 0; index < input.value.object.size; ++index)
          if (raw(input.value.object.data[index].name) == raw(definition.name))
            value = &input.value.object.data[index].value;
        const std::string next = field_path(path, raw(definition.name));
        if (value == nullptr) {
          if (definition.required) reject(next, "required field is missing");
          if (!definition.has_default) continue;
          value = &definition.default_value;
        }
        result.names.emplace_back(raw(definition.name));
        result.children.push_back(build_value(*definition.schema, *value, budget, depth + 1, next));
      }
      return result;
    }

    // Classifies a token by JSON number grammar; YAML forms such as 0x1 or .5
    // are not numbers here.
    enum class NumberForm : std::uint8_t { invalid, integer, real };

    NumberForm number_form(std::string_view value) {
      std::size_t index = 0;
      if (index < value.size() && value[index] == '-') ++index;
      if (index == value.size()) return NumberForm::invalid;
      if (value[index] == '0')
        ++index;
      else {
        if (value[index] < '1' || value[index] > '9') return NumberForm::invalid;
        while (index < value.size() && value[index] >= '0' && value[index] <= '9') ++index;
      }
      bool real = false;
      if (index < value.size() && value[index] == '.') {
        real = true;
        ++index;
        const std::size_t start = index;
        while (index < value.size() && value[index] >= '0' && value[index] <= '9') ++index;
        if (index == start) return NumberForm::invalid;
      }
      if (index < value.size() && (value[index] == 'e' || value[index] == 'E')) {
        real = true;
        ++index;
        if (index < value.size() && (value[index] == '+' || value[index] == '-')) ++index;
        const std::size_t start = index;
        while (index < value.size() && value[index] >= '0' && value[index] <= '9') ++index;
        if (index == start) return NumberForm::invalid;
      }
      if (index != value.size()) return NumberForm::invalid;
      return real ? NumberForm::real : NumberForm::integer;
    }

    double real_number(std::string_view token, const std::string& path) {
      if (number_form(token) == NumberForm::invalid) reject(path, "invalid decimal number");
      double value = 0;
      const std::from_chars_result parsed =
          std::from_chars(token.data(), token.data() + token.size(), value);
      if (parsed.ec != std::errc{} || parsed.ptr != token.data() + token.size() ||
          !std::isfinite(value))
        reject(path, "number is outside finite binary64 range");
      return value;
    }

    // An authored unit. A logarithmic unit (logarithm 10 or 20) converts
    // value -> scale * 10^(value / logarithm); a linear one multiplies by scale.
    // Member order matches the kUnits table rows below; the table is small, so
    // its padding does not matter.
    struct Unit {  // NOLINT(clang-analyzer-optin.performance.Padding)
      std::string_view name;
      ParamDimension dimension;
      double scale;
      int logarithm;
    };

    constexpr Unit kUnits[] = {{"s", ParamDimension::time, 1, 0},
                               {"ms", ParamDimension::time, 1e-3, 0},
                               {"us", ParamDimension::time, 1e-6, 0},
                               {"ns", ParamDimension::time, 1e-9, 0},
                               {"m", ParamDimension::length, 1, 0},
                               {"km", ParamDimension::length, 1e3, 0},
                               {"cm", ParamDimension::length, 1e-2, 0},
                               {"mm", ParamDimension::length, 1e-3, 0},
                               {"Hz", ParamDimension::frequency, 1, 0},
                               {"kHz", ParamDimension::frequency, 1e3, 0},
                               {"MHz", ParamDimension::frequency, 1e6, 0},
                               {"GHz", ParamDimension::frequency, 1e9, 0},
                               {"m/s", ParamDimension::speed, 1, 0},
                               {"km/s", ParamDimension::speed, 1e3, 0},
                               {"km/h", ParamDimension::speed, 1.0 / 3.6, 0},
                               {"m/s^2", ParamDimension::acceleration, 1, 0},
                               {"rad", ParamDimension::angle, 1, 0},
                               {"deg", ParamDimension::angle, std::numbers::pi / 180, 0},
                               {"W", ParamDimension::power, 1, 0},
                               {"mW", ParamDimension::power, 1e-3, 0},
                               {"kW", ParamDimension::power, 1e3, 0},
                               {"dBW", ParamDimension::power, 1, 10},
                               {"dBm", ParamDimension::power, 1e-3, 10},
                               {"1", ParamDimension::power_gain, 1, 0},
                               {"dB", ParamDimension::power_gain, 1, 10},
                               {"1", ParamDimension::amplitude_gain, 1, 0},
                               {"dB", ParamDimension::amplitude_gain, 1, 20}};
    double convert(double value,
                   std::string_view unit,
                   ParamDimension dimension,
                   const std::string& path) {
      for (const Unit& candidate : kUnits) {
        if (candidate.name == unit && candidate.dimension == dimension) {
          // Add the reference inside the exponent: 3100 dBm is a finite 1e307 W
          // although 10^(3100/10) alone overflows binary64.
          const double result =
              candidate.logarithm == 0
                  ? value * candidate.scale
                  : std::pow(10.0, value / candidate.logarithm + std::log10(candidate.scale));
          if (!std::isfinite(result)) reject(path, "unit conversion produced a nonfinite value");
          return result;
        }
      }
      reject(path, "unknown unit or incompatible dimension");
    }

    // Event pass run before YAML::LoadAll so that size, depth and document
    // count are bounded before any node tree is built.
    class ParseGuard final : public YAML::EventHandler {
     public:
      explicit ParseGuard(const Limits& value) : limits_(value) {}
      void OnDocumentStart(const YAML::Mark& /*mark*/) override {
        if (++documents_ > 1) reject("$", "multiple YAML documents");
      }
      void OnDocumentEnd() override {}
      void OnNull(const YAML::Mark& /*mark*/, YAML::anchor_t /*anchor*/) override { leaf(); }
      void OnAlias(const YAML::Mark& /*mark*/, YAML::anchor_t /*anchor*/) override { leaf(); }
      void OnScalar(const YAML::Mark& /*mark*/,
                    const std::string& /*tag*/,
                    YAML::anchor_t /*anchor*/,
                    const std::string& value) override {
        leaf();
        if (value.size() > limits_.max_string_bytes)
          reject("$", "YAML scalar byte limit exceeded", StatusCode::work_limit);
      }
      void OnSequenceStart(const YAML::Mark& /*mark*/,
                           const std::string& /*tag*/,
                           YAML::anchor_t /*anchor*/,
                           YAML::EmitterStyle::value /*style*/) override {
        start();
      }
      void OnSequenceEnd() override { --depth_; }
      void OnMapStart(const YAML::Mark& /*mark*/,
                      const std::string& /*tag*/,
                      YAML::anchor_t /*anchor*/,
                      YAML::EmitterStyle::value /*style*/) override {
        start();
      }
      void OnMapEnd() override { --depth_; }

     private:
      const Limits& limits_;
      std::size_t depth_ = 0;
      std::size_t nodes_ = 0;
      std::size_t documents_ = 0;

      void leaf() {
        if (depth_ + 1 > limits_.max_depth || ++nodes_ > limits_.max_nodes)
          reject("$", "YAML node or depth limit exceeded", StatusCode::work_limit);
      }

      void start() {
        leaf();
        ++depth_;
      }
    };

    // Map entries in document order with string keys; rejects merge keys and duplicates.
    YamlFields yaml_fields(const YAML::Node& node, Budget& budget, const std::string& path) {
      if (!node.IsMap()) reject(path, "expected YAML object");
      if (node.size() > budget.limits.max_nodes)
        reject(path, "object count limit exceeded", StatusCode::work_limit);
      YamlFields result;
      result.reserve(node.size());
      for (const auto& entry : node) {
        if (!entry.first.IsScalar()) reject(path, "complex YAML keys are not supported");
        if (entry.first.Tag() != "?" && entry.first.Tag() != "!" &&
            entry.first.Tag() != "tag:yaml.org,2002:str")
          reject(path, "YAML keys must have string tags");
        const std::string name =
            string_value({entry.first.Scalar().data(), entry.first.Scalar().size()},
                         budget.limits,
                         path);
        if (name == "<<") reject(field_path(path, name), "merge keys are not supported");
        for (const YamlField& prior : result)
          if (prior.first == name) reject(field_path(path, name), "duplicate YAML key");
        result.emplace_back(name, entry.second);
      }
      return result;
    }

    bool string_tag(const YAML::Node& node) {
      return node.Tag() == "!" || node.Tag() == "tag:yaml.org,2002:str";
    }

    void scalar_tag(const YAML::Node& node, std::string_view expected, const std::string& path) {
      if (node.Tag() != "?" && node.Tag() != "tag:yaml.org,2002:" + std::string(expected))
        reject(path, "explicit YAML tag has wrong type");
    }

    YAML::Node load_yaml(ParamString source, const Limits& limits) {
      if (source.size != 0 && source.data == nullptr) reject("$", "YAML input has no storage");
      if (source.size > limits.max_input_bytes)
        reject("$", "YAML input byte limit exceeded", StatusCode::work_limit);
      if (!utf8(raw(source))) reject("$", "YAML input is not valid UTF-8");
      const std::string input(raw(source));
      std::istringstream stream(input);
      YAML::Parser parser(stream);
      ParseGuard guard(limits);
      while (parser.HandleNextDocument(guard)) {
      }
      const std::vector<YAML::Node> documents = YAML::LoadAll(input);
      if (documents.size() != 1) reject("$", "exactly one YAML document is required");
      return documents[0];
    }

    // Schema-free conversion of a YAML node: plain scalars become bool, integer
    // or real when they look like one, otherwise string.
    OwnedValue yaml_tree(const YAML::Node& node,
                         Budget& budget,
                         std::size_t depth,
                         const std::string& path) {
      budget.enter(depth, path);
      OwnedValue result;
      if (node.IsNull()) {
        if (!node.Tag().empty() && node.Tag() != "?" && node.Tag() != "tag:yaml.org,2002:null")
          reject(path, "unsupported YAML null tag");
        return result;
      }
      if (node.IsSequence()) {
        if (node.Tag() != "?" && node.Tag() != "tag:yaml.org,2002:seq")
          reject(path, "unsupported YAML sequence tag");
        result.view.kind = ParamKind::list;
        for (std::size_t index = 0; index < node.size(); ++index)
          result.children.push_back(
              yaml_tree(node[index], budget, depth + 1, path + "[" + std::to_string(index) + "]"));
      } else if (node.IsMap()) {
        if (node.Tag() != "?" && node.Tag() != "tag:yaml.org,2002:map")
          reject(path, "unsupported YAML object tag");
        result.view.kind = ParamKind::object;
        for (const auto& [name, value] : yaml_fields(node, budget, path)) {
          result.names.push_back(name);
          result.children.push_back(yaml_tree(value, budget, depth + 1, field_path(path, name)));
        }
      } else if (node.IsScalar()) {
        const std::string& token = node.Scalar();
        const NumberForm form = number_form(token);
        if (string_tag(node) || (node.Tag() == "?" && token != "true" && token != "false" &&
                                 form == NumberForm::invalid)) {
          result.view.kind = ParamKind::string;
          result.string = string_value({token.data(), token.size()}, budget.limits, path);
        } else if (token == "true" || token == "false") {
          scalar_tag(node, "bool", path);
          result.view.kind = ParamKind::boolean;
          result.view.value.boolean = token == "true";
        } else if (form == NumberForm::integer) {
          scalar_tag(node, "int", path);
          result.view.kind = ParamKind::integer;
          const std::from_chars_result parsed =
              std::from_chars(token.data(), token.data() + token.size(), result.view.value.integer);
          if (parsed.ec != std::errc{} || parsed.ptr != token.data() + token.size())
            reject(path, "integer outside int64 range");
        } else {
          scalar_tag(node, "float", path);
          result.view.kind = ParamKind::real;
          result.view.value.real = real_number(token, path);
        }
      } else
        reject(path, "undefined YAML value");
      return result;
    }

    // Converts a Params tree to explicitly tagged YAML nodes, so strings stay
    // strings, and lets yaml_value do all unit conversion and validation.
    YAML::Node authored_node(const Params& value,
                             Budget& budget,
                             std::size_t depth,
                             const std::string& path) {
      budget.enter(depth, path);
      YAML::Node result;
      switch (value.kind) {
        case ParamKind::null:
          result = YAML::Node(YAML::NodeType::Null);
          break;
        case ParamKind::boolean:
          result = value.value.boolean;
          result.SetTag("tag:yaml.org,2002:bool");
          break;
        case ParamKind::integer:
          result = value.value.integer;
          result.SetTag("tag:yaml.org,2002:int");
          break;
        case ParamKind::real:
          if (!std::isfinite(value.value.real)) reject(path, "nonfinite real value");
          {
            char token[64];
            const std::to_chars_result encoded =
                std::to_chars(token,
                              token + sizeof(token),
                              value.value.real,
                              std::chars_format::general,
                              std::numeric_limits<double>::max_digits10);
            if (encoded.ec != std::errc{}) reject(path, "real encoding failed");
            std::string scalar(token, encoded.ptr);
            if (number_form(scalar) == NumberForm::integer) scalar += ".0";
            result = scalar;
          }
          result.SetTag("tag:yaml.org,2002:float");
          break;
        case ParamKind::string:
          result = string_value(value.value.string, budget.limits, path);
          result.SetTag("tag:yaml.org,2002:str");
          break;
        case ParamKind::list:
          check_array(value.value.list.data, value.value.list.size, budget.limits.max_nodes, path);
          result = YAML::Node(YAML::NodeType::Sequence);
          result.SetTag("tag:yaml.org,2002:seq");
          for (std::size_t index = 0; index < value.value.list.size; ++index)
            result.push_back(authored_node(value.value.list.data[index],
                                           budget,
                                           depth + 1,
                                           path + "[" + std::to_string(index) + "]"));
          break;
        case ParamKind::object:
          check_array(value.value.object.data,
                      value.value.object.size,
                      budget.limits.max_nodes,
                      path);
          result = YAML::Node(YAML::NodeType::Map);
          result.SetTag("tag:yaml.org,2002:map");
          for (std::size_t index = 0; index < value.value.object.size; ++index) {
            const ParamEntry& entry = value.value.object.data[index];
            const std::string name = string_value(entry.name, budget.limits, path);
            if (name == "<<") reject(field_path(path, name), "merge keys are not supported");
            for (std::size_t prior = 0; prior < index; ++prior)
              if (raw(value.value.object.data[prior].name) == name)
                reject(field_path(path, name), "duplicate object key");
            YAML::Node key(name);
            key.SetTag("tag:yaml.org,2002:str");
            result[key] = authored_node(entry.value, budget, depth + 1, field_path(path, name));
          }
          break;
        default:
          reject(path, "unknown parameter kind");
      }
      return result;
    }

    // Schema-free owned copy of a Params tree with the input checks of
    // authored_node: storage, UTF-8, string bytes, merge and duplicate keys,
    // finite reals and known kinds. No YAML node is built.
    OwnedValue copy_value(const Params& value,
                          Budget& budget,
                          std::size_t depth,
                          const std::string& path) {
      budget.enter(depth, path);
      // view is zero-initialized, so only the member that kind names is set.
      OwnedValue result;
      switch (value.kind) {
        case ParamKind::null:
          break;
        case ParamKind::boolean:
          result.view.kind = ParamKind::boolean;
          result.view.value.boolean = value.value.boolean;
          break;
        case ParamKind::integer:
          result.view.kind = ParamKind::integer;
          result.view.value.integer = value.value.integer;
          break;
        case ParamKind::real:
          if (!std::isfinite(value.value.real)) reject(path, "nonfinite real value");
          result.view.kind = ParamKind::real;
          result.view.value.real = value.value.real;
          break;
        case ParamKind::string:
          result.view.kind = ParamKind::string;
          result.string = string_value(value.value.string, budget.limits, path);
          break;
        case ParamKind::list:
          check_array(value.value.list.data, value.value.list.size, budget.limits.max_nodes, path);
          result.view.kind = ParamKind::list;
          result.children.reserve(value.value.list.size);
          for (std::size_t index = 0; index < value.value.list.size; ++index)
            result.children.push_back(copy_value(value.value.list.data[index],
                                                 budget,
                                                 depth + 1,
                                                 path + "[" + std::to_string(index) + "]"));
          break;
        case ParamKind::object: {
          check_array(value.value.object.data,
                      value.value.object.size,
                      budget.limits.max_nodes,
                      path);
          result.view.kind = ParamKind::object;
          result.children.reserve(value.value.object.size);
          result.names.reserve(value.value.object.size);
          // Views into the caller's names, which outlive this call.
          std::unordered_set<std::string_view> seen;
          for (std::size_t index = 0; index < value.value.object.size; ++index) {
            const ParamEntry& entry = value.value.object.data[index];
            std::string name = string_value(entry.name, budget.limits, path);
            const std::string next = field_path(path, name);
            if (name == "<<") reject(next, "merge keys are not supported");
            if (!seen.insert(raw(entry.name)).second) reject(next, "duplicate object key");
            result.names.push_back(std::move(name));
            result.children.push_back(copy_value(entry.value, budget, depth + 1, next));
          }
          break;
        }
        default:
          reject(path, "unknown parameter kind");
      }
      return result;
    }

    // Reads a quantity written as a {value, unit} mapping and converts it to SI.
    double yaml_quantity_mapping(const ParamSchema& schema,
                                 const YAML::Node& node,
                                 Budget& budget,
                                 const std::string& path) {
      if (node.Tag() != "?" && node.Tag() != "tag:yaml.org,2002:map")
        reject(path, "unsupported YAML quantity mapping tag");
      const YamlFields fields = yaml_fields(node, budget, path);
      if (fields.size() != 2) reject(path, "quantity object requires exactly value and unit");
      YAML::Node numeric;
      YAML::Node unit;
      for (const YamlField& field : fields) {
        if (field.first == "value")
          numeric.reset(field.second);
        else if (field.first == "unit")
          unit.reset(field.second);
        else
          reject(field_path(path, field.first), "unknown quantity key");
      }
      if (!numeric.IsScalar() || string_tag(numeric) || !unit.IsScalar())
        reject(path, "quantity has wrong scalar types");
      const NumberForm number_kind = number_form(numeric.Scalar());
      scalar_tag(numeric, number_kind == NumberForm::integer ? "int" : "float", path + ".value");
      if (unit.Tag() != "?" && !string_tag(unit))
        reject(path + ".unit", "quantity unit must be a string");
      return convert(real_number(numeric.Scalar(), path + ".value"),
                     unit.Scalar(),
                     schema.dimension,
                     path);
    }

    // Reads a real scalar: a plain number, or "<number> <unit>" for a dimensioned schema.
    double yaml_real_scalar(const ParamSchema& schema,
                            const YAML::Node& node,
                            const std::string& token,
                            const std::string& path) {
      const std::size_t space = token.find_first_of(" \t");
      if (schema.dimension != ParamDimension::none && space != std::string::npos) {
        if (node.Tag() != "?" && !string_tag(node)) reject(path, "quantity tag must be a string");
        const std::size_t unit_start = token.find_first_not_of(" \t", space);
        if (unit_start == std::string::npos) reject(path, "quantity unit is missing");
        const std::size_t unit_end = token.find_last_not_of(" \t");
        return convert(real_number(std::string_view(token).substr(0, space), path),
                       std::string_view(token).substr(unit_start, unit_end - unit_start + 1),
                       schema.dimension,
                       path);
      }
      const NumberForm form = number_form(token);
      scalar_tag(node, form == NumberForm::integer ? "int" : "float", path);
      return real_number(token, path);
    }

    // Reads a scalar node of the expected kind into value. A string value points into
    // token, so token must outlive value.
    void yaml_scalar(const ParamSchema& schema,
                     const YAML::Node& node,
                     ParamKind expected,
                     std::string& token,
                     Params& value,
                     const std::string& path) {
      if (!node.IsScalar()) reject(path, "expected YAML scalar");
      token = node.Scalar();
      if (expected == ParamKind::string) {
        if (!string_tag(node) && node.Tag() != "?")
          reject(path, "explicit YAML tag has wrong type");
        if (!string_tag(node) &&
            (token == "true" || token == "false" || number_form(token) != NumberForm::invalid))
          reject(path, "unquoted scalar is not a string");
        value.value.string = {token.data(), token.size()};
      } else if (expected == ParamKind::boolean) {
        scalar_tag(node, "bool", path);
        if (token != "true" && token != "false") reject(path, "expected true or false");
        value.value.boolean = token == "true";
      } else if (expected == ParamKind::integer) {
        scalar_tag(node, "int", path);
        if (number_form(token) != NumberForm::integer) reject(path, "expected decimal integer");
        const std::from_chars_result parsed =
            std::from_chars(token.data(), token.data() + token.size(), value.value.integer);
        if (parsed.ec != std::errc{} || parsed.ptr != token.data() + token.size())
          reject(path, "integer outside int64 range");
      } else
        value.value.real = yaml_real_scalar(schema, node, token, path);
    }

    // Parses a YAML node against the schema. Quantities are written as
    // "<number> <unit>" or {value, unit} and converted to SI.
    OwnedValue yaml_value(const ParamSchema& schema,
                          const YAML::Node& node,
                          Budget& budget,
                          std::size_t depth,
                          const std::string& path) {
      budget.enter(depth, path);
      OwnedValue result;
      if (node.IsNull() || !node.IsDefined()) reject(path, "null value is not supported");
      const ParamKind expected = scalar_kind(schema.type);
      if (expected != ParamKind::null) {
        Params value{};
        value.kind = expected;
        std::string token;
        if (schema.type == ParamType::real && schema.dimension != ParamDimension::none &&
            node.IsMap())
          value.value.real = yaml_quantity_mapping(schema, node, budget, path);
        else
          yaml_scalar(schema, node, expected, token, value, path);
        // build_value validates the scalar and enters the budget again for this node.
        --budget.nodes;
        return build_value(schema, value, budget, depth, path);
      }
      if (schema.type == ParamType::list) {
        if (!node.IsSequence()) reject(path, "expected YAML list");
        if (node.Tag() != "?" && node.Tag() != "tag:yaml.org,2002:seq")
          reject(path, "unsupported YAML sequence tag");
        if (node.size() > budget.limits.max_nodes)
          reject(path, "list count limit exceeded", StatusCode::work_limit);
        if (node.size() < schema.min_items ||
            (schema.has_max_items && node.size() > schema.max_items))
          reject(path, "list length outside bounds");
        result.view.kind = ParamKind::list;
        result.children.reserve(node.size());
        for (std::size_t index = 0; index < node.size(); ++index)
          result.children.push_back(yaml_value(*schema.element,
                                               node[index],
                                               budget,
                                               depth + 1,
                                               path + "[" + std::to_string(index) + "]"));
        return result;
      }
      if (node.Tag() != "?" && node.Tag() != "tag:yaml.org,2002:map")
        reject(path, "unsupported YAML object tag");
      const YamlFields fields = yaml_fields(node, budget, path);
      if (schema.type == ParamType::tagged_union) {
        YAML::Node tag;
        for (const YamlField& field : fields)
          if (field.first == raw(schema.discriminator)) tag.reset(field.second);
        const std::string next = field_path(path, raw(schema.discriminator));
        if (!tag.IsScalar() ||
            (!string_tag(tag) && (number_form(tag.Scalar()) != NumberForm::invalid ||
                                  tag.Scalar() == "true" || tag.Scalar() == "false")))
          reject(next, "union tag is missing or has wrong type");
        for (std::size_t index = 0; index < schema.variant_count; ++index)
          if (tag.Scalar() == raw(schema.variants[index].tag))
            return yaml_value(*schema.variants[index].schema, node, budget, depth + 1, path);
        reject(next, "unknown union tag");
      }
      for (const YamlField& field : fields) {
        bool found = false;
        for (std::size_t index = 0; index < schema.field_count; ++index)
          found |= field.first == raw(schema.fields[index].name);
        if (!found) reject(field_path(path, field.first), "unknown YAML key");
      }
      result.view.kind = ParamKind::object;
      result.children.reserve(schema.field_count);
      result.names.reserve(schema.field_count);
      for (std::size_t index = 0; index < schema.field_count; ++index) {
        const ParamField& field = schema.fields[index];
        const YAML::Node* value = nullptr;
        for (const YamlField& entry : fields)
          if (entry.first == raw(field.name)) value = &entry.second;
        const std::string next = field_path(path, raw(field.name));
        if (value == nullptr) {
          if (field.required) reject(next, "required field is missing");
          if (!field.has_default) continue;
          result.children.push_back(
              build_value(*field.schema, field.default_value, budget, depth + 1, next));
        } else
          result.children.push_back(yaml_value(*field.schema, *value, budget, depth + 1, next));
        result.names.emplace_back(raw(field.name));
      }
      return result;
    }
  }  // namespace

  class Document {
   public:
    OwnedValue root;
  };

  class Text {
   public:
    std::string value;
  };

  namespace {
    // Output string capped at Limits::max_output_bytes.
    class Writer {
     public:
      explicit Writer(const Limits& limits) : maximum_(limits.max_output_bytes) {}

      void add(std::string_view value) {
        if (value.size() > maximum_ - value_.size())
          reject("$", "output byte limit exceeded", StatusCode::work_limit);
        value_.append(value);
      }

      std::string take() { return std::move(value_); }

     private:
      std::size_t maximum_;
      std::string value_;
    };

    // Shortest round-trip-safe form (max_digits10).
    void emit_number(Writer& writer, double value) {
      char buffer[128];
      const std::to_chars_result converted =
          std::to_chars(buffer,
                        buffer + sizeof(buffer),
                        value,
                        std::chars_format::general,
                        std::numeric_limits<double>::max_digits10);
      if (converted.ec != std::errc{})
        reject("$", "cannot encode finite number", StatusCode::internal);
      writer.add({buffer, static_cast<std::size_t>(converted.ptr - buffer)});
    }

    void emit_value(Writer& writer, const Params& value) {
      switch (value.kind) {
        case ParamKind::null:
          writer.add("null");
          break;
        case ParamKind::boolean:
          writer.add(value.value.boolean ? "true" : "false");
          break;
        case ParamKind::integer:
          writer.add(std::to_string(value.value.integer));
          break;
        case ParamKind::real:
          emit_number(writer, value.value.real);
          break;
        case ParamKind::string:
          writer.add(quoted(raw(value.value.string)));
          break;
        case ParamKind::list:
          writer.add("[");
          for (std::size_t index = 0; index < value.value.list.size; ++index) {
            if (index != 0) writer.add(",");
            emit_value(writer, value.value.list.data[index]);
          }
          writer.add("]");
          break;
        case ParamKind::object:
          writer.add("{");
          for (std::size_t index = 0; index < value.value.object.size; ++index) {
            if (index != 0) writer.add(",");
            writer.add(quoted(raw(value.value.object.data[index].name)));
            writer.add(":");
            emit_value(writer, value.value.object.data[index].value);
          }
          writer.add("}");
          break;
      }
    }

    void check_document_limits(const Params& value,
                               Budget& budget,
                               std::size_t depth,
                               const std::string& path) {
      budget.enter(depth, path);
      switch (value.kind) {
        case ParamKind::string:
          string_value(value.value.string, budget.limits, path);
          break;
        case ParamKind::list:
          check_array(value.value.list.data, value.value.list.size, budget.limits.max_nodes, path);
          for (std::size_t index = 0; index < value.value.list.size; ++index)
            check_document_limits(value.value.list.data[index],
                                  budget,
                                  depth + 1,
                                  path + "[" + std::to_string(index) + "]");
          break;
        case ParamKind::object:
          check_array(value.value.object.data,
                      value.value.object.size,
                      budget.limits.max_nodes,
                      path);
          for (std::size_t index = 0; index < value.value.object.size; ++index) {
            const ParamEntry& entry = value.value.object.data[index];
            string_value(entry.name, budget.limits, path);
            check_document_limits(entry.value,
                                  budget,
                                  depth + 1,
                                  field_path(path, raw(entry.name)));
          }
          break;
        case ParamKind::null:
        case ParamKind::boolean:
        case ParamKind::integer:
        case ParamKind::real:
          break;
      }
    }

    // Indexed by ParamDimension.
    constexpr std::string_view kDimensions[] = {"none",
                                                "time",
                                                "length",
                                                "frequency",
                                                "speed",
                                                "acceleration",
                                                "angle",
                                                "power",
                                                "power_gain",
                                                "amplitude_gain"};
    constexpr std::string_view kNormalizedUnits[] =
        {"1", "s", "m", "Hz", "m/s", "m/s^2", "rad", "W", "1", "1"};
    // JSON Schema for normalized SI values. With `authored`, a dimensioned
    // real also accepts "<number> <unit>" strings and {value, unit} objects.
    void emit_schema(Writer& writer,
                     const ParamSchema& schema,
                     const Limits& limits,
                     bool root = false,
                     bool authored = false) {
      writer.add("{");
      if (root) writer.add(R"("$schema":"https://json-schema.org/draft/2020-12/schema",)");
      if (authored && schema.type == ParamType::real && schema.dimension != ParamDimension::none) {
        writer.add("\"oneOf\":[");
        emit_schema(writer, schema, limits);
        std::string choices;
        std::string pattern_units;
        for (const Unit& unit : kUnits) {
          if (unit.dimension != schema.dimension) continue;
          if (!choices.empty()) {
            choices += ',';
            pattern_units += '|';
          }
          choices += quoted(unit.name);
          for (const char character : unit.name) {
            if (character == '^') pattern_units += '\\';
            pattern_units += character;
          }
        }
        const std::string pattern = "^-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?[ \\t]+(" +
                                    pattern_units + ")[ \\t]*$";
        writer.add(R"(,{"type":"string","pattern":)");
        writer.add(quoted(pattern));
        writer.add(
            "},{\"type\":\"object\",\"additionalProperties\":false,\"required\":[\"value\","
            "\"unit\"],\"properties\":{\"value\":{\"type\":\"number\",\"x-curf-finite\":true},"
            "\"unit\":{\"type\":\"string\",\"enum\":[");
        writer.add(choices);
        writer.add(R"(]}}}],"x-curf-runtime-si-validation":true,"x-curf-dimension":)");
        writer.add(quoted(kDimensions[static_cast<std::size_t>(schema.dimension)]));
        writer.add(",\"x-curf-normalized-unit\":");
        writer.add(quoted(kNormalizedUnits[static_cast<std::size_t>(schema.dimension)]));
        if (schema.description.size != 0) {
          writer.add(",\"description\":");
          writer.add(quoted(raw(schema.description)));
        }
        writer.add("}");
        return;
      }
      switch (schema.type) {
        case ParamType::boolean:
          writer.add(R"("type":"boolean")");
          break;
        case ParamType::integer:
          writer.add(R"("type":"integer","minimum":)");
          writer.add(std::to_string(schema.has_minimum ? schema.minimum.value.integer
                                                       : std::numeric_limits<std::int64_t>::min()));
          writer.add(",\"maximum\":");
          writer.add(std::to_string(schema.has_maximum ? schema.maximum.value.integer
                                                       : std::numeric_limits<std::int64_t>::max()));
          break;
        case ParamType::real:
          writer.add(R"("type":"number","x-curf-finite":true)");
          break;
        case ParamType::string:
          writer.add(R"("type":"string")");
          break;
        case ParamType::list:
          writer.add(R"("type":"array","items":)");
          emit_schema(writer, *schema.element, limits, false, authored);
          writer.add(",\"minItems\":");
          writer.add(std::to_string(schema.min_items));
          if (schema.has_max_items) {
            writer.add(",\"maxItems\":");
            writer.add(std::to_string(schema.max_items));
          }
          break;
        case ParamType::object: {
          writer.add(R"("type":"object","additionalProperties":false,"properties":{)");
          for (std::size_t index = 0; index < schema.field_count; ++index) {
            if (index != 0) writer.add(",");
            const ParamField& field = schema.fields[index];
            writer.add(quoted(raw(field.name)));
            writer.add(":");
            if (!field.has_default)
              emit_schema(writer, *field.schema, limits, false, authored);
            else {
              // Reopen the field's schema object to append its default.
              Writer temporary(limits);
              emit_schema(temporary, *field.schema, limits, false, authored);
              std::string fragment = temporary.take();
              fragment.pop_back();
              writer.add(fragment);
              writer.add(",\"default\":");
              Budget budget{limits};
              OwnedValue value =
                  build_value(*field.schema, field.default_value, budget, 1, "$<default>");
              value.bind();
              emit_value(writer, value.view);
              writer.add("}");
            }
          }
          writer.add("},\"required\":[");
          bool comma = false;
          for (std::size_t index = 0; index < schema.field_count; ++index)
            if (schema.fields[index].required) {
              if (comma) writer.add(",");
              comma = true;
              writer.add(quoted(raw(schema.fields[index].name)));
            }
          writer.add("]");
          break;
        }
        case ParamType::tagged_union:
          writer.add("\"oneOf\":[");
          for (std::size_t index = 0; index < schema.variant_count; ++index) {
            if (index != 0) writer.add(",");
            emit_schema(writer, *schema.variants[index].schema, limits, false, authored);
          }
          writer.add(R"(],"discriminator":{"propertyName":)");
          writer.add(quoted(raw(schema.discriminator)));
          writer.add("}");
          break;
      }
      if (schema.type == ParamType::real) {
        if (schema.has_minimum) {
          writer.add(schema.exclusive_minimum ? ",\"exclusiveMinimum\":" : ",\"minimum\":");
          emit_number(writer, schema.minimum.value.real);
        }
        if (schema.has_maximum) {
          writer.add(schema.exclusive_maximum ? ",\"exclusiveMaximum\":" : ",\"maximum\":");
          emit_number(writer, schema.maximum.value.real);
        }
      }
      if (schema.enum_count != 0) {
        writer.add(",\"enum\":[");
        for (std::size_t index = 0; index < schema.enum_count; ++index) {
          if (index != 0) writer.add(",");
          emit_value(writer, schema.enum_values[index]);
        }
        writer.add("]");
      }
      if (schema.description.size != 0) {
        writer.add(",\"description\":");
        writer.add(quoted(raw(schema.description)));
      }
      writer.add(",\"x-curf-dimension\":");
      writer.add(quoted(kDimensions[static_cast<std::size_t>(schema.dimension)]));
      writer.add(",\"x-curf-normalized-unit\":");
      writer.add(quoted(kNormalizedUnits[static_cast<std::size_t>(schema.dimension)]));
      writer.add("}");
    }

    // Copies with a terminator; a truncated message ends in "...".
    void copy_error(char* output, std::size_t capacity, std::string_view input) noexcept {
      const std::size_t size = std::min(capacity - 1, input.size());
      std::memcpy(output, input.data(), size);
      output[size] = '\0';
      if (input.size() >= capacity && capacity > 4) {
        output[capacity - 4] = '.';
        output[capacity - 3] = '.';
        output[capacity - 2] = '.';
      }
    }

    // Runs operation and maps every exception to a Status plus the caller's Error.
    template <typename Operation>
    Status guarded(Error& error, Operation operation) noexcept {
      error = {};
      try {
        operation();
        return success();
      } catch (const Problem& problem) {
        copy_error(error.path, sizeof(error.path), problem.path);
        copy_error(error.message, sizeof(error.message), problem.message);
        return failure(problem.code, "configuration validation failed; see caller Error");
      } catch (const std::bad_alloc&) {
        copy_error(error.path, sizeof(error.path), "$");
        copy_error(error.message, sizeof(error.message), "allocation failed");
        return failure(StatusCode::out_of_memory, "configuration allocation failed");
      } catch (const YAML::Exception& exception) {
        copy_error(error.path, sizeof(error.path), "$");
        copy_error(error.message, sizeof(error.message), exception.what());
        return failure(StatusCode::invalid_argument, "invalid YAML; see caller Error");
      } catch (const std::exception& exception) {
        copy_error(error.path, sizeof(error.path), "$");
        copy_error(error.message, sizeof(error.message), exception.what());
        return failure(StatusCode::internal, "configuration internal error");
      } catch (...) {
        return failure(StatusCode::internal, "configuration unknown error");
      }
    }
  }  // namespace

  Status pydantic_source(const ParamSchema& schema,
                         ParamString class_name,
                         Text*& output,
                         Error& error,
                         const Limits& limits) noexcept {
    return guarded(error, [&] {
      check_schema(schema, limits);
      const std::string name = string_value(class_name, limits, "$.class_name");
      if (name.empty() || name.size() > 64 || name[0] < 'A' || name[0] > 'Z' || name == "True" ||
          name == "False" || name == "None" || name == "BaseModel" || name == "RootModel" ||
          name == "StrictBool" || name == "StrictFloat" || name == "StrictInt" ||
          name == "StrictStr" || name == "Annotated" || name == "Literal" || name == "Union" ||
          name == "Field" || name == "ConfigDict" || name == "AfterValidator" ||
          !std::all_of(name.begin(), name.end(), [](char letter) {
            return (letter >= 'a' && letter <= 'z') || (letter >= 'A' && letter <= 'Z') ||
                   (letter >= '0' && letter <= '9') || letter == '_';
          }))
        reject("$.class_name",
               "class name must be an ASCII identifier that starts with an uppercase letter");
      Writer encoded(limits);
      emit_schema(encoded, schema, limits, true);
      Writer writer(limits);
      writer.add(
          "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All "
          "rights reserved.\n# SPDX-License-Identifier: Apache-2.0\n");
      writer.add("# Generated from curf::ParamSchema. Values are normalized SI.\n");
      writer.add(
          "import json\nimport math\nfrom typing import Annotated, Literal\n\nfrom pydantic import "
          "(\n    AfterValidator,\n    BaseModel,\n    ConfigDict,\n    Field,\n    RootModel,\n   "
          " StrictBool,\n    StrictFloat,\n    StrictInt,\n    StrictStr,\n    "
          "create_model,\n)\n\n_SCHEMA = json.loads(\n");
      // Embed the JSON Schema as adjacent Python string literals, split on
      // UTF-8 character boundaries.
      const std::string schema_json = encoded.take();
      for (std::size_t index = 0; index < schema_json.size();) {
        std::size_t count = std::min(std::size_t{40}, schema_json.size() - index);
        while (index + count < schema_json.size() &&
               (static_cast<unsigned char>(schema_json[index + count]) & 0xc0) == 0x80)
          --count;
        writer.add("    ");
        writer.add(python_quoted(std::string_view(schema_json).substr(index, count)));
        writer.add("\n");
        index += count;
      }
      writer.add(")\n");
      writer.add(R"PY(
_MISSING = object()
_MODEL_COUNT = 0


def _field_name(name):
    return "p_" + name.encode("utf-8").hex()


def _string(value):
    try:
        value.encode("utf-8")
    except UnicodeError as error:
        raise ValueError("invalid UTF-8 string") from error
    return value


def _enum(values):
    def check(value):
        if value not in values:
            raise ValueError("value is not in enum")
        return value

    return check


def _annotation(schema):
    global _MODEL_COUNT
    if "oneOf" in schema:
        choices = tuple(_annotation(variant) for variant in schema["oneOf"])
        annotation = choices[0]
        for choice in choices[1:]:
            annotation |= choice
        return Annotated[
            annotation,
            Field(discriminator=_field_name(schema["discriminator"]["propertyName"])),
        ]
    kind = schema["type"]
    if kind == "object":
        fields = {}
        required = schema["required"]
        for name, child in schema["properties"].items():
            options = {"alias": name}
            if name in required:
                options["default"] = ...
            elif "default" in child:
                options["default"] = child["default"]
                options["validate_default"] = True
            else:
                options["default_factory"] = lambda: _MISSING
                options["validate_default"] = False
            fields[_field_name(name)] = (_annotation(child), Field(**options))
        _MODEL_COUNT += 1
        return create_model(
            "_cuRFObject" + str(_MODEL_COUNT),
            __config__=ConfigDict(extra="forbid", strict=True, validate_default=True),
            **fields,
        )
    if kind == "array":
        options = {"strict": True, "min_length": schema["minItems"]}
        if "maxItems" in schema:
            options["max_length"] = schema["maxItems"]
        return Annotated[list[_annotation(schema["items"])], Field(**options)]
    if kind == "string" and "enum" in schema:
        return Literal[tuple(schema["enum"])]
    scalar = {
        "boolean": StrictBool,
        "integer": StrictInt,
        "number": StrictFloat,
        "string": StrictStr,
    }[kind]
    validators = []
    if kind == "string":
        validators.append(AfterValidator(_string))
    options = {}
    if "minimum" in schema:
        options["ge"] = schema["minimum"]
    if "maximum" in schema:
        options["le"] = schema["maximum"]
    if kind == "number":
        options["allow_inf_nan"] = False
    if options:
        validators.append(Field(**options))
    if "enum" in schema:
        validators.append(AfterValidator(_enum(schema["enum"])))
    return Annotated[(scalar, *validators)] if validators else scalar


def _plain(value):
    if type(value) is dict:
        for name, child in value.items():
            if type(name) is not str:
                raise ValueError("object keys must be strings")
            _string(name)
            _plain(child)
    elif type(value) is list:
        for child in value:
            _plain(child)
    elif type(value) is str:
        _string(value)
    elif type(value) is float:
        if not math.isfinite(value):
            raise ValueError("nonfinite real value")
    elif type(value) not in (bool, int):
        raise ValueError("expected normalized scalar, list or object")


def _normalized(value):
    if isinstance(value, BaseModel):
        return {
            field.alias: _normalized(getattr(value, name))
            for name, field in type(value).model_fields.items()
            if getattr(value, name) is not _MISSING
        }
    if isinstance(value, list):
        return [_normalized(child) for child in value]
    return value


)PY");
      const std::string declaration =
          name + " = type(" + quoted(name) +
          ", (RootModel[_annotation(_SCHEMA)],), {\"__module__\": __name__})";
      if (declaration.size() <= 100)
        writer.add(declaration + "\n\n\n");
      else {
        writer.add(name + " = type(\n    " + quoted(name));
        writer.add(
            ",\n    (RootModel[_annotation(_SCHEMA)],),\n    {\"__module__\": __name__},\n)\n\n\n");
      }
      writer.add(
          "def validate_config(value):\n    \"\"\"Validate normalized input and return values with "
          "schema defaults.\"\"\"\n    _plain(value)\n");
      const std::string result_line =
          "    return _normalized(" + name + ".model_validate(value).root)";
      if (result_line.size() <= 100)
        writer.add(result_line + "\n");
      else
        writer.add("    return _normalized(\n        " + name +
                   ".model_validate(value).root\n    )\n");
      auto result = std::make_unique<Text>();
      result->value = writer.take();
      output = result.release();
    });
  }

  Status validate_schema(const ParamSchema& schema, Error& error, const Limits& limits) noexcept {
    return guarded(error, [&] { check_schema(schema, limits); });
  }

  Status validate_params(const ParamSchema& schema,
                         const Params& value,
                         Error& error,
                         const Limits& limits) noexcept {
    return guarded(error, [&] {
      check_schema(schema, limits);
      Budget budget{limits};
      build_value(schema, value, budget, 1, "$");
    });
  }

  Status normalize_params(const ParamSchema& schema,
                          const Params& value,
                          Document*& output,
                          Error& error,
                          const Limits& limits) noexcept {
    return guarded(error, [&] {
      check_schema(schema, limits);
      Budget budget{limits};
      auto document = std::make_unique<Document>();
      document->root = build_value(schema, value, budget, 1, "$");
      document->root.bind();
      output = document.release();
    });
  }

  Status parse_yaml(const ParamSchema& schema,
                    ParamString source,
                    Document*& output,
                    Error& error,
                    const Limits& limits) noexcept {
    count_yaml_use();
    return guarded(error, [&] {
      check_schema(schema, limits);
      const YAML::Node input = load_yaml(source, limits);
      Budget budget{limits};
      auto document = std::make_unique<Document>();
      document->root = yaml_value(schema, input, budget, 1, "$");
      document->root.bind();
      output = document.release();
    });
  }

  Status parse_yaml_tree(ParamString source,
                         Document*& output,
                         Error& error,
                         const Limits& limits) noexcept {
    count_yaml_use();
    return guarded(error, [&] {
      check_limits(limits);
      Budget budget{limits};
      auto document = std::make_unique<Document>();
      document->root = yaml_tree(load_yaml(source, limits), budget, 1, "$");
      document->root.bind();
      output = document.release();
    });
  }

  Status normalize_authored_params(const ParamSchema& schema,
                                   const Params& value,
                                   Document*& output,
                                   Error& error,
                                   const Limits& limits) noexcept {
    count_yaml_use();
    return guarded(error, [&] {
      check_schema(schema, limits);
      Budget source_budget{limits};
      const YAML::Node input = authored_node(value, source_budget, 1, "$");
      Budget budget{limits};
      auto document = std::make_unique<Document>();
      document->root = yaml_value(schema, input, budget, 1, "$");
      document->root.bind();
      output = document.release();
    });
  }

  Status override_yaml(const Document& input,
                       ParamString path,
                       ParamString value,
                       Document*& output,
                       Error& error,
                       const Limits& limits) noexcept {
    count_yaml_use();
    return guarded(error, [&] {
      check_limits(limits);
      const std::string full_path = string_value(path, limits, "$");
      if (full_path.empty()) reject("$", "override path is empty");
      Budget source_budget{limits};
      YAML::Node tree = authored_node(input.root.view, source_budget, 1, "$");
      const YAML::Node replacement = load_yaml(value, limits);
      // Validate the replacement on its own first; it may overwrite an existing leaf.
      Budget replacement_budget{limits};
      yaml_tree(replacement, replacement_budget, 1, "$");

      // Walk the dot path; only the last segment may name a missing map key.
      YAML::Node cursor = tree;
      std::size_t start = 0;
      while (start < full_path.size()) {
        const std::size_t end = full_path.find('.', start);
        const bool leaf = end == std::string::npos;
        const std::string part =
            full_path.substr(start, leaf ? full_path.size() - start : end - start);
        if (part.empty()) reject("$", "empty override path segment");
        YAML::Node child;
        if (cursor.IsMap()) {
          const auto identifier_start = [](char character) {
            return (character >= 'a' && character <= 'z') ||
                   (character >= 'A' && character <= 'Z') || character == '_';
          };
          if (!identifier_start(part[0]) ||
              !std::all_of(part.begin() + 1, part.end(), [&](char character) {
                return identifier_start(character) || (character >= '0' && character <= '9') ||
                       character == '-';
              }))
            reject("$", "override map keys must be identifiers");
          const YAML::Node existing = static_cast<const YAML::Node&>(cursor)[part];
          const bool exists = existing.IsDefined();
          if (exists) child.reset(existing);
          if (leaf) {
            if (exists)
              child = replacement;
            else {
              YAML::Node key(part);
              key.SetTag("tag:yaml.org,2002:str");
              cursor[key] = replacement;
            }
            break;
          }
          if (!exists) reject("$", "override parent does not exist");
        } else if (cursor.IsSequence()) {
          if (number_form(part) != NumberForm::integer || part[0] == '-')
            reject("$", "override list index must be canonical decimal");
          std::size_t index = 0;
          const std::from_chars_result parsed =
              std::from_chars(part.data(), part.data() + part.size(), index);
          if (parsed.ec != std::errc{} || index >= cursor.size())
            reject("$", "override list index is outside existing list");
          if (leaf) {
            cursor[index] = replacement;
            break;
          }
          child.reset(cursor[index]);
        } else
          reject("$", "override parent is not an object or list");
        cursor.reset(child);
        start = end + 1;
        if (start == full_path.size()) reject("$", "empty override path segment");
      }

      Budget budget{limits};
      auto document = std::make_unique<Document>();
      document->root = yaml_tree(tree, budget, 1, "$");
      document->root.bind();
      output = document.release();
    });
  }

  Status copy_params(const Params& value,
                     Document*& output,
                     Error& error,
                     const Limits& limits) noexcept {
    return guarded(error, [&] {
      check_limits(limits);
      Budget budget{limits};
      auto document = std::make_unique<Document>();
      document->root = copy_value(value, budget, 1, "$");
      document->root.bind();
      output = document.release();
    });
  }

  namespace detail {
    std::uint64_t yaml_use_count() noexcept { return yaml_uses.load(std::memory_order_relaxed); }
  }  // namespace detail

  const Params& params(const Document& document) noexcept { return document.root.view; }
  void destroy_document(Document* document) noexcept { delete document; }
  Status json_schema(const ParamSchema& schema,
                     Text*& output,
                     Error& error,
                     const Limits& limits) noexcept {
    return guarded(error, [&] {
      check_schema(schema, limits);
      Writer writer(limits);
      emit_schema(writer, schema, limits, true);
      auto result = std::make_unique<Text>();
      result->value = writer.take();
      output = result.release();
    });
  }

  Status describe(const ParamSchema& schema,
                  Text*& output,
                  Error& error,
                  const Limits& limits) noexcept {
    return json_schema(schema, output, error, limits);
  }

  Status authored_json_schema(const ParamSchema& schema,
                              Text*& output,
                              Error& error,
                              const Limits& limits) noexcept {
    return guarded(error, [&] {
      check_schema(schema, limits);
      Writer writer(limits);
      emit_schema(writer, schema, limits, true, true);
      auto result = std::make_unique<Text>();
      result->value = writer.take();
      output = result.release();
    });
  }

  Status normalized_json(const Document& document,
                         Text*& output,
                         Error& error,
                         const Limits& limits) noexcept {
    return guarded(error, [&] {
      check_limits(limits);
      Budget budget{limits};
      check_document_limits(document.root.view, budget, 1, "$");
      Writer writer(limits);
      emit_value(writer, document.root.view);
      auto result = std::make_unique<Text>();
      result->value = writer.take();
      output = result.release();
    });
  }

  ParamString text(const Text& value) noexcept { return {value.value.data(), value.value.size()}; }
  void destroy_text(Text* value) noexcept { delete value; }
}  // namespace curf::config
