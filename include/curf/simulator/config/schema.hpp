// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief ABI-stable parameter values (Params) and schemas (ParamSchema), and the config API.
 *
 * Plug-ins describe their parameters with a ParamSchema. The config library
 * validates values, parses YAML with units into SI-normalized Documents,
 * applies dot-path overrides and exports JSON Schema and Pydantic source.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <type_traits>

#if defined(_WIN32)
#if defined(CURF_CONFIG_BUILD)
#define CURF_CONFIG_EXPORT __declspec(dllexport)
#else
#define CURF_CONFIG_EXPORT __declspec(dllimport)
#endif
#else
#define CURF_CONFIG_EXPORT __attribute__((visibility("default")))
#endif

namespace curf {
  /** Borrowed length-delimited text; it need not be NUL-terminated. */
  struct ParamString {
    const char* data;
    std::size_t size;
  };

  struct Params;
  struct ParamEntry;

  /** Borrowed array of list items. */
  struct ParamList {
    const Params* data;
    std::size_t size;
  };

  /** Borrowed array of object fields, in authored order. */
  struct ParamObject {
    const ParamEntry* data;
    std::size_t size;
  };

  /** Which ParamPayload member a Params value holds. */
  enum class ParamKind : std::uint8_t { null, boolean, integer, real, string, list, object };

  /** Value storage of Params, selected by ParamKind. */
  union ParamPayload {
    bool boolean;
    std::int64_t integer;
    double real;
    ParamString string;
    ParamList list;
    ParamObject object;
  };

  /** Borrowed immutable view; copying it does not extend the storage's lifetime. */
  struct Params {
    ParamKind kind;      ///< which member of `value` is active; none for null
    ParamPayload value;  ///< the payload member that `kind` names
  };

  /** One named field of a ParamObject. */
  struct ParamEntry {
    ParamString name;
    Params value;
  };

  /** Schema type; a tagged_union is an object whose discriminator selects a ParamVariant. */
  enum class ParamType : std::uint8_t {
    boolean,
    integer,
    real,
    string,
    list,
    object,
    tagged_union
  };

  /** Physical quantity of a real parameter; values are stored in SI units. */
  enum class ParamDimension : std::uint8_t {
    none,
    time,
    length,
    frequency,
    speed,
    acceleration,
    angle,
    power,
    power_gain,
    amplitude_gain
  };

  struct ParamSchema;

  /**
   * One field of an object schema. Members after the first default to zero,
   * so a table names only what it sets.
   */
  struct ParamField {
    ParamString name;
    const ParamSchema* schema = {};
    bool required = {};         ///< an absent field is refused; excludes has_default
    bool has_default = {};      ///< an absent field takes default_value
    Params default_value = {};  ///< null unless has_default
  };

  /** One alternative of a tagged union, selected by the discriminator field's value. */
  struct ParamVariant {
    ParamString tag;            ///< discriminator value that selects this variant
    const ParamSchema* schema;  ///< object schema; repeats the discriminator as a one-value enum
  };

  /**
   * Plain-data parameter schema; every pointer is borrowed and must outlive
   * the schema's use. Members that do not apply to `type` must be zero;
   * members after the first default to zero. Minimum and maximum hold the
   * integer or real kind that matches `type`. An exclusive bound refuses the
   * bound value itself and is valid only on a real schema whose bound is
   * active. validate_schema checks these rules.
   */
  struct ParamSchema {
    ParamType type;
    ParamDimension dimension = {};  ///< real only: quantity that YAML units convert to SI
    ParamString description = {};
    bool has_minimum = {};
    bool has_maximum = {};
    Params minimum = {};
    Params maximum = {};
    const Params* enum_values = {};  ///< allowed values; scalar types only
    std::size_t enum_count = {};
    const ParamSchema* element = {};  ///< schema of every list item
    std::size_t min_items = {};
    bool has_max_items = {};
    std::size_t max_items = {};
    const ParamField* fields = {};
    std::size_t field_count = {};
    ParamString discriminator = {};  ///< tagged_union: field whose value selects a variant
    const ParamVariant* variants = {};
    std::size_t variant_count = {};
    bool exclusive_minimum = {};
    bool exclusive_maximum = {};
  };

  static_assert(std::is_standard_layout_v<Params> && std::is_trivially_copyable_v<Params>);
  static_assert(std::is_standard_layout_v<ParamSchema> &&
                std::is_trivially_copyable_v<ParamSchema>);
  static_assert(std::is_standard_layout_v<ParamString> &&
                std::is_trivially_copyable_v<ParamString>);
  static_assert(std::is_standard_layout_v<ParamList> && std::is_trivially_copyable_v<ParamList>);
  static_assert(std::is_standard_layout_v<ParamObject> &&
                std::is_trivially_copyable_v<ParamObject>);
  static_assert(std::is_standard_layout_v<ParamEntry> && std::is_trivially_copyable_v<ParamEntry>);
  static_assert(std::is_standard_layout_v<ParamField> && std::is_trivially_copyable_v<ParamField>);
  static_assert(std::is_standard_layout_v<ParamVariant> &&
                std::is_trivially_copyable_v<ParamVariant>);

  namespace config {
    /**
     * Resource bounds of every config call; exceeding one is work_limit. The
     * defaults suit plug-in schemas and scenario files.
     */
    struct Limits {
      std::size_t max_input_bytes = 1048576;
      std::size_t max_nodes = 65536;
      std::size_t max_depth = 64;
      std::size_t max_string_bytes = 65536;
      std::size_t max_schema_nodes = 4096;
      std::size_t max_output_bytes = 4194304;
    };

    /**
     * Detailed failure text: a JSON-style path such as "$.radar.band" and a
     * message, both NUL-terminated and truncated with "..." when too long.
     * Every call below clears it first. The returned Status message is static
     * and generic.
     */
    struct Error {
      char path[1024]{};
      char message[512]{};
    };

    /**
     * Opaque owned results; release with destroy_document and destroy_text.
     *
     * Every function below that returns Status reports a schema, value or YAML
     * error as invalid_argument, a Limits overrun as work_limit, an allocation
     * failure as out_of_memory, and fills `error`. `output` is written only on
     * success; the caller then owns it.
     */
    class Document;
    class Text;

    /** Checks that `schema` is well formed and within `limits`. */
    CURF_CONFIG_EXPORT Status validate_schema(const ParamSchema& schema,
                                              Error& error,
                                              const Limits& limits = {}) noexcept;

    /**
     * Checks `value` against `schema`. The value is already SI-normalized;
     * missing optional fields are accepted.
     */
    CURF_CONFIG_EXPORT Status validate_params(const ParamSchema& schema,
                                              const Params& value,
                                              Error& error,
                                              const Limits& limits = {}) noexcept;

    /** Validates an SI value and copies it into a new Document with defaults applied. */
    CURF_CONFIG_EXPORT Status normalize_params(const ParamSchema& schema,
                                               const Params& value,
                                               Document*& output,
                                               Error& error,
                                               const Limits& limits = {}) noexcept;

    /** Parses YAML with unit quantities against the schema into a Document of SI values. */
    CURF_CONFIG_EXPORT Status parse_yaml(const ParamSchema& schema,
                                         ParamString source,
                                         Document*& output,
                                         Error& error,
                                         const Limits& limits = {}) noexcept;

    /**
     * Schema-free parse that keeps scalar types and quantity strings/maps as
     * authored, for later override_yaml and normalize_authored_params.
     */
    CURF_CONFIG_EXPORT Status parse_yaml_tree(ParamString source,
                                              Document*& output,
                                              Error& error,
                                              const Limits& limits = {}) noexcept;

    /**
     * Schema-free deep copy of `value` into a new Document, with no unit
     * handling and no YAML. Kinds, values and field order are kept as given,
     * so the copy of a parse_yaml_tree root equals that root. `value` is read
     * only during the call; the caller owns the result and releases it with
     * destroy_document. Refuses as invalid_argument invalid `limits` (a zero
     * limit, or max_depth above 256) and, with the path of the offending node,
     * a nonempty string, list or object without storage, text that is not
     * valid UTF-8, the key "<<", a duplicate key in one object, a nonfinite
     * real and an unknown ParamKind. Refuses as work_limit a value deeper than
     * max_depth, with more than max_nodes nodes in all, a single list or
     * object with more than max_nodes entries, or a string or key longer than
     * max_string_bytes. max_input_bytes does not apply: there is no text.
     */
    CURF_CONFIG_EXPORT Status copy_params(const Params& value,
                                          Document*& output,
                                          Error& error,
                                          const Limits& limits = {}) noexcept;

    /**
     * Normalizes an authored value (from parse_yaml_tree or override_yaml)
     * against `schema`, as parse_yaml does for text.
     */
    CURF_CONFIG_EXPORT Status normalize_authored_params(const ParamSchema& schema,
                                                        const Params& value,
                                                        Document*& output,
                                                        Error& error,
                                                        const Limits& limits = {}) noexcept;

    /**
     * Copies an authored document with the node at a dot path replaced by a
     * YAML value. Map keys match [A-Za-z_][A-Za-z0-9_-]*; list indices are
     * existing decimal indices. Only a missing map leaf can be added. On
     * failure input and output are unchanged.
     */
    CURF_CONFIG_EXPORT Status override_yaml(const Document& input,
                                            ParamString path,
                                            ParamString value,
                                            Document*& output,
                                            Error& error,
                                            const Limits& limits = {}) noexcept;

    /** The document's root value; the view stays valid until the document is destroyed. */
    CURF_CONFIG_EXPORT const Params& params(const Document& document) noexcept;
    /** Releases a Document from this API; null is allowed. */
    CURF_CONFIG_EXPORT void destroy_document(Document* document) noexcept;

    /** JSON Schema of the SI-normalized values `schema` accepts. */
    CURF_CONFIG_EXPORT Status json_schema(const ParamSchema& schema,
                                          Text*& output,
                                          Error& error,
                                          const Limits& limits = {}) noexcept;

    /**
     * JSON Schema that also accepts authored quantities. Ranges and enums
     * apply after SI conversion, so they still need runtime validation.
     */
    CURF_CONFIG_EXPORT Status authored_json_schema(const ParamSchema& schema,
                                                   Text*& output,
                                                   Error& error,
                                                   const Limits& limits = {}) noexcept;

    /** Same output as json_schema. */
    CURF_CONFIG_EXPORT Status describe(const ParamSchema& schema,
                                       Text*& output,
                                       Error& error,
                                       const Limits& limits = {}) noexcept;

    /**
     * Python module defining a Pydantic model named class_name and
     * validate_config(). class_name must be an ASCII identifier of at most 64
     * characters that starts with an uppercase letter and is not a reserved
     * name such as BaseModel, Field or None; otherwise invalid_argument.
     */
    CURF_CONFIG_EXPORT Status pydantic_source(const ParamSchema& schema,
                                              ParamString class_name,
                                              Text*& output,
                                              Error& error,
                                              const Limits& limits = {}) noexcept;

    /** JSON text of a document's values. */
    CURF_CONFIG_EXPORT Status normalized_json(const Document& document,
                                              Text*& output,
                                              Error& error,
                                              const Limits& limits = {}) noexcept;

    /** The text's bytes; the view stays valid until the text is destroyed. */
    CURF_CONFIG_EXPORT ParamString text(const Text& value) noexcept;
    /** Releases a Text from this API; null is allowed. */
    CURF_CONFIG_EXPORT void destroy_text(Text* value) noexcept;

    /// Diagnostics.
    namespace detail {
      /**
       * Number of calls since process start into the entry points of this
       * library that read YAML text or build YAML nodes: parse_yaml,
       * parse_yaml_tree, normalize_authored_params and override_yaml. Each
       * call counts once, whether or not it succeeds. It exists for tests and
       * diagnostics that show a code path performs no YAML work.
       */
      CURF_CONFIG_EXPORT std::uint64_t yaml_use_count() noexcept;
    }  // namespace detail
  }  // namespace config
}  // namespace curf
