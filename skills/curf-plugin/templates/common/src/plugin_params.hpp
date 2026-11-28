// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The plug-in's parameter schema and reader, generated from
 * parameters.def. DO NOT EDIT. Included once, by the plug-in's cuRF-side
 * source. A scatterer track defines PLUGIN_MODEL_HAS_CAPACITY first, which adds the
 * required max_scatterers parameter.
 */
#pragma once

#include <cstdint>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/config/schema.hpp>
#include <iterator>
#include <limits>
#include <string>

#include "model.hpp"
#include "names.hpp"

namespace plugin_model {
  namespace {
    using namespace curf;

    // --- Parameter schema, generated from parameters.def ---------------------
#define PLUGIN_MODEL_SCHEMA_real(name, dimension_, description_, minimum_, maximum_) \
  constexpr ParamSchema name##_schema{.type = ParamType::real,                       \
                                      .dimension = ParamDimension::dimension_,       \
                                      .description = param_string(description_),     \
                                      .has_minimum = true,                           \
                                      .has_maximum = true,                           \
                                      .minimum = real_value(minimum_),               \
                                      .maximum = real_value(maximum_)};
#define PLUGIN_MODEL_SCHEMA_integer(name, dimension_, description_, minimum_, maximum_) \
  constexpr ParamSchema name##_schema{.type = ParamType::integer,                       \
                                      .description = param_string(description_),        \
                                      .has_minimum = true,                              \
                                      .has_maximum = true,                              \
                                      .minimum = integer_value(minimum_),               \
                                      .maximum = integer_value(maximum_)};
#define PLUGIN_MODEL_SCHEMA_text(name, dimension_, description_, minimum_, maximum_) \
  constexpr ParamSchema name##_schema{.type = ParamType::string,                     \
                                      .description = param_string(description_)};
#define PLUGIN_MODEL_SCHEMA(kind, name, dimension, description, fallback, minimum, maximum) \
  PLUGIN_MODEL_SCHEMA_##kind(name, dimension, description, minimum, maximum)
#define PARAM PLUGIN_MODEL_SCHEMA
#include "parameters.def"
#undef PARAM

    constexpr ParamSchema seed_schema{
        .type = ParamType::integer,
        .description = param_string("Seed of every random draw of the model."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = integer_value(0),
        .maximum = integer_value(std::numeric_limits<std::int64_t>::max())};
#ifdef PLUGIN_MODEL_HAS_CAPACITY
    constexpr ParamSchema max_scatterers_schema{
        .type = ParamType::integer,
        .description = param_string(
            "Most scatterers the model may produce per transmission; the run stops with an "
            "error if it produces more."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = integer_value(1),
        .maximum = integer_value(std::numeric_limits<std::int32_t>::max())};
#endif

#define PLUGIN_MODEL_FIELD_real(id_, fallback_) \
  {.name = param_string(#id_),                  \
   .schema = &id_##_schema,                     \
   .has_default = true,                         \
   .default_value = real_value(fallback_)},
#define PLUGIN_MODEL_FIELD_integer(id_, fallback_) \
  {.name = param_string(#id_),                     \
   .schema = &id_##_schema,                        \
   .has_default = true,                            \
   .default_value = integer_value(fallback_)},
#define PLUGIN_MODEL_FIELD_text(id_, fallback_) \
  {.name = param_string(#id_), .schema = &id_##_schema, .required = true},
#define PLUGIN_MODEL_FIELD(kind, name, dimension, description, fallback, minimum, maximum) \
  PLUGIN_MODEL_FIELD_##kind(name, fallback)
    constexpr ParamField fields[] = {
#define PARAM PLUGIN_MODEL_FIELD
#include "parameters.def"
#undef PARAM
        {.name = param_string("seed"),
         .schema = &seed_schema,
         .has_default = true,
         .default_value = integer_value(0)},
#ifdef PLUGIN_MODEL_HAS_CAPACITY
        {.name = param_string("max_scatterers"),
         .schema = &max_scatterers_schema,
         .required = true},
#endif
    };
    constexpr ParamSchema schema{.type = ParamType::object,
                                 .description = param_string(PLUGIN_TYPE_DESCRIPTION),
                                 .fields = fields,
                                 .field_count = std::size(fields)};

    // --- Parameter reader -----------------------------------------------------
    double read_real(const Params& params, const char* name, double fallback) {
      return real(params, name, fallback);
    }
    std::int64_t read_integer(const Params& params, const char* name, std::int64_t fallback) {
      return integer(params, name, fallback);
    }
    std::string read_text(const Params& params, const char* name, const char*) {
      const ParamString value = text(get(params, name));
      return std::string(value.data, value.size);
    }
#define PLUGIN_MODEL_READ(kind, name, dimension, description, fallback, minimum, maximum) \
  parameters.name = read_##kind(params, #name, fallback);

    // Throws ParamError.
    Parameters read_parameters(const Params& params) {
      Parameters parameters{};
#define PARAM PLUGIN_MODEL_READ
#include "parameters.def"
#undef PARAM
      return parameters;
    }
  }  // namespace
}  // namespace plugin_model
