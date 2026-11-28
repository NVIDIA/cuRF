// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The parameter schema of curf.sea_clutter.ocean: the clutter
 * seed, the patch region in the scene frame, the patch spacing, the radar frequency and the
 * component switches, plus an optional breaker pool capacity, the most TX rows per block
 * and the knot step of the sea sampling.
 */
#include "mechanism/ocean_schema.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/simulator/config/params.hpp>
#include <iterator>
#include <string_view>

namespace curf::sea_clutter {
  namespace {
    constexpr ParamSchema kSeedSchema{
        .type = ParamType::integer,
        .description = param_string("Clutter random seed, separate from the sea's seed."),
        .has_minimum = true,
        .minimum = integer_value(0)};
    constexpr ParamSchema kLengthSchema{.type = ParamType::real,
                                        .dimension = ParamDimension::length};
    constexpr ParamSchema kPairSchema{.type = ParamType::list,
                                      .element = &kLengthSchema,
                                      .min_items = 2,
                                      .has_max_items = true,
                                      .max_items = 2};
    constexpr ParamField kRegionFields[] = {
        {.name = param_string("origin_m"), .schema = &kPairSchema, .required = true},
        {.name = param_string("extent_m"), .schema = &kPairSchema, .required = true}};
    constexpr ParamSchema kRegionSchema{
        .type = ParamType::object,
        .description = param_string(
            "Patch region in the scene frame: its lower corner [x, y] and extent [x, y], m. "
            "Patches sit at cell centers origin + ((i + 1/2), (j + 1/2)) patch_spacing_m."),
        .fields = kRegionFields,
        .field_count = std::size(kRegionFields)};
    constexpr ParamSchema kSpacingSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string(
            "Patch spacing, m: at least 0.5 m, the sea is sampled below pi / spacing.")};
    constexpr ParamSchema kFrequencySchema{
        .type = ParamType::real,
        .dimension = ParamDimension::frequency,
        .description = param_string(
            "Radar frequency, Hz: C band [4, 8) GHz or X band [8, 12) GHz; every TX row's carrier "
            "must be within 1% of it.")};
    constexpr ParamSchema kSwitchSchema{.type = ParamType::boolean};
    constexpr ParamField kComponentFields[] = {{.name = param_string("bragg"),
                                                .schema = &kSwitchSchema,
                                                .has_default = true,
                                                .default_value = boolean_value(true)},
                                               {.name = param_string("specular"),
                                                .schema = &kSwitchSchema,
                                                .has_default = true,
                                                .default_value = boolean_value(true)},
                                               {.name = param_string("breaking"),
                                                .schema = &kSwitchSchema,
                                                .has_default = true,
                                                .default_value = boolean_value(true)},
                                               {.name = param_string("modulation"),
                                                .schema = &kSwitchSchema,
                                                .has_default = true,
                                                .default_value = boolean_value(true)},
                                               {.name = param_string("speckle"),
                                                .schema = &kSwitchSchema,
                                                .has_default = true,
                                                .default_value = boolean_value(true)}};
    constexpr ParamSchema kComponentsSchema{
        .type = ParamType::object,
        .description = param_string(
            "Component switches, all on by default: Bragg carriers, specular carriers, breakers, "
            "hydrodynamic modulation and speckle. A component switched off has amplitude 0; "
            "without speckle every component's factor is 1."),
        .fields = kComponentFields,
        .field_count = std::size(kComponentFields)};
    constexpr ParamSchema kPoolSchema{
        .type = ParamType::integer,
        .description = param_string(
            "Breaker pool entries per TX row; by default the 1e-9 binomial tail at a breaking "
            "fraction of 0.3. Breakers beyond it are dropped from the highest patch and counted."),
        .has_minimum = true,
        .minimum = integer_value(0)};
    // The scatter stages give a model no workspace, so prepare allocates the block scratch
    // and reserves the sea's sampling for this many rows.
    constexpr ParamSchema kBlockRowsSchema{
        .type = ParamType::integer,
        .description = param_string(
            "Most TX rows in one block; prepare sizes the block scratch and the sea's sampling for "
            "it, and a larger block is refused (work_limit). Look-back rows are refused."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = integer_value(1),
        .maximum = integer_value(kMaxBlockRowsLimit)};
    // The sea is sampled at knots k dt and interpolated to each pulse.
    constexpr ParamSchema kTimeStepSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::time,
        .description = param_string(
            "Knot step of the sea sampling, s: the sea is sampled every step on a global time "
            "grid and each pulse interpolated (4-knot cubic). 0 samples the sea at every pulse "
            "(exact). A positive step must be a whole number of ns dividing 1 s. Absent: derived "
            "at prepare so the line-of-sight position error stays below wavelength / 100, at "
            "most 50 ms.")};
    constexpr ParamSchema kDiagnosticsSchema{
        .type = ParamType::boolean,
        .description = param_string(
            "Log one record per block, 'sea_clutter ocean diagnostics {json}': its TX rows and the "
            "patch-rows its hulls mask and shadow. Off: nothing extra runs.")};
    constexpr ParamField kFields[] = {
        {.name = param_string("seed"), .schema = &kSeedSchema, .required = true},
        {.name = param_string("region"), .schema = &kRegionSchema, .required = true},
        {.name = param_string("patch_spacing_m"), .schema = &kSpacingSchema, .required = true},
        {.name = param_string("frequency_hz"), .schema = &kFrequencySchema, .required = true},
        {.name = param_string("components"), .schema = &kComponentsSchema},
        {.name = param_string("breaker_pool_capacity"), .schema = &kPoolSchema},
        {.name = param_string("max_block_rows"),
         .schema = &kBlockRowsSchema,
         .has_default = true,
         .default_value = integer_value(kDefaultMaxBlockRows)},
        {.name = param_string("sea_time_step_s"), .schema = &kTimeStepSchema},
        {.name = param_string("diagnostics"),
         .schema = &kDiagnosticsSchema,
         .has_default = true,
         .default_value = boolean_value(false)}};
    constexpr ParamSchema kSchema{
        .type = ParamType::object,
        .description = param_string(
            "Sea clutter of the bound sea as moving patches with diagonal HH/VV carriers: Bragg "
            "toward and away, specular and breakers."),
        .fields = kFields,
        .field_count = std::size(kFields)};

    const Params* field(const Params& params, const char* key) noexcept {
      if (params.kind != ParamKind::object) return nullptr;
      const std::string_view wanted(key);
      for (std::size_t i = 0; i < params.value.object.size; ++i) {
        const ParamEntry& entry = params.value.object.data[i];
        if (std::string_view(entry.name.data, entry.name.size) == wanted) return &entry.value;
      }
      return nullptr;
    }

    bool read_number(const Params* value, double& out) noexcept {
      if (value == nullptr) return false;
      if (value->kind == ParamKind::real) {
        out = value->value.real;
        return true;
      }
      if (value->kind == ParamKind::integer) {
        out = static_cast<double>(value->value.integer);
        return true;
      }
      return false;
    }

    bool read_pair(const Params* value, double (&out)[2]) noexcept {
      if (value == nullptr || value->kind != ParamKind::list || value->value.list.size != 2)
        return false;
      return read_number(&value->value.list.data[0], out[0]) &&
             read_number(&value->value.list.data[1], out[1]);
    }

    // An absent switch keeps its default.
    bool read_switch(const Params* components, const char* key, bool& out) noexcept {
      const Params* value = components ? field(*components, key) : nullptr;
      if (value == nullptr) return true;
      if (value->kind != ParamKind::boolean) return false;
      out = value->value.boolean;
      return true;
    }
  }  // namespace

  const ParamSchema& ocean_mechanism_schema() noexcept { return kSchema; }

  Status read_ocean_settings(const Params& params, OceanSettings& out) noexcept {
    OceanSettings settings{};
    const Params* seed = field(params, "seed");
    if (seed == nullptr || seed->kind != ParamKind::integer || seed->value.integer < 0)
      return invalid("sea clutter seed must be an integer >= 0");
    settings.seed = static_cast<std::uint64_t>(seed->value.integer);

    const Params* region = field(params, "region");
    if (region == nullptr || !read_pair(field(*region, "origin_m"), settings.origin_m) ||
        !read_pair(field(*region, "extent_m"), settings.extent_m))
      return invalid("sea clutter region needs origin_m and extent_m, two numbers each");
    if (!read_number(field(params, "patch_spacing_m"), settings.spacing_m))
      return invalid("sea clutter patch_spacing_m must be a number");
    if (!read_number(field(params, "frequency_hz"), settings.frequency_hz))
      return invalid("sea clutter frequency_hz must be a number");

    const Params* components = field(params, "components");
    if (components != nullptr && components->kind != ParamKind::object)
      return invalid("sea clutter components must be an object");
    if (!read_switch(components, "bragg", settings.bragg) ||
        !read_switch(components, "specular", settings.specular) ||
        !read_switch(components, "breaking", settings.breaking) ||
        !read_switch(components, "modulation", settings.modulation) ||
        !read_switch(components, "speckle", settings.speckle))
      return invalid("sea clutter component switches must be true or false");

    const Params* pool = field(params, "breaker_pool_capacity");
    if (pool != nullptr) {
      if (pool->kind != ParamKind::integer || pool->value.integer < 0)
        return invalid("sea clutter breaker_pool_capacity must be an integer >= 0");
      settings.pool_capacity = pool->value.integer;
    }

    const Params* block_rows = field(params, "max_block_rows");
    if (block_rows != nullptr) {
      if (block_rows->kind != ParamKind::integer || block_rows->value.integer < 1 ||
          block_rows->value.integer > kMaxBlockRowsLimit)
        return invalid("sea clutter max_block_rows must be an integer in [1, 2^20]");
      settings.max_block_rows = block_rows->value.integer;
    }

    // 0 is exact sampling; a positive step is a whole number of ns dividing 1 s.
    const Params* time_step = field(params, "sea_time_step_s");
    if (time_step != nullptr) {
      double step_s = 0.0;
      if (!read_number(time_step, step_s) || !std::isfinite(step_s) || step_s < 0.0 || step_s > 1.0)
        return invalid("sea clutter sea_time_step_s must be a number in [0, 1] s");
      const double step_ns = step_s * 1e9;
      const std::int64_t whole_ns = std::llround(step_ns);
      if (step_s > 0.0 &&
          (whole_ns < 1 || std::fabs(step_ns - static_cast<double>(whole_ns)) > 1e-3 ||
           kSecond_ns % whole_ns != 0))
        return invalid(
            "sea clutter sea_time_step_s must be 0 or a whole number of ns that divides 1 s");
      settings.time_step_ns = whole_ns;
    }

    const Params* diagnostics = field(params, "diagnostics");
    if (diagnostics != nullptr) {
      if (diagnostics->kind != ParamKind::boolean)
        return invalid("sea clutter diagnostics must be true or false");
      settings.diagnostics = diagnostics->value.boolean;
    }
    out = settings;
    return success();
  }
}  // namespace curf::sea_clutter
