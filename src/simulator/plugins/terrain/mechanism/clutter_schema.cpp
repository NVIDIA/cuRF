// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The static schema of curf.terrain.clutter and the reader of its normalized
 * parameters. The schema refuses unknown keys, the ranges it can express and a missing region;
 * the reader refuses the rest (strict positivity); an absent automatic key keeps its auto value.
 */
#include <cmath>
#include <cstdint>
#include <curf/simulator/config/params.hpp>
#include <iterator>
#include <string_view>

#include "mechanism/clutter_settings.hpp"
#include "physics/sigma0_tables.hpp"

namespace curf::terrain {
  namespace {
    constexpr ParamSchema kSeedSchema{
        .type = ParamType::integer,
        .description = param_string("Philox seed of the speckle, the canopy dither and the motion "
                                    "draws, an integer >= 0 (default 1)."),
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
            "The clutter region in the scene frame: lower-left corner [x, y] and extent [x, y] "
            "in m, each extent > 0. It must lie inside the terrain rectangle and on its layer "
            "grid (offset and extent whole numbers of cells)."),
        .fields = kRegionFields,
        .field_count = std::size(kRegionFields)};

    constexpr ParamSchema kSpacingSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string(
            "Patch spacing in m, the layer spacing divided by a whole number. Absent: auto, "
            "L / ceil(L / min(c / 2B, wavelength / 2 aperture angle)) from the waveform and the "
            "bound platform: patches no coarser than the range resolution or the cross-range "
            "resolution of the planned aperture.")};

    constexpr ParamSchema kLayersSchema{
        .type = ParamType::integer,
        .description = param_string("Vertical canopy layers per patch cell, 1 to 8 (default 2)."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = integer_value(1),
        .maximum = integer_value(kMaxCanopyLayers)};

    constexpr ParamSchema kSwitchSchema{.type = ParamType::boolean};
    constexpr ParamField kComponentFields[] = {{.name = param_string("ground"),
                                                .schema = &kSwitchSchema,
                                                .has_default = true,
                                                .default_value = boolean_value(true)},
                                               {.name = param_string("canopy"),
                                                .schema = &kSwitchSchema,
                                                .has_default = true,
                                                .default_value = boolean_value(true)},
                                               {.name = param_string("trunk"),
                                                .schema = &kSwitchSchema,
                                                .has_default = true,
                                                .default_value = boolean_value(true)},
                                               {.name = param_string("shadow"),
                                                .schema = &kSwitchSchema,
                                                .has_default = true,
                                                .default_value = boolean_value(true)},
                                               {.name = param_string("motion"),
                                                .schema = &kSwitchSchema,
                                                .has_default = true,
                                                .default_value = boolean_value(true)}};
    constexpr ParamSchema kComponentsSchema{
        .type = ParamType::object,
        .description = param_string(
            "Component switches, all on by default: ground, canopy and trunk carriers; shadow "
            "(off: transmissivity 1 for every carrier); motion (off: every class static)."),
        .fields = kComponentFields,
        .field_count = std::size(kComponentFields)};

    constexpr ParamSchema kWindSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::speed,
        .description = param_string("Wind in m/s, 2 to 20, for the Billingsley motion of the "
                                    "vegetated classes and the water sigma0 (default 4)."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = real_value(kWaterWindLow_mps),
        .maximum = real_value(kWaterWindHigh_mps)};

    constexpr ParamSchema kIntervalSchema{
        .type = ParamType::integer,
        .description = param_string(
            "Visibility interval tau in ns: the horizon test runs at the nearest knot k tau of "
            "absolute GPS time; 0 tests every pulse. Absent: auto, the largest divisor of 1 s "
            "within the time a shadow edge takes to move half a patch at the planned platform "
            "speed and the scene's relief, set at prepare (needs the platform and a bounded "
            "timeline)."),
        .has_minimum = true,
        .minimum = integer_value(0)};

    constexpr ParamSchema kRadiusSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string(
            "Optional footprint culling: only carriers within this horizontal distance (m, > 0) "
            "of each window's SAR scene reference point are kept.")};

    constexpr ParamSchema kTileSchema{
        .type = ParamType::integer,
        .description = param_string("Largest sub-batch (tile) in carriers, >= 1 (default "
                                    "4194304)."),
        .has_minimum = true,
        .minimum = integer_value(1)};

    constexpr ParamSchema kTrunksSchema{
        .type = ParamType::integer,
        .description = param_string("Trunk capacity, >= 0. Absent: auto, ceil(region area / 4 "
                                    "m^2). More trunks in the region are refused at prepare."),
        .has_minimum = true,
        .minimum = integer_value(0)};

    constexpr ParamSchema kBlockRowsSchema{
        .type = ParamType::integer,
        .description = param_string("Most TX rows in one block, 1 to 2^20 (default 16); prepare "
                                    "sizes the block scratch for it and a larger block is "
                                    "refused (work_limit)."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = integer_value(1),
        .maximum = integer_value(kMaxBlockRowsLimit)};

    constexpr ParamSchema kMotionReferenceSchema{
        .type = ParamType::integer,
        .description = param_string(
            "GPS ns origin of the vegetation motion clock (the Billingsley motion's time). "
            "At or above 0; absent: the timeline's collection epoch.")};

    constexpr ParamField kFields[] = {
        {.name = param_string("seed"),
         .schema = &kSeedSchema,
         .has_default = true,
         .default_value = integer_value(1)},
        {.name = param_string("region"), .schema = &kRegionSchema, .required = true},
        {.name = param_string("patch_spacing_m"), .schema = &kSpacingSchema},
        {.name = param_string("canopy_layers"),
         .schema = &kLayersSchema,
         .has_default = true,
         .default_value = integer_value(2)},
        {.name = param_string("components"), .schema = &kComponentsSchema},
        {.name = param_string("wind_mps"),
         .schema = &kWindSchema,
         .has_default = true,
         .default_value = real_value(4.0)},
        {.name = param_string("visibility_interval_ns"), .schema = &kIntervalSchema},
        {.name = param_string("footprint_radius_m"), .schema = &kRadiusSchema},
        {.name = param_string("max_tile_carriers"),
         .schema = &kTileSchema,
         .has_default = true,
         .default_value = integer_value(kDefaultMaxTileCarriers)},
        {.name = param_string("max_trunks"), .schema = &kTrunksSchema},
        {.name = param_string("max_block_rows"),
         .schema = &kBlockRowsSchema,
         .has_default = true,
         .default_value = integer_value(kDefaultMaxBlockRows)},
        {.name = param_string("motion_reference_epoch_gps_ns"), .schema = &kMotionReferenceSchema}};

    constexpr ParamSchema kSchema{
        .type = ParamType::object,
        .description = param_string(
            "Terrain clutter of the bound curf.terrain.surface for SAR: diagonal HH/VV ground, "
            "canopy-layer and trunk-ground carriers at true heights, with terrain and crown "
            "shadow, speckle and Billingsley wind motion."),
        .fields = kFields,
        .field_count = std::size(kFields)};

    void read_pair(const Params& value, double (&out)[2]) {
      const ParamList items = list(value, 2, 2);
      out[0] = number(items.data[0]);
      out[1] = number(items.data[1]);
    }
  }  // namespace

  const ParamSchema& clutter_schema() noexcept { return kSchema; }

  ClutterSettings read_clutter_settings(const Params& params) {
    ClutterSettings settings{};
    const std::int64_t seed = integer(params, "seed", 1);
    require(seed >= 0, "terrain clutter seed must be an integer >= 0");
    settings.seed = static_cast<std::uint64_t>(seed);

    const Params* region = find(params, "region");
    require(region != nullptr, "terrain clutter region is required");
    read_pair(get(*region, "origin_m"), settings.origin_m);
    read_pair(get(*region, "extent_m"), settings.extent_m);
    require(settings.extent_m[0] > 0.0 && settings.extent_m[1] > 0.0,
            "terrain clutter region extent_m must be > 0 along both axes");

    const Params* spacing = find(params, "patch_spacing_m");
    if (spacing != nullptr) {
      settings.patch_spacing_m = number(*spacing);
      require(settings.patch_spacing_m > 0.0, "terrain clutter patch_spacing_m must be > 0");
    }

    const std::int64_t layers = integer(params, "canopy_layers", 2);
    require(layers >= 1 && layers <= kMaxCanopyLayers,
            "terrain clutter canopy_layers must be 1 to 8");
    settings.canopy_layers = static_cast<std::int32_t>(layers);

    if (const Params* components = find(params, "components")) {
      settings.ground = boolean(*components, "ground", true);
      settings.canopy = boolean(*components, "canopy", true);
      settings.trunk = boolean(*components, "trunk", true);
      settings.shadow = boolean(*components, "shadow", true);
      settings.motion = boolean(*components, "motion", true);
    }

    settings.wind_mps = real(params, "wind_mps", 4.0);
    require(settings.wind_mps >= kWaterWindLow_mps && settings.wind_mps <= kWaterWindHigh_mps,
            "terrain clutter wind_mps must be 2 to 20 m/s");

    const Params* interval = find(params, "visibility_interval_ns");
    if (interval != nullptr) {
      settings.visibility_interval_ns = integer(*interval);
      require(settings.visibility_interval_ns >= 0,
              "terrain clutter visibility_interval_ns must be >= 0");
    }

    if (const Params* radius = find(params, "footprint_radius_m")) {
      settings.footprint_radius_m = number(*radius);
      require(settings.footprint_radius_m > 0.0, "terrain clutter footprint_radius_m must be > 0");
    }

    settings.max_tile_carriers = integer(params, "max_tile_carriers", kDefaultMaxTileCarriers);
    require(settings.max_tile_carriers >= 1, "terrain clutter max_tile_carriers must be >= 1");

    const Params* trunks = find(params, "max_trunks");
    if (trunks != nullptr) {
      settings.max_trunks = integer(*trunks);
      require(settings.max_trunks >= 0, "terrain clutter max_trunks must be >= 0");
    }

    settings.max_block_rows = integer(params, "max_block_rows", kDefaultMaxBlockRows);
    require(settings.max_block_rows >= 1 && settings.max_block_rows <= kMaxBlockRowsLimit,
            "terrain clutter max_block_rows must be 1 to 2^20");

    if (const Params* reference = find(params, "motion_reference_epoch_gps_ns")) {
      settings.has_motion_reference = true;
      settings.motion_reference_epoch_gps_ns = integer(*reference);
      // GPS times are at or above 0, so a reference at or above 0 keeps every row time's
      // difference from it inside int64.
      require(settings.motion_reference_epoch_gps_ns >= 0,
              "terrain clutter motion_reference_epoch_gps_ns must be >= 0");
    }
    return settings;
  }
}  // namespace curf::terrain
