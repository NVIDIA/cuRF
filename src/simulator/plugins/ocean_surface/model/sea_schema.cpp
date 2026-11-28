// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Static parameter schema of the curf.ocean_surface.sea model.
 *
 * Every key is optional. Descriptions state the default and the range, which
 * resolve_sea_parameters enforces with messages that name the key.
 */
#include "model/sea_schema.hpp"

#include <cstddef>
#include <cstdint>
#include <curf/simulator/config/params.hpp>
#include <iterator>

namespace curf::ocean_surface {
  namespace {
    constexpr ParamSchema kEpochSchema{
        .type = ParamType::integer,
        .description =
            param_string("GPS time of the sea's time origin in nanoseconds (default 0).")};
    constexpr ParamSchema kSeedSchema{
        .type = ParamType::integer,
        .description =
            param_string("Random seed of the sea realization, an integer >= 0 (default 0)."),
        .has_minimum = true,
        .minimum = integer_value(0)};
    constexpr ParamSchema kSeaStateSchema{
        .type = ParamType::integer,
        .description =
            param_string("Sea state 0..9; selects wind speed, Hs and Tp from the preset "
                         "table, with JONSWAP gamma 3.3 and spreading s_max 10 (default 3).")};
    constexpr ParamSchema kDirectionSchema{
        .type = ParamType::real,
        .description =
            param_string("Direction the waves travel toward, in degrees counterclockwise "
                         "from +x; not a compass bearing (default 0).")};
    constexpr ParamSchema kSpeedComponentSchema{.type = ParamType::real,
                                                .dimension = ParamDimension::speed};
    constexpr ParamSchema kCurrentSchema{
        .type = ParamType::list,
        .description = param_string("Uniform surface current [x, y] in m/s, magnitude at most 5 "
                                    "(default [0, 0])."),
        .element = &kSpeedComponentSchema,
        .min_items = 2,
        .has_max_items = true,
        .max_items = 2};
    constexpr ParamSchema kChoppinessSchema{
        .type = ParamType::real,
        .description = param_string("Horizontal displacement factor in [0, 1]; 0 is the linear "
                                    "surface (default 1).")};
    constexpr ParamSchema kMeanLevelSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Mean water level z in m (default 0).")};

    constexpr ParamSchema kHsSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Significant wave height in m, in (0, 30].")};
    constexpr ParamSchema kTpSchema{.type = ParamType::real,
                                    .dimension = ParamDimension::time,
                                    .description = param_string("Peak period in s, in [1, 30].")};
    constexpr ParamSchema kGammaSchema{
        .type = ParamType::real,
        .description =
            param_string("JONSWAP peak enhancement in [1, 10]; 1 gives Pierson-Moskowitz.")};
    constexpr ParamSchema kSpreadingSchema{
        .type = ParamType::real,
        .description = param_string("Peak cos-2s spreading exponent s_max in [1, 100].")};
    constexpr ParamSchema kWindSpeedSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::speed,
        .description = param_string("Wind speed U10 in m/s, in [0, 60]; recorded for radar use, "
                                    "it does not change the surface.")};
    constexpr ParamField kOverrideFields[] = {
        {.name = param_string("hs_m"), .schema = &kHsSchema},
        {.name = param_string("tp_s"), .schema = &kTpSchema},
        {.name = param_string("gamma"), .schema = &kGammaSchema},
        {.name = param_string("spreading_s_max"), .schema = &kSpreadingSchema},
        {.name = param_string("wind_speed_mps"), .schema = &kWindSpeedSchema}};
    constexpr ParamSchema kOverridesSchema{
        .type = ParamType::object,
        .description =
            param_string("Replacements for the preset values; each applies only when set."),
        .fields = kOverrideFields,
        .field_count = std::size(kOverrideFields)};

    constexpr ParamSchema kLengthSchema{.type = ParamType::real,
                                        .dimension = ParamDimension::length};
    constexpr ParamSchema kCenterSchema{
        .type = ParamType::list,
        .description = param_string("Region center [x, y] in m (default [0, 0])."),
        .element = &kLengthSchema,
        .min_items = 2,
        .has_max_items = true,
        .max_items = 2};
    constexpr ParamSchema kExtentSchema{
        .type = ParamType::list,
        .description = param_string("Region size [x, y] in m, each in (0, 100000] (default "
                                    "[2000, 2000])."),
        .element = &kLengthSchema,
        .min_items = 2,
        .has_max_items = true,
        .max_items = 2};
    constexpr ParamSchema kSpacingSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Finest raster spacing in m, in (0, 100] (default 0.25).")};
    constexpr ParamField kRegionFields[] = {
        {.name = param_string("center_m"), .schema = &kCenterSchema},
        {.name = param_string("extent_m"), .schema = &kExtentSchema},
        {.name = param_string("spacing_m"), .schema = &kSpacingSchema}};
    constexpr ParamSchema kRegionSchema{
        .type = ParamType::object,
        .description = param_string("Scene area the sea must cover without visible repetition."),
        .fields = kRegionFields,
        .field_count = std::size(kRegionFields)};

    constexpr ParamSchema kTileSizeSchema{.type = ParamType::real,
                                          .dimension = ParamDimension::length,
                                          .description = param_string("Tile period in m, > 0.")};
    constexpr ParamSchema kTileSamplesSchema{
        .type = ParamType::integer,
        .description = param_string("Samples per tile side, even and in 16..4096.")};
    constexpr ParamField kTileFields[] = {
        {.name = param_string("size_m"), .schema = &kTileSizeSchema, .required = true},
        {.name = param_string("n"), .schema = &kTileSamplesSchema, .required = true}};
    constexpr ParamSchema kTileSchema{.type = ParamType::object,
                                      .fields = kTileFields,
                                      .field_count = std::size(kTileFields)};
    constexpr ParamSchema kCascadeSchema{
        .type = ParamType::list,
        .description =
            param_string("Explicit FFT tiles, coarsest first; omitted or empty selects the "
                         "tiles automatically from the region and the spectrum."),
        .element = &kTileSchema};

    constexpr ParamSchema kEnabledSchema{
        .type = ParamType::boolean,
        .description = param_string("Add the second-order correction (default true).")};
    constexpr ParamSchema kRankSchema{
        .type = ParamType::integer,
        .description = param_string("Terms per second-order kernel in the low-rank expansion, in "
                                    "1..64 (default 8).")};
    constexpr ParamField kSecondOrderFields[] = {
        {.name = param_string("enabled"), .schema = &kEnabledSchema},
        {.name = param_string("rank"), .schema = &kRankSchema}};
    constexpr ParamSchema kSecondOrderSchema{
        .type = ParamType::object,
        .description =
            param_string("Second-order (bound) waves over every pair of free modes, from a "
                         "low-rank expansion of the kernels: sharper crests and flatter "
                         "troughs."),
        .fields = kSecondOrderFields,
        .field_count = std::size(kSecondOrderFields)};

    constexpr ParamSchema kMaxDeviceBytesSchema{
        .type = ParamType::integer,
        .description =
            param_string("Most device memory the model may hold, in bytes, at least 64 MiB "
                         "(default 4294967296, 4 GiB). Preparing or a call that would need "
                         "more fails with work_limit."),
        .has_minimum = true,
        .minimum = integer_value(kMinimumMaxDeviceBytes)};

    constexpr ParamField kSeaFields[] = {
        {.name = param_string("epoch_gps_ns"), .schema = &kEpochSchema},
        {.name = param_string("seed"), .schema = &kSeedSchema},
        {.name = param_string("sea_state"), .schema = &kSeaStateSchema},
        {.name = param_string("direction_deg"), .schema = &kDirectionSchema},
        {.name = param_string("current_mps"), .schema = &kCurrentSchema},
        {.name = param_string("choppiness"), .schema = &kChoppinessSchema},
        {.name = param_string("mean_level_m"), .schema = &kMeanLevelSchema},
        {.name = param_string("overrides"), .schema = &kOverridesSchema},
        {.name = param_string("region"), .schema = &kRegionSchema},
        {.name = param_string("cascade"), .schema = &kCascadeSchema},
        {.name = param_string("second_order"), .schema = &kSecondOrderSchema},
        {.name = param_string("max_device_bytes"), .schema = &kMaxDeviceBytesSchema}};
    constexpr ParamSchema kSea{
        .type = ParamType::object,
        .description =
            param_string("Deep-water open-ocean surface: a JONSWAP sea with cos-2s "
                         "spreading, choppy waves and a uniform current, from a sea-state "
                         "preset and overrides."),
        .fields = kSeaFields,
        .field_count = std::size(kSeaFields)};
  }  // namespace

  const ParamSchema& sea_schema() noexcept { return kSea; }
}  // namespace curf::ocean_surface
