// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Static parameter schema of curf.terrain.surface.
 * Every key is optional; the preset supplies what is absent. Descriptions state the default
 * (for rolling_mixed) and the range that resolve_surface_params enforces.
 */
#include "model/surface_schema.hpp"

#include <cstdint>
#include <curf/simulator/config/params.hpp>
#include <iterator>
#include <limits>
#include <string_view>

#include "model/surface_params.hpp"

namespace curf::terrain {
  namespace {
    constexpr ParamSchema kLengthSchema{.type = ParamType::real,
                                        .dimension = ParamDimension::length};

    constexpr ParamSchema kSeedSchema{
        .type = ParamType::integer,
        .description = param_string("Seed of every generated layer and instance, an integer >= 0 "
                                    "(default 1)."),
        .has_minimum = true,
        .minimum = integer_value(0)};

    constexpr ParamSchema kLatitudeSchema{
        .type = ParamType::real,
        .description = param_string("Anchor latitude in degrees, in [-90, 90] (default 0).")};
    constexpr ParamSchema kLongitudeSchema{
        .type = ParamType::real,
        .description = param_string("Anchor longitude in degrees, in [-180, 180] (default 0).")};
    constexpr ParamSchema kHeightSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Anchor height in m (default 0).")};
    constexpr ParamSchema kCrsSchema{
        .type = ParamType::string,
        .description = param_string("Coordinate reference system of the anchor (default "
                                    "EPSG:4326).")};
    constexpr ParamField kGeoreferenceFields[] = {
        {.name = param_string("latitude_deg"), .schema = &kLatitudeSchema},
        {.name = param_string("longitude_deg"), .schema = &kLongitudeSchema},
        {.name = param_string("height_m"), .schema = &kHeightSchema},
        {.name = param_string("crs"), .schema = &kCrsSchema}};
    constexpr ParamSchema kGeoreferenceSchema{
        .type = ParamType::object,
        .description = param_string("Georeferenced anchor of the local ENU frame; metadata in "
                                    "this version, written to the layer manifest."),
        .fields = kGeoreferenceFields,
        .field_count = std::size(kGeoreferenceFields)};

    constexpr ParamSchema kOriginSchema{
        .type = ParamType::list,
        .description = param_string("Lower-left corner [x, y] of the layer rectangle in m, x "
                                    "east and y north of the anchor (default [-1000, -1000])."),
        .element = &kLengthSchema,
        .min_items = 2,
        .has_max_items = true,
        .max_items = 2};
    constexpr ParamSchema kExtentSchema{
        .type = ParamType::list,
        .description = param_string("Rectangle size [x, y] in m, each side in [1, 2000] and a "
                                    "whole number of cells (default [2000, 2000])."),
        .element = &kLengthSchema,
        .min_items = 2,
        .has_max_items = true,
        .max_items = 2};
    constexpr ParamSchema kSpacingSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Layer cell size in m, in [0.25, 1] (default 0.5).")};

    constexpr Params kPresetNames[] = {string_value("flat_farmland"),
                                       string_value("rolling_mixed"),
                                       string_value("hilly_forest")};
    constexpr ParamSchema kPresetSchema{
        .type = ParamType::string,
        .description = param_string("Scene preset setting the terrain, land-cover and soil "
                                    "groups; every other key overrides it (default "
                                    "rolling_mixed)."),
        .enum_values = kPresetNames,
        .enum_count = std::size(kPresetNames)};

    constexpr Params kStyleNames[] = {string_value("flat"),
                                      string_value("rolling"),
                                      string_value("hilly")};
    constexpr ParamSchema kStyleSchema{
        .type = ParamType::string,
        .description = param_string("Terrain style; sets roughness, rolloff_length_m and "
                                    "elevation_range_m to the style's values (flat 4, 1000 m, 10 "
                                    "m; rolling 5, 1000 m, 45 m; hilly 4.5, 500 m, 100 m)."),
        .enum_values = kStyleNames,
        .enum_count = std::size(kStyleNames)};
    constexpr ParamSchema kElevationRangeSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Generated max - min elevation in m, in (0, 2000]; an "
                                    "imported elevation is used as is.")};
    constexpr ParamSchema kRoughnessSchema{
        .type = ParamType::real,
        .description = param_string("Spectral exponent beta of the height field, in [2, 8]; "
                                    "below 4 warns.")};
    constexpr ParamSchema kRolloffSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Roll-off length L_c of the height spectrum in m, > 0: flat "
                                    "power above this scale.")};
    constexpr ParamField kTerrainFields[] = {
        {.name = param_string("style"), .schema = &kStyleSchema},
        {.name = param_string("elevation_range_m"), .schema = &kElevationRangeSchema},
        {.name = param_string("roughness"), .schema = &kRoughnessSchema},
        {.name = param_string("rolloff_length_m"), .schema = &kRolloffSchema}};
    constexpr ParamSchema kTerrainSchema{
        .type = ParamType::object,
        .description = param_string("Spectral height field, scaled to the elevation range."),
        .fields = kTerrainFields,
        .field_count = std::size(kTerrainFields)};

    // Real value greater than zero.
    constexpr ParamSchema kFractionSchema{.type = ParamType::real,
                                          .description = param_string("Area fraction in [0, 1]."),
                                          .has_minimum = true,
                                          .has_maximum = true,
                                          .minimum = real_value(0.0),
                                          .maximum = real_value(1.0)};
    constexpr ParamField kFractionFields[] = {
        {.name = param_string("bare_soil"), .schema = &kFractionSchema, .required = true},
        {.name = param_string("grass"), .schema = &kFractionSchema, .required = true},
        {.name = param_string("crop"), .schema = &kFractionSchema, .required = true},
        {.name = param_string("shrub"), .schema = &kFractionSchema, .required = true},
        {.name = param_string("forest_broadleaf"), .schema = &kFractionSchema, .required = true},
        {.name = param_string("forest_conifer"), .schema = &kFractionSchema, .required = true},
        {.name = param_string("water"), .schema = &kFractionSchema, .required = true},
        {.name = param_string("road"), .schema = &kFractionSchema, .required = true}};
    constexpr ParamSchema kFractionsSchema{
        .type = ParamType::object,
        .description = param_string("Target area fraction of every class, summing to 1 within "
                                    "1e-6 (default 0.1, 0.25, 0.3, 0.05, 0.15, 0.05, 0.05, "
                                    "0.05)."),
        .fields = kFractionFields,
        .field_count = std::size(kFractionFields)};
    constexpr ParamSchema kParcelSizeSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Typical field-parcel size in m, > 0 (default 150)."),
        .has_minimum = true,
        .minimum = real_value(0.0),
        .exclusive_minimum = true};
    constexpr ParamSchema kRoadWidthSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Road and track width in m, > 0 (default 5)."),
        .has_minimum = true,
        .minimum = real_value(0.0),
        .exclusive_minimum = true};
    constexpr ParamSchema kClumpingSchema{
        .type = ParamType::real,
        .description = param_string("Forest clumping strength in [0, 1] (default 0.7)."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = real_value(0.0),
        .maximum = real_value(1.0)};
    constexpr ParamSchema kPreferenceSchema{
        .type = ParamType::real,
        .description = param_string("Stand preference for valleys, aspect and gentle slopes in "
                                    "[0, 1] (default 0.5)."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = real_value(0.0),
        .maximum = real_value(1.0)};
    constexpr ParamSchema kIsolatedSchema{
        .type = ParamType::real,
        .description = param_string("Trees per km^2 of bare soil, grass and crop, in [0, 10000] "
                                    "(default 40): 60 % stand in copses (about 5 trees within a "
                                    "few m), 40 % are solitary field trees, and shrub clumps add "
                                    "0.5 shrubs per tree."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = real_value(0.0),
        .maximum = real_value(kMaximumIsolatedTreesPerKm2)};
    constexpr ParamSchema kStandSpacingSchema{
        .type = ParamType::real,
        .description = param_string("Poisson-disk factor s, in (0, 4]: two stand trees keep d >= "
                                    "s (R_i + R_j), R = sqrt(ab) of the crown (default 0.8)."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = real_value(0.0),
        .maximum = real_value(kMaximumStandSpacing),
        .exclusive_minimum = true};
    constexpr ParamSchema kHeightCorrelationSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("1/e distance of the stand-tree heights in m, > 0 (default "
                                    "40)."),
        .has_minimum = true,
        .minimum = real_value(0.0),
        .exclusive_minimum = true};
    constexpr ParamSchema kHedgerowsEnabledSchema{
        .type = ParamType::boolean,
        .description = param_string("Hedgerows along parcel boundaries (default true).")};
    constexpr ParamSchema kGapFractionSchema{
        .type = ParamType::real,
        .description = param_string("Share of hedgerow length left open, in [0, 1] (default "
                                    "0.2)."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = real_value(0.0),
        .maximum = real_value(1.0)};
    constexpr ParamField kHedgerowFields[] = {
        {.name = param_string("enabled"), .schema = &kHedgerowsEnabledSchema},
        {.name = param_string("gap_fraction"), .schema = &kGapFractionSchema}};
    constexpr ParamSchema kHedgerowsSchema{.type = ParamType::object,
                                           .fields = kHedgerowFields,
                                           .field_count = std::size(kHedgerowFields)};
    constexpr ParamSchema kRiparianSchema{
        .type = ParamType::boolean,
        .description = param_string("Trees and shrubs on the water margins, in a 15 m band "
                                    "along the water (default true).")};
    constexpr ParamSchema kRiverSchema{
        .type = ParamType::boolean,
        .description = param_string("A river along the steepest-descent path (default true; "
                                    "false for flat_farmland).")};
    constexpr ParamField kLandCoverFields[] = {
        {.name = param_string("fractions"), .schema = &kFractionsSchema},
        {.name = param_string("parcel_size_m"), .schema = &kParcelSizeSchema},
        {.name = param_string("road_width_m"), .schema = &kRoadWidthSchema},
        {.name = param_string("forest_clumping"), .schema = &kClumpingSchema},
        {.name = param_string("terrain_preference"), .schema = &kPreferenceSchema},
        {.name = param_string("isolated_trees_per_km2"), .schema = &kIsolatedSchema},
        {.name = param_string("stand_spacing"), .schema = &kStandSpacingSchema},
        {.name = param_string("height_correlation_m"), .schema = &kHeightCorrelationSchema},
        {.name = param_string("hedgerows"), .schema = &kHedgerowsSchema},
        {.name = param_string("riparian"), .schema = &kRiparianSchema},
        {.name = param_string("river"), .schema = &kRiverSchema}};
    constexpr ParamSchema kLandCoverSchema{
        .type = ParamType::object,
        .description = param_string(
            "Classes, parcels and the vegetation placement processes. Every default below "
            "depends on preset; the values stated are those of rolling_mixed. flat_farmland "
            "differs in fractions (0.15, 0.20, 0.50, 0.03, 0.05, 0.02, 0.02, 0.03), "
            "parcel_size_m 200, forest_clumping 0.6, terrain_preference 0.3, "
            "isolated_trees_per_km2 20, gap_fraction 0.15 and river false; hilly_forest in "
            "fractions (0.05, 0.20, 0.10, 0.10, 0.30, 0.20, 0.02, 0.03), parcel_size_m 120, "
            "forest_clumping 0.8, terrain_preference 0.7, isolated_trees_per_km2 60 and "
            "gap_fraction 0.3. The fractions are listed in the order bare_soil, grass, crop, "
            "shrub, forest_broadleaf, forest_conifer, water, road."),
        .fields = kLandCoverFields,
        .field_count = std::size(kLandCoverFields)};

    constexpr ParamSchema kMoistureSchema{
        .type = ParamType::real,
        .description = param_string("Mean volumetric soil moisture in m^3/m^3, in [0.09, 0.31] "
                                    "where the sigma0 models are valid (default 0.2).")};
    constexpr ParamSchema kValleyWetnessSchema{
        .type = ParamType::real,
        .description = param_string("How much wetter valleys and water margins are, in [0, 1] "
                                    "(default 0.5).")};
    constexpr ParamSchema kRmsHeightSchema{
        .type = ParamType::list,
        .description = param_string("[low, high] soil rms height in m inside [0.0025, 0.029] "
                                    "where the sigma0 models are valid (default [0.005, 0.02])."),
        .element = &kLengthSchema,
        .min_items = 2,
        .has_max_items = true,
        .max_items = 2};
    constexpr ParamSchema kCorrelationLengthSchema{
        .type = ParamType::list,
        .description = param_string("[low, high] soil correlation length in m inside [0.013, "
                                    "0.097] where the sigma0 models are valid (default [0.02, "
                                    "0.08])."),
        .element = &kLengthSchema,
        .min_items = 2,
        .has_max_items = true,
        .max_items = 2};
    constexpr ParamField kSoilFields[] = {
        {.name = param_string("moisture_mean"), .schema = &kMoistureSchema},
        {.name = param_string("valley_wetness"), .schema = &kValleyWetnessSchema},
        {.name = param_string("rms_height_m"), .schema = &kRmsHeightSchema},
        {.name = param_string("correlation_length_m"), .schema = &kCorrelationLengthSchema}};
    constexpr ParamSchema kSoilSchema{
        .type = ParamType::object,
        .description = param_string("Soil moisture and roughness layers; values outside the "
                                    "ranges where the sigma0 models are valid are refused."),
        .fields = kSoilFields,
        .field_count = std::size(kSoilFields)};

    constexpr ParamSchema kVariationsSchema{
        .type = ParamType::boolean,
        .description = param_string("Per-instance variation of height, crown radius, asymmetry, "
                                    "lean, crown-edge irregularity, rotation and foliage "
                                    "brightness (canopy_gain); false sets each to zero and "
                                    "canopy_gain to 1 (default true).")};
    constexpr ParamSchema kCrownScaleSchema{
        .type = ParamType::real,
        .description = param_string("Factor on the crown diameter of broadleaf and conifer "
                                    "instances, in [0.5, 2.5]; the stand spacing and stem "
                                    "diameter follow (default 1)."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = real_value(kMinimumCrownScale),
        .maximum = real_value(kMaximumCrownScale)};
    constexpr ParamSchema kTreeDbSchema{
        .type = ParamType::real,
        .description = param_string("Spread in dB of the per-tree canopy_gain factor, a "
                                    "unit-mean lognormal, in [0, 10] (default 3.5)."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = real_value(0.0),
        .maximum = real_value(kMaximumFoliageSpread_db)};
    constexpr ParamSchema kClumpDbSchema{
        .type = ParamType::real,
        .description = param_string("Spread in dB of the within-crown clump factor of "
                                    "canopy_gain, a unit-mean lognormal, in [0, 10] (default "
                                    "2)."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = real_value(0.0),
        .maximum = real_value(kMaximumFoliageSpread_db)};
    constexpr ParamSchema kClumpScaleSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Lattice spacing in m of the clump noise, in [0.25, 10] "
                                    "(default 1)."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = real_value(kMinimumClumpScale_m),
        .maximum = real_value(kMaximumClumpScale_m)};
    constexpr ParamField kFoliageFields[] = {
        {.name = param_string("tree_db"), .schema = &kTreeDbSchema},
        {.name = param_string("clump_db"), .schema = &kClumpDbSchema},
        {.name = param_string("clump_scale_m"), .schema = &kClumpScaleSchema}};
    constexpr ParamSchema kFoliageSchema{
        .type = ParamType::object,
        .description = param_string("Per-instance and within-crown brightness of the canopy, "
                                    "stamped into canopy_gain from the crown whose top wins each "
                                    "cell."),
        .fields = kFoliageFields,
        .field_count = std::size(kFoliageFields)};
    constexpr ParamField kTemplateFields[] = {
        {.name = param_string("variations"), .schema = &kVariationsSchema},
        {.name = param_string("crown_scale"), .schema = &kCrownScaleSchema},
        {.name = param_string("foliage_variation"), .schema = &kFoliageSchema}};
    constexpr ParamSchema kTemplatesSchema{
        .type = ParamType::object,
        .description = param_string("Vegetation templates: broadleaf, conifer, shrub, hedgerow "
                                    "segment."),
        .fields = kTemplateFields,
        .field_count = std::size(kTemplateFields)};

    constexpr ParamSchema kImportSchema{
        .type = ParamType::string,
        .description = param_string("Directory in the terrain layer format whose listed layers "
                                    "(and instance table, if listed) replace the generated ones; "
                                    "its grid must equal this one.")};
    constexpr ParamSchema kExportSchema{
        .type = ParamType::string,
        .description = param_string("Directory the layers, the instance table and layers.json "
                                    "are written to after prepare.")};

    constexpr ParamField kSurfaceFields[] = {
        {.name = param_string("seed"), .schema = &kSeedSchema},
        {.name = param_string("georeference"), .schema = &kGeoreferenceSchema},
        {.name = param_string("origin_m"), .schema = &kOriginSchema},
        {.name = param_string("extent_m"), .schema = &kExtentSchema},
        {.name = param_string("spacing_m"), .schema = &kSpacingSchema},
        {.name = param_string("preset"), .schema = &kPresetSchema},
        {.name = param_string("terrain"), .schema = &kTerrainSchema},
        {.name = param_string("land_cover"), .schema = &kLandCoverSchema},
        {.name = param_string("soil"), .schema = &kSoilSchema},
        {.name = param_string("templates"), .schema = &kTemplatesSchema},
        {.name = param_string("layers_import"), .schema = &kImportSchema},
        {.name = param_string("layers_export"), .schema = &kExportSchema}};
    constexpr ParamSchema kSurface{
        .type = ParamType::object,
        .description = param_string("Procedural rural terrain on aligned raster layers in local "
                                    "ENU meters: elevation, land cover, canopy, soil moisture and "
                                    "roughness, crop rows, and vegetation instances; generated on "
                                    "the GPU at prepare from a preset and overrides."),
        .fields = kSurfaceFields,
        .field_count = std::size(kSurfaceFields)};
  }  // namespace

  const ParamSchema& surface_schema() noexcept { return kSurface; }
}  // namespace curf::terrain
