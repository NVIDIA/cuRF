// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Presets and the resolution of curf.terrain.surface parameters. The
 * land-cover and soil values of each preset are design choices inside the soil prior of the
 * sigma0 models.
 */
#include "model/surface_params.hpp"

#include <cmath>
#include <cstdio>
#include <curf/core/diagnostics.hpp>
#include <curf/simulator/config/params.hpp>
#include <string>
#include <string_view>

namespace curf::terrain {
  namespace {
    struct StyleShape {
      const char* name;
      double roughness;
      double rolloff_length_m;
      double elevation_range_m;
      // The range of R that keeps the median landform class allowed at this beta and L_c.
      double class_range_low_m;
      double class_range_high_m;
    };

    // In TerrainStyle order.
    constexpr StyleShape kStyleShapes[] = {
        {"flat", 4.0, 1000.0, 10.0, 0.5, 19.0},
        {"rolling", 5.0, 1000.0, 45.0, 19.5, 63.5},
        {"hilly", 4.5, 500.0, 100.0, 43.0, 187.0},
    };

    struct PresetValues {
      const char* name;
      TerrainStyle style;
      LandCoverParams land_cover;
    };

    // In TerrainPreset order. Fractions in LandClass order: bare soil, grass, crop, shrub,
    // broadleaf forest, conifer forest, water, road.
    constexpr PresetValues kPresets[] = {
        {"flat_farmland",
         TerrainStyle::flat,
         {.fractions = {0.15, 0.20, 0.50, 0.03, 0.05, 0.02, 0.02, 0.03},
          .parcel_size_m = 200.0,
          .road_width_m = 5.0,
          .forest_clumping = 0.6,
          .terrain_preference = 0.3,
          .isolated_trees_per_km2 = 20.0,
          .stand_spacing = 0.8,
          .height_correlation_m = 40.0,
          .hedgerows_enabled = true,
          .hedgerow_gap_fraction = 0.15,
          .riparian = true,
          .river = false}},
        {"rolling_mixed",
         TerrainStyle::rolling,
         {.fractions = {0.10, 0.25, 0.30, 0.05, 0.15, 0.05, 0.05, 0.05},
          .parcel_size_m = 150.0,
          .road_width_m = 5.0,
          .forest_clumping = 0.7,
          .terrain_preference = 0.5,
          .isolated_trees_per_km2 = 40.0,
          .stand_spacing = 0.8,
          .height_correlation_m = 40.0,
          .hedgerows_enabled = true,
          .hedgerow_gap_fraction = 0.2,
          .riparian = true,
          .river = true}},
        {"hilly_forest",
         TerrainStyle::hilly,
         {.fractions = {0.05, 0.20, 0.10, 0.10, 0.30, 0.20, 0.02, 0.03},
          .parcel_size_m = 120.0,
          .road_width_m = 5.0,
          .forest_clumping = 0.8,
          .terrain_preference = 0.7,
          .isolated_trees_per_km2 = 60.0,
          .stand_spacing = 0.8,
          .height_correlation_m = 40.0,
          .hedgerows_enabled = true,
          .hedgerow_gap_fraction = 0.3,
          .riparian = true,
          .river = true}},
    };

    constexpr SoilParams kDefaultSoil{0.2, 0.5, {0.005, 0.02}, {0.02, 0.08}};
    // J17 crowns as fitted; foliage spreads 3.5 dB per tree, 2 dB per 1 m clump.
    constexpr TemplateParams kDefaultTemplates{
        .variations = true,
        .crown_scale = 1.0,
        .foliage_variation = {.tree_db = 3.5, .clump_db = 2.0, .clump_scale_m = 1.0}};
    constexpr double kFractionSumTolerance = 1e-6;

    TerrainShape style_shape(TerrainStyle style) {
      const StyleShape& shape = kStyleShapes[static_cast<int>(style)];
      return {style, shape.elevation_range_m, shape.roughness, shape.rolloff_length_m};
    }

    // A nested object, or null when absent.
    const Params* object_at(const Params& parent, std::string_view key) {
      const Params* value = find(parent, key);
      if (value != nullptr)
        require(value->kind == ParamKind::object, "terrain section must be an object");
      return value;
    }

    void read_number(const Params& object, std::string_view key, double& out) {
      if (const Params* value = find(object, key)) out = number(*value);
    }

    void read_bool(const Params& object, std::string_view key, bool& out) {
      out = boolean(object, key, out);
    }

    void read_pair(const Params& object,
                   std::string_view key,
                   double (&out)[2],
                   const char* message) {
      const Params* value = find(object, key);
      if (value == nullptr) return;
      require(value->kind == ParamKind::list && value->value.list.size == 2, message);
      out[0] = number(value->value.list.data[0]);
      out[1] = number(value->value.list.data[1]);
    }

    std::string read_text(const Params& object, std::string_view key) {
      const Params* value = find(object, key);
      if (value == nullptr) return {};
      const ParamString text_value = text(*value);
      return {text_value.data, text_value.size};
    }

    template <class Enum, std::size_t N, class Table>
    Enum named(const Params& value, const Table (&table)[N], const char* message) {
      const ParamString name = text(value);
      for (std::size_t i = 0; i < N; ++i)
        if (equal(name, table[i].name)) return static_cast<Enum>(i);
      throw ParamError{message};
    }

    bool within(double value, double low, double high) { return value >= low && value <= high; }

    // Cells along one side; the extent must be a whole number of cells.
    std::int32_t cell_count(double extent_m, double spacing_m, const char* message) {
      const double cells = std::round(extent_m / spacing_m);
      require(std::abs(cells * spacing_m - extent_m) <= 1e-9 * extent_m, message);
      return static_cast<std::int32_t>(cells);
    }

    void read_georeference(const Params& params, Georeference& georeference) {
      const Params* object = object_at(params, "georeference");
      if (object == nullptr) return;
      read_number(*object, "latitude_deg", georeference.latitude_deg);
      read_number(*object, "longitude_deg", georeference.longitude_deg);
      read_number(*object, "height_m", georeference.height_m);
      if (find(*object, "crs") != nullptr) georeference.crs = read_text(*object, "crs");
      require(within(georeference.latitude_deg, -90.0, 90.0),
              "terrain georeference.latitude_deg must be in [-90, 90]");
      require(within(georeference.longitude_deg, -180.0, 180.0),
              "terrain georeference.longitude_deg must be in [-180, 180]");
      require(!georeference.crs.empty(), "terrain georeference.crs must not be empty");
    }

    void read_terrain(const Params& params, TerrainShape& terrain) {
      const Params* object = object_at(params, "terrain");
      if (object == nullptr) return;
      if (const Params* style = find(*object, "style"))
        terrain = style_shape(
            named<TerrainStyle>(*style,
                                kStyleShapes,
                                "terrain terrain.style must be flat, rolling or hilly"));
      read_number(*object, "elevation_range_m", terrain.elevation_range_m);
      read_number(*object, "roughness", terrain.roughness);
      read_number(*object, "rolloff_length_m", terrain.rolloff_length_m);
    }

    void read_land_cover(const Params& params, LandCoverParams& land_cover) {
      const Params* object = object_at(params, "land_cover");
      if (object == nullptr) return;
      if (const Params* fractions = object_at(*object, "fractions"))
        for (int c = 0; c < kLandClassCount; ++c) {
          const Params* value = find(*fractions, kLandClassKeys[c]);
          require(value != nullptr,
                  "terrain land_cover.fractions must give every class: bare_soil, grass, crop, "
                  "shrub, forest_broadleaf, forest_conifer, water, road");
          land_cover.fractions[c] = number(*value);
        }
      read_number(*object, "parcel_size_m", land_cover.parcel_size_m);
      read_number(*object, "road_width_m", land_cover.road_width_m);
      read_number(*object, "forest_clumping", land_cover.forest_clumping);
      read_number(*object, "terrain_preference", land_cover.terrain_preference);
      read_number(*object, "isolated_trees_per_km2", land_cover.isolated_trees_per_km2);
      read_number(*object, "stand_spacing", land_cover.stand_spacing);
      read_number(*object, "height_correlation_m", land_cover.height_correlation_m);
      if (const Params* hedgerows = object_at(*object, "hedgerows")) {
        read_bool(*hedgerows, "enabled", land_cover.hedgerows_enabled);
        read_number(*hedgerows, "gap_fraction", land_cover.hedgerow_gap_fraction);
      }
      read_bool(*object, "riparian", land_cover.riparian);
      read_bool(*object, "river", land_cover.river);
    }

    void read_soil(const Params& params, SoilParams& soil) {
      const Params* object = object_at(params, "soil");
      if (object == nullptr) return;
      read_number(*object, "moisture_mean", soil.moisture_mean);
      read_number(*object, "valley_wetness", soil.valley_wetness);
      read_pair(*object,
                "rms_height_m",
                soil.rms_height_m,
                "terrain soil.rms_height_m must be [low, high]");
      read_pair(*object,
                "correlation_length_m",
                soil.correlation_length_m,
                "terrain soil.correlation_length_m must be [low, high]");
    }

    void check_terrain(const TerrainShape& terrain) {
      require(terrain.elevation_range_m > 0.0 && terrain.elevation_range_m <= 2000.0,
              "terrain terrain.elevation_range_m must be in (0, 2000] m");
      require(within(terrain.roughness, 2.0, 8.0),
              "terrain terrain.roughness (spectral exponent beta) must be in [2, 8]");
      require(terrain.rolloff_length_m > 0.0, "terrain terrain.rolloff_length_m must be > 0 m");
    }

    void check_land_cover(const LandCoverParams& land_cover) {
      double sum = 0.0;
      for (const double fraction : land_cover.fractions) {
        require(within(fraction, 0.0, 1.0), "terrain land_cover.fractions must each be in [0, 1]");
        sum += fraction;
      }
      require(std::abs(sum - 1.0) <= kFractionSumTolerance,
              "terrain land_cover.fractions must sum to 1 within 1e-6");
      require(land_cover.parcel_size_m > 0.0, "terrain land_cover.parcel_size_m must be > 0 m");
      require(land_cover.road_width_m > 0.0, "terrain land_cover.road_width_m must be > 0 m");
      require(within(land_cover.forest_clumping, 0.0, 1.0),
              "terrain land_cover.forest_clumping must be in [0, 1]");
      require(within(land_cover.terrain_preference, 0.0, 1.0),
              "terrain land_cover.terrain_preference must be in [0, 1]");
      require(within(land_cover.isolated_trees_per_km2, 0.0, kMaximumIsolatedTreesPerKm2),
              "terrain land_cover.isolated_trees_per_km2 must be in [0, 10000] trees per km^2 "
              "of bare soil, grass and crop");
      require(land_cover.stand_spacing > 0.0 && land_cover.stand_spacing <= kMaximumStandSpacing,
              "terrain land_cover.stand_spacing must be in (0, 4]: the least stem distance of "
              "two stand trees in units of the sum of their crown radii");
      require(land_cover.height_correlation_m > 0.0,
              "terrain land_cover.height_correlation_m must be > 0 m");
      require(within(land_cover.hedgerow_gap_fraction, 0.0, 1.0),
              "terrain land_cover.hedgerows.gap_fraction must be in [0, 1]");
    }

    // Values outside the soil prior of the sigma0 models are refused, never clamped.
    void check_soil(const SoilParams& soil) {
      require(within(soil.moisture_mean, kSoilMoistureMin, kSoilMoistureMax),
              "terrain soil.moisture_mean must be in [0.09, 0.31] m^3/m^3, the soil moisture "
              "range the sigma0 models are valid for");
      require(within(soil.valley_wetness, 0.0, 1.0),
              "terrain soil.valley_wetness must be in [0, 1]");
      require(within(soil.rms_height_m[0], kSoilRmsHeightMin_m, kSoilRmsHeightMax_m) &&
                  within(soil.rms_height_m[1], kSoilRmsHeightMin_m, kSoilRmsHeightMax_m) &&
                  soil.rms_height_m[0] <= soil.rms_height_m[1],
              "terrain soil.rms_height_m must be [low, high] with 0.0025 <= low <= high <= 0.029 "
              "m, the soil roughness range the sigma0 models are valid for");
      require(within(soil.correlation_length_m[0],
                     kSoilCorrelationLengthMin_m,
                     kSoilCorrelationLengthMax_m) &&
                  within(soil.correlation_length_m[1],
                         kSoilCorrelationLengthMin_m,
                         kSoilCorrelationLengthMax_m) &&
                  soil.correlation_length_m[0] <= soil.correlation_length_m[1],
              "terrain soil.correlation_length_m must be [low, high] with 0.013 <= low <= high "
              "<= 0.097 m, the soil correlation range the sigma0 models are valid for");
    }

    void read_templates(const Params& params, TemplateParams& templates) {
      const Params* object = object_at(params, "templates");
      if (object == nullptr) return;
      read_bool(*object, "variations", templates.variations);
      read_number(*object, "crown_scale", templates.crown_scale);
      if (const Params* foliage = object_at(*object, "foliage_variation")) {
        FoliageVariation& variation = templates.foliage_variation;
        read_number(*foliage, "tree_db", variation.tree_db);
        read_number(*foliage, "clump_db", variation.clump_db);
        read_number(*foliage, "clump_scale_m", variation.clump_scale_m);
      }
    }

    void check_templates(const TemplateParams& templates) {
      require(within(templates.crown_scale, kMinimumCrownScale, kMaximumCrownScale),
              "terrain templates.crown_scale must be in [0.5, 2.5]: the factor on the J17 crown "
              "diameter of broadleaf and conifer instances");
      const FoliageVariation& variation = templates.foliage_variation;
      require(within(variation.tree_db, 0.0, kMaximumFoliageSpread_db),
              "terrain templates.foliage_variation.tree_db must be in [0, 10] dB");
      require(within(variation.clump_db, 0.0, kMaximumFoliageSpread_db),
              "terrain templates.foliage_variation.clump_db must be in [0, 10] dB");
      require(within(variation.clump_scale_m, kMinimumClumpScale_m, kMaximumClumpScale_m),
              "terrain templates.foliage_variation.clump_scale_m must be in [0.25, 10] m");
    }

    void warn_terrain(const TerrainShape& terrain) {
      char text[384];
      if (terrain.roughness < 4.0) {
        std::snprintf(text,
                      sizeof(text),
                      "curf.terrain.surface: terrain.roughness %.6g is below 4; meter-scale "
                      "slopes then grow without bound as spacing_m shrinks, while the soil "
                      "roughness already carries the meter-scale relief",
                      terrain.roughness);
        log(LogLevel::warning, text);
      }
      const StyleShape& shape = kStyleShapes[static_cast<int>(terrain.style)];
      if (!within(terrain.elevation_range_m, shape.class_range_low_m, shape.class_range_high_m)) {
        std::snprintf(text,
                      sizeof(text),
                      "curf.terrain.surface: terrain.elevation_range_m %.6g m is outside "
                      "[%.6g, %.6g] m, where the %s style keeps its landform class (the share "
                      "of gentle, moderate and steep slopes) at the preset roughness and "
                      "roll-off",
                      terrain.elevation_range_m,
                      shape.class_range_low_m,
                      shape.class_range_high_m,
                      shape.name);
        log(LogLevel::warning, text);
      }
    }
  }  // namespace

  const char* preset_name(TerrainPreset preset) noexcept {
    return kPresets[static_cast<int>(preset)].name;
  }

  const char* style_name(TerrainStyle style) noexcept {
    return kStyleShapes[static_cast<int>(style)].name;
  }

  SurfaceParams resolve_surface_params(const Params& params) {
    require(params.kind == ParamKind::object, "terrain parameters must be an object");
    SurfaceParams result{};
    const std::int64_t seed = integer(params, "seed", 1);
    require(seed >= 0, "terrain seed must be an integer >= 0");
    result.seed = static_cast<std::uint64_t>(seed);
    read_georeference(params, result.georeference);

    double origin_m[2] = {-1000.0, -1000.0};
    double extent_m[2] = {2000.0, 2000.0};
    double spacing_m = 0.5;
    read_pair(params, "origin_m", origin_m, "terrain origin_m must be [x, y]");
    read_pair(params, "extent_m", extent_m, "terrain extent_m must be [x, y]");
    read_number(params, "spacing_m", spacing_m);
    require(within(extent_m[0], kMinimumExtent_m, kMaximumExtent_m) &&
                within(extent_m[1], kMinimumExtent_m, kMaximumExtent_m),
            "terrain extent_m must have each side in [1, 2000] m");
    require(within(spacing_m, kMinimumSpacing_m, kMaximumSpacing_m),
            "terrain spacing_m must be in [0.25, 1] m");
    constexpr const char* whole_cells =
        "terrain extent_m must be a whole number of spacing_m cells";
    result.grid = {{origin_m[0], origin_m[1]},
                   spacing_m,
                   cell_count(extent_m[0], spacing_m, whole_cells),
                   cell_count(extent_m[1], spacing_m, whole_cells)};

    result.preset = TerrainPreset::rolling_mixed;
    if (const Params* preset = find(params, "preset"))
      result.preset = named<TerrainPreset>(
          *preset,
          kPresets,
          "terrain preset must be flat_farmland, rolling_mixed or hilly_forest");
    const PresetValues& preset = kPresets[static_cast<int>(result.preset)];
    result.terrain = style_shape(preset.style);
    result.land_cover = preset.land_cover;
    result.soil = kDefaultSoil;
    result.templates = kDefaultTemplates;

    read_terrain(params, result.terrain);
    read_land_cover(params, result.land_cover);
    read_soil(params, result.soil);
    read_templates(params, result.templates);
    result.layers_import = read_text(params, "layers_import");
    result.layers_export = read_text(params, "layers_export");

    check_terrain(result.terrain);
    check_land_cover(result.land_cover);
    check_soil(result.soil);
    check_templates(result.templates);
    warn_terrain(result.terrain);
    return result;
  }
}  // namespace curf::terrain
