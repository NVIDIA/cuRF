// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// curf.terrain.surface parameters as YAML (docs/reference/simulation/plugins/terrain.md), and the
// frozen test scenes.

#pragma once

#include <array>
#include <charconv>
#include <cstdint>
#include <optional>
#include <string>

namespace terrain_test {

  // Shortest round-trip text of a double, with a decimal point so YAML reads a real.
  inline std::string yaml_real(double value) {
    char buffer[64];
    const std::to_chars_result result = std::to_chars(buffer, buffer + sizeof(buffer), value);
    std::string text(buffer, result.ptr);
    if (text.find_first_of(".eEn") == std::string::npos) {
      text += ".0";
    }
    return text;
  }

  inline std::string yaml_string(const std::string& value) {
    std::string out = "\"";
    for (const char character : value) {
      if (character == '"' || character == '\\') {
        out.push_back('\\');
      }
      out.push_back(character);
    }
    return out + "\"";
  }

  // Fractions in the land-cover class order (bare_soil .. road).
  using ClassFractions = std::array<double, 8>;

  struct TerrainScene {
    std::uint64_t seed = 1;
    double latitude_deg = 47.25;
    double longitude_deg = -122.5;
    double height_m = 12.5;
    std::string crs = "EPSG:4326";
    std::array<double, 2> origin_m{-300.0, 200.0};
    std::array<double, 2> extent_m{256.0, 192.0};
    double spacing_m = 0.5;
    std::string preset = "rolling_mixed";
    // terrain
    std::optional<std::string> style;
    std::optional<double> elevation_range_m;
    std::optional<double> roughness;         // beta
    std::optional<double> rolloff_length_m;  // L_c
    // land_cover
    std::optional<ClassFractions> fractions;
    std::optional<double> parcel_size_m;
    std::optional<double> road_width_m;
    std::optional<double> forest_clumping;
    std::optional<double> terrain_preference;
    std::optional<double> isolated_trees_per_km2;
    std::optional<double> stand_spacing;         // Poisson-disk factor
    std::optional<double> height_correlation_m;  // 1/e distance of stand heights
    std::optional<bool> hedgerows_enabled;
    std::optional<double> hedgerow_gap_fraction;
    std::optional<bool> riparian;
    std::optional<bool> river;
    // soil
    std::optional<double> moisture_mean;
    std::optional<double> valley_wetness;
    std::optional<std::array<double, 2>> rms_height_m;
    std::optional<std::array<double, 2>> correlation_length_m;
    // templates
    std::optional<bool> variations;       // false sets every per-instance variation to 0
    std::optional<double> crown_scale;    // factor on the broadleaf and conifer J17 crown
    std::optional<double> tree_db;        // foliage_variation.tree_db
    std::optional<double> clump_db;       // foliage_variation.clump_db
    std::optional<double> clump_scale_m;  // foliage_variation.clump_scale_m
    // layers
    std::optional<std::string> layers_import;
    std::optional<std::string> layers_export;
  };

  inline std::string scene_yaml(const TerrainScene& scene) {
    std::string yaml;
    yaml += "seed: " + std::to_string(scene.seed) + "\n";
    yaml += "georeference: {latitude_deg: " + yaml_real(scene.latitude_deg) +
            ", longitude_deg: " + yaml_real(scene.longitude_deg) +
            ", height_m: " + yaml_real(scene.height_m) + ", crs: " + yaml_string(scene.crs) + "}\n";
    yaml +=
        "origin_m: [" + yaml_real(scene.origin_m[0]) + ", " + yaml_real(scene.origin_m[1]) + "]\n";
    yaml +=
        "extent_m: [" + yaml_real(scene.extent_m[0]) + ", " + yaml_real(scene.extent_m[1]) + "]\n";
    yaml += "spacing_m: " + yaml_real(scene.spacing_m) + "\n";
    yaml += "preset: " + scene.preset + "\n";

    std::string terrain;
    const auto add = [](std::string& block, const std::string& entry) {
      block += (block.empty() ? "" : ", ") + entry;
    };
    if (scene.style) add(terrain, "style: " + *scene.style);
    if (scene.elevation_range_m)
      add(terrain, "elevation_range_m: " + yaml_real(*scene.elevation_range_m));
    if (scene.roughness) add(terrain, "roughness: " + yaml_real(*scene.roughness));
    if (scene.rolloff_length_m)
      add(terrain, "rolloff_length_m: " + yaml_real(*scene.rolloff_length_m));
    if (!terrain.empty()) {
      yaml += "terrain: {" + terrain + "}\n";
    }

    std::string land;
    if (scene.fractions) {
      std::string fractions;
      constexpr std::array<const char*, 8> keys{"bare_soil",
                                                "grass",
                                                "crop",
                                                "shrub",
                                                "forest_broadleaf",
                                                "forest_conifer",
                                                "water",
                                                "road"};
      for (std::size_t c = 0; c < keys.size(); ++c) {
        add(fractions, std::string(keys[c]) + ": " + yaml_real((*scene.fractions)[c]));
      }
      add(land, "fractions: {" + fractions + "}");
    }
    if (scene.parcel_size_m) add(land, "parcel_size_m: " + yaml_real(*scene.parcel_size_m));
    if (scene.road_width_m) add(land, "road_width_m: " + yaml_real(*scene.road_width_m));
    if (scene.forest_clumping) add(land, "forest_clumping: " + yaml_real(*scene.forest_clumping));
    if (scene.terrain_preference)
      add(land, "terrain_preference: " + yaml_real(*scene.terrain_preference));
    if (scene.isolated_trees_per_km2) {
      add(land, "isolated_trees_per_km2: " + yaml_real(*scene.isolated_trees_per_km2));
    }
    if (scene.stand_spacing) add(land, "stand_spacing: " + yaml_real(*scene.stand_spacing));
    if (scene.height_correlation_m) {
      add(land, "height_correlation_m: " + yaml_real(*scene.height_correlation_m));
    }
    if (scene.hedgerows_enabled || scene.hedgerow_gap_fraction) {
      std::string hedgerows;
      if (scene.hedgerows_enabled)
        add(hedgerows, std::string("enabled: ") + (*scene.hedgerows_enabled ? "true" : "false"));
      if (scene.hedgerow_gap_fraction)
        add(hedgerows, "gap_fraction: " + yaml_real(*scene.hedgerow_gap_fraction));
      add(land, "hedgerows: {" + hedgerows + "}");
    }
    if (scene.riparian) add(land, std::string("riparian: ") + (*scene.riparian ? "true" : "false"));
    if (scene.river) add(land, std::string("river: ") + (*scene.river ? "true" : "false"));
    if (!land.empty()) {
      yaml += "land_cover: {" + land + "}\n";
    }

    std::string soil;
    if (scene.moisture_mean) add(soil, "moisture_mean: " + yaml_real(*scene.moisture_mean));
    if (scene.valley_wetness) add(soil, "valley_wetness: " + yaml_real(*scene.valley_wetness));
    if (scene.rms_height_m) {
      add(soil,
          "rms_height_m: [" + yaml_real((*scene.rms_height_m)[0]) + ", " +
              yaml_real((*scene.rms_height_m)[1]) + "]");
    }
    if (scene.correlation_length_m) {
      add(soil,
          "correlation_length_m: [" + yaml_real((*scene.correlation_length_m)[0]) + ", " +
              yaml_real((*scene.correlation_length_m)[1]) + "]");
    }
    if (!soil.empty()) {
      yaml += "soil: {" + soil + "}\n";
    }
    std::string templates;
    if (scene.variations)
      add(templates, std::string("variations: ") + (*scene.variations ? "true" : "false"));
    if (scene.crown_scale) add(templates, "crown_scale: " + yaml_real(*scene.crown_scale));
    std::string foliage;
    if (scene.tree_db) add(foliage, "tree_db: " + yaml_real(*scene.tree_db));
    if (scene.clump_db) add(foliage, "clump_db: " + yaml_real(*scene.clump_db));
    if (scene.clump_scale_m) add(foliage, "clump_scale_m: " + yaml_real(*scene.clump_scale_m));
    if (!foliage.empty()) add(templates, "foliage_variation: {" + foliage + "}");
    if (!templates.empty()) {
      yaml += "templates: {" + templates + "}\n";
    }
    if (scene.layers_import) {
      yaml += "layers_import: " + yaml_string(*scene.layers_import) + "\n";
    }
    if (scene.layers_export) {
      yaml += "layers_export: " + yaml_string(*scene.layers_export) + "\n";
    }
    return yaml;
  }

  // ---- The frozen scenes ----

  // Every class present; 512 x 384 cells at 0.5 m (non-square, so an axis swap shows).
  inline TerrainScene contract_scene(std::uint64_t seed = 11) {
    TerrainScene scene;
    scene.seed = seed;
    scene.origin_m = {-300.0, 200.0};
    scene.extent_m = {256.0, 192.0};
    scene.spacing_m = 0.5;
    scene.style = "rolling";
    scene.elevation_range_m = 30.0;
    scene.fractions = ClassFractions{0.10, 0.25, 0.25, 0.05, 0.15, 0.05, 0.05, 0.10};
    scene.parcel_size_m = 40.0;
    scene.isolated_trees_per_km2 = 400.0;
    scene.hedgerows_enabled = true;
    scene.riparian = true;
    return scene;
  }

  // The generator statistics scene: 1024 x 1024 cells at 1 m, about 420 parcels.
  inline TerrainScene statistics_scene(std::uint64_t seed) {
    TerrainScene scene;
    scene.seed = seed;
    scene.origin_m = {-512.0, -512.0};
    scene.extent_m = {1024.0, 1024.0};
    scene.spacing_m = 1.0;
    scene.style = "rolling";
    scene.elevation_range_m = 30.0;
    scene.fractions = ClassFractions{0.10, 0.25, 0.25, 0.05, 0.15, 0.10, 0.05, 0.05};
    scene.parcel_size_m = 50.0;
    scene.road_width_m = 5.0;
    scene.forest_clumping = 0.7;
    scene.terrain_preference = 0.5;
    scene.isolated_trees_per_km2 = 200.0;
    scene.stand_spacing = 0.8;
    scene.height_correlation_m = 40.0;
    scene.hedgerows_enabled = true;
    scene.hedgerow_gap_fraction = 0.2;
    scene.riparian = true;
    scene.moisture_mean = 0.2;
    scene.valley_wetness = 0.5;
    scene.rms_height_m = std::array<double, 2>{0.005, 0.02};
    scene.correlation_length_m = std::array<double, 2>{0.02, 0.08};
    return scene;
  }

  // The crown-variation scene: open land with stands and isolated trees, 1024^2 cells at 0.5 m.
  inline TerrainScene crown_scene(std::uint64_t seed, bool variations) {
    TerrainScene scene;
    scene.seed = seed;
    scene.origin_m = {-256.0, -256.0};
    scene.extent_m = {512.0, 512.0};
    scene.spacing_m = 0.5;
    scene.style = "rolling";
    scene.elevation_range_m = 20.0;
    scene.fractions = ClassFractions{0.10, 0.60, 0.10, 0.0, 0.10, 0.10, 0.0, 0.0};
    scene.parcel_size_m = 50.0;
    scene.isolated_trees_per_km2 = 400.0;
    scene.stand_spacing = 0.8;
    scene.hedgerows_enabled = false;
    scene.riparian = false;
    scene.variations = variations;
    return scene;
  }

  // The elevation scenes of the E checks: the 2 km scene at L = 1 m, one terrain style with no
  // beta, L_c or R override (so the style preset's own values are what is checked), no water
  // (the water fill may flatten the elevation) and no river.
  inline TerrainScene style_scene(const char* scene_preset, const char* style, std::uint64_t seed) {
    TerrainScene scene;
    scene.seed = seed;
    scene.origin_m = {-1000.0, -1000.0};
    scene.extent_m = {2000.0, 2000.0};
    scene.spacing_m = 1.0;
    scene.preset = scene_preset;
    scene.style = style;
    scene.fractions = ClassFractions{0.10, 0.30, 0.30, 0.05, 0.10, 0.10, 0.0, 0.05};
    scene.river = false;
    return scene;
  }

  // The valley-wetness pair: 512 x 512 cells at 1 m, no water.
  inline TerrainScene wetness_scene(std::uint64_t seed, double valley_wetness) {
    TerrainScene scene;
    scene.seed = seed;
    scene.origin_m = {-256.0, -256.0};
    scene.extent_m = {512.0, 512.0};
    scene.spacing_m = 1.0;
    scene.style = "rolling";
    scene.elevation_range_m = 30.0;
    scene.fractions = ClassFractions{0.15, 0.35, 0.30, 0.05, 0.10, 0.0, 0.0, 0.05};
    scene.river = false;
    scene.moisture_mean = 0.2;
    scene.valley_wetness = valley_wetness;
    return scene;
  }

}  // namespace terrain_test
