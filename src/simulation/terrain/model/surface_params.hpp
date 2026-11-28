// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The resolved parameters of curf.terrain.surface:
 * the preset expanded and every override applied, validated. The generator reads them.
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "layers/layer_catalog.hpp"
#include "layers/layer_set.hpp"
#include "layers/layer_views.hpp"

namespace curf::terrain {
  // The layer rectangle's sides and the cell size the schema accepts, m.
  inline constexpr double kMinimumExtent_m = 1.0;
  inline constexpr double kMaximumExtent_m = 2000.0;
  inline constexpr double kMinimumSpacing_m = 0.25;
  inline constexpr double kMaximumSpacing_m = 1.0;
  // The most cells along one side of the grid; the generator's packed keys rely on it.
  inline constexpr std::int64_t kMaximumCellsPerSide =
      static_cast<std::int64_t>(kMaximumExtent_m / kMinimumSpacing_m);
  static_assert(kMaximumCellsPerSide == 8000);

  // Upper bounds of the vegetation strengths that size integer work (dart buckets, cluster
  // candidates): crowns at most 4 crown radii apart in stands, crowns at most 2.5 times the J17
  // diameter, at most 10^4 isolated trees per km^2 (one per 100 m^2). At both maxima a
  // dart bucket is 2 x 4 x 2.5 x 3.76 m (the largest J17 radius, broadleaf at 30 m) = 75 m
  // wide: about 1410 darts per round and 5200 stem slots per bucket, far inside the 2^24
  // dart-index field.
  inline constexpr double kMaximumStandSpacing = 4.0;
  inline constexpr double kMaximumIsolatedTreesPerKm2 = 1e4;
  inline constexpr double kMinimumCrownScale = 0.5;
  inline constexpr double kMaximumCrownScale = 2.5;
  // Foliage variation: spreads in dB and the clump lattice in m.
  inline constexpr double kMaximumFoliageSpread_db = 10.0;
  inline constexpr double kMinimumClumpScale_m = 0.25;
  inline constexpr double kMaximumClumpScale_m = 10.0;

  enum class TerrainPreset : std::uint8_t { flat_farmland, rolling_mixed, hilly_forest };
  enum class TerrainStyle : std::uint8_t { flat, rolling, hilly };

  /**
   * The height field: S(k) = S0 [1 + (k/k_c)^2]^(-beta/2) with
   * k_c = 2 pi / rolloff_length_m, Gaussian amplitudes, scaled so max - min equals
   * elevation_range_m exactly.
   */
  struct TerrainShape {
    TerrainStyle style;
    double elevation_range_m;
    double roughness;  // beta, the 2-D spectral exponent (beta = 2H + 2)
    double rolloff_length_m;
  };

  struct LandCoverParams {
    std::array<double, kLandClassCount> fractions;  // target area fraction per LandClass, sum 1
    double parcel_size_m;                           // typical field-parcel size
    double road_width_m;
    double forest_clumping;     // 0..1, spatial correlation strength of the stands
    double terrain_preference;  // 0..1, stand preference for valleys, aspect, gentle slopes
    // Trees per km^2 of bare soil, grass and crop: 60 % in copses, 40 % solitary; shrub
    // clumps add 0.5 shrubs per tree.
    double isolated_trees_per_km2;
    // s_pd: two stand trees keep d >= s_pd (R_i + R_j), R = sqrt(ab) of the crown.
    double stand_spacing;
    double height_correlation_m;  // 1/e distance of the stand-tree heights
    bool hedgerows_enabled;
    double hedgerow_gap_fraction;  // 0..1, share of hedgerow length left open
    bool riparian;                 // vegetation along water margins (a 15 m band)
    bool river;                    // a river along the steepest-descent path
  };

  // Ranges are inside the soil prior the sigma0 models accept (layer_catalog.hpp).
  struct SoilParams {
    double moisture_mean;            // m^3/m^3
    double valley_wetness;           // 0..1, how much wetter valleys and water margins are
    double rms_height_m[2];          // [low, high] of the per-class and per-parcel values
    double correlation_length_m[2];  // [low, high]
  };

  /**
   * The canopy_gain layer: per cell of a crown, the winning instance's per-tree factor
   * times a clump factor from per-tree value noise on a clump_scale_m lattice, each a unit-mean
   * lognormal 10^(spread z / 10) / E with z ~ N(0, 1). The values are SDK design values tuned
   * against a real collection.
   */
  struct FoliageVariation {
    double tree_db;        // spread of the per-tree factor, dB
    double clump_db;       // spread of the within-crown clump factor, dB
    double clump_scale_m;  // lattice spacing of the clump noise, m
  };

  struct TemplateParams {
    bool variations;  // false sets every per-instance variation to zero, canopy_gain to 1
    // Multiplies the J17 crown diameter of broadleaf and conifer instances.
    double crown_scale;
    FoliageVariation foliage_variation;
  };

  struct SurfaceParams {
    std::uint64_t seed;
    Georeference georeference;
    LayerGrid grid;  // origin_m, spacing_m and the cell counts of extent_m
    TerrainPreset preset;
    TerrainShape terrain;
    LandCoverParams land_cover;
    SoilParams soil;
    TemplateParams templates;
    std::string layers_import;  // empty: generate every layer
    std::string layers_export;  // empty: no export
  };

  const char* preset_name(TerrainPreset preset) noexcept;
  const char* style_name(TerrainStyle style) noexcept;
}  // namespace curf::terrain
