// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The terrain layer catalog: layer names, storage types
 * and units, the configuration keys of the land-cover classes (whose ids are in
 * physics/terrain_ids.hpp), placement processes, the vegetation instance row and the soil prior
 * the sigma0 models accept. Ids are stable; new entries append.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "physics/terrain_ids.hpp"

namespace curf::terrain {
  enum class LayerId : std::uint8_t {
    elevation,                // f32, m above the anchor; bilinear
    land_cover,               // u8 LandClass; nearest cell
    canopy_top,               // f32, m above ground, 0 where no canopy
    canopy_base,              // f32, m above ground
    canopy_density,           // f32, 0..1, fraction of the cell under crown; bilinear
    canopy_template,          // u8 VegetationTemplate, kNoTemplate where none; nearest cell
    soil_moisture,            // f32, volumetric m^3/m^3; bilinear
    soil_rms_height,          // f32, m; bilinear
    soil_correlation_length,  // f32, m; bilinear
    row_direction,            // f32, rad from +x toward +y, NaN where no rows; nearest cell
    canopy_gain,              // f32, unit-mean canopy brightness factor, 1 where none; nearest cell
  };
  inline constexpr int kLayerCount = 11;

  enum class LayerDType : std::uint8_t { f32, u8 };

  struct LayerInfo {
    LayerId id;
    const char* name;  // manifest name; the exported file is <name>.bin
    LayerDType dtype;
    const char* units;  // manifest units
  };

  // In LayerId order.
  inline constexpr std::array<LayerInfo, kLayerCount> kLayerInfos{{
      {LayerId::elevation, "elevation", LayerDType::f32, "m"},
      {LayerId::land_cover, "land_cover", LayerDType::u8, "class"},
      {LayerId::canopy_top, "canopy_top", LayerDType::f32, "m"},
      {LayerId::canopy_base, "canopy_base", LayerDType::f32, "m"},
      {LayerId::canopy_density, "canopy_density", LayerDType::f32, "1"},
      {LayerId::canopy_template, "canopy_template", LayerDType::u8, "template"},
      {LayerId::soil_moisture, "soil_moisture", LayerDType::f32, "m3/m3"},
      {LayerId::soil_rms_height, "soil_rms_height", LayerDType::f32, "m"},
      {LayerId::soil_correlation_length, "soil_correlation_length", LayerDType::f32, "m"},
      {LayerId::row_direction, "row_direction", LayerDType::f32, "rad"},
      {LayerId::canopy_gain, "canopy_gain", LayerDType::f32, "1"},
  }};

  constexpr const LayerInfo& layer_info(LayerId id) noexcept {
    return kLayerInfos[static_cast<std::size_t>(id)];
  }

  // One bit per LayerId, for sets of layers such as the imported ones.
  constexpr std::uint32_t layer_bit(LayerId id) noexcept { return 1u << static_cast<unsigned>(id); }
  inline constexpr std::uint32_t kAllLayers = (1u << kLayerCount) - 1u;

  constexpr std::size_t dtype_bytes(LayerDType dtype) noexcept {
    return dtype == LayerDType::f32 ? 4 : 1;
  }

  constexpr const char* dtype_name(LayerDType dtype) noexcept {
    return dtype == LayerDType::f32 ? "f32" : "u8";
  }

  // Configuration keys of the classes (physics/terrain_ids.hpp), in LandClass order.
  inline constexpr std::array<const char*, kLandClassCount> kLandClassKeys{"bare_soil",
                                                                           "grass",
                                                                           "crop",
                                                                           "shrub",
                                                                           "forest_broadleaf",
                                                                           "forest_conifer",
                                                                           "water",
                                                                           "road"};

  // The placement process that created an instance.
  enum PlacementProcess : std::uint8_t {
    kStandProcess = 0,
    kStandEdgeProcess = 1,
    kHedgerowProcess = 2,
    kIsolatedProcess = 3,
    kRiparianProcess = 4,
  };
  inline constexpr int kPlacementProcessCount = 5;

  /**
   * One tree, shrub or hedgerow segment, in the scene frame. The crown is an ellipse of
   * semi-axes crown_semi_major_m (along crown_rotation_rad, from +x toward +y) and
   * crown_semi_minor_m <= crown_semi_major_m; it spans crown_base_m to height_m above the ground at
   * the stem. The stem leans by lean_angle_rad from vertical toward lean_azimuth_rad (from +x
   * toward +y). trunk_diameter_m is 0 for templates without a trunk carrier (shrub, hedgerow).
   */
  struct VegetationInstance {
    std::uint64_t instance_id;  // stable and unique within a layer set
    double x_m;
    double y_m;
    float ground_elevation_m;  // m above the anchor at (x_m, y_m)
    float height_m;
    float crown_semi_major_m;
    float crown_semi_minor_m;
    float crown_rotation_rad;
    float crown_base_m;
    float lean_azimuth_rad;
    float lean_angle_rad;
    float trunk_diameter_m;
    std::uint8_t template_id;  // VegetationTemplate
    std::uint8_t process_id;   // PlacementProcess
  };

  // The soil prior: the soil states the sigma0 models are valid for (values
  // outside are refused, never clamped). Layer values (f32) are checked against these bounds
  // rounded to f32.
  inline constexpr double kSoilMoistureMin = 0.09;  // m^3/m^3
  inline constexpr double kSoilMoistureMax = 0.31;
  inline constexpr double kSoilRmsHeightMin_m = 0.0025;
  inline constexpr double kSoilRmsHeightMax_m = 0.029;
  inline constexpr double kSoilCorrelationLengthMin_m = 0.013;
  inline constexpr double kSoilCorrelationLengthMax_m = 0.097;
}  // namespace curf::terrain
