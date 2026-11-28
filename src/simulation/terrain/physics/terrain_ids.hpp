// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The land-cover class and vegetation template ids: the values
 * of the land_cover and canopy_template layers and of the instance table's template column. This
 * is their one definition, shared by the layers, the generator, the sigma0 tables, the
 * clutter mechanism and the placement. Ids are stable; new entries append.
 */
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define CURF_TERRAIN_HOST_DEVICE __host__ __device__
#else
#define CURF_TERRAIN_HOST_DEVICE
#endif

namespace curf::terrain {
  // Land-cover classes.
  enum class LandClass : std::uint8_t {
    bare_soil = 0,
    grass,
    crop,
    shrub,
    broadleaf_forest,
    conifer_forest,
    water,
    road
  };
  inline constexpr int kLandClassCount = 8;

  // Vegetation templates.
  enum class VegetationTemplate : std::uint8_t { broadleaf = 0, conifer, shrub, hedgerow };
  inline constexpr int kTemplateCount = 4;

  // The canopy_template value of a cell without canopy.
  inline constexpr std::uint8_t kNoTemplate = 255;

  // The layer value of a class or template.
  CURF_TERRAIN_HOST_DEVICE constexpr std::uint8_t id_of(LandClass land_class) {
    return static_cast<std::uint8_t>(land_class);
  }

  CURF_TERRAIN_HOST_DEVICE constexpr std::uint8_t id_of(VegetationTemplate crown) {
    return static_cast<std::uint8_t>(crown);
  }

  // A forest class: broadleaf or conifer.
  CURF_TERRAIN_HOST_DEVICE constexpr bool is_forest(LandClass land_class) {
    return land_class == LandClass::broadleaf_forest || land_class == LandClass::conifer_forest;
  }
}  // namespace curf::terrain
