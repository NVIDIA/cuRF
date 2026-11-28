// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The land-cover rasters the raster stages of the generator hand to the vegetation stage
 * (generate_vegetation in generator/vegetation.hpp). They are derived from the final land_cover
 * layer, generated or imported, so the vegetation follows it either way. The generator owns the
 * buffers; they live until generate_vegetation returns.
 */
#pragma once

#include <cstdint>

namespace curf::terrain {
  // Horizontal distance up to which water_distance_m is exact; farther cells hold this value.
  inline constexpr double kWaterDistanceCap_m = 100.0;
  // Forest cells within this horizontal distance of a non-forest cell are the stand edge zone
  // (design value).
  inline constexpr double kStandEdgeWidth_m = 10.0;

  // Stand kinds of LandCoverScratch::stand_kind.
  inline constexpr std::uint8_t kNoStand = 0;
  inline constexpr std::uint8_t kStandInterior = 1;
  inline constexpr std::uint8_t kStandEdge = 2;

  struct LandCoverScratch {
    // Device [ny, nx]; the field parcel of each bare-soil, grass, crop or shrub cell, a stable
    // id >= 0 (a change between neighbors is a parcel boundary); -1 outside parcels (forest,
    // water, road).
    const std::int32_t* parcel_id = nullptr;
    // Device [ny, nx]; horizontal distance in m between the cell center and the nearest water
    // cell center (0 on water), capped at kWaterDistanceCap_m.
    const float* water_distance_m = nullptr;
    // Device [ny, nx]; kNoStand off forest, kStandInterior, or kStandEdge for forest cells
    // within kStandEdgeWidth_m of a non-forest cell (cell-center distance).
    const std::uint8_t* stand_kind = nullptr;
  };
}  // namespace curf::terrain
