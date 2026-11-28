// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The water step of the generator: water bodies and the distance to water.
 */
#pragma once

#include <cstdint>
#include <curf/core/status.hpp>

#include "generator/generator.hpp"

namespace curf::terrain {
  // River width (m) and the largest share of the water area the river may take.
  inline constexpr double kRiverWidth_m = 6.0;
  inline constexpr double kRiverShare = 0.4;

  /**
   * On a land_cover holding raster::kUnassigned everywhere, marks exactly round(f_water N)
   * cells as water: with land_cover.river, first a river of kRiverWidth_m along the
   * steepest-descent path from the highest cell (its downstream part, at most kRiverShare of
   * the water area), then the lowest remaining cells (a single flood level, ties broken by the
   * cell index). A generated elevation is flattened to the water level: lake cells to the
   * flood level, river cells to the lowest path elevation within the river half-width; an
   * imported elevation is left as is. `level` is [ny, nx] scratch.
   */
  Status generate_water(const SurfaceParams& params,
                        LayerSet& layers,
                        const GenerationContext& context,
                        std::uint32_t* level) noexcept;

  // water_distance_m of LandCoverScratch from the final land_cover (exact, capped).
  Status compute_water_distance(const LayerSet& layers,
                                const GenerationContext& context,
                                float* water_distance_m) noexcept;
}  // namespace curf::terrain
