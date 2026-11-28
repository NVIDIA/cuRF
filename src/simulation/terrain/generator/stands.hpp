// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The forest-stand step of the generator: forest stands as land-cover classes, and
 * the stand interior and edge zone handed to the vegetation stage.
 */
#pragma once

#include <cstdint>
#include <curf/core/status.hpp>

#include "generator/generator.hpp"

namespace curf::terrain {
  /**
   * On the cells still raster::kUnassigned (everything but water), marks exactly
   * round((f_broadleaf + f_conifer) N) cells as forest: the highest scores
   * n + p T, with n a smooth standardized noise field whose scale grows with
   * forest_clumping (parcel_size_m (0.25 + 2.75 clumping), plus 30 % edge detail at a fifth of
   * it), T the terrain preference (valleys, gentle slopes, north-facing aspect) and
   * p = terrain_preference. Exactly round(f_broadleaf N) of them, the lowest values of a second,
   * coarser field, become broadleaf; the rest conifer.
   */
  Status generate_stands(const SurfaceParams& params,
                         LayerSet& layers,
                         const GenerationContext& context) noexcept;

  // stand_kind of LandCoverScratch from the final land_cover.
  Status compute_stand_kind(const LayerSet& layers,
                            const GenerationContext& context,
                            std::uint8_t* stand_kind) noexcept;
}  // namespace curf::terrain
