// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The elevation step of the generator: the spectral height field.
 */
#pragma once

#include <curf/core/status.hpp>

#include "generator/generator.hpp"

namespace curf::terrain {
  /**
   * Unless the elevation is imported: S(k) = [1 + (k/k_c)^2]^(-beta/2) on 0 < k <= pi/L with
   * Gaussian amplitudes (the DFT of real white noise keyed by seed and cell), zero mode 0, on
   * the periodic layer grid, scaled so max - min = terrain.elevation_range_m exactly and
   * centered on the anchor height: values span [-R/2, R/2].
   */
  Status generate_elevation(const SurfaceParams& params,
                            LayerSet& layers,
                            const GenerationContext& context) noexcept;
}  // namespace curf::terrain
