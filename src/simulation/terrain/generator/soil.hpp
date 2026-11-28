// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The soil step of the generator: soil moisture and roughness.
 */
#pragma once

#include <curf/core/status.hpp>

#include "generator/generator.hpp"
#include "generator/land_cover_scratch.hpp"

namespace curf::terrain {
  // Road cells hold the road surface state of the sigma0 tables (kRoadStateMoisture,
  // kRoadStateRms_m), exempt from the soil prior. O92 does not use the correlation
  // length; the road's is the prior center.
  inline constexpr double kRoadCorrelationLength_m = 0.055;

  /**
   * Each soil layer that is not imported. On soil classes (0-5):
   * - moisture = moisture_mean + 0.02 n + valley_wetness (0.05 v + 0.06 w), with
   *   w = exp(-d_water / 20 m) - exp(-kWaterDistanceCap_m / 20 m), n a smooth standardized
   *   field (40 m), v = -(h - median)/scale clamped to [-2, 2]
   *   (median and interquartile scale of the soil cells' elevation, so v >= 0 on the lower half
   *   and <= 0 on the upper half), clamped to the soil prior;
   * - rms height and correlation length lo (hi/lo)^t inside the schema ranges (themselves inside
   *   the prior), t a per-class position with a seeded per-parcel offset (fields) or a smooth
   *   variation (forest).
   * Roads take the road state; water the wet end of the moisture prior and the low ends of the
   * roughness ranges (water has no soil, but the layers stay inside the prior and importable).
   */
  Status generate_soil(const SurfaceParams& params,
                       LayerSet& layers,
                       const LandCoverScratch& scratch,
                       const GenerationContext& context) noexcept;
}  // namespace curf::terrain
