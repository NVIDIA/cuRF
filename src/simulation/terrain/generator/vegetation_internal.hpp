// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The two steps generate_vegetation runs, shared by the vegetation placement and
 * stamping sources. Their scratch and launch shapes are the generator's
 * (generator/device_buffer.hpp).
 */
#pragma once

#include <curf/core/status.hpp>

#include "generator/generator.hpp"
#include "generator/land_cover_scratch.hpp"
#include "layers/layer_set.hpp"
#include "model/surface_params.hpp"

namespace curf::terrain::vegetation {
  // Fills the instance table.
  Status place_instances(const SurfaceParams& params,
                         LayerSet& layers,
                         const LandCoverScratch& scratch,
                         const GenerationContext& context) noexcept;

  // Stamps the instance table into the canopy layers that are not imported (step 7).
  Status stamp_canopy(const SurfaceParams& params,
                      LayerSet& layers,
                      const GenerationContext& context) noexcept;
}  // namespace curf::terrain::vegetation
