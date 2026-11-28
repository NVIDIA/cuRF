// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The entry point the surface model calls at prepare to generate the terrain layers
 * on the GPU.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/core/status.hpp>

#include "layers/layer_set.hpp"
#include "model/surface_params.hpp"

namespace curf::terrain {
  /**
   * Resources of one generation, owned by the caller. The stream lives only for the prepare,
   * so scratch memory is stream-ordered on it (cudaMallocAsync / cudaFreeAsync), never from the
   * run's pool, which would keep a handle to the stream after it is destroyed.
   */
  struct GenerationContext {
    cudaStream_t stream;  // private to the prepare; every generation step enqueues here
    std::int32_t device;  // current while generate_layers runs
  };

  /**
   * Fills every layer of `layers` that is not imported (LayerSet::layer_imported) and, unless
   * LayerSet::instances_imported, the instance table (LayerSet::resize_instances), from
   * `params` and deterministically from params.seed: the same seed gives bit-identical layers on
   * any stream, pool or device state of the same GPU architecture with the same cuFFT version
   * (the spectral fields go through cuFFT, whose kernels may round differently on another
   * architecture or release). Generated layers follow the imported ones (rows only on crop,
   * instances off water and road). Rules every generated layer keeps:
   * - land_cover holds LandClass ids; canopy_template VegetationTemplate ids or kNoTemplate;
   * - canopy_top and canopy_base are heights above the cell's ground; they and
   *   canopy_density are 0 where canopy_template is kNoTemplate;
   * - the soil layers lie inside the soil prior (layer_catalog.hpp);
   * - row_direction is in [0, pi) on crop cells and NaN elsewhere;
   * - canopy_gain is finite and > 0; for generated canopy layers it is 1 where
   *   canopy_template is kNoTemplate (an imported template or gain need not follow this).
   * `layers` is allocated for params.grid. The work is enqueued on context.stream; the caller
   * synchronizes before reading.
   */
  Status generate_layers(const SurfaceParams& params,
                         LayerSet& layers,
                         const GenerationContext& context) noexcept;
}  // namespace curf::terrain
