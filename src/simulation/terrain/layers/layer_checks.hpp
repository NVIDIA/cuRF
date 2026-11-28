// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Device checks of imported layer values and instance rows. Setup only: each call waits
 * on its stream for the count.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>

#include "layers/layer_catalog.hpp"
#include "layers/layer_views.hpp"

namespace curf::terrain {
  /**
   * Counts the cells of a layer outside its allowed values: elevation finite; land_cover a
   * LandClass; canopy_top and canopy_base finite and >= 0; canopy_density in [0, 1];
   * canopy_template a VegetationTemplate or kNoTemplate; the soil layers inside the soil prior
   * (bounds rounded to f32), except on road cells of `land_cover`, which carry the fixed road
   * state and need only be finite and >= 0; row_direction finite or NaN; canopy_gain
   * finite and > 0. `land_cover` is
   * read only for the soil layers and may be null for the others.
   */
  Status count_invalid_cells(LayerId id,
                             const void* values,
                             const std::uint8_t* land_cover,
                             std::size_t cell_count,
                             cudaStream_t stream,
                             std::uint64_t& invalid) noexcept;

  /**
   * Counts the instance rows with a nonfinite value, a negative size, an unknown template or
   * process, or a stem outside the grid rectangle.
   */
  Status count_invalid_instances(const VegetationInstance* instances,
                                 std::int64_t count,
                                 const LayerGrid& grid,
                                 cudaStream_t stream,
                                 std::uint64_t& invalid) noexcept;
}  // namespace curf::terrain
