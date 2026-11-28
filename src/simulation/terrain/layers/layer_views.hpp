// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The layer grid and the const device views of a prepared layer set, plain data that
 * kernels take by value.
 */
#pragma once

#include <cstddef>
#include <cstdint>

#include "layers/layer_catalog.hpp"

namespace curf::terrain {
  /**
   * Square cells in the scene frame (local ENU around the run anchor). Cell (i, j), i along
   * x and j along y, has its center at origin_m + ((i + 1/2) spacing_m, (j + 1/2) spacing_m);
   * every layer is row-major [ny, nx], index j * nx + i.
   */
  struct LayerGrid {
    double origin_m[2];  // lower-left corner of the rectangle, x east and y north
    double spacing_m;
    std::int32_t nx;
    std::int32_t ny;

    constexpr std::size_t cell_count() const noexcept {
      return static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    }
  };

  // Device pointers on `device`, valid while the owning layer set lives. Every layer holds
  // grid.cell_count() values.
  struct LayerViews {
    LayerGrid grid;
    std::int32_t device;
    const float* elevation;
    const std::uint8_t* land_cover;
    const float* canopy_top;
    const float* canopy_base;
    const float* canopy_density;
    const std::uint8_t* canopy_template;
    const float* soil_moisture;
    const float* soil_rms_height;
    const float* soil_correlation_length;
    const float* row_direction;
    const float* canopy_gain;
    const VegetationInstance* instances;  // null when instance_count is 0
    std::int64_t instance_count;
  };
}  // namespace curf::terrain
