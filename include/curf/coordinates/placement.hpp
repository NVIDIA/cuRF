// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Checked header-only tile placement without canvas ownership.
 */
#ifndef CURF_INCLUDE_CURF_COORDINATES_PLACEMENT_HPP_
#define CURF_INCLUDE_CURF_COORDINATES_PLACEMENT_HPP_

#include "curf/abi.hpp"
#include "curf/coordinates/image_grid.hpp"
#include "curf/coordinates/placement.h"
#include "curf/error.hpp"

namespace curf::coordinates {
  /// @brief A contained tile's integer row/column displacement in its parent lattice.
  using TileOffset = ::curf_tile_offset;

  /** @brief Place a compatible tile; tolerance is explicit and measured in pixels, below one half.
   */
  inline TileOffset tile_offset(const ImageGrid& canvas,
                                const ImageGrid& tile,
                                double tolerance_pixels) {
    check_contract();
    TileOffset result{};
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_tile_offset_compute(&canvas.c_record(),
                                                 &tile.c_record(),
                                                 &result,
                                                 tolerance_pixels,
                                                 &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    return result;
  }
}  // namespace curf::coordinates
#endif  // CURF_INCLUDE_CURF_COORDINATES_PLACEMENT_HPP_
