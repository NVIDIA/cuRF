// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Host-only placement of contained tiles on compatible Cartesian lattices.
 */
#ifndef CURF_INCLUDE_CURF_COORDINATES_PLACEMENT_H_
#define CURF_INCLUDE_CURF_COORDINATES_PLACEMENT_H_

#include <stdint.h>

#include "curf/coordinates/grid.h"
#include "curf/error.h"
#include "curf/export.h"

/** @brief Integer displacement of a tile's first pixel in the parent image lattice. */
typedef struct curf_tile_offset {
  int64_t row;     ///< Nonnegative row offset; tile must fit entirely.
  int64_t column;  ///< Nonnegative column offset; tile must fit entirely.
} curf_tile_offset;

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Solve a compatible tile's integer placement, including nonorthogonal step vectors.
 *
 * Explicit tolerance is in pixel coordinates, finite in [0,0.5). Bounds include accumulated
 * step drift over the tile. Normal displacement is bounded by tolerance times the smaller
 * parent step length. Parent/tile require identical active frame metadata; callers guarantee
 * these labels describe the same physical axes. No frame/time conversion or reprojection.
 * The complete tile must fit. Failure preserves output. Allocates nothing and uses no CUDA.
 * @param[in] canvas Containing canvas grid, including its Cartesian frame metadata.
 * @param[in] tile Requested tile grid to locate within the canvas.
 * @param[out] output Caller-owned result record; failure publication follows the contract above.
 * @param[in] tolerance_pixels Explicit nonnegative alignment tolerance, less than half a pixel.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_tile_offset_compute(const curf_image_grid* canvas,
                                              const curf_image_grid* tile,
                                              curf_tile_offset* output,
                                              double tolerance_pixels,
                                              curf_error* error);

#ifdef __cplusplus
}
#endif
#endif  // CURF_INCLUDE_CURF_COORDINATES_PLACEMENT_H_
