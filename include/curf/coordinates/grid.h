// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Regular Cartesian image-grid metadata and numerical degeneracy checks.
 */

#ifndef CURF_INCLUDE_CURF_COORDINATES_GRID_H_
#define CURF_INCLUDE_CURF_COORDINATES_GRID_H_

#include <stdint.h>

#include "curf/coordinates/frame.h"
#include "curf/error.h"
#include "curf/export.h"

/**
 * @brief Regular grid defined by origin and independent Cartesian step vectors.
 *
 * point(row,column) = origin_m + row*row_step_m + column*column_step_m.
 * Positive extents and finite nonzero steps. Their relative sine must exceed 8*DBL_EPSILON.
 * Nonorthogonal grids are valid; placement alignment tolerances are separate.
 */
typedef struct curf_image_grid {
  curf_coordinate_frame frame;  ///< Frame shared by all Cartesian vectors.
  double origin_m[3];           ///< Position of row zero, column zero in metres.
  double row_step_m[3];         ///< Cartesian displacement per row in metres.
  double column_step_m[3];      ///< Cartesian displacement per column in metres.
  int64_t rows;                 ///< Positive image row count.
  int64_t columns;              ///< Positive image column count.
} curf_image_grid;

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Validate a finite two-dimensional regular Cartesian lattice.
 *
 * Host metadata only; preserves input and clears/fills optional disjoint diagnostics.
 *
 * @param[in] grid Initialized, readable host record; never modified.
 * @param[out] error Optional disjoint diagnostic record, cleared on success.
 * @return CURF_SUCCESS or CURF_ERROR_INVALID_ARGUMENT, including for a null record.
 */
CURF_API curf_status curf_image_grid_validate(const curf_image_grid* grid, curf_error* error);
#ifdef __cplusplus
}
#endif
#endif  // CURF_INCLUDE_CURF_COORDINATES_GRID_H_
