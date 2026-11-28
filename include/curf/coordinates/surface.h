// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Local metric charts on a curved, constant-height WGS84 surface.
 */
#ifndef CURF_INCLUDE_CURF_COORDINATES_SURFACE_H_
#define CURF_INCLUDE_CURF_COORDINATES_SURFACE_H_
#include <stdint.h>

#include "curf/error.h"
#include "curf/export.h"

/**
 * @brief Value-only WGS84 chart, with no resource ownership or terrain interpretation.
 * @details Pixel offsets are centred at ((rows-1)/2,(columns-1)/2). A tangent point is
 * centre + row_offset*row_direction + column_offset*column_direction. Project it parallel
 * to the centre's ellipsoid normal onto height_m, choosing the local-facing intersection.
 * Spacing is nominal chart metres, not exact surface geodesic distance. Initial domain:
 * |height| <= 100 km and tangent support radius <= 100 km. No DEM or vertical-datum conversion.
 */
typedef struct curf_wgs84_surface {
  double center_m[3];          ///< ECEF chart centre at the specified ellipsoidal height, metres.
  double row_direction[3];     ///< Unit tangent direction; up cross column.
  double column_direction[3];  ///< Unit tangent direction.
  double height_m;             ///< Constant WGS84 ellipsoidal height in metres.
  double row_spacing_m;        ///< Positive nominal row spacing in metres.
  double column_spacing_m;     ///< Positive nominal column spacing in metres.
  int64_t rows;                ///< Positive row extent.
  int64_t columns;             ///< Positive column extent.
} curf_wgs84_surface;
#ifdef __cplusplus
extern "C" {
#endif
/**
 * @brief Derive a local curved surface; synchronous host-only, allocation-free.
 * @param[in] center_m Finite ECEF location; must be within the supported height domain.
 * @param[in] column_direction Finite preferred direction, projected onto the local tangent.
 * @param[out] output Disjoint caller result, unchanged on failure.
 * @param[in] rows Positive output rows.
 * @param[in] columns Positive output columns.
 * @param[in] row_spacing_m Positive nominal row spacing.
 * @param[in] column_spacing_m Positive nominal column spacing.
 * @param[in] height_override_m Optional ellipsoidal height; null uses the centre's height.
 * @param[out] error Optional disjoint diagnostic.
 */
CURF_API curf_status curf_derive_wgs84_surface(const double center_m[3],
                                               const double column_direction[3],
                                               curf_wgs84_surface* output,
                                               int64_t rows,
                                               int64_t columns,
                                               double row_spacing_m,
                                               double column_spacing_m,
                                               const double* height_override_m,
                                               curf_error* error);
/** @brief Validate the complete supported surface record without CUDA or allocation. */
CURF_API curf_status curf_wgs84_surface_validate(const curf_wgs84_surface* surface,
                                                 curf_error* error);
#ifdef __cplusplus
}
#endif
#endif  // CURF_INCLUDE_CURF_COORDINATES_SURFACE_H_
