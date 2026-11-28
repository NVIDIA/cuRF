// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Cartesian frame/ellipsoid metadata and explicit validation.
 */

#ifndef CURF_INCLUDE_CURF_COORDINATES_FRAME_H_
#define CURF_INCLUDE_CURF_COORDINATES_FRAME_H_

#include <stdint.h>

#include "curf/coordinates/anchor.h"
#include "curf/coordinates/epoch.h"
#include "curf/error.h"
#include "curf/export.h"

/**
 * @brief Identify the declared Cartesian coordinate family.
 *
 * Cartesian coordinate families in metres. Frame construction/validation must reject
 * zero and unknown values. Selectors alone neither prove agreement between coordinates
 * nor provide local orientation/geolocation; callers supply consistent Cartesian coordinates.
 */
typedef uint32_t curf_coordinate_frame_type;

#define CURF_COORDINATE_FRAME_ECEF UINT32_C(1)         // Earth-centered, Earth-fixed XYZ.
#define CURF_COORDINATE_FRAME_ENU UINT32_C(2)          // Local east, north, up.
#define CURF_COORDINATE_FRAME_NED UINT32_C(3)          // Local north, east, down.
#define CURF_COORDINATE_FRAME_SCENE_LOCAL UINT32_C(4)  // Caller-defined local axes.

/**
 * @brief Identify a reference ellipsoid without implying a complete datum or CRS.
 *
 * Reference ellipsoid only: this is not a complete CRS, datum realization, time basis
 * or conversion instruction. Zero and unknown values are invalid for frame construction.
 */
typedef uint32_t curf_ellipsoid;

#define CURF_ELLIPSOID_WGS84 UINT32_C(1)

#define CURF_COORDINATE_FRAME_HAS_ANCHOR UINT32_C(1)
#define CURF_COORDINATE_FRAME_HAS_EPOCH UINT32_C(2)

/**
 * @brief Self-contained Cartesian frame selectors and optional inline metadata.
 */
typedef struct curf_coordinate_frame {
  curf_coordinate_frame_type frame_type;  ///< Declared Cartesian axis family.
  curf_ellipsoid ellipsoid;     ///< Reference ellipsoid, not a complete datum realization.
  uint32_t flags;               ///< HAS_ANCHOR/HAS_EPOCH presence bits; unknown bits are invalid.
  curf_geodetic_anchor anchor;  ///< Read/validated only when HAS_ANCHOR is set.
  curf_frame_epoch epoch;       ///< Read/validated only when HAS_EPOCH is set.
} curf_coordinate_frame;

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Validate selectors and active frame metadata without transforming coordinates.
 *
 * Structural validation only; unknown selectors/flags and invalid active fields fail.
 * Inactive payloads are not read. Input is unchanged; optional diagnostics are disjoint.
 * No allocation, CUDA access, synchronization, normalization or conversion.
 *
 * @param[in] frame Initialized, readable host record; never modified.
 * @param[out] error Optional disjoint diagnostic record, cleared on success.
 * @return CURF_SUCCESS or CURF_ERROR_INVALID_ARGUMENT, including for a null record.
 */
CURF_API curf_status curf_coordinate_frame_validate(const curf_coordinate_frame* frame,
                                                    curf_error* error);
#ifdef __cplusplus
}
#endif

#endif  // CURF_INCLUDE_CURF_COORDINATES_FRAME_H_
