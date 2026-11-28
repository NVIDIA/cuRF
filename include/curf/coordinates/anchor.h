// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Raw geodetic anchor metadata and explicit structural validation.
 */

#ifndef CURF_INCLUDE_CURF_COORDINATES_ANCHOR_H_
#define CURF_INCLUDE_CURF_COORDINATES_ANCHOR_H_

#include "curf/error.h"
#include "curf/export.h"

/**
 * @brief Raw geodetic latitude/longitude and ellipsoidal height metadata.
 *
 * Raw geodetic metadata, not a validated frame or conversion instruction.
 * All fields must be finite: geodetic latitude in [-90,90] degrees, longitude
 * in [-180,180] degrees, and height in metres above the enclosing frame/operation's
 * stated reference ellipsoid. Height has no additional universal bound.
 * Invalid values are rejected without normalization by consumers validating these fields.
 * This aggregate performs no validation, wrapping, clamping or conversion itself.
 * Both antimeridian endpoints, signed zeros and representable subnormals are retained.
 * No datum, scene-local orientation or geographic equivalence is inferred.
 */
typedef struct curf_geodetic_anchor {
  double latitude_deg;        ///< Finite geodetic latitude in [-90,90] degrees.
  double longitude_deg;       ///< Finite longitude in [-180,180] degrees.
  double ellipsoid_height_m;  ///< Finite height above the enclosing reference ellipsoid.
} curf_geodetic_anchor;

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Validate geodetic fields without normalizing or converting coordinates.
 *
 * Checks finite fields, latitude [-90,90] and longitude [-180,180]. Any finite height
 * is structurally admissible. Preserves signed zeros, subnormals and both angular endpoints.
 * This is field validation, not datum verification or proof of a conversion's physical domain.
 * Returns SUCCESS or INVALID_ARGUMENT (including a null anchor); input remains unchanged.
 * The anchor is initialized, readable host storage; optional error storage must be disjoint.
 * Supplied diagnostics are cleared on success and initialized on failure, with domain NONE.
 * Allocates nothing; performs no CUDA calls, synchronization, normalization or conversion.
 * C callers check curf_contract_digest before passing layout-dependent records.
 *
 * @param[in] anchor Initialized, readable host record; never modified.
 * @param[out] error Optional disjoint diagnostic record, cleared on success.
 * @return CURF_SUCCESS or CURF_ERROR_INVALID_ARGUMENT, including for a null record.
 */
CURF_API curf_status curf_geodetic_anchor_validate(const curf_geodetic_anchor* anchor,
                                                   curf_error* error);

#ifdef __cplusplus
}
#endif

#endif  // CURF_INCLUDE_CURF_COORDINATES_ANCHOR_H_
