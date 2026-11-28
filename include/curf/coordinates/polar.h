// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Pure range-bearing auxiliary-grid geometry, independent of CUDA and DLPack.
 */
#ifndef CURF_INCLUDE_CURF_COORDINATES_POLAR_H_
#define CURF_INCLUDE_CURF_COORDINATES_POLAR_H_

#include <stdint.h>

#include "curf/coordinates/grid.h"
#include "curf/error.h"
#include "curf/export.h"

/**
 * @brief Explicit constant-slant-range rows and bearing columns in one Cartesian slant plane.
 *
 * At r,c: apex + rho*(cos(theta)*look + sin(theta)*cross), where
 * rho=range_center+(r-floor(rows/2))*range_step and theta=(c-floor(columns/2))*bearing_step.
 * look and cross are orthonormal directions. All lengths are metres; angles are radians.
 * This is numerical geometry, not proof of Fourier conjugacy, pulse order or geolocation.
 */
typedef struct curf_polar_auxiliary_grid {
  curf_coordinate_frame frame;  ///< Common Cartesian coordinate metadata.
  double apex_m[3];             ///< Explicit aperture phase centre in metres.
  double look_direction[3];     ///< Unit vector toward the centre of the product.
  double cross_direction[3];    ///< Unit in-plane bearing direction, orthogonal to look.
  double range_center_m;        ///< Positive slant range at row floor(rows/2).
  double range_step_m;          ///< Positive slant-range increment per row.
  double bearing_step_rad;      ///< Positive bearing increment per column.
  int64_t rows;                 ///< Positive row count; every row radius must be positive.
  int64_t columns;              ///< At least two bearing columns.
} curf_polar_auxiliary_grid;

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Validate finite polar geometry and unit/orthogonal directions to 64*DBL_EPSILON.
 * @details Host metadata only. Does not infer sampling or read trajectory/payloads.
 * @param[in] grid Polar apex/directions and explicit range/bearing grid controls.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_polar_auxiliary_grid_validate(const curf_polar_auxiliary_grid* grid,
                                                        curf_error* error);

/**
 * @brief Derive the original application's polar geometry from explicit numerical inputs.
 *
 * Uses last-first track projected perpendicular to reference_mid-phase_center. Wavelength is
 * vacuum c/frequency; rho_az=lambda*reference_range/(2*projected_track_length). The product grid
 * centre selects look, range_center and the reprojected cross direction. Bearing step is
 * rho_az/product_range, preserving the inherited geometry formula. Rows/columns are explicit;
 * no file access, midpoint selection, row auto-sizing or application cap is imported.
 *
 * All positions share the product's declared frame. The caller selects phase_center and the
 * matching reference_mid; no linear trajectory or pulse sampling is inferred. This inherited
 * spacing is not automatically exact DFT conjugacy. Establish physical phase mapping separately.
 * Output is unchanged on failure. Writable output/diagnostics must be disjoint from inputs.
 * @param[in] first_position_m Three Cartesian metres at the aperture start.
 * @param[in] last_position_m Three Cartesian metres at the aperture end.
 * @param[in] phase_center_m Explicit three-component Cartesian phase centre in metres.
 * @param[in] reference_mid_m Three-component reference position at the selected midpoint.
 * @param[in] product_grid Regular product grid defining the image plane and location.
 * @param[out] output Caller-owned result record; failure publication follows the contract above.
 * @param[in] phase_reference_frequency_hz Matching carrier/reference frequency in hertz.
 * @param[in] range_step_m Positive spacing of adjacent range samples in metres.
 * @param[in] rows Positive requested row count.
 * @param[in] columns Positive requested column count.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_derive_pga_auxiliary_grid(const double first_position_m[3],
                                                    const double last_position_m[3],
                                                    const double phase_center_m[3],
                                                    const double reference_mid_m[3],
                                                    const curf_image_grid* product_grid,
                                                    curf_polar_auxiliary_grid* output,
                                                    double phase_reference_frequency_hz,
                                                    double range_step_m,
                                                    int64_t rows,
                                                    int64_t columns,
                                                    curf_error* error);
#ifdef __cplusplus
}
#endif
#endif  // CURF_INCLUDE_CURF_COORDINATES_POLAR_H_
