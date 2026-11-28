// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Checked host setup and projection for monostatic slant-plane SAR.
 */
#ifndef CURF_INCLUDE_CURF_SIGNAL_SAR_SLANT_PLANE_H_
#define CURF_INCLUDE_CURF_SIGNAL_SAR_SLANT_PLANE_H_

#include "curf/signal/sar_setup.h"

#define CURF_SAR_ARP_MAX_ORDER 5

/** @brief ECEF ARP polynomial about CollectionStart. Coefficients are ascending powers of seconds.
 */
typedef struct curf_sar_arp_poly {
  int32_t order;
  double coefficients[CURF_SAR_ARP_MAX_ORDER + 1][3];
} curf_sar_arp_poly;

/** @brief Nominal sampled spatial-frequency support about the carrier, in cycles per metre. */
typedef struct curf_sar_slant_plane_spectrum {
  double center, lower, upper;
  double impulse_response_width_m;
} curf_sar_slant_plane_spectrum;

/** @brief Product geometry in ECEF, with SCP at integer (rows/2, columns/2). */
typedef struct curf_sar_slant_plane_geometry {
  curf_image_grid ecef_grid;
  curf_sar_arp_poly arp;
  curf_sar_slant_plane_spectrum row, column;
  double center_time_s, reference_height_m;
  double processed_min_hz, processed_max_hz;
  double processed_start_s, processed_end_s;
} curf_sar_slant_plane_geometry;

/** @brief Borrow host float64 tensors ordered like the native aperture tensors.
 * Timing and frequency tensors have shape [pulses]. Velocities have shape [pulses,3].
 * Compact and positive, injective strided views are accepted, including byte offsets.
 */
typedef struct curf_sar_spotlight_support {
  const DLTensor* tx_time_s;
  const DLTensor* rx_time_s;
  const DLTensor* fx_min_hz;
  const DLTensor* fx_max_hz;
  const DLTensor* tx_velocity_mps;  ///< [pulses,3] ECEF metres per second.
  const DLTensor* rx_velocity_mps;  ///< [pulses,3] ECEF metres per second.
} curf_sar_spotlight_support;

typedef struct curf_sar_slant_plane_request {
  double reference_m[3];
  int64_t rows, columns;
  double row_spacing_m, column_spacing_m;
  curf_backprojection_model model;
  double approximation_phase_rad, projection_limit_pixels;
} curf_sar_slant_plane_request;

typedef struct curf_sar_slant_plane_setup curf_sar_slant_plane_setup;

/** @brief Geometry and borrowed host payloads valid until the setup owner is destroyed. */
typedef struct curf_sar_slant_plane_view {
  curf_sar_slant_plane_geometry product;
  curf_image_grid formation_grid;
  curf_sar_range_profile_sampling sampling;
  int64_t pulses;
  const double* tx_or_center_m;  ///< Packed [pulses,3] ENU.
  const double* receive_m;       ///< Packed [pulses,3] ENU or null for midpoint.
  const double* references_m;    ///< Packed [pulses,3] ENU.
  const int64_t* valid_fx;       ///< Packed [pulses,2] half-open sample intervals.
  double carrier_cycles_per_sample[2];
  double common_axis_phase_bound_rad, midpoint_phase_bound_rad;
  double midpoint_bin_bound;  ///< Midpoint range error bound in compressed profile samples.
  curf_backprojection_advisory advisory;  ///< Guidance for the selected propagation model.
  double max_position_residual_m, max_velocity_residual_mps, sampled_projection_error_pixels;
} curf_sar_slant_plane_view;

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Initialize midpoint propagation and the standard setup tolerances.
 * Fill in the reference position, dimensions and spacings before resolving.
 */
CURF_API curf_status curf_sar_slant_plane_request_default(curf_sar_slant_plane_request* out,
                                                          curf_error* error);

/** @brief Resolve the lowest acceptable ARP order and the shared formation geometry.
 * Synchronous host operation. All input arrays remain readable for this call. On success
 * publishes an owning setup; on error leaves out unchanged. No input handles are retained.
 */
CURF_API curf_status curf_sar_slant_plane_resolve(const curf_sar_aperture_inputs* inputs,
                                                  const curf_sar_spotlight_support* support,
                                                  const curf_sar_slant_plane_request* request,
                                                  curf_sar_slant_plane_setup** out,
                                                  curf_error* error);

/** @brief Copy setup values and borrow packed payloads without allocating. */
CURF_API curf_status curf_sar_slant_plane_get(const curf_sar_slant_plane_setup* setup,
                                              curf_sar_slant_plane_view* out,
                                              curf_error* error);

/** @brief Destroy and clear the owner, invalidating all borrowed payloads. */
CURF_API void curf_sar_slant_plane_destroy(curf_sar_slant_plane_setup** setup);

/** @brief Project an ECEF scene point to fractional [row,column] at the product COA. */
CURF_API curf_status curf_sar_slant_plane_to_image(const curf_sar_slant_plane_geometry* geometry,
                                                   const double point_m[3],
                                                   double row_column[2],
                                                   curf_error* error);

/** @brief Project fractional [row,column] to ECEF at the specified WGS84 height in metres. */
CURF_API curf_status curf_sar_slant_plane_to_height(const curf_sar_slant_plane_geometry* geometry,
                                                    const double row_column[2],
                                                    double height_m,
                                                    double point_m[3],
                                                    curf_error* error);

#ifdef __cplusplus
}
#endif
#endif  // CURF_INCLUDE_CURF_SIGNAL_SAR_SLANT_PLANE_H_
