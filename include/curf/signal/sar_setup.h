// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Composable synchronous setup for midpoint, common-axis SAR and uniform PGA.
 */
#ifndef CURF_INCLUDE_CURF_SIGNAL_SAR_SETUP_H_
#define CURF_INCLUDE_CURF_SIGNAL_SAR_SETUP_H_
#include <dlpack/dlpack.h>
#include <stdint.h>

#include "curf/coordinates/polar.h"
#include "curf/coordinates/surface.h"
#include "curf/signal/sar.h"

/**
 * @brief Borrowed native numerical metadata, independent of any file or payload owner.
 * @details All arrays are float64 CPU or CUDA-pinned host views with positive injective strides
 * and offsets. Positions are [P,3] WGS84 ECEF metres; axes are [P] hertz. P>=2, N>=2, K>=N;
 * P and K are at most INT_MAX. Readable arrays and descriptors survive the synchronous call.
 */
typedef struct curf_sar_aperture_inputs {
  const DLTensor* transmit_position_m;   ///< Separate measured transmit positions [P,3].
  const DLTensor* receive_position_m;    ///< Separate measured receive positions [P,3].
  const DLTensor* reference_position_m;  ///< Per-pulse stabilization references [P,3].
  const DLTensor* frequency_origin_hz;   ///< Positive per-pulse uniform-axis origin [P].
  const DLTensor* frequency_step_hz;     ///< Positive per-pulse frequency step [P].
  int64_t frequency_samples;             ///< Stored N per pulse.
  int64_t fft_length;  ///< Explicit requested compression length K; setup performs no FFT.
} curf_sar_aperture_inputs;

/** @brief Prepared common axis and explicit reference selection; value-only metadata. */
typedef struct curf_sar_aperture_geometry {
  curf_sar_range_profile_sampling sampling;  ///< Common first-selected-pulse axis.
  int64_t pulses;                            ///< Matching row count P.
  double reference_m[3];                     ///< SRP at floor((P-1)/2), the default scene centre.
  double phase_center_m[3];                  ///< Effective midpoint position at that pulse.
  double displacement_m[3];                  ///< Last minus first effective position.
  double frequency_deviation_hz;  ///< Conservative maximum deviation over stored frequencies.
} curf_sar_aperture_geometry;

/** @brief Overridable model limits, distinct from total image or geolocation accuracy. */
typedef struct curf_sar_setup_limits {
  double approximation_phase_rad;  ///< Combined common-axis plus midpoint bound, radians.
  double trajectory_samples;      ///< Maximum transverse departure from uniform projected sampling.
  double aperture_ratio;          ///< Projected aperture length divided by auxiliary centre range.
  double bearing_half_angle_rad;  ///< Maximum auxiliary bearing magnitude in radians.
} curf_sar_setup_limits;

#define CURF_SAR_SETUP_DEFAULT_PHASE_LIMIT_RAD 0.02
#define CURF_SAR_SETUP_LIMITS_INIT \
  { CURF_SAR_SETUP_DEFAULT_PHASE_LIMIT_RAD, 0.05, 0.01, 0.01 }
#define CURF_SAR_IMAGE_HAS_CENTER UINT32_C(1)
#define CURF_SAR_IMAGE_HAS_HEIGHT UINT32_C(2)
#define CURF_SAR_IMAGE_HAS_DIRECTION UINT32_C(4)

/** @brief Image intent; initialize with the default function before applying overrides. */
typedef struct curf_sar_image_request {
  int64_t rows;                      ///< Positive product rows.
  int64_t columns;                   ///< Positive product columns.
  double row_spacing_m;              ///< Nominal chart spacing in metres.
  double column_spacing_m;           ///< Nominal chart spacing in metres.
  int64_t auxiliary_rows;            ///< Positive independent auxiliary range extent; default 128.
  double auxiliary_range_spacing_m;  ///< Zero selects max(profile spacing,min(product spacings)).
  uint32_t flags;                    ///< Known HAS_* bits; inactive fields below are not inspected.
  double center_m[3];                ///< Optional ECEF scene centre; default selected midpoint SRP.
  double height_m;                   ///< Optional constant ellipsoidal height in metres.
  double column_direction[3];    ///< Optional tangent orientation; default projected displacement.
  curf_sar_setup_limits limits;  ///< Explicitly overridable default model limits.
} curf_sar_image_request;

/** @brief Product geometry and the midpoint phase budget, with no auxiliary-grid controls. */
typedef struct curf_sar_product_request {
  int64_t rows, columns;
  double row_spacing_m, column_spacing_m;
  uint32_t flags;      ///< CURF_SAR_IMAGE_HAS_* overrides.
  double center_m[3];  ///< Defaults to the SRP at selected pulse floor((P-1)/2).
  double height_m;     ///< Defaults to the centre's WGS84 ellipsoidal height.
  /** Defaults to the projected chord between the first and last arithmetic Tx/Rx midpoints.
   * Set CURF_SAR_IMAGE_HAS_DIRECTION when that projected chord vanishes.
   */
  double column_direction[3];
  double approximation_phase_rad;  ///< Nonnegative phase budget. Zero is a strict limit.
} curf_sar_product_request;

/** @brief Polar geometry and first-order physical phase transfer; no retained buffers. */
typedef struct curf_uniform_pga_setup {
  curf_polar_auxiliary_grid grid;   ///< Auxiliary, not the curved product surface.
  double source_origin_m;           ///< Physical coordinate of emitted phase index zero.
  double source_step_m;             ///< Positive source-coordinate spacing.
  double pulse_origin_m;            ///< Physical coordinate of selected pulse zero.
  double pulse_step_m;              ///< Positive projected pulse spacing.
  double trajectory_error_samples;  ///< Maximum transverse residual in pulse samples.
  double aperture_ratio;            ///< Endpoint projected aperture divided by centre range.
  double bearing_half_angle_rad;    ///< Maximum absolute auxiliary bearing angle.
  uint32_t monotone;                ///< One only when projected positions are strictly increasing.
} curf_uniform_pga_setup;

#define CURF_SAR_SETUP_PHASE_EXCEEDED UINT32_C(1)
#define CURF_SAR_SETUP_TRAJECTORY_EXCEEDED UINT32_C(2)
#define CURF_SAR_SETUP_ANGLE_EXCEEDED UINT32_C(4)
#define CURF_SAR_SETUP_NONMONOTONE UINT32_C(8)
#define CURF_SAR_SETUP_DISTANCE_DOMAIN UINT32_C(16)

/** @brief Model report; bounds cover both complete surfaces, not only sampled corners. */
typedef struct curf_sar_setup_diagnostics {
  uint32_t refusal_flags;              ///< Zero permits this restricted setup; reasons may combine.
  double common_axis_phase_bound_rad;  ///< Conservative stored-band phase bound.
  double midpoint_phase_bound_rad;     ///< Reference-subtracted two-leg versus midpoint bound.
  double midpoint_range_bound_m;       ///< Corresponding half-path error, metres.
  double midpoint_bin_bound;           ///< Half-path bound divided by common profile spacing.
  double combined_phase_bound_rad;     ///< Sum of the two approximation bounds.
  double trajectory_error_samples;     ///< Measured uniform-model departure.
  double aperture_ratio;               ///< Small-aperture model parameter.
  double bearing_half_angle_rad;       ///< Auxiliary angular support.
} curf_sar_setup_diagnostics;

/** @brief Normal-use value composed from independently callable setup components. */
typedef struct curf_sar_image_setup {
  curf_sar_aperture_geometry aperture;
  curf_wgs84_surface surface;
  curf_uniform_pga_setup autofocus;
  curf_sar_setup_diagnostics diagnostics;
} curf_sar_image_setup;

/** @brief Product-only setup. Auxiliary diagnostics are zero. */
typedef struct curf_sar_product_setup {
  curf_wgs84_surface surface;
  curf_sar_range_profile_sampling sampling;
  curf_sar_setup_diagnostics diagnostics;
} curf_sar_product_setup;

typedef uint32_t curf_backprojection_advisory;
#define CURF_BACKPROJECTION_ADVISORY_NONE UINT32_C(0)
#define CURF_BACKPROJECTION_ADVISORY_MIDPOINT_ACCURACY UINT32_C(1)
#define CURF_BACKPROJECTION_ADVISORY_EXPLICIT_TX_RX_COST UINT32_C(2)

/** @brief Geometry-only comparison of midpoint and explicit Tx/Rx for an affine grid. */
typedef struct curf_backprojection_assessment {
  double midpoint_range_bound_m;    ///< Error in reference-subtracted half-path, metres.
  double midpoint_phase_bound_rad;  ///< Corresponding phase error at the supplied upper RF.
  double midpoint_bin_bound;        ///< Half-path error divided by compressed profile spacing.
  curf_backprojection_advisory advisory;  ///< Warning suggested for the selected model.
} curf_backprojection_assessment;
#ifdef __cplusplus
extern "C" {
#endif
/** @brief Initialize product dimensions and spacing with the default 0.02 rad phase budget. */
CURF_API curf_status curf_sar_product_request_default(curf_sar_product_request* output,
                                                      int64_t rows,
                                                      int64_t columns,
                                                      double row_spacing_m,
                                                      double column_spacing_m,
                                                      curf_error* error);

/**
 * @brief Derive a WGS84 surface and compressed-profile sampling without autofocus.
 * @details Diagnostics are required and disjoint from inputs and output. A supported result
 * publishes both records and optional effective positions. A model refusal publishes diagnostics
 * only. Explicit Tx/Rx requires a null effective_positions argument. Both models validate the
 * common-axis phase bound. Effective-centre also validates the midpoint contribution.
 */
CURF_API curf_status curf_derive_sar_product_setup(const curf_sar_aperture_inputs* inputs,
                                                   const DLTensor* effective_positions,
                                                   curf_sar_product_setup* output,
                                                   curf_sar_setup_diagnostics* diagnostics,
                                                   const curf_sar_product_request* request,
                                                   curf_backprojection_model model,
                                                   curf_error* error);

/** @brief Initialize ordinary defaults and requested dimensions/spacing; no CUDA or allocation. */
CURF_API curf_status curf_sar_image_request_default(curf_sar_image_request* output,
                                                    int64_t rows,
                                                    int64_t columns,
                                                    double row_spacing_m,
                                                    double column_spacing_m,
                                                    curf_error* error);
/**
 * @brief Assess a selected model once before forming images on an affine grid.
 * @details Positions are float64 CPU or CUDA-pinned host [P,3] views in the grid frame.
 * Pass the highest RF used by the collection, the actual profile bin spacing, and a
 * finite nonnegative phase tolerance. Bounds cover all pulses and the entire grid.
 * An unenclosed distance domain produces infinite bounds. This assessment is advisory,
 * allocates no payload, uses no CUDA work, and performs no per-pixel evaluation.
 * It assumes the arithmetic midpoint and the same sampling for both models.
 * The result is unchanged on malformed input and must be disjoint from all inputs.
 */
CURF_API curf_status curf_assess_affine_backprojection(const DLTensor* transmit_position_m,
                                                       const DLTensor* receive_position_m,
                                                       const DLTensor* reference_position_m,
                                                       const curf_image_grid* grid,
                                                       double maximum_frequency_hz,
                                                       double range_spacing_m,
                                                       double phase_limit_rad,
                                                       curf_backprojection_model model,
                                                       curf_backprojection_assessment* output,
                                                       curf_error* error);
/**
 * @brief Validate native arrays, derive first-axis sampling and write midpoint [P,3] doubles.
 * @details All outputs are disjoint from input payloads/metadata and each other. All finite-value,
 * shape and range checks precede writes. No trajectory suitability claim or motion compensation.
 * Outputs unchanged on failure. Error storage is disjoint from all records/payloads by
 * precondition.
 */
CURF_API curf_status curf_prepare_midpoint_sar_aperture(const curf_sar_aperture_inputs* inputs,
                                                        const DLTensor* effective_position_m,
                                                        curf_sar_aperture_geometry* output,
                                                        curf_error* error);
/**
 * @brief Derive DFT-spaced polar/PGA mapping for the explicit effective positions and surface.
 * @details Does not perform acceptance assessment, phase estimation or phase correction. Radial
 * spacing is explicit; positions are finite CPU/pinned float64 [P,3], columns=P and
 * A*ds*dtheta=lambda/2. Output unchanged on failure.
 */
CURF_API curf_status curf_derive_uniform_pga_setup(const DLTensor* effective_position_m,
                                                   const curf_wgs84_surface* surface,
                                                   curf_uniform_pga_setup* output,
                                                   double phase_reference_frequency_hz,
                                                   int64_t auxiliary_rows,
                                                   double radial_spacing_m,
                                                   curf_error* error);
/**
 * @brief Report approximation bounds and model violations without running formation.
 * @details Valid assessment returns SUCCESS even when refusal_flags is nonzero. Re-derives and
 * checks the supplied PGA setup against native arrays, so stale/forged metrics cannot admit it.
 * Outputs unchanged for malformed inputs. Numerical reports are not total autofocus error bounds.
 */
CURF_API curf_status curf_assess_sar_setup(const curf_sar_aperture_inputs* inputs,
                                           const curf_wgs84_surface* surface,
                                           const curf_uniform_pga_setup* autofocus,
                                           curf_sar_setup_diagnostics* output,
                                           const curf_sar_setup_limits* limits,
                                           curf_error* error);
/**
 * @brief Compose the independent components, refuse unsuitable data, then publish caller outputs.
 * @details No CUDA, file access, payload allocation, resampling or backend selection. Native arrays
 * are preserved. On NOT_SUPPORTED, diagnostics is published but effective_position_m/output are
 * unchanged. On malformed input all outputs remain unchanged. Diagnostics is mandatory and must
 * be disjoint from every other record, payload and descriptor. A successful setup does not promise
 * a PGA improvement, terrain accuracy or geolocation. Compression and GPU stages remain explicit.
 */
CURF_API curf_status curf_derive_sar_image_setup(const curf_sar_aperture_inputs* inputs,
                                                 const DLTensor* effective_position_m,
                                                 curf_sar_image_setup* output,
                                                 curf_sar_setup_diagnostics* diagnostics,
                                                 const curf_sar_image_request* request,
                                                 curf_error* error);
#ifdef __cplusplus
}
#endif
#endif  // CURF_INCLUDE_CURF_SIGNAL_SAR_SETUP_H_
