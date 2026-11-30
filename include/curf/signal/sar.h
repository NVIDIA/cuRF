// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief C range compression, physical sampling, sizing and configurable SAR formation.
 */

#ifndef CURF_INCLUDE_CURF_SIGNAL_SAR_H_
#define CURF_INCLUDE_CURF_SIGNAL_SAR_H_

#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>
#include <stdint.h>

#include "curf/coordinates/grid.h"
#include "curf/error.h"
#include "curf/export.h"
#include "curf/precision.h"
#include "curf/requirements.h"
#include "curf/signal/fft.h"
#include "curf/signal/window.h"

/**
 * @brief Select the explicitly qualified SAR formation implementation.
 */
typedef uint32_t curf_backprojection_backend;
/* Zero is reserved for configurations with no backend preset. */
#define CURF_BACKPROJECTION_DIRECT_FP64 UINT32_C(1)
#define CURF_BACKPROJECTION_DIRECT_MIXED UINT32_C(2)
#define CURF_BACKPROJECTION_DIRECT_FP64_PHASE_LUT UINT32_C(3)
#define CURF_BACKPROJECTION_DIRECT_MIXED_PHASE_LUT UINT32_C(4)
#define CURF_BACKPROJECTION_DIRECT_FP32 UINT32_C(5)
#define CURF_BACKPROJECTION_DIRECT_FP32_PHASE_LUT UINT32_C(6)
#define CURF_BACKPROJECTION_DIRECT_COMPENSATED_PHASE_LUT UINT32_C(7)
/** Experimental build opt-in for eager fresh-image formation. */
#define CURF_BACKPROJECTION_BLOCK_TAYLOR_EXPANDED_FUSED UINT32_C(8)
/** Experimental build opt-in for eager fresh-image formation. */
#define CURF_BACKPROJECTION_BLOCK_TAYLOR_EXPANDED_FUSED_PHASE_LUT_VECTORIZED UINT32_C(9)
#define CURF_BACKPROJECTION_BLOCK_TAYLOR_TWO_LEG_FP64 UINT32_C(10)
#define CURF_BACKPROJECTION_BLOCK_TAYLOR_FAST UINT32_C(11)

/** @brief Compute modes for the upstream MatX effective-centre engine. */
typedef uint32_t curf_midpoint_compute_mode;
#define CURF_MIDPOINT_DOUBLE UINT32_C(0)
#define CURF_MIDPOINT_MIXED UINT32_C(1)
#define CURF_MIDPOINT_FLOAT_FLOAT UINT32_C(2)
#define CURF_MIDPOINT_TAYLOR_FAST UINT32_C(3)
#define CURF_MIDPOINT_FLOAT UINT32_C(4)

typedef uint32_t curf_midpoint_features;
#define CURF_MIDPOINT_PHASE_LUT UINT32_C(1)

typedef uint32_t curf_midpoint_taylor_order;
#define CURF_MIDPOINT_TAYLOR_STANDARD UINT32_C(0)
#define CURF_MIDPOINT_TAYLOR_THIRD_ORDER UINT32_C(1)

typedef uint32_t curf_midpoint_height_mode;
#define CURF_MIDPOINT_HEIGHT_VARIABLE UINT32_C(0)
#define CURF_MIDPOINT_HEIGHT_ZERO UINT32_C(1)
#define CURF_MIDPOINT_HEIGHT_FIXED UINT32_C(2)

/** @brief Independent effective-centre controls. Zero initialization selects Double. */
typedef struct curf_midpoint_options {
  curf_midpoint_compute_mode compute_mode;
  curf_midpoint_features features;
  curf_midpoint_taylor_order taylor_order;
  curf_midpoint_height_mode height_mode;
} curf_midpoint_options;

/** @brief Physical path model, selected independently of the arithmetic profile. */
typedef uint32_t curf_backprojection_model;
#define CURF_BACKPROJECTION_EFFECTIVE_CENTER UINT32_C(1)
#define CURF_BACKPROJECTION_EXPLICIT_TX_RX UINT32_C(2)

/** @brief Controls for fresh formation and retained accumulator creation. */
typedef struct curf_backprojection_config {
  curf_backprojection_model model;
  curf_backprojection_backend backend;
  /** For anchored Tx/Rx, a conservative lower bound on either sensor's distance to
   * any image point, over every pulse. The caller supplies this bound in metres.
   * Use zero for direct Tx/Rx and effective-centre formation. */
  double minimum_leg_range_m;
} curf_backprojection_config;

/**
 * @brief Physical coordinates of compressed profile bins in metres and hertz.
 */
typedef struct curf_sar_range_profile_sampling {
  double range_spacing_m;  ///< Positive distance between adjacent stored bins, in metres.
  double range_origin_m;   ///< Physical coordinate of stored bin zero, in metres.
  double phase_reference_frequency_hz;  ///< Carrier reference at stored frequency floor(N/2).
} curf_sar_range_profile_sampling;
#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Derive profile-bin spacing, origin and carrier reference from frequency sampling.
 *
 * Pure host result; ascending uniform frequencies, N>=1, K>=N. Vacuum light speed.
 * Zero differential range lies at bin (K-1)/2, between bins for even K.
 *
 * @param[in] first_frequency_hz First observed frequency in hertz.
 * @param[in] frequency_step_hz Positive spacing of observed frequencies in hertz.
 * @param[in] num_frequency_samples Positive stored frequency count N.
 * @param[in] fft_length Transform length, at least the observed frequency count.
 * @param[out] sampling Caller-owned record, unchanged on failure.
 * @param[out] error Optional disjoint diagnostic record, cleared on success.
 * @return CURF_SUCCESS or a validation status; no GPU work is submitted.
 */
CURF_API curf_status curf_derive_sar_range_sampling(curf_sar_range_profile_sampling* sampling,
                                                    double first_frequency_hz,
                                                    double frequency_step_hz,
                                                    int64_t num_frequency_samples,
                                                    int64_t fft_length,
                                                    curf_error* error);

/**
 * @brief Zero stored FX samples outside each pulse's valid interval, in place.
 * @details Supports CUDA stream capture and graph replay. Captured tensor payloads must
 * remain valid through completion of every replay that uses them.
 * @param[in,out] phase_history CUDA or managed complex64/128 [pulses, samples].
 * @param[in] valid_intervals Disjoint CUDA or managed int64 [pulses, 2] with half-open
 * [begin, end) sample bounds. Only the intersection with stored samples is retained.
 * Bounds are read on the device; a reversed interval retains no samples.
 * @param[in] stream Stream for asynchronous execution; payloads must survive completion.
 * @param[out] error Optional disjoint error record.
 */
CURF_API curf_status curf_sar_mask_fx(const DLTensor* phase_history,
                                      const DLTensor* valid_intervals,
                                      cudaStream_t stream,
                                      curf_error* error);

/**
 * @brief Remove an affine spatial carrier, in place, without changing phase at its reference pixel.
 * @details Supports CUDA stream capture and graph replay. Captured tensor payloads must
 * remain valid through completion of every replay that uses them.
 * @param[in,out] image CUDA or managed complex64/128 [rows, columns].
 * @param[in] reference_row Zero-based reference row in the supplied image.
 * @param[in] reference_column Zero-based reference column in the supplied image.
 * @param[in] row_cycles_per_sample Carrier cycles per row, removed with negative phase.
 * @param[in] column_cycles_per_sample Carrier cycles per column, removed with negative phase.
 * @param[in] stream Stream for asynchronous execution; payload must survive completion.
 * @param[out] error Optional disjoint error record.
 */
CURF_API curf_status curf_sar_center_spatial_carrier(const DLTensor* image,
                                                     int64_t reference_row,
                                                     int64_t reference_column,
                                                     double row_cycles_per_sample,
                                                     double column_cycles_per_sample,
                                                     cudaStream_t stream,
                                                     curf_error* error);

/**
 * @brief Query compact complex [B...,pulses,K] output storage without reading the payload.
 *
 * Host metadata-only two-pass queries; no device/payload access; preserve outputs on failure.
 *
 * @param[in] phase_history Complex [B...,pulses,N] input metadata, N>=1.
 * @param[in] fft_length Transform length, at least the observed frequency count.
 * @param[out] requirements Required record, including rank and byte/alignment requirements.
 * @param[out] shape_storage Caller-owned shape output, measured in int64 elements.
 * @param[in] shape_capacity Capacity of shape_storage in int64 elements.
 * @param[out] error Optional disjoint diagnostic record, cleared on success.
 * @return Host validation status; unsupported FFT extents return CURF_ERROR_NOT_SUPPORTED.
 * @see curf_tensor_requirements
 */
CURF_API curf_status curf_sar_range_compress_requirements(const DLTensor* phase_history,
                                                          curf_tensor_requirements* requirements,
                                                          int64_t* shape_storage,
                                                          uint64_t shape_capacity,
                                                          int64_t fft_length,
                                                          curf_error* error);

/**
 * @brief Query compact image storage for a validated grid and sample precision.
 *
 * @param[in] grid Readable host grid metadata; no pixel or trajectory access occurs.
 * @param[in] sample_precision Sample/image component width, 32 or 64 bits.
 * @param[out] requirements Required record describing a complex [rows,columns] image.
 * @param[out] shape_storage Caller-owned shape output, measured in int64 elements.
 * @param[in] shape_capacity Capacity of shape_storage in int64 elements.
 * @param[out] error Optional disjoint diagnostic record, cleared on success.
 * @return Host validation status; failures preserve the record and shape outputs.
 * @see curf_tensor_requirements
 */
CURF_API curf_status curf_backproject_requirements(const curf_image_grid* grid,
                                                   curf_tensor_requirements* requirements,
                                                   int64_t* shape_storage,
                                                   uint64_t shape_capacity,
                                                   curf_precision sample_precision,
                                                   curf_error* error);

/**
 * @brief Query compact image storage from explicit point metadata without reading payloads/CUDA.
 * @param[in] sample_points Real geometry [rows,columns,3], with positive rows/columns.
 * @param[out] requirements Compact complex image storage record, published only on success.
 * @param[out] shape_storage Optional caller-owned two-element shape output.
 * @param[in] shape_capacity Capacity in int64 elements; zero with NULL performs the first pass.
 * @param[in] sample_precision Image component width; not wider than point precision.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_backproject_points_requirements(const DLTensor* sample_points,
                                                          curf_tensor_requirements* requirements,
                                                          int64_t* shape_storage,
                                                          uint64_t shape_capacity,
                                                          curf_precision sample_precision,
                                                          curf_error* error);

/**
 * @brief Compress uniformly sampled phase history into centred complex range profiles.
 *
 * Complex [B...,pulses,N] -> [B...,pulses,K], N>=1, K>=N (0 selects N).
 * Ranks two through eight; pulse groups share one N/K and window. Leading axes are preserved.
 * Negative-phase input convention; stored floor(N/2) is phase reference.
 * Output samples are centered at (K-1)/2, including the half-bin shift for even K.
 * Window taps are optional rank-one real sample precision, multiplied without rescaling.
 * Generated spec is optional (NULL=rectangular); non-none spec conflicts with supplied taps.
 * Output must not alias any input. Enqueues on stream; caller observes completion separately.
 * First use/changes create cached private plans; repeated calls use stream-ordered scratch.
 * Capture requires a successful eager warm-up of this type/length/row signature on its stream.
 * Complete that warm-up before capture; event queries on the recording stream are prohibited.
 * Supply caller-owned taps for captured tapering; generated coefficient-cache paths stay eager.
 * Private FFT plans remain pinned through graph/executable/clone retirement. Scratch allocation
 * nodes belong to the graph, so these graphs use one executable and cannot be cloned. Serialize
 * launches using shared caller payloads; retain all recorded storage/context through retirement.
 *
 * @param[in] phase_history Borrowed complex64/128 [B...,pulses,N] CUDA/managed tensor.
 * @param[in] window_coefficients Optional real rank-one taps matching sample precision and N.
 * @param[out] profiles Caller-owned complex [B...,pulses,K] tensor matching sample precision.
 * @param[in] window Optional generated-window controls; NULL selects rectangular weighting.
 * @param[in] fft_length Transform length, at least the observed frequency count.
 * @param[in] normalization Explicit normalization policy.
 * @param[in] stream CUDA stream receiving work; explicit zero retains legacy stream semantics.
 * @param[out] error Optional disjoint submission diagnostics, cleared on success.
 * @pre Output is disjoint from inputs; payload storage survives queued GPU completion.
 * @return Host validation/submission status; observe asynchronous CUDA completion separately.
 * @note The installed share/curf/docs/reference/core/sar.md describes capture support and
 * lifetime restrictions.
 */
CURF_API curf_status curf_sar_range_compress(const DLTensor* phase_history,
                                             const DLTensor* window_coefficients,
                                             const DLTensor* profiles,
                                             const curf_window_spec* window,
                                             int64_t fft_length,
                                             curf_fft_normalization normalization,
                                             cudaStream_t stream,
                                             curf_error* error);

/**
 * @brief Form a fresh regular-grid SAR image by finite-aperture backprojection.
 *
 * Fresh image; profiles [pulses,K], positions/references [pulses,3], image [rows,columns].
 * Optional real sample-precision weights [pulses]. Caller guarantees finite device values and
 * consistent monostatic Cartesian coordinates. Empty pulses zero the output. Positive injective
 * strides/offsets are supported. Completion is caller-managed; no completion wait is performed.
 *
 * Standard effective-centre presets use MatX v1.1.0. The two experimental
 * expanded fused selectors require an opt-in build and eager execution.
 * For separate compute, LUT, Taylor-order and height selection, use
 * curf_backproject_with_midpoint_options. Qualified capture uses
 * graph-owned scratch: warm the context pool eagerly, retain recorded payloads/context through
 * retirement and serialize shared use.
 *
 * The origin locates bin zero relative to the reference range, including for an even K
 * or a cropped profile. Interpolation accepts bins in [0,K-1). A singleton profile
 * contributes zero. Device values and arithmetic intermediates must remain finite.
 *
 * Double mode uses double computation. Mixed retains double range calculation with
 * float interpolation and accumulation. FloatFloat uses compensated float arithmetic
 * for range. TaylorFast uses a locally anchored range expansion and requires the LUT,
 * nonzero antenna-to-pixel distances, and representable int32_t bin indices. The
 * caller must check approximation accuracy for the intended standoff and tile size.
 * MatX combines each pulse tile's contribution with the image in its storage type.
 *
 * Non-Double modes require K<=2^24. Supported images have rows<=16*65535 and
 * columns<=INT32_MAX. Capacity and unsupported setting combinations are checked
 * before image formation.
 *
 * Supported sample/geometry pairs are float/float, float/double and double/double.
 * Float ECEF is admitted, but its phase accuracy is unqualified; prefer double geometry
 * or convert to a suitable local frame before narrowing coordinates.
 * @param[in] profiles Borrowed complex [pulses,K] range profiles in sample precision.
 * @param[in] positions Real [pulses,3] antenna positions in geometry precision, Cartesian metres.
 * @param[in] references Real [pulses,3] motion-compensation references in the same frame.
 * @param[in] weights Optional real [pulses] weights in sample precision; NULL means one.
 * @param[in] grid Readable host grid in the trajectory's Cartesian frame.
 * @param[out] image Caller-owned complex [rows,columns] output, disjoint from every input.
 * @param[in] range_spacing_m Positive profile-bin spacing in metres.
 * @param[in] range_origin_m Differential range represented by profile bin zero, in metres.
 * @param[in] phase_reference_frequency_hz Matching carrier/reference frequency in hertz.
 * @param[in] backend Explicit strategy selector; no implicit fallback.
 * @param[in] stream CUDA stream receiving work; no completion wait is performed.
 * @param[out] error Optional disjoint submission diagnostics, cleared on success.
 * @return Host validation/submission status; CUDA completion and image validity are separate.
 * @note See installed share/curf/docs/reference/core/sar.md for capture and replay
 * restrictions.
 */
CURF_API curf_status curf_backproject(const DLTensor* profiles,
                                      const DLTensor* positions,
                                      const DLTensor* references,
                                      const DLTensor* weights,
                                      const curf_image_grid* grid,
                                      const DLTensor* image,
                                      double range_spacing_m,
                                      double range_origin_m,
                                      double phase_reference_frequency_hz,
                                      curf_backprojection_backend backend,
                                      cudaStream_t stream,
                                      curf_error* error);
/**
 * @brief Form a fresh regular-grid image with an explicit propagation model and backend.
 *
 * Same roles and units as curf_backproject. With EFFECTIVE_CENTER, tx_or_center
 * contains the phase centres and rx must be NULL. With EXPLICIT_TX_RX, supply
 * separate Tx and Rx positions at the acquisition's transmit and modeled receive
 * events, and one common phase-reference point per pulse. Explicit Tx/Rx geometry
 * is float64 and sample/image storage may be complex64 or complex128. Both models use one-way
 * equivalent metres: explicit geometry uses half the reference-subtracted sum of
 * both leg lengths for bin placement and exp(+i 4*pi*f*range/c) for carrier phase.
 *
 * Explicit Tx/Rx supports DIRECT_FP64 and BLOCK_TAYLOR_TWO_LEG_FP64 with eager and
 * qualified fixed-signature CUDA Graph execution. Complete same-stream warm-up before
 * recording. Keep recorded payload addresses and the CUDA context live through graph
 * retirement, and serialize shared uses. The Taylor leg bound applies to every replay.
 * Both accept arbitrary origins and existing checked positive strides/offsets.
 * The caller supplies finite Cartesian payloads and a valid Taylor distance bound
 * when applicable. Profiles already include any matched reference and clock correction.
 * The result is the weighted pulse sum, with no additional normalization. Refer to
 * the backprojection guide for coordinate, control and numerical admission limits.
 * Use curf_backproject_requirements for output sizing. Payloads are borrowed
 * through stream completion. The call performs no completion wait.
 */
CURF_API curf_status curf_backproject_configured(const DLTensor* profiles,
                                                 const DLTensor* tx_or_center,
                                                 const DLTensor* rx,
                                                 const DLTensor* references,
                                                 const DLTensor* weights,
                                                 const curf_image_grid* grid,
                                                 const DLTensor* image,
                                                 double range_spacing_m,
                                                 double range_origin_m,
                                                 double phase_reference_frequency_hz,
                                                 const curf_backprojection_config* config,
                                                 cudaStream_t stream,
                                                 curf_error* error);

/** @brief Configured formation on explicit points.
 * Explicit Tx/Rx supports direct_fp64. The configured graph lifetime rules also apply
 * to borrowed XYZ points. Their values may change at the recorded address between replays.
 */
CURF_API curf_status curf_backproject_points_configured(const DLTensor* profiles,
                                                        const DLTensor* tx_or_center,
                                                        const DLTensor* rx,
                                                        const DLTensor* references,
                                                        const DLTensor* weights,
                                                        const DLTensor* points,
                                                        const curf_coordinate_frame* frame,
                                                        const DLTensor* image,
                                                        double spacing,
                                                        double origin,
                                                        double frequency,
                                                        const curf_backprojection_config* config,
                                                        cudaStream_t stream,
                                                        curf_error* error);

/**
 * @brief Form a fresh image at explicit real geometry-precision points[H,W,3].
 *
 * Shapes, weights, sampling and backend arithmetic match curf_backproject. The frame must
 * describe the same Cartesian coordinates as positions and references. Payloads are borrowed
 * through GPU completion. Positive injective strides and byte offsets are supported. Finite
 * point values and backend approximation domains are caller preconditions.
 * @param[in] profiles Borrowed complex [P,K] range profiles in sample precision.
 * @param[in] positions Borrowed real [P,3] antenna positions in geometry precision, in metres.
 * @param[in] references Borrowed real [P,3] phase-reference positions in geometry precision, in
 * metres.
 * @param[in] weights Optional real [P] aperture weights in sample precision; null selects unit
 * weights.
 * @param[in] sample_points Real [H,W,3] Cartesian points in geometry precision, in metres.
 * @param[in] frame Cartesian frame metadata shared by points, trajectory and references.
 * @param[out] image Caller-owned complex image payload; descriptor metadata remains read-only.
 * @param[in] range_spacing_m Positive profile-bin spacing in metres.
 * @param[in] range_origin_m Differential range represented by profile bin zero, in metres.
 * @param[in] phase_reference_frequency_hz Matching carrier/reference frequency in hertz.
 * @param[in] backend Explicit strategy selector; no implicit fallback.
 * @param[in] stream Borrowed CUDA execution stream.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_backproject_points(const DLTensor* profiles,
                                             const DLTensor* positions,
                                             const DLTensor* references,
                                             const DLTensor* weights,
                                             const DLTensor* sample_points,
                                             const curf_coordinate_frame* frame,
                                             const DLTensor* image,
                                             double range_spacing_m,
                                             double range_origin_m,
                                             double phase_reference_frequency_hz,
                                             curf_backprojection_backend backend,
                                             cudaStream_t stream,
                                             curf_error* error);

/** @brief Form a fresh effective-centre image with explicit MatX controls.
 * Same geometry and sampling contract as curf_backproject.
 */
CURF_API curf_status curf_backproject_with_midpoint_options(const DLTensor* profiles,
                                                            const DLTensor* positions,
                                                            const DLTensor* references,
                                                            const DLTensor* weights,
                                                            const curf_image_grid* grid,
                                                            const DLTensor* image,
                                                            double spacing,
                                                            double origin,
                                                            double frequency,
                                                            const curf_midpoint_options* options,
                                                            cudaStream_t stream,
                                                            curf_error* error);

/** @brief Form a fresh effective-centre image with explicit MatX controls.
 * Same geometry and sampling contract as curf_backproject_points.
 */
CURF_API curf_status
curf_backproject_points_with_midpoint_options(const DLTensor* profiles,
                                              const DLTensor* positions,
                                              const DLTensor* references,
                                              const DLTensor* weights,
                                              const DLTensor* points,
                                              const curf_coordinate_frame* frame,
                                              const DLTensor* image,
                                              double spacing,
                                              double origin,
                                              double frequency,
                                              const curf_midpoint_options* options,
                                              cudaStream_t stream,
                                              curf_error* error);

#ifdef __cplusplus
}
#endif
#endif  // CURF_INCLUDE_CURF_SIGNAL_SAR_H_
