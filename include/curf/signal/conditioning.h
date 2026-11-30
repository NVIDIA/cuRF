// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Axis-local supplied window and known-phase application.
 */
#ifndef CURF_INCLUDE_CURF_SIGNAL_CONDITIONING_H_
#define CURF_INCLUDE_CURF_SIGNAL_CONDITIONING_H_

#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>
#include <stdint.h>

#include "curf/error.h"
#include "curf/export.h"
#include "curf/requirements.h"
#include "curf/signal/window.h"

/** @brief Explicit sign of the supplied phase in exp(sign*i*phase). */
typedef int32_t curf_phase_sign;
#define CURF_PHASE_ADD INT32_C(1)
#define CURF_PHASE_SUBTRACT (-INT32_C(1))

/** @brief Per-call numerical denominator flags stored in a uint32 device scalar. */
typedef uint32_t curf_window_status;
#define CURF_WINDOW_STATUS_SUCCESS UINT32_C(0)
#define CURF_WINDOW_STATUS_NONFINITE_DENOMINATOR UINT32_C(1)
#define CURF_WINDOW_STATUS_ZERO_DENOMINATOR UINT32_C(2)
#define CURF_WINDOW_STATUS_OUTPUT_OVERFLOW UINT32_C(4)

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Multiply real/complex float32/64 samples by supplied real taps along one axis.
 *
 * Output matches input shape/dtype. Taps use sample component precision and match the selected
 * axis, broadcasting across other axes. No normalization is applied. The initial profile admits
 * ranks one through eight, negative axes, positive injective strides and byte offsets. Exact
 * primary aliasing is allowed; output must be disjoint from taps and from partial input views.
 * Empty views are supported. Captured payloads/context survive graph retirement; serialize shared
 * use.
 * @param[in] input Borrowed input sample view; shape and dtype are preserved in the result.
 * @param[in] coefficients Borrowed real tap vector in sample component precision.
 * @param[out] output Caller-owned output payload; descriptor metadata is read-only.
 * @param[in] axis Axis to transform; negative indices count from the final dimension.
 * @param[in] stream Borrowed CUDA execution stream.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_apply_window(const DLTensor* input,
                                       const DLTensor* coefficients,
                                       const DLTensor* output,
                                       int32_t axis,
                                       cudaStream_t stream,
                                       curf_error* error);

/**
 * @brief Multiply complex samples by exp(+i*phase) or exp(-i*phase) along an explicit axis.
 *
 * Phase is a real vector in radians using sample component precision. Shape, layout, alias and
 * lifetime rules match apply_window. This estimates nothing and performs no phase resampling,
 * geometry conversion or automatic SAR sign choice. Output must be disjoint from the phase
 * vector. Host success reports submission; callers observe CUDA completion separately.
 * @param[in] input Borrowed input sample view; shape and dtype are preserved in the result.
 * @param[in] phase_radians Borrowed real phase vector in radians, matching the selected sample
 * axis.
 * @param[out] output Caller-owned output payload; descriptor metadata is read-only.
 * @param[in] axis Axis to transform; negative indices count from the final dimension.
 * @param[in] sign ADD applies exp(+i*phase); SUBTRACT applies exp(-i*phase).
 * @param[in] stream Borrowed CUDA execution stream.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_apply_phase(const DLTensor* input,
                                      const DLTensor* phase_radians,
                                      const DLTensor* output,
                                      int32_t axis,
                                      curf_phase_sign sign,
                                      cudaStream_t stream,
                                      curf_error* error);

/**
 * @brief Explicitly normalize supplied real taps, or copy them unchanged.
 *
 * Coherent gain computes L*w/sum(w) using double reduction. Optional status is uint32 rank-zero
 * or length-one storage. NONE copies and clears any supplied status. Nonfinite/zero sums or
 * unrepresentable normalized values set flags and write zero placeholders for the whole output;
 * affected
 * output is invalid and must be discarded. No host readback converts a value failure into an
 * exception. Exact primary aliasing is supported; status must be disjoint. L must be positive.
 * Captured reduction scratch is graph-owned. Payloads/context survive graph retirement.
 * @param[in] coefficients Borrowed real tap vector in sample component precision.
 * @param[out] output Caller-owned output payload; descriptor metadata is read-only.
 * @param[out] device_status Optional uint32 device scalar or [1] view receiving numerical status
 * bits.
 * @param[in] normalization Explicit normalization policy.
 * @param[in] stream Borrowed CUDA execution stream.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_normalize_window(const DLTensor* coefficients,
                                           const DLTensor* output,
                                           const DLTensor* device_status,
                                           curf_window_normalization normalization,
                                           cudaStream_t stream,
                                           curf_error* error);

/**
 * @brief Query output and required numerical-status storage without reading payloads or CUDA.
 *
 * Uses the two-pass primary shape-storage protocol. Coherent gain describes an optional uint32
 * scalar; NONE marks status absent. Failure preserves the entire result and shape storage.
 * @param[in] coefficients Borrowed real tap vector in sample component precision.
 * @param[out] requirements Caller-owned sizing record; unchanged on validation failure.
 * @param[out] shape_storage Caller-owned shape output, measured in int64 elements.
 * @param[in] shape_capacity Capacity of shape_storage in int64 elements.
 * @param[in] normalization Explicit normalization policy.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_normalize_window_requirements(const DLTensor* coefficients,
                                                        curf_processing_requirements* requirements,
                                                        int64_t* shape_storage,
                                                        uint64_t shape_capacity,
                                                        curf_window_normalization normalization,
                                                        curf_error* error);

/**
 * @brief Conjugate complex float/double samples without changing shape or scale.
 * Arbitrary-rank separated-positive-stride views and exact primary alias are supported.
 * F1 conjugate/dechirp/gains/power/clutter layouts follow the sufficient stride rule
 * documented by curf_windowed_spectrum and docs/reference/core/tensors.md. This is
 * narrower than general injectivity; metadata-only requirements preflight input views.
 * Partial overlap is rejected. Host success reports submission, not completion.
 */
CURF_API curf_status curf_conjugate(const DLTensor* input,
                                    const DLTensor* output,
                                    cudaStream_t stream,
                                    curf_error* error);

/**
 * @brief Multiply samples by the conjugate of an explicit complex reference vector.
 * Reference precision and length match the selected axis. Negative axes count
 * from the end. No amplitude normalization or physical interpretation is applied.
 * Shape/layout rules match conjugate. Output must be disjoint from the reference.
 */
CURF_API curf_status curf_dechirp(const DLTensor* input,
                                  const DLTensor* reference,
                                  const DLTensor* output,
                                  int32_t axis,
                                  cudaStream_t stream,
                                  curf_error* error);

/**
 * @brief Multiply samples by supplied complex correction multipliers along an axis.
 * Gains are not measured errors to invert. Shape/layout/alias rules match dechirp.
 * This dense form processes every row; it does not validate sparse active counts.
 */
CURF_API curf_status curf_apply_channel_gains(const DLTensor* input,
                                              const DLTensor* gains,
                                              const DLTensor* output,
                                              int32_t channel_axis,
                                              cudaStream_t stream,
                                              curf_error* error);

/** @brief Per-collection int64 active-row count validation flags. */
#define CURF_ROW_COUNT_STATUS_SUCCESS UINT32_C(0)
#define CURF_ROW_COUNT_STATUS_INVALID_COUNT UINT32_C(1)
/**
 * @brief Apply supplied gains only to active rows, preserving row positions and counts.
 * channel_axis must follow row_axis. int64 counts and uint32 status have exactly
 * the prefix shape preceding row_axis; unbatched roles may be scalar or [1].
 * Each call refreshes status. Invalid counts outside [0, capacity] flag and zero
 * the whole collection without reading its samples. Inactive output rows are zero
 * without reading their samples/gains. Exact primary alias is permitted. Status,
 * gains and counts must be disjoint from writable storage. No CPU count readback.
 */
CURF_API curf_status curf_apply_channel_gains_counted(const DLTensor* input,
                                                      const DLTensor* gains,
                                                      const DLTensor* valid_rows,
                                                      const DLTensor* output,
                                                      const DLTensor* row_count_status,
                                                      int32_t channel_axis,
                                                      int32_t row_axis,
                                                      cudaStream_t stream,
                                                      curf_error* error);

/**
 * @brief Compute abs(input)^2, optionally summing and removing explicitly selected axes.
 * Complex float/double input maps to real component precision. No axes preserves shape;
 * all axes produces a rank-zero scalar. No averaging, scale correction or look inference.
 * Positive-strided arbitrary-rank views are supported. Input/output must be disjoint.
 * Empty reductions sum to zero. Nonfinite numerical values are not repaired.
 */
CURF_API curf_status curf_power(const DLTensor* input,
                                const DLTensor* output,
                                const int32_t* integration_axes,
                                uint64_t axis_count,
                                cudaStream_t stream,
                                curf_error* error);
/** @brief Metadata-only power sizing; duplicate/invalid axes fail without output publication. */
CURF_API curf_status curf_power_requirements(const DLTensor* input,
                                             const int32_t* integration_axes,
                                             uint64_t axis_count,
                                             curf_tensor_requirements* output,
                                             int64_t* shape_storage,
                                             uint64_t shape_capacity,
                                             curf_error* error);

/** @brief Explicit axis-local clutter filtering; no hidden analysis-window multiplication. */
typedef uint32_t curf_clutter_method;
#define CURF_CLUTTER_NONE UINT32_C(1)
#define CURF_CLUTTER_MEAN_SUBTRACTION UINT32_C(2)
#define CURF_CLUTTER_SINGLE_DELAY UINT32_C(3)
#define CURF_CLUTTER_DOUBLE_DELAY UINT32_C(4)
#define CURF_CLUTTER_DOUBLE_DELAY_PRESERVE_LENGTH UINT32_C(5)
/**
 * @brief Copy, subtract a mean, or apply first/second finite differences along an explicit axis.
 * Weighted mean is x - sum(w*x)/sum(w), preserving supplied coefficient scale and output length.
 * Its required uint32 scalar status uses WindowStatus denominator bits 1/2; invalid denominators
 * zero the whole output as invalid placeholders. Uniform mean needs no status. Any supplied
 * status is refreshed every call. No host numerical readback. Positive-strided arbitrary rank,
 * float/double real/complex samples; supplied real weights match the original selected extent.
 * Cropped delay outputs lose one/two samples. PRESERVE_LENGTH keeps the input extent,
 * uses one-sided first differences at the endpoints (x[1] - x[0] and x[L-1] - x[L-2]),
 * and requires at least two samples. For complex input its interior uses complex
 * multiplication by (2, 0), preserving cross terms for nonfinite values. The
 * length-reducing double delay scales the real and imaginary components independently.
 * Only NONE permits exact primary aliasing. Partial overlap,
 * output/weight overlap and status/numerical overlap are rejected. Non-mean methods do not read
 * weight payloads. Status reports denominator validity, not sample/output finiteness.
 */
CURF_API curf_status curf_suppress_clutter(const DLTensor* input,
                                           const DLTensor* weights,
                                           const DLTensor* output,
                                           const DLTensor* device_status,
                                           int32_t axis,
                                           curf_clutter_method method,
                                           cudaStream_t stream,
                                           curf_error* error);
/** @brief Metadata-only sizing with required scalar status for supplied weighted projection. */
CURF_API curf_status curf_suppress_clutter_requirements(const DLTensor* input,
                                                        const DLTensor* weights,
                                                        curf_processing_requirements* output,
                                                        int64_t* shape_storage,
                                                        uint64_t shape_capacity,
                                                        int32_t axis,
                                                        curf_clutter_method method,
                                                        curf_error* error);

#ifdef __cplusplus
}
#endif
#endif  // CURF_INCLUDE_CURF_SIGNAL_CONDITIONING_H_
