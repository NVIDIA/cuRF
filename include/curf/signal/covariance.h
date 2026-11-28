// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Checked CUDA covariance estimation and spatial conditioning.
 *
 * Execution borrows DLPack complex64/complex128 tensors. Primary input and
 * output must be disjoint. Positive separated strides and aligned byte offsets
 * are supported. Keep payloads live through stream completion or graph replay.
 * With valid_rows, the final leading axis is row capacity N, and each uint32
 * row_status reports the corresponding int64 count. Scalar and [1] forms both
 * describe a single collection. An invalid count or inactive row produces
 * zero padding without reading input payload. Status is still written at N=0.
 * @see curf_processing_requirements
 */

#ifndef CURF_SIGNAL_COVARIANCE_H_
#define CURF_SIGNAL_COVARIANCE_H_

#include "curf/coordinates/array_geometry.h"
#include "curf/signal/conditioning.h"

/** Shapes are concatenated in output, look_counts, row_status order.
 * Optional records are present only when their flags are set. Scalars have rank zero. */
typedef struct curf_covariance_requirements_result {
  curf_tensor_requirements output;       ///< Covariance allocation requirements.
  curf_tensor_requirements look_counts;  ///< Usable int64 looks per independent item.
  curf_tensor_requirements row_status;   ///< uint32 validation status per collection.
  uint32_t flags;                        ///< Presence bits for the optional records.
} curf_covariance_requirements_result;

/** @brief The look_counts requirements and shape are present. */
#define CURF_COVARIANCE_HAS_LOOK_COUNTS UINT32_C(2)

#ifdef __cplusplus
extern "C" {
#endif

/** Form the uncentered Hermitian second moment of (..., C, K) snapshots.
 * A common-look uint8/bool mask requires int64 look_counts. A valid_rows
 * input requires uint32 row_status. Inactive and rejected rows write zeros.
 * Output is (..., C, C). Mask is (..., K) and look_counts is (...).
 * An active item with no usable looks writes a zero matrix and zero count.
 * The eager compact route can use cuBLASLt. Captured calls use tiled CUDA.
 * @see curf_covariance_requirements
 */
CURF_API curf_status curf_covariance(const DLTensor* input,
                                     const DLTensor* mask,
                                     const DLTensor* valid_rows,
                                     const DLTensor* output,
                                     const DLTensor* look_counts,
                                     const DLTensor* row_status,
                                     cudaStream_t stream,
                                     curf_error* error);

/** @brief Average covariance blocks over a filled ULA or URA.
 * Supply one subarray count per classified aperture axis. Count S on extent M
 * produces M - S + 1 output channels on that axis. Output follows canonical
 * reference-subarray order, including when every count is one. Set
 * forward_backward to 1 to include conjugated mirrored contributions.
 * A noncanonical channel map larger than 256 entries requires eager staging.
 * @see curf_spatial_smoothing_requirements
 */
CURF_API curf_status curf_spatial_smoothing(const DLTensor* input,
                                            curf_array_view array,
                                            const DLTensor* valid_rows,
                                            const DLTensor* output,
                                            const DLTensor* row_status,
                                            const int64_t* subarray_counts,
                                            uint64_t axis_count,
                                            uint8_t forward_backward,
                                            cudaStream_t stream,
                                            curf_error* error);

/** @brief Average a covariance with its conjugated mirror in caller channel order.
 * Each array channel must have a unique reciprocal reflection partner.
 * A mirror map larger than 256 entries requires eager staging.
 * @see curf_forward_backward_average_requirements
 */
CURF_API curf_status curf_forward_backward_average(const DLTensor* input,
                                                   curf_array_view array,
                                                   const DLTensor* valid_rows,
                                                   const DLTensor* output,
                                                   const DLTensor* row_status,
                                                   cudaStream_t stream,
                                                   curf_error* error);

/** @brief Add finite nonnegative delta to the real diagonal.
 * The scalar must fit the component precision of the covariance.
 * @see curf_diagonal_load_absolute_requirements
 */
CURF_API curf_status curf_diagonal_load_absolute(const DLTensor* input,
                                                 const DLTensor* valid_rows,
                                                 const DLTensor* output,
                                                 const DLTensor* row_status,
                                                 double delta,
                                                 cudaStream_t stream,
                                                 curf_error* error);

/** @brief Add alpha times the mean real diagonal to every diagonal entry.
 * Alpha must be finite, nonnegative, and fit the component precision.
 * A zero-power covariance receives zero load.
 * @see curf_diagonal_load_relative_requirements
 */
CURF_API curf_status curf_diagonal_load_relative(const DLTensor* input,
                                                 const DLTensor* valid_rows,
                                                 const DLTensor* output,
                                                 const DLTensor* row_status,
                                                 double alpha,
                                                 cudaStream_t stream,
                                                 curf_error* error);

/** @brief Query covariance and side-output sizes using host metadata only.
 * A mask requires look-count storage. Set report_look_counts to 1 to also
 * request that storage without a mask. The shape buffer concatenates only
 * the records indicated by the presence flags.
 * @see curf_covariance
 */
CURF_API curf_status curf_covariance_requirements(const DLTensor* input,
                                                  const DLTensor* mask,
                                                  uint8_t report_look_counts,
                                                  const DLTensor* valid_rows,
                                                  curf_covariance_requirements_result* result,
                                                  int64_t* shapes,
                                                  uint64_t shape_capacity,
                                                  curf_error* error);

/** @brief Query the output size and the matching canonical reference aperture.
 * The shape buffer contains the covariance shape followed by any collection
 * status shape. Supply positions and position_capacity to copy the reference
 * subarray, or pass NULL and zero for a size-only call. The channels and
 * nominal_multiplier outputs are required. The multiplier counts window
 * contributions, including backward contributions when requested.
 * @see curf_spatial_smoothing
 */
CURF_API curf_status curf_spatial_smoothing_requirements(const DLTensor* input,
                                                         curf_array_view array,
                                                         const DLTensor* valid_rows,
                                                         const int64_t* subarray_counts,
                                                         uint64_t axis_count,
                                                         uint8_t forward_backward,
                                                         curf_processing_requirements* result,
                                                         int64_t* shapes,
                                                         uint64_t shape_capacity,
                                                         curf_array_position* positions,
                                                         uint64_t position_capacity,
                                                         uint64_t* channels,
                                                         uint64_t* nominal_multiplier,
                                                         curf_error* error);

/** @brief Query covariance and optional collection status sizes and validate mirror geometry.
 * The optional validation_status shape follows the primary output shape.
 * @see curf_forward_backward_average
 */
CURF_API curf_status
curf_forward_backward_average_requirements(const DLTensor* input,
                                           curf_array_view array,
                                           const DLTensor* valid_rows,
                                           curf_processing_requirements* result,
                                           int64_t* shapes,
                                           uint64_t shape_capacity,
                                           curf_error* error);

/** @brief Validate the absolute load and query covariance and optional collection status sizes.
 * The optional validation_status shape follows the primary output shape.
 * @see curf_diagonal_load_absolute
 */
CURF_API curf_status curf_diagonal_load_absolute_requirements(const DLTensor* input,
                                                              const DLTensor* valid_rows,
                                                              double delta,
                                                              curf_processing_requirements* result,
                                                              int64_t* shapes,
                                                              uint64_t shape_capacity,
                                                              curf_error* error);

/** @brief Validate the relative load and query covariance and optional collection status sizes.
 * The optional validation_status shape follows the primary output shape.
 * @see curf_diagonal_load_relative
 */
CURF_API curf_status curf_diagonal_load_relative_requirements(const DLTensor* input,
                                                              const DLTensor* valid_rows,
                                                              double alpha,
                                                              curf_processing_requirements* result,
                                                              int64_t* shapes,
                                                              uint64_t shape_capacity,
                                                              curf_error* error);

#ifdef __cplusplus
}
#endif
#endif
