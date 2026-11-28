// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Selective phase-gradient autofocus and independent device diagnostics.
 */
#ifndef CURF_INCLUDE_CURF_SIGNAL_AUTOFOCUS_H_
#define CURF_INCLUDE_CURF_SIGNAL_AUTOFOCUS_H_

#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>
#include <stdint.h>

#include "curf/error.h"
#include "curf/export.h"
#include "curf/requirements.h"

/** @brief Numerical outcome, independent of host/CUDA submission status. */
typedef int32_t curf_pga_termination;
#define CURF_PGA_CONVERGED INT32_C(0)
#define CURF_PGA_BUDGET_EXHAUSTED INT32_C(1)
#define CURF_PGA_REFUSED_SHARPNESS INT32_C(2)
#define CURF_PGA_REFUSED_SCATTERERS INT32_C(3)
#define CURF_PGA_REFUSED_MAX_CORRECTION INT32_C(4)
#define CURF_PGA_STOPPED_SCATTERERS INT32_C(5)

/** @brief Compact allocation metadata for every optional PGA output. */
typedef struct curf_pga_requirements {
  curf_tensor_requirements corrected_image;  ///< Same complex dtype and shape as input.
  curf_tensor_requirements phase_error;      ///< Real sample component precision, azimuth length.
  curf_tensor_requirements sharpness;        ///< Float64 trace with max_iterations+1 entries.
  curf_tensor_requirements termination;      ///< Int32 scalar using curf_pga_termination values.
  curf_tensor_requirements accepted_iterations;  ///< Int32 scalar counting retained steps.
} curf_pga_requirements;

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Estimate azimuth phase error and optionally correct its formed estimation image.
 *
 * Input is one complex64/128 [H,W] image with an explicitly conjugate azimuth axis (0 or 1).
 * At least corrected_image or phase_error is required. Null pointers omit other outputs.
 * Phase is an unwrapped real vector of azimuth length in sample component precision; its
 * conjugate FFT order is k(q)=(A-1-q+ceil(A/2)) mod A, without negation. This is not an
 * image-pixel phase field; the caller establishes physical pulse mapping before subtraction.
 * Sharpness is float64 [max_iterations+1]; termination and accepted_iterations are int32
 * rank-zero or length-one device scalars. Trace entry zero is the original sum(abs(pixel)^4); the
 * tail repeats the last retained value. A complete refusal passes the image through and emits zero
 * phase.
 *
 * max_iterations is 1..INT32_MAX, window_fraction is finite in (0,1], num_scatterers is positive,
 * and max_phase_span_rad is positive finite or +infinity. Source-compatible starting controls
 * are 8, 0.5, 16, +infinity; they are not universally optimal. Eligibility is peak power strictly
 * greater than ten times its row mean; the brightest requested eligible rows are retained.
 *
 * Extreme finite amplitudes are conditioned by a power of two for estimation. Corrected image
 * values and float64 sharpness are restored to original units. Nonfinite inputs are invalid;
 * unrepresentable requested outputs return NOT_SUPPORTED before publication.
 *
 * Positive injective strides/offsets are supported. Exact corrected-image/input aliasing is
 * permitted; other output overlap is rejected. Input components must be finite. Requested
 * original-unit sharpness must fit float64; representable subnormals are supported, while
 * nonzero loss to zero is refused. Host decisions synchronize repeatedly; this operation runs
 * outside capture. All borrowed payloads and the CUDA context survive completion. GPU failures can
 * partially modify outputs; success does not certify geolocation or removal of affine phase.
 * @param[in] image Borrowed complex rank-two image to autofocus.
 * @param[out] corrected_image Optional corrected complex image payload, matching input shape/dtype.
 * @param[out] phase_error Optional caller-owned real azimuth phase-error vector in radians.
 * @param[out] sharpness Optional float64 trace of sum |image|^4, with max_iterations+1 entries.
 * @param[out] termination Optional int32 device scalar receiving the numerical termination reason.
 * @param[out] accepted_iterations Optional int32 device scalar receiving the accepted step count.
 * @param[in] azimuth_axis Axis of the conjugate estimation coordinate, zero or one.
 * @param[in] max_iterations Positive iteration limit; also determines trace capacity.
 * @param[in] window_fraction Initial image-support fraction in (0,1].
 * @param[in] num_scatterers Positive number of eligible bright rows requested.
 * @param[in] max_phase_span_rad Positive phase-span limit in radians, or positive infinity.
 * @param[in] stream Borrowed CUDA execution stream.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_pga_autofocus(const DLTensor* image,
                                        const DLTensor* corrected_image,
                                        const DLTensor* phase_error,
                                        const DLTensor* sharpness,
                                        const DLTensor* termination,
                                        const DLTensor* accepted_iterations,
                                        int32_t azimuth_axis,
                                        int64_t max_iterations,
                                        double window_fraction,
                                        int64_t num_scatterers,
                                        double max_phase_span_rad,
                                        cudaStream_t stream,
                                        curf_error* error);

/**
 * @brief Query all optional PGA output storage from image metadata, with no payload/CUDA access.
 *
 * Shape storage contains H,W,A,max_iterations+1 in that order, including when only some outputs
 * will be requested. NULL/zero queries only the fixed record; otherwise capacity must cover four
 * int64 elements. Failure preserves the record and shape storage. Writable metadata must be
 * disjoint from input metadata; diagnostics must be disjoint from all metadata.
 * @param[in] image Borrowed complex rank-two image to autofocus.
 * @param[out] requirements Caller-owned sizing record; unchanged on validation failure.
 * @param[out] shape_storage Caller-owned shape output, measured in int64 elements.
 * @param[in] shape_capacity Capacity of shape_storage in int64 elements.
 * @param[in] azimuth_axis Axis of the conjugate estimation coordinate, zero or one.
 * @param[in] max_iterations Positive iteration limit; also determines trace capacity.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_pga_autofocus_requirements(const DLTensor* image,
                                                     curf_pga_requirements* requirements,
                                                     int64_t* shape_storage,
                                                     uint64_t shape_capacity,
                                                     int32_t azimuth_axis,
                                                     int64_t max_iterations,
                                                     curf_error* error);
#ifdef __cplusplus
}
#endif
#endif  // CURF_INCLUDE_CURF_SIGNAL_AUTOFOCUS_H_
