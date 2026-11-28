// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Asynchronous allocation-free ECEF/ENU tensor application.
 */
#ifndef CURF_INCLUDE_CURF_COORDINATES_TRANSFORM_DEVICE_H_
#define CURF_INCLUDE_CURF_COORDINATES_TRANSFORM_DEVICE_H_
#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>
#include <stdint.h>

#include "curf/coordinates/transform.h"

#define CURF_TRANSFORM_STATUS_NONFINITE UINT32_C(1)
#define CURF_TRANSFORM_STATUS_OVERFLOW UINT32_C(2)
#ifdef __cplusplus
extern "C" {
#endif
/** @brief Transform positions between complete Cartesian frames, evaluating in double.
 * @details Tensor, status, nonoverlap and capture lifetimes match curf_transform_positions.
 * The relationship already fixes direction. Controls are copied during host submission.
 * @param[in] transform Validated source-to-destination relationship.
 * @param[in] input Borrowed real float32/64 positions in source metres, final extent three.
 * @param[out] output Disjoint matching destination array, independent float32/64 precision.
 * @param[out] numerical_status Mandatory disjoint uint32 device scalar, cleared per call.
 * @param[in] stream Borrowed CUDA stream.
 * @param[out] error Optional disjoint submission diagnostic.
 */
CURF_API curf_status curf_cartesian_transform_positions(const curf_cartesian_transform* transform,
                                                        const DLTensor* input,
                                                        const DLTensor* output,
                                                        const DLTensor* numerical_status,
                                                        cudaStream_t stream,
                                                        curf_error* error);
/** @brief Rotate vectors only; all tensor, status and lifetime rules match positions. */
CURF_API curf_status curf_cartesian_transform_vectors(const curf_cartesian_transform* transform,
                                                      const DLTensor* input,
                                                      const DLTensor* output,
                                                      const DLTensor* numerical_status,
                                                      cudaStream_t stream,
                                                      curf_error* error);

/** @brief Transform real float32/64 Cartesian position arrays, evaluating in double.
 * @details Shapes must match, rank 1..8 with final extent 3, positive injective strides and
 * supported CUDA-accessible storage. Input/output precisions are independent. All payloads,
 * status and host transform storage must be disjoint. No allocation, transfer or synchronization.
 * A uint32 rank-zero or [1] status is mandatory and cleared each call. Nonfinite input/result
 * sets NONFINITE, finite output narrowing overflow sets OVERFLOW; either zeros that entire triple.
 * Inspect status after completion before consuming results. Float ECEF input has already lost
 * precision: subtraction is double but cannot recover those bits. Controls are copied into
 * graph nodes, allowing the host transform to die after recording. Payloads/context survive
 * GPU completion and graph retirement. A changed transform requires recapture.
 * @param[in] transform Validated immutable host transform; copied during submission.
 * @param[in] input Borrowed real Cartesian positions, final axis XYZ or ENU, in metres.
 * @param[out] output Disjoint caller-owned transformed positions.
 * @param[out] numerical_status Disjoint uint32 device status scalar.
 * @param[in] direction ECEF_TO_ENU or ENU_TO_ECEF.
 * @param[in] stream Borrowed CUDA stream.
 * @param[out] error Optional disjoint host submission diagnostic.
 */
CURF_API curf_status curf_transform_positions(const curf_ecef_enu_transform* transform,
                                              const DLTensor* input,
                                              const DLTensor* output,
                                              const DLTensor* numerical_status,
                                              curf_transform_direction direction,
                                              cudaStream_t stream,
                                              curf_error* error);
/** @brief Rotate vectors/displacements without translating; tensor contract matches positions.
 * @param[in] transform Validated immutable host transform.
 * @param[in] input Borrowed real vectors, in unchanged units.
 * @param[out] output Disjoint caller-owned rotated vectors.
 * @param[out] numerical_status Disjoint uint32 device status scalar.
 * @param[in] direction ECEF_TO_ENU or ENU_TO_ECEF.
 * @param[in] stream Borrowed CUDA stream.
 * @param[out] error Optional disjoint host diagnostic.
 */
CURF_API curf_status curf_transform_vectors(const curf_ecef_enu_transform* transform,
                                            const DLTensor* input,
                                            const DLTensor* output,
                                            const DLTensor* numerical_status,
                                            curf_transform_direction direction,
                                            cudaStream_t stream,
                                            curf_error* error);
#ifdef __cplusplus
}
#endif
#endif  // CURF_INCLUDE_CURF_COORDINATES_TRANSFORM_DEVICE_H_
