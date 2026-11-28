// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Checked Hermitian covariance eigensystems and standalone EFT.
 *
 * Numerical and collection outcomes are device uint32 tensors. Scalar item
 * roles have rank zero. With valid_rows, the last leading dimension is row
 * capacity N and row_count_status follows the shared row-count contract.
 */
#ifndef CURF_SIGNAL_EIGENSYSTEM_H_
#define CURF_SIGNAL_EIGENSYSTEM_H_

#include "curf/signal/conditioning.h"

/** @brief Numerical item outcome for Hermitian decomposition. */
typedef uint32_t curf_eigensystem_status;
/** @brief Numerical item outcome for EFT source-count estimation. */
typedef uint32_t curf_eft_status;

#define CURF_EIGENSYSTEM_SUCCESS UINT32_C(0)         ///< Valid eigenpair payload.
#define CURF_EIGENSYSTEM_INACTIVE UINT32_C(1)        ///< Row is outside its valid count.
#define CURF_EIGENSYSTEM_INVALID_MATRIX UINT32_C(2)  ///< Nonfinite or non-Hermitian input.
#define CURF_EIGENSYSTEM_NO_CONVERGENCE UINT32_C(3)  ///< Solver did not converge.
/** @brief Invalid solver result or item info. */
#define CURF_EIGENSYSTEM_BACKEND_ITEM_FAILURE UINT32_C(4)

#define CURF_EFT_SUCCESS UINT32_C(0)             ///< Valid source count, including zero.
#define CURF_EFT_INACTIVE UINT32_C(1)            ///< Row is outside its valid count.
#define CURF_EFT_NO_VALID_LOOKS UINT32_C(2)      ///< Zero usable looks.
#define CURF_EFT_INSUFFICIENT_LOOKS UINT32_C(3)  ///< Fewer usable looks than channels.
#define CURF_EFT_INVALID_LOOK_COUNT UINT32_C(4)  ///< Negative device look count.
/** @brief Nonpositive, nonfinite or unsorted spectrum. */
#define CURF_EFT_INVALID_SPECTRUM UINT32_C(5)
#define CURF_EFT_UNSUPPORTED_MODEL UINT32_C(6)  ///< Channel extent cannot support the model.

#define CURF_EIGENSYSTEM_HAS_EIGENVECTORS UINT32_C(2)  ///< Eigenvector requirements are present.
#define CURF_EFT_DEFAULT_PFA 0.01                      ///< Default target trial false-alarm rate.
#define CURF_EFT_DEFAULT_MAX_SOURCES INT32_C(4)        ///< Default upper source bound.
#define CURF_EFT_DEFAULT_MIN_SOURCES INT32_C(0)        ///< Default lower source bound.

/** Shapes follow record order, skipping absent optional records. */
typedef struct curf_eigensystem_requirements {
  curf_tensor_requirements eigenvalues, eigenvectors, status, row_count_status;
  uint32_t flags;
} curf_eigensystem_requirements;

/** Shapes follow record order, with row_count_status present when flagged. */
typedef struct curf_eft_requirements {
  curf_tensor_requirements num_sources, status, row_count_status;
  uint32_t flags;
} curf_eft_requirements;

#ifdef __cplusplus
extern "C" {
#endif

/** Decompose finite Hermitian (..., C, C) covariance into ascending real
 * (..., C) eigenvalues and optional orthonormal complex eigenvector columns.
 * Supply matching triangles. The lower triangle is passed to the solver after
 * validation. Non-success items write zero payloads. Status is uint32 (...).
 * A null eigenvectors argument selects values-only computation.
 * This operation is eager-only. A nonempty solve waits for the supplied stream.
 * @param covariance Borrowed complex covariance matrices.
 * @param valid_rows Optional collection counts.
 * @param eigenvalues Writable real eigenvalues.
 * @param eigenvectors Optional writable complex eigenvector matrices.
 * @param status Writable device item outcomes.
 * @param row_count_status Writable collection status, required with valid_rows.
 * @param stream CUDA stream owning all work.
 * @param error Optional diagnostic for call-level failure.
 */
CURF_API curf_status curf_covariance_eigendecompose(const DLTensor* covariance,
                                                    const DLTensor* valid_rows,
                                                    const DLTensor* eigenvalues,
                                                    const DLTensor* eigenvectors,
                                                    const DLTensor* status,
                                                    const DLTensor* row_count_status,
                                                    cudaStream_t stream,
                                                    curf_error* error);

/** @brief Query output shapes and compact bytes using host metadata only.
 * @param covariance Covariance descriptor.
 * @param valid_rows Optional row-count descriptor.
 * @param eigenvectors Set to one to include eigenvector storage, or zero to omit it.
 * @param result Writable requirements record.
 * @param shapes Optional concatenated output shape storage.
 * @param capacity Number of int64 elements available in shapes.
 * @param error Optional call diagnostic.
 */
CURF_API curf_status
curf_covariance_eigendecompose_requirements(const DLTensor* covariance,
                                            const DLTensor* valid_rows,
                                            uint8_t eigenvectors,
                                            curf_eigensystem_requirements* result,
                                            int64_t* shapes,
                                            uint64_t capacity,
                                            curf_error* error);

/** Estimate int32 source counts from ascending real (..., C) eigenvalues and
 * per-item int64 usable look counts. A zero count is an estimate only on
 * CURF_EFT_SUCCESS. Status is uint32 (...).
 * @param eigenvalues Borrowed real ascending spectra.
 * @param valid_look_counts Per-item int64 usable looks.
 * @param valid_rows Optional collection counts.
 * @param num_sources Writable int32 estimated counts.
 * @param status Writable device item outcomes.
 * @param row_count_status Writable collection status, required with valid_rows.
 * @param pfa Target false-alarm probability in (0, 1).
 * @param max_sources Positive upper source bound.
 * @param min_sources Nonnegative lower bound applied to successful estimates.
 * @param stream CUDA stream owning all work.
 * @param error Optional call diagnostic.
 */
CURF_API curf_status curf_estimate_num_sources_eft(const DLTensor* eigenvalues,
                                                   const DLTensor* valid_look_counts,
                                                   const DLTensor* valid_rows,
                                                   const DLTensor* num_sources,
                                                   const DLTensor* status,
                                                   const DLTensor* row_count_status,
                                                   double pfa,
                                                   int32_t max_sources,
                                                   int32_t min_sources,
                                                   cudaStream_t stream,
                                                   curf_error* error);

/** @brief Uniform usable-look-count form.
 * @param eigenvalues Borrowed real ascending spectra.
 * @param valid_look_count Nonnegative number of usable looks in every active item.
 * @param valid_rows Optional collection counts.
 * @param num_sources Writable int32 estimated counts.
 * @param status Writable device item outcomes.
 * @param row_count_status Writable collection status, required with valid_rows.
 * @param pfa Target false-alarm probability in (0, 1).
 * @param max_sources Positive upper source bound.
 * @param min_sources Nonnegative lower bound applied to successful estimates.
 * @param stream CUDA stream owning all work.
 * @param error Optional call diagnostic.
 */
CURF_API curf_status curf_estimate_num_sources_eft_uniform(const DLTensor* eigenvalues,
                                                           int64_t valid_look_count,
                                                           const DLTensor* valid_rows,
                                                           const DLTensor* num_sources,
                                                           const DLTensor* status,
                                                           const DLTensor* row_count_status,
                                                           double pfa,
                                                           int32_t max_sources,
                                                           int32_t min_sources,
                                                           cudaStream_t stream,
                                                           curf_error* error);

/** Query output shapes and compact bytes using host metadata only. A null
 * valid_look_counts descriptor selects the uniform valid_look_count.
 * @param eigenvalues Eigenvalue descriptor.
 * @param valid_look_counts Optional device look-count descriptor.
 * @param valid_look_count Uniform usable looks when valid_look_counts is null.
 * @param valid_rows Optional row-count descriptor.
 * @param pfa Target false-alarm probability in (0, 1).
 * @param max_sources Positive upper source bound.
 * @param min_sources Nonnegative lower source bound.
 * @param result Writable requirements record.
 * @param shapes Optional concatenated output shape storage.
 * @param capacity Number of int64 elements available in shapes.
 * @param error Optional call diagnostic.
 */
CURF_API curf_status curf_estimate_num_sources_eft_requirements(const DLTensor* eigenvalues,
                                                                const DLTensor* valid_look_counts,
                                                                int64_t valid_look_count,
                                                                const DLTensor* valid_rows,
                                                                double pfa,
                                                                int32_t max_sources,
                                                                int32_t min_sources,
                                                                curf_eft_requirements* result,
                                                                int64_t* shapes,
                                                                uint64_t capacity,
                                                                curf_error* error);

#ifdef __cplusplus
}
#endif
#endif
