// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SIGNAL_SUBSPACE_H_
#define CURF_SIGNAL_SUBSPACE_H_

#include "curf/coordinates/array_geometry.h"
#include "curf/signal/angle_selection.h"
#include "curf/signal/covariance.h"

/** @brief Per-item outcomes. Row-count failures also have their own collection status. */
#define CURF_SUBSPACE_SUCCESS CURF_ANGLE_SELECTION_SUCCESS
#define CURF_SUBSPACE_INACTIVE_ROW CURF_ANGLE_SELECTION_INACTIVE_ROW
#define CURF_SUBSPACE_INVALID_SOURCE_COUNT CURF_ANGLE_SELECTION_INVALID_REQUESTED_COUNT
#define CURF_SUBSPACE_NO_VALID_LOOKS CURF_ANGLE_SELECTION_NO_VALID_LOOKS
#define CURF_SUBSPACE_INVALID_DATA CURF_ANGLE_SELECTION_INVALID_DATA
#define CURF_SUBSPACE_NO_SOLUTION CURF_ANGLE_SELECTION_NO_SOLUTION
#define CURF_SUBSPACE_INCOMPLETE CURF_ANGLE_SELECTION_INCOMPLETE

/** @brief Compact sizing for a spectrum or residual plus its status outputs. */
typedef struct curf_subspace_requirements {
  curf_tensor_requirements output, status, row_count_status;
  uint32_t flags;  ///< CURF_REQUIREMENTS_HAS_VALIDATION_STATUS indicates row_count_status.
} curf_subspace_requirements;

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Evaluate MUSIC using shared unconjugated (Q,C) steering.
 * Consumes ascending eigenvalues and orthonormal eigenvector columns.
 * Spectrum shape is (P...,Q). A zero model emits zero spectrum. Optional uint8
 * direction_validity (Q) excludes directions. source_counts, when supplied, is
 * int32 (P...) and supplies the model instead of the scalar num_sources.
 * With valid_rows, row_count_status is required and inactive rows are zeroed.
 */
CURF_API curf_status curf_music_spectrum_from_eigendecomposition(const DLTensor* eigenvalues,
                                                                 const DLTensor* eigenvectors,
                                                                 const DLTensor* steering,
                                                                 const DLTensor* direction_validity,
                                                                 const DLTensor* valid_rows,
                                                                 int32_t num_sources,
                                                                 const DLTensor* source_counts,
                                                                 const DLTensor* spectrum,
                                                                 const DLTensor* status,
                                                                 const DLTensor* row_count_status,
                                                                 cudaStream_t stream,
                                                                 curf_error* error);

/** @brief Return host-only sizes. Shapes are output, item status, then optional row status. */
CURF_API curf_status
curf_music_spectrum_from_eigendecomposition_requirements(const DLTensor* eigenvalues,
                                                         const DLTensor* eigenvectors,
                                                         const DLTensor* steering,
                                                         const DLTensor* direction_validity,
                                                         const DLTensor* valid_rows,
                                                         int32_t num_sources,
                                                         const DLTensor* source_counts,
                                                         curf_subspace_requirements* result,
                                                         int64_t* shapes,
                                                         uint64_t shape_capacity,
                                                         curf_error* error);

/** @brief Evaluate MUSIC using shared unconjugated (Q,C) steering.
 * Decomposes supplied Hermitian covariance on the caller stream. Eager only.
 * Spectrum shape is (P...,Q). A zero model emits zero spectrum. Optional uint8
 * direction_validity (Q) excludes directions. source_counts, when supplied, is
 * int32 (P...) and supplies the model instead of the scalar num_sources.
 * With valid_rows, row_count_status is required and inactive rows are zeroed.
 */
CURF_API curf_status curf_music_spectrum_from_covariance(const DLTensor* covariance,
                                                         const DLTensor* steering,
                                                         const DLTensor* direction_validity,
                                                         const DLTensor* valid_rows,
                                                         int32_t num_sources,
                                                         const DLTensor* source_counts,
                                                         const DLTensor* spectrum,
                                                         const DLTensor* status,
                                                         const DLTensor* row_count_status,
                                                         cudaStream_t stream,
                                                         curf_error* error);

/** @brief Return host-only sizes. Shapes are output, item status, then optional row status. */
CURF_API curf_status
curf_music_spectrum_from_covariance_requirements(const DLTensor* covariance,
                                                 const DLTensor* steering,
                                                 const DLTensor* direction_validity,
                                                 const DLTensor* valid_rows,
                                                 int32_t num_sources,
                                                 const DLTensor* source_counts,
                                                 curf_subspace_requirements* result,
                                                 int64_t* shapes,
                                                 uint64_t shape_capacity,
                                                 curf_error* error);

/** @brief Evaluate MUSIC using shared unconjugated (Q,C) steering.
 * Forms uncentered covariance and decomposes it. Eager only.
 * Spectrum shape is (P...,Q). A zero model emits zero spectrum. Optional uint8
 * direction_validity (Q) excludes directions. source_counts, when supplied, is
 * int32 (P...) and supplies the model instead of the scalar num_sources.
 * With valid_rows, row_count_status is required and inactive rows are zeroed.
 */
CURF_API curf_status curf_music_spectrum_from_snapshots(const DLTensor* snapshots,
                                                        const DLTensor* look_mask,
                                                        const DLTensor* steering,
                                                        const DLTensor* direction_validity,
                                                        const DLTensor* valid_rows,
                                                        int32_t num_sources,
                                                        const DLTensor* source_counts,
                                                        const DLTensor* spectrum,
                                                        const DLTensor* status,
                                                        const DLTensor* row_count_status,
                                                        cudaStream_t stream,
                                                        curf_error* error);

/** @brief Return host-only sizes. Shapes are output, item status, then optional row status. */
CURF_API curf_status
curf_music_spectrum_from_snapshots_requirements(const DLTensor* snapshots,
                                                const DLTensor* look_mask,
                                                const DLTensor* steering,
                                                const DLTensor* direction_validity,
                                                const DLTensor* valid_rows,
                                                int32_t num_sources,
                                                const DLTensor* source_counts,
                                                curf_subspace_requirements* result,
                                                int64_t* shapes,
                                                uint64_t shape_capacity,
                                                curf_error* error);

/** @brief Compare snapshots (P...,C,K) against response (C) or (P...,C).
 * The real residual (P...) is NaN for unusable data. Optional common-look
 * masks accept uint8 or bool. valid_rows requires row_count_status.
 */
CURF_API curf_status curf_rank_one_residual(const DLTensor* snapshots,
                                            const DLTensor* expected_response,
                                            const DLTensor* look_mask,
                                            const DLTensor* valid_rows,
                                            const DLTensor* residual,
                                            const DLTensor* status,
                                            const DLTensor* row_count_status,
                                            cudaStream_t stream,
                                            curf_error* error);

/** @brief Return host-only sizes. Shapes are output, item status, then optional row status. */
CURF_API curf_status curf_rank_one_residual_requirements(const DLTensor* snapshots,
                                                         const DLTensor* expected_response,
                                                         const DLTensor* look_mask,
                                                         const DLTensor* valid_rows,
                                                         curf_subspace_requirements* result,
                                                         int64_t* shapes,
                                                         uint64_t shape_capacity,
                                                         curf_error* error);

/** @brief Resolve an explicitly supplied source model with the given physical aperture.
 * Output angle pairs use convention and the side selected by reference.
 * Unused angle slots are NaN. Overflow is independent of the source model.
 * This route is eager and may wait on the caller stream for checked solvers.
 */
CURF_API curf_status
curf_estimate_root_music_from_eigendecomposition(const DLTensor* eigenvalues,
                                                 const DLTensor* eigenvectors,
                                                 curf_array_view array,
                                                 curf_direction reference,
                                                 const DLTensor* valid_rows,
                                                 int32_t num_sources,
                                                 const DLTensor* source_counts,
                                                 const DLTensor* angles,
                                                 const DLTensor* written_count,
                                                 const DLTensor* overflow,
                                                 const DLTensor* status,
                                                 const DLTensor* row_count_status,
                                                 uint8_t ordering,
                                                 uint8_t partial_results,
                                                 curf_angle_convention convention,
                                                 cudaStream_t stream,
                                                 curf_error* error);

/** @brief Resolve an explicitly supplied source model with the given physical aperture.
 * Output angle pairs use convention and the side selected by reference.
 * Unused angle slots are NaN. Overflow is independent of the source model.
 * This route is eager and may wait on the caller stream for checked solvers.
 */
CURF_API curf_status curf_estimate_root_music_from_covariance(const DLTensor* covariance,
                                                              curf_array_view array,
                                                              curf_direction reference,
                                                              const DLTensor* valid_rows,
                                                              int32_t num_sources,
                                                              const DLTensor* source_counts,
                                                              const DLTensor* angles,
                                                              const DLTensor* written_count,
                                                              const DLTensor* overflow,
                                                              const DLTensor* status,
                                                              const DLTensor* row_count_status,
                                                              uint8_t ordering,
                                                              uint8_t partial_results,
                                                              curf_angle_convention convention,
                                                              cudaStream_t stream,
                                                              curf_error* error);

/** @brief Resolve an explicitly supplied source model with the given physical aperture.
 * Output angle pairs use convention and the side selected by reference.
 * Unused angle slots are NaN. Overflow is independent of the source model.
 * This route is eager and may wait on the caller stream for checked solvers.
 */
CURF_API curf_status curf_estimate_root_music_from_snapshots(const DLTensor* snapshots,
                                                             const DLTensor* look_mask,
                                                             curf_array_view array,
                                                             curf_direction reference,
                                                             const DLTensor* valid_rows,
                                                             int32_t num_sources,
                                                             const DLTensor* source_counts,
                                                             const DLTensor* angles,
                                                             const DLTensor* written_count,
                                                             const DLTensor* overflow,
                                                             const DLTensor* status,
                                                             const DLTensor* row_count_status,
                                                             uint8_t ordering,
                                                             uint8_t partial_results,
                                                             curf_angle_convention convention,
                                                             cudaStream_t stream,
                                                             curf_error* error);

/** @brief Resolve an explicitly supplied source model with the given physical aperture.
 * Output angle pairs use convention and the side selected by reference.
 * Unused angle slots are NaN. Overflow is independent of the source model.
 * This route is eager and may wait on the caller stream for checked solvers.
 */
CURF_API curf_status curf_estimate_esprit_from_eigendecomposition(const DLTensor* eigenvalues,
                                                                  const DLTensor* eigenvectors,
                                                                  curf_array_view array,
                                                                  curf_direction reference,
                                                                  const DLTensor* valid_rows,
                                                                  int32_t num_sources,
                                                                  const DLTensor* source_counts,
                                                                  const DLTensor* angles,
                                                                  const DLTensor* written_count,
                                                                  const DLTensor* overflow,
                                                                  const DLTensor* status,
                                                                  const DLTensor* row_count_status,
                                                                  uint8_t ordering,
                                                                  uint8_t partial_results,
                                                                  curf_angle_convention convention,
                                                                  cudaStream_t stream,
                                                                  curf_error* error);

/** @brief Resolve an explicitly supplied source model with the given physical aperture.
 * Output angle pairs use convention and the side selected by reference.
 * Unused angle slots are NaN. Overflow is independent of the source model.
 * This route is eager and may wait on the caller stream for checked solvers.
 */
CURF_API curf_status curf_estimate_esprit_from_covariance(const DLTensor* covariance,
                                                          curf_array_view array,
                                                          curf_direction reference,
                                                          const DLTensor* valid_rows,
                                                          int32_t num_sources,
                                                          const DLTensor* source_counts,
                                                          const DLTensor* angles,
                                                          const DLTensor* written_count,
                                                          const DLTensor* overflow,
                                                          const DLTensor* status,
                                                          const DLTensor* row_count_status,
                                                          uint8_t ordering,
                                                          uint8_t partial_results,
                                                          curf_angle_convention convention,
                                                          cudaStream_t stream,
                                                          curf_error* error);

/** @brief Resolve an explicitly supplied source model with the given physical aperture.
 * Output angle pairs use convention and the side selected by reference.
 * Unused angle slots are NaN. Overflow is independent of the source model.
 * This route is eager and may wait on the caller stream for checked solvers.
 */
CURF_API curf_status curf_estimate_esprit_from_snapshots(const DLTensor* snapshots,
                                                         const DLTensor* look_mask,
                                                         curf_array_view array,
                                                         curf_direction reference,
                                                         const DLTensor* valid_rows,
                                                         int32_t num_sources,
                                                         const DLTensor* source_counts,
                                                         const DLTensor* angles,
                                                         const DLTensor* written_count,
                                                         const DLTensor* overflow,
                                                         const DLTensor* status,
                                                         const DLTensor* row_count_status,
                                                         uint8_t ordering,
                                                         uint8_t partial_results,
                                                         curf_angle_convention convention,
                                                         cudaStream_t stream,
                                                         curf_error* error);

/** @brief Resolve an explicitly supplied source model with the given physical aperture.
 * Output angle pairs use convention and the side selected by reference.
 * Unused angle slots are NaN. Overflow is independent of the source model.
 * This route is eager and may wait on the caller stream for checked solvers.
 */
CURF_API curf_status
curf_estimate_esprit_explicit_from_eigendecomposition(const DLTensor* eigenvalues,
                                                      const DLTensor* eigenvectors,
                                                      curf_array_view array,
                                                      curf_direction reference,
                                                      const int64_t* reference_indices,
                                                      uint64_t reference_indices_count,
                                                      const int64_t* shifted_indices,
                                                      uint64_t shifted_indices_count,
                                                      const DLTensor* valid_rows,
                                                      int32_t num_sources,
                                                      const DLTensor* source_counts,
                                                      const DLTensor* angles,
                                                      const DLTensor* written_count,
                                                      const DLTensor* overflow,
                                                      const DLTensor* status,
                                                      const DLTensor* row_count_status,
                                                      uint8_t ordering,
                                                      uint8_t partial_results,
                                                      curf_angle_convention convention,
                                                      cudaStream_t stream,
                                                      curf_error* error);

/** @brief Resolve an explicitly supplied source model with the given physical aperture.
 * Output angle pairs use convention and the side selected by reference.
 * Unused angle slots are NaN. Overflow is independent of the source model.
 * This route is eager and may wait on the caller stream for checked solvers.
 */
CURF_API curf_status curf_estimate_esprit_explicit_from_covariance(const DLTensor* covariance,
                                                                   curf_array_view array,
                                                                   curf_direction reference,
                                                                   const int64_t* reference_indices,
                                                                   uint64_t reference_indices_count,
                                                                   const int64_t* shifted_indices,
                                                                   uint64_t shifted_indices_count,
                                                                   const DLTensor* valid_rows,
                                                                   int32_t num_sources,
                                                                   const DLTensor* source_counts,
                                                                   const DLTensor* angles,
                                                                   const DLTensor* written_count,
                                                                   const DLTensor* overflow,
                                                                   const DLTensor* status,
                                                                   const DLTensor* row_count_status,
                                                                   uint8_t ordering,
                                                                   uint8_t partial_results,
                                                                   curf_angle_convention convention,
                                                                   cudaStream_t stream,
                                                                   curf_error* error);

/** @brief Resolve an explicitly supplied source model with the given physical aperture.
 * Output angle pairs use convention and the side selected by reference.
 * Unused angle slots are NaN. Overflow is independent of the source model.
 * This route is eager and may wait on the caller stream for checked solvers.
 */
CURF_API curf_status curf_estimate_esprit_explicit_from_snapshots(const DLTensor* snapshots,
                                                                  const DLTensor* look_mask,
                                                                  curf_array_view array,
                                                                  curf_direction reference,
                                                                  const int64_t* reference_indices,
                                                                  uint64_t reference_indices_count,
                                                                  const int64_t* shifted_indices,
                                                                  uint64_t shifted_indices_count,
                                                                  const DLTensor* valid_rows,
                                                                  int32_t num_sources,
                                                                  const DLTensor* source_counts,
                                                                  const DLTensor* angles,
                                                                  const DLTensor* written_count,
                                                                  const DLTensor* overflow,
                                                                  const DLTensor* status,
                                                                  const DLTensor* row_count_status,
                                                                  uint8_t ordering,
                                                                  uint8_t partial_results,
                                                                  curf_angle_convention convention,
                                                                  cudaStream_t stream,
                                                                  curf_error* error);

/** @brief Resolve an explicitly supplied source model with the given physical aperture.
 * Output angle pairs use convention and the side selected by reference.
 * Unused angle slots are NaN. Overflow is independent of the source model.
 * This route is eager and may wait on the caller stream for checked solvers.
 */
CURF_API curf_status
curf_estimate_esprit_dual_explicit_from_eigendecomposition(const DLTensor* eigenvalues,
                                                           const DLTensor* eigenvectors,
                                                           curf_array_view array,
                                                           curf_direction reference,
                                                           const int64_t* reference_indices,
                                                           uint64_t reference_indices_count,
                                                           const int64_t* shifted_indices,
                                                           uint64_t shifted_indices_count,
                                                           const int64_t* second_reference_indices,
                                                           uint64_t second_reference_indices_count,
                                                           const int64_t* second_shifted_indices,
                                                           uint64_t second_shifted_indices_count,
                                                           const DLTensor* valid_rows,
                                                           int32_t num_sources,
                                                           const DLTensor* source_counts,
                                                           const DLTensor* angles,
                                                           const DLTensor* written_count,
                                                           const DLTensor* overflow,
                                                           const DLTensor* status,
                                                           const DLTensor* row_count_status,
                                                           uint8_t ordering,
                                                           uint8_t partial_results,
                                                           curf_angle_convention convention,
                                                           cudaStream_t stream,
                                                           curf_error* error);

/** @brief Resolve an explicitly supplied source model with the given physical aperture.
 * Output angle pairs use convention and the side selected by reference.
 * Unused angle slots are NaN. Overflow is independent of the source model.
 * This route is eager and may wait on the caller stream for checked solvers.
 */
CURF_API curf_status
curf_estimate_esprit_dual_explicit_from_covariance(const DLTensor* covariance,
                                                   curf_array_view array,
                                                   curf_direction reference,
                                                   const int64_t* reference_indices,
                                                   uint64_t reference_indices_count,
                                                   const int64_t* shifted_indices,
                                                   uint64_t shifted_indices_count,
                                                   const int64_t* second_reference_indices,
                                                   uint64_t second_reference_indices_count,
                                                   const int64_t* second_shifted_indices,
                                                   uint64_t second_shifted_indices_count,
                                                   const DLTensor* valid_rows,
                                                   int32_t num_sources,
                                                   const DLTensor* source_counts,
                                                   const DLTensor* angles,
                                                   const DLTensor* written_count,
                                                   const DLTensor* overflow,
                                                   const DLTensor* status,
                                                   const DLTensor* row_count_status,
                                                   uint8_t ordering,
                                                   uint8_t partial_results,
                                                   curf_angle_convention convention,
                                                   cudaStream_t stream,
                                                   curf_error* error);

/** @brief Resolve an explicitly supplied source model with the given physical aperture.
 * Output angle pairs use convention and the side selected by reference.
 * Unused angle slots are NaN. Overflow is independent of the source model.
 * This route is eager and may wait on the caller stream for checked solvers.
 */
CURF_API curf_status
curf_estimate_esprit_dual_explicit_from_snapshots(const DLTensor* snapshots,
                                                  const DLTensor* look_mask,
                                                  curf_array_view array,
                                                  curf_direction reference,
                                                  const int64_t* reference_indices,
                                                  uint64_t reference_indices_count,
                                                  const int64_t* shifted_indices,
                                                  uint64_t shifted_indices_count,
                                                  const int64_t* second_reference_indices,
                                                  uint64_t second_reference_indices_count,
                                                  const int64_t* second_shifted_indices,
                                                  uint64_t second_shifted_indices_count,
                                                  const DLTensor* valid_rows,
                                                  int32_t num_sources,
                                                  const DLTensor* source_counts,
                                                  const DLTensor* angles,
                                                  const DLTensor* written_count,
                                                  const DLTensor* overflow,
                                                  const DLTensor* status,
                                                  const DLTensor* row_count_status,
                                                  uint8_t ordering,
                                                  uint8_t partial_results,
                                                  curf_angle_convention convention,
                                                  cudaStream_t stream,
                                                  curf_error* error);

/** @brief Optional spectrum is (P...,Q). Omit it for an angle-only result. */
CURF_API curf_status curf_estimate_music_from_eigendecomposition(const DLTensor* eigenvalues,
                                                                 const DLTensor* eigenvectors,
                                                                 const DLTensor* steering,
                                                                 const DLTensor* directions,
                                                                 const DLTensor* direction_validity,
                                                                 const DLTensor* valid_rows,
                                                                 int32_t num_sources,
                                                                 const DLTensor* source_counts,
                                                                 const DLTensor* spectrum,
                                                                 const DLTensor* angles,
                                                                 const DLTensor* written_count,
                                                                 const DLTensor* overflow,
                                                                 const DLTensor* status,
                                                                 const DLTensor* row_count_status,
                                                                 double minimum_separation_rad,
                                                                 uint8_t partial_results,
                                                                 curf_angle_convention convention,
                                                                 cudaStream_t stream,
                                                                 curf_error* error);

/** @brief Optional spectrum is (P...,Q). Omit it for an angle-only result. */
CURF_API curf_status curf_estimate_music_from_covariance(const DLTensor* covariance,
                                                         const DLTensor* steering,
                                                         const DLTensor* directions,
                                                         const DLTensor* direction_validity,
                                                         const DLTensor* valid_rows,
                                                         int32_t num_sources,
                                                         const DLTensor* source_counts,
                                                         const DLTensor* spectrum,
                                                         const DLTensor* angles,
                                                         const DLTensor* written_count,
                                                         const DLTensor* overflow,
                                                         const DLTensor* status,
                                                         const DLTensor* row_count_status,
                                                         double minimum_separation_rad,
                                                         uint8_t partial_results,
                                                         curf_angle_convention convention,
                                                         cudaStream_t stream,
                                                         curf_error* error);

/** @brief Optional spectrum is (P...,Q). Omit it for an angle-only result. */
CURF_API curf_status curf_estimate_music_from_snapshots(const DLTensor* snapshots,
                                                        const DLTensor* look_mask,
                                                        const DLTensor* steering,
                                                        const DLTensor* directions,
                                                        const DLTensor* direction_validity,
                                                        const DLTensor* valid_rows,
                                                        int32_t num_sources,
                                                        const DLTensor* source_counts,
                                                        const DLTensor* spectrum,
                                                        const DLTensor* angles,
                                                        const DLTensor* written_count,
                                                        const DLTensor* overflow,
                                                        const DLTensor* status,
                                                        const DLTensor* row_count_status,
                                                        double minimum_separation_rad,
                                                        uint8_t partial_results,
                                                        curf_angle_convention convention,
                                                        cudaStream_t stream,
                                                        curf_error* error);

/** @brief Compare snapshots to a steering response generated from physical geometry and angles. */
CURF_API curf_status curf_rank_one_residual_from_angles(const DLTensor* snapshots,
                                                        const DLTensor* baseline_angles,
                                                        const DLTensor* look_mask,
                                                        curf_array_view array,
                                                        curf_angle_convention convention,
                                                        const DLTensor* valid_rows,
                                                        const DLTensor* residual,
                                                        const DLTensor* status,
                                                        const DLTensor* row_count_status,
                                                        cudaStream_t stream,
                                                        curf_error* error);

/** @brief Validate the host-side inputs and return compact output sizing. */
CURF_API curf_status curf_estimate_root_music_from_eigendecomposition_requirements(
    const DLTensor* eigenvalues,
    const DLTensor* eigenvectors,
    curf_array_view array,
    curf_direction reference,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error);

/** @brief Validate the host-side inputs and return compact output sizing. */
CURF_API curf_status
curf_estimate_root_music_from_covariance_requirements(const DLTensor* covariance,
                                                      curf_array_view array,
                                                      curf_direction reference,
                                                      const DLTensor* valid_rows,
                                                      int32_t num_sources,
                                                      const DLTensor* source_counts,
                                                      uint8_t ordering,
                                                      uint8_t partial_results,
                                                      curf_angle_convention convention,
                                                      int64_t angle_capacity,
                                                      curf_angle_selection_requirements* result,
                                                      int64_t* shapes,
                                                      uint64_t shape_capacity,
                                                      curf_error* error);

/** @brief Validate the host-side inputs and return compact output sizing. */
CURF_API curf_status
curf_estimate_root_music_from_snapshots_requirements(const DLTensor* snapshots,
                                                     const DLTensor* look_mask,
                                                     curf_array_view array,
                                                     curf_direction reference,
                                                     const DLTensor* valid_rows,
                                                     int32_t num_sources,
                                                     const DLTensor* source_counts,
                                                     uint8_t ordering,
                                                     uint8_t partial_results,
                                                     curf_angle_convention convention,
                                                     int64_t angle_capacity,
                                                     curf_angle_selection_requirements* result,
                                                     int64_t* shapes,
                                                     uint64_t shape_capacity,
                                                     curf_error* error);

/** @brief Validate the host-side inputs and return compact output sizing. */
CURF_API curf_status
curf_estimate_esprit_from_eigendecomposition_requirements(const DLTensor* eigenvalues,
                                                          const DLTensor* eigenvectors,
                                                          curf_array_view array,
                                                          curf_direction reference,
                                                          const DLTensor* valid_rows,
                                                          int32_t num_sources,
                                                          const DLTensor* source_counts,
                                                          uint8_t ordering,
                                                          uint8_t partial_results,
                                                          curf_angle_convention convention,
                                                          int64_t angle_capacity,
                                                          curf_angle_selection_requirements* result,
                                                          int64_t* shapes,
                                                          uint64_t shape_capacity,
                                                          curf_error* error);

/** @brief Validate the host-side inputs and return compact output sizing. */
CURF_API curf_status
curf_estimate_esprit_from_covariance_requirements(const DLTensor* covariance,
                                                  curf_array_view array,
                                                  curf_direction reference,
                                                  const DLTensor* valid_rows,
                                                  int32_t num_sources,
                                                  const DLTensor* source_counts,
                                                  uint8_t ordering,
                                                  uint8_t partial_results,
                                                  curf_angle_convention convention,
                                                  int64_t angle_capacity,
                                                  curf_angle_selection_requirements* result,
                                                  int64_t* shapes,
                                                  uint64_t shape_capacity,
                                                  curf_error* error);

/** @brief Validate the host-side inputs and return compact output sizing. */
CURF_API curf_status
curf_estimate_esprit_from_snapshots_requirements(const DLTensor* snapshots,
                                                 const DLTensor* look_mask,
                                                 curf_array_view array,
                                                 curf_direction reference,
                                                 const DLTensor* valid_rows,
                                                 int32_t num_sources,
                                                 const DLTensor* source_counts,
                                                 uint8_t ordering,
                                                 uint8_t partial_results,
                                                 curf_angle_convention convention,
                                                 int64_t angle_capacity,
                                                 curf_angle_selection_requirements* result,
                                                 int64_t* shapes,
                                                 uint64_t shape_capacity,
                                                 curf_error* error);

/** @brief Validate the host-side inputs and return compact output sizing. */
CURF_API curf_status curf_estimate_esprit_explicit_from_eigendecomposition_requirements(
    const DLTensor* eigenvalues,
    const DLTensor* eigenvectors,
    curf_array_view array,
    curf_direction reference,
    const int64_t* reference_indices,
    uint64_t reference_indices_count,
    const int64_t* shifted_indices,
    uint64_t shifted_indices_count,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error);

/** @brief Validate the host-side inputs and return compact output sizing. */
CURF_API curf_status curf_estimate_esprit_explicit_from_covariance_requirements(
    const DLTensor* covariance,
    curf_array_view array,
    curf_direction reference,
    const int64_t* reference_indices,
    uint64_t reference_indices_count,
    const int64_t* shifted_indices,
    uint64_t shifted_indices_count,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error);

/** @brief Validate the host-side inputs and return compact output sizing. */
CURF_API curf_status
curf_estimate_esprit_explicit_from_snapshots_requirements(const DLTensor* snapshots,
                                                          const DLTensor* look_mask,
                                                          curf_array_view array,
                                                          curf_direction reference,
                                                          const int64_t* reference_indices,
                                                          uint64_t reference_indices_count,
                                                          const int64_t* shifted_indices,
                                                          uint64_t shifted_indices_count,
                                                          const DLTensor* valid_rows,
                                                          int32_t num_sources,
                                                          const DLTensor* source_counts,
                                                          uint8_t ordering,
                                                          uint8_t partial_results,
                                                          curf_angle_convention convention,
                                                          int64_t angle_capacity,
                                                          curf_angle_selection_requirements* result,
                                                          int64_t* shapes,
                                                          uint64_t shape_capacity,
                                                          curf_error* error);

/** @brief Validate the host-side inputs and return compact output sizing. */
CURF_API curf_status curf_estimate_esprit_dual_explicit_from_eigendecomposition_requirements(
    const DLTensor* eigenvalues,
    const DLTensor* eigenvectors,
    curf_array_view array,
    curf_direction reference,
    const int64_t* reference_indices,
    uint64_t reference_indices_count,
    const int64_t* shifted_indices,
    uint64_t shifted_indices_count,
    const int64_t* second_reference_indices,
    uint64_t second_reference_indices_count,
    const int64_t* second_shifted_indices,
    uint64_t second_shifted_indices_count,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error);

/** @brief Validate the host-side inputs and return compact output sizing. */
CURF_API curf_status curf_estimate_esprit_dual_explicit_from_covariance_requirements(
    const DLTensor* covariance,
    curf_array_view array,
    curf_direction reference,
    const int64_t* reference_indices,
    uint64_t reference_indices_count,
    const int64_t* shifted_indices,
    uint64_t shifted_indices_count,
    const int64_t* second_reference_indices,
    uint64_t second_reference_indices_count,
    const int64_t* second_shifted_indices,
    uint64_t second_shifted_indices_count,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error);

/** @brief Validate the host-side inputs and return compact output sizing. */
CURF_API curf_status curf_estimate_esprit_dual_explicit_from_snapshots_requirements(
    const DLTensor* snapshots,
    const DLTensor* look_mask,
    curf_array_view array,
    curf_direction reference,
    const int64_t* reference_indices,
    uint64_t reference_indices_count,
    const int64_t* shifted_indices,
    uint64_t shifted_indices_count,
    const int64_t* second_reference_indices,
    uint64_t second_reference_indices_count,
    const int64_t* second_shifted_indices,
    uint64_t second_shifted_indices_count,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error);

/** @brief Validate the host-side inputs and return compact output sizing. Spectrum extents, when
 * requested, follow the angle result extents. */
CURF_API curf_status
curf_estimate_music_from_eigendecomposition_requirements(const DLTensor* eigenvalues,
                                                         const DLTensor* eigenvectors,
                                                         const DLTensor* steering,
                                                         const DLTensor* directions,
                                                         const DLTensor* direction_validity,
                                                         const DLTensor* valid_rows,
                                                         int32_t num_sources,
                                                         const DLTensor* source_counts,
                                                         double minimum_separation_rad,
                                                         uint8_t partial_results,
                                                         curf_angle_convention convention,
                                                         int64_t angle_capacity,
                                                         curf_tensor_requirements* spectrum_result,
                                                         curf_angle_selection_requirements* result,
                                                         int64_t* shapes,
                                                         uint64_t shape_capacity,
                                                         curf_error* error);

/** @brief Validate the host-side inputs and return compact output sizing. Spectrum extents, when
 * requested, follow the angle result extents. */
CURF_API curf_status
curf_estimate_music_from_covariance_requirements(const DLTensor* covariance,
                                                 const DLTensor* steering,
                                                 const DLTensor* directions,
                                                 const DLTensor* direction_validity,
                                                 const DLTensor* valid_rows,
                                                 int32_t num_sources,
                                                 const DLTensor* source_counts,
                                                 double minimum_separation_rad,
                                                 uint8_t partial_results,
                                                 curf_angle_convention convention,
                                                 int64_t angle_capacity,
                                                 curf_tensor_requirements* spectrum_result,
                                                 curf_angle_selection_requirements* result,
                                                 int64_t* shapes,
                                                 uint64_t shape_capacity,
                                                 curf_error* error);

/** @brief Validate the host-side inputs and return compact output sizing. Spectrum extents, when
 * requested, follow the angle result extents. */
CURF_API curf_status
curf_estimate_music_from_snapshots_requirements(const DLTensor* snapshots,
                                                const DLTensor* look_mask,
                                                const DLTensor* steering,
                                                const DLTensor* directions,
                                                const DLTensor* direction_validity,
                                                const DLTensor* valid_rows,
                                                int32_t num_sources,
                                                const DLTensor* source_counts,
                                                double minimum_separation_rad,
                                                uint8_t partial_results,
                                                curf_angle_convention convention,
                                                int64_t angle_capacity,
                                                curf_tensor_requirements* spectrum_result,
                                                curf_angle_selection_requirements* result,
                                                int64_t* shapes,
                                                uint64_t shape_capacity,
                                                curf_error* error);

/** @brief Validate the host-side inputs and return compact output sizing. */
CURF_API curf_status
curf_rank_one_residual_from_angles_requirements(const DLTensor* snapshots,
                                                const DLTensor* baseline_angles,
                                                const DLTensor* look_mask,
                                                curf_array_view array,
                                                curf_angle_convention convention,
                                                const DLTensor* valid_rows,
                                                curf_subspace_requirements* result,
                                                int64_t* shapes,
                                                uint64_t shape_capacity,
                                                curf_error* error);

#ifdef __cplusplus
}
#endif
#endif
