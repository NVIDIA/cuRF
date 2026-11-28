// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SIGNAL_BEAMFORMING_H_
#define CURF_SIGNAL_BEAMFORMING_H_

#include "curf/signal/angle_selection.h"
#include "curf/signal/conditioning.h"

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Opaque factorization of a fixed, fully populated covariance batch. */
typedef struct curf_prepared_mvdr curf_prepared_mvdr;

/** @brief Snapshot Bartlett sizes, with optional counts and collection status. */
typedef struct curf_bartlett_requirements {
  curf_tensor_requirements spectrum;
  curf_tensor_requirements look_counts;
  curf_tensor_requirements row_count_status;
  uint32_t flags;
} curf_bartlett_requirements;

#define CURF_BARTLETT_HAS_LOOK_COUNTS UINT32_C(2)

/** @brief Selected MVDR outputs and required per-direction outcome. */
typedef struct curf_mvdr_requirements {
  curf_tensor_requirements weights;
  curf_tensor_requirements spectrum;
  curf_tensor_requirements direction_status;
  curf_tensor_requirements row_count_status;
  uint32_t flags;
} curf_mvdr_requirements;

#define CURF_MVDR_WEIGHTS UINT32_C(2)
#define CURF_MVDR_SPECTRUM UINT32_C(4)

#define CURF_MVDR_SUCCESS UINT32_C(0)
#define CURF_MVDR_INACTIVE UINT32_C(1)
#define CURF_MVDR_NO_LOOKS UINT32_C(2)
#define CURF_MVDR_INVALID_COVARIANCE UINT32_C(3)
#define CURF_MVDR_INVALID_DIRECTION UINT32_C(4)

/**
 * @brief Replace channel_axis with beam index Q and compute w^H x.
 *
 * Supply unconjugated weights in (Q,C) or (P...,Q,C), where P is the exact prefix before
 * channel_axis. Optional int64 valid_rows bounds the final prefix axis
 * and requires uint32 row_count_status over the preceding axes.
 */
CURF_API curf_status curf_beamform(const DLTensor* samples,
                                   const DLTensor* weights,
                                   const DLTensor* valid_rows,
                                   const DLTensor* output,
                                   const DLTensor* row_count_status,
                                   int channel_axis,
                                   cudaStream_t stream,
                                   curf_error* error);

/** @brief Compute mean valid-look |a^H x|² for snapshots (...,C,K).
 * Mask is optional uint8/bool (...,K) and requires int64 look_counts (...).
 * A zero-look item writes zero. Optional direction validity is uint8 (Q)
 * or (...,Q), independently of whether steering is shared or item-specific.
 */
CURF_API curf_status curf_bartlett_spectrum_from_snapshots(const DLTensor* snapshots,
                                                           const DLTensor* steering,
                                                           const DLTensor* mask,
                                                           const DLTensor* direction_validity,
                                                           const DLTensor* valid_rows,
                                                           const DLTensor* spectrum,
                                                           const DLTensor* look_counts,
                                                           const DLTensor* row_count_status,
                                                           cudaStream_t stream,
                                                           curf_error* error);

/** @brief Compute Re(a^H R a) for a supplied covariance (...,C,C). */
CURF_API curf_status curf_bartlett_spectrum_from_covariance(const DLTensor* covariance,
                                                            const DLTensor* steering,
                                                            const DLTensor* direction_validity,
                                                            const DLTensor* valid_rows,
                                                            const DLTensor* spectrum,
                                                            const DLTensor* row_count_status,
                                                            cudaStream_t stream,
                                                            curf_error* error);

/** @brief Solve MVDR using a supplied positive-definite Hermitian covariance.
 * At least one of weights (...,Q,C) and spectrum (...,Q) is required.
 * Direction status (...,Q) is required. Unusable entries write zero.
 * Optional uint8 direction validity is (Q) or (...,Q), independent of steering layout.
 * No loading is implicit. This path is eager-only.
 */
CURF_API curf_status curf_mvdr_from_covariance(const DLTensor* covariance,
                                               const DLTensor* steering,
                                               const DLTensor* direction_validity,
                                               const DLTensor* valid_rows,
                                               const DLTensor* weights,
                                               const DLTensor* spectrum,
                                               const DLTensor* direction_status,
                                               const DLTensor* row_count_status,
                                               cudaStream_t stream,
                                               curf_error* error);

/** @brief Form masked or unmasked sample covariance, then solve MVDR.
 * Input is (...,C,K). No usable looks reports CURF_MVDR_NO_LOOKS.
 * Fewer than C nonzero usable looks reports CURF_MVDR_INVALID_COVARIANCE.
 * Call the covariance and conditioning APIs explicitly for a loaded solve.
 */
CURF_API curf_status curf_mvdr_from_snapshots(const DLTensor* snapshots,
                                              const DLTensor* steering,
                                              const DLTensor* mask,
                                              const DLTensor* direction_validity,
                                              const DLTensor* valid_rows,
                                              const DLTensor* weights,
                                              const DLTensor* spectrum,
                                              const DLTensor* direction_status,
                                              const DLTensor* row_count_status,
                                              cudaStream_t stream,
                                              curf_error* error);

/** @brief Copy and factor covariance for repeated evaluations with changing steering.
 * Preparation is asynchronous. Retain the input payload through preparation.
 * Invalid covariance is reported by subsequent evaluation in direction_status.
 * The handle belongs to the current CUDA context. Recreate it when covariance changes.
 */
CURF_API curf_status curf_prepared_mvdr_create(const DLTensor* covariance,
                                               curf_prepared_mvdr** prepared,
                                               cudaStream_t stream,
                                               curf_error* error);

/** @brief Wait for outstanding uses, then release the factorization.
 * Call in the owning context and externally serialize destruction with other calls.
 * On failure ownership remains with the caller and destruction may be retried.
 */
CURF_API curf_status curf_prepared_mvdr_destroy(curf_prepared_mvdr* prepared, curf_error* error);

/** @brief Evaluate requested weights and/or spectrum against retained factors.
 * Separate calls on one handle are submitted in sequence. Each call may use
 * a different stream of the same context. Capture is unsupported.
 */
CURF_API curf_status curf_mvdr_prepared(curf_prepared_mvdr* prepared,
                                        const DLTensor* steering,
                                        const DLTensor* direction_validity,
                                        const DLTensor* weights,
                                        const DLTensor* spectrum,
                                        const DLTensor* direction_status,
                                        cudaStream_t stream,
                                        curf_error* error);

/** @brief Host-only sizing query for curf_beamform. */
CURF_API curf_status curf_beamform_requirements(const DLTensor* samples,
                                                const DLTensor* weights,
                                                const DLTensor* valid_rows,
                                                int channel_axis,
                                                curf_processing_requirements* result,
                                                int64_t* shapes,
                                                uint64_t capacity,
                                                curf_error* error);

/** @brief Host-only sizing query for curf_bartlett_spectrum_from_snapshots. */
CURF_API curf_status
curf_bartlett_spectrum_from_snapshots_requirements(const DLTensor* snapshots,
                                                   const DLTensor* steering,
                                                   const DLTensor* mask,
                                                   const DLTensor* direction_validity,
                                                   const DLTensor* valid_rows,
                                                   uint8_t report_look_counts,
                                                   curf_bartlett_requirements* result,
                                                   int64_t* shapes,
                                                   uint64_t capacity,
                                                   curf_error* error);

/** @brief Host-only sizing query for curf_bartlett_spectrum_from_covariance. */
CURF_API curf_status
curf_bartlett_spectrum_from_covariance_requirements(const DLTensor* covariance,
                                                    const DLTensor* steering,
                                                    const DLTensor* direction_validity,
                                                    const DLTensor* valid_rows,
                                                    curf_processing_requirements* result,
                                                    int64_t* shapes,
                                                    uint64_t capacity,
                                                    curf_error* error);

/** @brief Host-only sizing query for curf_mvdr_from_covariance. */
CURF_API curf_status curf_mvdr_from_covariance_requirements(const DLTensor* covariance,
                                                            const DLTensor* steering,
                                                            const DLTensor* direction_validity,
                                                            const DLTensor* valid_rows,
                                                            uint32_t outputs,
                                                            curf_mvdr_requirements* result,
                                                            int64_t* shapes,
                                                            uint64_t capacity,
                                                            curf_error* error);

/** @brief Host-only sizing query for curf_mvdr_from_snapshots. */
CURF_API curf_status curf_mvdr_from_snapshots_requirements(const DLTensor* snapshots,
                                                           const DLTensor* steering,
                                                           const DLTensor* mask,
                                                           const DLTensor* direction_validity,
                                                           const DLTensor* valid_rows,
                                                           uint32_t outputs,
                                                           curf_mvdr_requirements* result,
                                                           int64_t* shapes,
                                                           uint64_t capacity,
                                                           curf_error* error);

/** @brief Host-only sizing query for curf_mvdr_prepared. */
CURF_API curf_status curf_mvdr_prepared_requirements(const curf_prepared_mvdr* prepared,
                                                     const DLTensor* steering,
                                                     const DLTensor* direction_validity,
                                                     uint32_t outputs,
                                                     curf_mvdr_requirements* result,
                                                     int64_t* shapes,
                                                     uint64_t capacity,
                                                     curf_error* error);

/**
 * @name Checked angle estimation
 * @brief Eager list and grid estimates using caller-supplied complex steering.
 *
 * For item prefix (P...), steering is (Q,C) or (P...,Q,C), with optional uint8
 * validity (Q) or (P...,Q). List directions are real (Q,3). Grid axes are host
 * doubles and Q is their product, with elevation varying fastest. Spectrum
 * (real) and MVDR direction_status (uint32), when supplied, are (P...,Q).
 * Complex samples and real outputs use matching 32- or 64-bit components.
 * Angles are (P...,A,2), with NaN padding. Required written_count (int64),
 * overflow (uint8), and selection status (uint32) have shape (P...).
 * Snapshot masks require look_counts for Bartlett. Counted functional calls
 * require row_count_status when valid_rows is supplied. A device int32
 * requested_counts tensor over (P...) supersedes the scalar request.
 *
 * Requirements queries take A explicitly. Nullable spectrum_result and MVDR
 * direction_status_result describe only the requested caller storage.
 * Prepared close retires factor reads. Synchronize the caller stream before
 * reading angle outputs or reusing their storage.
 * @{
 */
/** @brief Estimate bounded Bartlett angles on a direction list. */

CURF_API curf_status curf_estimate_bartlett_from_snapshots(const DLTensor* snapshots,
                                                           const DLTensor* steering,
                                                           const DLTensor* mask,
                                                           const DLTensor* directions,
                                                           const DLTensor* direction_validity,
                                                           const DLTensor* valid_rows,
                                                           int32_t requested_count,
                                                           const DLTensor* requested_counts,
                                                           const DLTensor* spectrum,
                                                           const DLTensor* look_counts,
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

/** @brief Query compact output storage without reading GPU data. */

CURF_API curf_status
curf_estimate_bartlett_from_snapshots_requirements(const DLTensor* snapshots,
                                                   const DLTensor* steering,
                                                   const DLTensor* mask,
                                                   const DLTensor* directions,
                                                   const DLTensor* direction_validity,
                                                   const DLTensor* valid_rows,
                                                   int32_t requested_count,
                                                   const DLTensor* requested_counts,
                                                   double minimum_separation_rad,
                                                   uint8_t partial_results,
                                                   curf_angle_convention convention,
                                                   int64_t angle_capacity,
                                                   curf_tensor_requirements* spectrum_result,
                                                   curf_tensor_requirements* look_counts_result,
                                                   curf_angle_selection_requirements* result,
                                                   int64_t* shapes,
                                                   uint64_t shape_capacity,
                                                   curf_error* error);

/** @brief Estimate bounded Bartlett angles on a regular grid. */

CURF_API curf_status curf_estimate_bartlett_grid_from_snapshots(const DLTensor* snapshots,
                                                                const DLTensor* steering,
                                                                const DLTensor* mask,
                                                                const double* azimuth,
                                                                uint64_t azimuth_count,
                                                                const double* elevation,
                                                                uint64_t elevation_count,
                                                                const DLTensor* direction_validity,
                                                                const DLTensor* valid_rows,
                                                                int32_t requested_count,
                                                                const DLTensor* requested_counts,
                                                                const DLTensor* spectrum,
                                                                const DLTensor* look_counts,
                                                                const DLTensor* angles,
                                                                const DLTensor* written_count,
                                                                const DLTensor* overflow,
                                                                const DLTensor* status,
                                                                const DLTensor* row_count_status,
                                                                double minimum_separation_rad,
                                                                uint8_t partial_results,
                                                                curf_angle_convention convention,
                                                                uint8_t refine,
                                                                cudaStream_t stream,
                                                                curf_error* error);

/** @brief Query compact output storage without reading GPU data. */

CURF_API curf_status curf_estimate_bartlett_grid_from_snapshots_requirements(
    const DLTensor* snapshots,
    const DLTensor* steering,
    const DLTensor* mask,
    const double* azimuth,
    uint64_t azimuth_count,
    const double* elevation,
    uint64_t elevation_count,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t requested_count,
    const DLTensor* requested_counts,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    uint8_t refine,
    int64_t angle_capacity,
    curf_tensor_requirements* spectrum_result,
    curf_tensor_requirements* look_counts_result,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error);

/** @brief Estimate bounded Bartlett angles on a direction list. */

CURF_API curf_status curf_estimate_bartlett_from_covariance(const DLTensor* covariance,
                                                            const DLTensor* steering,
                                                            const DLTensor* directions,
                                                            const DLTensor* direction_validity,
                                                            const DLTensor* valid_rows,
                                                            int32_t requested_count,
                                                            const DLTensor* requested_counts,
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

/** @brief Query compact output storage without reading GPU data. */

CURF_API curf_status
curf_estimate_bartlett_from_covariance_requirements(const DLTensor* covariance,
                                                    const DLTensor* steering,
                                                    const DLTensor* directions,
                                                    const DLTensor* direction_validity,
                                                    const DLTensor* valid_rows,
                                                    int32_t requested_count,
                                                    const DLTensor* requested_counts,
                                                    double minimum_separation_rad,
                                                    uint8_t partial_results,
                                                    curf_angle_convention convention,
                                                    int64_t angle_capacity,
                                                    curf_tensor_requirements* spectrum_result,
                                                    curf_angle_selection_requirements* result,
                                                    int64_t* shapes,
                                                    uint64_t shape_capacity,
                                                    curf_error* error);

/** @brief Estimate bounded Bartlett angles on a regular grid. */

CURF_API curf_status curf_estimate_bartlett_grid_from_covariance(const DLTensor* covariance,
                                                                 const DLTensor* steering,
                                                                 const double* azimuth,
                                                                 uint64_t azimuth_count,
                                                                 const double* elevation,
                                                                 uint64_t elevation_count,
                                                                 const DLTensor* direction_validity,
                                                                 const DLTensor* valid_rows,
                                                                 int32_t requested_count,
                                                                 const DLTensor* requested_counts,
                                                                 const DLTensor* spectrum,
                                                                 const DLTensor* angles,
                                                                 const DLTensor* written_count,
                                                                 const DLTensor* overflow,
                                                                 const DLTensor* status,
                                                                 const DLTensor* row_count_status,
                                                                 double minimum_separation_rad,
                                                                 uint8_t partial_results,
                                                                 curf_angle_convention convention,
                                                                 uint8_t refine,
                                                                 cudaStream_t stream,
                                                                 curf_error* error);

/** @brief Query compact output storage without reading GPU data. */

CURF_API curf_status
curf_estimate_bartlett_grid_from_covariance_requirements(const DLTensor* covariance,
                                                         const DLTensor* steering,
                                                         const double* azimuth,
                                                         uint64_t azimuth_count,
                                                         const double* elevation,
                                                         uint64_t elevation_count,
                                                         const DLTensor* direction_validity,
                                                         const DLTensor* valid_rows,
                                                         int32_t requested_count,
                                                         const DLTensor* requested_counts,
                                                         double minimum_separation_rad,
                                                         uint8_t partial_results,
                                                         curf_angle_convention convention,
                                                         uint8_t refine,
                                                         int64_t angle_capacity,
                                                         curf_tensor_requirements* spectrum_result,
                                                         curf_angle_selection_requirements* result,
                                                         int64_t* shapes,
                                                         uint64_t shape_capacity,
                                                         curf_error* error);

/** @brief Estimate bounded MVDR angles on a direction list. */

CURF_API curf_status curf_estimate_mvdr_from_snapshots(const DLTensor* snapshots,
                                                       const DLTensor* steering,
                                                       const DLTensor* mask,
                                                       const DLTensor* directions,
                                                       const DLTensor* direction_validity,
                                                       const DLTensor* valid_rows,
                                                       int32_t requested_count,
                                                       const DLTensor* requested_counts,
                                                       const DLTensor* spectrum,
                                                       const DLTensor* direction_status,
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

/** @brief Query compact output storage without reading GPU data. */

CURF_API curf_status
curf_estimate_mvdr_from_snapshots_requirements(const DLTensor* snapshots,
                                               const DLTensor* steering,
                                               const DLTensor* mask,
                                               const DLTensor* directions,
                                               const DLTensor* direction_validity,
                                               const DLTensor* valid_rows,
                                               int32_t requested_count,
                                               const DLTensor* requested_counts,
                                               double minimum_separation_rad,
                                               uint8_t partial_results,
                                               curf_angle_convention convention,
                                               int64_t angle_capacity,
                                               curf_tensor_requirements* spectrum_result,
                                               curf_tensor_requirements* direction_status_result,
                                               curf_angle_selection_requirements* result,
                                               int64_t* shapes,
                                               uint64_t shape_capacity,
                                               curf_error* error);

/** @brief Estimate bounded MVDR angles on a regular grid. */

CURF_API curf_status curf_estimate_mvdr_grid_from_snapshots(const DLTensor* snapshots,
                                                            const DLTensor* steering,
                                                            const DLTensor* mask,
                                                            const double* azimuth,
                                                            uint64_t azimuth_count,
                                                            const double* elevation,
                                                            uint64_t elevation_count,
                                                            const DLTensor* direction_validity,
                                                            const DLTensor* valid_rows,
                                                            int32_t requested_count,
                                                            const DLTensor* requested_counts,
                                                            const DLTensor* spectrum,
                                                            const DLTensor* direction_status,
                                                            const DLTensor* angles,
                                                            const DLTensor* written_count,
                                                            const DLTensor* overflow,
                                                            const DLTensor* status,
                                                            const DLTensor* row_count_status,
                                                            double minimum_separation_rad,
                                                            uint8_t partial_results,
                                                            curf_angle_convention convention,
                                                            uint8_t refine,
                                                            cudaStream_t stream,
                                                            curf_error* error);

/** @brief Query compact output storage without reading GPU data. */

CURF_API curf_status curf_estimate_mvdr_grid_from_snapshots_requirements(
    const DLTensor* snapshots,
    const DLTensor* steering,
    const DLTensor* mask,
    const double* azimuth,
    uint64_t azimuth_count,
    const double* elevation,
    uint64_t elevation_count,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t requested_count,
    const DLTensor* requested_counts,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    uint8_t refine,
    int64_t angle_capacity,
    curf_tensor_requirements* spectrum_result,
    curf_tensor_requirements* direction_status_result,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error);

/** @brief Estimate bounded MVDR angles on a direction list. */

CURF_API curf_status curf_estimate_mvdr_from_covariance(const DLTensor* covariance,
                                                        const DLTensor* steering,
                                                        const DLTensor* directions,
                                                        const DLTensor* direction_validity,
                                                        const DLTensor* valid_rows,
                                                        int32_t requested_count,
                                                        const DLTensor* requested_counts,
                                                        const DLTensor* spectrum,
                                                        const DLTensor* direction_status,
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

/** @brief Query compact output storage without reading GPU data. */

CURF_API curf_status
curf_estimate_mvdr_from_covariance_requirements(const DLTensor* covariance,
                                                const DLTensor* steering,
                                                const DLTensor* directions,
                                                const DLTensor* direction_validity,
                                                const DLTensor* valid_rows,
                                                int32_t requested_count,
                                                const DLTensor* requested_counts,
                                                double minimum_separation_rad,
                                                uint8_t partial_results,
                                                curf_angle_convention convention,
                                                int64_t angle_capacity,
                                                curf_tensor_requirements* spectrum_result,
                                                curf_tensor_requirements* direction_status_result,
                                                curf_angle_selection_requirements* result,
                                                int64_t* shapes,
                                                uint64_t shape_capacity,
                                                curf_error* error);

/** @brief Estimate bounded MVDR angles on a regular grid. */

CURF_API curf_status curf_estimate_mvdr_grid_from_covariance(const DLTensor* covariance,
                                                             const DLTensor* steering,
                                                             const double* azimuth,
                                                             uint64_t azimuth_count,
                                                             const double* elevation,
                                                             uint64_t elevation_count,
                                                             const DLTensor* direction_validity,
                                                             const DLTensor* valid_rows,
                                                             int32_t requested_count,
                                                             const DLTensor* requested_counts,
                                                             const DLTensor* spectrum,
                                                             const DLTensor* direction_status,
                                                             const DLTensor* angles,
                                                             const DLTensor* written_count,
                                                             const DLTensor* overflow,
                                                             const DLTensor* status,
                                                             const DLTensor* row_count_status,
                                                             double minimum_separation_rad,
                                                             uint8_t partial_results,
                                                             curf_angle_convention convention,
                                                             uint8_t refine,
                                                             cudaStream_t stream,
                                                             curf_error* error);

/** @brief Query compact output storage without reading GPU data. */

CURF_API curf_status curf_estimate_mvdr_grid_from_covariance_requirements(
    const DLTensor* covariance,
    const DLTensor* steering,
    const double* azimuth,
    uint64_t azimuth_count,
    const double* elevation,
    uint64_t elevation_count,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t requested_count,
    const DLTensor* requested_counts,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    uint8_t refine,
    int64_t angle_capacity,
    curf_tensor_requirements* spectrum_result,
    curf_tensor_requirements* direction_status_result,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error);

/** @brief Estimate bounded MVDR angles on a direction list. */

CURF_API curf_status curf_estimate_mvdr_prepared(curf_prepared_mvdr* prepared,
                                                 const DLTensor* steering,
                                                 const DLTensor* directions,
                                                 const DLTensor* direction_validity,
                                                 int32_t requested_count,
                                                 const DLTensor* requested_counts,
                                                 const DLTensor* spectrum,
                                                 const DLTensor* direction_status,
                                                 const DLTensor* angles,
                                                 const DLTensor* written_count,
                                                 const DLTensor* overflow,
                                                 const DLTensor* status,
                                                 double minimum_separation_rad,
                                                 uint8_t partial_results,
                                                 curf_angle_convention convention,
                                                 cudaStream_t stream,
                                                 curf_error* error);

/** @brief Query compact output storage without reading GPU data. */

CURF_API curf_status
curf_estimate_mvdr_prepared_requirements(const curf_prepared_mvdr* prepared,
                                         const DLTensor* steering,
                                         const DLTensor* directions,
                                         const DLTensor* direction_validity,
                                         int32_t requested_count,
                                         const DLTensor* requested_counts,
                                         double minimum_separation_rad,
                                         uint8_t partial_results,
                                         curf_angle_convention convention,
                                         int64_t angle_capacity,
                                         curf_tensor_requirements* spectrum_result,
                                         curf_tensor_requirements* direction_status_result,
                                         curf_angle_selection_requirements* result,
                                         int64_t* shapes,
                                         uint64_t shape_capacity,
                                         curf_error* error);

/** @brief Estimate bounded MVDR angles on a regular grid. */

CURF_API curf_status curf_estimate_mvdr_grid_prepared(curf_prepared_mvdr* prepared,
                                                      const DLTensor* steering,
                                                      const double* azimuth,
                                                      uint64_t azimuth_count,
                                                      const double* elevation,
                                                      uint64_t elevation_count,
                                                      const DLTensor* direction_validity,
                                                      int32_t requested_count,
                                                      const DLTensor* requested_counts,
                                                      const DLTensor* spectrum,
                                                      const DLTensor* direction_status,
                                                      const DLTensor* angles,
                                                      const DLTensor* written_count,
                                                      const DLTensor* overflow,
                                                      const DLTensor* status,
                                                      double minimum_separation_rad,
                                                      uint8_t partial_results,
                                                      curf_angle_convention convention,
                                                      uint8_t refine,
                                                      cudaStream_t stream,
                                                      curf_error* error);

/** @brief Query compact output storage without reading GPU data. */

CURF_API curf_status
curf_estimate_mvdr_grid_prepared_requirements(const curf_prepared_mvdr* prepared,
                                              const DLTensor* steering,
                                              const double* azimuth,
                                              uint64_t azimuth_count,
                                              const double* elevation,
                                              uint64_t elevation_count,
                                              const DLTensor* direction_validity,
                                              int32_t requested_count,
                                              const DLTensor* requested_counts,
                                              double minimum_separation_rad,
                                              uint8_t partial_results,
                                              curf_angle_convention convention,
                                              uint8_t refine,
                                              int64_t angle_capacity,
                                              curf_tensor_requirements* spectrum_result,
                                              curf_tensor_requirements* direction_status_result,
                                              curf_angle_selection_requirements* result,
                                              int64_t* shapes,
                                              uint64_t shape_capacity,
                                              curf_error* error);

/** @} */

#ifdef __cplusplus
}
#endif
#endif
