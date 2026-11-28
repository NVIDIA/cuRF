// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** @file
 * @brief Checked C snapshot gathering.
 */
#ifndef CURF_SIGNAL_SNAPSHOT_H_
#define CURF_SIGNAL_SNAPSHOT_H_

#include "curf/signal/virtual_array.h"

#define CURF_SNAPSHOT_WRAP UINT32_C(1)
#define CURF_SNAPSHOT_MASK UINT32_C(2)
#define CURF_SNAPSHOT_SHIFT UINT32_C(3)
#define CURF_SNAPSHOT_INVALID_COUNT UINT32_C(1)
#define CURF_SNAPSHOT_INVALID_INDEX UINT32_C(2)
#define CURF_SNAPSHOT_INVALID_FOLD UINT32_C(4)

typedef struct curf_snapshot_options {
  int64_t doppler_half_width;
  int64_t range_half_width;
  uint32_t doppler_boundary;
  uint32_t range_boundary;
} curf_snapshot_options;

typedef struct curf_snapshot_requirements {
  curf_tensor_requirements samples;
  curf_tensor_requirements validity;
  curf_tensor_requirements validation_status;
} curf_snapshot_requirements;

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Source B+(Channel,Doppler,Range). Per-item selection is int64 B+(N,2);
 * global selection is int64 (N,rank(B)+2) with explicit leading coordinates.
 * Outputs are B+(N,Channel,Look), B+(N,Look), and B for per-item calls,
 * with B removed for global calls. Look order is Doppler-major. Counts and
 * status use B (rank zero or [1] for unbatched/global). Absent counts activate
 * all rows. Inactive rows and masked samples are unspecified.
 * Sizing concatenates sample, validity and status shapes in shape_storage.
 */
CURF_API curf_status curf_gather_snapshots(const DLTensor* input,
                                           const DLTensor* indices,
                                           const DLTensor* valid_rows,
                                           const DLTensor* samples,
                                           const DLTensor* validity,
                                           const DLTensor* validation_status,
                                           curf_snapshot_options options,
                                           cudaStream_t stream,
                                           curf_error* error);
CURF_API curf_status curf_gather_snapshots_requirements(const DLTensor* input,
                                                        const DLTensor* indices,
                                                        const DLTensor* valid_rows,
                                                        curf_snapshot_requirements* output,
                                                        int64_t* shape_storage,
                                                        uint64_t shape_capacity,
                                                        curf_snapshot_options options,
                                                        curf_error* error);

CURF_API curf_status curf_gather_indexed_snapshots(const DLTensor* input,
                                                   const DLTensor* indices,
                                                   const DLTensor* valid_rows,
                                                   const DLTensor* samples,
                                                   const DLTensor* validity,
                                                   const DLTensor* validation_status,
                                                   curf_snapshot_options options,
                                                   cudaStream_t stream,
                                                   curf_error* error);
CURF_API curf_status curf_gather_indexed_snapshots_requirements(const DLTensor* input,
                                                                const DLTensor* indices,
                                                                const DLTensor* valid_rows,
                                                                curf_snapshot_requirements* output,
                                                                int64_t* shape_storage,
                                                                uint64_t shape_capacity,
                                                                curf_snapshot_options options,
                                                                curf_error* error);

/** Source is B+(TX,RX,Doppler,Range). Folds are int64 B+(N).
 * Supply folds with principal_interval=0, or omit folds and explicitly
 * request CURF_ASSUME_PRINCIPAL_INTERVAL. The prepared map and firing
 * slots stay live through graph use. */
CURF_API curf_status curf_gather_tdm_snapshots(const DLTensor* input,
                                               const DLTensor* indices,
                                               const DLTensor* folds,
                                               const DLTensor* valid_rows,
                                               const curf_tdm_virtual_channel_assembly* assembly,
                                               const DLTensor* samples,
                                               const DLTensor* validity,
                                               const DLTensor* validation_status,
                                               uint32_t principal_interval,
                                               curf_spectrum_ordering ordering,
                                               curf_snapshot_options options,
                                               cudaStream_t stream,
                                               curf_error* error);
CURF_API curf_status
curf_gather_tdm_snapshots_requirements(const DLTensor* input,
                                       const DLTensor* indices,
                                       const DLTensor* folds,
                                       const DLTensor* valid_rows,
                                       const curf_tdm_virtual_channel_assembly* assembly,
                                       curf_snapshot_requirements* output,
                                       int64_t* shape_storage,
                                       uint64_t shape_capacity,
                                       uint32_t principal_interval,
                                       curf_spectrum_ordering ordering,
                                       curf_snapshot_options options,
                                       curf_error* error);

/** @brief Eager sparse TDM with a temporary map from host geometry and schedule.
 * Execution can wait for upload, then queues work and release in stream order.
 * Capture returns CURF_ERROR_NOT_SUPPORTED. The query reads host metadata only.
 */
CURF_API curf_status curf_gather_tdm_snapshots_with_geometry(const DLTensor* input,
                                                             const DLTensor* indices,
                                                             const DLTensor* folds,
                                                             const DLTensor* valid_rows,
                                                             const DLTensor* samples,
                                                             const DLTensor* validity,
                                                             const DLTensor* validation_status,
                                                             curf_tdm_geometry config,
                                                             uint32_t principal,
                                                             curf_spectrum_ordering ordering,
                                                             curf_snapshot_options options,
                                                             cudaStream_t stream,
                                                             curf_error* error);

CURF_API curf_status
curf_gather_tdm_snapshots_with_geometry_requirements(const DLTensor* input,
                                                     const DLTensor* indices,
                                                     const DLTensor* folds,
                                                     const DLTensor* valid_rows,
                                                     curf_snapshot_requirements* output,
                                                     int64_t* shape_storage,
                                                     uint64_t shape_capacity,
                                                     curf_tdm_geometry config,
                                                     uint32_t principal,
                                                     curf_spectrum_ordering ordering,
                                                     curf_snapshot_options options,
                                                     curf_error* error);

#ifdef __cplusplus
}
#endif
#endif
