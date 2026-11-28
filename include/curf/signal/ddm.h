// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Checked explicit FMCW DDM processing for centered Doppler spectra.
 */
#ifndef CURF_SIGNAL_DDM_H_
#define CURF_SIGNAL_DDM_H_

#include "curf/signal/snapshot.h"

typedef struct curf_ddm_band_spec {
  const double* offsets;
  uint64_t num_tx;
  int64_t guard_bins;
} curf_ddm_band_spec;

typedef struct curf_ddm_band_requirements {
  curf_tensor_requirements output;
  int64_t band_extent;
  int64_t centered_axis_start;
} curf_ddm_band_requirements;

typedef struct curf_ddm_power_requirements {
  curf_ddm_band_requirements bands;
  int64_t nominal_looks;
} curf_ddm_power_requirements;

typedef struct curf_ddm_snapshot_requirements {
  curf_snapshot_requirements snapshots;
  int64_t band_extent;
  int64_t centered_axis_start;
} curf_ddm_snapshot_requirements;

#ifdef __cplusplus
extern "C" {
#endif

/** Roots are copied during the call. Output is a complex [TX, code length] tensor. */
CURF_API curf_status curf_generate_zadoff_chu_codes(const int64_t* roots,
                                                    uint64_t root_count,
                                                    const DLTensor* output,
                                                    cudaStream_t stream,
                                                    curf_error* error);

/** Input and output are complex with matching precision. A null initial_codes selects unity. */
CURF_API curf_status curf_demultiplex_ddm_bands(const DLTensor* input,
                                                const DLTensor* initial_codes,
                                                const DLTensor* output,
                                                curf_ddm_band_spec bands,
                                                int32_t doppler_axis,
                                                int32_t tx_output_axis,
                                                cudaStream_t stream,
                                                curf_error* error);
CURF_API curf_status curf_demultiplex_ddm_bands_requirements(const DLTensor* input,
                                                             curf_ddm_band_spec bands,
                                                             int32_t doppler_axis,
                                                             int32_t tx_output_axis,
                                                             curf_ddm_band_requirements* output,
                                                             int64_t* shape,
                                                             uint64_t shape_capacity,
                                                             curf_error* error);

/** Folded power removes the RX axis and retains the other independent axes. */
CURF_API curf_status curf_fold_ddm_power(const DLTensor* input,
                                         const DLTensor* output,
                                         curf_ddm_band_spec bands,
                                         int32_t receiver_axis,
                                         int32_t doppler_axis,
                                         cudaStream_t stream,
                                         curf_error* error);
CURF_API curf_status curf_fold_ddm_power_requirements(const DLTensor* input,
                                                      curf_ddm_band_spec bands,
                                                      int32_t receiver_axis,
                                                      int32_t doppler_axis,
                                                      curf_ddm_power_requirements* output,
                                                      int64_t* shape,
                                                      uint64_t shape_capacity,
                                                      curf_error* error);

/** Code samples have shape [TX, D]. Output retains the full centered Doppler extent D. */
CURF_API curf_status curf_correlate_ddm_codes(const DLTensor* input,
                                              const DLTensor* code_samples,
                                              const DLTensor* output,
                                              int32_t doppler_axis,
                                              int32_t tx_output_axis,
                                              cudaStream_t stream,
                                              curf_error* error);
CURF_API curf_status curf_correlate_ddm_codes_requirements(const DLTensor* input,
                                                           const DLTensor* code_samples,
                                                           int32_t doppler_axis,
                                                           int32_t tx_output_axis,
                                                           curf_tensor_requirements* output,
                                                           int64_t* shape,
                                                           uint64_t shape_capacity,
                                                           curf_error* error);

/** Sparse source is B+(RX,Doppler,Range); selections use the reduced grid. */
CURF_API curf_status curf_gather_ddm_snapshots(const DLTensor* input,
                                               const DLTensor* indices,
                                               const DLTensor* folds,
                                               const DLTensor* initial_codes,
                                               const DLTensor* valid_rows,
                                               const DLTensor* samples,
                                               const DLTensor* validity,
                                               const DLTensor* validation_status,
                                               curf_ddm_band_spec bands,
                                               curf_virtual_geometry geometry,
                                               uint32_t principal,
                                               curf_snapshot_options options,
                                               cudaStream_t stream,
                                               curf_error* error);
/** Reuse a prepared virtual map. Keep it alive through execution and captured graphs. */
CURF_API curf_status
curf_gather_ddm_snapshots_prepared(const DLTensor* input,
                                   const DLTensor* indices,
                                   const DLTensor* folds,
                                   const DLTensor* initial_codes,
                                   const DLTensor* valid_rows,
                                   const DLTensor* samples,
                                   const DLTensor* validity,
                                   const DLTensor* validation_status,
                                   curf_ddm_band_spec bands,
                                   const curf_virtual_channel_assembly* geometry,
                                   uint32_t principal,
                                   curf_snapshot_options options,
                                   cudaStream_t stream,
                                   curf_error* error);
CURF_API curf_status curf_gather_ddm_snapshots_requirements(const DLTensor* input,
                                                            const DLTensor* indices,
                                                            const DLTensor* folds,
                                                            const DLTensor* initial_codes,
                                                            const DLTensor* valid_rows,
                                                            curf_ddm_band_spec bands,
                                                            curf_virtual_geometry geometry,
                                                            uint32_t principal,
                                                            curf_snapshot_options options,
                                                            curf_ddm_snapshot_requirements* output,
                                                            int64_t* shape,
                                                            uint64_t shape_capacity,
                                                            curf_error* error);
CURF_API curf_status
curf_gather_ddm_snapshots_prepared_requirements(const DLTensor* input,
                                                const DLTensor* indices,
                                                const DLTensor* folds,
                                                const DLTensor* initial_codes,
                                                const DLTensor* valid_rows,
                                                curf_ddm_band_spec bands,
                                                const curf_virtual_channel_assembly* geometry,
                                                uint32_t principal,
                                                curf_snapshot_options options,
                                                curf_ddm_snapshot_requirements* output,
                                                int64_t* shape,
                                                uint64_t shape_capacity,
                                                curf_error* error);

#ifdef __cplusplus
}
#endif
#endif
