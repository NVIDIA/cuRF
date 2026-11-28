// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** @file
 * @brief Checked C virtual channel assembly.
 */
#ifndef CURF_SIGNAL_VIRTUAL_ARRAY_H_
#define CURF_SIGNAL_VIRTUAL_ARRAY_H_

#include "curf/coordinates/virtual_array.h"
#include "curf/signal/tdm.h"

typedef struct curf_virtual_channel_assembly curf_virtual_channel_assembly;
typedef struct curf_tdm_virtual_channel_assembly curf_tdm_virtual_channel_assembly;
typedef struct curf_tdm_geometry {
  curf_virtual_geometry array;
  curf_tdm_schedule schedule;
} curf_tdm_geometry;

#ifdef __cplusplus
extern "C" {
#endif

/** Preparation copies geometry and uploads immutable maps on stream, waiting
 * for the upload. Keep preparation alive through execution and graph use.
 * Destroy on the originating CUDA device after dependent work has completed.
 * Preparation and functional assembly are eager-only. */
CURF_API curf_status curf_virtual_channel_assembly_create(curf_virtual_geometry array,
                                                          cudaStream_t stream,
                                                          curf_virtual_channel_assembly** output,
                                                          curf_error* error);
/** Prepare both the assembly mapping and sparse TDM firing slots. */
CURF_API curf_status
curf_tdm_virtual_channel_assembly_create(curf_tdm_geometry config,
                                         cudaStream_t stream,
                                         curf_tdm_virtual_channel_assembly** output,
                                         curf_error* error);
CURF_API void curf_virtual_channel_assembly_destroy(curf_virtual_channel_assembly* assembly);
CURF_API void curf_tdm_virtual_channel_assembly_destroy(
    curf_tdm_virtual_channel_assembly* assembly);
/** Borrow an assembly view through the lifetime of the scheduled handle. */
CURF_API const curf_virtual_channel_assembly* curf_tdm_virtual_channel_assembly_as_virtual(
    const curf_tdm_virtual_channel_assembly* assembly);
CURF_API curf_status
curf_virtual_channel_assembly_geometry(const curf_virtual_channel_assembly* assembly,
                                       double wavelength,
                                       curf_array_position* output,
                                       uint64_t capacity,
                                       uint64_t* channels,
                                       curf_error* error);

/** Replace TX with Channel, then remove RX, preserving other axes. */
CURF_API curf_status curf_assemble_virtual_prepared(const DLTensor* input,
                                                    const curf_virtual_channel_assembly* assembly,
                                                    const DLTensor* output,
                                                    int32_t tx_axis,
                                                    int32_t rx_axis,
                                                    cudaStream_t stream,
                                                    curf_error* error);
/** @brief Size prepared assembly with retained host metadata. */
CURF_API curf_status
curf_assemble_virtual_prepared_requirements(const DLTensor* input,
                                            const curf_virtual_channel_assembly* assembly,
                                            curf_tensor_requirements* output,
                                            int64_t* shape_storage,
                                            uint64_t shape_capacity,
                                            int32_t tx_axis,
                                            int32_t rx_axis,
                                            curf_error* error);

CURF_API curf_status curf_assemble_virtual(const DLTensor* input,
                                           curf_virtual_geometry array,
                                           const DLTensor* output,
                                           int32_t tx_axis,
                                           int32_t rx_axis,
                                           cudaStream_t stream,
                                           curf_error* error);
CURF_API curf_status curf_assemble_virtual_requirements(const DLTensor* input,
                                                        curf_virtual_geometry array,
                                                        curf_tensor_requirements* output,
                                                        int64_t* shape_storage,
                                                        uint64_t shape_capacity,
                                                        int32_t tx_axis,
                                                        int32_t rx_axis,
                                                        curf_error* error);

#ifdef __cplusplus
}
#endif
#endif
