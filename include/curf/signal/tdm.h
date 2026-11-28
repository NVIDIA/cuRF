// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** @file
 * @brief Checked C scheduled TDM layouts and compensation.
 */
#ifndef CURF_SIGNAL_TDM_H_
#define CURF_SIGNAL_TDM_H_

#include <cuda_runtime_api.h>

#include "curf/error.h"
#include "curf/export.h"
#include "curf/requirements.h"
#include "curf/signal/fft.h"

#define CURF_ASSUME_PRINCIPAL_INTERVAL UINT32_C(1)

/** Borrow a permutation of transmitters for the duration of the call. */
typedef struct curf_tdm_schedule {
  const int64_t* firing_order;
  uint64_t transmitters;
} curf_tdm_schedule;

#ifdef __cplusplus
extern "C" {
#endif

/**
 * The firing order is a host permutation giving the TX identity at each slot.
 * Layout calls support float32/64 and complex64/128. Compensation supports
 * complex64/128 and requires CURF_ASSUME_PRINCIPAL_INTERVAL.
 * The output is disjoint from the input. Axes can be negative.
 * Sizing reads host metadata only, using the standard two-pass protocol.
 * Schedules of up to 512 TX are copied into kernel arguments and support CUDA
 * Graph capture, including zero-work calls. Larger schedules use a staged
 * device upload and return CURF_ERROR_NOT_SUPPORTED during capture.
 * Computation and any temporary release are queued on the supplied stream.
 */
CURF_API curf_status curf_deinterleave_tdm(const DLTensor* input,
                                           const DLTensor* output,
                                           curf_tdm_schedule schedule,
                                           int32_t slow_time_axis,
                                           int32_t tx_output_axis,
                                           cudaStream_t stream,
                                           curf_error* error);
CURF_API curf_status curf_deinterleave_tdm_requirements(const DLTensor* input,
                                                        curf_tensor_requirements* output,
                                                        int64_t* shape_storage,
                                                        uint64_t shape_capacity,
                                                        curf_tdm_schedule schedule,
                                                        int32_t slow_time_axis,
                                                        int32_t tx_output_axis,
                                                        curf_error* error);

CURF_API curf_status curf_interleave_tdm(const DLTensor* input,
                                         const DLTensor* output,
                                         curf_tdm_schedule schedule,
                                         int32_t tx_axis,
                                         int32_t slow_time_axis,
                                         cudaStream_t stream,
                                         curf_error* error);
CURF_API curf_status curf_interleave_tdm_requirements(const DLTensor* input,
                                                      curf_tensor_requirements* output,
                                                      int64_t* shape_storage,
                                                      uint64_t shape_capacity,
                                                      curf_tdm_schedule schedule,
                                                      int32_t tx_axis,
                                                      int32_t slow_time_axis,
                                                      curf_error* error);

CURF_API curf_status curf_compensate_tdm(const DLTensor* input,
                                         const DLTensor* output,
                                         curf_tdm_schedule schedule,
                                         uint32_t principal_interval,
                                         int32_t tx_axis,
                                         int32_t doppler_axis,
                                         curf_spectrum_ordering ordering,
                                         cudaStream_t stream,
                                         curf_error* error);
CURF_API curf_status curf_compensate_tdm_requirements(const DLTensor* input,
                                                      curf_tensor_requirements* output,
                                                      int64_t* shape_storage,
                                                      uint64_t shape_capacity,
                                                      curf_tdm_schedule schedule,
                                                      uint32_t principal_interval,
                                                      int32_t tx_axis,
                                                      int32_t doppler_axis,
                                                      curf_spectrum_ordering ordering,
                                                      curf_error* error);

#ifdef __cplusplus
}
#endif
#endif
