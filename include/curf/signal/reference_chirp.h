// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SIGNAL_REFERENCE_CHIRP_H_
#define CURF_SIGNAL_REFERENCE_CHIRP_H_
#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>

#include "curf/error.h"
#include "curf/export.h"
#include "curf/precision.h"
#include "curf/requirements.h"
#ifdef __cplusplus
extern "C" {
#endif
/** @brief Unit-amplitude exp(+i*pi*slope*(s/fs)^2), with zero initial phase/frequency.
 * Output is a positive-strided complex float/double vector. Slope is finite/nonzero;
 * sample rate is finite/positive. GPU form prepares on host, uploads and waits to
 * retire staging. It rejects capture. No sample input or automatic dechirping.
 */
CURF_API curf_status curf_generate_reference_chirp(const DLTensor* output,
                                                   double slope_hz_per_s,
                                                   double sample_rate_hz,
                                                   cudaStream_t stream,
                                                   curf_error* error);
/** @brief Synchronous host generation into CPU complex float/double storage. */
CURF_API curf_status curf_generate_reference_chirp_host(const DLTensor* output,
                                                        double slope_hz_per_s,
                                                        double sample_rate_hz,
                                                        curf_error* error);
/** @brief Tensor-free metadata sizing; samples must be positive and precision float32/float64. */
CURF_API curf_status curf_generate_reference_chirp_requirements(int64_t samples,
                                                                double slope_hz_per_s,
                                                                double sample_rate_hz,
                                                                curf_precision precision,
                                                                curf_tensor_requirements* output,
                                                                int64_t* shape_storage,
                                                                uint64_t shape_capacity,
                                                                curf_error* error);
#ifdef __cplusplus
}
#endif
#endif
