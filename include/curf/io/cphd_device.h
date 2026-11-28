// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Optional CPHD CUDA decoding and file-to-device conveniences.
 */
#ifndef CURF_INCLUDE_CURF_IO_CPHD_DEVICE_H_
#define CURF_INCLUDE_CURF_IO_CPHD_DEVICE_H_

#include <cuda_runtime_api.h>

#include "curf/io/cphd.h"
#include "curf/io/cphd_writer.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Decode compact uint8 device bytes to complex64/128 [vectors,samples] on stream.
 * AmpSF, when required, is a matching device float64 [vectors] view. Supported output/scale
 * strides are positive and injective. Only exact compact CF8-to-complex64 in-place aliasing
 * is allowed; widening or partial overlap is invalid. Caller payloads survive stream completion.
 * Device factors must be finite and representable in sample precision; scaled finite values
 * must fit. These payload preconditions are not read back to the host; nonfinite device results
 * and asynchronous failures follow normal CUDA completion reporting. No sign conversion.
 * This initial device profile rejects capture before submission; zero vectors is validated.
 * @param[in] stored_bytes Borrowed compact uint8 device view containing stored big-endian signal
 * bytes.
 * @param[in] device_amp_sf Float64 [vectors] device scale factors for AMP_SF; null for NONE.
 * @param[out] output Caller-owned output payload; descriptor metadata is read-only.
 * @param[in] format Declared stored sample encoding; this profile supports CF8, CI4 and CI2.
 * @param[in] vectors Number of complete source vectors/records; nonnegative.
 * @param[in] samples Positive number of complex samples per vector.
 * @param[in] scaling Explicit amplitude policy: raw NONE or application of supplied AMP_SF.
 * @param[in] stream Borrowed CUDA execution stream.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_cphd_decode_signal_device(const DLTensor* stored_bytes,
                                                    const DLTensor* device_amp_sf,
                                                    const DLTensor* output,
                                                    curf_cphd_sample_format format,
                                                    int64_t vectors,
                                                    int64_t samples,
                                                    curf_cphd_amplitude_scaling scaling,
                                                    cudaStream_t stream,
                                                    curf_error* error);

/**
 * @brief Read stored samples and declared AmpSF, then enqueue upload/decode on the caller stream.
 * Retains lazy pinned/device staging on the file, bound to its first CUDA context. Sequential
 * calls internally serialize private staging and may wait for previous use. Close must not race
 * any host call.
 * Growth may allocate/wait. Close drains pending private work and consumes the handle even on
 * failure. The context must outlive the file and caller outputs survive stream completion.
 * File reads are synchronous. Return reports submission, not completion. Capture is rejected.
 * @param[in,out] file Open CPHD handle retaining serialized private host/device staging.
 * @param[out] output Caller-owned output payload; descriptor metadata is read-only.
 * @param[in] channel Zero-based index of the CPHD channel.
 * @param[in] first Zero-based index of the first vector in the selected channel.
 * @param[in] count Number of complete vectors to read; zero selects a validated no-op.
 * @param[in] stream Borrowed CUDA execution stream.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_cphd_read_signal_device(curf_cphd_file* file,
                                                  const DLTensor* output,
                                                  int64_t channel,
                                                  int64_t first,
                                                  int64_t count,
                                                  cudaStream_t stream,
                                                  curf_error* error);

/** @brief Copy device tensors, wait for transfer, then encode/write synchronously outside capture.
 * @param[in,out] writer Live unpublished product, with the host writer's ordering/failure rules.
 * @param[in] samples Borrowed complex64/128 [count,samples], retained through return.
 * @param[in] amp_sf Optional borrowed device float64 [count], retained through return.
 * @param[in] channel Channel index.
 * @param[in] first First vector.
 * @param[in] count Whole vector count.
 * @param[in] conversion Explicit narrowing/rounding permissions as in the host writer.
 * @param[in] stream Caller stream; all relevant copies complete before successful return.
 * @param[out] error Optional disjoint diagnostic. Capture is rejected before submission.
 */
CURF_API curf_status curf_cphd_write_signal_device(curf_cphd_writer* writer,
                                                   const DLTensor* samples,
                                                   const DLTensor* amp_sf,
                                                   int64_t channel,
                                                   int64_t first,
                                                   int64_t count,
                                                   curf_cphd_conversion conversion,
                                                   cudaStream_t stream,
                                                   curf_error* error);

#ifdef __cplusplus
}
#endif
#endif  // CURF_INCLUDE_CURF_IO_CPHD_DEVICE_H_
