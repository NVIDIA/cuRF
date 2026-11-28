// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SIGNAL_PULSE_COMPRESSION_H_
#define CURF_SIGNAL_PULSE_COMPRESSION_H_

#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>

#include "curf/error.h"
#include "curf/export.h"
#include "curf/requirements.h"
#include "curf/signal/fft.h"
#include "curf/signal/window.h"

typedef uint32_t curf_compression_output;
#define CURF_COMPRESSION_INPUT_LENGTH UINT32_C(1)
#define CURF_COMPRESSION_FULL UINT32_C(2)
#define CURF_COMPRESSION_VALID UINT32_C(3)

typedef uint32_t curf_compression_normalization;
#define CURF_COMPRESSION_NONE UINT32_C(1)
#define CURF_COMPRESSION_UNIT_ENERGY UINT32_C(2)
#define CURF_COMPRESSION_UNIT_PEAK UINT32_C(3)

#define CURF_REFERENCE_SUCCESS UINT32_C(0)
#define CURF_REFERENCE_NONFINITE UINT32_C(1)
#define CURF_REFERENCE_INVALID_NORMALIZATION UINT32_C(2)

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Zero-extended correlation with a supplied, unconjugated complex reference.
 * Complex float32 or float64 components must match. A rank-one reference is shared.
 * Otherwise reference rank matches input and each nonprocessing extent is one or matches input.
 * Output lags start at zero except in FULL mode, where they start at -(M-1).
 * Status is uint32 with the shape of the reference with its processing axis removed. A rank-one
 * reference has scalar status. A one-element vector may also hold scalar status. Nonempty
 * references are validated even for empty input batches. Failed references produce zero in all
 * affected windows. Completion and status observation are ordered on the supplied stream. Output
 * and status must be disjoint from all other tensors. Capture is unsupported. Input and reference
 * processing extents must be positive.
 */
CURF_API curf_status curf_pulse_compress(const DLTensor* input,
                                         const DLTensor* reference,
                                         const DLTensor* output,
                                         const DLTensor* reference_status,
                                         int32_t axis,
                                         curf_compression_output mode,
                                         curf_compression_normalization normalization,
                                         cudaStream_t stream,
                                         curf_error* error);

/** @brief Metadata-only query. Shape storage describes only the primary output. The status shape is
 * the reference shape with its processing axis removed. */
CURF_API curf_status curf_pulse_compress_requirements(const DLTensor* input,
                                                      const DLTensor* reference,
                                                      int32_t axis,
                                                      curf_compression_output mode,
                                                      curf_compression_normalization normalization,
                                                      curf_processing_requirements* output,
                                                      int64_t* output_shape,
                                                      uint64_t output_shape_capacity,
                                                      curf_error* error);

/** @brief Optional immutable reference and fixed input layout for repeated compression. */
typedef struct curf_prepared_pulse_compression curf_prepared_pulse_compression;

/** @brief Weighted filter design. Set exactly one of window and weights.
 * tap_count is explicit and at least the reference length. Generated windows use the closed
 * baseband interval and zero outside it. Supplied finite real weights match sample component
 * precision, use explicit ordering and define the design grid by their selected-axis extent.
 * Rank-one weights are shared. Otherwise use the same broadcast rules as the reference.
 */
typedef struct curf_pulse_weighting {
  int64_t tap_count;
  const curf_window_spec* window;
  const DLTensor* weights;
  curf_spectrum_ordering ordering;
  double sample_rate_hz, band_start_hz, band_end_hz;
} curf_pulse_weighting;

typedef struct curf_weighted_compression_requirements {
  curf_processing_requirements tensors;
  int64_t first_lag;
} curf_weighted_compression_requirements;

/** @brief Metadata-only sizing. Status shape is the broadcast of reference and weights with
 * the fast-time axis removed. The reported first lag offsets the physical axis.
 */
CURF_API curf_status
curf_pulse_compress_weighted_requirements(const DLTensor* input,
                                          const DLTensor* reference,
                                          const curf_pulse_weighting* weighting,
                                          int32_t axis,
                                          curf_compression_output mode,
                                          curf_compression_normalization normalization,
                                          curf_weighted_compression_requirements* requirements,
                                          int64_t* output_shape,
                                          uint64_t output_shape_capacity,
                                          int64_t* status_shape,
                                          uint64_t status_shape_capacity,
                                          curf_error* error);

/** @brief Design and apply linear, zero-extended weighted compression on an eager stream.
 * The filter is fixed independently of execution padding. Nonfinite values or unusable
 * normalization report device status and zero the affected outputs.
 */
CURF_API curf_status curf_pulse_compress_weighted(const DLTensor* input,
                                                  const DLTensor* reference,
                                                  const curf_pulse_weighting* weighting,
                                                  const DLTensor* output,
                                                  const DLTensor* reference_status,
                                                  int32_t axis,
                                                  curf_compression_output mode,
                                                  curf_compression_normalization normalization,
                                                  cudaStream_t stream,
                                                  curf_error* error);

/** @brief Own the designed coefficients and status through the existing prepared lifecycle. */
CURF_API curf_status
curf_prepared_pulse_compression_create_weighted(const DLTensor* input_metadata,
                                                const DLTensor* reference,
                                                const curf_pulse_weighting* weighting,
                                                int32_t axis,
                                                curf_compression_output mode,
                                                curf_compression_normalization normalization,
                                                cudaStream_t stream,
                                                curf_prepared_pulse_compression** output,
                                                curf_error* error);

/** @brief Prepare and validate a device reference. Input metadata is host-only.
 * The creation stream completes before return. The source reference and descriptors may then
 * be released or changed. Use the functional requirements query for output and status sizing.
 * The caller supplies a null handle slot. Creation leaves that slot unchanged on failure.
 */
CURF_API curf_status
curf_prepared_pulse_compression_create(const DLTensor* input_metadata,
                                       const DLTensor* reference,
                                       int32_t axis,
                                       curf_compression_output mode,
                                       curf_compression_normalization normalization,
                                       cudaStream_t stream,
                                       curf_prepared_pulse_compression** output,
                                       curf_error* error);

/** @brief Inspect immutable output/status metadata and the first lag of either prepared form.
 * The query is host-only and needs no current CUDA context. Each optional shape buffer uses the
 * corresponding reported rank. Failure preserves the record and shape buffers. Serialize queries
 * with handle destruction.
 */
CURF_API curf_status
curf_prepared_pulse_compression_requirements(const curf_prepared_pulse_compression* owner,
                                             curf_weighted_compression_requirements* requirements,
                                             int64_t* output_shape,
                                             uint64_t output_shape_capacity,
                                             int64_t* status_shape,
                                             uint64_t status_shape_capacity,
                                             curf_error* error);

/** @brief Run with caller-owned output and status on the creation stream and context.
 * Serialize owner calls. Eager execution followed by stream completion warms the signature.
 * A warmed handle supports one live captured graph, with fixed tensor addresses and independent
 * payload updates between launches. Launch on the creation stream. Wait for graph retirement after
 * releasing all graph and executable references before eager reuse. Borrowed tensors must outlive
 * queued work.
 */
CURF_API curf_status curf_prepared_pulse_compression_run(curf_prepared_pulse_compression* owner,
                                                         const DLTensor* input,
                                                         const DLTensor* output,
                                                         const DLTensor* reference_status,
                                                         cudaStream_t stream,
                                                         curf_error* error);

/** @brief Wait on the host for graph retirement acknowledgement.
 * Release every graph, executable and clone before waiting. The caller must serialize owner calls.
 */
CURF_API curf_status curf_prepared_pulse_compression_wait_for_graph_retirement(
    const curf_prepared_pulse_compression* owner,
    curf_error* error);

/** @brief Drain and synchronously close under the creation context.
 * Refuses while graphs still retain the resource. Failure preserves the handle. Success clears
 * the handle slot. A null handle in a valid slot is a no-op. Close before destroying the context.
 */
CURF_API curf_status curf_prepared_pulse_compression_close(curf_prepared_pulse_compression** owner,
                                                           curf_error* error);

/** @brief Relinquish the handle. Storage is retired after submissions and captured graphs finish.
 */
CURF_API void curf_prepared_pulse_compression_destroy(curf_prepared_pulse_compression* owner);

#ifdef __cplusplus
}
#endif
#endif
