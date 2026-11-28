// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Symmetric coefficient controls and explicit host/CUDA generation.
 */

#ifndef CURF_INCLUDE_CURF_SIGNAL_WINDOW_H_
#define CURF_INCLUDE_CURF_SIGNAL_WINDOW_H_

#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>
#include <stdint.h>

#include "curf/error.h"
#include "curf/export.h"

/**
 * @brief Select a supported symmetric window family.
 */
typedef uint32_t curf_window_type;
#define CURF_WINDOW_NONE UINT32_C(1)
#define CURF_WINDOW_HANN UINT32_C(2)
#define CURF_WINDOW_HAMMING UINT32_C(3)
#define CURF_WINDOW_BLACKMAN UINT32_C(4)
#define CURF_WINDOW_BLACKMAN_HARRIS UINT32_C(5)
#define CURF_WINDOW_KAISER UINT32_C(6)
#define CURF_WINDOW_CHEBYSHEV UINT32_C(7)
#define CURF_WINDOW_TAYLOR UINT32_C(8)
#define CURF_WINDOW_FLAT_TOP UINT32_C(9)
#define CURF_WINDOW_TUKEY UINT32_C(10)

/**
 * @brief Choose raw coefficients or unit mean (coherent-gain) normalization.
 */
typedef uint32_t curf_window_normalization;
#define CURF_WINDOW_NORMALIZATION_NONE UINT32_C(1)
#define CURF_WINDOW_NORMALIZATION_COHERENT_GAIN UINT32_C(2)

/**
 * @brief Host controls for symmetric generated windows, separate from supplied tap tensors.
 *
 * Symmetric families. Custom taps use a separate tensor, not this metadata record.
 */
typedef struct curf_window_spec {
  curf_window_type type;                    ///< Symmetric window family.
  curf_window_normalization normalization;  ///< Raw or unit-mean coefficients.
  uint32_t has_kaiser_beta;        ///< Zero or one; selects explicit beta when Kaiser is active.
  double sidelobe_attenuation_db;  ///< Positive attenuation for the active family, in decibels.
  double kaiser_beta;              ///< Finite nonnegative explicit Kaiser beta when selected.
  int32_t taylor_nbar;             ///< Positive Taylor near-constant-sidelobe count.
  double tukey_alpha;              ///< Tukey taper fraction in [0,1].
} curf_window_spec;

#define CURF_WINDOW_DEFAULTS \
  { 1, 2, 0, 30.0, 0.0, 4, 0.5 }
#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Validate selectors and active family parameters without generating coefficients.
 *
 * @param[in] spec Readable host record; inactive family controls are ignored.
 * @param[out] error Optional disjoint diagnostic record, cleared on success.
 * @return CURF_SUCCESS or CURF_ERROR_INVALID_ARGUMENT; input remains unchanged.
 */
CURF_API curf_status curf_window_spec_validate(const curf_window_spec* spec, curf_error* error);

/**
 * @brief Generate coefficients synchronously into explicitly selected CPU storage.
 *
 * Explicit synchronous host execution; CPU storage only, no stream or graph recording.
 *
 * @param[out] coefficients Caller-owned rank-one float32/64 CPU tensor.
 * @param[in] spec Optional readable host controls; NULL selects the default rectangular window.
 * @param[out] error Optional disjoint diagnostic record, cleared on success.
 * @return Host validation/generation status; no CUDA work is submitted or captured.
 */
CURF_API curf_status curf_generate_window_host(const DLTensor* coefficients,
                                               const curf_window_spec* spec,
                                               curf_error* error);

/**
 * @brief Generate symmetric real coefficients asynchronously on a CUDA stream.
 *
 * Output rank-one real float32/64 in CUDA or managed storage.
 * Pinned host output is unsupported: use device generation and an explicit ordered transfer.
 * Closed-form families evaluate directly on stream without allocation or cached coefficients.
 * Chebyshev/Taylor use cached host preparation and reject capture.
 * Closed-form capture retains caller payloads; library kernels remain resident until process exit.
 *
 * @param[out] coefficients Caller-owned rank-one float32/64 CUDA/managed tensor.
 * @param[in] spec Optional readable host controls; NULL selects the default rectangular window.
 * @param[in] stream CUDA stream receiving work; retain the payload until completion.
 * @param[out] error Optional disjoint submission diagnostics, cleared on success.
 * @return Host validation/submission status; observe asynchronous CUDA completion separately.
 * @note Host execution requires curf_generate_window_host(), never CPU pointer inference.
 */
CURF_API curf_status curf_generate_window(const DLTensor* coefficients,
                                          const curf_window_spec* spec,
                                          cudaStream_t stream,
                                          curf_error* error);
#ifdef __cplusplus
}
#endif
#endif  // CURF_INCLUDE_CURF_SIGNAL_WINDOW_H_
