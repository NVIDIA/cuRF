// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SIGNAL_SPECTRAL_H_
#define CURF_SIGNAL_SPECTRAL_H_
#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>

#include "curf/error.h"
#include "curf/export.h"
#include "curf/requirements.h"
#include "curf/signal/fft.h"
#include "curf/signal/window.h"
#ifdef __cplusplus
extern "C" {
#endif
/**
 * @brief Window, pad and forward-transform one axis, preserving independent leading dimensions.
 * Real float/double input produces N/2+1 complex bins; complex input produces N.
 * fft_length zero uses the selected extent; truncation and centered real spectra are rejected.
 * Windows apply before padding. Supplied taps match the unpadded extent and retain scale;
 * a non-NONE generated window conflicts with supplied taps. Output is disjoint from samples/taps.
 * Arbitrary logical rank is supported with disclosed internal packing. Explicit
 * non-singleton strides must be positive and separated: sort axes by stride,
 * start occupied=1, require stride>=occupied, then add (extent-1)*stride to occupied.
 * Singleton/empty axes are ignored. This sufficient injectivity rule rejects some
 * injective views (shape [3,2], strides [2,3]); compact/pitched/permuted views that
 * pass it are accepted. Requirements queries apply the same input check without
 * payload access. See docs/reference/core/tensors.md, "Checked F1 stride rule".
 * Generated windows are prepared outside capture; supplied taps may change on replay.
 * Host success reports submission. Caller allocations survive all queued/captured use.
 */
CURF_API curf_status curf_windowed_spectrum(const DLTensor* input,
                                            const DLTensor* taps,
                                            const DLTensor* output,
                                            int32_t axis,
                                            int64_t fft_length,
                                            const curf_window_spec* window,
                                            curf_fft_normalization normalization,
                                            curf_spectrum_ordering ordering,
                                            cudaStream_t stream,
                                            curf_error* error);
/** @brief Metadata-only, two-pass output sizing; payloads may be null; failure preserves output. */
CURF_API curf_status curf_windowed_spectrum_requirements(const DLTensor* input,
                                                         const DLTensor* taps,
                                                         curf_tensor_requirements* output,
                                                         int64_t* shape_storage,
                                                         uint64_t shape_capacity,
                                                         int32_t axis,
                                                         int64_t fft_length,
                                                         const curf_window_spec* window,
                                                         curf_fft_normalization normalization,
                                                         curf_spectrum_ordering ordering,
                                                         curf_error* error);
/** @brief Forward fast-time spectrum on the final axis, including rank-one input; no dechirping. */
CURF_API curf_status curf_range_fft(const DLTensor* input,
                                    const DLTensor* taps,
                                    const DLTensor* output,
                                    int64_t fft_length,
                                    const curf_window_spec* window,
                                    curf_fft_normalization normalization,
                                    cudaStream_t stream,
                                    curf_error* error);
/** @brief Range FFT metadata-only sizing with the same window and length controls. */
CURF_API curf_status curf_range_fft_requirements(const DLTensor* input,
                                                 const DLTensor* taps,
                                                 curf_tensor_requirements* output,
                                                 int64_t* shape_storage,
                                                 uint64_t shape_capacity,
                                                 int64_t fft_length,
                                                 const curf_window_spec* window,
                                                 curf_fft_normalization normalization,
                                                 curf_error* error);
/** @brief Complex slow-time spectrum on an explicit axis; no implicit clutter filtering. */
CURF_API curf_status curf_doppler_fft(const DLTensor* input,
                                      const DLTensor* taps,
                                      const DLTensor* output,
                                      int32_t axis,
                                      int64_t fft_length,
                                      const curf_window_spec* window,
                                      curf_fft_normalization normalization,
                                      curf_spectrum_ordering ordering,
                                      cudaStream_t stream,
                                      curf_error* error);
/** @brief Doppler FFT metadata-only sizing; input must have complex float/double components. */
CURF_API curf_status curf_doppler_fft_requirements(const DLTensor* input,
                                                   const DLTensor* taps,
                                                   curf_tensor_requirements* output,
                                                   int64_t* shape_storage,
                                                   uint64_t shape_capacity,
                                                   int32_t axis,
                                                   int64_t fft_length,
                                                   const curf_window_spec* window,
                                                   curf_fft_normalization normalization,
                                                   curf_spectrum_ordering ordering,
                                                   curf_error* error);
#ifdef __cplusplus
}
#endif
#endif
