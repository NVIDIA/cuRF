// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_COORDINATES_FMCW_AXES_H_
#define CURF_COORDINATES_FMCW_AXES_H_
#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>

#include "curf/error.h"
#include "curf/export.h"
#include "curf/precision.h"
#include "curf/requirements.h"
#include "curf/signal/fft.h"
/** @brief Explicit complex full-spectrum or real nonnegative half-spectrum interpretation. */
typedef uint32_t curf_fmcw_range_spectrum;
#define CURF_FMCW_COMPLEX_FULL UINT32_C(1)
#define CURF_FMCW_REAL_HALF UINT32_C(2)
#ifdef __cplusplus
extern "C" {
#endif
/** @brief Monostatic nominal range bins, separate from processing and MapAxes geometry.
 * Complex full: -c*f/(2*slope), with signed natural-order frequencies including negative
 * even-N Nyquist. Real half: c*f/(2*abs(slope)). Explicit FFT length determines bin spacing.
 * The output vector has N or floor(N/2)+1 real float/double elements respectively.
 * Sample rate and propagation speed are positive; signed slope is nonzero; all are finite.
 * Host preparation/upload waits for staging retirement; capture is rejected.
 */
CURF_API curf_status curf_generate_fmcw_range_axis(const DLTensor* output,
                                                   int64_t fft_length,
                                                   double sample_rate_hz,
                                                   double slope_hz_per_s,
                                                   curf_fmcw_range_spectrum spectrum,
                                                   double propagation_speed_m_per_s,
                                                   cudaStream_t stream,
                                                   curf_error* error);
/** @brief Tensor-free output sizing with the same explicit physical interpretation. */
CURF_API curf_status curf_generate_fmcw_range_axis_requirements(int64_t fft_length,
                                                                double sample_rate_hz,
                                                                double slope_hz_per_s,
                                                                curf_fmcw_range_spectrum spectrum,
                                                                double propagation_speed_m_per_s,
                                                                curf_precision precision,
                                                                curf_tensor_requirements* output,
                                                                int64_t* shape_storage,
                                                                uint64_t shape_capacity,
                                                                curf_error* error);
/** @brief Receding-positive monostatic velocity v=-c*f_d/(2*carrier).
 * Slow-time interval is explicit per channel/TX; no MIMO schedule is inferred.
 * Output extent determines FFT length. Natural/centered order is explicit.
 * Carrier, interval and propagation speed are finite/positive. Host preparation
 * uploads to a positive-strided real vector and waits; capture is rejected.
 */
CURF_API curf_status curf_generate_velocity_axis(const DLTensor* output,
                                                 double carrier_hz,
                                                 double slow_time_interval_s,
                                                 curf_spectrum_ordering ordering,
                                                 double propagation_speed_m_per_s,
                                                 cudaStream_t stream,
                                                 curf_error* error);
/** @brief Tensor-free velocity-axis sizing; bins is the slow-time FFT length. */
CURF_API curf_status curf_generate_velocity_axis_requirements(int64_t bins,
                                                              double carrier_hz,
                                                              double slow_time_interval_s,
                                                              curf_spectrum_ordering ordering,
                                                              double propagation_speed_m_per_s,
                                                              curf_precision precision,
                                                              curf_tensor_requirements* output,
                                                              int64_t* shape_storage,
                                                              uint64_t shape_capacity,
                                                              curf_error* error);
#ifdef __cplusplus
}
#endif
#endif
