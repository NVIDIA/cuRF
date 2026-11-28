// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_COORDINATES_PULSED_AXES_H_
#define CURF_COORDINATES_PULSED_AXES_H_
#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>

#include "curf/error.h"
#include "curf/export.h"
#include "curf/precision.h"
#include "curf/requirements.h"
#include "curf/signal/fft.h"
#ifdef __cplusplus
extern "C" {
#endif

/** @brief Signed forward-DFT frequency bins on a uniform pulse grid. Execution uses host staging
 * and may wait. */
CURF_API curf_status curf_generate_doppler_frequency_axis(const DLTensor* output,
                                                          double pulse_interval_s,
                                                          curf_spectrum_ordering ordering,
                                                          cudaStream_t stream,
                                                          curf_error* error);
CURF_API curf_status
curf_generate_doppler_frequency_axis_requirements(int64_t bins,
                                                  double pulse_interval_s,
                                                  curf_spectrum_ordering ordering,
                                                  curf_precision precision,
                                                  curf_tensor_requirements* output,
                                                  int64_t* shape,
                                                  uint64_t capacity,
                                                  curf_error* error);

/** @brief Monostatic two-way range for an explicit first reference-relative delay. Execution uses
 * host staging and may wait. */
CURF_API curf_status curf_generate_pulsed_range_axis(const DLTensor* output,
                                                     double sample_rate_hz,
                                                     double first_delay_s,
                                                     double propagation_speed_m_per_s,
                                                     cudaStream_t stream,
                                                     curf_error* error);
CURF_API curf_status curf_generate_pulsed_range_axis_requirements(int64_t bins,
                                                                  double sample_rate_hz,
                                                                  double first_delay_s,
                                                                  double propagation_speed_m_per_s,
                                                                  curf_precision precision,
                                                                  curf_tensor_requirements* output,
                                                                  int64_t* shape,
                                                                  uint64_t capacity,
                                                                  curf_error* error);

#ifdef __cplusplus
}
#endif
#endif
