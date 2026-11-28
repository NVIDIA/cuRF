// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <math.h>
#include <stdio.h>

#include "curf/coordinates/fmcw_axes.h"
#include "curf/signal/conditioning.h"
#include "curf/signal/notch.h"
#include "curf/signal/reference_chirp.h"
#include "curf/signal/spectral.h"

/** @brief Exercise metadata-only sizing and a real-to-complex transform from strict C11. */
int main(void) {
  float* input = NULL;
  float* output = NULL;
  int64_t samples = 5, bins = 4;
  DLTensor source = {NULL, {kDLCUDAManaged, 0}, 1, {kDLFloat, 32, 1}, &samples, NULL, 0};
  DLTensor destination = {NULL, {kDLCUDAManaged, 0}, 1, {kDLComplex, 64, 1}, &bins, NULL, 0};
  curf_tensor_requirements requirements = {0};
  curf_error error = CURF_ERROR_INIT;
  int result = 1;
  if (curf_range_fft_requirements(&source,
                                  NULL,
                                  &requirements,
                                  NULL,
                                  0,
                                  7,
                                  NULL,
                                  CURF_FFT_BACKWARD,
                                  &error) != CURF_SUCCESS ||
      requirements.ndim != 1 || requirements.storage_bytes != 8 * sizeof(float))
    goto cleanup;
  if (cudaMallocManaged((void**)&input, 5 * sizeof(float), cudaMemAttachGlobal) != cudaSuccess ||
      cudaMallocManaged((void**)&output, 8 * sizeof(float), cudaMemAttachGlobal) != cudaSuccess)
    goto cleanup;
  source.data = input;
  destination.data = output;
  for (int i = 0; i < 5; ++i) input[i] = (float)(i + 1);
  if (curf_range_fft(&source,
                     NULL,
                     &destination,
                     7,
                     NULL,
                     CURF_FFT_BACKWARD,
                     cudaStreamPerThread,
                     &error) != CURF_SUCCESS ||
      cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess)
    goto cleanup;
  if (fabsf(output[0] - 15) > 1e-5f || fabsf(output[1]) > 1e-5f) goto cleanup;
  if (curf_generate_reference_chirp(&destination, 1e9, 1e6, cudaStreamPerThread, &error) !=
          CURF_SUCCESS ||
      fabsf(output[0] - 1) > 1e-6f || fabsf(output[1]) > 1e-6f)
    goto cleanup;
  if (curf_generate_fmcw_range_axis(&source,
                                    5,
                                    1e6,
                                    1e9,
                                    CURF_FMCW_COMPLEX_FULL,
                                    3e8,
                                    cudaStreamPerThread,
                                    &error) != CURF_SUCCESS ||
      fabsf(input[1] + 30000) > 1e-3f)
    goto cleanup;
  if (curf_generate_velocity_axis(&source,
                                  10e9,
                                  .001,
                                  CURF_SPECTRUM_CENTERED,
                                  3e8,
                                  cudaStreamPerThread,
                                  &error) != CURF_SUCCESS ||
      fabsf(input[2]) > 1e-6f)
    goto cleanup;
  {
    DLTensor magnitude = source;
    magnitude.shape = &bins;
    const int32_t integrate = 0;
    if (curf_power_requirements(&destination, &integrate, 1, &requirements, NULL, 0, &error) !=
            CURF_SUCCESS ||
        requirements.ndim != 0 || requirements.storage_bytes != sizeof(float))
      goto cleanup;
    // The generated reference has unit amplitude; power preserves the input extent.
    if (curf_power(&destination, &magnitude, NULL, 0, cudaStreamPerThread, &error) !=
            CURF_SUCCESS ||
        cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess)
      goto cleanup;
    for (int i = 0; i < 4; ++i)
      if (fabsf(input[i] - 1) > 1e-6f) goto cleanup;
    magnitude.ndim = 0;
    magnitude.shape = NULL;
    if (curf_power(&destination, &magnitude, &integrate, 1, cudaStreamPerThread, &error) !=
            CURF_SUCCESS ||
        cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess || fabsf(input[0] - 4) > 1e-6f)
      goto cleanup;
  }
  {
    curf_processing_requirements clutter = {0};
    DLTensor filtered = source;
    filtered.data = output;
    for (int i = 0; i < 5; ++i) input[i] = (float)(i + 1);
    if (curf_suppress_clutter_requirements(&source,
                                           NULL,
                                           &clutter,
                                           NULL,
                                           0,
                                           -1,
                                           CURF_CLUTTER_MEAN_SUBTRACTION,
                                           &error) != CURF_SUCCESS ||
        clutter.output.storage_bytes != 5 * sizeof(float) || clutter.flags != 0 ||
        curf_suppress_clutter(&source,
                              NULL,
                              &filtered,
                              NULL,
                              -1,
                              CURF_CLUTTER_MEAN_SUBTRACTION,
                              cudaStreamPerThread,
                              &error) != CURF_SUCCESS ||
        cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess)
      goto cleanup;
    for (int i = 0; i < 5; ++i)
      if (fabsf(output[i] - (float)(i - 2)) > 1e-6f) goto cleanup;
    if (curf_suppress_clutter_requirements(&source,
                                           NULL,
                                           &clutter,
                                           NULL,
                                           0,
                                           0,
                                           CURF_CLUTTER_DOUBLE_DELAY_PRESERVE_LENGTH,
                                           &error) != CURF_SUCCESS ||
        clutter.output.storage_bytes != 5 * sizeof(float) || clutter.flags != 0 ||
        curf_suppress_clutter(&source,
                              NULL,
                              &filtered,
                              NULL,
                              0,
                              CURF_CLUTTER_DOUBLE_DELAY_PRESERVE_LENGTH,
                              cudaStreamPerThread,
                              &error) != CURF_SUCCESS ||
        cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess)
      goto cleanup;
    for (int i = 0; i < 5; ++i)
      if (output[i] != (i == 0 || i == 4 ? 1.0f : 0.0f)) goto cleanup;
    filtered.shape = &bins;
    if (curf_suppress_clutter(&source,
                              NULL,
                              &filtered,
                              NULL,
                              0,
                              CURF_CLUTTER_SINGLE_DELAY,
                              cudaStreamPerThread,
                              &error) != CURF_SUCCESS ||
        cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess)
      goto cleanup;
    for (int i = 0; i < 4; ++i)
      if (fabsf(output[i] - 1) > 1e-6f) goto cleanup;
  }
  {
    int64_t notch_shape[2] = {4, 1};
    DLTensor samples_view = destination, filtered = destination, velocities = source, status = {0};
    samples_view.ndim = filtered.ndim = 2;
    samples_view.shape = filtered.shape = notch_shape;
    samples_view.data = output;
    filtered.data = input;
    velocities.shape = &bins;
    // Reuse disjoint storage after prior checks; status occupies the fifth input float.
    status.data = input + 4;
    status.device = source.device;
    status.dtype = (DLDataType){kDLUInt, 32, 1};
    velocities.data = output;
    // A separate host-visible vector is needed to keep axis disjoint from filtered output.
    // Allocate it temporarily for this strict C11 API check.
    float* velocity_data = NULL;
    if (cudaMallocManaged((void**)&velocity_data, 4 * sizeof(float), cudaMemAttachGlobal) !=
        cudaSuccess)
      goto cleanup;
    velocities.data = velocity_data;
    for (int i = 0; i < 4; ++i) {
      velocity_data[i] = (float)(i - 2);
      output[2 * i] = 1;
      output[2 * i + 1] = .5f;
    }
    // The complex filtered result requires eight floats, so use a separate allocation.
    float* filtered_data = NULL;
    if (cudaMallocManaged((void**)&filtered_data, 8 * sizeof(float), cudaMemAttachGlobal) !=
        cudaSuccess) {
      (void)cudaFree(velocity_data);
      goto cleanup;
    }
    filtered.data = filtered_data;
    const curf_status notch_result = curf_velocity_notch(&samples_view,
                                                         &velocities,
                                                         &filtered,
                                                         &status,
                                                         0,
                                                         0,
                                                         0,
                                                         1,
                                                         CURF_SPECTRUM_CENTERED,
                                                         cudaStreamPerThread,
                                                         &error);
    const cudaError_t completion = cudaStreamSynchronize(cudaStreamPerThread);
    const int valid = notch_result == CURF_SUCCESS && completion == cudaSuccess &&
                      *((uint32_t*)status.data) == 0 && filtered_data[4] == 0 &&
                      filtered_data[5] == 0 && filtered_data[0] == 1 && filtered_data[1] == .5f;
    (void)cudaFree(filtered_data);
    (void)cudaFree(velocity_data);
    if (!valid) goto cleanup;
  }
  result = 0;
cleanup:
  if (result) fprintf(stderr, "C spectral check failed: %s\n", error.message);
  if (cudaDeviceSynchronize() == cudaSuccess) {
    (void)cudaFree(input);
    (void)cudaFree(output);
  }
  return result;
}
