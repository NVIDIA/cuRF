// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#include "curf/signal/conditioning.h"

/** @brief Check the same axis-local exported operations from a strict C11 consumer. */
int main(void) {
  float* samples = NULL;
  float* phases = NULL;
  float* taps = NULL;
  float* complex_taps = NULL;
  uint32_t* flags = NULL;
  int64_t* valid_rows = NULL;
  DLTensor input = {0}, phase = {0}, window = {0}, status = {0}, reference = {0};
  DLTensor row_count = {0}, row_status = {0};
  curf_processing_requirements required = {0};
  int64_t shape[2] = {2, 2}, strides[2] = {2, 1}, vector_shape[1] = {2}, unit[1] = {1};
  int result = 1;
  curf_error error = CURF_ERROR_INIT;
  if (cudaMallocManaged((void**)&samples, 8 * sizeof(float), cudaMemAttachGlobal) != cudaSuccess ||
      cudaMallocManaged((void**)&phases, 2 * sizeof(float), cudaMemAttachGlobal) != cudaSuccess ||
      cudaMallocManaged((void**)&taps, 2 * sizeof(float), cudaMemAttachGlobal) != cudaSuccess ||
      cudaMallocManaged((void**)&complex_taps, 4 * sizeof(float), cudaMemAttachGlobal) !=
          cudaSuccess ||
      cudaMallocManaged((void**)&valid_rows, sizeof(int64_t), cudaMemAttachGlobal) != cudaSuccess ||
      cudaMallocManaged((void**)&flags, sizeof(int32_t), cudaMemAttachGlobal) != cudaSuccess)
    goto cleanup;
  for (int i = 0; i < 8; ++i) samples[i] = (i & 1) ? 0 : 1;
  phases[0] = 0;
  phases[1] = 1.57079632679f;
  taps[0] = .5f;
  taps[1] = 2;
  input.data = samples;
  input.device = (DLDevice){kDLCUDAManaged, 0};
  input.ndim = 2;
  input.dtype = (DLDataType){kDLComplex, 64, 1};
  input.shape = shape;
  input.strides = strides;
  phase = input;
  phase.data = phases;
  phase.ndim = 1;
  phase.dtype = (DLDataType){kDLFloat, 32, 1};
  phase.shape = vector_shape;
  phase.strides = unit;
  window = phase;
  window.data = taps;
  if (curf_apply_window(&input, &window, &input, 0, cudaStreamPerThread, &error) != CURF_SUCCESS ||
      curf_apply_phase(&input, &phase, &input, 1, CURF_PHASE_ADD, cudaStreamPerThread, &error) !=
          CURF_SUCCESS ||
      cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess)
    goto cleanup;
  if (!(fabsf(samples[0] - .5f) < 1e-6f && fabsf(samples[1]) < 1e-6f && fabsf(samples[2]) < 1e-6f &&
        fabsf(samples[3] - .5f) < 1e-6f && fabsf(samples[4] - 2) < 1e-6f &&
        fabsf(samples[5]) < 1e-6f && fabsf(samples[6]) < 1e-6f && fabsf(samples[7] - 2) < 1e-6f))
    goto cleanup;
  for (int i = 0; i < 8; ++i) samples[i] = (i & 1) ? 2 : 1;
  complex_taps[0] = 2;
  complex_taps[1] = .5f;
  complex_taps[2] = .5f;
  complex_taps[3] = -1;
  reference = window;
  reference.data = complex_taps;
  reference.dtype = input.dtype;
  if (curf_dechirp(&input, &reference, &input, -1, cudaStreamPerThread, &error) != CURF_SUCCESS ||
      curf_conjugate(&input, &input, cudaStreamPerThread, &error) != CURF_SUCCESS ||
      curf_apply_channel_gains(&input, &reference, &input, 1, cudaStreamPerThread, &error) !=
          CURF_SUCCESS ||
      cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess)
    goto cleanup;
  for (int i = 0; i < 4; ++i) {
    const float a = complex_taps[2 * (i % 2)], b = complex_taps[2 * (i % 2) + 1];
    const float real = a * a - b * b, imag = 2 * a * b;
    if (fabsf(samples[2 * i] - (real + 2 * imag)) > 1e-6f ||
        fabsf(samples[2 * i + 1] - (imag - 2 * real)) > 1e-6f)
      goto cleanup;
  }
  row_count = window;
  row_count.data = valid_rows;
  row_count.dtype = (DLDataType){kDLInt, 64, 1};
  row_count.ndim = 0;
  row_count.shape = NULL;
  row_count.strides = NULL;
  row_status = row_count;
  row_status.data = flags;
  row_status.dtype = (DLDataType){kDLUInt, 32, 1};
  *valid_rows = 1;
  *flags = UINT32_MAX;
  for (int i = 0; i < 8; ++i) samples[i] = (i & 1) ? 0 : 1;
  if (curf_apply_channel_gains_counted(&input,
                                       &reference,
                                       &row_count,
                                       &input,
                                       &row_status,
                                       1,
                                       0,
                                       cudaStreamPerThread,
                                       &error) != CURF_SUCCESS ||
      cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess || *flags != 0)
    goto cleanup;
  for (int i = 0; i < 4; ++i)
    if (fabsf(samples[i] - complex_taps[i]) > 1e-6f || samples[i + 4] != 0) goto cleanup;
  status = window;
  status.data = flags;
  status.dtype = (DLDataType){kDLUInt, 32, 1};
  status.ndim = 0;
  status.shape = NULL;
  status.strides = NULL;
  if (curf_normalize_window_requirements(&window,
                                         &required,
                                         NULL,
                                         0,
                                         CURF_WINDOW_NORMALIZATION_COHERENT_GAIN,
                                         &error) != CURF_SUCCESS ||
      required.output.storage_bytes != 8 || required.validation_status.storage_bytes != 4 ||
      !(required.flags & CURF_REQUIREMENTS_HAS_VALIDATION_STATUS) ||
      curf_normalize_window(&window,
                            &window,
                            &status,
                            CURF_WINDOW_NORMALIZATION_COHERENT_GAIN,
                            cudaStreamPerThread,
                            &error) != CURF_SUCCESS ||
      cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess)
    goto cleanup;
  if (*flags == 0 && fabsf(taps[0] - .4f) < 1e-6f && fabsf(taps[1] - 1.6f) < 1e-6f) result = 0;
cleanup:
  if (result) fprintf(stderr, "C conditioning check failed: %s\n", error.message);
  if (cudaDeviceSynchronize() == cudaSuccess) {
    (void)cudaFree(samples);
    (void)cudaFree(phases);
    (void)cudaFree(taps);
    (void)cudaFree(complex_taps);
    (void)cudaFree(flags);
    (void)cudaFree(valid_rows);
  }
  return result;
}
