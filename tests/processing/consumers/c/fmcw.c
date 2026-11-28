// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <curf/signal/conditioning.h>
#include <curf/signal/spectral.h>
#include <math.h>

int main(void) {
  float* samples = NULL;
  float* profiles = NULL;
  int64_t input_shape = 8, output_shape = 5;
  DLTensor input = {NULL, {kDLCUDAManaged, 0}, 1, {kDLFloat, 32, 1}, &input_shape, NULL, 0};
  DLTensor output = {NULL, {kDLCUDAManaged, 0}, 1, {kDLComplex, 64, 1}, &output_shape, NULL, 0};
  curf_tensor_requirements required = {0};
  int result = 1;
  if (curf_range_fft_requirements(&input,
                                  NULL,
                                  &required,
                                  NULL,
                                  0,
                                  0,
                                  NULL,
                                  CURF_FFT_BACKWARD,
                                  NULL) != CURF_SUCCESS ||
      required.storage_bytes != 40)
    return 1;
  if (cudaMallocManaged((void**)&samples, 8 * sizeof(float), cudaMemAttachGlobal) != cudaSuccess ||
      cudaMallocManaged((void**)&profiles, 10 * sizeof(float), cudaMemAttachGlobal) != cudaSuccess)
    goto cleanup;
  for (int i = 0; i < 8; ++i) samples[i] = 1;
  input.data = samples;
  output.data = profiles;
  if (curf_range_fft(&input,
                     NULL,
                     &output,
                     0,
                     NULL,
                     CURF_FFT_BACKWARD,
                     cudaStreamPerThread,
                     NULL) == CURF_SUCCESS &&
      cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess && fabsf(profiles[0] - 8) < 1e-6f)
    result = 0;
cleanup:
  (void)cudaFree(samples);
  (void)cudaFree(profiles);
  return result;
}
