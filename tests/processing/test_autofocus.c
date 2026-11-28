// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "curf/curf.h"

/** @brief Exercise numerical refusal and fully initialized diagnostics through strict C11. */
int main(void) {
  float *image = NULL, *phase = NULL;
  double *trace = NULL;
  int32_t *termination = NULL, *accepted = NULL;
  cudaStream_t stream = NULL;
  if (strcmp(curf_contract_digest(), CURF_CONTRACT_DIGEST) != 0) return EXIT_FAILURE;
  if (cudaStreamCreate(&stream) != cudaSuccess ||
      cudaMallocManaged((void **)&image, 4 * 32 * 2 * sizeof(float), 1) != cudaSuccess ||
      cudaMallocManaged((void **)&phase, 32 * sizeof(float), 1) != cudaSuccess ||
      cudaMallocManaged((void **)&trace, 5 * sizeof(double), 1) != cudaSuccess ||
      cudaMallocManaged((void **)&termination, sizeof(int32_t), 1) != cudaSuccess ||
      cudaMallocManaged((void **)&accepted, sizeof(int32_t), 1) != cudaSuccess)
    return EXIT_FAILURE;
  memset(image, 0, 4 * 32 * 2 * sizeof(float));
  for (int i = 0; i < 32; ++i) phase[i] = 42;
  for (int i = 0; i < 5; ++i) trace[i] = 42;
  *termination = *accepted = -1;
  const DLDevice device = {kDLCUDAManaged, 0};
  const DLDataType complex_type = {kDLComplex, 64, 1}, real = {kDLFloat, 32, 1};
  const DLDataType real64 = {kDLFloat, 64, 1}, integer = {kDLInt, 32, 1};
  int64_t image_shape[2] = {4, 32}, phase_shape[1] = {32}, trace_shape[1] = {5};
  int64_t image_strides[2], phase_strides[1], trace_strides[1];
  DLTensor in, errors, metrics, reason, count;
  curf_error error = CURF_ERROR_INIT;
  if (curf_tensor_init_compact(image,
                               2,
                               image_shape,
                               complex_type,
                               device,
                               0,
                               &in,
                               image_strides,
                               2,
                               &error) != CURF_SUCCESS ||
      curf_tensor_init_compact(phase,
                               1,
                               phase_shape,
                               real,
                               device,
                               0,
                               &errors,
                               phase_strides,
                               1,
                               &error) != CURF_SUCCESS ||
      curf_tensor_init_compact(trace,
                               1,
                               trace_shape,
                               real64,
                               device,
                               0,
                               &metrics,
                               trace_strides,
                               1,
                               &error) != CURF_SUCCESS ||
      curf_tensor_init_compact(termination,
                               0,
                               NULL,
                               integer,
                               device,
                               0,
                               &reason,
                               NULL,
                               0,
                               &error) != CURF_SUCCESS ||
      curf_tensor_init_compact(accepted, 0, NULL, integer, device, 0, &count, NULL, 0, &error) !=
          CURF_SUCCESS)
    return EXIT_FAILURE;
  curf_pga_requirements sizes;
  int64_t shapes[4];
  if (curf_pga_autofocus_requirements(&in, &sizes, shapes, 4, 1, 4, &error) != CURF_SUCCESS ||
      sizes.phase_error.storage_bytes != 32 * sizeof(float) || shapes[3] != 5)
    return EXIT_FAILURE;
  if (curf_pga_autofocus(&in,
                         NULL,
                         &errors,
                         &metrics,
                         &reason,
                         &count,
                         1,
                         4,
                         0.5,
                         1,
                         10,
                         stream,
                         &error) != CURF_SUCCESS) {
    fprintf(stderr, "%s: %s\n", error.operation, error.message);
    return EXIT_FAILURE;
  }
  if (cudaStreamSynchronize(stream) != cudaSuccess || *termination != CURF_PGA_REFUSED_SCATTERERS ||
      *accepted != 0)
    return EXIT_FAILURE;
  for (int i = 0; i < 32; ++i)
    if (phase[i] != 0) return EXIT_FAILURE;
  for (int i = 0; i < 5; ++i)
    if (trace[i] != 0) return EXIT_FAILURE;
  cudaFree(accepted);
  cudaFree(termination);
  cudaFree(trace);
  cudaFree(phase);
  cudaFree(image);
  cudaStreamDestroy(stream);
  return EXIT_SUCCESS;
}
