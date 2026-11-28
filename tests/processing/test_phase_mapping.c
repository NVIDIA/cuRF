// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "curf/curf.h"

/** @brief Exercise explicit-coordinate phase transfer through strict C11. */
int main(void) {
  if (strcmp(curf_contract_digest(), CURF_CONTRACT_DIGEST) != 0) return EXIT_FAILURE;
  float *input = NULL, *output = NULL;
  cudaStream_t stream = NULL;
  if (cudaMallocManaged((void **)&input, 3 * sizeof(float), 1) != cudaSuccess ||
      cudaMallocManaged((void **)&output, 5 * sizeof(float), 1) != cudaSuccess ||
      cudaStreamCreate(&stream) != cudaSuccess)
    return EXIT_FAILURE;
  input[0] = -0.5f;
  input[1] = 0.5f;
  input[2] = 2;
  int64_t source_shape[1] = {3}, target_shape[1] = {5}, source_stride[1], target_stride[1];
  const DLDataType dtype = {kDLFloat, 32, 1};
  const DLDevice device = {kDLCUDAManaged, 0};
  DLTensor source, target;
  curf_error error = CURF_ERROR_INIT;
  if (curf_tensor_init_compact(input,
                               1,
                               source_shape,
                               dtype,
                               device,
                               0,
                               &source,
                               source_stride,
                               1,
                               &error) != CURF_SUCCESS ||
      curf_tensor_init_compact(output,
                               1,
                               target_shape,
                               dtype,
                               device,
                               0,
                               &target,
                               target_stride,
                               1,
                               &error) != CURF_SUCCESS)
    return EXIT_FAILURE;
  const float expected[5] = {-0.5f, 0, 0.5f, 1.25f, 2};
  if (curf_map_pga_phase(&source, &target, 10, 2, 10, 1, stream, &error) != CURF_SUCCESS ||
      cudaStreamSynchronize(stream) != cudaSuccess)
    return EXIT_FAILURE;
  for (int index = 0; index < 5; ++index)
    if (output[index] != expected[index]) return EXIT_FAILURE;
  if (curf_map_pga_phase(&source, &target, 10, 2, 14, -1, stream, &error) != CURF_SUCCESS ||
      cudaStreamSynchronize(stream) != cudaSuccess)
    return EXIT_FAILURE;
  for (int index = 0; index < 5; ++index)
    if (output[index] != expected[4 - index]) return EXIT_FAILURE;
  cudaFree(output);
  cudaFree(input);
  cudaStreamDestroy(stream);
  return EXIT_SUCCESS;
}
