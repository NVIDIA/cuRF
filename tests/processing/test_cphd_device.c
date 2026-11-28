// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "curf/abi.h"
#include "curf/io/cphd.h"
#include "curf/io/cphd_device.h"

#define VERIFY(expression)                                                    \
  do {                                                                        \
    if (!(expression)) {                                                      \
      fprintf(stderr, "CPHD device C11 check failed at line %d\n", __LINE__); \
      return 1;                                                               \
    }                                                                         \
  } while (0)

/** @brief Exercise the installed C11 device-read and explicit-decoder exports independently. */
int main(int argc, char** argv) {
  VERIFY(argc == 2);
  VERIFY(strcmp(curf_contract_digest(), CURF_CONTRACT_DIGEST) == 0);
  VERIFY(strcmp(curf_io_contract_digest(), CURF_CONTRACT_DIGEST) == 0);
  curf_cphd_file* file = NULL;
  curf_error error = CURF_ERROR_INIT;
  VERIFY(curf_cphd_open(argv[1], strlen(argv[1]), &file, &error) == CURF_SUCCESS);
  cudaStream_t stream = NULL;
  VERIFY(cudaStreamCreate(&stream) == cudaSuccess);
  void* values = NULL;
  VERIFY(cudaMalloc(&values, 6 * sizeof(float)) == cudaSuccess);
  int64_t shape[2] = {1, 3}, strides[2] = {3, 1};
  DLTensor output = {0};
  output.data = values;
  output.device.device_type = kDLCUDA;
  output.ndim = 2;
  output.dtype.code = kDLComplex;
  output.dtype.bits = 64;
  output.dtype.lanes = 1;
  output.shape = shape;
  output.strides = strides;
  VERIFY(curf_cphd_read_signal_device(file, &output, 1, 1, 1, stream, &error) == CURF_SUCCESS);
  VERIFY(curf_cphd_close(&file, &error) == CURF_SUCCESS);
  float result[6] = {0};
  VERIFY(cudaMemcpy(result, values, sizeof(result), cudaMemcpyDeviceToHost) == cudaSuccess);
  VERIFY(result[0] == 22.0F && result[1] == -22.0F && result[4] == 23.0F && result[5] == -24.0F);
  const uint8_t raw[8] = {0x3f, 0x80, 0, 0, 0xc0, 0, 0, 0};
  VERIFY(cudaMemcpyAsync(values, raw, sizeof(raw), cudaMemcpyHostToDevice, stream) == cudaSuccess);
  int64_t bytes = 8, unit = 1;
  DLTensor input = output;
  input.ndim = 1;
  input.dtype.code = kDLUInt;
  input.dtype.bits = 8;
  input.shape = &bytes;
  input.strides = &unit;
  shape[1] = 1;
  VERIFY(curf_cphd_decode_signal_device(&input,
                                        NULL,
                                        &output,
                                        CURF_CPHD_CF8,
                                        1,
                                        1,
                                        CURF_CPHD_SCALING_NONE,
                                        stream,
                                        &error) == CURF_SUCCESS);
  VERIFY(cudaStreamSynchronize(stream) == cudaSuccess);
  VERIFY(cudaMemcpy(result, values, 2 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
  VERIFY(result[0] == 1.0F && result[1] == -2.0F);
  VERIFY(cudaFree(values) == cudaSuccess);
  VERIFY(cudaStreamDestroy(stream) == cudaSuccess);
  puts("CPHD C11 device read, retirement and exact in-place decode passed");
  return 0;
}
