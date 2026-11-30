<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Process your first GPU buffer

Use an installed SDK and CUDA Toolkit 13.x. This example runs without
Simulation, MatX, CPHD, or SICD. It allocates two complex samples on the
GPU, builds borrowed DLPack descriptors, and computes one power value
per sample on an explicit CUDA stream.

## Build and run

Save the following as `CMakeLists.txt` and `main.c`.

```cmake
cmake_minimum_required(VERSION 3.30)
project(first_power LANGUAGES C)
find_package(cuRF CONFIG REQUIRED COMPONENTS core)
add_executable(first_power main.c)
target_compile_features(first_power PRIVATE c_std_11)
target_link_libraries(first_power PRIVATE cuRF::core)
```

```c
#include <curf/signal/conditioning.h>
#include <stdio.h>
#include <stdlib.h>

static void check_cuda(cudaError_t status) {
  if (status != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(status));
    exit(EXIT_FAILURE);
  }
}

int main(void) {
  const float iq[] = {3.0f, 4.0f, 1.0f, -2.0f};
  float power[2];
  void *gpu_iq = NULL, *gpu_power = NULL;
  int device = 0;
  int64_t shape[] = {2};
  cudaStream_t stream;
  check_cuda(cudaGetDevice(&device));
  check_cuda(cudaStreamCreate(&stream));
  check_cuda(cudaMalloc(&gpu_iq, sizeof iq));
  check_cuda(cudaMalloc(&gpu_power, sizeof power));
  check_cuda(cudaMemcpyAsync(gpu_iq, iq, sizeof iq, cudaMemcpyHostToDevice, stream));

  const DLTensor input = {
      gpu_iq, {kDLCUDA, device}, 1, {kDLComplex, 64, 1}, shape, NULL, 0};
  const DLTensor output = {
      gpu_power, {kDLCUDA, device}, 1, {kDLFloat, 32, 1}, shape, NULL, 0};
  curf_error error = CURF_ERROR_INIT;
  if (curf_power(&input, &output, NULL, 0, stream, &error) != CURF_SUCCESS) {
    fprintf(stderr, "%s\n", error.message);
    return EXIT_FAILURE;
  }

  check_cuda(cudaMemcpyAsync(power, gpu_power, sizeof power, cudaMemcpyDeviceToHost, stream));
  check_cuda(cudaStreamSynchronize(stream));
  printf("%.0f %.0f\n", power[0], power[1]);
  check_cuda(cudaFree(gpu_power));
  check_cuda(cudaFree(gpu_iq));
  check_cuda(cudaStreamDestroy(stream));
  return power[0] == 25.0f && power[1] == 5.0f ? EXIT_SUCCESS : EXIT_FAILURE;
}
```

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/curf
cmake --build build
./build/first_power
```

Expect `25 5`. Supply your CUDA Toolkit location through
`CUDAToolkit_ROOT` if CMake cannot find it.

## Use the pattern with other operations

Describe each caller-owned buffer with its dtype, device, shape, element
strides, and byte offset. Query requirements before allocating outputs
when the operation supplies a requirements call. Queue producers, cuRF,
and consumers on the same stream or order them with CUDA events.
Keep payloads alive through completion and check any operation-specific
device status before consuming the result. See the
[tensor contract](../../reference/core/tensors.md) and
[Core SDK reference](../../reference/core/index.md) for layouts,
ownership, and status. Next, [process pulsed or FMCW returns](pulse-doppler.md)
or use the [CPHD imaging workflow](cphd-image.md) if the SDK includes CPHD.

C++ callers can use the same DLPack views with the checked C++ wrappers.
For materialized MatX tensors, request the optional `matx` component and
use the [MatX adapter](../../../include/curf/interop/matx.hpp).
