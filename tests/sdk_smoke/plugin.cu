// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include <matx.h>

#include <curf/sdk/version.hpp>

#include "curf_plugin_build.hpp"

static_assert(sizeof(matx::index_t) == 8, "The plug-in must use SDK 64-bit MatX indices.");

namespace {

  __global__ void write_answer(int* answer) { *answer = 42; }

}  // namespace

// Build/load probes only. These are not the production ABI manifest/register API.
extern "C" __attribute__((visibility("default"))) const char* curf_sdk_smoke_version() {
  return curf::sdk::version();
}

extern "C" __attribute__((visibility("default"))) int curf_sdk_smoke_probe() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count != 1) {
    return -1;
  }
  int* device_answer = nullptr;
  if (cudaMalloc(&device_answer, sizeof(int)) != cudaSuccess) {
    return -2;
  }
  write_answer<<<1, 1>>>(device_answer);
  const auto launch_result = cudaGetLastError();
  int answer = 0;
  const auto copy_result = cudaMemcpy(&answer, device_answer, sizeof(int), cudaMemcpyDeviceToHost);
  const auto free_result = cudaFree(device_answer);
  if (launch_result != cudaSuccess || copy_result != cudaSuccess || free_result != cudaSuccess) {
    return -3;
  }
  return answer;
}
