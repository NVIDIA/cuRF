// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The ambient-slope test layer's column composition (ambient_layer.hpp). A test helper,
// not wake code.

#include "ambient_layer.hpp"

namespace wake_ambient_slope {

  namespace {

    __global__ void compose_kernel(float* out,
                                   const float* in,
                                   int in_columns,
                                   std::int64_t rows,
                                   ColumnPlan plan) {
      const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           i < rows;
           i += stride) {
        float values[kMaxPlanColumns];
        for (int c = 0; c < plan.columns; ++c) {
          const float x = in[i * in_columns + plan.source[c]];
          values[c] = plan.rule[c] == kAdd ? x + plan.add[c] : plan.rule[c] == kHalf ? 0.5F * x : x;
        }
        for (int c = 0; c < plan.columns; ++c) out[i * plan.columns + c] = values[c];
      }
    }

  }  // namespace

  cudaError_t compose_columns(float* out,
                              const float* in,
                              int in_columns,
                              std::int64_t rows,
                              const ColumnPlan& plan,
                              cudaStream_t stream) {
    if (rows <= 0) return cudaSuccess;
    if (plan.columns <= 0 || plan.columns > kMaxPlanColumns) return cudaErrorInvalidValue;
    const int threads = 256;
    const std::int64_t wanted = (rows + threads - 1) / threads;
    const int blocks = static_cast<int>(wanted < 4096 ? wanted : 4096);
    compose_kernel<<<blocks, threads, 0, stream>>>(out, in, in_columns, rows, plan);
    return cudaGetLastError();
  }

}  // namespace wake_ambient_slope
