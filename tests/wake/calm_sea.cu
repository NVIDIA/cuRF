// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The calm base sea's device fill (calm_sea.hpp). A test helper, not wake code.

#include "calm_sea.hpp"

namespace wake_kelvin {

  namespace {

    __global__ void calm_fill_kernel(float* out,
                                     std::int64_t rows,
                                     CalmRow row,
                                     const float* points,
                                     const double* anchor,
                                     const double* times,
                                     const std::uint32_t* index,
                                     std::int64_t time_count) {
      const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           i < rows;
           i += stride) {
        bool valid = true;
        if (points != nullptr) {
          for (int a = 0; a < 3; ++a) valid = valid && isfinite(anchor[a]);
          for (int a = 0; a < 3; ++a) valid = valid && isfinite(points[3 * i + a]);
          const std::uint32_t t = index[i];
          valid = valid && static_cast<std::int64_t>(t) < time_count;
          if (valid) valid = isfinite(times[t]);
        }
        float* const target = out + i * row.columns;
        for (int c = 0; c < row.columns; ++c)
          target[c] = valid ? row.values[c] : __int_as_float(0x7fc00000);
      }
    }

  }  // namespace

  cudaError_t calm_sea_fill(float* out,
                            std::int64_t rows,
                            const CalmRow& row,
                            const float* points,
                            const double* anchor,
                            const double* times,
                            const std::uint32_t* index,
                            std::int64_t time_count,
                            cudaStream_t stream) {
    if (rows <= 0) return cudaSuccess;
    const int threads = 256;
    const std::int64_t wanted = (rows + threads - 1) / threads;
    const int blocks = static_cast<int>(wanted < 4096 ? wanted : 4096);
    calm_fill_kernel<<<blocks, threads, 0, stream>>>(out,
                                                     rows,
                                                     row,
                                                     points,
                                                     anchor,
                                                     times,
                                                     index,
                                                     time_count);
    return cudaGetLastError();
  }

}  // namespace wake_kelvin
