// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The wake's column spreading (pass_through.hpp): one thread per point, with a
 * grid-stride loop beyond the block limit.
 */
#include <math_constants.h>

#include <algorithm>

#include "sampling/pass_through.hpp"

namespace curf::wake {
  namespace {

    constexpr int kThreadsPerBlock = 256;
    constexpr std::int64_t kMaxBlocks = 65535;

    // The row is one the environment contract makes all-NaN; the test mirrors how a base
    // sea forms its FP64 positions and times from the same inputs.
    __device__ bool contract_nan_row(const SampleRows& rows, std::int64_t point) {
      bool anchor_finite = true;
      for (int axis = 0; axis < 3; ++axis)
        anchor_finite = anchor_finite && ::isfinite(rows.anchor_m[axis]);
      const float x_m = rows.points_m[3 * point];
      const float y_m = rows.points_m[3 * point + 1];
      const std::uint32_t index = rows.time_index[point];
      if (!anchor_finite || !::isfinite(x_m) || !::isfinite(y_m) ||
          index >= static_cast<std::uint32_t>(rows.time_count))
        return true;
      const double time_s = rows.times_s[index];
      return !::isfinite(time_s);
    }

    // Values move as their 32-bit patterns, so every base value, NaN payloads included,
    // arrives unchanged.
    __global__ void spread_columns_kernel(SampleRows rows,
                                          const std::uint32_t* base_rows,
                                          ColumnMap map,
                                          std::uint32_t* out) {
      const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      for (std::int64_t point = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           point < rows.point_count;
           point += stride) {
        const std::uint32_t wake_bits =
            contract_nan_row(rows, point) ? __float_as_uint(CUDART_NAN_F) : 0u;
        const std::uint32_t* base_row = base_rows + point * map.base_columns;
        std::uint32_t* out_row = out + point * map.columns;
        // Unrolled so the map stays in registers instead of local memory.
#pragma unroll
        for (int column = 0; column < kMaxColumns; ++column) {
          if (column >= map.columns) break;
          const int source = map.source[column];
          out_row[column] = source == ColumnMap::kWakeColumn ? wake_bits : base_row[source];
        }
      }
    }

  }  // namespace

  Status spread_columns(const SampleRows& rows,
                        const float* base_rows,
                        const ColumnMap& map,
                        float* out,
                        cudaStream_t stream) {
    if (rows.point_count <= 0) return success();
    const unsigned int blocks = static_cast<unsigned int>(
        std::min((rows.point_count + kThreadsPerBlock - 1) / kThreadsPerBlock, kMaxBlocks));
    spread_columns_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
        rows,
        reinterpret_cast<const std::uint32_t*>(base_rows),
        map,
        reinterpret_cast<std::uint32_t*>(out));
    return cuda_status(cudaGetLastError());
  }

}  // namespace curf::wake
