// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The column composition (compose_columns.hpp): one thread per point, with a
 * grid-stride loop beyond the block limit.
 */
#include <math_constants.h>

#include <algorithm>

#include "model/compose_columns.hpp"
#include "model/wake_producer.hpp"

namespace curf::wake {
  namespace {
    constexpr int kThreadsPerBlock = 256;
    constexpr std::int64_t kMaxBlocks = 65535;

    // The row is one the environment contract makes all-NaN (as the pass-through decides).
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

    __global__ void compose_kernel(SampleRows rows,
                                   const float* base_rows,
                                   const float* values,
                                   std::int32_t value_slots,
                                   ComposeMap map,
                                   float* out) {
      const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      for (std::int64_t point = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           point < rows.point_count;
           point += stride) {
        const bool nan_row = contract_nan_row(rows, point);
        const float* base = base_rows + point * map.base_columns;
        const float* value = values + point * value_slots;
        float* row = out + point * map.columns;
#pragma unroll
        for (int column = 0; column < kMaxColumns; ++column) {
          if (column >= map.columns) break;
          const ComposeColumn rule = map.column[column];
          switch (rule.rule) {
            case ColumnRule::copy:
              row[column] = base[rule.base];
              break;
            case ColumnRule::add:
              row[column] = base[rule.base] + value[rule.value];
              break;
            case ColumnRule::jacobian: {
              const float xx = value[kValueStrainXX], xy = value[kValueStrainXY],
                          yy = value[kValueStrainYY];
              row[column] = base[rule.base] * ((1.0f + xx) * (1.0f + yy) - xy * xy);
              break;
            }
            case ColumnRule::wake:
              row[column] = nan_row ? CUDART_NAN_F : value[rule.value];
              break;
          }
        }
      }
    }
  }  // namespace

  Status compose_columns(const SampleRows& rows,
                         const float* base_rows,
                         const float* values,
                         std::int32_t value_slots,
                         const ComposeMap& map,
                         float* out,
                         cudaStream_t stream) {
    if (rows.point_count <= 0) return success();
    const unsigned int blocks = static_cast<unsigned int>(
        std::min((rows.point_count + kThreadsPerBlock - 1) / kThreadsPerBlock, kMaxBlocks));
    compose_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(rows,
                                                            base_rows,
                                                            values,
                                                            value_slots,
                                                            map,
                                                            out);
    return cuda_status(cudaGetLastError());
  }

}  // namespace curf::wake
