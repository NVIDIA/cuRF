// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The device side of the wake's sample() when it adds fields its base sea lacks: the
 * base's rows are spread into the caller's columns and every wake column is set to the wake
 * with every component off (+0, or NaN on a row the environment contract makes all-NaN).
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/core/types.hpp>

namespace curf::wake {

  // Columns of every field the wake can provide (kWakeCapabilities, wake_model.hpp: bits 0-2,
  // 4, 6-8 and 13-16), each with its k: the largest K of a sample() call, which refuses more.
  inline constexpr int kMaxColumns = 17;

  // Where each output column comes from: column c of the base's rows, or kWakeColumn.
  struct ColumnMap {
    static constexpr std::int8_t kWakeColumn = -1;
    std::int32_t columns = 0;       // K of the caller's out
    std::int32_t base_columns = 0;  // K of the base's rows
    std::int8_t source[kMaxColumns] = {};
  };

  // The caller's device inputs of one sample() call, read only to find the rows the contract
  // makes all-NaN.
  struct SampleRows {
    const float* points_m = nullptr;            // N x 3, relative to the anchor
    const double* anchor_m = nullptr;           // x, y, z
    const double* times_s = nullptr;            // M
    const std::uint32_t* time_index = nullptr;  // N
    std::int64_t point_count = 0;               // N
    std::int32_t time_count = 0;                // M
  };

  // out [N, map.columns] from base_rows [N, map.base_columns] (null when map.base_columns is
  // 0): base columns are copied bit for bit, wake columns are +0.0f, or NaN when the anchor
  // or the point's x or y is nonfinite, its time index is >= M, or its time is nonfinite.
  // Asynchronous on stream with no allocation, copy to or from the host or synchronization.
  Status spread_columns(const SampleRows& rows,
                        const float* base_rows,
                        const ColumnMap& map,
                        float* out,
                        cudaStream_t stream);

}  // namespace curf::wake
