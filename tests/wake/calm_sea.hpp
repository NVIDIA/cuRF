// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Device fill of the calm base sea of the Kelvin checks: every row of an f32 [N, K] output gets
// the same K column values, and a row the IEnvironmentModel contract makes all-NaN (a time
// index >= M, a nonfinite table time, a nonfinite anchor or point) gets NaN in every column.
// Grid mode (points null) writes every row. Plain C++ types only, so the header compiles with
// the host compiler and nvcc.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace wake_kelvin {

  inline constexpr int kCalmMaxColumns = 16;

  struct CalmRow {
    float values[kCalmMaxColumns];
    int columns;
  };

  // out: f32 [rows, row.columns] (device). points: f32 [rows, 3] or null (grid mode).
  // anchor: f64 [3]; times: f64 [time_count]; index: u32 [rows].
  cudaError_t calm_sea_fill(float* out,
                            std::int64_t rows,
                            const CalmRow& row,
                            const float* points,
                            const double* anchor,
                            const double* times,
                            const std::uint32_t* index,
                            std::int64_t time_count,
                            cudaStream_t stream);

}  // namespace wake_kelvin
