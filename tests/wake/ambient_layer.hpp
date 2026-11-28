// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Device column composition of the ambient-slope test layer (AmbientLayer in
// ambient_slope_support.hpp): each output column of a row is one input column of the same row,
// copied, plus a constant, or halved. Rows of NaN input stay NaN. Plain C++ types only, so the
// header compiles with the host compiler and nvcc.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace wake_ambient_slope {

  inline constexpr int kMaxPlanColumns = 24;

  enum ColumnRule : int {
    kCopy = 0,  // out = in
    kAdd = 1,   // out = in + add
    kHalf = 2,  // out = 0.5f * in (exact in IEEE arithmetic)
  };

  struct ColumnPlan {
    int columns = 0;                   // output columns per row
    int source[kMaxPlanColumns] = {};  // input column of each output column
    int rule[kMaxPlanColumns] = {};    // ColumnRule
    float add[kMaxPlanColumns] = {};   // the constant of kAdd
  };

  // out: f32 [rows, plan.columns]; in: f32 [rows, in_columns] (device). out may equal in when
  // every output column c reads input column c (in place, element by element).
  cudaError_t compose_columns(float* out,
                              const float* in,
                              int in_columns,
                              std::int64_t rows,
                              const ColumnPlan& plan,
                              cudaStream_t stream);

}  // namespace wake_ambient_slope
