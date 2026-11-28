// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The device side of the sea model's sample() and grid() that SeaSurface does not
 * cover: the FP64 times and scene positions formed from the caller's f64 inputs, and the
 * constant wind columns. Nothing here reads a device value on the host.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/core/types.hpp>

namespace curf::ocean_surface {

  // The caller's device arrays of one sample() call.
  struct SampleInputs {
    const float* points_m;            // N x 3, relative to the anchor; z is not read
    const double* anchor_m;           // x, y, z
    const double* times_s;            // M, seconds since the call epoch
    const std::uint32_t* time_index;  // N, each meant to be < M
    std::int64_t point_count;         // N
    std::int32_t time_count;          // M
    double epoch_offset_s;            // the call epoch in seconds since the sea's epoch
  };

  // The wind columns of out [N, stride]: columns[0] and columns[1] of each row; null columns
  // when the wind is not requested.
  struct WindColumns {
    float* columns;
    std::int64_t stride;
    float velocity_mps[2];
  };

  // absolute_times_s[m] = epoch_offset_s + times_s[m], and
  // positions_xy_m[2 p + a] = anchor + point offset of axis a, both in FP64 in that
  // order. Every position is NaN when any part of the anchor (z included) is nonfinite. The
  // wind columns get the velocity, or NaN for a row whose position is nonfinite or whose time
  // index is >= M or names a nonfinite time. Asynchronous on stream, with no allocation.
  Status form_sample_inputs(const SampleInputs& inputs,
                            const WindColumns& wind,
                            double* absolute_times_s,
                            double* positions_xy_m,
                            cudaStream_t stream);

  // out [count, 2] = the wind velocity in every row. Asynchronous on stream.
  Status fill_wind(float* out,
                   std::int64_t count,
                   const float (&velocity_mps)[2],
                   cudaStream_t stream);

}  // namespace curf::ocean_surface
