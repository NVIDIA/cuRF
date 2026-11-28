// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The sea model's sample() inputs formed on the device (sample_inputs.hpp): one
 * thread per time, then one thread per point, each a few FP64 additions in a fixed order.
 */
#include <math_constants.h>

#include <algorithm>

#include "sampling/sample_inputs.hpp"

namespace curf::ocean_surface {
  namespace {

    constexpr int kThreadsPerBlock = 256;
    constexpr std::int64_t kMaxBlocks = 65535;  // grid-stride loops cover the rest

    unsigned int block_count(std::int64_t thread_count) {
      return static_cast<unsigned int>(
          std::min((thread_count + kThreadsPerBlock - 1) / kThreadsPerBlock, kMaxBlocks));
    }

    __device__ std::int64_t grid_stride() {
      return static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    }

    __device__ std::int64_t thread_slot() {
      return static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    }

    __global__ void absolute_times_kernel(SampleInputs inputs, double* absolute_times_s) {
      for (std::int64_t time = thread_slot(); time < inputs.time_count; time += grid_stride())
        absolute_times_s[time] = inputs.epoch_offset_s + inputs.times_s[time];
    }

    __global__ void positions_kernel(SampleInputs inputs,
                                     WindColumns wind,
                                     const double* absolute_times_s,
                                     double* positions_xy_m) {
      bool anchor_finite = true;
      for (int axis = 0; axis < 3; ++axis)
        anchor_finite = anchor_finite && ::isfinite(inputs.anchor_m[axis]);
      for (std::int64_t point = thread_slot(); point < inputs.point_count; point += grid_stride()) {
        double position_m[2] = {CUDART_NAN, CUDART_NAN};
        if (anchor_finite)
          for (int axis = 0; axis < 2; ++axis)
            position_m[axis] =
                inputs.anchor_m[axis] + static_cast<double>(inputs.points_m[3 * point + axis]);
        positions_xy_m[2 * point] = position_m[0];
        positions_xy_m[2 * point + 1] = position_m[1];
        if (wind.columns == nullptr) continue;

        const std::uint32_t index = inputs.time_index[point];
        const bool valid = ::isfinite(position_m[0]) && ::isfinite(position_m[1]) &&
                           index < static_cast<std::uint32_t>(inputs.time_count) &&
                           ::isfinite(absolute_times_s[index]);
        float* row = wind.columns + point * wind.stride;
        row[0] = valid ? wind.velocity_mps[0] : CUDART_NAN_F;
        row[1] = valid ? wind.velocity_mps[1] : CUDART_NAN_F;
      }
    }

    __global__ void fill_wind_kernel(float* out, std::int64_t count, float x_mps, float y_mps) {
      for (std::int64_t row = thread_slot(); row < count; row += grid_stride()) {
        out[2 * row] = x_mps;
        out[2 * row + 1] = y_mps;
      }
    }

  }  // namespace

  Status form_sample_inputs(const SampleInputs& inputs,
                            const WindColumns& wind,
                            double* absolute_times_s,
                            double* positions_xy_m,
                            cudaStream_t stream) {
    if (inputs.time_count > 0)
      absolute_times_kernel<<<block_count(inputs.time_count), kThreadsPerBlock, 0, stream>>>(
          inputs,
          absolute_times_s);
    if (inputs.point_count > 0)
      positions_kernel<<<block_count(inputs.point_count), kThreadsPerBlock, 0, stream>>>(
          inputs,
          wind,
          absolute_times_s,
          positions_xy_m);
    return cuda_status(cudaGetLastError());
  }

  Status fill_wind(float* out,
                   std::int64_t count,
                   const float (&velocity_mps)[2],
                   cudaStream_t stream) {
    if (count > 0)
      fill_wind_kernel<<<block_count(count), kThreadsPerBlock, 0, stream>>>(out,
                                                                            count,
                                                                            velocity_mps[0],
                                                                            velocity_mps[1]);
    return cuda_status(cudaGetLastError());
  }

}  // namespace curf::ocean_surface
