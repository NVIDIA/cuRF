// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The frame-index check kernel of mesh occlusion (mesh_frame_check.hpp).
 */
#include "trace/mesh_frame_check.hpp"

namespace curf::complex_scene {
  namespace {
    constexpr unsigned kThreads = 256;

    // One atomic per block: the block's count reduced in shared memory first.
    __global__ void count_frame_errors_kernel(std::int64_t count,
                                              const std::uint32_t* frames,
                                              std::uint32_t posed,
                                              unsigned long long* errors) {
      __shared__ unsigned int block_errors;
      if (threadIdx.x == 0) block_errors = 0;
      __syncthreads();
      const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index < count && frames[index] >= posed) atomicAdd(&block_errors, 1u);
      __syncthreads();
      if (threadIdx.x == 0 && block_errors > 0)
        atomicAdd(errors, static_cast<unsigned long long>(block_errors));
    }
  }  // namespace

  Status launch_count_frame_errors(std::int64_t count,
                                   const std::uint32_t* frames,
                                   std::uint32_t posed,
                                   unsigned long long* errors,
                                   cudaStream_t stream) noexcept {
    if (count <= 0) return success();
    const auto blocks = static_cast<unsigned>((count + kThreads - 1) / kThreads);
    count_frame_errors_kernel<<<blocks, kThreads, 0, stream>>>(count, frames, posed, errors);
    return launch_status();
  }
}  // namespace curf::complex_scene
