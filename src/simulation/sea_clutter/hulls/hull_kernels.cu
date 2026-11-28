// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The clutter hulls' segment-ray kernel (hull_kernels.hpp).
 */
#include <cmath>
#include <cstddef>

#include "hulls/hull_kernels.hpp"

namespace curf::sea_clutter {
  namespace {
    using complex_scene::kEmptySegment_m;
    using complex_scene::SegmentRay;

    constexpr unsigned kThreads = 256;

    unsigned blocks_for(std::int64_t count) {
      return static_cast<unsigned>((count + kThreads - 1) / kThreads);
    }

    __global__ void segment_rays_kernel(SegmentInputs inputs,
                                        std::int64_t first,
                                        std::int64_t count,
                                        SegmentRay* rays,
                                        std::uint32_t* frames) {
      const std::int64_t local = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (local >= count) return;
      const PatchGrid& grid = inputs.grid;
      const std::int64_t index = first + local;
      const std::int64_t row = index / grid.patches;
      const std::int64_t patch = index % grid.patches;
      const float* fields = inputs.fields + index * inputs.columns;
      // As the patch kernel places its specular carrier, relative to the anchor.
      const double point[3] = {
          grid.first_x_m + static_cast<double>(patch % grid.nx) * grid.spacing_m +
              fields[kColumnDisplacement],
          grid.first_y_m + static_cast<double>(patch / grid.nx) * grid.spacing_m +
              fields[kColumnDisplacement + 1],
          fields[kColumnElevation]};
      double span[3];
      for (int axis = 0; axis < 3; ++axis)
        span[axis] = inputs.tx_position[3 * row + axis] +
                     (inputs.block_anchor[axis] - inputs.anchor_m[axis]) - point[axis];
      const double length = sqrt(span[0] * span[0] + span[1] * span[1] + span[2] * span[2]);
      SegmentRay& ray = rays[local];
      for (int axis = 0; axis < 3; ++axis) {
        ray.origin_m[axis] = point[axis];
        ray.direction[axis] = length > 0.0 ? span[axis] / length : (axis == 2 ? 1.0 : 0.0);
      }
      // A zero-length segment meets nothing (hits need t > 0).
      ray.max_distance_m = length > 0.0 ? length : kEmptySegment_m;
      frames[local] = static_cast<std::uint32_t>(row);
    }
  }  // namespace

  Status launch_segment_rays(const SegmentInputs& inputs,
                             std::int64_t first,
                             std::int64_t count,
                             SegmentRay* rays,
                             std::uint32_t* frames,
                             cudaStream_t stream) noexcept {
    if (count <= 0) return success();
    segment_rays_kernel<<<blocks_for(count), kThreads, 0, stream>>>(inputs,
                                                                    first,
                                                                    count,
                                                                    rays,
                                                                    frames);
    return launch_status();
  }
}  // namespace curf::sea_clutter
