// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The crossing kernels of mesh occlusion (mesh_crossings.hpp).
 */
#include <cmath>
#include <cstddef>

#include "trace/mesh_crossings.hpp"

namespace curf::complex_scene {
  namespace {
    constexpr unsigned kThreads = 256;

    unsigned blocks_for(std::int64_t count) {
      return static_cast<unsigned>((count + kThreads - 1) / kThreads);
    }

    __global__ void reset_crossings_kernel(std::int64_t count,
                                           std::uint8_t* states,
                                           std::uint8_t* odd_counts) {
      const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      states[index] = kCrossingActive;
      odd_counts[index] = 0;
    }

    // n . d for triangle `triangle`'s normal turned into the coordinates of frame `frame`.
    __device__ double facing(const PartTables& tables,
                             std::uint32_t frame,
                             std::int64_t triangle,
                             const double (&direction)[3]) {
      const double* normal = tables.normals + 3 * triangle;
      const double* rotation =
          tables.rotations + 9 * (std::size_t(frame) * tables.meshes + tables.mesh_of[triangle]);
      double cosine = 0.0;
      for (int i = 0; i < 3; ++i)
        cosine += direction[i] * (rotation[3 * i] * normal[0] + rotation[3 * i + 1] * normal[1] +
                                  rotation[3 * i + 2] * normal[2]);
      return cosine;
    }

    // Whether a hit can be counted as one crossing of its triangle's part.
    __device__ bool countable(const PartTables& tables,
                              std::uint32_t frame,
                              const SegmentHit& hit,
                              const double (&direction)[3]) {
      const std::int64_t triangle = hit.triangle;
      if (tables.touching[triangle]) return false;
      const double cosine = facing(tables, frame, triangle, direction);
      if (!(fabs(cosine) > kGrazingCosine)) return false;
      // Barycentrics of vertices 0, 1, 2; the edge opposite vertex k is edge (k + 1) % 3.
      const float weights[3] = {1.0f - hit.barycentric_u - hit.barycentric_v,
                                hit.barycentric_u,
                                hit.barycentric_v};
      int small = 0, vertex = 0;
      for (int k = 0; k < 3; ++k)
        if (weights[k] < kEdgeBarycentric) {
          ++small;
          vertex = k;
        }
      if (small == 0) return true;
      if (small > 1) return false;
      const std::int32_t neighbor = tables.neighbors[3 * triangle + (vertex + 1) % 3];
      if (neighbor < 0) return false;
      const double across = facing(tables, frame, neighbor, direction);
      return (cosine > 0.0) == (across > 0.0) && fabs(across) > kGrazingCosine;
    }

    // A ray that is done keeps a remainder of kEmptySegment_m, which can hit nothing (hits need
    // t > 0).
    __global__ void advance_crossings_kernel(std::int64_t count,
                                             const SegmentHit* hits,
                                             const std::uint32_t* frames,
                                             PartTables tables,
                                             SegmentRay* rays,
                                             std::uint8_t* states,
                                             std::uint8_t* odd_counts,
                                             std::uint32_t* odd_parts) {
      const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count || states[index] != kCrossingActive) return;
      SegmentRay& ray = rays[index];
      const SegmentHit& hit = hits[index];
      if (hit.triangle < 0) {
        states[index] = kCrossingDone;
        ray.max_distance_m = kEmptySegment_m;
        return;
      }
      const double direction[3] = {ray.direction[0], ray.direction[1], ray.direction[2]};
      bool determined = countable(tables, frames[index], hit, direction);
      if (determined) {
        // Toggle the part in the ray's odd set.
        std::uint32_t* parts = odd_parts + index * kOddPartSlots;
        const std::uint32_t part = tables.part_of[hit.triangle];
        int held = odd_counts[index];
        int at = 0;
        while (at < held && parts[at] != part) ++at;
        if (at < held) {
          parts[at] = parts[held - 1];
          --held;
        } else if (held < kOddPartSlots) {
          parts[held++] = part;
        } else {
          determined = false;
        }
        odd_counts[index] = static_cast<std::uint8_t>(held);
      }
      if (!determined) {
        states[index] = kUndetermined;
        ray.max_distance_m = kEmptySegment_m;
        return;
      }
      const double step = hit.distance_m + kCrossingStep_m;
      for (int axis = 0; axis < 3; ++axis) ray.origin_m[axis] += step * ray.direction[axis];
      ray.max_distance_m -= step;
      if (!(ray.max_distance_m > kCrossingStep_m)) {
        states[index] = kCrossingDone;
        ray.max_distance_m = kEmptySegment_m;
      }
    }

    __global__ void tally_classes_kernel(std::int64_t count,
                                         const std::uint8_t* blocked,
                                         const std::uint8_t* states,
                                         const std::uint8_t* odd_counts,
                                         unsigned long long* counts) {
      const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count || !blocked[index]) return;
      const int kind = states[index] != kCrossingDone ? 2 : (odd_counts[index] > 0 ? 0 : 1);
      atomicAdd(&counts[kind], 1ull);
    }
  }  // namespace

  Status launch_reset_crossings(std::int64_t count,
                                std::uint8_t* states,
                                std::uint8_t* odd_counts,
                                cudaStream_t stream) noexcept {
    if (count <= 0) return success();
    reset_crossings_kernel<<<blocks_for(count), kThreads, 0, stream>>>(count, states, odd_counts);
    return launch_status();
  }

  Status launch_advance_crossings(std::int64_t count,
                                  const SegmentHit* hits,
                                  const std::uint32_t* frames,
                                  const PartTables& tables,
                                  SegmentRay* rays,
                                  std::uint8_t* states,
                                  std::uint8_t* odd_counts,
                                  std::uint32_t* odd_parts,
                                  cudaStream_t stream) noexcept {
    if (count <= 0) return success();
    advance_crossings_kernel<<<blocks_for(count), kThreads, 0, stream>>>(count,
                                                                         hits,
                                                                         frames,
                                                                         tables,
                                                                         rays,
                                                                         states,
                                                                         odd_counts,
                                                                         odd_parts);
    return launch_status();
  }

  Status launch_tally_classes(std::int64_t count,
                              const std::uint8_t* blocked,
                              const std::uint8_t* states,
                              const std::uint8_t* odd_counts,
                              unsigned long long* counts,
                              cudaStream_t stream) noexcept {
    if (count <= 0) return success();
    tally_classes_kernel<<<blocks_for(count), kThreads, 0, stream>>>(count,
                                                                     blocked,
                                                                     states,
                                                                     odd_counts,
                                                                     counts);
    return launch_status();
  }
}  // namespace curf::complex_scene
