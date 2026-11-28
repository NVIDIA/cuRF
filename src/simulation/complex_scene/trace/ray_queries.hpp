// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Rays, hits and the device query interface that SBR discovery and evaluation
 *        trace against: one mesh (Tracer) or the per-row instance structures of a scene
 *        (SceneTracer).
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>

#include "mesh/geometry.hpp"

namespace curf::complex_scene {

  // A ray from origin_m along direction that ends at max_distance_m. Preconditions:
  // finite origin_m and direction, |direction| within 1e-6 of 1, and max_distance_m
  // finite and > 0. The host calls check them; the device calls do not, and a ray that
  // breaks them gives an unspecified result.
  struct Ray {
    Vec3 origin_m;
    Vec3 direction;
    double max_distance_m;
  };

  // distance_m is the ray parameter of the hit, 0 < distance_m <= max_distance_m. The
  // barycentrics weight the triangle's second and third vertices. On a miss, triangle
  // is -1, distance_m is +infinity and the barycentrics are 0.
  struct Hit {
    double distance_m;
    std::int64_t triangle;
    float barycentric_u, barycentric_v;
  };

  /**
   * Nearest-hit and occlusion queries on device arrays, queued on the caller's stream
   * without waiting. frames (device, one per ray, or null) names the structure each ray
   * is traced against: a SceneTracer frame (null means frame 0); a single-mesh Tracer
   * has one structure and refuses non-null frames.
   */
  class RayQueries {
   public:
    virtual ~RayQueries() = default;

    virtual Status trace_in_frames(const Ray* rays,
                                   const std::uint32_t* frames,
                                   std::size_t ray_count,
                                   Hit* hits,
                                   cudaStream_t stream) = 0;

    // blocked[i] = 1 when ray i hits any triangle with 0 < t <= max_distance_m.
    virtual Status occluded_in_frames(const Ray* rays,
                                      const std::uint32_t* frames,
                                      std::size_t ray_count,
                                      std::uint8_t* blocked,
                                      cudaStream_t stream) = 0;

    // Occlusion of cell_count cells of sets_per_cell sets of rays_per_set rays each (cell,
    // then set, then ray; frames as in occluded_in_frames, one per ray), traced in that
    // order and stopped once the rest cannot change what the cell's sets decide: a set
    // stops at its first blocked ray, and the cell at the first set whose all-clear differs
    // from its first set's. blocked[i] is 1 for a blocked traced ray and 0 for every other.
    // So each set up to the cell's stop is all-clear exactly as with occluded_in_frames,
    // and so is whether the cell's sets all agree with its first.
    virtual Status occluded_sets_in_frames(const Ray* rays,
                                           const std::uint32_t* frames,
                                           std::size_t cell_count,
                                           unsigned rays_per_set,
                                           unsigned sets_per_cell,
                                           std::uint8_t* blocked,
                                           cudaStream_t stream) = 0;

   protected:
    RayQueries() = default;
    RayQueries(const RayQueries&) = default;
    RayQueries& operator=(const RayQueries&) = default;
  };

}  // namespace curf::complex_scene
