// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief OptiX ray tracer over one triangle mesh: nearest hit and occlusion, on the host
 *        or on device arrays.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <memory>
#include <vector>

#include "mesh/geometry.hpp"
#include "mesh/mesh.hpp"
#include "trace/ray_queries.hpp"

namespace curf::complex_scene {

  // Traces against a triangle GAS built on the CUDA device current at the first build.
  //
  // Accuracy contract. OptiX finds candidate triangles in float, on either face (no
  // culling), against float vertices stored relative to frame_center_m(); each ray origin
  // is shifted by -frame_center_m() in double before its float conversion, inside the
  // launch, so every ray origin passed in, also to the device calls, stays absolute.
  // Float rounding therefore scales with float_precision_scale_m(), not with the mesh's
  // distance from the scene origin. Each candidate's distance and barycentrics are then
  // recomputed in double (Moller-Trumbore) from the ray and the mesh's double vertices,
  // and a candidate counts only when that distance lies in (0, max_distance_m]. A
  // rejected candidate does not hide a farther valid one, so trace and occluded agree,
  // also for origins on a surface. The surface under such an origin is skipped only when
  // its double distance is <= 0; rounding can leave it slightly positive, so a bounce
  // origin should be offset along the normal. Reported distances carry double accuracy.
  // Which triangle is nearest follows the float traversal, so it may differ from the
  // double answer only for candidates within float resolution of each other, as at
  // shared edges. When a ray is nearly parallel to a triangle (|det| < 1e-12 |e1| |e2|),
  // the float result is used for that triangle.
  //
  // Device interface. trace_device and occluded_device read Ray and write Hit, or one
  // byte per ray, in device memory, and queue the work on the caller's stream without
  // waiting. Callers must finish those launches before calling build again or destroying
  // the tracer. A Tracer is not thread-safe, and a moved-from Tracer may only be
  // destroyed or assigned.
  class Tracer final : public RayQueries {
   public:
    Tracer();
    ~Tracer();
    Tracer(const Tracer&) = delete;
    Tracer& operator=(const Tracer&) = delete;
    Tracer(Tracer&&) noexcept;
    Tracer& operator=(Tracer&&) noexcept;

    // Builds the GAS; a second call replaces it. Triangle ids in hits are indices into
    // mesh.triangles. An empty mesh is valid and every ray misses. Synchronous.
    Status build(const TriangleMesh& mesh);

    // Upper bound of the device memory build() allocates for this mesh: the peak GAS
    // memory from optixAccelComputeMemoryUsage with build()'s input and flags (scratch +
    // uncompacted output + compacted copy), the double vertices, float vertices and
    // indices, and a 32 MiB allowance for the SBT, launch parameters and OptiX pipeline.
    // Staging for the host trace() and occluded() calls is not included (it scales with
    // the ray count). Uses the current CUDA device and a temporary OptiX context.
    static Status estimate_build_bytes(const TriangleMesh& mesh, std::size_t& bytes);

    // Nearest hit of each ray. Host convenience; synchronous.
    Status trace(const std::vector<Ray>& rays, std::vector<Hit>& hits);

    // blocked[i] = 1 when ray i hits any triangle with 0 < t <= max_distance_m.
    Status occluded(const std::vector<Ray>& rays, std::vector<std::uint8_t>& blocked);

    // Device versions of trace and occluded: every pointer is device memory with
    // ray_count elements, and the work is queued on stream without waiting.
    Status trace_device(const Ray* rays, std::size_t ray_count, Hit* hits, cudaStream_t stream);
    Status occluded_device(const Ray* rays,
                           std::size_t ray_count,
                           std::uint8_t* blocked,
                           cudaStream_t stream);

    // RayQueries: trace_device and occluded_device; frames must be null.
    Status trace_in_frames(const Ray* rays,
                           const std::uint32_t* frames,
                           std::size_t ray_count,
                           Hit* hits,
                           cudaStream_t stream) override;
    Status occluded_in_frames(const Ray* rays,
                              const std::uint32_t* frames,
                              std::size_t ray_count,
                              std::uint8_t* blocked,
                              cudaStream_t stream) override;
    Status occluded_sets_in_frames(const Ray* rays,
                                   const std::uint32_t* frames,
                                   std::size_t cell_count,
                                   unsigned rays_per_set,
                                   unsigned sets_per_cell,
                                   std::uint8_t* blocked,
                                   cudaStream_t stream) override;

    std::size_t triangle_count() const;

    // Midpoint of the last built mesh's bounding box, the origin of the float GAS frame
    // (the scene origin before a build or for an empty mesh).
    Vec3 frame_center_m() const;

    // max |vertex - frame_center_m()| of the last built mesh: the coordinate scale of the
    // float GAS, for sizing ray offsets (one float ulp is at most 1.2e-7 of it).
    double float_precision_scale_m() const;

   private:
    struct State;
    std::unique_ptr<State> state_;
  };

}  // namespace curf::complex_scene
