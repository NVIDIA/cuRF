// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SBR ray launch and bounce tracing on device arrays: the launch frame, and the
 *        face sequence of each launched ray.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <memory>

#include "mesh/geometry.hpp"
#include "mesh/mesh.hpp"
#include "sbr/sequence_math.hpp"
#include "trace/ray_queries.hpp"

namespace curf::complex_scene::sbr_detail {

  // Launch plane normal to the incidence, just outside the mesh's bounding sphere on
  // the radar side. Each ray starts at a plane point and points along the true
  // direction from the radar through it, so a distant radar costs no precision.
  struct LaunchGrid {
    Vec3 radar_m;
    Vec3 plane_origin_m;
    Vec3 u_axis;  // unit; with w_axis spans the plane
    Vec3 w_axis;
    Vec3 toward_radar;  // unit plane normal, from the mesh center toward the radar
    double u_start_m = 0.0;
    double w_start_m = 0.0;
    double spacing_m = 0.0;
    std::size_t u_count = 0;  // grid nodes along u_axis
    std::size_t w_count = 0;
    double trace_distance_m = 0.0;  // longer than any chord of the bounding sphere
  };

  // A launch point in plane coordinates (u_m, w_m) from LaunchGrid::plane_origin_m.
  struct LaunchSample {
    double u_m;
    double w_m;
  };

  // The device mesh (double vertices, index triples) and the per-pass ray and hit arrays
  // of discovery. Every method queues its work on the caller's stream.
  class SbrTraceSession {
   public:
    // Rays per trace call, which bounds the session's device arrays.
    static constexpr std::size_t kPassRays = std::size_t{1} << 20;

    SbrTraceSession();
    ~SbrTraceSession();
    SbrTraceSession(const SbrTraceSession&) = delete;
    SbrTraceSession& operator=(const SbrTraceSession&) = delete;

    // queries trace mesh's geometry (a Tracer built from it, or a SceneTracer frame 0
    // that places the meshes mesh concatenates) and outlive the session. bounce_offset_m
    // lifts each bounce origin off its face along the normal (shadow_ray_offset_m). A
    // later start replaces the mesh and keeps the ray arrays. The mesh uploads on stream;
    // work on another stream reads it only after stream is synchronized.
    Status start(const TriangleMesh& mesh,
                 RayQueries& queries,
                 double bounce_offset_m,
                 cudaStream_t stream);

    // Face sequence of the ray through each device sample (count <= kPassRays), traced
    // to max_bounces hits, into device sequences[count]. A ray stops at a miss, or when it
    // would hit its last face again; unused bounces are -1. A sample with a non-finite
    // coordinate launches no ray (all -1).
    Status trace(const LaunchGrid& grid,
                 const LaunchSample* samples,
                 std::size_t count,
                 int max_bounces,
                 sbr_math::FaceSequence* sequences,
                 cudaStream_t stream);

    // The device mesh: x, y, z per vertex, and three vertex indices per triangle.
    const double* vertices_m() const noexcept;
    const std::uint32_t* indices() const noexcept;

    // Device bytes the session holds for a mesh of this size.
    static std::size_t device_bytes(const TriangleMesh& mesh) noexcept;

   private:
    struct State;
    std::unique_ptr<State> state_;
  };

}  // namespace curf::complex_scene::sbr_detail
