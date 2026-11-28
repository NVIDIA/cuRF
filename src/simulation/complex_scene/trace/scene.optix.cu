// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// OptiX device programs of the scene tracer, compiled to OptiX IR. Each ray traverses the
// instance structure of its frame in float; the any-hit program moves the ray into the
// hit instance's frame (a mesh's, with the frame's double pose, or a surface grid's) and
// accepts a candidate only when its double distance lies in (0, max_distance_m], as the
// single-mesh programs do.

#include <optix.h>

#include "trace/launch_params.hpp"
#include "trace/refine.hpp"
#include "trace/surface_grid.hpp"

using curf::complex_scene::trace_detail::HitRecord;
using curf::complex_scene::trace_detail::InstancePoseRecord;
using curf::complex_scene::trace_detail::kNoTriangle;
using curf::complex_scene::trace_detail::RayRecord;
using curf::complex_scene::trace_detail::SceneLaunchParams;
using curf::complex_scene::trace_detail::SurfaceRecord;

extern "C" {
__constant__ SceneLaunchParams params;
}

namespace {

  using curf::complex_scene::trace_detail::difference;
  using curf::complex_scene::trace_detail::float_tmax_m;
  using curf::complex_scene::trace_detail::in_range;
  using curf::complex_scene::trace_detail::refine_triangle;
  using curf::complex_scene::trace_detail::RefinedHit;
  using curf::complex_scene::trace_detail::to_float3;

  __device__ __forceinline__ unsigned int ray_frame(unsigned int index) {
    return params.ray_frames != nullptr ? params.ray_frames[index] : 0u;
  }

  __device__ __forceinline__ const double* vertex_m(unsigned int vertex) {
    return params.vertices_m + 3ull * vertex;
  }

  // R^T value: a frame vector in the mesh frame.
  __device__ __forceinline__ void to_mesh_frame(const InstancePoseRecord& pose,
                                                const double* value,
                                                double* out) {
    for (int i = 0; i < 3; ++i)
      out[i] = pose.rotation[0][i] * value[0] + pose.rotation[1][i] * value[1] +
               pose.rotation[2][i] * value[2];
  }

  // The ray moved into mesh `mesh`'s frame with its double pose in `frame` (a rigid motion
  // keeps distances), then refined against global triangle `triangle`.
  __device__ RefinedHit refine_mesh_hit(unsigned int frame,
                                        unsigned int mesh,
                                        unsigned int triangle,
                                        const RayRecord& ray) {
    const InstancePoseRecord& pose =
        params.poses[static_cast<unsigned long long>(frame) * params.mesh_count + mesh];
    double offset_m[3];
    double origin_m[3];
    double direction[3];
    difference(ray.origin_m, pose.origin_m, offset_m);
    to_mesh_frame(pose, offset_m, origin_m);
    to_mesh_frame(pose, ray.direction, direction);
    const unsigned int* corners = params.indices + 3ull * triangle;
    return refine_triangle(vertex_m(corners[0]),
                           vertex_m(corners[1]),
                           vertex_m(corners[2]),
                           origin_m,
                           direction);
  }

  // The ray moved into a surface grid's frame (a translation), then refined against the
  // grid's triangle `local`.
  __device__ RefinedHit refine_surface_hit(const SurfaceRecord& surface,
                                           unsigned int local,
                                           const RayRecord& ray) {
    double origin_m[3];
    difference(ray.origin_m, surface.origin_m, origin_m);
    unsigned long long corners[3];
    curf::complex_scene::grid_triangle_vertices(local, surface.nx, corners);
    return refine_triangle(surface.vertices_m + 3 * corners[0],
                           surface.vertices_m + 3 * corners[1],
                           surface.vertices_m + 3 * corners[2],
                           origin_m,
                           ray.direction);
  }

  // instance is a mesh index below mesh_count, else mesh_count + a surface slot; triangle
  // is global.
  __device__ RefinedHit refine_hit(unsigned int frame,
                                   unsigned int instance,
                                   unsigned int triangle,
                                   const RayRecord& ray) {
    if (instance < params.mesh_count) return refine_mesh_hit(frame, instance, triangle, ray);
    const SurfaceRecord& surface = params.surfaces[instance - params.mesh_count];
    return refine_surface_hit(surface, triangle - surface.face_base, ray);
  }

  __device__ __forceinline__ unsigned int global_triangle(unsigned int instance,
                                                          unsigned int primitive) {
    return instance < params.mesh_count
               ? params.face_offsets[instance] + primitive
               : params.surfaces[instance - params.mesh_count].face_base + primitive;
  }

}  // namespace

extern "C" __global__ void __raygen__nearest() {
  const unsigned int index = optixGetLaunchIndex().x;
  if (index >= params.ray_count) {
    return;
  }
  const RayRecord ray = params.rays[index];
  const unsigned int frame = ray_frame(index);
  unsigned int triangle = kNoTriangle;
  unsigned int distance_bits = 0;
  unsigned int u_bits = 0;
  unsigned int v_bits = 0;
  unsigned int instance = 0;
  optixTrace(params.frames[frame],
             to_float3(ray.origin_m),
             to_float3(ray.direction),
             0.0f,
             float_tmax_m(ray.max_distance_m),
             0.0f,
             OptixVisibilityMask(255),
             OPTIX_RAY_FLAG_NONE,
             0,
             1,
             0,
             triangle,
             distance_bits,
             u_bits,
             v_bits,
             instance);

  HitRecord hit{__longlong_as_double(0x7FF0000000000000LL), -1, 0.0f, 0.0f};
  if (triangle != kNoTriangle) {
    // The any-hit program accepted this triangle with the same refinement.
    const RefinedHit refined = refine_hit(frame, instance, triangle, ray);
    const double distance_m =
        refined.valid ? refined.distance_m : static_cast<double>(__uint_as_float(distance_bits));
    if (in_range(distance_m, ray.max_distance_m)) {
      hit.distance_m = distance_m;
      hit.triangle = static_cast<long long>(triangle);
      hit.barycentric_u =
          refined.valid ? static_cast<float>(refined.barycentric_u) : __uint_as_float(u_bits);
      hit.barycentric_v =
          refined.valid ? static_cast<float>(refined.barycentric_v) : __uint_as_float(v_bits);
    }
  }
  params.hits[index] = hit;
}

namespace {

  // 1 when ray `index` hits a triangle in (0, max_distance_m]. A ray without length has no
  // such hit, so it is not traced. The ray index rides in payload 1 for the any-hit program.
  __device__ unsigned char occluded_ray(unsigned int index) {
    const RayRecord ray = params.rays[index];
    if (!(ray.max_distance_m > 0.0)) {
      return 0;
    }
    // Any value but kNoTriangle; only the miss program overwrites it.
    unsigned int triangle = 0;
    unsigned int ray_index = index;
    optixTrace(params.frames[ray_frame(index)],
               to_float3(ray.origin_m),
               to_float3(ray.direction),
               0.0f,
               float_tmax_m(ray.max_distance_m),
               0.0f,
               OptixVisibilityMask(255),
               OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
               0,
               1,
               0,
               triangle,
               ray_index);
    return triangle != kNoTriangle ? 1 : 0;
  }

}  // namespace

// One ray per launch index, or with sets_per_cell one cell's sets in order, stopped as
// RayQueries::occluded_sets_in_frames says; untraced rays get 0.
extern "C" __global__ void __raygen__occluded() {
  const unsigned int index = optixGetLaunchIndex().x;
  if (index >= params.ray_count) {
    return;
  }
  if (params.sets_per_cell == 0) {
    params.blocked[index] = occluded_ray(index);
    return;
  }
  const unsigned int first = index * params.sets_per_cell * params.rays_per_set;
  bool decided = false;
  bool first_clear = true;
  for (unsigned int set = 0; set < params.sets_per_cell; ++set) {
    bool clear = true;
    for (unsigned int ray = 0; ray < params.rays_per_set; ++ray) {
      const unsigned int ray_index = first + set * params.rays_per_set + ray;
      const unsigned char blocked = decided || !clear ? 0 : occluded_ray(ray_index);
      params.blocked[ray_index] = blocked;
      clear = clear && blocked == 0;
    }
    if (set == 0) {
      first_clear = clear;
    } else if (clear != first_clear) {
      decided = true;
    }
  }
}

// Rejects candidates whose double distance lies outside (0, max_distance_m]. An instance's
// instanceId is its mesh index, or mesh_count + its surface slot. Occlusion launches carry
// the ray index in payload 1.
extern "C" __global__ void __anyhit__in_range() {
  const unsigned int index =
      params.blocked != nullptr ? optixGetPayload_1() : optixGetLaunchIndex().x;
  const RayRecord& ray = params.rays[index];
  const unsigned int instance = optixGetInstanceId();
  const RefinedHit refined = refine_hit(ray_frame(index),
                                        instance,
                                        global_triangle(instance, optixGetPrimitiveIndex()),
                                        ray);
  const double distance_m =
      refined.valid ? refined.distance_m : static_cast<double>(optixGetRayTmax());
  if (!in_range(distance_m, ray.max_distance_m)) {
    optixIgnoreIntersection();
  }
}

extern "C" __global__ void __closesthit__nearest() {
  const float2 barycentrics = optixGetTriangleBarycentrics();
  const unsigned int instance = optixGetInstanceId();
  optixSetPayload_0(global_triangle(instance, optixGetPrimitiveIndex()));
  optixSetPayload_1(__float_as_uint(optixGetRayTmax()));
  optixSetPayload_2(__float_as_uint(barycentrics.x));
  optixSetPayload_3(__float_as_uint(barycentrics.y));
  optixSetPayload_4(instance);
}

extern "C" __global__ void __miss__none() { optixSetPayload_0(kNoTriangle); }
