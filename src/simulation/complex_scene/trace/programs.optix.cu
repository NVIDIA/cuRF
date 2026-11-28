// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// OptiX device programs of the tracer, compiled to OptiX IR. OptiX selects candidates in
// float, in a frame centered on the mesh; the any-hit program accepts a candidate only
// when its distance, recomputed in double from the absolute double vertices, lies in
// (0, max_distance_m], so traversal continues past rejected candidates.

#include <optix.h>

#include "trace/launch_params.hpp"
#include "trace/refine.hpp"

using curf::complex_scene::trace_detail::HitRecord;
using curf::complex_scene::trace_detail::kNoTriangle;
using curf::complex_scene::trace_detail::LaunchParams;
using curf::complex_scene::trace_detail::RayRecord;

extern "C" {
__constant__ LaunchParams params;
}

namespace {

  using curf::complex_scene::trace_detail::difference;
  using curf::complex_scene::trace_detail::float_tmax_m;
  using curf::complex_scene::trace_detail::in_range;
  using curf::complex_scene::trace_detail::refine_triangle;
  using curf::complex_scene::trace_detail::RefinedHit;
  using curf::complex_scene::trace_detail::to_float3;

  __device__ __forceinline__ const double* vertex_m(unsigned int vertex) {
    return params.vertices_m + 3ull * vertex;
  }

  __device__ RefinedHit refine_hit(unsigned int triangle, const RayRecord& ray) {
    const unsigned int* corners = params.indices + 3ull * triangle;
    return refine_triangle(vertex_m(corners[0]),
                           vertex_m(corners[1]),
                           vertex_m(corners[2]),
                           ray.origin_m,
                           ray.direction);
  }

  // The ray origin in the GAS frame: shifted by the frame center in double, then rounded,
  // so float precision follows the mesh size rather than its distance from the origin.
  __device__ __forceinline__ float3 gas_frame_origin(const RayRecord& ray) {
    double relative_m[3];
    difference(ray.origin_m, params.frame_center_m, relative_m);
    return to_float3(relative_m);
  }

}  // namespace

extern "C" __global__ void __raygen__nearest() {
  const unsigned int index = optixGetLaunchIndex().x;
  if (index >= params.ray_count) {
    return;
  }
  const RayRecord ray = params.rays[index];
  unsigned int triangle = kNoTriangle;
  unsigned int distance_bits = 0;
  unsigned int u_bits = 0;
  unsigned int v_bits = 0;
  optixTrace(params.gas,
             gas_frame_origin(ray),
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
             v_bits);

  HitRecord hit{__longlong_as_double(0x7FF0000000000000LL), -1, 0.0f, 0.0f};
  if (triangle != kNoTriangle) {
    // The any-hit program accepted this triangle with the same refinement.
    const RefinedHit refined = refine_hit(triangle, ray);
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

  // 1 when ray `index` hits a triangle in (0, max_distance_m]. The ray index rides in
  // payload 1 for the any-hit program.
  __device__ unsigned char occluded_ray(unsigned int index) {
    const RayRecord ray = params.rays[index];
    // Any value but kNoTriangle; only the miss program overwrites it.
    unsigned int triangle = 0;
    unsigned int ray_index = index;
    optixTrace(params.gas,
               gas_frame_origin(ray),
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
// RayQueries::occluded_sets_in_frames says; untraced rays get 0. A ray without length has
// no hit in (0, max_distance_m], so the cells skip it.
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
      const unsigned char blocked =
          decided || !clear || !(params.rays[ray_index].max_distance_m > 0.0)
              ? 0
              : occluded_ray(ray_index);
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

// Rejects candidates whose double distance lies outside (0, max_distance_m]. Occlusion
// launches carry the ray index in payload 1.
extern "C" __global__ void __anyhit__in_range() {
  const unsigned int index =
      params.blocked != nullptr ? optixGetPayload_1() : optixGetLaunchIndex().x;
  const RayRecord& ray = params.rays[index];
  const RefinedHit refined = refine_hit(optixGetPrimitiveIndex(), ray);
  const double distance_m =
      refined.valid ? refined.distance_m : static_cast<double>(optixGetRayTmax());
  if (!in_range(distance_m, ray.max_distance_m)) {
    optixIgnoreIntersection();
  }
}

extern "C" __global__ void __closesthit__nearest() {
  const float2 barycentrics = optixGetTriangleBarycentrics();
  optixSetPayload_0(optixGetPrimitiveIndex());
  optixSetPayload_1(__float_as_uint(optixGetRayTmax()));
  optixSetPayload_2(__float_as_uint(barycentrics.x));
  optixSetPayload_3(__float_as_uint(barycentrics.y));
}

extern "C" __global__ void __miss__none() { optixSetPayload_0(kNoTriangle); }
