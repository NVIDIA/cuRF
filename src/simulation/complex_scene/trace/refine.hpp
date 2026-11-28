// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Device math shared by the OptiX programs of both tracers: the double-precision
 *        Moller-Trumbore refinement of a float candidate, and the float ray conversion.
 */
#pragma once

namespace curf::complex_scene::trace_detail {

  // A finite cap on tmax for unbounded rays; every scene is far smaller.
  inline constexpr float kLargestTmax_m = 1e16f;

  // Below this |det| / (|e1| |e2|) the ray is nearly parallel to the triangle plane and
  // the double solve is ill-conditioned; the float result from OptiX is used instead.
  inline constexpr double kRelativeDeterminantFloor = 1e-12;

  struct RefinedHit {
    double distance_m;
    double barycentric_u;
    double barycentric_v;
    bool valid;  // false when the determinant is below the floor
  };

  __device__ __forceinline__ void difference(const double* a, const double* b, double* out) {
    out[0] = a[0] - b[0];
    out[1] = a[1] - b[1];
    out[2] = a[2] - b[2];
  }

  __device__ __forceinline__ void cross(const double* a, const double* b, double* out) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
  }

  __device__ __forceinline__ double dot(const double* a, const double* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }

  // Moller-Trumbore in double for a unit ray direction against the triangle (a, b, c).
  __device__ __forceinline__ RefinedHit refine_triangle(const double* a,
                                                        const double* b,
                                                        const double* c,
                                                        const double* origin_m,
                                                        const double* direction) {
    double edge1[3];
    double edge2[3];
    double offset[3];
    double p[3];
    double q[3];
    difference(b, a, edge1);
    difference(c, a, edge2);
    difference(origin_m, a, offset);
    cross(direction, edge2, p);
    const double determinant = dot(edge1, p);
    const double scale = sqrt(dot(edge1, edge1) * dot(edge2, edge2));
    if (!(fabs(determinant) >= kRelativeDeterminantFloor * scale)) {
      return {0.0, 0.0, 0.0, false};
    }
    const double inverse = 1.0 / determinant;
    cross(offset, edge1, q);
    return {dot(edge2, q) * inverse, dot(offset, p) * inverse, dot(direction, q) * inverse, true};
  }

  __device__ __forceinline__ bool in_range(double distance_m, double max_distance_m) {
    return distance_m > 0.0 && distance_m <= max_distance_m;
  }

  __device__ __forceinline__ float3 to_float3(const double* value) {
    return make_float3(__double2float_rn(value[0]),
                       __double2float_rn(value[1]),
                       __double2float_rn(value[2]));
  }

  // Rounded up, so OptiX keeps every candidate the double test may accept.
  __device__ __forceinline__ float float_tmax_m(double max_distance_m) {
    return fminf(__double2float_ru(max_distance_m), kLargestTmax_m);
  }

}  // namespace curf::complex_scene::trace_detail
