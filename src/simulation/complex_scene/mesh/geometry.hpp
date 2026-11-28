// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Double-precision 3-vector shared by the mesh, trace and solver modules.
 */
#pragma once

#include <array>
#include <cmath>

namespace curf::complex_scene {

  // A plain array, so meshes, rays and test fixtures exchange vectors without conversion.
  // The helpers are constexpr where the standard library allows, so CUDA code compiled
  // with --expt-relaxed-constexpr can call them too.
  using Vec3 = std::array<double, 3>;

  constexpr double dot(const Vec3& a, const Vec3& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }

  constexpr Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
  }

  constexpr Vec3 scaled(const Vec3& a, double factor) {
    return {a[0] * factor, a[1] * factor, a[2] * factor};
  }

  constexpr Vec3 sum(const Vec3& a, const Vec3& b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
  }

  // a - b.
  constexpr Vec3 difference(const Vec3& a, const Vec3& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
  }

  inline double norm(const Vec3& a) { return std::sqrt(dot(a, a)); }

}  // namespace curf::complex_scene
