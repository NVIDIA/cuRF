// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/coordinates/math.hpp>
#include <curf/core/host_device.hpp>

namespace curf::radio::propagation {
  /** Euclidean distance in the units of both positions. */
  CURF_HOST_DEVICE inline double distance(Vec3 a, Vec3 b) {
    const Vec3 difference = subtract(a, b);
    return sqrt(dot(difference, difference));
  }

  /** Path difference |point-sensor|-|reference-sensor| as a difference-of-
   * squares quotient, avoiding the subtraction of two large ranges.
   */
  CURF_HOST_DEVICE inline double length_difference(Vec3 sensor, Vec3 point, Vec3 reference) {
    // (|a|^2 - |b|^2) / (|a| + |b|) with |a|^2 - |b|^2 = (a - b).(a + b).
    const Vec3 a = subtract(point, sensor), b = subtract(reference, sensor),
               a_minus_b = subtract(point, reference);
    const double denominator = sqrt(dot(a, a)) + sqrt(dot(b, b));
    return denominator == 0 ? 0 : dot(a_minus_b, {a.x + b.x, a.y + b.y, a.z + b.z}) / denominator;
  }

}  // namespace curf::radio::propagation
