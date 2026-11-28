// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Shared host/CUDA vector, phase reduction and compensated summation.
 *
 * Every model and stage uses these value-only helpers instead of local copies.
 * Precision policy: geometry, delays, phases and accumulations are binary64;
 * carrier-delay phase products keep their fractional cycles through
 * reduced_product; coherent sums use the compensated update below; signal
 * tensors are stored as c64 after one final rounding.
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <curf/core/constants.hpp>
#include <curf/core/types.hpp>
#include <string_view>

#if defined(__CUDACC__)
#define CURF_MATH_HD __host__ __device__
#else
#define CURF_MATH_HD
#endif

namespace curf {
  /** Cartesian vector in the caller's frame and units. */
  struct Vec3 {
    double x, y, z;
  };

  /** Component-wise difference; both arguments use the same frame and units. */
  CURF_MATH_HD inline Vec3 subtract(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }

  /** Dot product, in x, y, z order. */
  CURF_MATH_HD inline double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

  /** Right-handed cross product. */
  CURF_MATH_HD inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
  }

  /** Signed fractional part x - nearbyint(x), in [-0.5, 0.5]. */
  CURF_MATH_HD inline double fraction(double x) { return x - nearbyint(x); }

  /** Fractional cycles of a*b, retaining the fma product residual so large
   * carrier-delay products keep their fractional phase.
   */
  CURF_MATH_HD inline double reduced_product(double a, double b) {
    const double high = a * b;
    const double low = fma(a, b, -high);
    return fraction(fraction(high) + low);
  }

  /** exp(+i*2*pi*cycles), reducing whole cycles before trigonometry. */
  CURF_MATH_HD inline c128 phase_value(double cycles) {
    const double angle = 2 * kPi * fraction(cycles);
    double sine = 0, cosine = 0;
    sincos(angle, &sine, &cosine);
    return {cosine, sine};
  }

  /** Kahan update; the caller keeps one correction per running sum. */
  CURF_MATH_HD inline void compensated(double value, double& sum, double& correction) {
    const double corrected_value = value - correction;
    const double new_sum = sum + corrected_value;
    correction = (new_sum - sum) - corrected_value;
    sum = new_sum;
  }

}  // namespace curf
#undef CURF_MATH_HD
