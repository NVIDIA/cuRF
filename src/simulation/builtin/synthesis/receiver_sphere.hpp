// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Host fast path for the point mechanism's receive-leg check.
 *
 * Points::evaluate requires every squared receive leg, from each target at each
 * source time to each receive element of the block, to be positive and finite
 * in f64. clear_of_receivers settles a target against all receivers at once
 * and never accepts a target the exact per-receiver test would reject.
 */
#pragma once

#include <array>
#include <cmath>

#if defined(__CUDACC__)
#define CURF_SPHERE_HD __host__ __device__
#else
#define CURF_SPHERE_HD
#endif

namespace curf::scene::detail {
  // Bounding sphere of a block's receive elements (scene m): the first
  // element as center, the largest distance to it as radius, and the largest
  // coordinate magnitude.
  struct ReceiverSphere {
    std::array<double, 3> center{};
    double radius = 0, extent = 0;
    CURF_SPHERE_HD void add(const std::array<double, 3>& receiver, bool first) noexcept {
      if (first) center = receiver;
      double squared = 0;
      for (int j = 0; j < 3; ++j) {
        const double delta = receiver[j] - center[j];
        squared += delta * delta;
        if (::fabs(receiver[j]) > extent) extent = ::fabs(receiver[j]);
      }
      const double distance = ::sqrt(squared);
      if (distance > radius) radius = distance;
    }
  };

  // True when every squared receive leg from the finite `position` to a
  // receiver of `sphere` is positive and finite as the exact test computes
  // it. With every coordinate at most 1e150 m, each |delta| is at most 2e150
  // and the sum of squares stays finite. The computed distance to the center
  // minus the radius bounds the true distance to every receiver from below
  // to within far less than the relative slack, so a margin above the slack
  // plus 1e-100 m leaves one delta of at least 5e-101 m, whose square is a
  // positive normal number.
  CURF_SPHERE_HD inline bool clear_of_receivers(const std::array<double, 3>& position,
                                                const ReceiverSphere& sphere) noexcept {
    constexpr double limit_m = 1e150, floor_m = 1e-100, relative = 1e-9;
    double squared = 0, position_norm = 0, center_norm = 0, extent = sphere.extent;
    for (int j = 0; j < 3; ++j) {
      const double delta = position[j] - sphere.center[j];
      squared += delta * delta;
      position_norm += position[j] * position[j];
      center_norm += sphere.center[j] * sphere.center[j];
      if (::fabs(position[j]) > extent) extent = ::fabs(position[j]);
    }
    if (!(extent <= limit_m)) return false;
    const double distance = ::sqrt(squared);
    const double slack =
        relative * (distance + sphere.radius + ::sqrt(position_norm) + ::sqrt(center_norm)) +
        floor_m;
    return distance - sphere.radius > slack;
  }
}  // namespace curf::scene::detail
#undef CURF_SPHERE_HD
