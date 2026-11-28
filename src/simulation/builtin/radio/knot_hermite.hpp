// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The cubic Hermite interpolation of sampled knots, shared by the sampled platform
 *        motion (host) and the point scene's trajectory targets (host and device).
 *
 * One function evaluates every interval, so a caller compiled without FMA contraction
 * (the point-scene kernels and their host mirror) gets the same bits on host and device.
 */
#pragma once

// Host and device qualifiers for the knot functions here and in the headers that
// build on them (scene/point_kernels.hpp).
#if !defined(CURF_KNOT_HD)
#if defined(__CUDACC__)
#define CURF_KNOT_HD __host__ __device__
#else
#define CURF_KNOT_HD
#endif
#endif

namespace curf::scene::detail {
  /**
   * Position (m) and velocity (m/s) on the knot interval from (p0, v0) to (p1, v1) of
   * length h seconds, at the fraction u = (t - t0) / h in [0, 1]: the cubic Hermite with
   * basis h00 = 2u^3 - 3u^2 + 1, h10 = u^3 - 2u^2 + u, h01 = -2u^3 + 3u^2,
   * h11 = u^3 - u^2, written in difference form (p0 + h01 (p1 - p0) + ...) so a constant
   * offset stays exact, and its analytic time derivative. Nonfinite results are written
   * as computed.
   */
  CURF_KNOT_HD inline void hermite_knot(const double* p0,
                                        const double* v0,
                                        const double* p1,
                                        const double* v1,
                                        double u,
                                        double h,
                                        double* position,
                                        double* velocity) noexcept {
    const double u2 = u * u, u3 = u2 * u;
    const double h10 = u3 - 2 * u2 + u, h01 = -2 * u3 + 3 * u2, h11 = u3 - u2;
    for (int j = 0; j < 3; ++j) {
      const double displacement = p1[j] - p0[j];
      position[j] = p0[j] + h01 * displacement + h10 * h * v0[j] + h11 * h * v1[j];
      velocity[j] = (-6 * u2 + 6 * u) * (displacement / h) + (3 * u2 - 4 * u + 1) * v0[j] +
                    (3 * u2 - 2 * u) * v1[j];
    }
  }
}  // namespace curf::scene::detail
