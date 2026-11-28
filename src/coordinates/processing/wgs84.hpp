// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COORDINATES_WGS84_HPP_
#define CURF_SRC_DETAIL_COORDINATES_WGS84_HPP_
#include <cmath>

#include "curf/coordinates/surface.h"
#ifdef __CUDACC__
#define CURF_GEOMETRY_HD __host__ __device__
#else
#define CURF_GEOMETRY_HD
#endif
namespace curf::detail::wgs84 {
  inline constexpr double a = 6378137.0;
  inline constexpr double f = 1.0 / 298.257223563;
  inline constexpr double e2 = f * (2 - f);

  /** @brief Radians and ellipsoidal metres; deliberately private, not a new CRS API. */
  struct Geodetic {
    double latitude, longitude, height;
  };

  /** @brief Invert ECEF with convergent normal iteration in the qualified near-surface domain. */
  CURF_GEOMETRY_HD inline Geodetic inverse(const double* p) {
    const double horizontal = ::hypot(p[0], p[1]);
    double latitude = ::atan2(p[2], horizontal * (1 - e2));
    for (int i = 0; i < 12; ++i) {
      const double sine = ::sin(latitude);
      const double n = a / ::sqrt(1 - e2 * sine * sine);
      latitude = ::atan2(p[2] + e2 * n * sine, horizontal);
    }
    const double sine = ::sin(latitude), cosine = ::cos(latitude);
    // Normal projection avoids p/cos(latitude), including at the poles.
    return {latitude,
            ::atan2(p[1], p[0]),
            horizontal * cosine + p[2] * sine - a * ::sqrt(1 - e2 * sine * sine)};
  }

  /** @brief EPSG:9602 ellipsoidal geographic-to-ECEF expression, in binary64. */
  CURF_GEOMETRY_HD inline void geodetic_to_ecef(Geodetic g, double* p) {
    const double sine = ::sin(g.latitude), cosine = ::cos(g.latitude);
    const double n = a / ::sqrt(1 - e2 * sine * sine);
    p[0] = (n + g.height) * cosine * ::cos(g.longitude);
    p[1] = (n + g.height) * cosine * ::sin(g.longitude);
    p[2] = (n * (1 - e2) + g.height) * sine;
  }

  /** @brief Outward unit normal from geodetic latitude/longitude. */
  CURF_GEOMETRY_HD inline void normal(Geodetic g, double* n) {
    n[0] = ::cos(g.latitude) * ::cos(g.longitude);
    n[1] = ::cos(g.latitude) * ::sin(g.longitude);
    n[2] = ::sin(g.latitude);
  }

  /** @brief Intersect the local-up line with the convex parallel surface; return residual height.
   */
  CURF_GEOMETRY_HD inline double point(const curf_wgs84_surface& s,
                                       double row,
                                       double column,
                                       double* p) {
    double up[3];
    normal(inverse(s.center_m), up);
    double tangent[3];
    for (int j = 0; j < 3; ++j)
      tangent[j] = s.center_m[j] +
                   (row - (s.rows - 1) * 0.5) * s.row_spacing_m * s.row_direction[j] +
                   (column - (s.columns - 1) * 0.5) * s.column_spacing_m * s.column_direction[j];
    double displacement = 0;
    for (int i = 0; i < 8; ++i) {
      for (int j = 0; j < 3; ++j) p[j] = tangent[j] + displacement * up[j];
      const auto g = inverse(p);
      double n[3];
      normal(g, n);
      displacement -= (g.height - s.height_m) / (up[0] * n[0] + up[1] * n[1] + up[2] * n[2]);
    }
    for (int j = 0; j < 3; ++j) p[j] = tangent[j] + displacement * up[j];
    return ::fabs(inverse(p).height - s.height_m);
  }

  /**
   * @brief Enclose the complete curved chart, including a four-micrometre evaluation allowance.
   * @details Within 100 km and |h|<=100 km, WGS84 principal curvature radii exceed 6 Mm.
   * The enclosing sphere comparison gives sag <= s^2/6Mm for s<=100km (twice the leading sag).
   */
  inline double radius(const curf_wgs84_surface& s) {
    const double horizontal =
        ::hypot((s.rows - 1) * 0.5 * s.row_spacing_m, (s.columns - 1) * 0.5 * s.column_spacing_m);
    return ::hypot(horizontal, horizontal * horizontal / 6000000.0) + 4e-6;
  }
}  // namespace curf::detail::wgs84

#undef CURF_GEOMETRY_HD
#endif  // CURF_SRC_DETAIL_COORDINATES_WGS84_HPP_
