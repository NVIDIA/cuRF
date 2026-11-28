// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/coordinates/surface.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/metadata_regions.hpp"
#include "coordinates/processing/wgs84.hpp"

namespace {
  using V = std::array<double, 3>;

  /** @brief Read finite host triples without changing caller data. */
  V read(const double* p) {
    if (!p) throw std::invalid_argument("Surface vector is null");
    V v{p[0], p[1], p[2]};
    for (auto x : v)
      if (!std::isfinite(x)) throw std::invalid_argument("Surface vector is nonfinite");
    return v;
  }

  /** @brief Small host vector product for metadata validation. */
  double dot(V a, V b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

  /** @brief Validate the bounded local projection before any payload submission. */
  void validate(const curf_wgs84_surface* s) {
    if (!s) throw std::invalid_argument("Surface is null");
    const auto center = read(s->center_m), row = read(s->row_direction),
               col = read(s->column_direction);
    if (s->rows < 1 || s->columns < 1 || s->rows > INT64_MAX / s->columns / 3 ||
        !std::isfinite(s->height_m) || std::abs(s->height_m) > 100000 || !(s->row_spacing_m > 0) ||
        !(s->column_spacing_m > 0) || !std::isfinite(s->row_spacing_m) ||
        !std::isfinite(s->column_spacing_m))
      throw std::invalid_argument("Surface extent, height or spacing is invalid");
    const auto g = curf::detail::wgs84::inverse(center.data());
    if (!std::isfinite(g.height) || std::abs(g.height - s->height_m) > 1e-6)
      throw std::invalid_argument("Surface centre and ellipsoidal height disagree");
    V up{};
    curf::detail::wgs84::normal(g, up.data());
    const double orientation = up[0] * (col[1] * row[2] - col[2] * row[1]) +
                               up[1] * (col[2] * row[0] - col[0] * row[2]) +
                               up[2] * (col[0] * row[1] - col[1] * row[0]);
    if (std::abs(dot(row, row) - 1) > 1e-12 || std::abs(dot(col, col) - 1) > 1e-12 ||
        std::abs(dot(row, col)) > 1e-12 || std::abs(dot(row, up)) > 1e-12 ||
        std::abs(dot(col, up)) > 1e-12 || std::abs(orientation - 1) > 1e-12)
      throw std::invalid_argument("Surface directions must form an oriented unit tangent basis");
    const double support = std::hypot((s->rows - 1) * 0.5 * s->row_spacing_m,
                                      (s->columns - 1) * 0.5 * s->column_spacing_m);
    if (!std::isfinite(support) || support > 100000)
      throw std::invalid_argument("Surface tangent support exceeds the qualified 100 km radius");
  }
}  // namespace

extern "C" curf_status curf_wgs84_surface_validate(const curf_wgs84_surface* s, curf_error* error) {
  return curf::detail::guard_call("curf_wgs84_surface_validate", error, [=] { validate(s); });
}

extern "C" curf_status curf_derive_wgs84_surface(const double* center,
                                                 const double* direction,
                                                 curf_wgs84_surface* output,
                                                 int64_t rows,
                                                 int64_t columns,
                                                 double dr,
                                                 double dc,
                                                 const double* height,
                                                 curf_error* error) {
  return curf::detail::guard_call("curf_derive_wgs84_surface", error, [=] {
    if (!output) throw std::invalid_argument("Surface output is null");
    const auto region = curf::detail::metadata_region_for(std::span(output, 1));
    for (auto input : {curf::detail::metadata_region_for(std::span(center, 3)),
                       curf::detail::metadata_region_for(std::span(direction, 3)),
                       curf::detail::metadata_region_for(std::span(height, height ? 1 : 0))})
      curf::detail::require_disjoint_metadata(region, input);
    const auto c = read(center), d = read(direction);
    auto g = curf::detail::wgs84::inverse(c.data());
    if (!std::isfinite(g.height) || std::abs(g.height) > 100000)
      throw std::invalid_argument("Scene centre is outside the supported WGS84 height domain");
    if (height) g.height = *height;
    curf_wgs84_surface s{};
    s.height_m = g.height;
    s.rows = rows;
    s.columns = columns;
    s.row_spacing_m = dr;
    s.column_spacing_m = dc;
    curf::detail::wgs84::geodetic_to_ecef(g, s.center_m);
    V up{};
    curf::detail::wgs84::normal(g, up.data());
    const double projection = dot(d, up);
    V col{};
    for (int j = 0; j < 3; ++j) col[j] = d[j] - projection * up[j];
    const double norm = std::hypot(col[0], col[1], col[2]);
    if (!(norm > 0) || !std::isfinite(norm))
      throw std::invalid_argument("Surface orientation has no finite tangent component");
    for (int j = 0; j < 3; ++j) s.column_direction[j] = col[j] / norm;
    s.row_direction[0] = up[1] * s.column_direction[2] - up[2] * s.column_direction[1];
    s.row_direction[1] = up[2] * s.column_direction[0] - up[0] * s.column_direction[2];
    s.row_direction[2] = up[0] * s.column_direction[1] - up[1] * s.column_direction[0];
    validate(&s);
    *output = s;
  });
}
