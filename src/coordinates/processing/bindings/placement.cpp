// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/coordinates/placement.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "common/processing/c_api_guard.hpp"
#include "curf/error.hpp"

namespace {
  using V = std::array<long double, 3>;

  /// @brief Compute host geometry in extended precision without changing public double storage.
  long double dot(const V& a, const V& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

  V cross(const V& a, const V& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
  }

  /// @brief Compare only active scientific fields; never compare padding/inactive optional bytes.
  bool same_frame(const curf_coordinate_frame& a, const curf_coordinate_frame& b) {
    if (a.frame_type != b.frame_type || a.ellipsoid != b.ellipsoid || a.flags != b.flags)
      return false;
    if ((a.flags & CURF_COORDINATE_FRAME_HAS_ANCHOR) &&
        (a.anchor.latitude_deg != b.anchor.latitude_deg ||
         a.anchor.longitude_deg != b.anchor.longitude_deg ||
         a.anchor.ellipsoid_height_m != b.anchor.ellipsoid_height_m))
      return false;
    if (a.flags & CURF_COORDINATE_FRAME_HAS_EPOCH) {
      const auto& x = a.epoch;
      const auto& y = b.epoch;
      return x.time_scale == y.time_scale && x.reference_year == y.reference_year &&
             x.reference_month == y.reference_month && x.reference_day == y.reference_day &&
             x.reference_hour == y.reference_hour && x.reference_minute == y.reference_minute &&
             x.reference_second == y.reference_second &&
             x.reference_fractional_second == y.reference_fractional_second &&
             x.elapsed_seconds == y.elapsed_seconds;
    }
    return true;
  }

  /// @brief Invert the strongest Cartesian minor instead of projecting independently onto steps.
  /// Extended precision protects the determinant; a separate normal residual tests coplanarity.
  struct Basis {
    V row, column, normal;
    int a = 0, b = 1;
    long double determinant, normal_scale;

    explicit Basis(const curf_image_grid& grid)
        : row{grid.row_step_m[0], grid.row_step_m[1], grid.row_step_m[2]},
          column{grid.column_step_m[0], grid.column_step_m[1], grid.column_step_m[2]},
          normal(cross(row, column)) {
      int dominant = 0;
      for (int i = 1; i < 3; ++i)
        if (std::abs(normal[i]) > std::abs(normal[dominant])) dominant = i;
      a = (dominant + 1) % 3;
      b = (dominant + 2) % 3;
      determinant = normal[dominant];
      normal_scale = std::sqrt(dot(normal, normal)) *
                     std::min(std::sqrt(dot(row, row)), std::sqrt(dot(column, column)));
    }

    V coordinates(const V& delta) const {
      return {(delta[a] * column[b] - delta[b] * column[a]) / determinant,
              (row[a] * delta[b] - row[b] * delta[a]) / determinant,
              dot(delta, normal) / normal_scale};
    }
  };
}  // namespace

extern "C" curf_status curf_tile_offset_compute(const curf_image_grid* canvas,
                                                const curf_image_grid* tile,
                                                curf_tile_offset* output,
                                                double tolerance,
                                                curf_error* error) {
  return curf::detail::guard_call("curf_tile_offset_compute", error, [=] {
    if (!output || !std::isfinite(tolerance) || tolerance < 0 || tolerance >= .5)
      throw std::invalid_argument(
          "Placement requires output and a finite pixel tolerance in [0,.5)");
    curf_error diagnostic = CURF_ERROR_INIT;
    for (const auto* grid : {canvas, tile}) {
      const auto status = curf_image_grid_validate(grid, &diagnostic);
      if (status != CURF_SUCCESS) throw curf::Error(status, diagnostic);
    }
    if (!same_frame(canvas->frame, tile->frame))
      throw std::invalid_argument("Placement requires identical active frame metadata");
    const Basis basis(*canvas);
    V delta{};
    for (int i = 0; i < 3; ++i)
      delta[i] = static_cast<long double>(tile->origin_m[i]) - canvas->origin_m[i];
    const auto location = basis.coordinates(delta);
    const auto row = std::round(location[0]), column = std::round(location[1]);
    if (!std::isfinite(row) || !std::isfinite(column) || row < 0 || column < 0 ||
        row > static_cast<long double>(canvas->rows - tile->rows) ||
        column > static_cast<long double>(canvas->columns - tile->columns))
      throw std::invalid_argument("Tile does not fit inside the parent image");
    const auto aligned =
        [&](V value, long double expected_row, long double expected_column, long double extent) {
          const auto coordinate = basis.coordinates(value);
          return std::abs(coordinate[0] - expected_row) * extent <= tolerance &&
                 std::abs(coordinate[1] - expected_column) * extent <= tolerance &&
                 std::abs(coordinate[2]) * extent <= tolerance;
        };
    const V r{tile->row_step_m[0], tile->row_step_m[1], tile->row_step_m[2]};
    const V c{tile->column_step_m[0], tile->column_step_m[1], tile->column_step_m[2]};
    if (!aligned(delta, row, column, 1) ||
        !aligned(r, 1, 0, std::max<std::int64_t>(1, tile->rows - 1)) ||
        !aligned(c, 0, 1, std::max<std::int64_t>(1, tile->columns - 1)))
      throw std::invalid_argument("Tile origin or accumulated step drift exceeds pixel tolerance");
    // Check combined corner drift too: individually admitted row/column errors may add.
    for (int ri = 0; ri < 2; ++ri) {
      for (int ci = 0; ci < 2; ++ci) {
        const auto rows = ri * (tile->rows - 1), columns = ci * (tile->columns - 1);
        V corner{};
        for (int i = 0; i < 3; ++i) corner[i] = delta[i] + rows * r[i] + columns * c[i];
        if (!aligned(corner, row + rows, column + columns, 1))
          throw std::invalid_argument("Tile corner alignment exceeds pixel tolerance");
      }
    }
    *output = {static_cast<std::int64_t>(row), static_cast<std::int64_t>(column)};
  });
}
