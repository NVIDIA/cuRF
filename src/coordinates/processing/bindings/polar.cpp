// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/coordinates/polar.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/metadata_regions.hpp"
#include "curf/error.hpp"

namespace {
  using Vec3 = std::array<double, 3>;

  /// @brief Preserve the original host geometry's three-component dot expression.
  double dot(Vec3 a, Vec3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

  /// @brief Copy finite caller positions before deriving or publishing any geometry.
  Vec3 position(const double* values) {
    if (!values) throw std::invalid_argument("Polar derivation position is null");
    Vec3 result{values[0], values[1], values[2]};
    for (const auto value : result)
      if (!std::isfinite(value))
        throw std::invalid_argument("Polar derivation positions must be finite");
    return result;
  }

  /// @brief Subtract compatible Cartesian positions or in-plane directions.
  Vec3 subtract(Vec3 a, Vec3 b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }

  /// @brief Scale a finite Cartesian vector using the source expression order.
  Vec3 scale(Vec3 value, double factor) {
    return {value[0] * factor, value[1] * factor, value[2] * factor};
  }

  /// @brief Retain source square-root/norm arithmetic, rejecting overflow/degeneracy explicitly.
  double positive_norm(Vec3 value) {
    const auto norm = std::sqrt(dot(value, value));
    if (!(norm > 0) || !std::isfinite(norm))
      throw std::invalid_argument("Polar derivation has a degenerate/nonfinite direction");
    return norm;
  }
}  // namespace

extern "C" curf_status curf_polar_auxiliary_grid_validate(const curf_polar_auxiliary_grid* grid,
                                                          curf_error* error) {
  return curf::detail::guard_call("curf_polar_auxiliary_grid_validate", error, [=] {
    if (!grid) throw std::invalid_argument("Polar grid is null");
    curf_error diagnostic = CURF_ERROR_INIT;
    const auto status = curf_coordinate_frame_validate(&grid->frame, &diagnostic);
    if (status != CURF_SUCCESS) throw curf::Error(status, diagnostic);
    if (grid->rows < 1 || grid->columns < 2 ||
        grid->rows > std::numeric_limits<std::int64_t>::max() / grid->columns / 3 ||
        !(grid->range_center_m > 0) || !std::isfinite(grid->range_center_m) ||
        !(grid->range_step_m > 0) || !std::isfinite(grid->range_step_m) ||
        !(grid->bearing_step_rad > 0) || !std::isfinite(grid->bearing_step_rad))
      throw std::invalid_argument("Polar extents, radius or sampling is invalid");
    const auto apex = position(grid->apex_m), look = position(grid->look_direction),
               cross = position(grid->cross_direction);
    constexpr double tolerance = 64 * std::numeric_limits<double>::epsilon();
    if (std::abs(std::hypot(look[0], look[1], look[2]) - 1) > tolerance ||
        std::abs(std::hypot(cross[0], cross[1], cross[2]) - 1) > tolerance ||
        std::abs(dot(look, cross)) > tolerance)
      throw std::invalid_argument("Polar directions must be unit and orthogonal");
    const double first =
        grid->range_center_m - static_cast<double>(grid->rows / 2) * grid->range_step_m;
    const double last = grid->range_center_m +
                        static_cast<double>(grid->rows - 1 - grid->rows / 2) * grid->range_step_m;
    if (!(first > 0) || !std::isfinite(last) ||
        !std::isfinite(static_cast<double>(grid->columns / 2) * grid->bearing_step_rad))
      throw std::invalid_argument("Polar support has nonpositive radius or nonfinite extent");
    for (int axis = 0; axis < 3; ++axis)
      if (!std::isfinite(std::abs(apex[axis]) +
                         last * (std::abs(look[axis]) + std::abs(cross[axis]))))
        throw std::invalid_argument("Polar Cartesian support exceeds finite coordinate range");
  });
}

extern "C" curf_status curf_derive_pga_auxiliary_grid(const double first[3],
                                                      const double last[3],
                                                      const double center[3],
                                                      const double reference[3],
                                                      const curf_image_grid* product,
                                                      curf_polar_auxiliary_grid* output,
                                                      double frequency,
                                                      double range_step,
                                                      std::int64_t rows,
                                                      std::int64_t columns,
                                                      curf_error* error) {
  return curf::detail::guard_call("curf_derive_pga_auxiliary_grid", error, [=] {
    if (!output || !std::isfinite(frequency) || !(frequency > 0))
      throw std::invalid_argument("Polar derivation output/frequency is invalid");
    curf_error diagnostic = CURF_ERROR_INIT;
    const auto valid = curf_image_grid_validate(product, &diagnostic);
    if (valid != CURF_SUCCESS) throw curf::Error(valid, diagnostic);
    const auto start = position(first), finish = position(last), apex = position(center),
               ref = position(reference);
    const auto record = curf::detail::metadata_region_for(std::span(output, 1));
    for (const auto borrowed : {curf::detail::metadata_region_for(std::span(product, 1)),
                                curf::detail::metadata_region_for(std::span(first, 3)),
                                curf::detail::metadata_region_for(std::span(last, 3)),
                                curf::detail::metadata_region_for(std::span(center, 3)),
                                curf::detail::metadata_region_for(std::span(reference, 3))})
      curf::detail::require_disjoint_metadata(record, borrowed);
    const auto track = subtract(finish, start), to_ref = subtract(ref, apex);
    const auto ref_range = positive_norm(to_ref);
    const auto ref_look = scale(to_ref, 1 / ref_range);
    const auto projected_track = subtract(track, scale(ref_look, dot(track, ref_look)));
    const auto aperture = positive_norm(projected_track);
    const auto along_track = scale(projected_track, 1 / aperture);
    Vec3 product_center{};
    for (int axis = 0; axis < 3; ++axis)
      product_center[axis] =
          product->origin_m[axis] +
          static_cast<double>(product->rows / 2) * product->row_step_m[axis] +
          static_cast<double>(product->columns / 2) * product->column_step_m[axis];
    const auto to_product = subtract(product_center, apex);
    const auto product_range = positive_norm(to_product);
    const auto look = scale(to_product, 1 / product_range);
    const auto cross_vector = subtract(along_track, scale(look, dot(along_track, look)));
    const auto cross = scale(cross_vector, 1 / positive_norm(cross_vector));
    const auto resolution = (299792458.0 / frequency) * ref_range / (2 * aperture);
    curf_polar_auxiliary_grid staged{};
    staged.frame = product->frame;
    for (int axis = 0; axis < 3; ++axis) {
      staged.apex_m[axis] = apex[axis];
      staged.look_direction[axis] = look[axis];
      staged.cross_direction[axis] = cross[axis];
    }
    staged.range_center_m = product_range;
    staged.range_step_m = range_step;
    staged.bearing_step_rad = resolution / product_range;
    staged.rows = rows;
    staged.columns = columns;
    const auto status = curf_polar_auxiliary_grid_validate(&staged, &diagnostic);
    if (status != CURF_SUCCESS) throw curf::Error(status, diagnostic);
    *output = staged;
  });
}
