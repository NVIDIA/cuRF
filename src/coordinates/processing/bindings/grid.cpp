// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/coordinates/grid.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>

#include "common/processing/diagnostics.hpp"

/// @brief Validate finite extents/corners and reject numerically degenerate step vectors.
extern "C" curf_status curf_image_grid_validate(const curf_image_grid* grid, curf_error* error) {
  constexpr auto operation = "curf_image_grid_validate";
  std::string_view reason;
  if (!grid) {
    reason = "Image grid is null";
  } else if (curf_coordinate_frame_validate(&grid->frame, error) != CURF_SUCCESS) {
    if (error) curf::detail::copy_error_text(error->operation, operation);
    return CURF_ERROR_INVALID_ARGUMENT;
  } else if (grid->rows <= 0 || grid->columns <= 0 ||
             grid->rows > std::numeric_limits<std::int64_t>::max() / grid->columns) {
    reason = "Image grid extents must be positive with representable pixel count";
  } else {
    double row_scale = 0, column_scale = 0;
    for (int i = 0; i < 3; ++i) {
      if (!std::isfinite(grid->origin_m[i]) || !std::isfinite(grid->row_step_m[i]) ||
          !std::isfinite(grid->column_step_m[i]))
        reason = "Image grid components must be finite";
      row_scale = std::max(row_scale, std::abs(grid->row_step_m[i]));
      column_scale = std::max(column_scale, std::abs(grid->column_step_m[i]));
    }
    if (reason.empty()) {
      if (row_scale == 0 || column_scale == 0) {
        reason = "Image grid steps must be nonzero";
      } else {
        // Power-of-two scaling preserves significands while avoiding extreme cross-product
        // magnitudes.
        double row[3], column[3], cross[3];
        for (int i = 0; i < 3; ++i) {
          row[i] = std::scalbn(grid->row_step_m[i], -std::ilogb(row_scale));
          column[i] = std::scalbn(grid->column_step_m[i], -std::ilogb(column_scale));
        }

        // Compensate each difference of products before measuring the angle between steps.
        for (int i = 0; i < 3; ++i) {
          const int j = (i + 1) % 3, k = (i + 2) % 3;
          const double product = row[k] * column[j];
          cross[i] = std::fma(row[j], column[k], -product) + std::fma(-row[k], column[j], product);
        }
        const double sine =
            std::hypot(cross[0], cross[1], cross[2]) /
            (std::hypot(row[0], row[1], row[2]) * std::hypot(column[0], column[1], column[2]));
        if (!(sine > 8 * std::numeric_limits<double>::epsilon()))
          reason = "Image grid steps are numerically collinear";
        for (int i = 0; i < 3; ++i)
          for (int r = 0; r < 2; ++r)
            for (int c = 0; c < 2; ++c)
              if (!std::isfinite(grid->origin_m[i] +
                                 static_cast<double>(r * (grid->rows - 1)) * grid->row_step_m[i] +
                                 static_cast<double>(c * (grid->columns - 1)) *
                                     grid->column_step_m[i]))
                reason = "Image grid corners exceed finite coordinate range";
      }
    }
  }
  if (!reason.empty()) {
    curf::detail::write_error(error, CURF_ERROR_DOMAIN_NONE, 0, operation, reason);
    return CURF_ERROR_INVALID_ARGUMENT;
  }
  curf::detail::clear_error(error);
  return CURF_SUCCESS;
}
