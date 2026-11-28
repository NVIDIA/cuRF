// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Validated owning C++ regular grids and host lattice evaluation.
 */

#ifndef CURF_INCLUDE_CURF_COORDINATES_GRID_HPP_
#define CURF_INCLUDE_CURF_COORDINATES_GRID_HPP_

#include <array>
#include <cstdint>
#include <stdexcept>

#include "curf/abi.hpp"
#include "curf/coordinates/frame.hpp"
#include "curf/coordinates/grid.h"
#include "curf/error.hpp"

namespace curf::coordinates {

  /// @brief Own a validated regular grid and its frame metadata; all lengths are metres.
  class ImageGrid {
   public:
    /**
     * @brief Copy and validate a lattice with positive extents and independent step vectors.
     * @param frame Metadata shared by origin and both step vectors.
     * @param origin Cartesian position of row zero, column zero, in metres.
     * @param row_step Cartesian displacement for one row, in metres.
     * @param column_step Cartesian displacement for one column, in metres.
     * @param rows Positive row count.
     * @param columns Positive column count.
     * @throws Error On invalid geometry; std::runtime_error on C contract mismatch.
     */
    ImageGrid(const CoordinateFrame& frame,
              std::array<double, 3> origin,
              std::array<double, 3> row_step,
              std::array<double, 3> column_step,
              std::int64_t rows,
              std::int64_t columns)
        : grid_{} {
      check_contract();
      grid_.frame = frame.c_record();
      for (int i = 0; i < 3; ++i) {
        grid_.origin_m[i] = origin[i];
        grid_.row_step_m[i] = row_step[i];
        grid_.column_step_m[i] = column_step[i];
      }
      grid_.rows = rows;
      grid_.columns = columns;
      curf_error error = CURF_ERROR_INIT;
      const auto status = curf_image_grid_validate(&grid_, &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
    }

    /// @brief Validate and copy a C grid record, throwing Error for invalid fields.
    explicit ImageGrid(const curf_image_grid& grid) : grid_{} {
      check_contract();
      curf_error error = CURF_ERROR_INIT;
      const auto status = curf_image_grid_validate(&grid, &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
      grid_.frame = CoordinateFrame(grid.frame).c_record();
      for (int axis = 0; axis < 3; ++axis) {
        grid_.origin_m[axis] = grid.origin_m[axis];
        grid_.row_step_m[axis] = grid.row_step_m[axis];
        grid_.column_step_m[axis] = grid.column_step_m[axis];
      }
      grid_.rows = grid.rows;
      grid_.columns = grid.columns;
    }

    /// @brief Copy the Cartesian grid origin in metres.
    std::array<double, 3> origin_m() const noexcept {
      return {grid_.origin_m[0], grid_.origin_m[1], grid_.origin_m[2]};
    }

    /// @brief Copy the Cartesian displacement per row in metres.
    std::array<double, 3> row_step_m() const noexcept {
      return {grid_.row_step_m[0], grid_.row_step_m[1], grid_.row_step_m[2]};
    }

    /// @brief Copy the Cartesian displacement per column in metres.
    std::array<double, 3> column_step_m() const noexcept {
      return {grid_.column_step_m[0], grid_.column_step_m[1], grid_.column_step_m[2]};
    }

    /// @brief Return the row count.
    std::int64_t rows() const noexcept { return grid_.rows; }

    /// @brief Return the column count.
    std::int64_t columns() const noexcept { return grid_.columns; }

    /// @brief Return an independently owned copy of the frame metadata.
    CoordinateFrame frame() const { return CoordinateFrame(grid_.frame); }

    /**
     * @brief Evaluate origin + row*row_step + column*column_step in Cartesian metres.
     * @throws Error If either index is outside the grid.
     */
    std::array<double, 3> position(std::int64_t row, std::int64_t column) const {
      if (row < 0 || column < 0 || row >= rows() || column >= columns())
        curf::detail::argument_error("ImageGrid::position", "Image grid index out of bounds");
      std::array<double, 3> point{};
      for (int i = 0; i < 3; ++i)
        point[i] = grid_.origin_m[i] + static_cast<double>(row) * grid_.row_step_m[i] +
                   static_cast<double>(column) * grid_.column_step_m[i];
      return point;
    }

    /// @brief Borrow the C grid record for this value's lifetime.
    const curf_image_grid& c_record() const noexcept { return grid_; }

   private:
    curf_image_grid grid_;
  };
}  // namespace curf::coordinates
#endif  // CURF_INCLUDE_CURF_COORDINATES_GRID_HPP_
