// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Validated pure polar auxiliary geometry and explicit host derivation.
 */
#ifndef CURF_INCLUDE_CURF_COORDINATES_POLAR_HPP_
#define CURF_INCLUDE_CURF_COORDINATES_POLAR_HPP_

#include <array>
#include <cmath>
#include <cstdint>

#include "curf/abi.hpp"
#include "curf/coordinates/image_grid.hpp"
#include "curf/coordinates/polar.h"
#include "curf/error.hpp"

namespace curf::coordinates {
  /** @brief Own explicit range-bearing geometry; it does not imply physical pulse conjugacy. */
  class PolarAuxiliaryGrid {
   public:
    /**
     * @brief Copy/validate a constant-slant-range lattice with explicit bearing sampling.
     * @param frame Cartesian metadata shared by apex and directions.
     * @param apex Aperture phase centre, in Cartesian metres.
     * @param look Unit direction toward the centre of the requested product.
     * @param cross Unit in-plane direction orthogonal to look; determines bearing handedness.
     * @param range_center Positive slant range at the centre row, in metres.
     * @param range_step Positive radial row increment in metres; every radius must stay positive.
     * @param bearing_step Positive column increment in radians, selected for the intended sampling.
     * @param rows Positive row count.
     * @param columns At least two bearing columns.
     * @throws Error On invalid geometry; std::runtime_error on contract mismatch.
     */
    PolarAuxiliaryGrid(const CoordinateFrame& frame,
                       std::array<double, 3> apex,
                       std::array<double, 3> look,
                       std::array<double, 3> cross,
                       double range_center,
                       double range_step,
                       double bearing_step,
                       std::int64_t rows,
                       std::int64_t columns)
        : grid_{} {
      check_contract();
      grid_.frame = frame.c_record();
      for (int axis = 0; axis < 3; ++axis) {
        grid_.apex_m[axis] = apex[axis];
        grid_.look_direction[axis] = look[axis];
        grid_.cross_direction[axis] = cross[axis];
      }
      grid_.range_center_m = range_center;
      grid_.range_step_m = range_step;
      grid_.bearing_step_rad = bearing_step;
      grid_.rows = rows;
      grid_.columns = columns;
      validate();
    }

    /// @brief Copy a C record after checking the complete finite geometry.
    explicit PolarAuxiliaryGrid(const curf_polar_auxiliary_grid& record) : grid_{} {
      check_contract();
      curf_error error = CURF_ERROR_INIT;
      const auto status = curf_polar_auxiliary_grid_validate(&record, &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
      grid_.frame = CoordinateFrame(record.frame).c_record();
      for (int axis = 0; axis < 3; ++axis) {
        grid_.apex_m[axis] = record.apex_m[axis];
        grid_.look_direction[axis] = record.look_direction[axis];
        grid_.cross_direction[axis] = record.cross_direction[axis];
      }
      grid_.range_center_m = record.range_center_m;
      grid_.range_step_m = record.range_step_m;
      grid_.bearing_step_rad = record.bearing_step_rad;
      grid_.rows = record.rows;
      grid_.columns = record.columns;
    }

    /// @brief Return positive radial row count.
    std::int64_t rows() const noexcept { return grid_.rows; }

    /// @brief Return the bearing column count.
    std::int64_t columns() const noexcept { return grid_.columns; }

    /// @brief Return an independently owned copy of Cartesian metadata.
    CoordinateFrame frame() const { return CoordinateFrame(grid_.frame); }

    /// @brief Borrow complete numerical geometry for this value's lifetime.
    const curf_polar_auxiliary_grid& c_record() const noexcept { return grid_; }

    /** @brief Evaluate a valid lattice point in double Cartesian metres; throws Error on bounds. */
    std::array<double, 3> position(std::int64_t row, std::int64_t column) const {
      if (row < 0 || column < 0 || row >= rows() || column >= columns())
        curf::detail::argument_error("PolarAuxiliaryGrid::position", "Polar index out of bounds");
      const double radius =
          grid_.range_center_m + static_cast<double>(row - rows() / 2) * grid_.range_step_m;
      const double angle = static_cast<double>(column - columns() / 2) * grid_.bearing_step_rad;
      const double cosine = std::cos(angle), sine = std::sin(angle);
      std::array<double, 3> point{};
      for (int axis = 0; axis < 3; ++axis)
        point[axis] = grid_.apex_m[axis] + radius * (cosine * grid_.look_direction[axis] +
                                                     sine * grid_.cross_direction[axis]);
      return point;
    }

   private:
    /// @brief Forward all admission rules through the shared C implementation.
    void validate() const {
      curf_error error = CURF_ERROR_INIT;
      const auto status = curf_polar_auxiliary_grid_validate(&grid_, &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
    }

    curf_polar_auxiliary_grid grid_;
  };

  /**
   * @brief Derive source-compatible polar geometry from explicit trajectory/reference values.
   * @details Preserves inherited spacing; callers independently qualify phase sampling/order.
   * No file/config access, implicit midpoint selection or auxiliary-size policy is introduced.
   * @see curf_derive_pga_auxiliary_grid for the numerical formula and preconditions.
   */
  inline PolarAuxiliaryGrid derive_pga_auxiliary_grid(std::array<double, 3> first_position,
                                                      std::array<double, 3> last_position,
                                                      std::array<double, 3> phase_center,
                                                      std::array<double, 3> reference_mid,
                                                      const ImageGrid& product_grid,
                                                      double phase_reference_frequency_hz,
                                                      double range_step_m,
                                                      std::int64_t rows,
                                                      std::int64_t columns) {
    check_contract();
    curf_polar_auxiliary_grid result{};
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_derive_pga_auxiliary_grid(first_position.data(),
                                                       last_position.data(),
                                                       phase_center.data(),
                                                       reference_mid.data(),
                                                       &product_grid.c_record(),
                                                       &result,
                                                       phase_reference_frequency_hz,
                                                       range_step_m,
                                                       rows,
                                                       columns,
                                                       &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    return PolarAuxiliaryGrid(result);
  }
}  // namespace curf::coordinates
#endif  // CURF_INCLUDE_CURF_COORDINATES_POLAR_HPP_
