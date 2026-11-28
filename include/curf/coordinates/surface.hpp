// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Checked host conveniences for the WGS84 surface value.
 */
#ifndef CURF_INCLUDE_CURF_COORDINATES_SURFACE_HPP_
#define CURF_INCLUDE_CURF_COORDINATES_SURFACE_HPP_
#include <array>
#include <cstdint>
#include <optional>

#include "curf/abi.hpp"
#include "curf/coordinates/surface.h"
#include "curf/error.hpp"

namespace curf::coordinates {
  /** @brief Plain surface value; no payload allocation or resource lifetime. */
  using Wgs84Surface = curf_wgs84_surface;

  /** @brief Derive a constant-height surface; overrides use ellipsoidal metres, never MSL height.
   */
  inline Wgs84Surface derive_wgs84_surface(std::array<double, 3> center,
                                           std::array<double, 3> column_direction,
                                           std::int64_t rows,
                                           std::int64_t columns,
                                           double row_spacing_m,
                                           double column_spacing_m,
                                           std::optional<double> height_m = std::nullopt) {
    check_contract();
    Wgs84Surface output{};
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_derive_wgs84_surface(center.data(),
                                                  column_direction.data(),
                                                  &output,
                                                  rows,
                                                  columns,
                                                  row_spacing_m,
                                                  column_spacing_m,
                                                  height_m ? &*height_m : nullptr,
                                                  &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    return output;
  }
}  // namespace curf::coordinates
#endif  // CURF_INCLUDE_CURF_COORDINATES_SURFACE_HPP_
