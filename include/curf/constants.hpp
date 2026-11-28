// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Header-only C++ physical constants in SI units.
 */

#ifndef CURF_INCLUDE_CURF_CONSTANTS_HPP_
#define CURF_INCLUDE_CURF_CONSTANTS_HPP_

#include "curf/constants.h"

namespace curf::constants {

  /**
   * @brief Exact vacuum speed of light in metres per second, represented exactly as double.
   * @details Shares the C constant's value and units. No runtime compatibility check is needed:
   * this is a compile-time value with no library-owned storage. A caller choosing float arithmetic
   * must convert explicitly; long double can also represent the same exact value.
   */
  inline constexpr double speed_of_light_m_per_s = CURF_SPEED_OF_LIGHT_M_PER_S;

}  // namespace curf::constants

#endif  // CURF_INCLUDE_CURF_CONSTANTS_HPP_
