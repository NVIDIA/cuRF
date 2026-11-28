// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The single definition of the physical constants used by every model.
 */
#pragma once

#include <curf/constants.h>

namespace curf {
  /** Speed of light in vacuum, m/s (exact SI value). */
  inline constexpr double kSpeedOfLight = CURF_SPEED_OF_LIGHT_M_PER_S;

  /** Boltzmann constant, J/K (exact SI value). */
  inline constexpr double kBoltzmann = 1.380649e-23;

  /**
   * Standard acceleration of gravity, m/s^2 (exact, CGPM 1901). The one g of every model: the
   * ocean's deep-water dispersion omega^2 = g k, seakeeping and sea clutter must agree on it.
   */
  inline constexpr double kStandardGravity = 9.80665;

  /** Binary64 pi. */
  inline constexpr double kPi = 3.141592653589793238462643383279502884;
}  // namespace curf
