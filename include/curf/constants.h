// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Physical constants in SI units, without runtime or third-party dependencies.
 */

#ifndef CURF_INCLUDE_CURF_CONSTANTS_H_
#define CURF_INCLUDE_CURF_CONSTANTS_H_

/**
 * @brief Exact vacuum speed of light, in metres per second, as a double constant expression.
 * @details The SI fixes this value at exactly 299792458 m/s, exactly representable in binary64.
 * Conversion to float loses precision. This constant does not model atmospheric propagation.
 * @see https://www.bipm.org/en/si-base-units/metre
 */
#define CURF_SPEED_OF_LIGHT_M_PER_S (299792458.0)

#endif  // CURF_INCLUDE_CURF_CONSTANTS_H_
