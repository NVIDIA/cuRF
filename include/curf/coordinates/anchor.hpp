// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief C++ geodetic anchor alias and checked structural validation.
 */

#ifndef CURF_INCLUDE_CURF_COORDINATES_ANCHOR_HPP_
#define CURF_INCLUDE_CURF_COORDINATES_ANCHOR_HPP_

#include "curf/abi.hpp"
#include "curf/coordinates/anchor.h"
#include "curf/error.h"
#include "curf/error.hpp"

namespace curf::coordinates {

  /**
   * @brief Alias the C metadata record without adding implicit validation.
   *
   * The same raw record as C; aggregate initialization adds no validation or conversion.
   */
  using GeodeticAnchor = ::curf_geodetic_anchor;

  /**
   * @brief Validate metadata through the C boundary after checking the contract.
   *
   * Checks fields, not datum identity, geographic equivalence or conversion domains.
   * Checks the C contract before forwarding; throws Error on invalid fields without mutation.
   *
   * @throws Error If fields are invalid; std::runtime_error on contract mismatch.
   */
  inline void validate_anchor(const GeodeticAnchor& anchor) {
    check_contract();
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_geodetic_anchor_validate(&anchor, &error);
    if (status != CURF_SUCCESS) {
      throw Error(status, error);
    }
  }

}  // namespace curf::coordinates

#endif  // CURF_INCLUDE_CURF_COORDINATES_ANCHOR_HPP_
