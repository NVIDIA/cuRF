// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief C++ epoch alias and checked structural validation.
 */

#ifndef CURF_INCLUDE_CURF_COORDINATES_EPOCH_HPP_
#define CURF_INCLUDE_CURF_COORDINATES_EPOCH_HPP_

#include "curf/abi.hpp"
#include "curf/coordinates/epoch.h"
#include "curf/error.h"
#include "curf/error.hpp"

namespace curf::coordinates {

  /**
   * @brief Alias the C metadata record without adding implicit validation.
   *
   * The same raw metadata record as C; this alias adds no validation or conversion.
   */
  using FrameEpoch = ::curf_frame_epoch;

  /**
   * @brief Validate metadata through the C boundary after checking the contract.
   *
   * Checks structure, not historical leap seconds or equivalence between reference instants.
   * Checks the C contract before forwarding; throws Error on invalid fields without mutation.
   *
   * @throws Error If fields are invalid; std::runtime_error on contract mismatch.
   */
  inline void validate_epoch(const FrameEpoch& epoch) {
    check_contract();
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_frame_epoch_validate(&epoch, &error);
    if (status != CURF_SUCCESS) {
      throw Error(status, error);
    }
  }

}  // namespace curf::coordinates

#endif  // CURF_INCLUDE_CURF_COORDINATES_EPOCH_HPP_
