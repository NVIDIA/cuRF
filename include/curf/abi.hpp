// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Checked C++ forwarding guard for the exact development C contract.
 */

#ifndef CURF_INCLUDE_CURF_ABI_HPP_
#define CURF_INCLUDE_CURF_ABI_HPP_

#include <cstring>
#include <stdexcept>

#include "curf/abi.h"

namespace curf {

  /**
   * @brief Reject mismatched development headers before accessing C record layouts.
   *
   * Layout-dependent conveniences call this before entering C.
   *
   * @throws std::runtime_error If the library fingerprint differs from these headers.
   */
  inline void check_contract() {
    const char* actual = curf_contract_digest();
    if (actual == nullptr || std::strcmp(actual, CURF_CONTRACT_DIGEST) != 0) {
      throw std::runtime_error("cuRF C contract mismatch; rebuild against matching headers");
    }
  }

}  // namespace curf

#endif  // CURF_INCLUDE_CURF_ABI_HPP_
