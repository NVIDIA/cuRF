// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief C++ ownership of sizing-query shape metadata.
 */

#ifndef CURF_INCLUDE_CURF_REQUIREMENTS_HPP_
#define CURF_INCLUDE_CURF_REQUIREMENTS_HPP_

#include <cstdint>
#include <optional>
#include <vector>

#include "curf/requirements.h"

namespace curf {

  /**
   * @brief Own the shape returned by an operation's allocation query.
   *
   * Owns host shape metadata only; no payload, plan or scratch ownership.
   */
  struct TensorRequirements {
    DLDataType dtype;                 ///< Required scalar encoding.
    std::vector<std::int64_t> shape;  ///< Owned extents, independent of the query input.
    std::uint64_t minimum_alignment;  ///< Required byte alignment.
    std::uint64_t storage_bytes;      ///< Compact payload allocation size in bytes.
  };

  /** @brief Own primary shape metadata and optional required numerical-status storage metadata. */
  struct ProcessingRequirements {
    TensorRequirements output;  ///< Caller-owned primary output allocation requirements.
    std::optional<TensorRequirements>
        validation_status;  ///< Present when the operation requires it.
  };

}  // namespace curf

#endif  // CURF_INCLUDE_CURF_REQUIREMENTS_HPP_
