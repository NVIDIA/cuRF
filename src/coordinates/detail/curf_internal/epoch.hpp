// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Overflow-checked difference of two GPS epochs in integer nanoseconds.
 */
#pragma once

#include <cstdint>
#include <limits>

namespace curf::internal {
  // out = later_ns - earlier_ns; false, with `out` unchanged, when the difference does not fit
  // in std::int64_t. Subtracting the integers before any conversion to seconds keeps small
  // differences exact at a large absolute epoch.
  constexpr bool subtract_epoch_ns(std::int64_t later_ns,
                                   std::int64_t earlier_ns,
                                   std::int64_t& out) noexcept {
    if ((earlier_ns > 0 && later_ns < std::numeric_limits<std::int64_t>::min() + earlier_ns) ||
        (earlier_ns < 0 && later_ns > std::numeric_limits<std::int64_t>::max() + earlier_ns))
      return false;
    out = later_ns - earlier_ns;
    return true;
  }
}  // namespace curf::internal
