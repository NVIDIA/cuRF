// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The grid size of a one-dimensional kernel launch.
 */
#pragma once

#include <cstdint>

namespace curf::internal {
  // ceil(items / per_block) clamped to [min_blocks, max_blocks]. Requires items >= 0,
  // per_block > 0 and min_blocks <= max_blocks. A kernel whose result depends on the grid size
  // (for example through per-block partial sums) keeps its own clamp, so each caller passes the
  // bounds it uses.
  constexpr std::int64_t block_count(std::int64_t items,
                                     std::int64_t per_block,
                                     std::int64_t min_blocks = 0,
                                     std::int64_t max_blocks = INT32_MAX) noexcept {
    const std::int64_t blocks = items / per_block + (items % per_block != 0 ? 1 : 0);
    if (blocks < min_blocks) return min_blocks;
    if (blocks > max_blocks) return max_blocks;
    return blocks;
  }
}  // namespace curf::internal
