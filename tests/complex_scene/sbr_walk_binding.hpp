// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Runs the evaluation's warp walk of kept phase cells (sbr/walk.cuh) on the GPU for the
// check kept_cells_by_depth, the way the count and select kernels drive it.

#pragma once

#include <cstdint>
#include <curf/core/status.hpp>
#include <vector>

#include "sbr/sequence_math.hpp"

namespace complex_scene_test {

  namespace sbr_math = curf::complex_scene::sbr_math;

  // One entry, taken by one thread: level -1 for an entry the count kernel does not admit
  // (no cells), else its level, exit triangle and clip half-spaces, the triangle not wholly
  // outside one half-space by the margin.
  struct WalkEntry {
    sbr_math::V3 exit_m[3];
    sbr_math::HalfSpace half_spaces[sbr_math::kMaxHalfSpaces<curf::complex_scene::kMaxBounces>];
    int half_space_count = 0;
    int level = -1;
  };

  // With the walk instantiated for max_order (2, 3 or kMaxBounces; half_space_count at most
  // kMaxHalfSpaces<max_order>) and 128 threads per block, as count_kernel: counts[i] the
  // kept cells of entries[i] (1 at level 0). Then, as select_kernel, the cells of positions
  // [first, first + window) for first = 0, window, ..., each entry listing those of its
  // cells in the window: cell_entries and cell_indices per position of all the cells.
  curf::Status walk_on_device(const std::vector<WalkEntry>& entries,
                              int max_order,
                              double margin_m,
                              std::uint64_t window,
                              std::vector<std::uint64_t>& counts,
                              std::vector<std::uint32_t>& cell_entries,
                              std::vector<std::uint32_t>& cell_indices);

}  // namespace complex_scene_test
