// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The warp walk of an entry's kept phase cells, shared by the count and select kernels
 *        of the evaluation (evaluate.cu) and checked against a host walk by the tests.
 *
 * The kept phase cells of an entry above level 0 are walked by its whole warp, up to kSlots
 * entries of the warp at a time (walk_entries); an entry at level 0 has one cell, which its
 * own thread takes. An entry's kept cells are those at its level that are not wholly outside
 * one of its clip half-spaces by the cull margin (outside_one), in ascending index order; a
 * cell wholly outside one is skipped with its whole subtree.
 */
#pragma once

#include <cstddef>
#include <cstdint>

#include "sbr/sequence_math.hpp"

namespace curf::complex_scene::sbr_detail {

  // Phase cells whose children one step of walk_entries tests, four lanes each.
  inline constexpr int kNodesPerStep = 8;
  static_assert(4 * kNodesPerStep == 32, "each lane of a step tests one child");
  // A queued phase cell: its entry's slot from this bit up, its index below. A queued cell
  // lies above its entry's level, so below kMaximumPhaseLevel: its index has at most
  // 2 * (kMaximumPhaseLevel - 1) bits.
  inline constexpr int kNodeSlotShift = 24;
  inline constexpr std::uint32_t kNodeIndexMask = (std::uint32_t{1} << kNodeSlotShift) - 1u;
  static_assert(kNodeSlotShift >= 2 * (sbr_math::kMaximumPhaseLevel - 1),
                "a queued cell's index fits below the slot bits");
  static_assert(sbr_math::kMaximumPhaseLevel <= 32, "the lanes index the depths (queued)");

  // The entries of one warp whose cells its lanes walk together: per slot an entry's exit
  // triangle, clip half-spaces, level, window and cells walked so far; per depth the kept
  // phase cells of all of them still to expand, in order.
  template <int MaxOrder, unsigned ThreadsPerBlock>
  struct WalkStage {
    static constexpr int kWarps = int(ThreadsPerBlock / 32);
    // Up to 8 entries per warp, as many as fit the slot data of the block's warps in 20 KiB.
    // With the depths' queues (4.1 KiB at 4 warps) the whole stage at 128 threads per block
    // is 15.1 KiB at MaxOrder 2 (8 slots), 22.6 KiB at 3 (8 slots) and 18.1 KiB at 8 (2 slots).
    static constexpr int kSlotBytes =
        int(3 * sizeof(sbr_math::V3) +
            sizeof(sbr_math::HalfSpace) * sbr_math::kMaxHalfSpaces<MaxOrder> +
            4 * sizeof(std::uint32_t) + 3 * sizeof(std::uint64_t));
    static constexpr int kFitSlots = 20480 / (kWarps * kSlotBytes);
    static constexpr int kSlots = kFitSlots < 1 ? 1 : kFitSlots > 8 ? 8 : kFitSlots;
    // The children of kNodesPerStep cells.
    static constexpr int kDepthNodes = 4 * kNodesPerStep;
    static_assert(kSlots <= kDepthNodes, "the staged entries' roots fit depth 0");
    static_assert(kSlots - 1 <= int(~std::uint32_t{0} >> kNodeSlotShift),
                  "a queued cell's slot fits above its index");
    sbr_math::V3 exit_m[kWarps][kSlots][3];
    sbr_math::HalfSpace half_spaces[kWarps][kSlots][sbr_math::kMaxHalfSpaces<MaxOrder>];
    std::uint64_t entry_begin[kWarps][kSlots];
    std::uint64_t begin[kWarps][kSlots];
    std::uint64_t end[kWarps][kSlots];
    std::int32_t half_space_count[kWarps][kSlots];
    std::int32_t level[kWarps][kSlots];
    std::uint32_t entry[kWarps][kSlots];
    std::uint32_t walked[kWarps][kSlots];
    std::uint32_t nodes[kWarps][sbr_math::kMaximumPhaseLevel][kDepthNodes];
    std::int32_t queued[kWarps][sbr_math::kMaximumPhaseLevel];
  };

  // The lowest `slots` set bits of mask.
  __device__ inline unsigned lowest_bits(unsigned mask, int slots) {
    unsigned bits = 0;
    for (int slot = 0; slot < slots && mask != 0; ++slot, mask &= mask - 1)
      bits |= mask & (0u - mask);
    return bits;
  }

  // Stages the entries of `batch` (one per set lane, in lane order) for walk_entries: each
  // lane of the batch passes its entry's exit triangle, clip half-spaces, level, and the
  // window of positions [begin, end) of its cells from entry_begin on that it lists (none to
  // count only). The other lanes' arguments are not read. Every lane of the warp calls it.
  template <int MaxOrder, unsigned ThreadsPerBlock>
  __device__ void stage_entries(WalkStage<MaxOrder, ThreadsPerBlock>& stage,
                                unsigned batch,
                                const sbr_math::V3 (&exit_m)[3],
                                const sbr_math::HalfSpace* half_spaces,
                                int half_space_count,
                                int level,
                                std::uint32_t entry,
                                std::uint64_t entry_begin,
                                std::uint64_t begin,
                                std::uint64_t end) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned warp = threadIdx.x / 32;
    if ((batch >> lane) & 1u) {
      const int slot = __popc(batch & ((1u << lane) - 1u));
      for (int corner = 0; corner < 3; ++corner) stage.exit_m[warp][slot][corner] = exit_m[corner];
      for (int plane = 0; plane < half_space_count; ++plane)
        stage.half_spaces[warp][slot][plane] = half_spaces[plane];
      stage.half_space_count[warp][slot] = half_space_count;
      stage.level[warp][slot] = level;
      stage.entry[warp][slot] = entry;
      stage.entry_begin[warp][slot] = entry_begin;
      stage.begin[warp][slot] = begin;
      stage.end[warp][slot] = end;
      stage.walked[warp][slot] = 0;
      stage.nodes[warp][0][slot] = std::uint32_t(slot) << kNodeSlotShift;
    }
    if (int(lane) < sbr_math::kMaximumPhaseLevel)
      stage.queued[warp][lane] = lane == 0 ? __popc(batch) : 0;
    __syncwarp();
  }

  // Walks the kept cells of the staged entries (their roots kept: the count kernel admits no
  // exit triangle wholly outside one half-space) and counts each entry's in `walked`; a cell
  // whose position (entry_begin plus the cells before it) falls in its entry's window is
  // listed there. Per step the lanes test the children of kNodesPerStep queued phase cells,
  // one child each (outside_one): every cell left at the deepest depth that has any, then the
  // first ones of the depths above. The kept children at an entry's level are its cells; the
  // others are queued at the next depth, which the step has emptied. So each depth takes its
  // cells in order and receives children only once it has none left: it holds at most
  // kDepthNodes cells, each entry's in index order, and each entry's cells come in ascending
  // index order.
  template <int MaxOrder, unsigned ThreadsPerBlock>
  __device__ void walk_entries(WalkStage<MaxOrder, ThreadsPerBlock>& stage,
                               double margin_m,
                               std::uint64_t first_cell,
                               std::uint32_t* cell_entries,
                               std::uint32_t* cell_indices) {
    constexpr unsigned kAllLanes = 0xffffffffu;
    const unsigned lane = threadIdx.x % 32;
    const unsigned warp = threadIdx.x / 32;
    const std::uint32_t below = (1u << lane) - 1u;
    int deepest = 0;
    while (deepest >= 0) {
      // This lane's cell: the (lane / 4)-th taken, from the deepest depth up.
      const int taken = int(lane) / 4;
      int depth = -1, position = 0, before = 0;
      for (int at = deepest; at >= 0 && before < kNodesPerStep; --at) {
        const int left = stage.queued[warp][at];
        if (depth < 0 && taken < before + left) {
          depth = at;
          position = taken - before;
        }
        before += left;
      }
      const bool active = depth >= 0;
      const std::uint32_t node = active ? stage.nodes[warp][depth][position] : 0u;
      // The depths deeper than `lowest` are emptied; `lowest` keeps its cells after those
      // taken, moved to its front.
      const int lowest = int(__reduce_min_sync(kAllLanes, active ? unsigned(depth) : ~0u));
      const int lowest_taken = __popc(__ballot_sync(kAllLanes, active && depth == lowest)) / 4;
      const int left = stage.queued[warp][lowest] - lowest_taken;
      const std::uint32_t moved =
          int(lane) < left ? stage.nodes[warp][lowest][lowest_taken + int(lane)] : 0u;
      __syncwarp();
      if (int(lane) < left) stage.nodes[warp][lowest][lane] = moved;
      if (int(lane) > lowest && int(lane) <= deepest) stage.queued[warp][lane] = 0;
      if (lane == 0) stage.queued[warp][lowest] = left;
      __syncwarp();
      const int slot = int(node >> kNodeSlotShift);
      bool kept = false, cell = false;
      std::uint32_t child_index = 0;
      if (active) {
        const std::uint32_t index = node & kNodeIndexMask;
        sbr_math::V3 cell_m[3];
        sbr_math::phase_cell(stage.exit_m[warp][slot], depth, index, cell_m);
        sbr_math::split_phase_cell(lane % 4, cell_m);
        kept = !sbr_math::outside_one(cell_m,
                                      stage.half_spaces[warp][slot],
                                      stage.half_space_count[warp][slot],
                                      margin_m);
        child_index = (index << 2) | (lane % 4);
        cell = kept && depth + 1 == stage.level[warp][slot];
      }
      // The kept children of each depth's cells, in order, at the next depth.
      const bool queue = kept && !cell;
      const unsigned queues = __ballot_sync(kAllLanes, queue);
      const unsigned same_depth = __match_any_sync(kAllLanes, active ? depth : -1);
      if (queue)
        stage.nodes[warp][depth + 1][__popc(queues & same_depth & below)] =
            (std::uint32_t(slot) << kNodeSlotShift) | child_index;
      if (queue && ((queues & same_depth) >> lane) == 1u)
        stage.queued[warp][depth + 1] = __popc(queues & same_depth);
      // Each entry's cells of this step, in order, after those walked before.
      const unsigned cells = __ballot_sync(kAllLanes, cell);
      const unsigned same_slot = __match_any_sync(kAllLanes, active ? slot : -1);
      if (cell) {
        const std::uint64_t at = stage.entry_begin[warp][slot] + stage.walked[warp][slot] +
                                 std::uint64_t(__popc(cells & same_slot & below));
        if (at >= stage.begin[warp][slot] && at < stage.end[warp][slot]) {
          cell_entries[std::size_t(at - first_cell)] = stage.entry[warp][slot];
          cell_indices[std::size_t(at - first_cell)] = child_index;
        }
      }
      __syncwarp();
      if (cell && ((cells & same_slot) >> lane) == 1u)
        stage.walked[warp][slot] += std::uint32_t(__popc(cells & same_slot));
      deepest = queues != 0 ? int(__reduce_max_sync(kAllLanes, queue ? unsigned(depth + 1) : 0u))
                            : lowest;
      __syncwarp();
      while (deepest >= 0 && stage.queued[warp][deepest] == 0) --deepest;
    }
  }

}  // namespace curf::complex_scene::sbr_detail
