// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

#include "curf/coordinates/virtual_array.h"

namespace curf::detail::position_groups {
  constexpr double kCoincidenceTolerance = 1e-9;

  inline bool coincident(curf_array_position a, curf_array_position b) {
    return std::abs(a.x - b.x) <= kCoincidenceTolerance &&
           std::abs(a.y - b.y) <= kCoincidenceTolerance &&
           std::abs(a.z - b.z) <= kCoincidenceTolerance;
  }

  using Cell = std::array<std::int64_t, 3>;
  constexpr auto no_member = std::numeric_limits<std::size_t>::max();
  constexpr double kCellSize = 2.0 * kCoincidenceTolerance;

  struct CellHash {
    std::size_t operator()(const Cell& cell) const noexcept {
      std::size_t result = 0;
      for (const auto axis : cell)
        result ^=
            std::hash<std::int64_t>{}(axis) + 0x9e3779b97f4a7c15ULL + (result << 6) + (result >> 2);
      return result;
    }
  };

  inline bool quantize(curf_array_position p, Cell& cell) {
    const std::array scaled{p.x / kCellSize, p.y / kCellSize, p.z / kCellSize};
    for (std::size_t dim = 0; dim < scaled.size(); ++dim) {
      // Bound the quotient before converting it and leave room for all neighbor cells.
      if (std::abs(scaled[dim]) > 4.5e15) return false;
      cell[dim] = static_cast<std::int64_t>(std::floor(scaled[dim]));
    }
    return true;
  }

  struct RepresentativeGrid {
    std::unordered_map<Cell, std::size_t, CellHash> heads;
    std::vector<std::size_t> next;
    bool exact_scan = false;

    std::size_t find_or_insert(curf_array_position p,
                               std::vector<curf_array_position>& representatives) {
      Cell cell{};
      exact_scan = exact_scan || !quantize(p, cell);
      const std::size_t size = representatives.size();
      std::size_t match = size;
      if (exact_scan) {
        const auto first = std::find_if(representatives.begin(),
                                        representatives.end(),
                                        [p](auto q) { return coincident(p, q); });
        match = static_cast<std::size_t>(first - representatives.begin());
      } else {
        for (int dx = -1; dx <= 1; ++dx)
          for (int dy = -1; dy <= 1; ++dy)
            for (int dz = -1; dz <= 1; ++dz) {
              const auto bucket = heads.find({cell[0] + dx, cell[1] + dy, cell[2] + dz});
              if (bucket == heads.end()) continue;
              for (auto rep = bucket->second; rep != no_member; rep = next[rep])
                if (rep < match && coincident(p, representatives[rep])) match = rep;
            }
      }
      if (match != size) return match;
      representatives.push_back(p);
      if (!exact_scan) {
        const auto [bucket, inserted] = heads.try_emplace(cell, size);
        next.push_back(inserted ? no_member : bucket->second);
        bucket->second = size;
      }
      return size;
    }
  };

}  // namespace curf::detail::position_groups
