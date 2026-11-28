// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef CURF_SIGNAL_DETECTION_SELECTION_CUH_
#define CURF_SIGNAL_DETECTION_SELECTION_CUH_

#include "checked_layout.cuh"

namespace curf::detail::detection {
  struct Grid {
    Shape batch, extents;
    std::int64_t items, cells;
  };

  inline Grid grid(const Shape& shape, std::uint32_t rank) {
    if (rank == 0 || rank > 62 || rank > shape.size())
      throw std::invalid_argument("Detection collection grid rank is invalid");
    Shape batch(shape.begin(), shape.end() - rank);
    Shape extents(shape.end() - rank, shape.end());
    const auto items = elements(batch);
    const auto cells = elements(extents);
    return {std::move(batch), std::move(extents), items, cells};
  }

  inline RuntimeIndex linear(void* data, std::int64_t count) {
    RuntimeIndex result;
    result.data = data;
    result.rank = 1;
    result.shape[0] = count;
    result.strides[0] = 1;
    return result;
  }

  struct Coordinates {
    RuntimeLayout coordinates, count, overflow, status;
    Shape rows;
    std::int64_t capacity;
  };

  inline Coordinates coordinates(const Grid& grid,
                                 const DLTensor* coords,
                                 const DLTensor* count,
                                 const DLTensor* overflow,
                                 const DLTensor* status) {
    const auto rank = grid.extents.size();
    auto storage = runtime_layout(coords, kDLInt, 64);
    if (storage.shape.size() != grid.batch.size() + 2 ||
        !std::equal(grid.batch.begin(), grid.batch.end(), storage.shape.begin()) ||
        storage.shape.back() != static_cast<std::int64_t>(rank))
      throw std::invalid_argument("Detection coordinates must have shape B+(capacity,grid_rank)");
    const auto capacity = storage.shape[storage.shape.size() - 2];
    Shape rows = grid.batch;
    rows.push_back(capacity);
    return {std::move(storage),
            role(count, kDLInt, 64, grid.batch),
            role(overflow, kDLUInt, 8, grid.batch),
            role(status, kDLUInt, 32, grid.batch),
            std::move(rows),
            capacity};
  }

  struct Neighborhood {
    int rank = 0;
    std::int64_t extents[62]{}, strides[62]{}, radii[62]{};
  };

  inline Neighborhood neighborhood(const Shape& shape,
                                   const std::int32_t* axes,
                                   const std::int64_t* radii,
                                   std::uint32_t count) {
    if (!axes || !radii || !count || count > 62 || count > shape.size())
      throw std::invalid_argument("Invalid peak axes or radii");
    std::vector<bool> used(shape.size());
    Shape strides(shape.size());
    make_compact_strides(shape, strides);
    Neighborhood result;
    bool active = false;
    for (std::uint32_t i = 0; i < count; ++i) {
      const int rank = static_cast<int>(shape.size());
      const int axis = axes[i] < 0 ? axes[i] + rank : axes[i];
      if (axis < 0 || static_cast<std::size_t>(axis) >= shape.size() || used[axis] || radii[i] < 0)
        throw std::invalid_argument("Peak axes must be distinct and radii nonnegative");
      used[axis] = true;
      active |= radii[i] > 0;
      if (shape[axis] < 2 || radii[i] == 0) continue;
      const int dimension = result.rank++;
      result.extents[dimension] = shape[axis];
      result.strides[dimension] = strides[axis];
      result.radii[dimension] = std::min(radii[i], shape[axis] - 1);
    }
    if (!active) throw std::invalid_argument("Peak suppression requires a positive radius");
    return result;
  }

  void check_ranked_selection(const Grid& grid, const Coordinates& output, std::uint32_t ordering);
  void initialize_status(RuntimeIndex status, std::int64_t items, cudaStream_t stream);
  void peaks(int bits,
             RuntimeIndex values,
             RuntimeIndex mask,
             RuntimeIndex output,
             std::int64_t count,
             const Neighborhood& neighborhood,
             cudaStream_t stream);
  void compact(int bits,
               RuntimeIndex mask,
               RuntimeIndex values,
               const Grid& grid,
               const Coordinates& output,
               std::uint32_t ordering,
               std::uint32_t partial,
               cudaStream_t stream,
               ScratchArena* arena = nullptr);
}  // namespace curf::detail::detection
#endif
