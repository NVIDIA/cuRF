// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef CURF_SIGNAL_DETECTION_SEGMENTED_CUH_
#define CURF_SIGNAL_DETECTION_SEGMENTED_CUH_

#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <cub/device/device_segmented_radix_sort.cuh>

#include "checked_layout.cuh"

namespace curf::detail::detection {
  inline void check_segmented_sort_size(std::int64_t items, std::int64_t segment_size) {
    if (items > INT32_MAX || (items && segment_size > INT32_MAX / items))
      unsupported("Segmented sorting supports at most INT32_MAX entries across all collections");
  }

  struct SegmentOffset {
    std::int64_t size;
    __host__ __device__ std::int64_t operator()(std::int64_t item) const { return item * size; }
  };

  template <typename Key>
  void segmented_sort_descending(void* scratch,
                                 std::size_t& bytes,
                                 const Key* keys,
                                 Key* sorted_keys,
                                 const std::int64_t* indices,
                                 std::int64_t* sorted_indices,
                                 std::int64_t items,
                                 std::int64_t segment_size,
                                 cudaStream_t stream) {
    check_segmented_sort_size(items, segment_size);
    const auto item_count = static_cast<int>(items * segment_size);
    const auto segment_count = static_cast<int>(items);
    const auto offsets = thrust::make_transform_iterator(thrust::counting_iterator<std::int64_t>(0),
                                                         SegmentOffset{segment_size});
    cuda_check(cub::DeviceSegmentedRadixSort::SortPairsDescending(scratch,
                                                                  bytes,
                                                                  keys,
                                                                  sorted_keys,
                                                                  indices,
                                                                  sorted_indices,
                                                                  item_count,
                                                                  segment_count,
                                                                  offsets,
                                                                  offsets + 1,
                                                                  0,
                                                                  sizeof(Key) * 8,
                                                                  stream));
  }

  template <typename Key>
  std::size_t segmented_sort_bytes(std::int64_t items, std::int64_t capacity, cudaStream_t stream) {
    std::size_t bytes = 0;
    segmented_sort_descending<Key>(nullptr,
                                   bytes,
                                   nullptr,
                                   nullptr,
                                   nullptr,
                                   nullptr,
                                   items,
                                   capacity,
                                   stream);
    return bytes;
  }

  template <typename Key>
  void stable_segmented_sort_descending(const Key* keys,
                                        Key* sorted_keys,
                                        const std::int64_t* indices,
                                        std::int64_t* sorted_indices,
                                        std::int64_t items,
                                        std::int64_t segment_size,
                                        cudaStream_t stream,
                                        ScratchArena* arena = nullptr) {
    std::size_t bytes = segmented_sort_bytes<Key>(items, segment_size, stream);
    Scratch scratch(bytes, stream, arena);
    segmented_sort_descending(scratch.as<void>(),
                              bytes,
                              keys,
                              sorted_keys,
                              indices,
                              sorted_indices,
                              items,
                              segment_size,
                              stream);
    scratch.close();
  }
}  // namespace curf::detail::detection
#endif
