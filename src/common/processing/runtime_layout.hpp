// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_COMMON_PROCESSING_RUNTIME_LAYOUT_HPP_
#define CURF_COMMON_PROCESSING_RUNTIME_LAYOUT_HPP_

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

#include "common/processing/cuda_tensor.hpp"

namespace curf::detail {
  /// @brief Runtime-rank metadata for new APIs; existing SAR profiles retain their rank limits.
  struct RuntimeLayout {
    void* data = nullptr;
    std::int64_t count = 0;
    std::vector<std::int64_t> shape, strides;
    MetadataRegion region{0, 0, true};

    bool is_compact() const noexcept {
      if (!count) return true;
      std::int64_t stride = count;
      for (std::size_t axis = 0; axis < shape.size(); ++axis) {
        stride /= shape[axis];
        if (shape[axis] > 1 && strides[axis] != stride) return false;
      }
      return true;
    }
  };

  /// @brief Validate arbitrary-rank separated positive strides (a sufficient injectivity rule).
  inline RuntimeLayout runtime_layout(const DLTensor* tensor,
                                      int code,
                                      int bits,
                                      bool execution = true) {
    if (!tensor || tensor->ndim < 1 || !tensor->shape || tensor->dtype.code != code ||
        tensor->dtype.bits != bits || tensor->dtype.lanes != 1)
      throw std::invalid_argument("Runtime tensor rank or dtype is invalid");
    RuntimeLayout result;
    result.shape.assign(tensor->shape, tensor->shape + tensor->ndim);
    result.strides.resize(result.shape.size());
    bool empty = false;
    for (const auto extent : result.shape) {
      if (extent < 0) throw std::invalid_argument("Runtime tensor extent is negative");
      empty |= extent == 0;
    }
    result.count = empty ? 0 : 1;
    for (const auto extent : result.shape) {
      if (extent && result.count > INT64_MAX / extent)
        throw std::invalid_argument("Runtime tensor element count overflows");
      result.count *= extent;
    }
    if (!tensor->strides) {
      make_compact_strides(result.shape, result.strides);
    } else {
      for (std::size_t axis = 0; axis < result.shape.size(); ++axis) {
        result.strides[axis] = result.shape[axis] <= 1 ? 1 : tensor->strides[axis];
        if (result.strides[axis] <= 0)
          throw std::invalid_argument("Runtime tensor requires positive non-singleton strides");
      }
    }
    std::vector<std::size_t> order(result.shape.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return result.strides[a] < result.strides[b];
    });
    std::uint64_t occupied = 1;
    for (const auto axis : order) {
      if (result.shape[axis] <= 1) continue;
      if (static_cast<std::uint64_t>(result.strides[axis]) < occupied)
        throw std::invalid_argument("Runtime tensor violates the separated-positive-stride rule");
      occupied =
          checked_span_add(occupied,
                           checked_span_multiply(result.shape[axis] - 1, result.strides[axis]));
    }
    const auto span = analyze_layout_span(result.shape, result.strides, bits / 8);
    if (span.after > INT64_MAX)
      throw std::invalid_argument("Runtime tensor byte span exceeds signed indexing");
    if (!execution) return result;
    auto bytes = *tensor;
    auto size = static_cast<std::int64_t>(span.after);
    std::int64_t stride = 1;
    bytes.ndim = 1;
    bytes.dtype = {kDLUInt, 8, 1};
    bytes.shape = &size;
    bytes.strides = &stride;
    const auto storage = tensor_view(&bytes, 1, kDLUInt, 8);
    if (reinterpret_cast<std::uintptr_t>(storage.data) % (bits / 8))
      throw std::invalid_argument("Runtime tensor payload is misaligned");
    result.data = storage.data;
    result.region = storage.region;
    return result;
  }

  inline void runtime_primary_alias(const RuntimeLayout& input, const RuntimeLayout& output) {
    if (!metadata_regions_overlap(input.region, output.region)) return;
    if (input.data != output.data || input.shape != output.shape || input.strides != output.strides)
      throw std::invalid_argument("Only exact primary alias is supported");
  }

  /// @brief Copy significant dimensions into kernel arguments, including captured launches.
  /// A nonempty signed-64-bit element count has at most 62 dimensions of extent >= 2.
  /// Singleton dimensions disappear from indexing, not from the public logical shape.
  struct RuntimeIndex {
    void* data = nullptr;
    int rank = 0;
    std::int64_t shape[62]{}, strides[62]{};

    __host__ __device__ std::int64_t offset(std::int64_t index) const {
      std::int64_t result = 0;
      for (int axis = rank - 1; axis > 0; --axis) {
        result += (index % shape[axis]) * strides[axis];
        index /= shape[axis];
      }
      return rank ? result + index * strides[0] : 0;
    }
  };

  inline RuntimeIndex runtime_index(const RuntimeLayout& layout) {
    RuntimeIndex result;
    result.data = layout.data;
    if (!layout.count) return result;
    for (std::size_t axis = 0; axis < layout.shape.size(); ++axis) {
      if (layout.shape[axis] <= 1) continue;
      if (result.rank == 62)
        throw std::invalid_argument("Significant dimensions exceed count range");
      result.shape[result.rank] = layout.shape[axis];
      result.strides[result.rank++] = layout.strides[axis];
    }
    return result;
  }
}  // namespace curf::detail
#endif
