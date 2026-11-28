// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COMMON_CUDA_LAYOUT_HPP_
#define CURF_SRC_DETAIL_COMMON_CUDA_LAYOUT_HPP_

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

#include "common/processing/cuda_tensor.hpp"

namespace curf::detail {
  inline constexpr int kMaximumProcessingRank = 8;

  /// @brief Copy checked logical metadata; payload addresses remain borrowed through completion.
  struct TensorLayout {
    void* data = nullptr;
    int rank = 0;
    std::int64_t count = 0;
    std::array<std::int64_t, kMaximumProcessingRank> shape{}, strides{};
    MetadataRegion region{0, 0, true};
  };

  /// @brief Validate positive injective rank-one through rank-eight views, including empty axes.
  inline TensorLayout device_layout(const DLTensor* tensor, int code, int bits) {
    if (!tensor || tensor->ndim < 1)
      throw std::invalid_argument("Processing tensor must have positive rank");
    if (tensor->ndim > kMaximumProcessingRank)
      unsupported("This processing profile supports ranks one through eight");
    tensor_metadata(tensor, tensor->ndim, code, bits);
    TensorLayout view{};
    view.rank = tensor->ndim;
    view.count = 1;
    std::span<std::int64_t> shape(view.shape.data(), view.rank);
    std::span<std::int64_t> strides(view.strides.data(), view.rank);
    for (int i = 0; i < view.rank; ++i) {
      shape[i] = tensor->shape[i];
      view.count *= shape[i];  // tensor_metadata already checked the signed product.
    }
    if (!tensor->strides) {
      make_compact_strides(shape, strides);
    } else {
      for (int i = 0; i < view.rank; ++i) {
        strides[i] = shape[i] <= 1 ? 1 : tensor->strides[i];
        if (strides[i] <= 0)
          throw std::invalid_argument("Non-singleton execution axes require positive strides");
      }
    }
    std::array<int, kMaximumProcessingRank> order{};
    for (int i = 0; i < view.rank; ++i) order[i] = i;
    std::sort(order.begin(), order.begin() + view.rank, [&](int a, int b) {
      return strides[a] < strides[b];
    });
    std::uint64_t occupied = 1;
    for (int i = 0; i < view.rank; ++i) {
      const int axis = order[i];
      if (shape[axis] <= 1) continue;
      if (static_cast<std::uint64_t>(strides[axis]) < occupied)
        throw std::invalid_argument("Execution layout is not provably injective");
      occupied = checked_span_add(occupied, checked_span_multiply(shape[axis] - 1, strides[axis]));
    }
    const auto span = analyze_layout_span(shape, strides, bits / 8);
    if (span.after > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
      throw std::invalid_argument("Processing byte span exceeds execution indexing");
    auto byte_count = static_cast<std::int64_t>(span.after);
    std::int64_t unit_stride = 1;
    auto bytes = *tensor;
    bytes.ndim = 1;
    bytes.dtype = {kDLUInt, 8, 1};
    bytes.shape = &byte_count;
    bytes.strides = &unit_stride;
    const auto storage = tensor_view(&bytes, 1, kDLUInt, 8);
    const auto alignment = bits / 8;
    if (reinterpret_cast<std::uintptr_t>(storage.data) % alignment)
      throw std::invalid_argument("Processing tensor payload is misaligned");
    view.data = storage.data;
    view.region = storage.region;
    return view;
  }

  /// @brief Admit either a rank-zero or a length-one scalar through checked device access.
  inline TensorView device_scalar(const DLTensor* tensor, int code, int bits) {
    if (!tensor ||
        (tensor->ndim != 0 && (tensor->ndim != 1 || !tensor->shape || tensor->shape[0] != 1)))
      throw std::invalid_argument("Expected a rank-zero or length-one device scalar");
    auto vector = *tensor;
    std::int64_t one = 1;
    vector.ndim = 1;
    vector.shape = &one;
    vector.strides = &one;
    return tensor_view(&vector, 1, code, bits);
  }

  /// @brief Permit exact primary aliasing; partial/permuted overlap cannot execute in place.
  inline void primary_alias(const TensorLayout& input, const TensorLayout& output) {
    if (!metadata_regions_overlap(input.region, output.region)) return;
    bool exact = input.data == output.data && input.rank == output.rank;
    for (int i = 0; exact && i < input.rank; ++i)
      exact = input.shape[i] == output.shape[i] && input.strides[i] == output.strides[i];
    if (!exact)
      throw std::invalid_argument("Only exact primary input/output aliasing is supported");
  }
}  // namespace curf::detail
#endif  // CURF_SRC_DETAIL_COMMON_CUDA_LAYOUT_HPP_
