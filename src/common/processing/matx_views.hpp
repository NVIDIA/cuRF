// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COMMON_MATX_VIEWS_HPP_
#define CURF_SRC_DETAIL_COMMON_MATX_VIEWS_HPP_

#include <matx.h>

#include <cuda/std/array>
#include <utility>

#include "common/processing/cuda_layout.hpp"

namespace curf::detail {
  /// @brief Borrow copied checked metadata without a MatX storage owner or payload allocation.
  template <typename T, int Rank>
  auto matx_view(const TensorLayout& layout) {
    cuda::std::array<matx::index_t, Rank> shape{}, strides{};
    for (int i = 0; i < Rank; ++i) {
      shape[i] = layout.shape[i];
      strides[i] = layout.strides[i];
    }
    return matx::detail::tensor_impl_t<T, Rank>(static_cast<T*>(layout.data),
                                                std::move(shape),
                                                std::move(strides));
  }
}  // namespace curf::detail
#endif  // CURF_SRC_DETAIL_COMMON_MATX_VIEWS_HPP_
