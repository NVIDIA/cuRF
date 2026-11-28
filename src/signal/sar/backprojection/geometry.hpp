// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_BACKPROJECTION_GEOMETRY_HPP_
#define CURF_SRC_DETAIL_BACKPROJECTION_GEOMETRY_HPP_

#include <cstdint>
#include <stdexcept>

#include "common/processing/cuda_layout.hpp"

namespace curf::detail {

  /// @brief Borrow an injective real [rows,columns,3] lattice until queued formation completes.
  struct PointView {
    const void* data = nullptr;
    std::int64_t rows = 0, columns = 0, row_stride = 0, column_stride = 0, axis_stride = 0;
    int bits = 0;
    MetadataRegion region{0, 0, true};
  };

  /// @brief Validate the complete point layout and reuse the common CUDA address/access checks.
  inline PointView point_view(const DLTensor* tensor, int bits) {
    tensor_metadata(tensor, 3, kDLFloat, bits);
    if (tensor->shape[0] < 1 || tensor->shape[1] < 1 || tensor->shape[2] != 3)
      throw std::invalid_argument("Sample points require a positive [rows,columns,3] lattice");
    const auto view = device_layout(tensor, kDLFloat, bits);
    return {view.data,
            view.shape[0],
            view.shape[1],
            view.strides[0],
            view.strides[1],
            view.strides[2],
            bits,
            view.region};
  }
}  // namespace curf::detail
#endif  // CURF_SRC_DETAIL_BACKPROJECTION_GEOMETRY_HPP_
