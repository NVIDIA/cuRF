// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>

#include "common/processing/requirements.hpp"
#include "common/processing/runtime_layout.hpp"
#include "curf/signal/covariance.h"

namespace curf::detail::spatial {
  using Index = std::int64_t;
  constexpr unsigned threads = 128;

  inline unsigned blocks(Index work) {
    return static_cast<unsigned>(std::min<Index>(1 + (work - 1) / threads, 65535));
  }

  inline RuntimeLayout tensor_role(const DLTensor* tensor,
                                   std::span<const Index> shape,
                                   int code,
                                   int bits,
                                   bool execution,
                                   bool allow_unit = false) {
    if (!tensor) return {};
    auto descriptor = *tensor;
    Index one = 1;
    // Normalize scalars and their permitted length-one aliases before layout validation.
    if (shape.empty()) {
      if (descriptor.ndim != 0 &&
          !(allow_unit && descriptor.ndim == 1 && descriptor.shape && descriptor.shape[0] == 1))
        throw std::invalid_argument("Expected a scalar tensor");
      descriptor.ndim = 1;
      descriptor.shape = &one;
      descriptor.strides = nullptr;
    }
    auto result = runtime_layout(&descriptor, code, bits, execution);
    if (shape.empty()) {
      result.shape.clear();
      result.strides.clear();
    } else if (!std::ranges::equal(result.shape, shape)) {
      throw std::invalid_argument("Unexpected spatial tensor shape");
    }
    return result;
  }

  inline void append_tensor_metadata(std::vector<MetadataRegion>& out, const DLTensor* tensor) {
    if (!tensor) return;
    out.push_back(metadata_region_for(std::span(tensor, 1)));
    if (tensor->shape) out.push_back(metadata_region_for(std::span(tensor->shape, tensor->ndim)));
    if (tensor->strides)
      out.push_back(metadata_region_for(std::span(tensor->strides, tensor->ndim)));
  }

  inline curf_tensor_requirements compact_requirement(std::span<const Index> shape,
                                                      DLDataType dtype) {
    const auto bytes = static_cast<std::uint64_t>(dtype.bits / 8);
    return {dtype, static_cast<int>(shape.size()), bytes, compact_storage_bytes(shape, bytes)};
  }

  template <class T>
  __device__ T load(const RuntimeIndex& index, Index i) {
    return static_cast<const T*>(index.data)[index.offset(i)];
  }

  template <class T>
  __device__ void store(const RuntimeIndex& index, Index i, T x) {
    static_cast<T*>(index.data)[index.offset(i)] = x;
  }

  __device__ inline bool active_item(const RuntimeIndex& rows, Index item, Index capacity) {
    if (!rows.data) return true;
    const auto n = load<Index>(rows, item / capacity);
    return n >= 0 && n <= capacity && item % capacity < n;
  }

  __global__ inline void validate_row_counts_kernel(const __grid_constant__ RuntimeIndex rows,
                                                    const __grid_constant__ RuntimeIndex status,
                                                    Index count,
                                                    Index capacity) {
    for (Index item = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; item < count;
         item += static_cast<Index>(gridDim.x) * blockDim.x) {
      const auto n = load<Index>(rows, item);
      store<std::uint32_t>(status,
                           item,
                           n < 0 || n > capacity ? CURF_ROW_COUNT_STATUS_INVALID_COUNT
                                                 : CURF_ROW_COUNT_STATUS_SUCCESS);
    }
  }

  inline void validate_row_counts(const RuntimeLayout& rows,
                                  const RuntimeLayout& output,
                                  Index capacity,
                                  cudaStream_t stream) {
    if (!output.count) return;
    validate_row_counts_kernel<<<blocks(output.count), threads, 0, stream>>>(runtime_index(rows),
                                                                             runtime_index(output),
                                                                             output.count,
                                                                             capacity);
    cuda_check(cudaGetLastError());
  }

}  // namespace curf::detail::spatial
