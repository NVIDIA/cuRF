// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/core/tensor.hpp>
#include <limits>

namespace curf::internal {
  struct ByteSpan {
    std::uintptr_t begin = 0;
    std::size_t bytes = 0;
  };

  inline bool overlap(ByteSpan first, ByteSpan second) noexcept {
    if (!first.bytes || !second.bytes) return false;
    return first.begin <= second.begin ? second.begin - first.begin < first.bytes
                                       : first.begin - second.begin < second.bytes;
  }

  inline constexpr std::size_t kMaxSignedSize = std::numeric_limits<std::int64_t>::max();

  inline bool checked_size_product(std::size_t left,
                                   std::size_t right,
                                   std::size_t& output) noexcept {
    if (right && left > kMaxSignedSize / right) return false;
    output = left * right;
    return true;
  }

  inline bool gpu_memory(Device device) noexcept {
    return device == Device::cuda || device == Device::cuda_managed;
  }

  inline Status native_tensor_layout(const Tensor& tensor) noexcept {
    const TensorLayout& layout = tensor.layout();
    if (!tensor.valid() || !dtype_size(tensor.dtype()) || layout.rank > kMaxTensorRank)
      return invalid("Tensor rank, dtype, or state is invalid");
    TensorLayout logical;
    const Status status = dense_layout(tensor.dtype(), {layout.shape.data(), layout.rank}, logical);
    if (!is_ok(status)) return status;
    if (layout.elements != logical.elements || layout.bytes != logical.bytes)
      return invalid("Tensor logical size differs from its shape");
    for (std::size_t i = layout.rank; i < kMaxTensorRank; ++i)
      if (layout.shape[i] || layout.strides[i]) return invalid("Unused tensor axes must be zero");
    return success();
  }

  // Validate nonnegative element strides, including optional broadcast strides.
  // Check the touched bytes against the requested lease, excluding pool padding.
  // Device admission and operator-specific index limits belong to the caller.
  inline Status native_tensor_span(const Tensor& tensor,
                                   std::size_t alignment,
                                   ByteSpan& output) noexcept {
    const Status status = native_tensor_layout(tensor);
    if (!is_ok(status)) return status;
    if (!alignment) return invalid("Tensor alignment is invalid");
    const TensorLayout& layout = tensor.layout();
    const std::size_t width = dtype_size(tensor.dtype());

    std::size_t last = 0;
    for (std::size_t i = 0; i < layout.rank; ++i) {
      if (layout.strides[i] < 0) return invalid("Tensor stride is negative");
      if (!layout.elements) continue;
      std::size_t contribution = 0;
      if (!checked_size_product(static_cast<std::size_t>(layout.shape[i] - 1),
                                static_cast<std::size_t>(layout.strides[i]),
                                contribution) ||
          contribution > kMaxSignedSize - last)
        return invalid("Tensor stride span overflows");
      last += contribution;
    }
    std::size_t bytes = 0;
    if (layout.elements &&
        (last == kMaxSignedSize || !checked_size_product(last + 1, width, bytes)))
      return invalid("Tensor byte span overflows");

    const AllocationLease lease = tensor.lease();
    const auto pointer = reinterpret_cast<std::uintptr_t>(tensor.data());
    if (!lease.valid()) {
      if (layout.elements || pointer) return invalid("Tensor storage lease is absent");
    } else {
      const auto base = reinterpret_cast<std::uintptr_t>(lease.data());
      const std::size_t requested = lease.requested_bytes();
      if (!base || !pointer || pointer % alignment || pointer < base ||
          tensor.device() != lease.device() || tensor.device_id() != lease.device_id() ||
          requested > lease.capacity_bytes() || requested > kMaxSignedSize ||
          requested > std::numeric_limits<std::uintptr_t>::max() - base ||
          pointer - base > requested || bytes > requested - (pointer - base))
        return invalid("Tensor exceeds its requested storage lease");
    }
    output = {pointer, bytes};
    return success();
  }
}  // namespace curf::internal
