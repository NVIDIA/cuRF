// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/block_header.hpp>
#include <curf/contracts/export.hpp>
namespace curf {
  /** Internal device payload layout, or the prepared host-export layout. */
  enum class ContractLocation : std::uint8_t { internal_device, host_export };

  /**
   * Describe borrowed trivially copyable POD rows as u8 [count, sizeof(T)].
   * Nothing is allocated, copied or checked; the owner keeps the rows alive.
   */
  template <class T>
  TensorView descriptor_view(T* data,
                             std::int32_t count,
                             Device device = Device::host_pinned) noexcept {
    static_assert(std::is_trivially_copyable_v<T>);
    return {data, DType::u8, device, 2, 0, -1, {count, sizeof(T), 0, 0, 0}};
  }

  /** Contract ID/version, block counts, index arithmetic and reserved bytes. */
  CURF_CONTRACTS_EXPORT Status validate(const BlockHeader& header, ContractId expected) noexcept;
}  // namespace curf
