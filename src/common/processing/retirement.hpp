// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COMMON_RETIREMENT_HPP_
#define CURF_SRC_DETAIL_COMMON_RETIREMENT_HPP_

namespace curf::detail {

  /// @brief Intrusive cleanup task; storage belongs to the resource retained until cleanup runs.
  struct DeferredRetirement {
    using Destroy = void (*)(void* owner) noexcept;

    DeferredRetirement* next = nullptr;
    void* owner = nullptr;
    Destroy destroy = nullptr;
  };

  /// @brief Prepare the host cleanup worker eagerly, after the MatX allocator is initialized.
  void prepare_deferred_retirement();

  /// @brief Hand off one ready task without allocating, blocking or calling CUDA.
  /// A task is submitted exactly once, after graph ownership has been released.
  void enqueue_retirement(DeferredRetirement* task) noexcept;

}  // namespace curf::detail

#endif  // CURF_SRC_DETAIL_COMMON_RETIREMENT_HPP_
