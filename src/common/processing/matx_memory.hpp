// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COMMON_MATX_MEMORY_HPP_
#define CURF_SRC_DETAIL_COMMON_MATX_MEMORY_HPP_

#include <cuda.h>
#include <matx.h>

#include <cstdint>
#include <memory>

#include "common/processing/cuda_tensor.hpp"
#include "common/processing/matx_guard.hpp"

namespace curf::detail {
  /// @brief Own one MatX allocation; retirement occurs only after the owner's use event completes.
  struct Allocation {
    void* data = nullptr;
    std::uint64_t capacity;

    Allocation(std::uint64_t bytes, matx::matxMemorySpace_t space) : capacity(bytes) {
      invoke_matx([&] { matx::matxAlloc(&data, bytes, space); });
    }

    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;

    ~Allocation() {
      try {
        matx::matxFree(data);
      } catch (...) {
        // Destruction is nonthrowing; explicit close already checked queued completion.
      }
    }
  };

  /// @brief Grow only after prior use completes; allocation failure leaves the old capacity intact.
  inline void reserve(std::unique_ptr<Allocation>& allocation,
                      std::uint64_t bytes,
                      matx::matxMemorySpace_t space) {
    if (bytes && (!allocation || allocation->capacity < bytes))
      allocation = std::make_unique<Allocation>(bytes, space);
  }

  /// @brief Restore the caller context after draining/releasing owner-retained CUDA resources.
  struct ContextScope {
    explicit ContextScope(CUcontext context) { driver_check(driver::context_push(context)); }

    ContextScope(const ContextScope&) = delete;
    ContextScope& operator=(const ContextScope&) = delete;

    ~ContextScope() {
      CUcontext popped = nullptr;
      static_cast<void>(driver::context_pop(&popped));
    }
  };

}  // namespace curf::detail

#endif  // CURF_SRC_DETAIL_COMMON_MATX_MEMORY_HPP_
