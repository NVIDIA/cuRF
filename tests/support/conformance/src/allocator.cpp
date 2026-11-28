// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief CountingAllocator: the IAllocator the kit passes to subjects.
 *
 * It serves setup allocations from a budgeted device pool, counts them, and
 * refuses every allocation once sealed for execution.
 */
#include <curf/testing/conformance.hpp>
#include <mutex>
#include <new>

namespace curf::testing {
  struct CountingAllocator::Impl {
    MemoryPool pool;
    mutable std::mutex mutex;
    AllocatorCounts counts;
    bool sealed = false;
  };

  CountingAllocator::CountingAllocator() noexcept = default;

  CountingAllocator::~CountingAllocator() { delete impl_; }

  Status CountingAllocator::prepare(std::int32_t device, std::size_t budget_bytes) noexcept {
    if (impl_) return failure(StatusCode::invalid_argument, "allocator is already prepared");

    Impl* state = new (std::nothrow) Impl;
    if (!state) return failure(StatusCode::out_of_memory, "counting allocator setup failed");
    const Status status = MemoryPool::create({Device::cuda, device, budget_bytes}, state->pool);
    if (!is_ok(status)) {
      delete state;
      return status;
    }

    impl_ = state;
    return success();
  }

  void CountingAllocator::seal() noexcept {
    if (impl_) {
      std::lock_guard lock(impl_->mutex);
      impl_->sealed = true;
    }
  }

  void* CountingAllocator::allocate(std::size_t bytes, cudaStream_t stream) noexcept {
    if (!impl_) return nullptr;
    std::lock_guard lock(impl_->mutex);
    if (impl_->sealed) {
      ++impl_->counts.execution_attempts;
      return nullptr;
    }

    ++impl_->counts.setup_attempts;
    void* result = impl_->pool.allocate(bytes, stream);
    if (result) {
      ++impl_->counts.setup_allocations;
      impl_->counts.setup_bytes += bytes;
      impl_->counts.live_bytes += bytes;
      if (impl_->counts.live_bytes > impl_->counts.peak_bytes)
        impl_->counts.peak_bytes = impl_->counts.live_bytes;
    }
    return result;
  }

  void CountingAllocator::deallocate(void* pointer,
                                     std::size_t bytes,
                                     cudaStream_t stream) noexcept {
    if (!impl_) return;
    std::lock_guard lock(impl_->mutex);
    impl_->pool.deallocate(pointer, bytes, stream);
    if (is_ok(impl_->pool.last_status()) && pointer && bytes <= impl_->counts.live_bytes)
      impl_->counts.live_bytes -= bytes;
  }

  AllocatorCounts CountingAllocator::counts() const noexcept {
    if (!impl_) return {};
    std::lock_guard lock(impl_->mutex);
    return impl_->counts;
  }

  PoolStats CountingAllocator::stats() const noexcept {
    return impl_ ? impl_->pool.stats() : PoolStats{};
  }

  Status CountingAllocator::drain() noexcept { return impl_ ? impl_->pool.drain() : success(); }
}  // namespace curf::testing
