// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Fixed-size pool of owning CUDA streams handed out as leases.
 */
#pragma once

#include <cstddef>
#include <curf/core/completion.hpp>
#include <memory>

namespace curf {
  namespace detail {
    struct StreamPoolState;
    struct StreamReservation;
  }  // namespace detail

  /** Shared lease on one StreamPool stream; copies share the lease and keep the pool alive. */
  class CURF_CORE_EXPORT StreamLease {
   public:
    StreamLease() noexcept = default;
    /** The leased stream, or an empty Stream for an empty lease. */
    Stream stream() const noexcept;
    /** True when the lease holds a stream. */
    bool valid() const noexcept { return static_cast<bool>(state_); }
    /**
     * Releasing the last copy records the stream's tail; the stream is reused
     * only after that work completes. cancel() follows the same rule.
     */
    void reset() noexcept { state_.reset(); }
    /** Same as reset(). */
    void cancel() noexcept { reset(); }

   private:
    std::shared_ptr<detail::StreamReservation> state_;
    friend class StreamPool;
  };

  /**
   * Fixed set of owning streams on one device; copies share the pool. Calls
   * are internally locked. Members of an empty pool that return Status give
   * invalid_argument.
   */
  class CURF_CORE_EXPORT StreamPool {
   public:
    /**
     * Creates `capacity` streams on logical device `device_id`. Zero capacity
     * or an invalid device is invalid_argument.
     */
    static Status create(int device_id, std::size_t capacity, StreamPool& output) noexcept;
    /**
     * Never waits: returns work_limit when every stream is leased or still has
     * pending work. An occupied `output` is invalid_argument.
     */
    Status acquire(StreamLease& output) noexcept;
    /**
     * Polls released streams and makes completed ones reusable. A stream whose
     * completion fails is quarantined and reported as cuda_error on every
     * later collect.
     */
    Status collect() noexcept;
    /** Number of streams, or 0 for an empty pool. */
    std::size_t capacity() const noexcept;
    /** Number of streams currently leased. */
    std::size_t leased() const noexcept;

   private:
    std::shared_ptr<detail::StreamPoolState> state_;
  };
}  // namespace curf
