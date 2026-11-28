// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Budgeted host, pinned, CUDA and managed memory pools with stream-ordered leases.
 *
 * A lease keeps its block out of reuse until every registered consumer stream
 * has passed the point where the lease was released.
 */
#pragma once

#include <cstddef>
#include <curf/core/completion.hpp>
#include <curf/core/types.hpp>
#include <memory>

namespace curf {
  namespace detail {
    struct PoolState;
    struct AllocationState;
    struct RawReservations;
  }  // namespace detail

  /**
   * Raw stream-ordered allocator handed to models through RunContext and
   * ExecCtx. allocate returns null on failure; deallocate takes the same
   * pointer and byte count, and the stream on which the storage was last used.
   */
  class CURF_CORE_EXPORT IAllocator {
   public:
    virtual ~IAllocator();
    /** Reserves `bytes` for use on `stream`; null on failure. */
    virtual void* allocate(std::size_t bytes, cudaStream_t stream) noexcept = 0;
    /** Releases a block from allocate after the work queued on `stream`. */
    virtual void deallocate(void* pointer, std::size_t bytes, cudaStream_t stream) noexcept = 0;
  };

  /** Memory category, device and byte budget of a MemoryPool. */
  struct PoolOptions {
    Device device = Device::cuda;  ///< Memory category: host, host_pinned, cuda or cuda_managed.
    int device_id = 0;  ///< -1 for host and host_pinned; a logical CUDA device otherwise.
    /**
     * Cap on backing capacity (requests rounded up to 256 bytes); leased, pending and cached
     * blocks all count against it.
     */
    std::size_t budget_bytes = 0;
  };

  /** Byte accounting snapshot of a MemoryPool. */
  struct PoolStats {
    std::size_t budget_bytes = 0;
    std::size_t reserved_bytes = 0;  ///< All backing storage: leased, pending, cached, quarantined.
    std::size_t leased_bytes = 0;    ///< Capacity held by live leases.
    std::size_t pending_bytes = 0;   ///< Released, waiting for GPU completion.
    std::size_t reusable_bytes = 0;  ///< Cached for reuse by an equal-capacity request.
    std::size_t quarantined_bytes = 0;  ///< Never reused; kept while completion is unknown.
    std::size_t live_allocations = 0;   ///< Leased reservations, not lease copies.
    /// @{
    /** The CUDA memory pool's own reservation and use, separate from lease capacity. */
    std::size_t cuda_reserved_bytes = 0;
    std::size_t cuda_used_bytes = 0;
    /// @}
    bool cuda_stats_valid = false;  ///< True only for a cuda pool whose two CUDA queries succeeded.
  };

  /**
   * Shared handle to one pool block; the block is retired when the last copy
   * goes away and becomes reusable once every registered stream has passed
   * that point. The lease keeps its pool's state alive.
   */
  class CURF_CORE_EXPORT AllocationLease {
   public:
    AllocationLease() noexcept = default;
    /** Start of the block, or null for an empty lease. */
    void* data() const noexcept;
    /** Block size: the requested bytes rounded up to 256. */
    std::size_t capacity_bytes() const noexcept;
    /** Bytes requested at acquisition. */
    std::size_t requested_bytes() const noexcept;
    /** Memory kind of the block's pool. */
    Device device() const noexcept;
    /** Logical CUDA device of the block, or -1 for host and host_pinned. */
    int device_id() const noexcept;
    /** True when the lease holds a block. */
    bool valid() const noexcept { return static_cast<bool>(state_); }
    /**
     * Registers a consumer stream, before or after enqueuing its work. Releasing
     * the last lease copy records a tail on every registered stream, so do not
     * enqueue further use after that. An empty lease or stream, or a stream on
     * another device, is invalid_argument. A failed registration quarantines
     * the block.
     */
    Status record_use(const Stream& stream) const noexcept;
    /**
     * record_use for a borrowed CUDA stream; the legacy default stream (null)
     * is invalid_argument. A stream under capture is not asked for its device:
     * it is taken to be on the lease's device, or for host and host_pinned
     * storage on the current device.
     */
    Status record_use(cudaStream_t stream) const noexcept;
    /**
     * Makes `stream` wait until the storage is ready for use. On a stream under
     * graph capture this adds an external event wait; the graph does not own
     * the storage, so keep the lease until every launch has finished and the
     * graph and its executable are destroyed. An empty lease or stream, or a
     * stream on another device, is invalid_argument.
     */
    Status wait_ready(const Stream& stream) const noexcept;
    /** Drops this copy's share; the last copy retires the block. */
    void reset() noexcept { state_.reset(); }
    /** Same as reset(). */
    void cancel() noexcept { reset(); }

   private:
    std::shared_ptr<detail::AllocationState> state_;
    friend class MemoryPool;
  };

  /**
   * Budgeted pool of one memory category. Copies share one pool. Setup,
   * collect, trim, drain and capture transitions need external serialization.
   * Every member of an empty (default-constructed) pool that returns Status
   * gives invalid_argument.
   */
  class CURF_CORE_EXPORT MemoryPool final : public IAllocator {
   public:
    MemoryPool() noexcept = default;
    /**
     * Creates a pool. Host categories need device_id -1, CUDA categories a
     * valid logical device; a mismatch, an unknown category or a budget above
     * int64 range is invalid_argument. A device without CUDA memory pools is
     * not_supported.
     */
    static Status create(const PoolOptions& options, MemoryPool& output) noexcept;

    /**
     * Rounds bytes up to 256 and charges the budget before allocating; a
     * request beyond the remaining budget is work_limit. CUDA and managed
     * pools need an explicit stream on the pool device. An occupied `output`
     * or a closed pool is invalid_argument. Acquisition is setup work: a
     * capturing stream gives not_supported, an invalidated capture
     * cuda_error. Global capture on another stream is not detected. Zero
     * bytes succeed and leave `output` empty.
     */
    Status acquire(std::size_t bytes, const Stream& stream, AllocationLease& output) noexcept;
    /** acquire() without a stream, for host and pinned pools. */
    Status acquire(std::size_t bytes, AllocationLease& output) noexcept;
    /** Polls pending blocks; never waits on the host. */
    Status collect() noexcept;
    /** Frees reusable cached blocks. */
    Status trim() noexcept;
    /** Refuses new reservations; existing leases stay valid. */
    Status close() noexcept;
    /** Host wait for pending blocks; work_limit while leases remain. */
    Status drain() noexcept;
    /** Current byte and allocation counts. */
    PoolStats stats() const noexcept;
    /** Memory kind this pool allocates. */
    Device device() const noexcept;
    /** Logical CUDA device of the pool, or -1 for host and host_pinned. */
    int device_id() const noexcept;

    /**
     * Raw IAllocator interface: each allocation holds a lease until the matching
     * deallocate; a failure returns null and is reported through last_status().
     */
    void* allocate(std::size_t bytes, cudaStream_t stream) noexcept override;
    /**
     * Releases a raw allocation. A pointer or byte count that does not match an
     * allocation, or a CUDA release on the null stream, is reported through
     * last_status() as invalid_argument.
     */
    void deallocate(void* pointer, std::size_t bytes, cudaStream_t stream) noexcept override;
    /**
     * Result of the latest raw call, or the pool fault; a CUDA error is sticky
     * and outranks any other recorded status.
     */
    Status last_status() const noexcept;

   private:
    std::shared_ptr<detail::PoolState> state_;
    std::shared_ptr<detail::RawReservations> raw_;
  };
}  // namespace curf
