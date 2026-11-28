// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Budgeted memory pool behind every SDK tensor.
 *
 * A pool hands out 256-byte aligned blocks as leases. A released block stays
 * pending until every consumer stream registered on it has passed its tail
 * event, then becomes reusable. A block whose consumers cannot be tracked is
 * quarantined and never freed while work may still read it.
 */
#include <cstdint>
#include <cstdlib>
#include <curf/core/allocator.hpp>
#include <limits>
#include <mutex>
#include <new>
#include <unordered_map>
#include <vector>

#include "resources_internal.hpp"

namespace curf::detail {
  enum class BlockState : std::uint8_t { reusable, leased, pending, quarantined };

  // One consumer stream and the event recorded on it when the lease is released.
  struct Use {
    Stream stream;
    Event tail;
  };

  struct Block {
    void* pointer = nullptr;
    std::size_t capacity = 0;
    BlockState state = BlockState::reusable;
    std::vector<Use> uses;
    Event retired_ready;
    // Filled when a consumer registration fails. They need no allocation, so
    // they also work on std::bad_alloc paths.
    Stream emergency_owner;
    cudaStream_t emergency_stream = nullptr;
    int emergency_device = -1;
    bool quarantine_on_release = false;
    bool untracked_consumer = false;
  };

  struct PoolState {
    PoolOptions options;
    std::vector<std::unique_ptr<Block>> blocks;
    std::size_t reserved = 0;
    bool closed = false;
    Status fault = success();
    Stream maintenance;
    cudaMemPool_t cuda_pool = nullptr;
    mutable std::mutex mutex;

    // Marks the block for quarantine on release and remembers one stream to
    // synchronize at teardown. The first CUDA error becomes the pool fault.
    void quarantine(Block* block,
                    const Stream* owner,
                    cudaStream_t stream,
                    int device,
                    Status status) noexcept {
      std::lock_guard lock(mutex);
      if (!is_ok(status) && (is_ok(fault) || (fault.code != StatusCode::cuda_error &&
                                              status.code == StatusCode::cuda_error)))
        fault = status;
      block->quarantine_on_release = true;
      const bool tracked = stream != nullptr && device >= 0;
      if (tracked && !block->emergency_stream) {
        block->emergency_stream = stream;
        block->emergency_device = device;
        if (owner) block->emergency_owner = *owner;
      } else if (tracked && block->emergency_stream == stream &&
                 block->emergency_device == device) {
        if (owner && owner->owns_handle()) block->emergency_owner = *owner;
      } else {
        // No stream to track, or a second distinct consumer: only one emergency
        // stream fits without allocating, so no safe tail exists and the storage
        // is never freed.
        block->untracked_consumer = true;
      }
    }

    static Status synchronize_emergency(const Block& block) noexcept {
      if (block.untracked_consumer)
        return failure(StatusCode::cuda_error,
                       "untracked consumer; unsafe storage must be retained");
      if (block.emergency_owner.valid()) return block.emergency_owner.synchronize();
      if (!block.emergency_stream) return success();

      DeviceScope scope(block.emergency_device);
      if (!is_ok(scope.status())) return scope.status();
      return cuda_status(cudaStreamSynchronize(block.emergency_stream));
    }

    // Moves pending blocks whose tails have all completed back to reusable.
    // Caller holds the mutex.
    Status collect_locked() noexcept {
      for (std::unique_ptr<Block>& block : blocks) {
        if (block->state != BlockState::pending) continue;
        bool all_complete = true;
        for (const Use& use : block->uses) {
          bool complete = false;
          Status status = use.tail.query(complete);
          if (!is_ok(status)) {
            block->state = BlockState::quarantined;
            fault = status;
            all_complete = false;
            break;
          }
          all_complete = all_complete && complete;
        }
        if (all_complete) {
          block->state = BlockState::reusable;
          block->uses.clear();
        }
      }
      return fault;
    }

    // Called when the last lease copy is released: records a tail on every consumer.
    void retire(Block* block, Event ready, std::vector<Use> uses) noexcept {
      std::lock_guard lock(mutex);
      // Move every owner in before a failed record can make completion uncertain.
      block->retired_ready = std::move(ready);
      block->uses = std::move(uses);
      if (!is_ok(fault) || block->quarantine_on_release) {
        block->state = BlockState::quarantined;
        return;
      }

      for (Use& use : block->uses) {
        Status status = use.tail.record(use.stream);
        if (!is_ok(status)) {
          if (is_ok(fault)) fault = status;
          block->state = BlockState::quarantined;
          report(status);
          return;
        }
      }
      block->state = block->uses.empty() ? BlockState::reusable : BlockState::pending;
      block->retired_ready.reset();
    }

    Status free_block(Block& block) const noexcept {
      if (!block.pointer) return success();
      cudaError_t error = cudaSuccess;
      switch (options.device) {
        case Device::host:
          std::free(block.pointer);
          break;
        case Device::host_pinned:
          error = cudaFreeHost(block.pointer);
          break;
        case Device::cuda:
          error = cudaFreeAsync(block.pointer, maintenance.handle());
          break;
        case Device::cuda_managed:
          error = cudaFree(block.pointer);
          break;
      }
      if (error == cudaSuccess) block.pointer = nullptr;
      return cuda_status(error);
    }

    ~PoolState() noexcept {
      // Leases own this state, so no allocation is still leased here. Storage
      // whose consumers cannot be synchronized is deliberately leaked.
      auto teardown = [&]() noexcept {
        bool queued_free = false;
        bool all_freed = true;
        for (std::unique_ptr<Block>& block : blocks) {
          bool safe = true;
          for (const Use& use : block->uses) {
            Status status = use.stream.synchronize();
            if (!is_ok(status)) {
              report(status);
              safe = false;
            }
          }
          Status emergency_status = synchronize_emergency(*block);
          if (!is_ok(emergency_status)) {
            report(emergency_status);
            safe = false;
          }
          if (!safe) {
            log(LogLevel::error, "CUDA teardown failed; unsafe allocation retained");
            all_freed = false;
            continue;
          }

          Status status = free_block(*block);
          report(status);
          all_freed = all_freed && is_ok(status);
          queued_free = queued_free || (is_ok(status) && options.device == Device::cuda);
        }

        bool free_complete = true;
        if (queued_free) {
          Status status = maintenance.synchronize();
          report(status);
          free_complete = is_ok(status);
        }
        if (cuda_pool && free_complete && all_freed)
          report(cuda_status(cudaMemPoolDestroy(cuda_pool)));
      };

      if (options.device == Device::cuda || options.device == Device::cuda_managed) {
        DeviceScope scope(options.device_id);
        if (!is_ok(scope.status())) {
          report(scope.status());
          return;
        }
        teardown();
      } else
        teardown();
    }
  };

  // Shared by all copies of one AllocationLease; destruction retires the block.
  struct AllocationState {
    std::shared_ptr<PoolState> pool;
    Block* block = nullptr;
    std::size_t requested = 0;
    Event ready;
    std::vector<Use> uses;
    mutable std::mutex mutex;

    ~AllocationState() noexcept {
      if (block) pool->retire(block, std::move(ready), std::move(uses));
    }
  };

  // Leases held for the raw IAllocator interface, keyed by pointer.
  struct RawReservations {
    struct Reservation {
      AllocationLease lease;
      std::size_t bytes;
    };
    std::unordered_map<void*, Reservation> leases;
    Status status = success();
    mutable std::mutex mutex;
  };
}  // namespace curf::detail

namespace curf {
  IAllocator::~IAllocator() = default;

  namespace {
    bool cuda_memory(Device device) noexcept {
      return device == Device::cuda || device == Device::cuda_managed;
    }

    // Rounds bytes up to the 256-byte alignment; both values must fit int64.
    Status checked_capacity(std::size_t bytes, std::size_t& capacity) noexcept {
      constexpr std::size_t alignment = 256;
      if (bytes > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()) ||
          bytes > std::numeric_limits<std::size_t>::max() - (alignment - 1))
        return failure(StatusCode::invalid_argument, "allocation byte count overflows");
      capacity = (bytes + alignment - 1) & ~(alignment - 1);
      if (capacity > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
        return failure(StatusCode::invalid_argument, "rounded allocation byte count overflows");
      return success();
    }

    Status make_use(const Stream& stream, detail::Use& use) noexcept {
      if (!stream.valid()) return failure(StatusCode::invalid_argument, "empty consumer stream");
      Status status = Event::create(stream.device_id(), use.tail);
      if (!is_ok(status)) return status;
      use.stream = stream;
      return success();
    }
  }  // namespace

  void* AllocationLease::data() const noexcept { return state_ ? state_->block->pointer : nullptr; }

  std::size_t AllocationLease::capacity_bytes() const noexcept {
    return state_ ? state_->block->capacity : 0;
  }

  std::size_t AllocationLease::requested_bytes() const noexcept {
    return state_ ? state_->requested : 0;
  }

  Device AllocationLease::device() const noexcept {
    return state_ ? state_->pool->options.device : Device::host;
  }

  int AllocationLease::device_id() const noexcept {
    return state_ ? state_->pool->options.device_id : -1;
  }

  Status AllocationLease::record_use(const Stream& stream) const noexcept {
    if (!state_ || !stream.valid())
      return failure(StatusCode::invalid_argument, "allocation and consumer stream must be valid");
    if (cuda_memory(device()) && stream.device_id() != device_id())
      return failure(StatusCode::invalid_argument,
                     "consumer stream belongs to another CUDA device");

    std::lock_guard lock(state_->mutex);
    for (detail::Use& use : state_->uses) {
      if (use.stream.handle() == stream.handle()) {
        // Prefer an owning copy so the stream outlives the lease.
        if (!use.stream.owns_handle() && stream.owns_handle()) use.stream = stream;
        return success();
      }
    }

    // A failed registration quarantines the block: its tail on this stream is unknown.
    try {
      detail::Use use;
      Status status = make_use(stream, use);
      if (!is_ok(status)) {
        state_->pool->quarantine(state_->block,
                                 &stream,
                                 stream.handle(),
                                 stream.device_id(),
                                 status);
        return status;
      }
      state_->uses.push_back(std::move(use));
      return success();
    } catch (const std::bad_alloc&) {
      Status status =
          failure(StatusCode::out_of_memory, "consumer stream registration allocation failed");
      state_->pool->quarantine(state_->block, &stream, stream.handle(), stream.device_id(), status);
      return status;
    } catch (...) {
      Status status = failure(StatusCode::internal, "consumer stream registration failed");
      state_->pool->quarantine(state_->block, &stream, stream.handle(), stream.device_id(), status);
      return status;
    }
  }

  Status AllocationLease::record_use(cudaStream_t stream) const noexcept {
    if (!state_) return failure(StatusCode::invalid_argument, "empty allocation lease");
    if (!detail::explicit_stream(stream))
      return failure(StatusCode::invalid_argument, "explicit nondefault CUDA stream required");

    int actual_device = -1;
    Status status =
        detail::stream_device(stream, cuda_memory(device()) ? device_id() : -1, actual_device);
    if (!is_ok(status)) {
      state_->pool->quarantine(state_->block, nullptr, stream, -1, status);
      return status;
    }
    Stream borrowed;
    status = Stream::borrow(stream, actual_device, borrowed);
    if (!is_ok(status)) {
      state_->pool->quarantine(state_->block, nullptr, stream, actual_device, status);
      return status;
    }
    return record_use(borrowed);
  }

  Status AllocationLease::wait_ready(const Stream& stream) const noexcept {
    if (!state_) return failure(StatusCode::invalid_argument, "empty allocation lease");
    if (!stream.valid()) return failure(StatusCode::invalid_argument, "empty readiness stream");
    if (cuda_memory(device()) && stream.device_id() != device_id())
      return failure(StatusCode::invalid_argument, "readiness stream belongs to another device");
    if (!state_->ready.valid()) return success();

    if (cuda_memory(device())) {
      // The ready event is recorded once, before the lease is published, so a
      // capturing stream may wait on it as an external event.
      detail::DeviceScope scope(device_id());
      if (!is_ok(scope.status())) return scope.status();
      cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
      Status status = cuda_status(cudaStreamIsCapturing(stream.handle(), &capture));
      if (!is_ok(status)) return status;
      if (capture == cudaStreamCaptureStatusActive)
        return cuda_status(
            cudaStreamWaitEvent(stream.handle(), state_->ready.handle(), cudaEventWaitExternal));
      if (capture == cudaStreamCaptureStatusInvalidated)
        return cuda_status(cudaErrorStreamCaptureInvalidated);
    }
    return state_->ready.wait(stream);
  }

  Status MemoryPool::create(const PoolOptions& options, MemoryPool& output) noexcept {
    switch (options.device) {
      case Device::host:
      case Device::host_pinned:
        if (options.device_id != -1)
          return failure(StatusCode::invalid_argument, "host pools require device ID -1");
        break;
      case Device::cuda:
      case Device::cuda_managed: {
        Status status = detail::validate_device(options.device_id);
        if (!is_ok(status)) return status;
        break;
      }
      default:
        return failure(StatusCode::invalid_argument, "unknown memory category");
    }
    if (options.budget_bytes > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
      return failure(StatusCode::invalid_argument, "memory budget exceeds signed byte range");

    try {
      auto state = std::make_shared<detail::PoolState>();
      state->options = options;
      if (cuda_memory(options.device)) {
        Status status = Stream::create(options.device_id, state->maintenance);
        if (!is_ok(status)) return status;
        detail::DeviceScope scope(options.device_id);
        if (!is_ok(scope.status())) return scope.status();

        if (options.device == Device::cuda) {
          int supported = 0;
          status = cuda_status(cudaDeviceGetAttribute(&supported,
                                                      cudaDevAttrMemoryPoolsSupported,
                                                      options.device_id));
          if (!is_ok(status)) return status;
          if (!supported)
            return failure(StatusCode::not_supported, "CUDA memory pools unsupported");

          // A private pool with a zero release threshold, so trim() returns memory.
          cudaMemPoolProps properties{};
          properties.allocType = cudaMemAllocationTypePinned;
          properties.handleTypes = cudaMemHandleTypeNone;
          properties.location.type = cudaMemLocationTypeDevice;
          properties.location.id = options.device_id;
          status = cuda_status(cudaMemPoolCreate(&state->cuda_pool, &properties));
          if (!is_ok(status)) return status;
          std::uint64_t threshold = 0;
          status = cuda_status(cudaMemPoolSetAttribute(state->cuda_pool,
                                                       cudaMemPoolAttrReleaseThreshold,
                                                       &threshold));
          if (!is_ok(status)) return status;
        }
      }

      MemoryPool value;
      value.state_ = std::move(state);
      value.raw_ = std::make_shared<detail::RawReservations>();
      output = std::move(value);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "memory pool owner allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "memory pool creation failed");
    }
  }

  Status MemoryPool::acquire(std::size_t bytes, AllocationLease& output) noexcept {
    return acquire(bytes, Stream{}, output);
  }

  Status MemoryPool::acquire(std::size_t bytes,
                             const Stream& stream,
                             AllocationLease& output) noexcept {
    if (!state_) return failure(StatusCode::invalid_argument, "empty memory pool");
    if (output.valid())
      return failure(StatusCode::invalid_argument, "allocation lease output is occupied");
    if (cuda_memory(device()) && (!stream.valid() || stream.device_id() != device_id()))
      return failure(StatusCode::invalid_argument,
                     "allocation requires a stream on the pool device");
    std::size_t capacity = 0;
    Status status = checked_capacity(bytes, capacity);
    if (!is_ok(status)) return status;

    std::lock_guard lock(state_->mutex);
    if (state_->closed) return failure(StatusCode::invalid_argument, "memory pool is closed");
    if (!is_ok(state_->fault)) return state_->fault;
    if (cuda_memory(device())) {
      detail::DeviceScope scope(device_id());
      if (!is_ok(scope.status())) return scope.status();
      cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
      status = cuda_status(cudaStreamIsCapturing(stream.handle(), &capture));
      if (!is_ok(status)) return status;
      if (capture == cudaStreamCaptureStatusActive)
        return failure(StatusCode::not_supported,
                       "allocation acquisition is setup outside capture");
      if (capture == cudaStreamCaptureStatusInvalidated)
        return cuda_status(cudaErrorStreamCaptureInvalidated);
    }
    status = state_->collect_locked();
    if (!is_ok(status)) return status;
    if (bytes == 0) return success();

    try {
      auto reservation = std::make_shared<detail::AllocationState>();
      reservation->pool = state_;
      reservation->requested = bytes;
      if (stream.valid()) {
        detail::Use use;
        status = make_use(stream, use);
        if (!is_ok(status)) return status;
        reservation->uses.push_back(std::move(use));
        status = Event::create(stream.device_id(), reservation->ready);
        if (!is_ok(status)) return status;
      }

      // Reuse a cached block of exactly this capacity before allocating a new one.
      detail::Block* block = nullptr;
      for (std::unique_ptr<detail::Block>& candidate : state_->blocks) {
        if (candidate->state == detail::BlockState::reusable && candidate->capacity == capacity) {
          block = candidate.get();
          break;
        }
      }
      if (!block) {
        if (capacity > state_->options.budget_bytes - state_->reserved)
          return failure(StatusCode::work_limit,
                         "memory budget is charged by leases, pending work or cache");
        auto storage = std::make_unique<detail::Block>();
        storage->capacity = capacity;
        state_->blocks.reserve(state_->blocks.size() + 1);
        // Charge the budget before allocating, under the same lock.
        state_->reserved += capacity;
        cudaError_t error = cudaSuccess;
        if (device() == Device::host) {
          storage->pointer = std::aligned_alloc(256, capacity);
          if (!storage->pointer) error = cudaErrorMemoryAllocation;
        } else if (device() == Device::host_pinned) {
          error = cudaHostAlloc(&storage->pointer, capacity, cudaHostAllocDefault);
        } else {
          detail::DeviceScope scope(device_id());
          if (!is_ok(scope.status())) {
            state_->reserved -= capacity;
            return scope.status();
          }
          if (device() == Device::cuda)
            error = cudaMallocFromPoolAsync(&storage->pointer,
                                            capacity,
                                            state_->cuda_pool,
                                            stream.handle());
          else
            error = cudaMallocManaged(&storage->pointer, capacity, cudaMemAttachGlobal);
        }
        if (error != cudaSuccess) {
          state_->reserved -= capacity;
          return cuda_status(error);
        }
        block = storage.get();
        state_->blocks.push_back(std::move(storage));
      }

      if (stream.valid()) {
        status = reservation->ready.record(stream);
        if (!is_ok(status)) {
          block->uses = std::move(reservation->uses);
          block->state = detail::BlockState::quarantined;
          state_->fault = status;
          return status;
        }
      }
      if (reinterpret_cast<std::uintptr_t>(block->pointer) % 256 != 0) {
        block->uses = std::move(reservation->uses);
        block->state = detail::BlockState::quarantined;
        state_->fault = failure(StatusCode::internal, "allocator returned unaligned storage");
        return state_->fault;
      }

      block->state = detail::BlockState::leased;
      reservation->block = block;
      output.state_ = std::move(reservation);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "allocation reservation metadata failed");
    } catch (...) {
      return failure(StatusCode::internal, "memory reservation failed");
    }
  }

  Status MemoryPool::collect() noexcept {
    if (!state_) return failure(StatusCode::invalid_argument, "empty memory pool");
    std::lock_guard lock(state_->mutex);
    return state_->collect_locked();
  }

  Status MemoryPool::trim() noexcept {
    if (!state_) return failure(StatusCode::invalid_argument, "empty memory pool");
    std::lock_guard lock(state_->mutex);
    Status status = state_->collect_locked();
    if (!is_ok(status)) return status;

    // Free every reusable block, wait for queued CUDA frees, then drop the
    // freed blocks and their budget charge.
    auto trim_locked = [&]() noexcept -> Status {
      for (std::unique_ptr<detail::Block>& block : state_->blocks) {
        if (block->state != detail::BlockState::reusable) continue;
        Status result = state_->free_block(*block);
        if (!is_ok(result)) {
          state_->fault = result;
          block->state = detail::BlockState::quarantined;
          return result;
        }
      }

      if (device() == Device::cuda) {
        Status result = state_->maintenance.synchronize();
        if (!is_ok(result)) {
          state_->fault = result;
          for (std::unique_ptr<detail::Block>& block : state_->blocks) {
            if (block->state == detail::BlockState::reusable && !block->pointer)
              block->state = detail::BlockState::quarantined;
          }
          return result;
        }
      }

      for (auto it = state_->blocks.begin(); it != state_->blocks.end();) {
        if ((*it)->state == detail::BlockState::reusable && !(*it)->pointer) {
          state_->reserved -= (*it)->capacity;
          it = state_->blocks.erase(it);
        } else
          ++it;
      }
      if (device() == Device::cuda) return cuda_status(cudaMemPoolTrimTo(state_->cuda_pool, 0));
      return success();
    };

    if (cuda_memory(device())) {
      detail::DeviceScope scope(device_id());
      if (!is_ok(scope.status())) return scope.status();
      return trim_locked();
    }
    return trim_locked();
  }

  Status MemoryPool::close() noexcept {
    if (!state_) return failure(StatusCode::invalid_argument, "empty memory pool");
    std::lock_guard lock(state_->mutex);
    state_->closed = true;
    return success();
  }

  Status MemoryPool::drain() noexcept {
    if (!state_) return failure(StatusCode::invalid_argument, "empty memory pool");
    std::lock_guard lock(state_->mutex);
    for (const std::unique_ptr<detail::Block>& block : state_->blocks)
      if (block->state == detail::BlockState::leased)
        return failure(StatusCode::work_limit, "cannot drain while allocation leases remain");

    for (const std::unique_ptr<detail::Block>& block : state_->blocks) {
      if (block->state == detail::BlockState::reusable) continue;
      for (const detail::Use& use : block->uses) {
        Status status = use.stream.synchronize();
        if (!is_ok(status)) {
          state_->fault = status;
          return status;
        }
      }
      Status status = state_->synchronize_emergency(*block);
      if (!is_ok(status)) return status;
    }
    return state_->collect_locked();
  }

  PoolStats MemoryPool::stats() const noexcept {
    PoolStats result;
    if (!state_ || !raw_) return result;
    std::lock_guard raw_lock(raw_->mutex);
    std::lock_guard lock(state_->mutex);

    result.budget_bytes = state_->options.budget_bytes;
    result.reserved_bytes = state_->reserved;
    for (const std::unique_ptr<detail::Block>& block : state_->blocks) {
      if (block->quarantine_on_release) {
        result.quarantined_bytes += block->capacity;
        if (block->state == detail::BlockState::leased) ++result.live_allocations;
        continue;
      }
      switch (block->state) {
        case detail::BlockState::leased:
          result.leased_bytes += block->capacity;
          ++result.live_allocations;
          break;
        case detail::BlockState::pending:
          result.pending_bytes += block->capacity;
          break;
        case detail::BlockState::reusable:
          result.reusable_bytes += block->capacity;
          break;
        case detail::BlockState::quarantined:
          result.quarantined_bytes += block->capacity;
          break;
      }
    }

    // CUDA pool counters are queried only while no CUDA fault is recorded.
    if (!is_ok(state_->fault) || raw_->status.code == StatusCode::cuda_error) return result;
    if (state_->cuda_pool) {
      detail::DeviceScope scope(device_id());
      if (!is_ok(scope.status())) {
        if (is_ok(state_->fault)) state_->fault = scope.status();
        return result;
      }
      Status reserved_status =
          cuda_status(cudaMemPoolGetAttribute(state_->cuda_pool,
                                              cudaMemPoolAttrReservedMemCurrent,
                                              &result.cuda_reserved_bytes));
      if (!is_ok(reserved_status)) {
        if (is_ok(state_->fault)) state_->fault = reserved_status;
        return result;
      }
      Status used_status = cuda_status(cudaMemPoolGetAttribute(state_->cuda_pool,
                                                               cudaMemPoolAttrUsedMemCurrent,
                                                               &result.cuda_used_bytes));
      if (!is_ok(used_status)) {
        if (is_ok(state_->fault)) state_->fault = used_status;
        return result;
      }
      result.cuda_stats_valid = true;
    }
    return result;
  }

  Device MemoryPool::device() const noexcept {
    return state_ ? state_->options.device : Device::host;
  }

  int MemoryPool::device_id() const noexcept { return state_ ? state_->options.device_id : -1; }

  void* MemoryPool::allocate(std::size_t bytes, cudaStream_t stream) noexcept {
    if (!raw_ || !state_) return nullptr;
    std::lock_guard lock(raw_->mutex);
    // A CUDA error is sticky for the raw interface.
    if (raw_->status.code == StatusCode::cuda_error) return nullptr;

    AllocationLease lease;
    Stream borrowed;
    Status result = success();
    if (stream) {
      int actual_device = -1;
      result =
          detail::stream_device(stream, cuda_memory(device()) ? device_id() : -1, actual_device);
      if (is_ok(result)) result = Stream::borrow(stream, actual_device, borrowed);
    }
    if (is_ok(result)) result = acquire(bytes, borrowed, lease);
    raw_->status = result;
    if (!is_ok(result) || !lease.valid()) return nullptr;

    try {
      void* pointer = lease.data();
      raw_->leases.emplace(pointer, detail::RawReservations::Reservation{lease, bytes});
      return pointer;
    } catch (const std::bad_alloc&) {
      raw_->status =
          failure(StatusCode::out_of_memory, "raw allocation reservation metadata failed");
    } catch (...) {
      raw_->status = failure(StatusCode::internal, "raw allocation reservation failed");
    }
    return nullptr;
  }

  void MemoryPool::deallocate(void* pointer, std::size_t bytes, cudaStream_t stream) noexcept {
    if (!raw_) return;
    std::lock_guard lock(raw_->mutex);
    if (raw_->status.code == StatusCode::cuda_error) return;
    auto it = raw_->leases.find(pointer);
    if (it == raw_->leases.end() || bytes != it->second.bytes) {
      raw_->status =
          failure(StatusCode::invalid_argument, "raw release pointer or byte count mismatch");
      return;
    }

    if (stream) {
      Status result = it->second.lease.record_use(stream);
      if (!is_ok(result)) {
        raw_->status = result;
        return;
      }
    } else if (cuda_memory(device())) {
      raw_->status =
          failure(StatusCode::invalid_argument, "raw CUDA release needs a nondefault stream");
      return;
    }
    raw_->leases.erase(it);
    raw_->status = success();
  }

  Status MemoryPool::last_status() const noexcept {
    if (!state_ || !raw_) return failure(StatusCode::invalid_argument, "empty memory pool");
    std::lock_guard raw_lock(raw_->mutex);
    std::lock_guard lock(state_->mutex);
    // A CUDA error outranks any other recorded status.
    if (raw_->status.code == StatusCode::cuda_error) return raw_->status;
    if (state_->fault.code == StatusCode::cuda_error) return state_->fault;
    return is_ok(raw_->status) ? state_->fault : raw_->status;
  }
}  // namespace curf
