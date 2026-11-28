// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Fixed set of owning CUDA streams handed out as leases.
 *
 * Releasing a lease records a tail event; the stream becomes available again
 * once collect() sees that event complete. A failed record quarantines it.
 */
#include <curf/core/stream_pool.hpp>
#include <mutex>
#include <new>
#include <vector>

#include "resources_internal.hpp"

namespace curf::detail {
  struct StreamPoolState {
    struct Entry {
      Stream stream;
      Event tail;
      bool leased = false;
      bool pending = false;
      bool quarantined = false;
    };
    std::vector<Entry> entries;
    mutable std::mutex mutex;

    // Caller holds the mutex.
    Status collect_locked() noexcept {
      Status result = success();
      for (Entry& entry : entries) {
        if (entry.quarantined) {
          result = failure(StatusCode::cuda_error, "stream completion failed; stream quarantined");
        } else if (entry.pending) {
          bool complete = false;
          Status status = entry.tail.query(complete);
          if (!is_ok(status)) {
            entry.quarantined = true;
            result = status;
          } else if (complete) {
            entry.pending = false;
            entry.tail.reset();
          }
        }
      }
      return result;
    }

    void release(std::size_t index) noexcept {
      std::lock_guard lock(mutex);
      Entry& entry = entries[index];
      Status status = entry.tail.record(entry.stream);
      entry.leased = false;
      entry.pending = is_ok(status);
      if (!is_ok(status)) {
        entry.quarantined = true;
        report(status);
      }
    }
  };

  // Shared by all copies of one StreamLease; destruction releases the entry.
  struct StreamReservation {
    std::shared_ptr<StreamPoolState> pool;
    std::size_t index = 0;
    bool armed = false;

    ~StreamReservation() noexcept {
      if (armed) pool->release(index);
    }
  };
}  // namespace curf::detail

namespace curf {
  Stream StreamLease::stream() const noexcept {
    return state_ ? state_->pool->entries[state_->index].stream : Stream{};
  }

  Status StreamPool::create(int device_id, std::size_t capacity, StreamPool& output) noexcept {
    if (capacity == 0) return failure(StatusCode::invalid_argument, "stream pool capacity is zero");

    try {
      auto state = std::make_shared<detail::StreamPoolState>();
      state->entries.resize(capacity);
      for (detail::StreamPoolState::Entry& entry : state->entries) {
        Status result = Stream::create(device_id, entry.stream);
        if (!is_ok(result)) return result;
      }
      StreamPool value;
      value.state_ = std::move(state);
      output = std::move(value);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "stream pool allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "stream pool creation failed");
    }
  }

  Status StreamPool::acquire(StreamLease& output) noexcept {
    if (!state_) return failure(StatusCode::invalid_argument, "empty stream pool");
    // Overwriting a valid output would release its lease under the pool lock.
    if (output.valid())
      return failure(StatusCode::invalid_argument, "stream lease output is occupied");
    std::lock_guard lock(state_->mutex);
    Status status = state_->collect_locked();
    if (!is_ok(status)) return status;

    try {
      for (std::size_t index = 0; index < state_->entries.size(); ++index) {
        detail::StreamPoolState::Entry& entry = state_->entries[index];
        if (entry.leased || entry.pending || entry.quarantined) continue;
        auto reservation = std::make_shared<detail::StreamReservation>();
        Event tail;
        status = Event::create(entry.stream.device_id(), tail);
        if (!is_ok(status)) return status;
        reservation->pool = state_;
        reservation->index = index;
        entry.tail = std::move(tail);
        entry.leased = true;
        reservation->armed = true;
        output.state_ = std::move(reservation);
        return success();
      }
      return failure(StatusCode::work_limit, "all stream pool entries are leased or pending");
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "stream lease allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "stream reservation failed");
    }
  }

  Status StreamPool::collect() noexcept {
    if (!state_) return failure(StatusCode::invalid_argument, "empty stream pool");
    std::lock_guard lock(state_->mutex);
    return state_->collect_locked();
  }

  std::size_t StreamPool::capacity() const noexcept { return state_ ? state_->entries.size() : 0; }

  std::size_t StreamPool::leased() const noexcept {
    if (!state_) return 0;
    std::lock_guard lock(state_->mutex);
    std::size_t result = 0;
    for (const detail::StreamPoolState::Entry& entry : state_->entries)
      if (entry.leased) ++result;
    return result;
  }
}  // namespace curf
