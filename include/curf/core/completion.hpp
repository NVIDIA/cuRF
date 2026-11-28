// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Device-bound CUDA stream and event handles, and completions over several streams.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <curf/core/status.hpp>
#include <memory>
#include <span>
#include <vector>

namespace curf {
  namespace detail {
    struct StreamState;
    struct EventState;
  }  // namespace detail

  /**
   * Device-bound CUDA stream handle. Copies share one stream; the last copy of
   * an owning handle destroys the stream. A borrowed raw stream must outlive
   * every recorded use.
   */
  class CURF_CORE_EXPORT Stream {
   public:
    Stream() noexcept = default;
    /**
     * Creates an owning nonblocking stream on logical device `device_id`. A
     * negative or out-of-range device is invalid_argument.
     */
    static Status create(int device_id, Stream& output) noexcept;
    /**
     * Wraps a caller-owned stream without taking ownership. The null, legacy
     * and per-thread default streams, an invalid device or a stream on another
     * device are invalid_argument. The device of a stream under capture is not
     * checked.
     */
    static Status borrow(cudaStream_t stream, int device_id, Stream& output) noexcept;
    /** Raw handle, or null for an empty Stream. */
    cudaStream_t handle() const noexcept;
    /** Logical device, or -1 for an empty Stream. */
    int device_id() const noexcept;
    /** True unless this Stream is empty. */
    bool valid() const noexcept { return static_cast<bool>(state_); }
    /** True when this handle created the stream and destroys it. */
    bool owns_handle() const noexcept;
    /** Host wait for all queued work; an empty Stream is invalid_argument. */
    Status synchronize() const noexcept;
    /** Drops this copy's share. */
    void reset() noexcept { state_.reset(); }

   private:
    std::shared_ptr<detail::StreamState> state_;
    friend class Event;
  };

  /**
   * CUDA event used as a one-shot fence. An event is recorded once; copies
   * share that fence. Calls on one Event are internally locked. Every call
   * below on an empty event, an empty stream or a stream on another device is
   * invalid_argument, as is a query or wait before the event is recorded.
   */
  class CURF_CORE_EXPORT Event {
   public:
    Event() noexcept = default;
    /** Creates a timing-disabled event on logical device `device_id`. */
    static Status create(int device_id, Event& output) noexcept;
    /** Records the fence on `stream`; a second record is invalid_argument. */
    Status record(const Stream& stream) noexcept;

    /**
     * Re-records this event without allocating. Requires that this is the only
     * Event copy and its previous record has completed; otherwise returns
     * work_limit and leaves the fence unchanged. Serialize with copying,
     * reset, assignment and record on this Event. A CUDA record failure is
     * sticky. Users of handle() keep an Event copy while they need the fence.
     */
    Status record_after_completion(const Stream& stream) noexcept;
    /** Sets `complete` without waiting; false on any error. */
    Status query(bool& complete) const noexcept;
    /** Makes `stream` wait for the fence on the device. */
    Status wait(const Stream& stream) const noexcept;
    /** Host wait for the fence. */
    Status synchronize() const noexcept;
    /** Raw handle, or null for an empty Event. */
    cudaEvent_t handle() const noexcept;
    /** True unless this Event is empty. */
    bool valid() const noexcept { return static_cast<bool>(state_); }
    /** Drops this copy's share. */
    void reset() noexcept { state_.reset(); }

   private:
    std::shared_ptr<detail::EventState> state_;
  };

  /**
   * Snapshot of several streams' progress: one event per stream, recorded
   * after the work to protect. Nothing waits on the host implicitly. An empty
   * Completion is complete.
   */
  class CURF_CORE_EXPORT Completion {
   public:
    /** Records one new event on each of `streams`; `output` is unchanged on failure. */
    static Status record(std::span<const Stream> streams, Completion& output) noexcept;
    /** Sets `complete` when every event has completed; never waits. */
    Status query(bool& complete) const noexcept;
    /** Makes `stream` wait for every event; each must be on the stream's device. */
    Status wait(const Stream& stream) const noexcept;
    /** Host wait for every event. */
    Status synchronize() const noexcept;
    /** True when no stream was recorded. */
    bool empty() const noexcept { return events_.empty(); }

   private:
    std::vector<Event> events_;
  };
}  // namespace curf
