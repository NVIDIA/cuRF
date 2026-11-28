// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Owning wrappers for CUDA streams and events, and multi-stream completions.
 *
 * Every call selects the object's device for its duration and reports CUDA
 * failures as Status values. Destruction never waits on the host.
 */
#include <curf/core/completion.hpp>
#include <mutex>
#include <new>

#include "resources_internal.hpp"

namespace curf::detail {
  struct StreamState {
    cudaStream_t handle = nullptr;
    int device = -1;
    bool owning = false;

    ~StreamState() noexcept {
      if (!owning || !handle) return;
      DeviceScope scope(device);
      if (!is_ok(scope.status())) {
        report(scope.status());
        return;
      }
      // CUDA keeps the stream alive until its queued work completes.
      report(cuda_status(cudaStreamDestroy(handle)));
    }
  };

  struct EventState {
    cudaEvent_t handle = nullptr;
    int device = -1;
    bool recorded = false;
    // A failed re-record leaves the fence unknown, so the error sticks.
    cudaError_t reuse_error = cudaSuccess;
    // Keeps the recorded stream alive while the event is in flight.
    Stream stream;
    mutable std::mutex mutex;

    ~EventState() noexcept {
      if (!handle) return;
      DeviceScope scope(device);
      if (!is_ok(scope.status())) {
        report(scope.status());
        return;
      }
      // CUDA defers destruction of an in-flight event.
      report(cuda_status(cudaEventDestroy(handle)));
    }
  };
}  // namespace curf::detail

namespace curf {
  Status Stream::create(int device_id, Stream& output) noexcept {
    Status result = detail::validate_device(device_id);
    if (!is_ok(result)) return result;
    detail::DeviceScope scope(device_id);
    if (!is_ok(scope.status())) return scope.status();

    try {
      auto state = std::make_shared<detail::StreamState>();
      state->device = device_id;
      result = cuda_status(cudaStreamCreateWithFlags(&state->handle, cudaStreamNonBlocking));
      if (!is_ok(result)) return result;
      state->owning = true;
      Stream value;
      value.state_ = std::move(state);
      output = std::move(value);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "stream owner allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "stream creation failed");
    }
  }

  Status Stream::borrow(cudaStream_t stream, int device_id, Stream& output) noexcept {
    if (!detail::explicit_stream(stream))
      return failure(StatusCode::invalid_argument, "explicit nondefault CUDA stream required");
    Status result = detail::validate_device(device_id);
    if (!is_ok(result)) return result;
    int actual_device = -1;
    result = detail::stream_device(stream, device_id, actual_device);
    if (!is_ok(result)) return result;
    if (actual_device != device_id)
      return failure(StatusCode::invalid_argument, "CUDA stream belongs to another device");

    try {
      auto state = std::make_shared<detail::StreamState>();
      state->handle = stream;
      state->device = device_id;
      Stream value;
      value.state_ = std::move(state);
      output = std::move(value);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "borrowed stream owner allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "borrowed stream creation failed");
    }
  }

  cudaStream_t Stream::handle() const noexcept { return state_ ? state_->handle : nullptr; }

  int Stream::device_id() const noexcept { return state_ ? state_->device : -1; }

  bool Stream::owns_handle() const noexcept { return state_ && state_->owning; }

  Status Stream::synchronize() const noexcept {
    if (!valid()) return failure(StatusCode::invalid_argument, "empty stream");
    detail::DeviceScope scope(device_id());
    if (!is_ok(scope.status())) return scope.status();
    return cuda_status(cudaStreamSynchronize(handle()));
  }

  Status Event::create(int device_id, Event& output) noexcept {
    Status result = detail::validate_device(device_id);
    if (!is_ok(result)) return result;
    detail::DeviceScope scope(device_id);
    if (!is_ok(scope.status())) return scope.status();

    try {
      auto state = std::make_shared<detail::EventState>();
      state->device = device_id;
      result = cuda_status(cudaEventCreateWithFlags(&state->handle, cudaEventDisableTiming));
      if (!is_ok(result)) return result;
      Event value;
      value.state_ = std::move(state);
      output = std::move(value);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "event owner allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "event creation failed");
    }
  }

  Status Event::record(const Stream& stream) noexcept {
    if (!valid() || !stream.valid() || stream.device_id() != state_->device)
      return failure(StatusCode::invalid_argument, "event and stream must share a CUDA device");
    std::lock_guard lock(state_->mutex);
    if (state_->reuse_error != cudaSuccess) return cuda_status(state_->reuse_error);
    if (state_->recorded) return failure(StatusCode::invalid_argument, "event is already recorded");

    detail::DeviceScope scope(state_->device);
    if (!is_ok(scope.status())) return scope.status();
    state_->stream = stream;
    Status result = cuda_status(cudaEventRecord(state_->handle, stream.handle()));
    if (is_ok(result)) state_->recorded = true;
    return result;
  }

  Status Event::record_after_completion(const Stream& stream) noexcept {
    if (!valid() || !stream.valid() || stream.device_id() != state_->device)
      return failure(StatusCode::invalid_argument, "event and stream must share a CUDA device");
    std::lock_guard lock(state_->mutex);
    if (state_->reuse_error != cudaSuccess) return cuda_status(state_->reuse_error);
    if (state_.use_count() != 1)
      return failure(StatusCode::work_limit, "event generation still has another owner");

    detail::DeviceScope scope(state_->device);
    if (!is_ok(scope.status())) return scope.status();
    if (state_->recorded) {
      const cudaError_t pending = cudaEventQuery(state_->handle);
      if (pending == cudaErrorNotReady)
        return failure(StatusCode::work_limit, "event generation still has pending work");
      if (pending != cudaSuccess) {
        state_->reuse_error = pending;
        return cuda_status(pending);
      }
    }

    state_->stream = stream;
    const cudaError_t result = cudaEventRecord(state_->handle, stream.handle());
    if (result != cudaSuccess) {
      state_->reuse_error = result;
      return cuda_status(result);
    }
    state_->recorded = true;
    return success();
  }

  Status Event::query(bool& complete) const noexcept {
    complete = false;
    if (!valid()) return failure(StatusCode::invalid_argument, "empty event");
    std::lock_guard lock(state_->mutex);
    if (state_->reuse_error != cudaSuccess) return cuda_status(state_->reuse_error);
    if (!state_->recorded) return failure(StatusCode::invalid_argument, "event is not recorded");

    detail::DeviceScope scope(state_->device);
    if (!is_ok(scope.status())) return scope.status();
    cudaError_t result = cudaEventQuery(state_->handle);
    if (result == cudaErrorNotReady) return success();
    if (result != cudaSuccess) return cuda_status(result);
    complete = true;
    return success();
  }

  Status Event::wait(const Stream& stream) const noexcept {
    if (!valid() || !stream.valid() || stream.device_id() != state_->device)
      return failure(StatusCode::invalid_argument, "event wait requires the same CUDA device");
    std::lock_guard lock(state_->mutex);
    if (state_->reuse_error != cudaSuccess) return cuda_status(state_->reuse_error);
    if (!state_->recorded) return failure(StatusCode::invalid_argument, "event is not recorded");

    detail::DeviceScope scope(state_->device);
    if (!is_ok(scope.status())) return scope.status();
    return cuda_status(cudaStreamWaitEvent(stream.handle(), state_->handle, 0));
  }

  Status Event::synchronize() const noexcept {
    if (!valid()) return failure(StatusCode::invalid_argument, "empty event");
    std::lock_guard lock(state_->mutex);
    if (state_->reuse_error != cudaSuccess) return cuda_status(state_->reuse_error);
    if (!state_->recorded) return failure(StatusCode::invalid_argument, "event is not recorded");

    detail::DeviceScope scope(state_->device);
    if (!is_ok(scope.status())) return scope.status();
    return cuda_status(cudaEventSynchronize(state_->handle));
  }

  cudaEvent_t Event::handle() const noexcept { return state_ ? state_->handle : nullptr; }

  Status Completion::record(std::span<const Stream> streams, Completion& output) noexcept {
    try {
      Completion value;
      value.events_.reserve(streams.size());
      for (const Stream& stream : streams) {
        Event event;
        Status result = Event::create(stream.device_id(), event);
        if (!is_ok(result)) return result;
        result = event.record(stream);
        if (!is_ok(result)) return result;
        value.events_.push_back(std::move(event));
      }
      output = std::move(value);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "completion allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "completion creation failed");
    }
  }

  Status Completion::query(bool& complete) const noexcept {
    complete = false;
    for (const Event& event : events_) {
      bool ready = false;
      Status result = event.query(ready);
      if (!is_ok(result)) return result;
      if (!ready) return success();
    }
    complete = true;
    return success();
  }

  Status Completion::wait(const Stream& stream) const noexcept {
    for (const Event& event : events_) {
      Status result = event.wait(stream);
      if (!is_ok(result)) return result;
    }
    return success();
  }

  Status Completion::synchronize() const noexcept {
    for (const Event& event : events_) {
      Status result = event.synchronize();
      if (!is_ok(result)) return result;
    }
    return success();
  }
}  // namespace curf
