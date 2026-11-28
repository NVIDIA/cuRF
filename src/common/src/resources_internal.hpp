// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Private helpers shared by the stream, event and allocator sources.
 */
#pragma once

#include <curf/core/diagnostics.hpp>

namespace curf::detail {
  inline Status validate_device(int device) noexcept {
    if (device < 0) return failure(StatusCode::invalid_argument, "negative CUDA device ID");
    int count = 0;
    Status result = cuda_status(cudaGetDeviceCount(&count));
    if (!is_ok(result)) return result;
    if (device >= count)
      return failure(StatusCode::invalid_argument, "CUDA device ID out of range");
    return success();
  }

  // Makes `device` current for the scope and restores the previous device on exit.
  // Check status() before issuing CUDA work.
  class DeviceScope {
   public:
    explicit DeviceScope(int device) noexcept {
      result_ = cuda_status(cudaGetDevice(&previous_));
      if (is_ok(result_) && previous_ != device) {
        result_ = cuda_status(cudaSetDevice(device));
        changed_ = is_ok(result_);
      }
    }

    ~DeviceScope() noexcept {
      if (changed_) {
        cudaError_t error = cudaSetDevice(previous_);
        if (error != cudaSuccess) log(LogLevel::error, cudaGetErrorString(error));
      }
    }
    Status status() const noexcept { return result_; }

   private:
    int previous_ = -1;
    bool changed_ = false;
    Status result_ = success();
  };

  // True unless the stream is null, legacy default or per-thread default.
  inline bool explicit_stream(cudaStream_t stream) noexcept {
    return stream != nullptr && stream != cudaStreamLegacy && stream != cudaStreamPerThread;
  }

  // The device of an explicit stream. A stream under capture is not asked: cudaStreamGetDevice
  // is refused there by some drivers (seen with 595.91), which also invalidates the capture.
  // Such a stream is taken to be on `assumed`, or on the current device when `assumed` is
  // negative, so its device is not verified while it captures.
  inline Status stream_device(cudaStream_t stream, int assumed, int& device) noexcept {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    Status status = cuda_status(cudaStreamIsCapturing(stream, &capture));
    if (!is_ok(status)) return status;
    if (capture == cudaStreamCaptureStatusInvalidated)
      return cuda_status(cudaErrorStreamCaptureInvalidated);
    if (capture == cudaStreamCaptureStatusActive) {
      if (assumed < 0) return cuda_status(cudaGetDevice(&device));
      device = assumed;
      return success();
    }
    return cuda_status(cudaStreamGetDevice(stream, &device));
  }

  // Logs a failure that cannot be returned, for example from a destructor.
  inline void report(Status status) noexcept {
    if (!is_ok(status)) log(LogLevel::error, status.message);
  }
}  // namespace curf::detail
