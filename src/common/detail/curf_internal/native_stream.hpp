// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <curf/core/completion.hpp>

namespace curf::internal {
  inline Status require_owning_stream(const Stream& stream, int device) noexcept {
    if (!stream.valid() || !stream.owns_handle() || !stream.handle() || device < 0 ||
        stream.handle() == cudaStreamLegacy || stream.handle() == cudaStreamPerThread ||
        stream.device_id() != device)
      return invalid("An owning nondefault CUDA stream on the selected device is required");
    return success();
  }

  inline Status require_current_device(int device) noexcept {
    int current = -1;
    const Status status = cuda_status(cudaGetDevice(&current));
    if (!is_ok(status)) return status;
    return current == device ? success() : invalid("The current CUDA device differs");
  }

  inline Status require_current_stream_device(const Stream& stream) noexcept {
    if (!stream.valid() || !stream.handle()) return invalid("A CUDA stream is required");
    const Status status = require_current_device(stream.device_id());
    if (!is_ok(status)) return status;
    int actual = -1;
    const Status queried = cuda_status(cudaStreamGetDevice(stream.handle(), &actual));
    if (!is_ok(queried)) return queried;
    return actual == stream.device_id() ? success() : invalid("The CUDA stream device differs");
  }

  // Active capture is a retryable refusal. Invalidated capture is a CUDA fault.
  inline Status refuse_capture(const Stream& stream, bool& active) noexcept {
    active = false;
    if (!stream.valid() || !stream.handle()) return invalid("A CUDA stream is required");
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    const Status status = cuda_status(cudaStreamIsCapturing(stream.handle(), &capture));
    if (!is_ok(status)) return status;
    active = capture == cudaStreamCaptureStatusActive;
    if (active) return unsupported("This DSP operation does not support CUDA stream capture");
    if (capture == cudaStreamCaptureStatusInvalidated)
      return cuda_status(cudaErrorStreamCaptureInvalidated);
    return success();
  }

  inline Status refuse_capture(const Stream& stream) noexcept {
    bool active = false;
    return refuse_capture(stream, active);
  }
}  // namespace curf::internal
