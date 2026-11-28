// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Owned pinned host memory, CUDA events and streams for the tracers and the mesh
 *        carrier stage helpers.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <curf/core/status.hpp>
#include <memory>

namespace curf::complex_scene {

  struct PinnedFree {
    void operator()(void* pointer) const noexcept { cudaFreeHost(pointer); }
  };

  // Page-locked host memory, freed with cudaFreeHost.
  using PinnedBuffer = std::unique_ptr<void, PinnedFree>;

  inline Status allocate_pinned(std::size_t bytes, PinnedBuffer& buffer) noexcept {
    void* pointer = nullptr;
    const Status status = cuda_status(cudaMallocHost(&pointer, bytes == 0 ? 1 : bytes));
    buffer.reset(pointer);
    return status;
  }

  // An owned CUDA event without timing.
  class CudaEvent {
    cudaEvent_t event_ = nullptr;

   public:
    CudaEvent() = default;
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    ~CudaEvent() {
      if (event_) cudaEventDestroy(event_);
    }

    Status create() noexcept {
      return cuda_status(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming));
    }
    cudaEvent_t get() const noexcept { return event_; }
  };

  // An owned non-blocking CUDA stream; destruction waits for its work.
  class CudaStream {
    cudaStream_t stream_ = nullptr;

   public:
    CudaStream() = default;
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    ~CudaStream() {
      if (stream_) {
        cudaStreamSynchronize(stream_);
        cudaStreamDestroy(stream_);
      }
    }

    Status create() noexcept {
      return cuda_status(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }
    cudaStream_t get() const noexcept { return stream_; }
  };

}  // namespace curf::complex_scene
