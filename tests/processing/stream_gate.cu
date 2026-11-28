// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <cuda/atomic>
#include <memory>
#include <stdexcept>

#include "tests/processing/stream_gate.hpp"

namespace curf_test {
  namespace {

    void checked(cudaError_t status) {
      if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }

    /// @brief Consume no application data or SM-wide barrier while waiting for the host's release.
    __global__ void wait_for_release(std::uint32_t* flag) {
      cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system> value(*flag);
      while (value.load(cuda::memory_order_acquire) == 0) __nanosleep(100);
    }

  }  // namespace

  GpuStreamGate::GpuStreamGate(cudaStream_t stream) : stream_(stream) {
    checked(cudaHostAlloc(reinterpret_cast<void**>(&flag_), sizeof(*flag_), cudaHostAllocMapped));
    std::construct_at(flag_, 0U);
    try {
      std::uint32_t* device = nullptr;
      checked(cudaHostGetDevicePointer(reinterpret_cast<void**>(&device), flag_, 0));
      wait_for_release<<<1, 1, 0, stream_>>>(device);
      checked(cudaGetLastError());
    } catch (...) {
      release();
      if (cudaStreamSynchronize(stream_) == cudaSuccess) static_cast<void>(cudaFreeHost(flag_));
      throw;
    }
  }

  GpuStreamGate::~GpuStreamGate() {
    release();
    if (cudaStreamSynchronize(stream_) == cudaSuccess) {
      std::destroy_at(flag_);
      static_cast<void>(cudaFreeHost(flag_));
    }
  }

  void GpuStreamGate::release() noexcept {
    cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system>(*flag_).store(
        1,
        cuda::memory_order_release);
  }

}  // namespace curf_test
