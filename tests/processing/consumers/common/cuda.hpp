// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_TESTS_CONSUMERS_COMMON_CUDA_HPP_
#define CURF_TESTS_CONSUMERS_COMMON_CUDA_HPP_

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>
#include <stdexcept>

namespace curf_example {

  /// @brief Observe CUDA failures at the application's chosen submission/completion boundary.
  inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }

  /// @brief Application-owned explicit stream; payload owners must retire before this value.
  struct Stream {
    cudaStream_t value{};

    Stream() { check(cudaStreamCreate(&value)); }

    ~Stream() {
      if (cudaStreamSynchronize(value) == cudaSuccess) static_cast<void>(cudaStreamDestroy(value));
    }

    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
  };

  /// @brief Application-owned managed payload for a readable small example, not a library tensor.
  /// Teardown waits for its explicit stream; ordinary workflow operations remain ordered on it.
  template <typename T>
  class Buffer {
   public:
    Buffer(std::size_t count, cudaStream_t stream) : count_(count), stream_(stream) {
      check(cudaMallocManaged(reinterpret_cast<void**>(&data_), count * sizeof(T)));
      for (std::size_t i = 0; i < count; ++i) std::construct_at(data_ + i);
    }

    ~Buffer() {
      if (cudaStreamSynchronize(stream_) == cudaSuccess) {
        std::destroy_n(data_, count_);
        static_cast<void>(cudaFree(data_));
      }
    }

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    T* data() const { return data_; }

    T& operator[](std::size_t i) { return data_[i]; }

   private:
    T* data_ = nullptr;
    std::size_t count_;
    cudaStream_t stream_;
  };
}  // namespace curf_example
#endif  // CURF_TESTS_CONSUMERS_COMMON_CUDA_HPP_
