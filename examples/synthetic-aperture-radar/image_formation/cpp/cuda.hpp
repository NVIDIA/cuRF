// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_EXAMPLES_IMAGE_FORMATION_CPP_CUDA_HPP_
#define CURF_EXAMPLES_IMAGE_FORMATION_CPP_CUDA_HPP_

#include <cuda_runtime_api.h>

#include <cstdio>
#include <exception>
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

  /**
   * @brief Complete outstanding work before tensors/exports unwind on this stream.
   * @details Declare after every payload/export owner and before the first asynchronous call.
   * wait() reports ordinary completion errors. If completion remains impossible during unwinding,
   * termination prevents releasing storage still borrowed by unresolved GPU work.
   */
  class Completion {
   public:
    explicit Completion(cudaStream_t stream) noexcept : stream_(stream) {}

    ~Completion() {
      if (!complete_) {
        const auto status = cudaStreamSynchronize(stream_);
        if (status != cudaSuccess) {
          std::fprintf(stderr,
                       "Cannot complete GPU work before releasing tensors: %s\n",
                       cudaGetErrorString(status));
          std::terminate();
        }
      }
    }

    Completion(const Completion&) = delete;
    Completion& operator=(const Completion&) = delete;

    /// @brief Establish the explicit host-observation boundary; no later submissions are allowed.
    void wait() {
      check(cudaStreamSynchronize(stream_));
      complete_ = true;
    }

   private:
    cudaStream_t stream_;
    bool complete_ = false;
  };
}  // namespace curf_example
#endif  // CURF_EXAMPLES_IMAGE_FORMATION_CPP_CUDA_HPP_
