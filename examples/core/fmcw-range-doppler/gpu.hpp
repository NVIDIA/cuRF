// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <curf/tensor.hpp>
#include <exception>
#include <stdexcept>

namespace example {
  using Complex = std::complex<float>;

  inline void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }

  class Stream {
   public:
    Stream() { check_cuda(cudaStreamCreate(&handle)); }
    ~Stream() { cudaStreamDestroy(handle); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    cudaStream_t handle{};
  };

  template <class T>
  class Buffer {
   public:
    explicit Buffer(std::size_t count) {
      check_cuda(cudaGetDevice(&device_));
      // Managed storage lets the host seed input and inspect output after completion.
      check_cuda(cudaMallocManaged(&data, count * sizeof(T)));
    }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    // The descriptor owns its shape metadata and borrows this allocation.
    template <std::size_t Rank>
    curf::TensorDescriptor describe(const std::array<std::int64_t, Rank>& shape) const {
      return curf::make_tensor_descriptor(data, shape, DLDevice{kDLCUDAManaged, device_});
    }

    T* data{};

   private:
    int device_{};
  };

  // Declare after the buffers so this guard drains the stream before they unwind.
  class Completion {
   public:
    explicit Completion(cudaStream_t stream) : stream_(stream) {}
    ~Completion() {
      if (!complete_) {
        const cudaError_t status = cudaStreamSynchronize(stream_);
        if (status != cudaSuccess) {
          std::fprintf(stderr,
                       "Cannot complete GPU work before releasing buffers: %s\n",
                       cudaGetErrorString(status));
          std::terminate();
        }
      }
    }
    Completion(const Completion&) = delete;
    Completion& operator=(const Completion&) = delete;

    void wait() {
      check_cuda(cudaStreamSynchronize(stream_));
      complete_ = true;
    }

   private:
    cudaStream_t stream_;
    bool complete_ = false;
  };

  inline std::int64_t peak_bin(const Complex* data, std::int64_t count) {
    return std::max_element(
               data,
               data + count,
               [](const Complex& a, const Complex& b) { return std::norm(a) < std::norm(b); }) -
           data;
  }
}  // namespace example
