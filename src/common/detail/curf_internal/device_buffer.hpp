// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief A move-only owner of one cudaMalloc allocation on the current device, and the queued
 *        upload of a host array into one.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <curf/core/status.hpp>
#include <utility>
#include <vector>

namespace curf::internal {

  // Untyped device bytes; as<T>() views them as T. The destructor frees with cudaFree.
  class DeviceBuffer {
   public:
    DeviceBuffer() noexcept = default;
    ~DeviceBuffer() { release(); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), bytes_(std::exchange(other.bytes_, 0)) {}
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
      if (this != &other) {
        release();
        data_ = std::exchange(other.data_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
      }
      return *this;
    }

    // Keeps the allocation when it already holds `bytes`; otherwise reallocates, and the
    // contents are not kept. On success data() is never null: 0 bytes allocates 1 byte.
    Status reserve(std::size_t bytes) noexcept {
      if (bytes <= bytes_ && data_ != nullptr) return success();
      release();
      const cudaError_t error = cudaMalloc(&data_, bytes == 0 ? 1 : bytes);
      if (error != cudaSuccess) {
        data_ = nullptr;
        return cuda_status(error);
      }
      bytes_ = bytes;
      return success();
    }

    // A new allocation of exactly `bytes` (contents undefined); the old one is freed first.
    // 0 bytes leaves data() null.
    Status allocate(std::size_t bytes) noexcept {
      release();
      if (bytes == 0) return success();
      const cudaError_t error = cudaMalloc(&data_, bytes);
      if (error != cudaSuccess) {
        data_ = nullptr;
        return cuda_status(error);
      }
      bytes_ = bytes;
      return success();
    }

    // allocate() and set every byte to zero on `stream`.
    Status allocate_zeroed(std::size_t bytes, cudaStream_t stream) noexcept {
      Status status = allocate(bytes);
      if (is_ok(status) && bytes_ > 0)
        status = cuda_status(cudaMemsetAsync(data_, 0, bytes_, stream));
      return status;
    }

    void release() noexcept {
      if (data_ != nullptr) cudaFree(data_);
      data_ = nullptr;
      bytes_ = 0;
    }

    void* data() const noexcept { return data_; }
    template <class T>
    T* as() const noexcept {
      return static_cast<T*>(data_);
    }
    // The size last requested, in bytes; 0 when empty.
    std::size_t bytes() const noexcept { return bytes_; }

   private:
    void* data_ = nullptr;
    std::size_t bytes_ = 0;
  };

  // Reserves `buffer` for `rows` and queues their upload on `stream` (no copy for no rows). A
  // pageable source is staged before cudaMemcpyAsync returns; nothing waits for the copy.
  template <class T>
  Status queue_upload(const std::vector<T>& rows,
                      DeviceBuffer& buffer,
                      cudaStream_t stream) noexcept {
    Status status = buffer.reserve(rows.size() * sizeof(T));
    if (!is_ok(status) || rows.empty()) return status;
    return cuda_status(cudaMemcpyAsync(buffer.data(),
                                       rows.data(),
                                       rows.size() * sizeof(T),
                                       cudaMemcpyHostToDevice,
                                       stream));
  }

}  // namespace curf::internal
