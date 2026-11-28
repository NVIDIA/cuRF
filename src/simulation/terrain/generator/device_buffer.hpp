// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Host helpers every generator stage shares: stream-ordered scratch on the generation
 * stream, the launch shapes and the cell count of a fraction. Host code only, so the C++ and the
 * CUDA sources of the generator use the same definitions.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>

#include "generator/generator.hpp"

namespace curf::terrain::raster {
  inline constexpr int kThreads = 256;
  inline constexpr std::int64_t kMaximumBlocks = 1 << 20;  // grid-stride beyond this

  // Blocks of a grid-stride kernel over `count` items: at least 1, at most kMaximumBlocks.
  inline unsigned int blocks_for(std::size_t count) noexcept {
    const std::int64_t needed = (static_cast<std::int64_t>(count) + kThreads - 1) / kThreads;
    return static_cast<unsigned int>(std::clamp<std::int64_t>(needed, 1, kMaximumBlocks));
  }

  // Blocks of a kernel with one thread per item (no grid stride): at least 1.
  inline unsigned int blocks_for_each(std::int64_t count) noexcept {
    const std::int64_t needed = (count + kThreads - 1) / kThreads;
    return static_cast<unsigned int>(needed < 1 ? 1 : needed);
  }

  // round(fraction cells), clamped to [0, cells].
  inline std::uint64_t cells_of(double fraction, std::size_t cells) noexcept {
    return static_cast<std::uint64_t>(std::clamp(std::round(fraction * static_cast<double>(cells)),
                                                 0.0,
                                                 static_cast<double>(cells)));
  }

  /**
   * Scratch of one stage on context.stream, from stream-ordered cudaMallocAsync. Released
   * stream-ordered, so work enqueued before the release still sees the memory. The generation
   * stream lives only for the prepare, so scratch never comes from the run's pool.
   */
  class DeviceBuffer {
   public:
    explicit DeviceBuffer(const GenerationContext& context) noexcept : stream_(context.stream) {}
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { release(); }

    Status allocate(std::size_t bytes) noexcept {
      release();
      if (bytes == 0) return success();
      if (cudaMallocAsync(&data_, bytes, stream_) != cudaSuccess) {
        cudaGetLastError();  // clear the failed allocation
        data_ = nullptr;
        return failure(StatusCode::out_of_memory, "terrain generator scratch allocation failed");
      }
      return success();
    }

    void release() noexcept {
      if (data_ == nullptr) return;
      cudaFreeAsync(data_, stream_);
      data_ = nullptr;
    }

    template <class T>
    T* as() const noexcept {
      return static_cast<T*>(data_);
    }

   private:
    cudaStream_t stream_;
    void* data_ = nullptr;
  };
}  // namespace curf::terrain::raster
