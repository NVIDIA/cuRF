// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "compression_layout.hpp"

namespace curf::detail {
  enum class CompressionOrigin { integer_bin, geometric_center };

  inline bool needs_half_bin_phase(CompressionOrigin origin, CompressionLayout layout) {
    return origin == CompressionOrigin::geometric_center && !(layout.length & 1);
  }

  template <typename Complex, typename Read>
  __global__ void pack_range_history(Complex* packed,
                                     CompressionLayout layout,
                                     std::int64_t capacity,
                                     std::int64_t rows,
                                     Read read) {
    for (std::int64_t row = blockIdx.y; row < capacity; row += gridDim.y) {
      const std::int64_t base = row * layout.length;
      const std::int64_t step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
      for (std::int64_t bin = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           bin < layout.length;
           bin += step) {
        const std::int64_t stored = layout.stored_bin(bin);
        packed[base + bin] = row < rows && stored >= 0 ? read(row, stored, bin) : Complex{};
      }
    }
  }

  template <typename Complex, typename Write>
  __global__ void center_range_profiles(const Complex* transformed,
                                        CompressionLayout layout,
                                        std::int64_t rows,
                                        Write write) {
    for (std::int64_t row = blockIdx.y; row < rows; row += gridDim.y) {
      const std::int64_t base = row * layout.length;
      const std::int64_t step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
      for (std::int64_t bin = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           bin < layout.length;
           bin += step)
        write(row, bin, transformed[base + layout.transformed_bin(bin)]);
    }
  }
  template <typename Complex,
            typename Reader,
            typename Writer,
            typename Prepare,
            typename Inverse,
            typename Check>
  // Pack and write every row in [0, capacity), padding [rows, capacity) with zeros.
  // A zero-row submission leaves storage untouched.
  bool submit_range_compression(CompressionLayout layout,
                                CompressionOrigin origin,
                                std::int64_t rows,
                                std::int64_t capacity,
                                Complex* spectrum,
                                bool centered_by_inverse,
                                cudaStream_t stream,
                                Reader read,
                                Writer write,
                                Prepare prepare,
                                Inverse inverse,
                                Check check) {
    if (rows < 0 || capacity < rows || layout.length <= 0 || layout.samples < 0 ||
        layout.samples > layout.length || (rows > 0 && !spectrum) ||
        (centered_by_inverse && (layout.length & 1)))
      return false;
    if (!rows) return true;
    constexpr unsigned threads = 256;
    const auto bins =
        static_cast<unsigned>(std::min<std::int64_t>(1 + (layout.length - 1) / threads, 65535));
    const auto grid = [bins](std::int64_t count) {
      return dim3{bins, static_cast<unsigned>(std::min<std::int64_t>(count, 65535))};
    };
    if (needs_half_bin_phase(origin, layout) && !prepare()) return false;
    pack_range_history<<<grid(capacity), threads, 0, stream>>>(spectrum,
                                                               layout,
                                                               capacity,
                                                               rows,
                                                               read);
    if (!check() || !inverse()) return false;
    if (centered_by_inverse) return true;
    center_range_profiles<<<grid(capacity), threads, 0, stream>>>(spectrum,
                                                                  layout,
                                                                  capacity,
                                                                  write);
    return check();
  }
}  // namespace curf::detail
