// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
namespace curf::dsp::pc_rd_stage_detail {
  // Grid-stride byte gather from a rank-one or rank-three strided source into
  // dense output. Extents and strides are in elements, width in bytes; a
  // rank-one source passes extent1 = 1 and stride0 = stride1 = 0.
  __global__ void copy_bytes(const unsigned char* source,
                             unsigned char* destination,
                             std::size_t bytes,
                             std::size_t width,
                             std::size_t extent1,
                             std::size_t extent2,
                             std::int64_t stride0,
                             std::int64_t stride1,
                             std::int64_t stride2) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < bytes;
         i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
      const std::size_t item = i / width;
      const std::size_t index0 = item / (extent1 * extent2), index1 = (item / extent2) % extent1,
                        index2 = item % extent2;
      const std::size_t offset = index0 * stride0 + index1 * stride1 + index2 * stride2;
      destination[i] = source[offset * width + i % width];
    }
  }

  // Copy padded source rows to dense rows: each block takes rows in a
  // grid-stride loop and its threads take disjoint bytes.
  __global__ void copy_pitched_rows(const unsigned char* source,
                                    unsigned char* destination,
                                    std::size_t rows,
                                    std::size_t row_bytes,
                                    std::size_t pitch_bytes) {
    for (std::size_t row = blockIdx.x; row < rows; row += gridDim.x)
      for (std::size_t byte = threadIdx.x; byte < row_bytes; byte += blockDim.x)
        destination[row * row_bytes + byte] = source[row * pitch_bytes + byte];
  }

  // Same as copy_pitched_rows with 8- or 16-byte words. The host has checked
  // that every address and length is a multiple of Width. Raw bit copies
  // keep the FFT results exact.
  template <std::size_t Width>
  __global__ void copy_pitched_words(const unsigned char* source,
                                     unsigned char* destination,
                                     std::size_t rows,
                                     std::size_t row_bytes,
                                     std::size_t pitch_bytes) {
    static_assert(Width == 8 || Width == 16);
    for (std::size_t row = blockIdx.x; row < rows; row += gridDim.x)
      for (std::size_t byte = static_cast<std::size_t>(threadIdx.x) * Width; byte < row_bytes;
           byte += static_cast<std::size_t>(blockDim.x) * Width) {
        const std::size_t from = __cvta_generic_to_global(source + row * pitch_bytes + byte);
        const std::size_t to = __cvta_generic_to_global(destination + row * row_bytes + byte);
        unsigned long long low;
        if constexpr (Width == 16) {
          unsigned long long high;
          asm volatile("ld.global.v2.b64 {%0, %1}, [%2];"
                       : "=l"(low), "=l"(high)
                       : "l"(from)
                       : "memory");
          asm volatile("st.global.v2.b64 [%0], {%1, %2};"
                       :
                       : "l"(to), "l"(low), "l"(high)
                       : "memory");
        } else {
          asm volatile("ld.global.b64 %0, [%1];" : "=l"(low) : "l"(from) : "memory");
          asm volatile("st.global.b64 [%0], %1;" : : "l"(to), "l"(low) : "memory");
        }
      }
  }

}  // namespace curf::dsp::pc_rd_stage_detail
