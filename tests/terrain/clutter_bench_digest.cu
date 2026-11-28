// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The carrier digest kernel of the terrain clutter benchmark (clutter_bench_digest.hpp).

#include <algorithm>

#include "clutter_bench_digest.hpp"

namespace terrain_test::bench {
  namespace {

    constexpr int kThreads = 256;
    constexpr int kMaximumBlocks = 1024;
    constexpr unsigned kFullMask = 0xffffffffu;

    __device__ unsigned long long splitmix64(unsigned long long z) {
      z += 0x9e3779b97f4a7c15ULL;
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
      return z ^ (z >> 31);
    }

    __device__ unsigned long long term(unsigned long long carrier,
                                       int word_index,
                                       std::uint32_t word) {
      return splitmix64(((carrier << 8) + static_cast<unsigned long long>(word_index)) ^
                        static_cast<unsigned long long>(word));
    }

    __device__ unsigned long long warp_sum(unsigned long long value) {
      for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_down_sync(kFullMask, value, offset);
      return value;
    }

    // Grid: x over the carriers (grid-stride), y over the rows. Each warp adds its partial sums.
    __global__ void digest_kernel(DigestTile tile) {
      const std::int32_t row = static_cast<std::int32_t>(blockIdx.y);
      unsigned long long sums[kDigestArrays] = {0, 0, 0, 0};
      unsigned long long zeros = 0;
      const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      for (std::int64_t k = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           k < tile.carriers;
           k += stride) {
        const auto carrier = static_cast<unsigned long long>(tile.first_carrier + k);
        const std::int64_t cell = static_cast<std::int64_t>(row) * tile.carriers + k;
        const std::uint32_t* amplitude = tile.amplitude + kAmplitudeWords * cell;
        const std::uint32_t* position = tile.position + kPositionWords * cell;
        const std::uint32_t* velocity = tile.velocity + kVelocityWords * cell;
        bool zero = true;
        for (int w = 0; w < kAmplitudeWords; ++w) {
          sums[kDigestAmplitude] += term(carrier, w, amplitude[w]);
          zero = zero && __uint_as_float(amplitude[w]) == 0.0F;
        }
        for (int w = 0; w < kPositionWords; ++w)
          sums[kDigestPosition] += term(carrier, w, position[w]);
        for (int w = 0; w < kVelocityWords; ++w)
          sums[kDigestVelocity] += term(carrier, w, velocity[w]);
        sums[kDigestLabels] +=
            term(carrier, 0, tile.instance[2 * k]) + term(carrier, 1, tile.instance[2 * k + 1]) +
            term(carrier, 2, tile.class_id[k]) + term(carrier, 3, tile.bounce[k]);
        zeros += zero ? 1 : 0;
      }
      for (int a = 0; a < kDigestArrays; ++a) sums[a] = warp_sum(sums[a]);
      zeros = warp_sum(zeros);
      if ((threadIdx.x & 31) == 0) {
        for (int a = 0; a < kDigestArrays; ++a)
          atomicAdd(&tile.digests[kDigestArrays * row + a], sums[a]);
        atomicAdd(&tile.zero_rows[row], zeros);
      }
    }

  }  // namespace

  cudaError_t launch_digest(const DigestTile& tile, cudaStream_t stream) {
    if (tile.rows <= 0 || tile.carriers <= 0) return cudaSuccess;
    const auto blocks = static_cast<unsigned>(std::clamp<std::int64_t>(
        (static_cast<std::int64_t>(tile.carriers) + kThreads - 1) / kThreads,
        1,
        kMaximumBlocks));
    digest_kernel<<<dim3(blocks, static_cast<unsigned>(tile.rows)), kThreads, 0, stream>>>(tile);
    return cudaGetLastError();
  }

}  // namespace terrain_test::bench
