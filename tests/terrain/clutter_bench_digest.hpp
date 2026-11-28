// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The carrier digest of the terrain clutter benchmark (clutter_bench.cpp): one
// sub-batch of per_tx diagonal carriers reduced on the device to one 64-bit digest per (TX row,
// array), with the arrays amplitude, position, velocity and labels. A digest is the sum mod 2^64
// of splitmix64((g * 2^8 + w) xor word) over the carriers' 32-bit words, g the carrier's index in
// the block (its sub-batch's first index plus its slot) and w the word's index in the carrier's
// entry of that array, so it does not depend on the tiles or the blocks. The kernel also counts
// the carrier-rows whose two amplitudes are exactly 0.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace terrain_test::bench {

  enum DigestArray : int {
    kDigestAmplitude = 0,
    kDigestPosition = 1,
    kDigestVelocity = 2,
    kDigestLabels = 3
  };
  inline constexpr int kDigestArrays = 4;

  // Words per carrier entry of each array: [S_hh, S_vv] c64, f64[3], f32[3]; the labels are the
  // instance ID (2 words), the class ID and the bounce order (1 word each).
  inline constexpr int kAmplitudeWords = 4;
  inline constexpr int kPositionWords = 6;
  inline constexpr int kVelocityWords = 3;

  struct DigestTile {
    const std::uint32_t* amplitude = nullptr;  // [rows][carriers][4]
    const std::uint32_t* position = nullptr;   // [rows][carriers][6]
    const std::uint32_t* velocity = nullptr;   // [rows][carriers][3]
    const std::uint32_t* instance = nullptr;   // [carriers][2]
    const std::uint16_t* class_id = nullptr;   // [carriers]
    const std::uint8_t* bounce = nullptr;      // [carriers]
    std::int32_t rows = 0;
    std::int32_t carriers = 0;
    std::int64_t first_carrier = 0;           // block index of the sub-batch's first carrier
    unsigned long long* digests = nullptr;    // [rows][kDigestArrays], accumulated
    unsigned long long* zero_rows = nullptr;  // [rows], accumulated
  };

  // Adds the tile's terms to digests and zero_rows on `stream` (atomic sums: the order of the
  // launches and of the threads does not change the result).
  cudaError_t launch_digest(const DigestTile& tile, cudaStream_t stream);

}  // namespace terrain_test::bench
