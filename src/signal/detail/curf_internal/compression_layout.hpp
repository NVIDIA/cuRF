// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define CURF_COMPRESSION_HD __host__ __device__
#else
#define CURF_COMPRESSION_HD
#endif

namespace curf::detail {
  // Canonical imported frequency-history convention: stored floor(N/2) is
  // DC, padding lies between the spectral halves, output is fftshifted.
  struct CompressionLayout {
    std::int64_t samples, length;

    CURF_COMPRESSION_HD std::int64_t carrier_bin() const { return samples / 2; }
    CURF_COMPRESSION_HD std::int64_t positive_count() const { return samples - carrier_bin(); }
    CURF_COMPRESSION_HD std::int64_t negative_begin() const { return length - carrier_bin(); }

    // Return -1 for a padding bin, otherwise its stored frequency index.
    CURF_COMPRESSION_HD std::int64_t stored_bin(std::int64_t packed) const {
      if (packed < positive_count()) return packed + carrier_bin();
      if (packed >= negative_begin()) return packed - negative_begin();
      return -1;
    }

    CURF_COMPRESSION_HD std::int64_t transformed_bin(std::int64_t centered) const {
      const std::int64_t first_nonnegative = length / 2;
      return centered >= first_nonnegative ? centered - first_nonnegative
                                           : centered + length - first_nonnegative;
    }
  };
}  // namespace curf::detail

#undef CURF_COMPRESSION_HD
