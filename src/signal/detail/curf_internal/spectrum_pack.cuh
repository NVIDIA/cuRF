// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace curf::detail {
  // The reader owns source layout and window arithmetic. Every transform
  // consumes the same compact, zero-padded row representation.
  template <typename Output, typename Reader>
  __global__ void pack_spectrum_rows(Output* output,
                                     Reader read,
                                     std::int64_t samples,
                                     std::int64_t length,
                                     std::int64_t count) {
    const auto step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
    for (auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += step) {
      const auto sample = i % length;
      output[i] = sample < samples ? read(i / length, sample) : Output{};
    }
  }
}  // namespace curf::detail
