// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <numbers>

namespace curf::detail {
  __device__ inline std::int64_t tdm_signed_bin(std::int64_t bin,
                                                std::int64_t length,
                                                bool centered) {
    if (centered) return bin - length / 2;
    return bin <= (length - 1) / 2 ? bin : bin - length;
  }

  __host__ __device__ inline double tdm_slot_scale(std::int64_t slot, std::int64_t tx_count) {
    return -2 * std::numbers::pi * static_cast<double>(slot) / static_cast<double>(tx_count);
  }
}  // namespace curf::detail
