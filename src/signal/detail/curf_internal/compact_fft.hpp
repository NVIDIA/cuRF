// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cufft.h>

#include <cstddef>
#include <cstdint>

namespace curf::detail {
  // Shared compact C2C/Z2Z/R2C/D2Z planning. The caller creates the handle,
  // disables auto-allocation, owns its workspace and controls retirement.
  // Optional estimation preserves native APIs that report both sizes.
  cufftResult plan_compact_fft(cufftHandle handle,
                               std::int64_t length,
                               std::int64_t batch,
                               cufftType type,
                               std::size_t* workspace,
                               std::size_t* estimate = nullptr,
                               bool* estimated = nullptr) noexcept;
}  // namespace curf::detail
