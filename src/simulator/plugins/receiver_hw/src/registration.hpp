// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Registration of the receiver hardware effects.
 */
#pragma once

#include <curf/simulator/runtime/registry.hpp>

namespace curf::receiver_hw {
  // Add curf.receiver_hw.stc, .filter and .adc with their schemas. No CUDA work.
  Status register_effects(Registry&) noexcept;
}  // namespace curf::receiver_hw
