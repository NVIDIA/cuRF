// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Registration entry points of the custom-cfar example plugin.
 */
#pragma once

#include <curf/simulator/runtime/registry.hpp>

namespace example::custom_cfar {
  curf::Status register_cell_averaging_cfar(curf::Registry& registry) noexcept;
  curf::Status register_detection_gate(curf::Registry& registry) noexcept;
}  // namespace example::custom_cfar
