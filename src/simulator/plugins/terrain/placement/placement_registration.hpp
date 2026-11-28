// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Registration of curf.terrain.placement, declared without the model's headers, for a
 * library that links the placement and registers it as a built-in.
 */
#pragma once

#include <curf/core/status.hpp>
#include <curf/simulator/runtime/registry.hpp>

namespace curf::terrain {
  /** Add curf.terrain.placement to `registry` (defined in placement_model.cpp). */
  Status register_placement_model(Registry& registry) noexcept;
}  // namespace curf::terrain
