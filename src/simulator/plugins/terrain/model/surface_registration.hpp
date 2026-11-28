// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Registration of curf.terrain.surface, declared without the model's headers, for a
 * library that links the terrain core and registers the surface as a built-in.
 */
#pragma once

#include <curf/core/status.hpp>
#include <curf/simulator/runtime/registry.hpp>

namespace curf::terrain {
  /** Add curf.terrain.surface to `registry` (defined in surface_model.cpp). */
  Status register_models(Registry& registry) noexcept;
}  // namespace curf::terrain
