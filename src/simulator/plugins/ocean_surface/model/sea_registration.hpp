// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Registration of curf.ocean_surface.sea, declared without the model's headers, for a
 * library that links the ocean-surface model library and registers the sea as a built-in.
 */
#pragma once

#include <curf/core/status.hpp>
#include <curf/simulator/runtime/registry.hpp>

namespace curf::ocean_surface {
  /** Add curf.ocean_surface.sea to `registry` (defined in sea_model.cpp). */
  Status register_models(Registry& registry) noexcept;
}  // namespace curf::ocean_surface
