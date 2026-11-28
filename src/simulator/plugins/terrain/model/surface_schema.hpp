// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Parameter schema of curf.terrain.surface. The composer normalizes a configuration
 * against it before the factory runs; resolve_surface_params then checks the value ranges.
 */
#pragma once

#include <curf/simulator/config/schema.hpp>

namespace curf::terrain {
  const ParamSchema& surface_schema() noexcept;
}  // namespace curf::terrain
