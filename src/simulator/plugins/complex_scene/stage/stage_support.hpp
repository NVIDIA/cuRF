// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The SDK headers and the block-shape bound shared by the complex-scene models.
 *
 * Parameters are read with the SDK accessors (curf/simulator/config/params.hpp) and
 * factories use curf/simulator/runtime/factory.hpp.
 */
#pragma once

#include <cstdint>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/planning.hpp>
#include <curf/simulator/runtime/registry.hpp>

namespace curf::complex_scene {
  // Block-shape bound, as for curf.simulation.stage.scatter.
  inline constexpr std::int32_t kMaximumWindows = kMaximumBlockWindows;
}  // namespace curf::complex_scene
