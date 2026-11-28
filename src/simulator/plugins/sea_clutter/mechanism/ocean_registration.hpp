// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Registration of the sea-clutter mechanism curf.sea_clutter.ocean with its model
 * slots, "sea" (an IEnvironmentModel with the fields the mechanism samples) and the optional
 * repeated "hulls" (complex-scene meshes), for the plug-in and for a library that registers it
 * as a built-in.
 */
#pragma once

#include <curf/core/status.hpp>
#include <curf/simulator/runtime/registry.hpp>

namespace curf::sea_clutter {
  /** Add curf.sea_clutter.ocean to `registry`; no CUDA work happens here. */
  Status register_ocean_mechanism(Registry& registry) noexcept;
}  // namespace curf::sea_clutter
