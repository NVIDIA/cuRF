// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Registration of curf.terrain.clutter with its six model slots: terrain, timeline,
 * waveform, platform (optional), objects (optional, repeated) and meshes (optional, repeated).
 */
#pragma once

#include <curf/core/status.hpp>
#include <curf/simulator/runtime/registry.hpp>

namespace curf::terrain {
  Status register_clutter_model(Registry& registry) noexcept;
}  // namespace curf::terrain
