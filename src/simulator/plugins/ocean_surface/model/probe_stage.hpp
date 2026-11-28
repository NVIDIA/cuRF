// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Registration of the curf.ocean_surface.probe stage.
 *
 * The stage has no ports. Per block it evaluates one field of its bound sea on a fixed
 * window at the block epoch and logs a summary line, so curf-run can run the sea model.
 */
#pragma once

#include <curf/simulator/runtime/registry.hpp>

namespace curf::ocean_surface {
  Status register_probe_stage(Registry& registry) noexcept;
}  // namespace curf::ocean_surface
