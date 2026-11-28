// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Parameter schema of the curf.ocean_surface.sea model.
 *
 * The composer validates and normalizes a configuration against it before
 * the factory runs; the model then checks the value ranges.
 */
#pragma once

#include <cstdint>
#include <curf/simulator/config/schema.hpp>

namespace curf::ocean_surface {
  // max_device_bytes: the default (4 GiB) and the smallest accepted cap (64 MiB).
  inline constexpr std::int64_t kDefaultMaxDeviceBytes = std::int64_t{4} << 30;
  inline constexpr std::int64_t kMinimumMaxDeviceBytes = std::int64_t{64} << 20;

  const ParamSchema& sea_schema() noexcept;
}  // namespace curf::ocean_surface
