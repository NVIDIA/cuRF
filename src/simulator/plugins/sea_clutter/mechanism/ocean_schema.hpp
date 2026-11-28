// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Reading curf.sea_clutter.ocean's parameters (ocean_mechanism_schema()) into
 * OceanSettings.
 */
#pragma once

#include <curf/core/status.hpp>
#include <curf/simulator/config/schema.hpp>

#include "mechanism/ocean_mechanism.hpp"

namespace curf::sea_clutter {
  // invalid_argument for a missing required key or a value of the wrong kind; ranges are
  // checked by create_ocean_mechanism.
  Status read_ocean_settings(const Params& params, OceanSettings& out) noexcept;
}  // namespace curf::sea_clutter
