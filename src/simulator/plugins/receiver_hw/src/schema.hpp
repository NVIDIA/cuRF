// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Parameter schemas of the receiver hardware effects.
 *
 * The composer validates and normalizes the params against these schemas
 * before a factory runs; the models check again what a schema cannot express
 * (exclusive bounds, option combinations, values that depend on the input
 * description).
 */
#pragma once

#include <curf/simulator/config/schema.hpp>

namespace curf::receiver_hw {
  const ParamSchema& stc_schema() noexcept;
  const ParamSchema& filter_schema() noexcept;
  const ParamSchema& adc_schema() noexcept;
}  // namespace curf::receiver_hw
