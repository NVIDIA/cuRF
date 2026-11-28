// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Registration of the MTI pipeline stage.
 */
#pragma once

#include <curf/core/status.hpp>

namespace curf {
  class Registry;
  namespace dsp {
    /**
     * Register the whole-CPI MTI stage with its schema and factory; its storage
     * comes from runtime slots. Returns the Registry::add_stage error.
     */
    Status register_types(Registry& registry) noexcept;
  }  // namespace dsp
}  // namespace curf
