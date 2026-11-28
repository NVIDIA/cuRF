// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Registers the runtime stage for complete-CPI CA-CFAR.
 *
 * PD and FMCW processing supply a DetectionMapBlock holding an unfiltered
 * [batch, Doppler, range] map. The stage runs the shared CA detector into runtime output slots
 * and publishes that map with its power, noise and detection maps.
 */
#pragma once

#include <curf/core/status.hpp>

namespace curf {
  class Registry;
  namespace dsp {
    /**
     * Register curf.dsp_cfar.cfar with its schema and factory. No CUDA work
     * happens here; the stage allocates and prepares later in the runtime.
     * Returns the Registry::add_stage error.
     */
    Status register_cfar_types(Registry& registry) noexcept;
  }  // namespace dsp
}  // namespace curf
