// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Registers the one-beam receive beamforming stage.
 *
 * curf.dsp_beamforming.beamforming binds the array and timeline models, builds one
 * fixed body-frame steering vector at the timeline's steering carrier and
 * applies it with checked beamforming to [element, pulse, range] input.
 */
#pragma once

#include <curf/simulator/runtime/registry.hpp>

namespace curf::dsp {
  /**
   * Register curf.dsp_beamforming.beamforming with its schema and factory;
   * no CUDA work happens here. Returns the Registry::add_stage error.
   */
  Status register_beamforming_stage(Registry& registry) noexcept;
}  // namespace curf::dsp
