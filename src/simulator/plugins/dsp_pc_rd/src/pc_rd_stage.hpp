// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Registers the model-bound PD pulse-compression and range-Doppler stages.
 *
 * curf.dsp_pc_rd.pulse_compression and curf.dsp_pc_rd.range_doppler bind the common
 * waveform and timeline models and connect the PC/RD cores to the runtime
 * contracts. Neither creates scene or target state.
 */
#pragma once

#include <curf/simulator/runtime/registry.hpp>

namespace curf::dsp {
  /**
   * Register both stages. PC input is a physical FAST_TIME signal; RD input is
   * one beam [1,pulse,range]. Returns the first Registry::add_stage error;
   * an entry added before it stays registered.
   */
  Status register_pd_stages(Registry& registry) noexcept;
}  // namespace curf::dsp
