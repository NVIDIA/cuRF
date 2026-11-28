// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Simulation model headers plus the plugin's registration and warm-up hooks.
 *
 * Stages include this header to reach every model type. Each hook is defined
 * in the source file of the component it registers or warms.
 */
#pragma once

#include "receiver/effects.hpp"
#include "synthesis/synthesis_models.hpp"

namespace curf::scene::detail {
  Status register_models(Registry&) noexcept;
  // The matched SAR reference model borrows the physical providers and owns
  // only coefficient leases.
  Status register_sar_reference_model(Registry&) noexcept;
  Status register_polarized_antenna(Registry&) noexcept;
  Status register_core_stages(Registry&) noexcept;
  Status register_sar_processing_stage(Registry&) noexcept;
  Status register_block_writer(Registry&) noexcept;
  Status warm_waveform_kernels(cudaStream_t) noexcept;
  Status warm_antenna_kernels(cudaStream_t) noexcept;
  Status warm_carrier_link_kernels(cudaStream_t) noexcept;
  Status warm_synthesis_kernels(cudaStream_t) noexcept;
  Status warm_scattering_kernels(cudaStream_t, bool truth_enabled) noexcept;
  Status warm_schedule_kernel(cudaStream_t) noexcept;
  Status warm_sar_kernel(cudaStream_t) noexcept;

  const ParamSchema& model_schema(std::size_t) noexcept;
  const ParamSchema& empty_schema() noexcept;
  // curf.simulation.stage.synthesize params: its engine's settings.
  const ParamSchema& synthesis_stage_schema() noexcept;
}  // namespace curf::scene::detail
