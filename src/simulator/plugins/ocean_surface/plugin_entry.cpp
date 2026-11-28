// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Entry points of the dynamically loaded ocean-surface plugin.
 *
 * The manifest describes this binary's SDK, compiler and CUDA build.
 * Registration adds the sea model, the explicit-components sea and the probe stage as one
 * transaction; no CUDA work happens here.
 */
#include <cuda_runtime_api.h>

#include <curf/simulator/runtime/registry.hpp>

#include "curf_plugin_build.hpp"
#include "model/components_model.hpp"
#include "model/probe_stage.hpp"
#include "model/sea_model.hpp"

namespace {
  curf::Status register_ocean_surface_types(curf::Registry& registry) noexcept {
    curf::Status status = curf::ocean_surface::register_models(registry);
    if (curf::is_ok(status)) status = curf::ocean_surface::register_components_model(registry);
    if (!curf::is_ok(status)) return status;
    return curf::ocean_surface::register_probe_stage(registry);
  }
}  // namespace

CURF_DEFINE_PLUGIN(register_ocean_surface_types)
