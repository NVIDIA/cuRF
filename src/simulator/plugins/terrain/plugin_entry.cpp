// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Entry points of the dynamically loaded terrain plugin. The manifest describes this
 * binary's SDK, compiler and CUDA build; registration adds curf.terrain.surface and does no
 * CUDA work.
 */
#include <cuda_runtime_api.h>

#include <curf/simulator/runtime/registry.hpp>

#include "curf_plugin_build.hpp"
#include "mechanism/clutter_registration.hpp"
#include "model/surface_model.hpp"
#include "placement/placement_model.hpp"

namespace {
  curf::Status register_terrain_types(curf::Registry& registry) noexcept {
    curf::Status status = curf::terrain::register_models(registry);
    if (curf::is_ok(status)) status = curf::terrain::register_placement_model(registry);
    if (curf::is_ok(status)) status = curf::terrain::register_clutter_model(registry);
    return status;
  }
}  // namespace

CURF_DEFINE_PLUGIN(register_terrain_types)
