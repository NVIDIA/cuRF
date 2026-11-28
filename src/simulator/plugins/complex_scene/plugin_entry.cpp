// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Entry points of the dynamically loaded complex-scene plugin.
 *
 * The manifest describes this binary's SDK, compiler and CUDA build.
 * Registration adds the mesh model and the points, po, sbr and scene_sbr
 * scattering mechanisms as one transaction; no CUDA work happens here.
 */
#include <cuda_runtime_api.h>

#include <curf/simulator/runtime/registry.hpp>

#include "curf_plugin_build.hpp"
#include "stage/mechanism.hpp"
#include "stage/models.hpp"

namespace {
  curf::Status register_complex_scene_types(curf::Registry& registry) noexcept {
    curf::Status status = curf::complex_scene::register_mesh_model(registry);
    if (curf::is_ok(status)) status = curf::complex_scene::register_mechanisms(registry);
    if (curf::is_ok(status)) status = curf::complex_scene::register_scene_mechanism(registry);
    return status;
  }
}  // namespace

CURF_DEFINE_PLUGIN(register_complex_scene_types)
