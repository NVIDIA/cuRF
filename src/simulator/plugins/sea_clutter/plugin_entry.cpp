// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Entry points of the sea-clutter plugin curf.sea_clutter: it registers the scattering
 * mechanism curf.sea_clutter.ocean with its model slots, "sea" (an IEnvironmentModel with the
 * fields the mechanism samples) and the optional repeated "hulls" (complex-scene meshes)
 * (mechanism/ocean_registration.cpp). No CUDA work happens here.
 */
#include <curf/simulator/runtime/registry.hpp>

#include "curf_plugin_build.hpp"
#include "mechanism/ocean_registration.hpp"

namespace {
  curf::Status register_sea_clutter_types(curf::Registry& registry) noexcept {
    return curf::sea_clutter::register_ocean_mechanism(registry);
  }
}  // namespace

CURF_DEFINE_PLUGIN(register_sea_clutter_types)
