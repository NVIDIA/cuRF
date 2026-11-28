// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Plug-in entry point of the test-only surface plug-in.
 */
#include <curf/simulator/runtime/registry.hpp>

#include "curf_plugin_build.hpp"
#include "plane_surface.hpp"

namespace ship_sea_test {
  curf::Status register_types(curf::Registry& registry) noexcept {
    curf::Status status = register_plane_surface(registry);
    return curf::is_ok(status) ? register_reflective_plane(registry) : status;
  }
}  // namespace ship_sea_test

CURF_DEFINE_PLUGIN(ship_sea_test::register_types)
