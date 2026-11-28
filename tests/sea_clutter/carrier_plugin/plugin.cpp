// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Plug-in entry point of the test-only carrier plug-in.
 */
#include <curf/simulator/runtime/registry.hpp>

#include "curf_plugin_build.hpp"

namespace sea_clutter_test {
  // test.sea_clutter.fixed_carriers (fixed_carriers.cu).
  curf::Status register_fixed_carriers(curf::Registry& registry) noexcept;

  curf::Status register_types(curf::Registry& registry) noexcept {
    return register_fixed_carriers(registry);
  }
}  // namespace sea_clutter_test

CURF_DEFINE_PLUGIN(sea_clutter_test::register_types)
