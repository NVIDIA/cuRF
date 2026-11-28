// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Plug-in entry point. DO NOT EDIT.
 */
#include <curf/simulator/runtime/registry.hpp>

#include "curf_plugin_build.hpp"

namespace plugin_model {
  curf::Status register_model(curf::Registry& registry) noexcept;

  curf::Status register_types(curf::Registry& registry) noexcept {
    return register_model(registry);
  }
}  // namespace plugin_model

CURF_DEFINE_PLUGIN(plugin_model::register_types)
