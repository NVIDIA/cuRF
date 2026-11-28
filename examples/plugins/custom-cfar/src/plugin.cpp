// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Plugin entry point of the custom-cfar example plugin.
 */
#include "curf_plugin_build.hpp"
#include "custom_cfar.hpp"

namespace example::custom_cfar {
  curf::Status register_types(curf::Registry& registry) noexcept {
    curf::Status status = register_cell_averaging_cfar(registry);
#ifdef CUSTOM_CFAR_DETECTOR_ONLY
    return status;  // the override plugin registers only the detector
#else
    return curf::is_ok(status) ? register_detection_gate(registry) : status;
#endif
  }
}  // namespace example::custom_cfar

CURF_DEFINE_PLUGIN(example::custom_cfar::register_types)
