// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Plugin entry points of the example radar-effects plugin.
 */
#include "curf_plugin_build.hpp"
#include "radar_effects.hpp"

namespace example::radar_effects {
  curf::Status register_types(curf::Registry& registry) noexcept {
    curf::Status status = register_adc_quantizer(registry);
    if (curf::is_ok(status)) status = register_cos_power_antenna(registry);
    if (curf::is_ok(status)) status = register_range_loss(registry);
    if (curf::is_ok(status)) status = register_static_points(registry);
    if (curf::is_ok(status)) status = register_scaled_rcs(registry);
    if (curf::is_ok(status)) status = register_nlfm_waveform(registry);
    if (curf::is_ok(status)) status = register_sampled_code(registry);
    if (curf::is_ok(status)) status = register_staggered_timeline(registry);
    return status;
  }
}  // namespace example::radar_effects

CURF_DEFINE_PLUGIN(example::radar_effects::register_types)
