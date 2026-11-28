// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Plugin entry points for the detection clustering stage.
 */
#include "curf_plugin_build.hpp"

namespace curf::dsp {
  Status register_detection_cluster_types(Registry&) noexcept;
}

CURF_DEFINE_PLUGIN(curf::dsp::register_detection_cluster_types)
