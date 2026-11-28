// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Plugin entry points for the FMCW range, Doppler and receive-combination stages.
 */
#include "curf_plugin_build.hpp"

namespace curf::fmcw_processing {
  Status register_types(Registry&) noexcept;
}  // namespace curf::fmcw_processing

CURF_DEFINE_PLUGIN(curf::fmcw_processing::register_types)
