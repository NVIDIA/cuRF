// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Exposes the SDK version and build configuration ID baked in at configure time.
 */
#include <curf/sdk/version.hpp>

namespace curf::sdk {

  const char* version() noexcept { return CURF_SDK_VERSION; }

  const char* build_config_id() noexcept { return CURF_SDK_CONFIG_ID; }

}  // namespace curf::sdk
