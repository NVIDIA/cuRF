// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SDK version queries and the CURF_CORE_EXPORT symbol visibility macro.
 */
#pragma once

#include <curf/sdk/build_config.hpp>

#if defined(_WIN32)
#if defined(CURF_COMMON_BUILD)
#define CURF_CORE_EXPORT __declspec(dllexport)
#else
#define CURF_CORE_EXPORT __declspec(dllimport)
#endif
#else
#define CURF_CORE_EXPORT __attribute__((visibility("default")))
#endif

namespace curf::sdk {
  /** SDK version string; static library storage, valid while the library is loaded. */
  CURF_CORE_EXPORT const char* version() noexcept;
  /**
   * ID of the build configuration fixed at configure time; static library
   * storage, valid while the library is loaded.
   */
  CURF_CORE_EXPORT const char* build_config_id() noexcept;
}  // namespace curf::sdk
