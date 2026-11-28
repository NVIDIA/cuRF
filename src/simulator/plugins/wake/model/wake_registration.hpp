// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Registration of curf.wake.vessels, declared without the model's headers, for a
 * library that links the wake model library and registers the wake as a built-in.
 */
#pragma once

#include <curf/core/status.hpp>
#include <curf/simulator/runtime/registry.hpp>

namespace curf::wake {
  /** Add curf.wake.vessels to `registry` (defined in wake_model.cpp). */
  Status register_wake_model(Registry& registry) noexcept;
}  // namespace curf::wake
