// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Registration entry point for every simulation model and stage.
 *
 * Adds the point scene, RCS and array models, then the platform, signal
 * models and stages. Registration creates no model and prepares no storage.
 */
#pragma once

#include <curf/simulator/runtime/registry.hpp>

namespace curf::scene {
  /**
   * Register model and stage factories with their schemas.
   *
   * Returns the first registration error. Earlier additions stay in the
   * registry; registration is not rolled back.
   */
  [[gnu::visibility("default")]] Status register_types(Registry& registry) noexcept;
}  // namespace curf::scene
