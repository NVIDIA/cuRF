// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Memory-planning declaration for stages whose storage ignores the block shape.
 *
 * With `execution.memory_plan` set, the runtime refuses any stage that does not
 * implement IStagePlanning. A detection-map stage works on the complete CPI map,
 * whose size is fixed at composition, so it owns no private allocation and none
 * of its output tensors scale with the number of windows in a block. It only
 * has to say so and accept the block shape the planner selects.
 */
#pragma once

#include <curf/simulator/runtime/planning.hpp>

namespace example::custom_cfar {
  class WindowIndependentPlanning : public curf::IStagePlanning {
   public:
    // Nothing to discover from the run; the stage is fully described by its params.
    curf::Status discover(const curf::RunContext&) noexcept override {
      return curf::success();
    }
    // No axis scales with windows or transmissions, and no private pool allocation.
    curf::Status planning_info(curf::PlanningStageInfo& info) const noexcept override {
      info = {};
      return curf::success();
    }
    // Any block of 1 to 512 windows is fine: the stage never reads the block's windows.
    curf::Status select_shape(curf::PlanShape shape) noexcept override {
      if (shape.windows < 1 || shape.windows > 512)
        return curf::failure(curf::StatusCode::invalid_argument,
                                "planned block must have 1 to 512 windows");
      return curf::success();
    }
  };
}  // namespace example::custom_cfar
