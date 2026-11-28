// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief U10 for the film's fade age: the magnitude of the base sea's uniform wind, read once
 * at reservation.
 */
#pragma once

#include <curf/simulation/interfaces.hpp>

namespace curf::wake::film {

  // |kEnvWindVelocity| of `base` at the scene point (x, y) in meters and time_s (seconds after
  // epoch), or NaN when the base has no wind field. The base must have reserved kEnvWindVelocity
  // for at least one point and one time. Host step on context.stream: allocates, samples, copies
  // back and synchronizes.
  Status base_wind_speed(const IEnvironmentModel& base,
                         Epoch epoch,
                         double time_s,
                         const double (&point_m)[2],
                         const ExecCtx& context,
                         double& speed_mps) noexcept;

}  // namespace curf::wake::film
