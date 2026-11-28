// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The exact cascade field at one label (FP64 host reference).
 */
#pragma once

#include <complex>
#include <curf/core/status.hpp>
#include <vector>

#include "cascade/cascade_plan.hpp"
#include "sampling/sea_surface.hpp"

namespace curf::ocean_surface {

  // Reference: the exact field at one label and time, an FP64 direct sum over every bin
  // of every tile with no interpolation. h0_per_tile[n] is the plan's tile n h0 (FFT order,
  // N*N), zero at k = 0 and on the Nyquist row and column as in the tile evaluators.
  // Elevation excludes mean_level_m (TileField); velocity_u and velocity_v include the
  // current once. invalid_argument for a bad plan or h0, nonfinite inputs or an unknown
  // field. Slow: O(sum N^2) per call.
  Status evaluate_label_exact(const SeaParameters& parameters,
                              const CascadePlan& plan,
                              const std::vector<std::vector<std::complex<double>>>& h0_per_tile,
                              double ax_m,
                              double ay_m,
                              double t_s,
                              TileField field,
                              double& value);

}  // namespace curf::ocean_surface
