// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** @file @brief Shared slant-plane product geometry and processed aperture extents. */
#ifndef CURF_SRC_SIGNAL_SAR_SLANT_SLANT_PLANE_GEOMETRY_HPP_
#define CURF_SRC_SIGNAL_SAR_SLANT_SLANT_PLANE_GEOMETRY_HPP_

#include <array>

#include "signal/sar/slant/spectrum.hpp"
#include "signal/sar/slant/trajectory.hpp"

namespace curf::signal {
  /// @brief The geometry and spectrum required to describe formed slant-plane pixels.
  struct SlantPlaneGeometry {
    coordinates::ImageGrid ecef_grid;  ///< Formation grid in ECEF with the SCP at floor(H/2,W/2).
    SarTrajectory trajectory;
    double center_time_s;  ///< Its time origin is the selected centre-of-aperture time.
    SarAxisSpectrum row, column;
    double reference_height_m, processed_min_hz, processed_max_hz;
    double processed_start_s, processed_end_s;  ///< Seconds from collection start.

    /// @brief Carrier in cycles per pixel on the same sampled axes declared in metadata.
    std::array<double, 2> carrier_cycles_per_sample() const {
      using namespace projection_detail;  // NOLINT(build/namespaces)
      return {row.center * norm(vec(ecef_grid.row_step_m())),
              column.center * norm(vec(ecef_grid.column_step_m()))};
    }
  };
}  // namespace curf::signal
#endif  // CURF_SRC_SIGNAL_SAR_SLANT_SLANT_PLANE_GEOMETRY_HPP_
