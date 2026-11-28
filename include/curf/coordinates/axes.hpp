// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <curf/core/types.hpp>
#include <iterator>
#include <limits>
#include <string_view>
#include <type_traits>

namespace curf {
  /**
   * Transmit and receive geometry of a collection. monostatic: one platform
   * transmits and receives. bistatic: the receiver is on its own platform, so
   * a delay is a range sum R_t + R_r and a Doppler shift a range-rate sum.
   */
  enum class LinkGeometry : std::uint8_t { monostatic = 0, bistatic = 1 };

  /**
   * Physical axes of a [batch, Doppler, range] map, or of the [channel, pulse,
   * range] array before Doppler: range bin r is at range_origin_m + r *
   * range_bin_spacing_m, and Doppler bin d at (d - doppler_zero_bin) times the
   * Doppler or radial-velocity step. Range and Doppler steps are positive; the
   * velocity step is signed. Range only (before the Doppler FFT, or when no
   * stage could form the Doppler axis): doppler_zero_bin is -1 and both
   * Doppler steps are NaN, as range_only() builds them; has_doppler() tells
   * the two states apart.
   *
   * geometry says what the range and velocity axes measure. monostatic: range
   * c * delay / 2 and radial velocity -lambda * f_D / 2. bistatic: the range
   * sum R_t + R_r = c * delay and the range-rate sum -lambda * f_D, in the same
   * fields. reserved is zero.
   */
  struct MapAxes {
    double range_origin_m, range_bin_spacing_m, doppler_bin_spacing_hz, velocity_bin_spacing_mps;
    std::int64_t doppler_zero_bin;
    LinkGeometry geometry;
    std::uint8_t reserved[7];

    /** True when the Doppler axis is formed (doppler_zero_bin >= 0). */
    constexpr bool has_doppler() const noexcept { return doppler_zero_bin >= 0; }

    /** Range-only axes: no Doppler zero bin (-1) and NaN Doppler and velocity steps. */
    static constexpr MapAxes range_only(double origin_m,
                                        double spacing_m,
                                        LinkGeometry geometry = LinkGeometry::monostatic) noexcept {
      constexpr double none = std::numeric_limits<double>::quiet_NaN();
      return {origin_m, spacing_m, none, none, -1, geometry, {}};
    }
  };
  static_assert(sizeof(MapAxes) == 48);

  /** Scene frame: projected CRS identifier and origins. */
  struct SceneFrameInfo {
    char crs[64];                ///< projected CRS identifier, e.g. "EPSG:32633"; empty when none
    double reference_anchor[3];  ///< projected origin of the reference tile, m
    double recenter_origin[3];   ///< m
  };

  /** Physical role of a raster axis: image-plane X or Y. */
  enum class RasterAxisKind : std::uint8_t { scene_x, scene_y };
  /** Unit of a raster axis. */
  enum class RasterAxisUnit : std::uint8_t { meters };
  /** One physical axis in increasing order; reserved is zero. */
  struct RasterAxis {
    RasterAxisKind kind;  ///< physical role of the axis
    RasterAxisUnit unit;  ///< unit of values
    std::uint8_t reserved[6];
    TensorView values;  ///< finite, strictly increasing f64 [axis length], host_pinned
  };

}  // namespace curf
