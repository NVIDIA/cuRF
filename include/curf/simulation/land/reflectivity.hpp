// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Mean reflectivity sigma0 against grazing angle.
 *
 * A region's reflectivity (a terrain preset, a constant gamma, or a user table) is
 * built on the host at prepare into a trivially copyable ReflectivityTable. The patch
 * kernels evaluate it with sigma0(), which is the same code on host and device.
 * Definitions: docs/explanation/simulation/physics/land-clutter.md.
 *
 * Not modeled: a quasi-specular or near-nadir term. Presets (above their low-angle
 * floor) and constant-gamma regions use gamma sin(psi) up to 90
 * degrees, so the altitude-line (near-nadir) return of a look-down platform is
 * underestimated. A user sigma0_table can supply a near-nadir rise if needed.
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <curf/core/constants.hpp>
#include <curf/core/status.hpp>
#include <curf/simulation/land/terrain_presets.hpp>
#include <type_traits>
#include <vector>

#if defined(__CUDACC__)
#define CURF_LAND_CLUTTER_HD __host__ __device__
#else
#define CURF_LAND_CLUTTER_HD
#endif

namespace curf::land_clutter {

  /** A region's reflectivity as configured. */
  struct ReflectivitySpec {
    enum class Kind { preset, gamma, table };
    Kind kind = Kind::preset;
    TerrainPreset preset = TerrainPreset::urban;  // Kind::preset
    double gamma_db = 0.0;                        // Kind::gamma; used at every frequency
    std::vector<double> grazing_deg;              // Kind::table: strictly increasing, [0, 90]
    std::vector<double> sigma0_db;                // Kind::table: same length
  };

  inline constexpr int kMaxReflectivityAnchors = 64;

  /** Largest grazing angle, pi/2 radians. */
  inline constexpr double kHalfPi = kPi / 2.0;

  /** The one degree-to-radian conversion of table grazing angles; spans use it too. */
  CURF_LAND_CLUTTER_HD constexpr double radians_from_degrees(double degrees) noexcept {
    return degrees * (kPi / 180.0);
  }

  /**
   * sigma0 against grazing: linear in dB between anchors (grazing in radians), constant
   * below the first anchor, and gamma sin(psi) at and above the last anchor when
   * gamma_above is set (else constant there). No anchors: gamma sin(psi) everywhere.
   */
  struct ReflectivityTable {
    std::int32_t anchor_count;
    std::int32_t gamma_above;
    std::int32_t bounded;  // 1: a user table, whose grazing range check_grazing_span enforces
    double gamma_linear;
    double grazing_rad[kMaxReflectivityAnchors];
    double sigma0_db[kMaxReflectivityAnchors];
  };

  static_assert(std::is_trivially_copyable_v<ReflectivityTable>);

  /** Build a region's table for its carrier; a preset applies the band rule. */
  Status build_reflectivity_table(const ReflectivitySpec& spec,
                                  double carrier_hz,
                                  ReflectivityTable& table) noexcept;

  /**
   * Refuse a grazing span (radians) outside a user table's range (`bounded`); presets
   * and constant gamma accept [0, pi/2]. curf.land_clutter.clutter calls it per block.
   */
  Status check_grazing_span(const ReflectivityTable& table,
                            double min_rad,
                            double max_rad) noexcept;

  /**
   * sigma0 (linear, m^2/m^2) at a grazing angle in radians, clamped to [0, pi/2]. A NaN
   * grazing angle gives NaN, so a geometry fault is not hidden as grazing 0.
   */
  CURF_LAND_CLUTTER_HD inline double sigma0(const ReflectivityTable& table,
                                            double grazing_rad) noexcept {
#if defined(__CUDA_ARCH__)
    if (isnan(grazing_rad)) return grazing_rad;
#else
    if (std::isnan(grazing_rad)) return grazing_rad;
#endif
    const double psi = fmin(fmax(grazing_rad, 0.0), kHalfPi);
    const int count = table.anchor_count;
    if (count == 0 || (table.gamma_above && psi >= table.grazing_rad[count - 1]))
#if defined(__CUDA_ARCH__)
      // sinpi has no large-argument reduction, so the kernel keeps no local-memory frame;
      // psi lies in [0, pi/2] here.
      return table.gamma_linear * sinpi(psi * (1.0 / kPi));
#else
      return table.gamma_linear * std::sin(psi);
#endif
    double db;
    if (psi <= table.grazing_rad[0]) {
      db = table.sigma0_db[0];
    } else if (psi >= table.grazing_rad[count - 1]) {
      db = table.sigma0_db[count - 1];
    } else {
      // Largest low with grazing_rad[low] <= psi; psi < grazing_rad[count - 1].
      int low = 0;
      int high = count - 1;
      while (high - low > 1) {
        const int middle = (low + high) / 2;
        if (table.grazing_rad[middle] <= psi)
          low = middle;
        else
          high = middle;
      }
      const double fraction =
          (psi - table.grazing_rad[low]) / (table.grazing_rad[high] - table.grazing_rad[low]);
      db = table.sigma0_db[low] + fraction * (table.sigma0_db[high] - table.sigma0_db[low]);
    }
#if defined(__CUDA_ARCH__)
    return exp10(0.1 * db);
#else
    return std::pow(10.0, 0.1 * db);
#endif
  }

}  // namespace curf::land_clutter
