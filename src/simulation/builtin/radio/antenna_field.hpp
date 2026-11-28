// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/simulation/interfaces.hpp>
namespace curf::scene::detail {
  // Scalar voltage-pattern families. Polarized and table patterns are flags.
  enum class AntennaFamily : std::uint32_t { isotropic, gaussian, sinc, cos_n };
  // Most nodes a table antenna may author on one axis. Storage is sized from the
  // authored counts, so this bounds the schema, not the memory of a small table.
  inline constexpr std::size_t kMaximumAntennaAxis = 4096;

  // Bytes of one table's device storage: both axes as f64, then the H and V
  // grids as c64. See AntennaProfile::table_axes and table_field.
  constexpr std::size_t antenna_table_bytes(std::size_t azimuth_count,
                                            std::size_t elevation_count) noexcept {
    return (azimuth_count + elevation_count) * sizeof(double) +
           2 * azimuth_count * elevation_count * sizeof(c64);
  }

  // Pattern parameters passed to the field kernel. `az`/`el` are the family's
  // two shape parameters (beamwidths, null angles or exponents).
  struct AntennaProfile {
    AntennaFamily family = AntennaFamily::isotropic;
    double peak = 1, az = 0, el = 0;  // peak is voltage, sqrt(power gain).
    double pattern_to_body[4]{1, 0, 0, 0};
    bool mounted = false;         // pattern_to_body is not the identity
    bool polarized = false;       // jones (or the table) gives H and V
    double jones[4]{1, 0, 0, 0};  // H real, H imag, V real, V imag.
    // Measured pattern grid, device copies set at prepare; null without a table.
    // table_axes holds azimuth_count azimuth nodes, then elevation_count
    // elevation nodes, in radians. table_field holds complex sqrt(power gain)
    // for H, then V, each indexed [elevation * azimuth_count + azimuth].
    const double* table_axes = nullptr;
    const c64* table_field = nullptr;
    std::int32_t azimuth_count = 0, elevation_count = 0;
    c64 outside[2]{};  // H/V field outside the table grid.
  };

  Status antenna_field(const AntennaProfile& profile,
                       const TensorView& directions,
                       const TensorView& frequency,
                       const TensorView& beam,
                       TensorView out,
                       const ExecCtx& ctx) noexcept;
}  // namespace curf::scene::detail
