// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The exact cascade field at one label: an FP64 direct modal sum over every bin of
 * every tile, with the multipliers and phases of the tile host reference and the unfiltered
 * h0 (no spline prefilter).
 */
#include "label_exact.hpp"

#include <cmath>
#include <complex>
#include <cstddef>
#include <curf/core/constants.hpp>
#include <vector>

#include "cascade/initial_spectrum.hpp"
#include "evolution/bin_wavenumber.hpp"
#include "tile_fields_reference.hpp"

namespace curf::ocean_surface {
  namespace {

    using Complex = std::complex<double>;

    // h0 with k = 0 and the Nyquist row and column treated as zero.
    Complex held_h0(const std::vector<Complex>& h0, int ix, int jy, int n) {
      if (is_excluded_bin(ix, jy, n)) return {0.0, 0.0};
      return h0[static_cast<std::size_t>(jy) * n + ix];
    }

    // Re sum_k F(k) e^(+i k.a) over one tile. k.a is formed in turns of the tile period,
    // reduced to [0, 1) before the trigonometry, so large scene coordinates lose nothing.
    double tile_sum(const SeaParameters& parameters,
                    const TileBand& tile,
                    const std::vector<Complex>& h0,
                    double ax_m,
                    double ay_m,
                    double t_s,
                    TileField field) {
      const int n = tile.n;
      const double step_rad_m = 2.0 * kPi / tile.size_m;
      const double x_turns = ax_m / tile.size_m - std::floor(ax_m / tile.size_m);
      const double y_turns = ay_m / tile.size_m - std::floor(ay_m / tile.size_m);

      double total = 0.0;
      for (int jy = 0; jy < n; ++jy) {
        double row_total = 0.0;
        for (int ix = 0; ix < n; ++ix) {
          const Complex h0_k = held_h0(h0, ix, jy, n);
          const Complex h0_negated =
              held_h0(h0, negated_bin_index(ix, n), negated_bin_index(jy, n), n);
          if (h0_k == Complex(0.0, 0.0) && h0_negated == Complex(0.0, 0.0)) continue;

          const BinWavenumber bin = bin_wavenumber(ix, jy, n, step_rad_m);
          const BinPhases phases = bin_phases(bin.kx_rad_m,
                                              bin.ky_rad_m,
                                              bin.omega_rad_s,
                                              parameters.current_mps[0],
                                              parameters.current_mps[1],
                                              t_s);
          const Complex h_plus = h0_k * std::polar(1.0, -phases.plus_rad);
          const Complex h_minus = std::conj(h0_negated) * std::polar(1.0, phases.minus_rad);
          const Complex spectrum = field_spectrum(field, bin, h_plus + h_minus, h_plus - h_minus);

          double turns =
              signed_wavenumber_index(ix, n) * x_turns + signed_wavenumber_index(jy, n) * y_turns;
          turns -= std::floor(turns);
          const double angle_rad = 2.0 * kPi * turns;
          row_total +=
              spectrum.real() * std::cos(angle_rad) - spectrum.imag() * std::sin(angle_rad);
        }
        total += row_total;
      }
      return total;
    }

  }  // namespace

  Status evaluate_label_exact(const SeaParameters& parameters,
                              const CascadePlan& plan,
                              const std::vector<std::vector<std::complex<double>>>& h0_per_tile,
                              double ax_m,
                              double ay_m,
                              double t_s,
                              TileField field,
                              double& value) {
    if (plan.tiles.empty()) return invalid("label oracle: the plan has no tiles");
    if (h0_per_tile.size() != plan.tiles.size())
      return invalid("label oracle: h0_per_tile must hold one h0 per plan tile");
    for (std::size_t tile = 0; tile < plan.tiles.size(); ++tile) {
      const Status tile_status = check_tile_band(plan.tiles[tile]);
      if (!is_ok(tile_status)) return tile_status;
      const std::size_t bin_count =
          static_cast<std::size_t>(plan.tiles[tile].n) * plan.tiles[tile].n;
      if (h0_per_tile[tile].size() != bin_count)
        return invalid("label oracle: h0 must hold N*N bins");
    }
    if (!std::isfinite(ax_m) || !std::isfinite(ay_m))
      return invalid("label oracle: the label must be finite");
    if (!std::isfinite(t_s)) return invalid("label oracle: t_s must be finite");
    const int field_index = static_cast<int>(field);
    if (field_index < 0 || field_index >= kTileFieldCount)
      return invalid("label oracle: unknown tile field");

    double total = 0.0;
    for (std::size_t tile = 0; tile < plan.tiles.size(); ++tile)
      total += tile_sum(parameters, plan.tiles[tile], h0_per_tile[tile], ax_m, ay_m, t_s, field);
    if (field == TileField::velocity_u) total += parameters.current_mps[0];
    if (field == TileField::velocity_v) total += parameters.current_mps[1];
    value = total;
    return success();
  }

}  // namespace curf::ocean_surface
