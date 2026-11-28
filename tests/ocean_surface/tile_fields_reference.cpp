// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief FP64 host reference of one tile field: the spectral multiplier on each bin, then the
 * unscaled 2D inverse DFT.
 */
#include "tile_fields_reference.hpp"

#include <cmath>
#include <complex>
#include <cstddef>
#include <curf_internal/fft.hpp>
#include <vector>

namespace curf::ocean_surface {

  using Complex = std::complex<double>;

  Complex field_spectrum(TileField field,
                         const BinWavenumber& bin,
                         Complex sum,
                         Complex difference) {
    if (bin.k_rad_m == 0.0) return {0.0, 0.0};
    const Complex i_unit(0.0, 1.0);
    const double kx = bin.kx_rad_m;
    const double ky = bin.ky_rad_m;
    const double k = bin.k_rad_m;
    switch (field) {
      case TileField::elevation:
        return sum;
      case TileField::slope_x:
        return i_unit * kx * sum;
      case TileField::slope_y:
        return i_unit * ky * sum;
      case TileField::displacement_x:
        return i_unit * (kx / k) * sum;
      case TileField::displacement_y:
        return i_unit * (ky / k) * sum;
      case TileField::displacement_xx:
        return -(kx * kx / k) * sum;
      case TileField::displacement_yy:
        return -(ky * ky / k) * sum;
      case TileField::displacement_xy:
        return -(kx * ky / k) * sum;
      case TileField::velocity_u:
        return (bin.omega_rad_s * kx / k) * difference;
      case TileField::velocity_v:
        return (bin.omega_rad_s * ky / k) * difference;
      case TileField::velocity_w:
        return -i_unit * bin.omega_rad_s * difference;
      case TileField::elevation_xx:
        return -(kx * kx) * sum;
      case TileField::elevation_yy:
        return -(ky * ky) * sum;
      case TileField::elevation_xy:
        return -(kx * ky) * sum;
    }
    return {0.0, 0.0};
  }

  Status evaluate_tile_host(const SeaParameters& parameters,
                            const TileBand& tile,
                            const std::vector<std::complex<double>>& h0,
                            double t_s,
                            TileField field,
                            std::vector<double>& out) {
    const Status tile_status = check_tile_band(tile);
    if (!is_ok(tile_status)) return tile_status;
    const int n = tile.n;
    const std::size_t point_count = static_cast<std::size_t>(n) * n;
    if (h0.size() != point_count) return invalid("h0 must hold N*N bins");
    if (!std::isfinite(t_s)) return invalid("t_s must be finite");
    const int field_index = static_cast<int>(field);
    if (field_index < 0 || field_index >= kTileFieldCount) return invalid("unknown tile field");

    const double step_rad_m = 2.0 * kPi / tile.size_m;
    const double current_x_mps = parameters.current_mps[0];
    const double current_y_mps = parameters.current_mps[1];
    // h0 is zero at k = 0 and on the Nyquist row and column, whatever the caller passed.
    std::vector<Complex> held_h0 = h0;
    for (int jy = 0; jy < n; ++jy) {
      for (int ix = 0; ix < n; ++ix) {
        if (is_excluded_bin(ix, jy, n)) held_h0[static_cast<std::size_t>(jy) * n + ix] = {0.0, 0.0};
      }
    }

    std::vector<Complex> spectrum(point_count);
    for (int jy = 0; jy < n; ++jy) {
      for (int ix = 0; ix < n; ++ix) {
        const BinWavenumber bin = bin_wavenumber(ix, jy, n, step_rad_m);
        const BinPhases phases = bin_phases(bin.kx_rad_m,
                                            bin.ky_rad_m,
                                            bin.omega_rad_s,
                                            current_x_mps,
                                            current_y_mps,
                                            t_s);

        const std::size_t bin_index = static_cast<std::size_t>(jy) * n + ix;
        const std::size_t negated_index =
            static_cast<std::size_t>(negated_bin_index(jy, n)) * n + negated_bin_index(ix, n);
        const Complex h_plus = held_h0[bin_index] * std::polar(1.0, -phases.plus_rad);
        const Complex h_minus =
            std::conj(held_h0[negated_index]) * std::polar(1.0, phases.minus_rad);
        spectrum[bin_index] = field_spectrum(field, bin, h_plus + h_minus, h_plus - h_minus);
      }
    }

    internal::fft_2d(spectrum,
                     static_cast<std::size_t>(n),
                     static_cast<std::size_t>(n),
                     internal::FftDirection::inverse);

    double offset = 0.0;
    if (field == TileField::velocity_u) offset = current_x_mps;
    if (field == TileField::velocity_v) offset = current_y_mps;
    out.resize(point_count);
    for (std::size_t point = 0; point < point_count; ++point)
      out[point] = spectrum[point].real() + offset;
    return success();
  }

}  // namespace curf::ocean_surface
