// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Tessendorf initial spectrum of one tile from keyed Philox normals.
 *
 * The draw of bin (i, j) uses key = make_key(seed, kSpectrumNamespace,
 * tile_index) and DrawIndex{0, carrier_index, 0..3} with carrier_index =
 * uint32(i + 32768) | (uint32(j + 32768) << 16). Draws 0..3 are the four lanes w0..w3 of
 * one Philox block. Box-Muller in FP64 on two 52-bit open uniforms:
 *   u1 = (double((uint64(w0) << 20) | (w1 >> 12)) + 0.5) * 2^-52,
 *   u2 = (double((uint64(w2) << 20) | (w3 >> 12)) + 0.5) * 2^-52,
 *   xi1 = sqrt(-2 ln u1) cos(2 pi u2),  xi2 = sqrt(-2 ln u1) sin(2 pi u2),
 * with std::log, std::cos and std::sin. u lies in [2^-53, 1 - 2^-53], so ln u is finite.
 */
#include "cascade/initial_spectrum.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/core/constants.hpp>
#include <curf/core/rng.hpp>
#include <limits>

#include "spectrum/spectrum.hpp"

namespace curf::ocean_surface {
  namespace {

    constexpr std::uint64_t kSpectrumNamespace = 0xe463c68d9c12d323ULL;

    // The plan's minimum tile size.
    constexpr int kMinTileSize = 16;

    // Offset that makes a signed wavenumber index a 16-bit unsigned field; |i| < 2^15
    // because N <= kMaxTileSize.
    constexpr int kIndexOffset = 32768;
    static_assert(kMaxTileSize / 2 < kIndexOffset);

    // An open uniform from 52 random bits: 32 from high_word, 20 from low_word.
    double open_uniform(std::uint32_t high_word, std::uint32_t low_word) {
      const std::uint64_t bits = (static_cast<std::uint64_t>(high_word) << 20) | (low_word >> 12);
      return (static_cast<double>(bits) + 0.5) * 0x1p-52;
    }

    // The two standard normals of bin (i, j).
    void bin_normals(RngKey key, int i, int j, double& xi1, double& xi2) {
      const std::uint32_t carrier_index = static_cast<std::uint32_t>(i + kIndexOffset) |
                                          (static_cast<std::uint32_t>(j + kIndexOffset) << 16);
      rng::Words counter{};
      std::uint32_t lane = 0;
      // Draw 0 selects counter word c3 = 0 and lane 0; draws 1..3 are lanes 1..3 of the
      // same block, so one Philox call gives all four words.
      rng::counter_for(key, rng::DrawIndex{0, carrier_index, 0}, counter, lane);
      const rng::Words words = rng::philox4x32_10(counter, key.k0);

      const double radial_uniform = open_uniform(words.v[0], words.v[1]);
      const double angular_uniform = open_uniform(words.v[2], words.v[3]);
      const double radius = std::sqrt(-2.0 * std::log(radial_uniform));
      const double angle_rad = 2.0 * curf::kPi * angular_uniform;
      xi1 = radius * std::cos(angle_rad);
      xi2 = radius * std::sin(angle_rad);
    }

  }  // namespace

  Status check_tile_band(const TileBand& tile) {
    if (tile.n < kMinTileSize || tile.n > kMaxTileSize || tile.n % 2 != 0)
      return invalid("tile n must be even and in [16, 4096]");
    if (!std::isfinite(tile.size_m) || tile.size_m <= 0.0)
      return invalid("tile size_m must be finite and > 0");
    if (!(tile.k_lo_rad_m >= 0.0 && tile.k_lo_rad_m < tile.k_hi_rad_m))
      return invalid("tile band must satisfy 0 <= k_lo < k_hi");
    return success();
  }

  Status initial_spectrum(const SeaParameters& parameters,
                          const TileBand& tile,
                          int tile_index,
                          std::vector<std::complex<double>>& h0) {
    return initial_spectrum(parameters,
                            tile,
                            tile_index,
                            0.0,
                            std::numeric_limits<double>::infinity(),
                            h0);
  }

  Status initial_spectrum(const SeaParameters& parameters,
                          const TileBand& tile,
                          int tile_index,
                          double k_lo_rad_m,
                          double k_hi_rad_m,
                          std::vector<std::complex<double>>& h0) {
    h0.clear();
    const Status tile_status = check_tile_band(tile);
    if (!is_ok(tile_status)) return tile_status;
    if (tile_index < 0) return invalid("tile_index must be >= 0");

    const int n = tile.n;
    const double step_rad_m = 2.0 * curf::kPi / tile.size_m;
    const double bin_area = step_rad_m * step_rad_m;
    const RngKey key =
        rng::make_key(parameters.seed, kSpectrumNamespace, static_cast<std::uint64_t>(tile_index));
    h0.assign(static_cast<std::size_t>(n) * n, std::complex<double>(0.0, 0.0));

    for (int jy = 0; jy < n; ++jy) {
      const int j = signed_wavenumber_index(jy, n);
      if (j == -n / 2) continue;
      const double ky_rad_m = j * step_rad_m;
      for (int ix = 0; ix < n; ++ix) {
        const int i = signed_wavenumber_index(ix, n);
        if (i == -n / 2 || (i == 0 && j == 0)) continue;
        const double kx_rad_m = i * step_rad_m;
        const double k_rad_m = std::hypot(kx_rad_m, ky_rad_m);
        if (!(k_rad_m >= tile.k_lo_rad_m && k_rad_m < tile.k_hi_rad_m)) continue;
        if (!(k_rad_m >= k_lo_rad_m && k_rad_m < k_hi_rad_m)) continue;

        double xi1 = 0.0;
        double xi2 = 0.0;
        bin_normals(key, i, j, xi1, xi2);
        const double amplitude_m =
            0.5 * std::sqrt(wavenumber_density(parameters, kx_rad_m, ky_rad_m) * bin_area);
        h0[static_cast<std::size_t>(jy) * n + ix] = {amplitude_m * xi1, amplitude_m * xi2};
      }
    }
    return success();
  }

}  // namespace curf::ocean_surface
