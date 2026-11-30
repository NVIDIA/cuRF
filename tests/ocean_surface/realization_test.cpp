// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host checks of initial_spectrum (docs/explanation/simulation/physics/ocean-surface.md): band
// membership and the zero bins, determinism, bit-identical shared bins across N, draws keyed only
// by (seed, tile_index, i, j) and consistent with the documented Philox words, and the statistics
// of the draws: E|h0|^2 = Phi dk^2 / 2 in every |k| shell and direction, Gaussian xi1 and xi2.
// The first argument names the check; ctest registers each as ocean_surface.realization.<check>.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "cascade/cascade_plan.hpp"
#include "cascade/initial_spectrum.hpp"
#include "spectrum/sea_inputs.hpp"
#include "spectrum/spectrum.hpp"
#include "test_support.hpp"
#include "tile_support.hpp"

namespace {

  namespace os = curf::ocean_surface;
  namespace support = ocean_surface_test;
  using support::CheckLog;
  using support::format;
  using support::kPi;
  using support::kTwoPi;
  using support::Membership;
  using support::SeaCase;
  using support::Spectrum;

  // Tolerances.
  constexpr double kDrawRelativeTolerance = 1e-9;
  constexpr double kComponentMismatchTolerance = 0x1p-49;
  constexpr double kAmplitudeRelativeTolerance = 1e-12;
  constexpr double kMinimumPValue = 1e-4;
  constexpr double kZScoreBound = 5.0;
  constexpr double kChiSquareFunctionTolerance = 1e-12;

  // Bins whose Phi dk^2 is below this (m^2) carry no measurable draw and are skipped.
  constexpr double kSmallestBinVariance = 1e-250;
  constexpr std::uint64_t kSeed = 7;

  // Bands are chosen so no bin lies within 1e-3 (relative) of an edge, and every k_hi is at
  // most 0.8 of the tile's Nyquist. kScaledTile holds the same (i, j) bins as kCoarseTile.
  const os::TileBand kCoarseTile{1000.0, 256, 0.04, 0.6};
  const os::TileBand kCoarseTileLargeN{1000.0, 512, 0.04, 0.6};
  const os::TileBand kScaledTile{640.0, 256, 0.0625, 0.9375};
  const os::TileBand kFineTile{79.0, 256, 0.65, 8.0};
  const os::TileBand kWideTile{1000.0, 512, 0.04, 1.28};

  std::string describe(const os::TileBand& tile) {
    return "L " + format(tile.size_m) + " m, N " + std::to_string(tile.n) + ", band [" +
           format(tile.k_lo_rad_m) + ", " + format(tile.k_hi_rad_m) + ") rad/m";
  }

  bool realize(CheckLog& log,
               const SeaCase& sea,
               const os::TileBand& tile,
               int tile_index,
               os::SeaParameters& parameters,
               Spectrum& h0) {
    if (!support::resolve_parameters(log, sea, parameters)) {
      return false;
    }
    if (!support::quiet_status_ok(
            log,
            "initial_spectrum (" + describe(tile) + ", tile " + std::to_string(tile_index) + ")",
            os::initial_spectrum(parameters, tile, tile_index, h0))) {
      return false;
    }
    return log.equal("h0 size (" + describe(tile) + ")",
                     static_cast<std::int64_t>(h0.size()),
                     static_cast<std::int64_t>(tile.n) * tile.n);
  }

  bool same_bits(std::complex<double> left, std::complex<double> right) {
    return std::bit_cast<std::uint64_t>(left.real()) ==
               std::bit_cast<std::uint64_t>(right.real()) &&
           std::bit_cast<std::uint64_t>(left.imag()) == std::bit_cast<std::uint64_t>(right.imag());
  }

  // The standard-normal pair xi = xi1 + i xi2 of an inside bin: h0 / (0.5 sqrt(Phi dk^2)).
  struct NormalizedDraw {
    int i;
    int j;
    std::complex<double> xi;
    double offset_from_mean_direction_rad;
    double k_rad_m;
  };

  // Every inside bin whose Phi dk^2 exceeds kSmallestBinVariance.
  std::vector<NormalizedDraw> normalized_draws(const os::SeaParameters& parameters,
                                               const os::TileBand& tile,
                                               const Spectrum& h0) {
    std::vector<NormalizedDraw> draws;
    const double bin_rad_m = support::bin_spacing_rad_m(tile.size_m);
    const int half = tile.n / 2;
    for (int j = -half + 1; j < half; ++j) {
      for (int i = -half + 1; i < half; ++i) {
        if (support::membership(tile, i, j) != Membership::inside) {
          continue;
        }
        const double kx_rad_m = i * bin_rad_m;
        const double ky_rad_m = j * bin_rad_m;
        const double bin_variance_m2 =
            os::wavenumber_density(parameters, kx_rad_m, ky_rad_m) * bin_rad_m * bin_rad_m;
        if (!(bin_variance_m2 > kSmallestBinVariance)) {
          continue;
        }
        const std::complex<double> xi =
            h0[support::bin_offset(i, j, tile.n)] / (0.5 * std::sqrt(bin_variance_m2));
        const double offset_rad =
            std::remainder(std::atan2(ky_rad_m, kx_rad_m) - parameters.direction_rad, kTwoPi);
        draws.push_back({i, j, xi, offset_rad, std::hypot(kx_rad_m, ky_rad_m)});
      }
    }
    return draws;
  }

  // Two-sided p-value of a group of M bins: 4 sum(|h0|^2 / (Phi dk^2)) = sum |xi|^2 is
  // chi-square with 2M degrees of freedom when E|h0|^2 = Phi dk^2 / 2.
  double group_p_value(double sum_of_xi_squared, std::int64_t bin_count) {
    const double upper =
        support::regularized_upper_gamma(static_cast<double>(bin_count), 0.5 * sum_of_xi_squared);
    return 2.0 * std::min(upper, 1.0 - upper);
  }

  // Pearson chi-square p-value of counts against equal expected counts.
  double uniform_counts_p_value(const std::vector<std::int64_t>& counts) {
    std::int64_t total = 0;
    for (const std::int64_t count : counts) {
      total += count;
    }
    const double expected = static_cast<double>(total) / counts.size();
    double statistic = 0.0;
    for (const std::int64_t count : counts) {
      statistic += (count - expected) * (count - expected) / expected;
    }
    return support::chi_square_upper_tail(statistic, static_cast<int>(counts.size()) - 1);
  }

  // ---- Checks ----

  int reference_statistics() {
    CheckLog log("ocean_surface.realization.reference_statistics");
    // Closed forms: nu = 1: erfc(sqrt(x/2)); nu = 2: exp(-x/2); nu = 3: erfc(sqrt(x/2)) +
    // sqrt(2x/pi) exp(-x/2); nu = 4: exp(-x/2) (1 + x/2).
    for (double x : {0.3, 2.0, 7.0, 30.0, 80.0}) {
      const double root = std::sqrt(0.5 * x);
      const double half_exponential = std::exp(-0.5 * x);
      log.near_rel("Q chi-square nu 1, x " + format(x),
                   support::chi_square_upper_tail(x, 1),
                   std::erfc(root),
                   kChiSquareFunctionTolerance);
      log.near_rel("Q chi-square nu 2, x " + format(x),
                   support::chi_square_upper_tail(x, 2),
                   half_exponential,
                   kChiSquareFunctionTolerance);
      log.near_rel("Q chi-square nu 3, x " + format(x),
                   support::chi_square_upper_tail(x, 3),
                   std::erfc(root) + std::sqrt(2.0 * x / kPi) * half_exponential,
                   kChiSquareFunctionTolerance);
      log.near_rel("Q chi-square nu 4, x " + format(x),
                   support::chi_square_upper_tail(x, 4),
                   half_exponential * (1.0 + 0.5 * x),
                   kChiSquareFunctionTolerance);
    }
    // Large degrees of freedom (the group tests use up to about 2.6e5): the median of
    // chi-square(nu) is about nu (1 - 2/(9 nu))^3, so Q there is 0.5 to O(1/nu).
    for (double degrees : {200.0, 2.0e4, 2.6e5}) {
      const double median = degrees * std::pow(1.0 - 2.0 / (9.0 * degrees), 3.0);
      log.near_abs("Q at the chi-square median, nu " + format(degrees),
                   support::regularized_upper_gamma(0.5 * degrees, 0.5 * median),
                   0.5,
                   1e-3);
    }
    return log.finish();
  }

  int band_membership() {
    CheckLog log("ocean_surface.realization.band_membership");
    struct Case {
      os::TileBand tile;
      int tile_index;
    };
    for (const Case& entry : {Case{kCoarseTile, 0}, Case{kFineTile, 1}}) {
      const os::TileBand& tile = entry.tile;
      const std::string label = describe(tile);
      log.equal(label + ": bins within 1e-13 of an edge (setup)", support::tied_bin_count(tile), 0);
      os::SeaParameters parameters{};
      Spectrum h0;
      if (!realize(log,
                   SeaCase{4, 30.0, 0.0, 0.0, kSeed},
                   tile,
                   entry.tile_index,
                   parameters,
                   h0)) {
        continue;
      }
      const double bin_rad_m = support::bin_spacing_rad_m(tile.size_m);
      std::int64_t outside_nonzero = 0;
      std::int64_t nyquist_nonzero = 0;
      std::int64_t inside_bins = 0;
      std::int64_t inside_with_density = 0;
      std::int64_t inside_zero_with_density = 0;
      std::int64_t nonzero_without_density = 0;
      std::int64_t nonfinite = 0;
      for (int position_j = 0; position_j < tile.n; ++position_j) {
        for (int position_i = 0; position_i < tile.n; ++position_i) {
          const int i = support::signed_index(position_i, tile.n);
          const int j = support::signed_index(position_j, tile.n);
          const std::complex<double> value =
              h0[static_cast<std::size_t>(position_j) * tile.n + position_i];
          const bool nonzero = value != std::complex<double>{};
          nonfinite += std::isfinite(value.real()) && std::isfinite(value.imag()) ? 0 : 1;
          if (support::membership(tile, i, j) != Membership::inside) {
            outside_nonzero += nonzero ? 1 : 0;
            nyquist_nonzero += nonzero && !support::off_nyquist(i, j, tile.n) ? 1 : 0;
            continue;
          }
          ++inside_bins;
          const double density_m4 =
              os::wavenumber_density(parameters, i * bin_rad_m, j * bin_rad_m);
          const bool has_density = density_m4 * bin_rad_m * bin_rad_m > kSmallestBinVariance;
          inside_with_density += has_density ? 1 : 0;
          inside_zero_with_density += has_density && !nonzero ? 1 : 0;
          nonzero_without_density += density_m4 == 0.0 && nonzero ? 1 : 0;
        }
      }
      log.note(label + ": " + std::to_string(inside_bins) + " bins inside the band, " +
               std::to_string(inside_with_density) + " with Phi dk^2 > 1e-250");
      log.is_true(label + ": h0 at k = 0 is exactly 0", h0[0] == std::complex<double>{});
      log.equal(label + ": nonzero bins outside the band (incl. k = 0, Nyquist)",
                outside_nonzero,
                0);
      log.equal(label + ": nonzero bins on the Nyquist row or column", nyquist_nonzero, 0);
      log.equal(label + ": zero bins inside the band where Phi dk^2 > 1e-250",
                inside_zero_with_density,
                0);
      log.equal(label + ": nonzero bins inside the band where Phi = 0", nonzero_without_density, 0);
      log.equal(label + ": nonfinite values", nonfinite, 0);
      log.is_true(label + ": the band holds bins", inside_with_density > 1000);
    }
    return log.finish();
  }

  int deterministic() {
    CheckLog log("ocean_surface.realization.deterministic");
    const SeaCase sea{4, 30.0, 0.0, 0.0, kSeed};
    SeaCase next_seed = sea;
    next_seed.seed = kSeed + 1;
    os::SeaParameters parameters{};
    os::SeaParameters next_seed_parameters{};
    Spectrum first;
    Spectrum second;
    Spectrum other_seed;
    Spectrum fine_tile_1;
    Spectrum fine_tile_2;
    if (!realize(log, sea, kCoarseTile, 0, parameters, first) ||
        !realize(log, sea, kCoarseTile, 0, parameters, second) ||
        !realize(log, next_seed, kCoarseTile, 0, next_seed_parameters, other_seed) ||
        !realize(log, sea, kFineTile, 1, parameters, fine_tile_1) ||
        !realize(log, sea, kFineTile, 2, parameters, fine_tile_2)) {
      return log.finish();
    }
    log.is_true("two calls are bit-identical",
                std::memcmp(first.data(), second.data(), first.size() * sizeof(first[0])) == 0);

    // Continuous draws coincide with probability 0, so no compared bin may be equal.
    const std::vector<NormalizedDraw> coarse_draws =
        normalized_draws(parameters, kCoarseTile, first);
    std::int64_t equal_under_next_seed = 0;
    for (const NormalizedDraw& draw : coarse_draws) {
      const std::size_t offset = support::bin_offset(draw.i, draw.j, kCoarseTile.n);
      equal_under_next_seed += first[offset] == other_seed[offset] ? 1 : 0;
    }
    const std::vector<NormalizedDraw> fine_draws =
        normalized_draws(parameters, kFineTile, fine_tile_1);
    std::int64_t equal_under_next_tile_index = 0;
    for (const NormalizedDraw& draw : fine_draws) {
      const std::size_t offset = support::bin_offset(draw.i, draw.j, kFineTile.n);
      equal_under_next_tile_index += fine_tile_1[offset] == fine_tile_2[offset] ? 1 : 0;
    }
    log.note(std::to_string(coarse_draws.size()) + " and " + std::to_string(fine_draws.size()) +
             " bins with Phi dk^2 > 1e-250 compared");
    log.is_true("bins compared", coarse_draws.size() > 1000 && fine_draws.size() > 1000);
    log.equal("bins equal under seed + 1 (tile 0)", equal_under_next_seed, 0);
    log.equal("bins equal under tile_index 2 vs 1 (fine tile)", equal_under_next_tile_index, 0);
    return log.finish();
  }

  int shared_bins_across_n() {
    CheckLog log("ocean_surface.realization.shared_bins_across_n");
    os::SeaParameters parameters{};
    Spectrum small;
    Spectrum large;
    if (!realize(log, SeaCase{4, 30.0, 0.0, 0.0, kSeed}, kCoarseTile, 0, parameters, small) ||
        !realize(log, SeaCase{4, 30.0, 0.0, 0.0, kSeed}, kCoarseTileLargeN, 0, parameters, large)) {
      return log.finish();
    }
    const int small_half = kCoarseTile.n / 2;
    const int large_half = kCoarseTileLargeN.n / 2;
    std::int64_t shared_nonzero = 0;
    std::int64_t mismatched = 0;
    std::int64_t large_only_nonzero = 0;
    for (int j = -large_half; j < large_half; ++j) {
      for (int i = -large_half; i < large_half; ++i) {
        const std::complex<double> large_value =
            large[support::bin_offset(i, j, kCoarseTileLargeN.n)];
        if (i > -small_half && i < small_half && j > -small_half && j < small_half) {
          const std::complex<double> small_value = small[support::bin_offset(i, j, kCoarseTile.n)];
          mismatched += same_bits(small_value, large_value) ? 0 : 1;
          shared_nonzero += small_value != std::complex<double>{} ? 1 : 0;
        } else {
          large_only_nonzero += large_value != std::complex<double>{} ? 1 : 0;
        }
      }
    }
    log.note("N 256 and 512 at L 1000 m share " + std::to_string(shared_nonzero) + " nonzero bins");
    log.is_true("shared nonzero bins", shared_nonzero > 1000);
    log.equal("shared bins that differ in any bit", mismatched, 0);
    log.equal("nonzero bins of N 512 outside the N 256 square (band ends at 95.5 dk)",
              large_only_nonzero,
              0);
    return log.finish();
  }

  int draw_independent_of_tile_and_sea() {
    CheckLog log("ocean_surface.realization.draw_independent_of_tile_and_sea");
    os::SeaParameters coarse_parameters{};
    os::SeaParameters scaled_parameters{};
    os::SeaParameters rougher_parameters{};
    Spectrum coarse;
    Spectrum scaled;
    Spectrum rougher;
    if (!realize(log,
                 SeaCase{4, 30.0, 0.0, 0.0, kSeed},
                 kCoarseTile,
                 0,
                 coarse_parameters,
                 coarse) ||
        !realize(log,
                 SeaCase{4, 30.0, 0.0, 0.0, kSeed},
                 kScaledTile,
                 0,
                 scaled_parameters,
                 scaled) ||
        !realize(log,
                 SeaCase{6, -100.0, 0.0, 0.0, kSeed},
                 kCoarseTile,
                 0,
                 rougher_parameters,
                 rougher)) {
      return log.finish();
    }
    // Index the other realizations' draws by bin.
    std::map<std::pair<int, int>, std::complex<double>> scaled_draws;
    for (const NormalizedDraw& draw : normalized_draws(scaled_parameters, kScaledTile, scaled)) {
      if (std::abs(draw.offset_from_mean_direction_rad) <= 0.75 * kPi) {
        scaled_draws[{draw.i, draw.j}] = draw.xi;
      }
    }
    std::map<std::pair<int, int>, std::complex<double>> rougher_draws;
    for (const NormalizedDraw& draw : normalized_draws(rougher_parameters, kCoarseTile, rougher)) {
      if (std::abs(draw.offset_from_mean_direction_rad) <= 0.75 * kPi) {
        rougher_draws[{draw.i, draw.j}] = draw.xi;
      }
    }
    double worst_scaled = 0.0;
    double worst_rougher = 0.0;
    std::int64_t scaled_compared = 0;
    std::int64_t rougher_compared = 0;
    for (const NormalizedDraw& draw : normalized_draws(coarse_parameters, kCoarseTile, coarse)) {
      if (std::abs(draw.offset_from_mean_direction_rad) > 0.75 * kPi) {
        continue;
      }
      const auto scaled_match = scaled_draws.find({draw.i, draw.j});
      if (scaled_match != scaled_draws.end()) {
        worst_scaled =
            support::worst_of(worst_scaled,
                              std::abs(scaled_match->second - draw.xi) / std::abs(draw.xi));
        ++scaled_compared;
      }
      const auto rougher_match = rougher_draws.find({draw.i, draw.j});
      if (rougher_match != rougher_draws.end()) {
        worst_rougher =
            support::worst_of(worst_rougher,
                              std::abs(rougher_match->second - draw.xi) / std::abs(draw.xi));
        ++rougher_compared;
      }
    }
    log.note(std::to_string(scaled_compared) + " bins compared at L 640 m, " +
             std::to_string(rougher_compared) + " for sea state 6 at -100 deg");
    log.is_true("bins compared", scaled_compared > 1000 && rougher_compared > 1000);
    log.at_most("xi at L 640 m vs L 1000 m, same (seed, tile, i, j), worst relative",
                worst_scaled,
                kDrawRelativeTolerance);
    log.at_most("xi for sea state 6 vs 4, same (seed, tile, i, j), worst relative",
                worst_rougher,
                kDrawRelativeTolerance);
    return log.finish();
  }

  // The draw is pinned: w0..w3 are lanes 0..3 of one Philox block,
  // u1 = (double((uint64(w0) << 20) | (w1 >> 12)) + 0.5) 2^-52, u2 likewise from (w2, w3),
  // xi1 = sqrt(-2 ln u1) cos(2 pi u2), xi2 = sqrt(-2 ln u1) sin(2 pi u2). The test rebuilds
  // xi1 and xi2 bit for bit. The rounding is not pinned for the amplitude
  // a = 0.5 sqrt(Phi dk^2), so h0 = a (xi1 + i xi2) is checked through a: the two components
  // must give the same a to within a few roundings of a * xi and h0 / xi (2^-49), and a
  // must equal 0.5 sqrt(Phi dk^2) to 1e-12. Any other word, bit layout or sin/cos choice
  // changes xi by far more than 2^-51.
  void check_keying(CheckLog& log,
                    const std::string& label,
                    const os::SeaParameters& parameters,
                    const os::TileBand& tile,
                    const Spectrum& h0,
                    int tile_index) {
    const double bin_rad_m = support::bin_spacing_rad_m(tile.size_m);
    const int half = tile.n / 2;
    std::int64_t keyed = 0;
    std::int64_t bitwise = 0;
    double worst_component_mismatch = 0.0;
    double worst_amplitude = 0.0;
    std::int64_t negative_amplitude = 0;
    for (int j = -half + 1; j < half; ++j) {
      for (int i = -half + 1; i < half; ++i) {
        if (support::membership(tile, i, j) != Membership::inside) {
          continue;
        }
        const double density_m4 = os::wavenumber_density(parameters, i * bin_rad_m, j * bin_rad_m);
        const double bin_variance_m2 = density_m4 * bin_rad_m * bin_rad_m;
        if (!(bin_variance_m2 > kSmallestBinVariance)) {
          continue;
        }
        const std::complex<double> xi = support::spectrum_draw(parameters.seed, tile_index, i, j);
        const std::complex<double> value = h0[support::bin_offset(i, j, tile.n)];
        const double amplitude_m = 0.5 * std::sqrt(bin_variance_m2);
        const double from_real = value.real() / xi.real();
        const double from_imaginary = value.imag() / xi.imag();
        ++keyed;
        negative_amplitude += from_real > 0.0 && from_imaginary > 0.0 ? 0 : 1;
        worst_component_mismatch =
            support::worst_of(worst_component_mismatch,
                              std::abs(from_real - from_imaginary) / amplitude_m);
        worst_amplitude = support::worst_of(
            worst_amplitude,
            std::abs(0.5 * (from_real + from_imaginary) - amplitude_m) / amplitude_m);
        const std::complex<double> literal{0.5 * xi.real() * std::sqrt(bin_variance_m2),
                                           0.5 * xi.imag() * std::sqrt(bin_variance_m2)};
        bitwise += same_bits(value, literal) ? 1 : 0;
      }
    }
    log.note(label + ": " + std::to_string(bitwise) + " of " + std::to_string(keyed) +
             " bins equal 0.5 xi sqrt(Phi dk^2) bit for bit (informative; the amplitude "
             "rounding is not pinned)");
    log.at_least(label + ": bins keyed", static_cast<double>(keyed), 1000.0);
    log.equal(label + ": bins whose h0 / xi is not positive in both components",
              negative_amplitude,
              0);
    log.at_most(label + ": max |h0.re / xi1 - h0.im / xi2| / a (xi rebuilt bit for bit)",
                worst_component_mismatch,
                kComponentMismatchTolerance);
    log.at_most(label + ": max |h0 / xi - 0.5 sqrt(Phi dk^2)| / a",
                worst_amplitude,
                kAmplitudeRelativeTolerance);
  }

  int draw_keying() {
    CheckLog log("ocean_surface.realization.draw_keying");
    os::SeaParameters coarse_parameters{};
    os::SeaParameters fine_parameters{};
    Spectrum coarse;
    Spectrum fine;
    if (!realize(log,
                 SeaCase{4, 30.0, 0.0, 0.0, kSeed},
                 kCoarseTile,
                 0,
                 coarse_parameters,
                 coarse) ||
        !realize(log, SeaCase{4, 30.0, 0.0, 0.0, kSeed}, kFineTile, 1, fine_parameters, fine)) {
      return log.finish();
    }
    check_keying(log,
                 "tile 0 (" + describe(kCoarseTile) + ")",
                 coarse_parameters,
                 kCoarseTile,
                 coarse,
                 0);
    check_keying(log, "tile 1 (" + describe(kFineTile) + ")", fine_parameters, kFineTile, fine, 1);
    return log.finish();
  }

  int power_normalization() {
    CheckLog log("ocean_surface.realization.power_normalization");
    log.equal("bins within 1e-13 of an edge (setup)", support::tied_bin_count(kWideTile), 0);
    os::SeaParameters parameters{};
    Spectrum h0;
    if (!realize(log, SeaCase{4, 30.0, 0.0, 0.0, kSeed}, kWideTile, 0, parameters, h0)) {
      return log.finish();
    }
    const std::vector<NormalizedDraw> draws = normalized_draws(parameters, kWideTile, h0);
    const std::int64_t bin_count = static_cast<std::int64_t>(draws.size());
    log.note(std::to_string(bin_count) + " bins with Phi dk^2 > 1e-250 in " + describe(kWideTile));

    constexpr int kShellCount = 8;
    constexpr int kSectorCount = 12;
    std::vector<double> shell_sums(kShellCount, 0.0);
    std::vector<std::int64_t> shell_counts(kShellCount, 0);
    std::vector<double> sector_sums(kSectorCount, 0.0);
    std::vector<std::int64_t> sector_counts(kSectorCount, 0);
    double total = 0.0;
    const double log_band_ratio = std::log(kWideTile.k_hi_rad_m / kWideTile.k_lo_rad_m);
    for (const NormalizedDraw& draw : draws) {
      const double xi_squared = std::norm(draw.xi);
      total += xi_squared;
      const int shell =
          std::min(kShellCount - 1,
                   static_cast<int>(kShellCount * std::log(draw.k_rad_m / kWideTile.k_lo_rad_m) /
                                    log_band_ratio));
      const int sector = std::min(
          kSectorCount - 1,
          static_cast<int>(kSectorCount * (draw.offset_from_mean_direction_rad + kPi) / kTwoPi));
      shell_sums[shell] += xi_squared;
      ++shell_counts[shell];
      sector_sums[sector] += xi_squared;
      ++sector_counts[sector];
    }

    // E|h0|^2 / (Phi dk^2) = 0.25 E|xi|^2 = 0.5.
    log.note("mean |h0|^2 / (Phi dk^2) = " + format(0.25 * total / bin_count, 8) +
             " (expected 0.5)");
    log.at_least("all bins: two-sided p of sum |xi|^2 ~ chi-square(2M)",
                 group_p_value(total, bin_count),
                 kMinimumPValue);
    // Each group's two-sided p, against the family threshold split over the groups.
    for (int shell = 0; shell < kShellCount; ++shell) {
      const double inner = kWideTile.k_lo_rad_m * std::exp(log_band_ratio * shell / kShellCount);
      const double outer =
          kWideTile.k_lo_rad_m * std::exp(log_band_ratio * (shell + 1) / kShellCount);
      log.note("shell [" + format(inner, 4) + ", " + format(outer, 4) + ") rad/m: " +
               std::to_string(shell_counts[shell]) + " bins, mean |h0|^2/(Phi dk^2) " +
               format(0.25 * shell_sums[shell] / shell_counts[shell], 6));
      log.at_least("shell " + std::to_string(shell) + ": two-sided p",
                   group_p_value(shell_sums[shell], shell_counts[shell]),
                   kMinimumPValue / kShellCount);
    }
    for (int sector = 0; sector < kSectorCount; ++sector) {
      const double start_deg = -180.0 + 30.0 * sector;
      log.note("direction offset [" + format(start_deg) + ", " + format(start_deg + 30.0) +
               ") deg: " + std::to_string(sector_counts[sector]) + " bins, mean " +
               format(0.25 * sector_sums[sector] / sector_counts[sector], 6));
      log.at_least("sector " + std::to_string(sector) + ": two-sided p",
                   group_p_value(sector_sums[sector], sector_counts[sector]),
                   kMinimumPValue / kSectorCount);
    }
    return log.finish();
  }

  int draw_statistics() {
    CheckLog log("ocean_surface.realization.draw_statistics");
    os::SeaParameters parameters{};
    Spectrum h0;
    if (!realize(log, SeaCase{4, 30.0, 0.0, 0.0, kSeed}, kWideTile, 0, parameters, h0)) {
      return log.finish();
    }
    const std::vector<NormalizedDraw> draws = normalized_draws(parameters, kWideTile, h0);
    const double bin_count = static_cast<double>(draws.size());
    constexpr int kHistogramBins = 20;
    std::vector<std::int64_t> radial_counts(kHistogramBins, 0);
    std::vector<std::int64_t> angle_counts(kHistogramBins, 0);
    support::CompensatedSum real_sum;
    support::CompensatedSum imaginary_sum;
    support::CompensatedSum real_squares;
    support::CompensatedSum imaginary_squares;
    support::CompensatedSum products;
    for (const NormalizedDraw& draw : draws) {
      const double real = draw.xi.real();
      const double imaginary = draw.xi.imag();
      real_sum.add(real);
      imaginary_sum.add(imaginary);
      real_squares.add(real * real);
      imaginary_squares.add(imaginary * imaginary);
      products.add(real * imaginary);
      // For a standard complex normal, exp(-|xi|^2/2) and arg(xi)/2pi are uniform on (0, 1).
      const double radial_uniform = std::exp(-0.5 * std::norm(draw.xi));
      const double angle_uniform = std::atan2(imaginary, real) / kTwoPi + 0.5;
      radial_counts[std::min(kHistogramBins - 1,
                             static_cast<int>(kHistogramBins * radial_uniform))]++;
      angle_counts[std::min(kHistogramBins - 1,
                            static_cast<int>(kHistogramBins * angle_uniform))]++;
    }
    const double root_count = std::sqrt(bin_count);
    log.note(format(bin_count) + " draws");
    // Standard errors: mean 1/sqrt(M); variance sqrt(2/M); covariance 1/sqrt(M).
    log.at_most("|z| of mean xi1",
                std::abs(real_sum.value() / bin_count) * root_count,
                kZScoreBound);
    log.at_most("|z| of mean xi2",
                std::abs(imaginary_sum.value() / bin_count) * root_count,
                kZScoreBound);
    log.at_most("|z| of var xi1 - 1",
                std::abs(real_squares.value() / bin_count - 1.0) / std::sqrt(2.0 / bin_count),
                kZScoreBound);
    log.at_most("|z| of var xi2 - 1",
                std::abs(imaginary_squares.value() / bin_count - 1.0) / std::sqrt(2.0 / bin_count),
                kZScoreBound);
    log.at_most("|z| of cov(xi1, xi2)",
                std::abs(products.value() / bin_count) * root_count,
                kZScoreBound);
    log.at_least("exp(-|xi|^2/2) uniform: chi-square p (20 bins)",
                 uniform_counts_p_value(radial_counts),
                 kMinimumPValue);
    log.at_least("arg(xi) uniform: chi-square p (20 bins)",
                 uniform_counts_p_value(angle_counts),
                 kMinimumPValue);
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"reference_statistics", reference_statistics},
      {"band_membership", band_membership},
      {"deterministic", deterministic},
      {"shared_bins_across_n", shared_bins_across_n},
      {"draw_independent_of_tile_and_sea", draw_independent_of_tile_and_sea},
      {"draw_keying", draw_keying},
      {"power_normalization", power_normalization},
      {"draw_statistics", draw_statistics},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::cerr << "usage: curf_ocean_surface_realization_test <check>\n";
    return 2;
  }
  return found->second();
}
