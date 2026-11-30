// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host helpers for the one-tile tests: the FFT-order tile layout, band membership of a bin, sea
// parameters for a test case, the Philox words that key a bin's draw
// (docs/explanation/simulation/physics/ocean-surface.md, "Initial spectrum"), the evolved spectrum
// h~(k, t), and a small deterministic generator for hand-built spectra. Expected values never come
// from the plugin.

#pragma once

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <curf/core/constants.hpp>
#include <curf/core/rng.hpp>
#include <limits>
#include <string>
#include <vector>

#include "cascade/cascade_plan.hpp"
#include "spectrum/sea_inputs.hpp"
#include "test_support.hpp"

namespace ocean_surface_test {

  using Spectrum = std::vector<std::complex<double>>;

  // ---- Tile layout ----

  // Signed wavenumber index of an FFT-order position: i = position below N/2, position - N above.
  inline int signed_index(int position, int n) {
    return position < n / 2 ? position : position - n;
  }

  // FFT-order position of a signed index in [-N/2, N/2].
  inline int fft_position(int index, int n) { return index >= 0 ? index % n : index + n; }

  // Offset of bin (i, j) in an N*N array stored [j][i] in FFT order.
  inline std::size_t bin_offset(int i, int j, int n) {
    return static_cast<std::size_t>(fft_position(j, n)) * static_cast<std::size_t>(n) +
           static_cast<std::size_t>(fft_position(i, n));
  }

  // Both indices in [-N/2 + 1, N/2 - 1]: the bin is off the Nyquist row and column.
  inline bool off_nyquist(int i, int j, int n) {
    const int half = n / 2;
    return i > -half && i < half && j > -half && j < half;
  }

  inline double bin_spacing_rad_m(double size_m) { return kTwoPi / size_m; }

  enum class Membership { outside, inside, tied };

  // A bin this close (relative) to a band edge may land on either side with either rounding.
  inline constexpr double kEdgeTieMargin = 1e-13;

  // Band membership by |k| = dk * sqrt(i^2 + j^2); k = 0 and the Nyquist row
  // and column are outside.
  inline Membership membership(const curf::ocean_surface::TileBand& tile, int i, int j) {
    if (!off_nyquist(i, j, tile.n) || (i == 0 && j == 0)) {
      return Membership::outside;
    }
    const double k_rad_m =
        bin_spacing_rad_m(tile.size_m) * std::sqrt(static_cast<double>(i * i + j * j));
    if (std::abs(k_rad_m - tile.k_lo_rad_m) <= kEdgeTieMargin * tile.k_lo_rad_m ||
        std::abs(k_rad_m - tile.k_hi_rad_m) <= kEdgeTieMargin * tile.k_hi_rad_m) {
      return Membership::tied;
    }
    return k_rad_m >= tile.k_lo_rad_m && k_rad_m < tile.k_hi_rad_m ? Membership::inside
                                                                   : Membership::outside;
  }

  // Number of bins of the tile within kEdgeTieMargin of a band edge (test setups avoid them).
  inline std::int64_t tied_bin_count(const curf::ocean_surface::TileBand& tile) {
    std::int64_t count = 0;
    const int half = tile.n / 2;
    for (int j = -half + 1; j < half; ++j) {
      for (int i = -half + 1; i < half; ++i) {
        count += membership(tile, i, j) == Membership::tied ? 1 : 0;
      }
    }
    return count;
  }

  // ---- Dispersion ----

  // Intrinsic deep-water frequency sqrt(g |k|).
  inline double intrinsic_frequency_rad_s(double kx_rad_m, double ky_rad_m) {
    return std::sqrt(curf::kStandardGravity * std::hypot(kx_rad_m, ky_rad_m));
  }

  // Omega(k) = sqrt(g |k|) + k . U.
  inline double doppler_frequency_rad_s(double kx_rad_m,
                                        double ky_rad_m,
                                        const double current_mps[2]) {
    return intrinsic_frequency_rad_s(kx_rad_m, ky_rad_m) + kx_rad_m * current_mps[0] +
           ky_rad_m * current_mps[1];
  }

  // e^(-i Omega t) with Omega t formed in FP64 and reduced mod 2 pi.
  inline std::complex<double> rotation(double frequency_rad_s, double t_s) {
    return std::polar(1.0, -std::fmod(frequency_rad_s * t_s, kTwoPi));
  }

  // h0 at bin (i, j) of an FFT-order spectrum; 0 off the realizable square.
  inline std::complex<double> spectrum_at(const Spectrum& h0, int n, int i, int j) {
    return off_nyquist(i, j, n) ? h0[bin_offset(i, j, n)] : std::complex<double>{};
  }

  // h~(k, t) = h0(k) e^(-i Omega(k) t) + conj(h0(-k)) e^(+i Omega(-k) t).
  inline std::complex<double> evolved_bin(const Spectrum& h0,
                                          int n,
                                          double size_m,
                                          const double current_mps[2],
                                          int i,
                                          int j,
                                          double t_s) {
    const double bin_rad_m = bin_spacing_rad_m(size_m);
    const double kx_rad_m = i * bin_rad_m;
    const double ky_rad_m = j * bin_rad_m;
    const std::complex<double> forward =
        spectrum_at(h0, n, i, j) *
        rotation(doppler_frequency_rad_s(kx_rad_m, ky_rad_m, current_mps), t_s);
    const std::complex<double> backward =
        std::conj(spectrum_at(h0, n, -i, -j) *
                  rotation(doppler_frequency_rad_s(-kx_rad_m, -ky_rad_m, current_mps), t_s));
    return forward + backward;
  }

  // Keeps the bins traveling toward the half plane k . (cos theta0, sin theta0) > 0 and zeros
  // the rest, so h0(-k) = 0 wherever h0(k) != 0.
  inline Spectrum forward_half(const Spectrum& h0, int n, double direction_rad) {
    Spectrum kept(h0.size());
    for (int position_j = 0; position_j < n; ++position_j) {
      for (int position_i = 0; position_i < n; ++position_i) {
        const int i = signed_index(position_i, n);
        const int j = signed_index(position_j, n);
        if (i * std::cos(direction_rad) + j * std::sin(direction_rad) > 0.0) {
          kept[bin_offset(i, j, n)] = h0[bin_offset(i, j, n)];
        }
      }
    }
    return kept;
  }

  // ---- Sea parameters for a test case ----

  struct SeaCase {
    int sea_state = 4;
    double direction_deg = 30.0;
    double current_x_mps = 0.0;
    double current_y_mps = 0.0;
    std::uint64_t seed = 0;
    double choppiness = 1.0;
    double mean_level_m = 0.0;
  };

  inline bool resolve_parameters(CheckLog& log,
                                 const SeaCase& sea,
                                 curf::ocean_surface::SeaParameters& parameters) {
    curf::ocean_surface::SeaInputs inputs;
    inputs.sea_state = sea.sea_state;
    inputs.direction_deg = sea.direction_deg;
    inputs.current_mps[0] = sea.current_x_mps;
    inputs.current_mps[1] = sea.current_y_mps;
    inputs.seed = sea.seed;
    inputs.choppiness = sea.choppiness;
    inputs.mean_level_m = sea.mean_level_m;
    const curf::Status status = curf::ocean_surface::resolve_sea_parameters(inputs, parameters);
    if (status.code == curf::StatusCode::ok) {
      return true;
    }
    log.status_ok("resolve_sea_parameters", status);
    return false;
  }

  inline bool quiet_status_ok(CheckLog& log, const std::string& what, const curf::Status& status) {
    if (status.code == curf::StatusCode::ok) {
      return true;
    }
    log.status_ok(what, status);
    return false;
  }

  // ---- The documented keying of a bin's draw ----

  inline constexpr std::uint64_t kSpectrumNamespace = 0xe463c68d9c12d323ULL;

  inline std::uint32_t spectrum_carrier_index(int i, int j) {
    return static_cast<std::uint32_t>(i + 32768) | (static_cast<std::uint32_t>(j + 32768) << 16);
  }

  // The four raw Philox words of bin (i, j): key make_key(seed, kSpectrumNamespace, tile_index),
  // DrawIndex{0, carrier_index, 0..3}.
  inline std::array<std::uint32_t, 4> spectrum_words(std::uint64_t seed,
                                                     int tile_index,
                                                     int i,
                                                     int j) {
    const curf::RngKey key =
        curf::rng::make_key(seed, kSpectrumNamespace, static_cast<std::uint64_t>(tile_index));
    std::array<std::uint32_t, 4> words{};
    for (std::uint64_t draw = 0; draw < 4; ++draw) {
      curf::rng::raw(key, curf::rng::DrawIndex{0, spectrum_carrier_index(i, j), draw}, words[draw]);
    }
    return words;
  }

  // xi1 + i xi2 of bin (i, j) by the pinned Box-Muller construction: draws 0..3 share one
  // Philox block (lanes 0..3);
  // u1 = (double((uint64(w0) << 20) | (w1 >> 12)) + 0.5) 2^-52, u2 likewise from (w2, w3);
  // xi1 = sqrt(-2 ln u1) cos(2 pi u2), xi2 = sqrt(-2 ln u1) sin(2 pi u2).
  inline std::complex<double> spectrum_draw(std::uint64_t seed, int tile_index, int i, int j) {
    const std::array<std::uint32_t, 4> words = spectrum_words(seed, tile_index, i, j);
    const auto open_uniform = [](std::uint32_t high, std::uint32_t low) {
      const std::uint64_t bits = (static_cast<std::uint64_t>(high) << 20) | (low >> 12);
      return (static_cast<double>(bits) + 0.5) * 0x1p-52;
    };
    const double radial_uniform = open_uniform(words[0], words[1]);
    const double angular_uniform = open_uniform(words[2], words[3]);
    const double radius = std::sqrt(-2.0 * std::log(radial_uniform));
    const double angle_rad = kTwoPi * angular_uniform;
    return {radius * std::cos(angle_rad), radius * std::sin(angle_rad)};
  }

  // ---- Deterministic numbers for hand-built spectra ----

  // SplitMix64: a fixed, portable sequence (std:: distributions differ between libraries).
  class SplitMix64 {
   public:
    explicit SplitMix64(std::uint64_t seed) : state_(seed) {}

    std::uint64_t next() {
      state_ += 0x9e3779b97f4a7c15ULL;
      std::uint64_t value = state_;
      value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
      value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
      return value ^ (value >> 31);
    }

    // Uniform in [-1, 1).
    double symmetric() { return static_cast<double>(next() >> 11) * 0x1p-52 - 1.0; }

   private:
    std::uint64_t state_;
  };

  // ---- Field statistics ----

  template <typename Value>
  double mean_of(const std::vector<Value>& values) {
    CompensatedSum sum;
    for (const Value value : values) {
      sum.add(static_cast<double>(value));
    }
    return sum.value() / static_cast<double>(values.size());
  }

  template <typename Value>
  double mean_square_of(const std::vector<Value>& values) {
    CompensatedSum sum;
    for (const Value value : values) {
      sum.add(static_cast<double>(value) * static_cast<double>(value));
    }
    return sum.value() / static_cast<double>(values.size());
  }

  template <typename Value>
  double root_mean_square_of(const std::vector<Value>& values) {
    return std::sqrt(mean_square_of(values));
  }

  // Largest |measured - expected| over two arrays of the same size; NaN wins.
  template <typename Measured, typename Expected>
  double largest_difference(const std::vector<Measured>& measured,
                            const std::vector<Expected>& expected) {
    double worst = 0.0;
    for (std::size_t index = 0; index < measured.size(); ++index) {
      worst = worst_of(
          worst,
          std::abs(static_cast<double>(measured[index]) - static_cast<double>(expected[index])));
    }
    return worst;
  }

  // ---- Device time tables ----

  // The distinct times of a call in order of first appearance (by bit pattern) and each
  // point's index into them, as SeaSurface::evaluate_points and IEnvironmentModel::sample take
  // them.
  struct TimeTable {
    std::vector<double> times_s;
    std::vector<std::uint32_t> index;
  };

  inline TimeTable time_table(const std::vector<double>& per_point_s) {
    TimeTable table;
    table.index.reserve(per_point_s.size());
    for (const double time_s : per_point_s) {
      std::size_t slot = table.times_s.size();
      for (std::size_t known = 0; known < table.times_s.size(); ++known) {
        if (std::memcmp(&table.times_s[known], &time_s, sizeof(double)) == 0) {
          slot = known;
          break;
        }
      }
      if (slot == table.times_s.size()) {
        table.times_s.push_back(time_s);
      }
      table.index.push_back(static_cast<std::uint32_t>(slot));
    }
    return table;
  }

  // EnvSampleOptions::k_max_rad_m's default: no band limit.
  inline constexpr double kNoBandLimit_rad_m = std::numeric_limits<double>::infinity();

}  // namespace ocean_surface_test
