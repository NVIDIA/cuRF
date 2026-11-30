// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Checks of one evolving tile (docs/explanation/simulation/physics/ocean-surface.md): the FP64 host
// reference and the FP32 GPU evaluator against the closed-form Airy fields of hand-built spectra,
// GPU vs host on a realized sea, time derivatives and Parseval in time, phase speed with and
// without current, 64-seed ensemble statistics against Phi, crest sharpening by D, and determinism.
// The first argument names the check; ctest registers each as ocean_surface.evolution.<check>.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <curf/core/constants.hpp>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "cascade/cascade_plan.hpp"
#include "cascade/initial_spectrum.hpp"
#include "evolution/tile_fields.hpp"
#include "evolution_support.hpp"
#include "spectrum/sea_inputs.hpp"
#include "spectrum/spectrum.hpp"
#include "test_support.hpp"
#include "tile_fields_reference.hpp"
#include "tile_support.hpp"

namespace {

  namespace os = curf::ocean_surface;
  namespace support = ocean_surface_test;
  using curf::kStandardGravity;
  using support::CheckLog;
  using support::CudaStream;
  using support::DeviceFields;
  using support::field_at;
  using support::field_bit;
  using support::field_name;
  using support::format;
  using support::ForwardSpectrum;
  using support::HostFields;
  using support::kAllFields;
  using support::kFieldCount;
  using support::kPi;
  using support::kTwoPi;
  using support::Membership;
  using support::Mode;
  using support::SeaCase;
  using support::Spectrum;
  using support::TileField;

  // Tolerances.
  constexpr double kHostRelativeTolerance = 1e-12;      // of the amplitude scale
  constexpr double kPhaseRoundingPerRadian = 1e-14;     // FP64 rounding of Omega t, per radian
  constexpr double kGpuRelativeTolerance = 3e-6;        // of the amplitude scale (FP32)
  constexpr double kGpuVsHostTolerance = 1e-5;          // of the host RMS of the field's pair
  constexpr double kGpuPhaseRoundingPerRadian = 2e-15;  // GPU vs host FP64 Omega t, per radian
  constexpr double kDerivativeTolerance = 1e-6;         // of the field's RMS
  constexpr double kHostVarianceTolerance = 1e-12;      // relative
  constexpr double kGpuVarianceTolerance = 1e-4;        // relative
  constexpr double kHostMeanTolerance = 1e-12;          // |spatial mean| / RMS
  constexpr double kGpuMeanTolerance = 1e-5;            // |spatial mean| / RMS
  constexpr double kPhaseSpeedTolerance = 1e-4;         // relative, every strong bin
  constexpr double kAmplitudeTolerance = 1e-4;          // | |X(t2)| / |X(t1)| - 1 |
  constexpr double kBinTolerance = 1e-5;                // |X(k) - h~(k, t)| / RMS
  constexpr double kLeakageTolerance = 1e-8;            // power fraction off the h0 bins
  constexpr double kStrongBinFraction = 1e-3;           // of the largest bin power
  constexpr double kEnsembleVarianceTolerance = 0.02;   // relative
  constexpr double kEnsembleSlopeTolerance = 0.03;      // relative
  constexpr double kZScoreBound = 5.0;
  constexpr double kSpreadRatioLow = 0.5;
  constexpr double kSpreadRatioHigh = 1.5;
  constexpr double kMinimumPValue = 1e-4;
  constexpr double kMinimumEffectiveCount = 500.0;
  constexpr double kCovarianceTolerance = 1e-4;  // relative
  constexpr double kForwardTransformTolerance = 1e-6;

  constexpr int kEnsembleSeedCount = 64;
  constexpr std::uint64_t kFirstEnsembleSeed = 1000;
  constexpr double kEnsembleTime_s = 600.0;
  constexpr double kFiniteDifferenceStep_s = 1e-5;
  constexpr double kDerivativeTime_s = 13.0;
  constexpr double kPhaseStep_s = 0.5;

  // Bands keep every bin at least 1e-3 (relative) from an edge and k_hi <= 0.8 Nyquist.
  const os::TileBand kSmallTile{50.0, 32, 0.06, 1.6};
  const os::TileBand kDenseTile{50.0, 16, 0.06, 0.8};
  const os::TileBand kRealizedTile{40.0, 64, 0.3, 4.0};
  const os::TileBand kDerivativeTile{40.0, 32, 0.3, 2.0};
  const os::TileBand kPhaseTile{800.0, 256, 0.03, 0.8};
  const os::TileBand kEnsembleTile{2000.0, 512, 0.025, 0.64};

  // 1e9 s is GPS scale: Omega t reaches about 1e10 rad, so FP64 phase rounding is visible.
  const std::vector<double> kSparseTimes_s = {0.0, 0.37, 13.0, 1.0e6 + 0.123, 1.0e9 + 0.123};
  const std::vector<double> kRealizedTimes_s = {0.0, 7.3, 1.0e6 + 0.25, 1.0e9 + 0.5};
  const std::vector<double> kLargeTileTimes_s = {0.0, 1.0e9 + 0.37};
  // A fine band on a large tile: N 1024 through the FP64 host FFT.
  const os::TileBand kLargeFineTile{200.0, 1024, 3.0, 12.0};
  const std::vector<double> kVarianceTimes_s = {0.0, 10.0, 1000.0, 1.0e6};

  std::string describe(const os::TileBand& tile) {
    return "L " + format(tile.size_m) + " m, N " + std::to_string(tile.n);
  }

  bool realize(CheckLog& log,
               const SeaCase& sea,
               const os::TileBand& tile,
               os::SeaParameters& parameters,
               Spectrum& h0) {
    return support::resolve_parameters(log, sea, parameters) &&
           support::quiet_status_ok(log,
                                    "initial_spectrum (" + describe(tile) + ")",
                                    os::initial_spectrum(parameters, tile, 0, h0)) &&
           (h0.size() == static_cast<std::size_t>(tile.n) * tile.n ||
            log.is_true("h0 size N*N", false));
  }

  bool host_field(CheckLog& log,
                  const os::SeaParameters& parameters,
                  const os::TileBand& tile,
                  const Spectrum& h0,
                  double t_s,
                  TileField field,
                  std::vector<double>& values) {
    return support::quiet_status_ok(
               log,
               "evaluate_tile_host " + field_name(field) + " at t " + format(t_s, 12),
               os::evaluate_tile_host(parameters, tile, h0, t_s, field, values)) &&
           (values.size() == static_cast<std::size_t>(tile.n) * tile.n ||
            log.is_true("evaluate_tile_host output size N*N", false));
  }

  bool create_evaluator(CheckLog& log,
                        os::TileEvaluator& evaluator,
                        const os::SeaParameters& parameters,
                        const os::TileBand& tile,
                        const Spectrum& h0,
                        cudaStream_t stream) {
    return support::quiet_status_ok(log,
                                    "TileEvaluator::create (" + describe(tile) + ")",
                                    evaluator.create(parameters, tile, h0, stream)) &&
           (evaluator.size() == tile.n || log.is_true("TileEvaluator::size() == N", false));
  }

  // Omega_max = sqrt(g k_hi) + k_hi |U| bounds |Omega| over the tile's band.
  double largest_band_frequency_rad_s(const os::TileBand& tile,
                                      const os::SeaParameters& parameters) {
    return std::sqrt(curf::kStandardGravity * tile.k_hi_rad_m) +
           tile.k_hi_rad_m * std::hypot(parameters.current_mps[0], parameters.current_mps[1]);
  }

  // Sum over every bin of weight(|k|) |h~(k, t)|^2 (Parseval for the unnormalized inverse DFT).
  template <typename Weight>
  double parseval_sum(const Spectrum& h0,
                      const os::TileBand& tile,
                      const os::SeaParameters& parameters,
                      double t_s,
                      const Weight& weight) {
    support::CompensatedSum sum;
    const int half = tile.n / 2;
    const double bin_rad_m = support::bin_spacing_rad_m(tile.size_m);
    for (int j = -half; j < half; ++j) {
      for (int i = -half; i < half; ++i) {
        const std::complex<double> evolved =
            support::evolved_bin(h0, tile.n, tile.size_m, parameters.current_mps, i, j, t_s);
        sum.add(weight(bin_rad_m * std::hypot(i, j)) * std::norm(evolved));
      }
    }
    return sum.value();
  }

  // ---- Closed-form fields of hand-built spectra ----

  struct SparseCase {
    std::string label;
    os::TileBand tile;
    std::vector<Mode> modes;
    double current_x_mps;
    double current_y_mps;
  };

  // Every bin with |i|, |j| <= 7 except k = 0, with pseudo-random h0: exercises both halves
  // h~+ and h~- in every bin, up to one bin below Nyquist.
  std::vector<Mode> dense_modes() {
    support::SplitMix64 numbers(20261102);
    std::vector<Mode> modes;
    for (int j = -7; j <= 7; ++j) {
      for (int i = -7; i <= 7; ++i) {
        if (i == 0 && j == 0) {
          continue;
        }
        const double real = 0.02 * numbers.symmetric();
        const double imaginary = 0.02 * numbers.symmetric();
        modes.push_back({i, j, {real, imaginary}});
      }
    }
    return modes;
  }

  std::vector<SparseCase> sparse_cases() {
    return {
        {"one bin (5, 2)", kSmallTile, {{5, 2, {0.3, -0.2}}}, 0.0, 0.0},
        {"pair (5, 2) and (-5, -2), current (1, 0.5)",
         kSmallTile,
         {{5, 2, {0.3, -0.2}}, {-5, -2, {0.1, 0.25}}},
         1.0,
         0.5},
        {"one bin (-3, 7) against current (1, -0.5)",
         kSmallTile,
         {{-3, 7, {-0.15, 0.35}}},
         1.0,
         -0.5},
        {"five bins, current (0.6, -0.8)",
         kSmallTile,
         {{5, 2, {0.3, -0.2}},
          {8, 0, {0.2, 0.0}},
          {0, -4, {0.0, -0.1}},
          {7, -7, {0.05, 0.05}},
          {-3, 7, {-0.15, 0.35}}},
         0.6,
         -0.8},
        {"dense 15 x 15 bins, current (0.3, 0.2)", kDenseTile, dense_modes(), 0.3, 0.2},
    };
  }

  // The fields ignore mean_level_m and choppiness (elevation before mean_level_m, D
  // before the choppiness factor), so the sparse cases set both away from their defaults.
  SeaCase sparse_sea(const SparseCase& entry) {
    SeaCase sea;
    sea.current_x_mps = entry.current_x_mps;
    sea.current_y_mps = entry.current_y_mps;
    sea.choppiness = 0.75;
    sea.mean_level_m = 0.7;
    return sea;
  }

  int sparse_host() {
    CheckLog log("ocean_surface.evolution.sparse_host");
    for (const SparseCase& entry : sparse_cases()) {
      os::SeaParameters parameters{};
      if (!support::resolve_parameters(log, sparse_sea(entry), parameters)) {
        continue;
      }
      const Spectrum h0 = support::spectrum_from_modes(entry.modes, entry.tile.n);
      const support::ModalOracle oracle(entry.modes,
                                        entry.tile.size_m,
                                        entry.tile.n,
                                        parameters.current_mps);
      for (const double t_s : kSparseTimes_s) {
        const std::vector<std::vector<double>> expected = oracle.evaluate(t_s);
        const double tolerance =
            (kHostRelativeTolerance + kPhaseRoundingPerRadian * oracle.largest_phase_rad(t_s)) *
            oracle.amplitude_scale();
        for (int index = 0; index < kFieldCount; ++index) {
          std::vector<double> measured;
          if (host_field(log, parameters, entry.tile, h0, t_s, field_at(index), measured)) {
            log.at_most(entry.label + ", t " + format(t_s, 12) + " s, " +
                            field_name(field_at(index)) + ": max |host - closed form|",
                        support::largest_difference(measured, expected[index]),
                        tolerance);
          }
        }
      }
    }
    return log.finish();
  }

  int sparse_gpu() {
    CheckLog log("ocean_surface.evolution.sparse_gpu");
    CudaStream stream;
    if (!stream.create(log)) {
      return log.finish();
    }
    for (const SparseCase& entry : sparse_cases()) {
      os::SeaParameters parameters{};
      if (!support::resolve_parameters(log, sparse_sea(entry), parameters)) {
        continue;
      }
      const Spectrum h0 = support::spectrum_from_modes(entry.modes, entry.tile.n);
      const support::ModalOracle oracle(entry.modes,
                                        entry.tile.size_m,
                                        entry.tile.n,
                                        parameters.current_mps);
      os::TileEvaluator evaluator;
      DeviceFields fields;
      if (!create_evaluator(log, evaluator, parameters, entry.tile, h0, stream.get()) ||
          !fields.allocate(log, entry.tile.n)) {
        continue;
      }
      for (const double t_s : kSparseTimes_s) {
        HostFields measured;
        if (!support::evaluate_fields(log,
                                      evaluator,
                                      fields,
                                      t_s,
                                      kAllFields,
                                      stream.get(),
                                      measured)) {
          continue;
        }
        const std::vector<std::vector<double>> expected = oracle.evaluate(t_s);
        const double tolerance =
            (kGpuRelativeTolerance + kPhaseRoundingPerRadian * oracle.largest_phase_rad(t_s)) *
            oracle.amplitude_scale();
        for (int index = 0; index < kFieldCount; ++index) {
          log.at_most(entry.label + ", t " + format(t_s, 12) + " s, " +
                          field_name(field_at(index)) + ": max |GPU - closed form|",
                      support::largest_difference(measured[index], expected[index]),
                      tolerance);
        }
      }
    }
    return log.finish();
  }

  // ---- GPU vs host on a realized sea ----

  // Every field of a realized tile on the GPU vs the host reference. The scale is the host
  // RMS of the field's transform pair (FP32 rounding scales with the pair). The FP64 phases
  // of two correct implementations differ by a few roundings of Omega t, at most
  // 2e-15 |Omega t| (about 16 unit roundoffs), which adds 2e-15 Omega_max t of the scale.
  void compare_gpu_with_host(CheckLog& log,
                             const std::string& label,
                             const os::SeaParameters& parameters,
                             const os::TileBand& tile,
                             const Spectrum& h0,
                             const std::vector<double>& times_s) {
    CudaStream stream;
    os::TileEvaluator evaluator;
    DeviceFields fields;
    if (!stream.create(log) ||
        !create_evaluator(log, evaluator, parameters, tile, h0, stream.get()) ||
        !fields.allocate(log, tile.n)) {
      return;
    }
    for (const double t_s : times_s) {
      HostFields measured;
      if (!support::evaluate_fields(log,
                                    evaluator,
                                    fields,
                                    t_s,
                                    kAllFields,
                                    stream.get(),
                                    measured)) {
        continue;
      }
      std::vector<std::vector<double>> reference(kFieldCount);
      std::vector<double> rms(kFieldCount, 0.0);
      bool ok = true;
      for (int index = 0; index < kFieldCount && ok; ++index) {
        ok = host_field(log, parameters, tile, h0, t_s, field_at(index), reference[index]);
        rms[index] = ok ? support::root_mean_square_of(reference[index]) : 0.0;
      }
      if (!ok) {
        continue;
      }
      const double phase_allowance =
          kGpuPhaseRoundingPerRadian * largest_band_frequency_rad_s(tile, parameters) * t_s;
      for (int index = 0; index < kFieldCount; ++index) {
        const int partner = support::transform_partner(index);
        const double pair_rms = partner < 0 ? rms[index] : std::hypot(rms[index], rms[partner]);
        log.at_most(label + ", t " + format(t_s, 13) + " s, " + field_name(field_at(index)) +
                        ": max |GPU - host| / pair RMS (field RMS " + format(rms[index], 4) +
                        ", pair RMS " + format(pair_rms, 4) + ")",
                    support::largest_difference(measured[index], reference[index]) / pair_rms,
                    kGpuVsHostTolerance + phase_allowance);
      }
    }
  }

  int gpu_matches_host() {
    CheckLog log("ocean_surface.evolution.gpu_matches_host");
    os::SeaParameters parameters{};
    Spectrum h0;
    if (realize(log, SeaCase{1, 30.0, 0.2, -0.15, 11}, kRealizedTile, parameters, h0)) {
      compare_gpu_with_host(log,
                            describe(kRealizedTile),
                            parameters,
                            kRealizedTile,
                            h0,
                            kRealizedTimes_s);
    }
    return log.finish();
  }

  // N 1024 with a fine band, and the coarse tile of a real automatic plan (2 km at 0.25 m).
  int gpu_matches_host_large() {
    CheckLog log("ocean_surface.evolution.gpu_matches_host_large");
    const SeaCase sea{4, 30.0, 0.2, -0.15, 11};
    os::SeaParameters parameters{};
    Spectrum h0;
    log.equal("fine tile: bins within 1e-13 of an edge (setup)",
              support::tied_bin_count(kLargeFineTile),
              0);
    if (realize(log, sea, kLargeFineTile, parameters, h0)) {
      compare_gpu_with_host(log,
                            "fine " + describe(kLargeFineTile),
                            parameters,
                            kLargeFineTile,
                            h0,
                            kLargeTileTimes_s);
    }
    os::CascadePlan plan{};
    if (!support::resolve_parameters(log, sea, parameters) ||
        !log.status_ok("plan_cascade (automatic, 2 km at 0.25 m)",
                       os::plan_cascade(parameters, plan)) ||
        !log.is_true("the plan has tiles", !plan.tiles.empty())) {
      return log.finish();
    }
    const os::TileBand coarse = plan.tiles.front();
    log.note("automatic coarse tile: " + describe(coarse) + ", band [" +
             format(coarse.k_lo_rad_m, 6) + ", " + format(coarse.k_hi_rad_m, 6) + ") rad/m");
    if (realize(log, sea, coarse, parameters, h0)) {
      compare_gpu_with_host(log,
                            "automatic coarse " + describe(coarse),
                            parameters,
                            coarse,
                            h0,
                            kLargeTileTimes_s);
    }
    return log.finish();
  }

  // ---- Time derivatives (host): w = D eta/Dt and (u, v) - U = D D/Dt ----

  int time_derivatives_host() {
    CheckLog log("ocean_surface.evolution.time_derivatives_host");
    const double t_s = kDerivativeTime_s;
    const double step_s = kFiniteDifferenceStep_s;
    for (const SeaCase& sea : {SeaCase{1, 30.0, 0.0, 0.0, 11}, SeaCase{1, 30.0, 0.4, -0.3, 11}}) {
      const std::string label =
          "current (" + format(sea.current_x_mps) + ", " + format(sea.current_y_mps) + ")";
      os::SeaParameters parameters{};
      Spectrum h0;
      if (!realize(log, sea, kDerivativeTile, parameters, h0)) {
        continue;
      }
      std::map<std::pair<TileField, int>, std::vector<double>> values;
      bool ok = true;
      const auto fetch = [&](TileField field, int step_sign) {
        ok = ok && host_field(log,
                              parameters,
                              kDerivativeTile,
                              h0,
                              t_s + step_sign * step_s,
                              field,
                              values[{field, step_sign}]);
      };
      for (const TileField field :
           {TileField::elevation, TileField::displacement_x, TileField::displacement_y}) {
        fetch(field, -1);
        fetch(field, +1);
      }
      for (const TileField field : {TileField::slope_x,
                                    TileField::slope_y,
                                    TileField::displacement_xx,
                                    TileField::displacement_yy,
                                    TileField::displacement_xy,
                                    TileField::velocity_u,
                                    TileField::velocity_v,
                                    TileField::velocity_w}) {
        fetch(field, 0);
      }
      if (!ok) {
        continue;
      }
      const auto at = [&](TileField field, int step_sign) -> const std::vector<double>& {
        return values[{field, step_sign}];
      };
      const double current_x = parameters.current_mps[0];
      const double current_y = parameters.current_mps[1];
      const std::size_t point_count = at(TileField::elevation, 1).size();
      std::vector<double> expected_w(point_count);
      std::vector<double> expected_u(point_count);
      std::vector<double> expected_v(point_count);
      std::vector<double> orbital_u(point_count);
      std::vector<double> orbital_v(point_count);
      for (std::size_t point = 0; point < point_count; ++point) {
        const auto rate = [&](TileField field) {
          return (at(field, 1)[point] - at(field, -1)[point]) / (2.0 * step_s);
        };
        // Material derivative d/dt + U . grad: w = D eta/Dt; (u, v) - U = D D/Dt.
        expected_w[point] = rate(TileField::elevation) +
                            current_x * at(TileField::slope_x, 0)[point] +
                            current_y * at(TileField::slope_y, 0)[point];
        expected_u[point] = rate(TileField::displacement_x) +
                            current_x * at(TileField::displacement_xx, 0)[point] +
                            current_y * at(TileField::displacement_xy, 0)[point];
        expected_v[point] = rate(TileField::displacement_y) +
                            current_x * at(TileField::displacement_xy, 0)[point] +
                            current_y * at(TileField::displacement_yy, 0)[point];
        orbital_u[point] = at(TileField::velocity_u, 0)[point] - current_x;
        orbital_v[point] = at(TileField::velocity_v, 0)[point] - current_y;
      }
      const std::vector<double>& measured_w = at(TileField::velocity_w, 0);
      log.at_most(label + ": max |w - (d eta/dt + U . grad eta)| / RMS(w)",
                  support::largest_difference(measured_w, expected_w) /
                      support::root_mean_square_of(measured_w),
                  kDerivativeTolerance);
      log.at_most(label + ": max |(u - Ux) - (dDx/dt + U . grad Dx)| / RMS(u - Ux)",
                  support::largest_difference(orbital_u, expected_u) /
                      support::root_mean_square_of(orbital_u),
                  kDerivativeTolerance);
      log.at_most(label + ": max |(v - Uy) - (dDy/dt + U . grad Dy)| / RMS(v - Uy)",
                  support::largest_difference(orbital_v, expected_v) /
                      support::root_mean_square_of(orbital_v),
                  kDerivativeTolerance);
    }
    return log.finish();
  }

  // ---- Spatial variance in time (Parseval) ----

  using FieldAtTime = std::function<bool(const Spectrum&, double, std::vector<double>&)>;

  // The forward-only sea keeps |h~(k, t)| fixed in every bin, so its variance is constant:
  // 2 sum |h0|^2. The full sea's variance follows sum |h~(k, t)|^2, which beats where opposing
  // waves (k and -k both populated) share a bin.
  void check_variance_in_time(CheckLog& log,
                              const os::SeaParameters& parameters,
                              const os::TileBand& tile,
                              const Spectrum& full,
                              const FieldAtTime& elevation_at,
                              double variance_tolerance,
                              bool add_phase_allowance,
                              double mean_tolerance) {
    const Spectrum forward = support::forward_half(full, tile.n, parameters.direction_rad);
    support::CompensatedSum forward_power;
    for (const std::complex<double>& value : forward) {
      forward_power.add(std::norm(value));
    }
    const double forward_variance_m2 = 2.0 * forward_power.value();
    double smallest_prediction = 0.0;
    double largest_prediction = 0.0;
    for (const double t_s : kVarianceTimes_s) {
      const std::string when = "t " + format(t_s, 12) + " s";
      std::vector<double> forward_elevation;
      std::vector<double> full_elevation;
      if (!elevation_at(forward, t_s, forward_elevation) ||
          !elevation_at(full, t_s, full_elevation)) {
        continue;
      }
      const double forward_mean = support::mean_of(forward_elevation);
      const double forward_variance =
          support::mean_square_of(forward_elevation) - forward_mean * forward_mean;
      log.near_rel(when + ", forward-only sea: spatial variance vs 2 sum |h0|^2 (constant)",
                   forward_variance,
                   forward_variance_m2,
                   variance_tolerance);
      log.at_most(when + ", forward-only sea: |spatial mean| / RMS",
                  std::abs(forward_mean) / std::sqrt(forward_variance),
                  mean_tolerance);

      const double predicted =
          parseval_sum(full, tile, parameters, t_s, [](double) { return 1.0; });
      smallest_prediction =
          smallest_prediction == 0.0 ? predicted : std::min(smallest_prediction, predicted);
      largest_prediction = std::max(largest_prediction, predicted);
      const double full_mean = support::mean_of(full_elevation);
      const double full_variance = support::mean_square_of(full_elevation) - full_mean * full_mean;
      const double phase_allowance =
          add_phase_allowance
              ? 2.0 * kPhaseRoundingPerRadian * largest_band_frequency_rad_s(tile, parameters) * t_s
              : 0.0;
      log.near_rel(when + ", full sea: spatial variance vs sum |h~(k, t)|^2",
                   full_variance,
                   predicted,
                   variance_tolerance + phase_allowance);
      log.at_most(when + ", full sea: |spatial mean| / RMS",
                  std::abs(full_mean) / std::sqrt(full_variance),
                  mean_tolerance);
    }
    log.note("full sea: the predicted variance spans " +
             format((largest_prediction - smallest_prediction) / largest_prediction, 4) +
             " (relative) over these times, from opposing waves; the forward-only sea is constant");
  }

  int variance_constant_host() {
    CheckLog log("ocean_surface.evolution.variance_constant_host");
    os::SeaParameters parameters{};
    Spectrum h0;
    if (!realize(log, SeaCase{1, 30.0, 0.4, -0.3, 11}, kDerivativeTile, parameters, h0)) {
      return log.finish();
    }
    const FieldAtTime elevation_at = [&](const Spectrum& spectrum,
                                         double t_s,
                                         std::vector<double>& out) {
      return host_field(log, parameters, kDerivativeTile, spectrum, t_s, TileField::elevation, out);
    };
    check_variance_in_time(log,
                           parameters,
                           kDerivativeTile,
                           h0,
                           elevation_at,
                           kHostVarianceTolerance,
                           true,
                           kHostMeanTolerance);
    return log.finish();
  }

  int variance_constant_gpu() {
    CheckLog log("ocean_surface.evolution.variance_constant_gpu");
    CudaStream stream;
    os::SeaParameters parameters{};
    Spectrum h0;
    DeviceFields fields;
    if (!stream.create(log) ||
        !realize(log, SeaCase{4, 30.0, 1.0, 0.5, 5}, kPhaseTile, parameters, h0) ||
        !fields.allocate(log, kPhaseTile.n)) {
      return log.finish();
    }
    const FieldAtTime elevation_at =
        [&](const Spectrum& spectrum, double t_s, std::vector<double>& out) {
          os::TileEvaluator evaluator;
          HostFields measured;
          if (!create_evaluator(log, evaluator, parameters, kPhaseTile, spectrum, stream.get()) ||
              !support::evaluate_fields(log,
                                        evaluator,
                                        fields,
                                        t_s,
                                        field_bit(TileField::elevation),
                                        stream.get(),
                                        measured)) {
            return false;
          }
          const std::vector<float>& elevation = measured[static_cast<int>(TileField::elevation)];
          out.assign(elevation.begin(), elevation.end());
          return true;
        };
    check_variance_in_time(log,
                           parameters,
                           kPhaseTile,
                           h0,
                           elevation_at,
                           kGpuVarianceTolerance,
                           false,
                           kGpuMeanTolerance);
    return log.finish();
  }

  // ---- Phase speed: every strong bin advances by -Omega(k) dt ----

  // The spectrum of a field at every bin (i, j) in [-N/2, N/2 - 1]^2, [j][i] in FFT order.
  bool measure_spectrum(CheckLog& log,
                        ForwardSpectrum& analysis,
                        const std::vector<float>& field,
                        int n,
                        Spectrum& spectrum) {
    if (!analysis.transform(log, field)) {
      return false;
    }
    spectrum.assign(static_cast<std::size_t>(n) * n, {});
    for (int j = -n / 2; j < n / 2; ++j) {
      for (int i = -n / 2; i < n / 2; ++i) {
        spectrum[support::bin_offset(i, j, n)] = analysis.bin(i, j);
      }
    }
    return true;
  }

  int phase_speed(const std::string& check_name, double current_x_mps, double current_y_mps) {
    CheckLog log("ocean_surface.evolution." + check_name);
    const os::TileBand& tile = kPhaseTile;
    CudaStream stream;
    os::SeaParameters parameters{};
    Spectrum full;
    if (!stream.create(log) ||
        !realize(log, SeaCase{4, 30.0, current_x_mps, current_y_mps, 5}, tile, parameters, full)) {
      return log.finish();
    }
    const Spectrum forward = support::forward_half(full, tile.n, parameters.direction_rad);
    os::TileEvaluator evaluator;
    DeviceFields fields;
    ForwardSpectrum analysis;
    if (!create_evaluator(log, evaluator, parameters, tile, forward, stream.get()) ||
        !fields.allocate(log, tile.n) || !analysis.create(log, tile.n, stream.get())) {
      return log.finish();
    }

    const double bin_rad_m = support::bin_spacing_rad_m(tile.size_m);
    const int half = tile.n / 2;
    for (const double start_s : {100.0, 1.0e6, 1.0e9}) {
      const std::array<double, 2> times_s = {start_s, start_s + kPhaseStep_s};
      std::array<Spectrum, 2> measured;
      double rms = 0.0;
      bool ok = true;
      for (int index = 0; index < 2 && ok; ++index) {
        HostFields host;
        ok = support::evaluate_fields(log,
                                      evaluator,
                                      fields,
                                      times_s[index],
                                      field_bit(TileField::elevation),
                                      stream.get(),
                                      host) &&
             measure_spectrum(log,
                              analysis,
                              host[static_cast<int>(TileField::elevation)],
                              tile.n,
                              measured[index]);
        if (ok && index == 0) {
          rms = support::root_mean_square_of(host[static_cast<int>(TileField::elevation)]);
        }
      }
      if (!ok) {
        continue;
      }
      const std::string when = "t " + format(start_s, 12) + " s";

      // Every bin of the realized field is h~(k, t), and nothing lies off the h0 bins.
      for (int index = 0; index < 2; ++index) {
        double worst_bin = 0.0;
        support::CompensatedSum total_power;
        support::CompensatedSum leaked_power;
        for (int j = -half; j < half; ++j) {
          for (int i = -half; i < half; ++i) {
            const std::complex<double> value = measured[index][support::bin_offset(i, j, tile.n)];
            const std::complex<double> expected = support::evolved_bin(forward,
                                                                       tile.n,
                                                                       tile.size_m,
                                                                       parameters.current_mps,
                                                                       i,
                                                                       j,
                                                                       times_s[index]);
            worst_bin = support::worst_of(worst_bin, std::abs(value - expected));
            total_power.add(std::norm(value));
            const bool populated =
                support::spectrum_at(forward, tile.n, i, j) != std::complex<double>{} ||
                support::spectrum_at(forward, tile.n, -i, -j) != std::complex<double>{};
            leaked_power.add(populated ? 0.0 : std::norm(value));
          }
        }
        const std::string at = "t " + format(times_s[index], 12) + " s";
        log.at_most(at + ": max |FFT(eta)(k) - h~(k, t)| / RMS(eta)",
                    worst_bin / rms,
                    kBinTolerance);
        log.at_most(at + ": power off the h0 bins / total (periodic, on the tile's bins)",
                    leaked_power.value() / total_power.value(),
                    kLeakageTolerance);
      }

      double largest_power = 0.0;
      for (int j = -half + 1; j < half; ++j) {
        for (int i = -half + 1; i < half; ++i) {
          if (support::spectrum_at(forward, tile.n, i, j) != std::complex<double>{}) {
            largest_power =
                std::max(largest_power, std::norm(measured[0][support::bin_offset(i, j, tile.n)]));
          }
        }
      }
      std::int64_t strong_bins = 0;
      std::int64_t unresolved_bins = 0;
      double worst_speed = 0.0;
      double worst_amplitude = 0.0;
      double largest_doppler_share = 0.0;
      for (int j = -half + 1; j < half; ++j) {
        for (int i = -half + 1; i < half; ++i) {
          const std::size_t offset = support::bin_offset(i, j, tile.n);
          if (forward[offset] == std::complex<double>{} ||
              std::norm(measured[0][offset]) < kStrongBinFraction * largest_power) {
            continue;
          }
          const double kx_rad_m = i * bin_rad_m;
          const double ky_rad_m = j * bin_rad_m;
          const double frequency_rad_s =
              support::doppler_frequency_rad_s(kx_rad_m, ky_rad_m, parameters.current_mps);
          if (std::abs(frequency_rad_s * kPhaseStep_s) >= 3.0) {
            ++unresolved_bins;
            continue;
          }
          ++strong_bins;
          const std::complex<double> advance = measured[1][offset] * std::conj(measured[0][offset]);
          const double measured_frequency_rad_s = -std::arg(advance) / kPhaseStep_s;
          worst_speed = support::worst_of(
              worst_speed,
              std::abs(measured_frequency_rad_s - frequency_rad_s) / std::abs(frequency_rad_s));
          worst_amplitude = support::worst_of(
              worst_amplitude,
              std::abs(std::abs(measured[1][offset]) / std::abs(measured[0][offset]) - 1.0));
          largest_doppler_share = std::max(largest_doppler_share,
                                           std::abs(kx_rad_m * parameters.current_mps[0] +
                                                    ky_rad_m * parameters.current_mps[1]) /
                                               std::abs(frequency_rad_s));
        }
      }
      log.note(when + ": " + std::to_string(strong_bins) + " strong bins; largest |k.U| / Omega " +
               format(largest_doppler_share, 4));
      log.at_least(when + ": strong bins (setup)", static_cast<double>(strong_bins), 100.0);
      log.equal(when + ": strong bins with |Omega dt| >= 3 rad (setup)", unresolved_bins, 0);
      log.at_most(when + ": max |Omega_measured - Omega(k)| / Omega(k) over strong bins",
                  worst_speed,
                  kPhaseSpeedTolerance);
      log.at_most(when + ": max | |X(t + dt)| / |X(t)| - 1 | over strong bins",
                  worst_amplitude,
                  kAmplitudeTolerance);
    }
    return log.finish();
  }

  // ---- Ensemble statistics over 64 seeds ----

  // E and standard deviation of the spatial variance of eta and of the slope variance for one
  // realization of the tile: with s_k = (Phi(k) + Phi(-k)) dk^2 / 2 on a half plane,
  // V = 2 sum_half |h~|^2 with |h~|^2 ~ s_k Exp(1), so E V = sum_all Phi dk^2 and
  // Var V = 4 sum_half s_k^2; the slope variance has weights |k|^2.
  struct EnsembleTheory {
    double m0_m2 = 0.0;
    double m0_deviation_m2 = 0.0;
    double slope_variance = 0.0;
    double slope_deviation = 0.0;
  };

  // One in-band bin of the half plane j > 0 or (j == 0 and i > 0).
  struct HalfPlaneBin {
    int i;
    int j;
    double k_rad_m;
    double folded_angle_rad;   // atan2(ky, kx) in [0, pi)
    double expected_power_m2;  // s_k
  };

  std::vector<HalfPlaneBin> half_plane_bins(const os::SeaParameters& parameters,
                                            const os::TileBand& tile) {
    std::vector<HalfPlaneBin> bins;
    const int half = tile.n / 2;
    const double bin_rad_m = support::bin_spacing_rad_m(tile.size_m);
    const double bin_area = bin_rad_m * bin_rad_m;
    for (int j = 0; j < half; ++j) {
      for (int i = -half + 1; i < half; ++i) {
        if ((j == 0 && i <= 0) || support::membership(tile, i, j) != Membership::inside) {
          continue;
        }
        const double kx_rad_m = i * bin_rad_m;
        const double ky_rad_m = j * bin_rad_m;
        const double power_m2 = 0.5 *
                                (os::wavenumber_density(parameters, kx_rad_m, ky_rad_m) +
                                 os::wavenumber_density(parameters, -kx_rad_m, -ky_rad_m)) *
                                bin_area;
        bins.push_back(
            {i, j, std::hypot(kx_rad_m, ky_rad_m), std::atan2(ky_rad_m, kx_rad_m), power_m2});
      }
    }
    return bins;
  }

  EnsembleTheory ensemble_theory(const std::vector<HalfPlaneBin>& bins) {
    support::CompensatedSum m0;
    support::CompensatedSum m0_variance;
    support::CompensatedSum slope;
    support::CompensatedSum slope_variance;
    for (const HalfPlaneBin& bin : bins) {
      const double k_squared = bin.k_rad_m * bin.k_rad_m;
      m0.add(2.0 * bin.expected_power_m2);
      m0_variance.add(4.0 * bin.expected_power_m2 * bin.expected_power_m2);
      slope.add(2.0 * k_squared * bin.expected_power_m2);
      slope_variance.add(4.0 * k_squared * k_squared * bin.expected_power_m2 *
                         bin.expected_power_m2);
    }
    return {m0.value(),
            std::sqrt(m0_variance.value()),
            slope.value(),
            std::sqrt(slope_variance.value())};
  }

  // Runs the 64-seed ensemble on the GPU; visit sees the masked fields of each realization.
  bool run_ensemble(CheckLog& log,
                    std::uint32_t mask,
                    const std::function<void(const HostFields&)>& visit) {
    CudaStream stream;
    DeviceFields fields;
    if (!stream.create(log) || !fields.allocate(log, kEnsembleTile.n)) {
      return false;
    }
    for (int seed_index = 0; seed_index < kEnsembleSeedCount; ++seed_index) {
      os::SeaParameters parameters{};
      Spectrum h0;
      os::TileEvaluator evaluator;
      HostFields measured;
      const SeaCase sea{4, 30.0, 0.3, 0.0, kFirstEnsembleSeed + seed_index};
      if (!realize(log, sea, kEnsembleTile, parameters, h0) ||
          !create_evaluator(log, evaluator, parameters, kEnsembleTile, h0, stream.get()) ||
          !support::evaluate_fields(log,
                                    evaluator,
                                    fields,
                                    kEnsembleTime_s,
                                    mask,
                                    stream.get(),
                                    measured)) {
        return false;
      }
      visit(measured);
    }
    return true;
  }

  bool ensemble_parameters(CheckLog& log, os::SeaParameters& parameters) {
    log.equal("bins within 1e-13 of an edge (setup)", support::tied_bin_count(kEnsembleTile), 0);
    return support::resolve_parameters(log,
                                       SeaCase{4, 30.0, 0.3, 0.0, kFirstEnsembleSeed},
                                       parameters);
  }

  void check_ensemble_mean(CheckLog& log,
                           const std::string& what,
                           const std::vector<double>& samples,
                           double expected,
                           double deviation,
                           double relative_tolerance) {
    double sum = 0.0;
    for (const double sample : samples) {
      sum += sample;
    }
    const double mean = sum / samples.size();
    double squares = 0.0;
    for (const double sample : samples) {
      squares += (sample - mean) * (sample - mean);
    }
    const double sample_deviation = std::sqrt(squares / (samples.size() - 1));
    const double standard_error = deviation / std::sqrt(static_cast<double>(samples.size()));
    log.note(what + ": expected " + format(expected, 8) + ", standard error of the mean " +
             format(standard_error / expected, 4) + " relative; the tolerance is " +
             format(relative_tolerance * expected / standard_error, 3) + " standard errors");
    log.near_rel(what + ": ensemble mean vs captured", mean, expected, relative_tolerance);
    log.at_most(what + ": |z| of the ensemble mean",
                std::abs(mean - expected) / standard_error,
                kZScoreBound);
    log.within(what + ": seed-to-seed deviation / theory",
               sample_deviation / deviation,
               kSpreadRatioLow,
               kSpreadRatioHigh);
  }

  int ensemble_variance() {
    CheckLog log("ocean_surface.evolution.ensemble_variance");
    os::SeaParameters parameters{};
    if (!ensemble_parameters(log, parameters)) {
      return log.finish();
    }
    const EnsembleTheory theory = ensemble_theory(half_plane_bins(parameters, kEnsembleTile));
    std::vector<double> variances;
    std::vector<double> slope_variances;
    const std::uint32_t mask = field_bit(TileField::elevation) | field_bit(TileField::slope_x) |
                               field_bit(TileField::slope_y);
    const bool ran = run_ensemble(log, mask, [&](const HostFields& fields) {
      const std::vector<float>& elevation = fields[static_cast<int>(TileField::elevation)];
      const double mean = support::mean_of(elevation);
      variances.push_back(support::mean_square_of(elevation) - mean * mean);
      slope_variances.push_back(
          support::mean_square_of(fields[static_cast<int>(TileField::slope_x)]) +
          support::mean_square_of(fields[static_cast<int>(TileField::slope_y)]));
    });
    if (!ran) {
      return log.finish();
    }
    check_ensemble_mean(log,
                        "spatial variance of eta (m^2)",
                        variances,
                        theory.m0_m2,
                        theory.m0_deviation_m2,
                        kEnsembleVarianceTolerance);
    check_ensemble_mean(log,
                        "slope variance",
                        slope_variances,
                        theory.slope_variance,
                        theory.slope_deviation,
                        kEnsembleSlopeTolerance);
    return log.finish();
  }

  struct GroupSums {
    double observed = 0.0;
    double expected = 0.0;
    double variance = 0.0;
  };

  // Pearson-type chi-square over groups of bins, each sum of independent s_k Exp(1) terms
  // approximately normal; groups with fewer than kMinimumEffectiveCount effective terms are
  // left out.
  void check_groups(CheckLog& log, const std::string& what, const std::vector<GroupSums>& groups) {
    double statistic = 0.0;
    int used = 0;
    for (std::size_t index = 0; index < groups.size(); ++index) {
      const GroupSums& group = groups[index];
      const double effective_count =
          group.variance > 0.0 ? group.expected * group.expected / group.variance : 0.0;
      const double z = (group.observed - group.expected) / std::sqrt(group.variance);
      log.note(what + " group " + std::to_string(index) + ": observed / expected " +
               format(group.observed / group.expected, 6) + ", z " + format(z, 3) +
               ", effective count " + format(effective_count, 4) +
               (effective_count >= kMinimumEffectiveCount ? "" : " (left out)"));
      if (effective_count >= kMinimumEffectiveCount) {
        statistic += z * z;
        ++used;
      }
    }
    log.at_least(what + ": groups used", used, static_cast<double>(groups.size()) - 2.0);
    log.at_least(what + ": chi-square p (" + std::to_string(used) + " degrees of freedom)",
                 support::chi_square_upper_tail(statistic, used),
                 kMinimumPValue);
  }

  int ensemble_spectrum() {
    CheckLog log("ocean_surface.evolution.ensemble_spectrum");
    os::SeaParameters parameters{};
    if (!ensemble_parameters(log, parameters)) {
      return log.finish();
    }
    const os::TileBand& tile = kEnsembleTile;
    const std::vector<HalfPlaneBin> bins = half_plane_bins(parameters, tile);
    constexpr int kShellCount = 12;
    constexpr int kSectorCount = 12;
    std::vector<int> shell_of(bins.size());
    std::vector<int> sector_of(bins.size());
    std::vector<GroupSums> shells(kShellCount);
    std::vector<GroupSums> sectors(kSectorCount);
    const double log_band_ratio = std::log(tile.k_hi_rad_m / tile.k_lo_rad_m);
    for (std::size_t index = 0; index < bins.size(); ++index) {
      const HalfPlaneBin& bin = bins[index];
      shell_of[index] = std::min(
          kShellCount - 1,
          static_cast<int>(kShellCount * std::log(bin.k_rad_m / tile.k_lo_rad_m) / log_band_ratio));
      sector_of[index] =
          std::min(kSectorCount - 1, static_cast<int>(kSectorCount * bin.folded_angle_rad / kPi));
      const double power = bin.expected_power_m2;
      for (GroupSums* group : {&shells[shell_of[index]], &sectors[sector_of[index]]}) {
        group->expected += kEnsembleSeedCount * power;
        group->variance += kEnsembleSeedCount * power * power;
      }
    }

    CudaStream stream;
    ForwardSpectrum analysis;
    if (!stream.create(log) || !analysis.create(log, tile.n, stream.get())) {
      return log.finish();
    }
    support::CompensatedSum band_power;
    support::CompensatedSum outside_power;
    bool analyzed = true;
    const bool ran =
        run_ensemble(log, field_bit(TileField::elevation), [&](const HostFields& fields) {
          if (!analysis.transform(log, fields[static_cast<int>(TileField::elevation)])) {
            analyzed = false;
            return;
          }
          for (std::size_t index = 0; index < bins.size(); ++index) {
            const double power = std::norm(analysis.bin(bins[index].i, bins[index].j));
            shells[shell_of[index]].observed += power;
            sectors[sector_of[index]].observed += power;
          }
          // Every bin of the half plane once, the Nyquist row and column included.
          const int half = tile.n / 2;
          for (int j = 0; j <= half; ++j) {
            for (int i = -half + 1; i <= half; ++i) {
              if ((j == 0 && i <= 0) || (j == half && i < 0)) {
                continue;
              }
              const double power = std::norm(analysis.bin(i, j));
              (support::membership(tile, i, j) == Membership::inside ? band_power : outside_power)
                  .add(power);
            }
          }
        });
    if (!ran || !analyzed) {
      return log.finish();
    }
    check_groups(log, "radial shells (12, log-spaced over the band)", shells);
    check_groups(log, "folded direction sectors (12 x 15 deg of atan2(ky, kx) mod 180)", sectors);
    log.at_most("power outside the band / total, all seeds",
                outside_power.value() / (band_power.value() + outside_power.value()),
                kLeakageTolerance);
    return log.finish();
  }

  // ---- Crest sharpening: D moves surface points toward crests ----

  int crest_sharpening() {
    CheckLog log("ocean_surface.evolution.crest_sharpening");
    CudaStream stream;
    if (!stream.create(log)) {
      return log.finish();
    }
    const std::uint32_t mask =
        field_bit(TileField::elevation) | field_bit(TileField::displacement_x) |
        field_bit(TileField::displacement_y) | field_bit(TileField::displacement_xx) |
        field_bit(TileField::displacement_yy);

    // One wave eta = A cos(k.x) at t = 0, A = 0.6 m, k = dk (5, 2) on kSmallTile.
    {
      os::SeaParameters parameters{};
      const std::vector<Mode> modes = {{5, 2, {0.3, 0.0}}};
      const Spectrum h0 = support::spectrum_from_modes(modes, kSmallTile.n);
      os::TileEvaluator evaluator;
      DeviceFields fields;
      HostFields measured;
      if (support::resolve_parameters(log, SeaCase{}, parameters) &&
          create_evaluator(log, evaluator, parameters, kSmallTile, h0, stream.get()) &&
          fields.allocate(log, kSmallTile.n) &&
          support::evaluate_fields(log, evaluator, fields, 0.0, mask, stream.get(), measured)) {
        const double amplitude_m = 0.6;
        const double k_rad_m = support::bin_spacing_rad_m(kSmallTile.size_m) * std::hypot(5.0, 2.0);
        const double unit_x = 5.0 / std::hypot(5.0, 2.0);
        const double unit_y = 2.0 / std::hypot(5.0, 2.0);
        const support::ModalOracle oracle(modes,
                                          kSmallTile.size_m,
                                          kSmallTile.n,
                                          parameters.current_mps);
        const double tolerance = kGpuRelativeTolerance * oracle.amplitude_scale();
        const auto value = [&](TileField field, int ix, int jy) {
          return static_cast<double>(measured[static_cast<int>(field)][jy * kSmallTile.n + ix]);
        };
        const auto divergence = [&](int ix, int jy) {
          return value(TileField::displacement_xx, ix, jy) +
                 value(TileField::displacement_yy, ix, jy);
        };
        const auto along_k = [&](int ix, int jy) {
          return unit_x * value(TileField::displacement_x, ix, jy) +
                 unit_y * value(TileField::displacement_y, ix, jy);
        };
        // Grid points by phase k.x = 2 pi (5 ix + 2 jy) / 32: crest (0, 0) phase 0; trough
        // (2, 3) phase pi; (0, 4) phase pi/2 (past the crest); (4, 2) phase 3 pi/2 (before it).
        log.near_abs("single wave: eta at the crest",
                     value(TileField::elevation, 0, 0),
                     amplitude_m,
                     tolerance);
        log.near_abs("single wave: eta at the trough",
                     value(TileField::elevation, 2, 3),
                     -amplitude_m,
                     tolerance);
        log.near_abs("single wave: div D at the crest = -|k| A",
                     divergence(0, 0),
                     -k_rad_m * amplitude_m,
                     tolerance);
        log.near_abs("single wave: div D at the trough = +|k| A",
                     divergence(2, 3),
                     k_rad_m * amplitude_m,
                     tolerance);
        log.near_abs("single wave: D . k_hat a quarter wave past the crest = -A (back toward it)",
                     along_k(0, 4),
                     -amplitude_m,
                     tolerance);
        log.near_abs("single wave: D . k_hat a quarter wave before the crest = +A (on toward it)",
                     along_k(4, 2),
                     amplitude_m,
                     tolerance);
        log.at_most("single wave: Jacobian 1 + lambda div D at the crest (< 1: compressed)",
                    1.0 + parameters.choppiness * divergence(0, 0),
                    1.0 - 0.5 * k_rad_m * amplitude_m);
        log.at_least("single wave: Jacobian at the trough (> 1: stretched)",
                     1.0 + parameters.choppiness * divergence(2, 3),
                     1.0 + 0.5 * k_rad_m * amplitude_m);
      }
    }

    // A realized sea: mean(eta div D) = -sum |k| |h~(k, t)|^2 < 0 (Parseval; div D has the
    // real multiplier -|k|), so displaced points converge under crests and spread under troughs.
    {
      os::SeaParameters parameters{};
      Spectrum h0;
      os::TileEvaluator evaluator;
      DeviceFields fields;
      HostFields measured;
      const double t_s = 50.0;
      if (realize(log, SeaCase{4, 30.0, 0.0, 0.0, 5}, kPhaseTile, parameters, h0) &&
          create_evaluator(log, evaluator, parameters, kPhaseTile, h0, stream.get()) &&
          fields.allocate(log, kPhaseTile.n) &&
          support::evaluate_fields(log, evaluator, fields, t_s, mask, stream.get(), measured)) {
        const std::vector<float>& elevation = measured[static_cast<int>(TileField::elevation)];
        const std::vector<float>& dxx = measured[static_cast<int>(TileField::displacement_xx)];
        const std::vector<float>& dyy = measured[static_cast<int>(TileField::displacement_yy)];
        const double elevation_rms = support::root_mean_square_of(elevation);
        support::CompensatedSum covariance;
        support::CompensatedSum divergence_squares;
        support::CompensatedSum crest_jacobian;
        support::CompensatedSum trough_jacobian;
        std::int64_t crest_points = 0;
        std::int64_t trough_points = 0;
        for (std::size_t point = 0; point < elevation.size(); ++point) {
          const double divergence = static_cast<double>(dxx[point]) + dyy[point];
          covariance.add(elevation[point] * divergence);
          divergence_squares.add(divergence * divergence);
          const double jacobian = 1.0 + parameters.choppiness * divergence;
          if (elevation[point] > elevation_rms) {
            crest_jacobian.add(jacobian);
            ++crest_points;
          } else if (elevation[point] < -elevation_rms) {
            trough_jacobian.add(jacobian);
            ++trough_points;
          }
        }
        const double point_count = static_cast<double>(elevation.size());
        const double measured_covariance = covariance.value() / point_count;
        const double expected_covariance =
            -parseval_sum(h0, kPhaseTile, parameters, t_s, [](double k_rad_m) { return k_rad_m; });
        log.near_rel("realized sea: mean(eta div D) vs -sum |k| |h~|^2",
                     measured_covariance,
                     expected_covariance,
                     kCovarianceTolerance);
        log.at_most("realized sea: mean(eta div D) (< 0)", measured_covariance, 0.0);
        log.note("realized sea: correlation(eta, div D) = " +
                 format(measured_covariance /
                            (elevation_rms * std::sqrt(divergence_squares.value() / point_count)),
                        4));
        log.at_most("realized sea: mean Jacobian where eta > RMS (< 1)",
                    crest_jacobian.value() / crest_points,
                    1.0);
        log.at_least("realized sea: mean Jacobian where eta < -RMS (> 1)",
                     trough_jacobian.value() / trough_points,
                     1.0);
      }
    }
    return log.finish();
  }

  // ---- Determinism ----

  bool same_bits(const std::vector<float>& left, const std::vector<float>& right) {
    return left.size() == right.size() &&
           std::memcmp(left.data(), right.data(), left.size() * sizeof(float)) == 0;
  }

  int deterministic_gpu() {
    CheckLog log("ocean_surface.evolution.deterministic_gpu");
    const os::TileBand& tile = kPhaseTile;
    const SeaCase sea{4, 30.0, 1.0, 0.5, 5};
    CudaStream stream;
    os::SeaParameters parameters{};
    Spectrum first_h0;
    Spectrum second_h0;
    if (!stream.create(log) || !realize(log, sea, tile, parameters, first_h0) ||
        !realize(log, sea, tile, parameters, second_h0)) {
      return log.finish();
    }
    os::TileEvaluator first;
    os::TileEvaluator second;
    DeviceFields first_fields;
    DeviceFields second_fields;
    HostFields reference;
    HostFields other_instance;
    HostFields repeated;
    HostFields elsewhere;
    const double t_s = 1234.5;
    if (!create_evaluator(log, first, parameters, tile, first_h0, stream.get()) ||
        !create_evaluator(log, second, parameters, tile, second_h0, stream.get()) ||
        !first_fields.allocate(log, tile.n) || !second_fields.allocate(log, tile.n) ||
        !support::evaluate_fields(log,
                                  first,
                                  first_fields,
                                  t_s,
                                  kAllFields,
                                  stream.get(),
                                  reference) ||
        !support::evaluate_fields(log,
                                  second,
                                  second_fields,
                                  t_s,
                                  kAllFields,
                                  stream.get(),
                                  other_instance) ||
        !support::evaluate_fields(log,
                                  first,
                                  first_fields,
                                  1.0e6,
                                  kAllFields,
                                  stream.get(),
                                  elsewhere) ||
        !support::evaluate_fields(log,
                                  first,
                                  first_fields,
                                  t_s,
                                  kAllFields,
                                  stream.get(),
                                  repeated)) {
      return log.finish();
    }
    for (int index = 0; index < kFieldCount; ++index) {
      const std::string name = field_name(field_at(index));
      log.is_true(name + ": two evaluators from the same seed are bit-identical",
                  same_bits(reference[index], other_instance[index]));
      log.is_true(name + ": repeated evaluate (after another time) is bit-identical",
                  same_bits(reference[index], repeated[index]));
    }
    // One field at a time, every other pointer null: tile_fields.hpp transforms fields in
    // fixed pairs, so the values do not depend on the mask, bit for bit.
    for (int index = 0; index < kFieldCount; ++index) {
      HostFields single;
      if (!support::evaluate_fields(log,
                                    second,
                                    second_fields,
                                    t_s,
                                    1u << index,
                                    stream.get(),
                                    single)) {
        continue;
      }
      const std::string name = field_name(field_at(index));
      log.is_true(name + " alone vs with every field: bit-identical",
                  same_bits(single[index], reference[index]),
                  "max difference / RMS " +
                      format(support::largest_difference(single[index], reference[index]) /
                                 support::root_mean_square_of(reference[index]),
                             3));
    }
    return log.finish();
  }

  // ---- Error paths (the tile_fields.hpp / initial_spectrum.hpp contracts) ----

  int error_paths() {
    CheckLog log("ocean_surface.evolution.error_paths");
    using curf::StatusCode;
    os::SeaParameters parameters{};
    if (!support::resolve_parameters(log, SeaCase{}, parameters)) {
      return log.finish();
    }
    const os::TileBand& tile = kSmallTile;
    const Spectrum h0 = support::spectrum_from_modes({{5, 2, {0.3, -0.2}}}, tile.n);
    const Spectrum short_h0(h0.begin(), h0.end() - 1);
    const double not_a_number = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();
    std::vector<double> host_out;

    // Host reference.
    log.status_code(
        "evaluate_tile_host: h0 of N*N - 1 values",
        os::evaluate_tile_host(parameters, tile, short_h0, 0.0, TileField::elevation, host_out),
        StatusCode::invalid_argument);
    for (const double t_s : {not_a_number, infinity, -infinity}) {
      log.status_code(
          "evaluate_tile_host: t " + format(t_s),
          os::evaluate_tile_host(parameters, tile, h0, t_s, TileField::elevation, host_out),
          StatusCode::invalid_argument);
    }
    for (const int field : {-1, kFieldCount, 1000}) {
      log.status_code("evaluate_tile_host: field " + std::to_string(field),
                      os::evaluate_tile_host(parameters,
                                             tile,
                                             h0,
                                             0.0,
                                             static_cast<TileField>(field),
                                             host_out),
                      StatusCode::invalid_argument);
    }

    // Invalid tiles: N even in [16, 4096], L finite and > 0, 0 <= k_lo < k_hi.
    struct BadTile {
      std::string label;
      os::TileBand tile;
    };
    const std::vector<BadTile> bad_tiles = {
        {"N 33 (odd)", {50.0, 33, 0.06, 1.6}},
        {"N 14", {50.0, 14, 0.06, 1.6}},
        {"N 4098", {50.0, 4098, 0.06, 1.6}},
        {"L 0", {0.0, 32, 0.06, 1.6}},
        {"L -50", {-50.0, 32, 0.06, 1.6}},
        {"L NaN", {not_a_number, 32, 0.06, 1.6}},
        {"L inf", {infinity, 32, 0.06, 1.6}},
        {"k_lo -0.1", {50.0, 32, -0.1, 1.6}},
        {"k_lo == k_hi", {50.0, 32, 1.6, 1.6}},
        {"k_lo > k_hi", {50.0, 32, 1.6, 0.06}},
        {"k_hi NaN", {50.0, 32, 0.06, not_a_number}},
    };
    for (const BadTile& entry : bad_tiles) {
      log.status_code("check_tile_band: " + entry.label,
                      os::check_tile_band(entry.tile),
                      StatusCode::invalid_argument);
      Spectrum realized = h0;
      log.status_code("initial_spectrum: " + entry.label,
                      os::initial_spectrum(parameters, entry.tile, 0, realized),
                      StatusCode::invalid_argument);
      log.is_true("initial_spectrum leaves h0 empty: " + entry.label, realized.empty());
      log.status_code(
          "evaluate_tile_host: " + entry.label,
          os::evaluate_tile_host(parameters, entry.tile, h0, 0.0, TileField::elevation, host_out),
          StatusCode::invalid_argument);
    }
    Spectrum negative_index = h0;
    log.status_code("initial_spectrum: tile_index -1",
                    os::initial_spectrum(parameters, tile, -1, negative_index),
                    StatusCode::invalid_argument);
    log.is_true("initial_spectrum leaves h0 empty: tile_index -1", negative_index.empty());

    // GPU evaluator.
    CudaStream stream;
    DeviceFields fields;
    if (!stream.create(log) || !fields.allocate(log, tile.n)) {
      return log.finish();
    }
    const std::uint32_t elevation_bit = field_bit(TileField::elevation);
    const std::array<float*, kFieldCount> elevation_table = fields.table(elevation_bit);
    {
      os::TileEvaluator fresh;
      log.status_code("evaluate before create",
                      fresh.evaluate(0.0, elevation_bit, elevation_table.data(), stream.get()),
                      StatusCode::not_supported);
    }
    {
      os::TileEvaluator wrong_size;
      log.status_code("create: h0 of N*N - 1 values",
                      wrong_size.create(parameters, tile, short_h0, stream.get()),
                      StatusCode::invalid_argument);
    }
    for (const BadTile& entry : bad_tiles) {
      os::TileEvaluator bad;
      log.status_code("create: " + entry.label,
                      bad.create(parameters, entry.tile, h0, stream.get()),
                      StatusCode::invalid_argument);
    }
    os::TileEvaluator evaluator;
    if (!create_evaluator(log, evaluator, parameters, tile, h0, stream.get())) {
      return log.finish();
    }
    const std::array<float*, kFieldCount> all_table = fields.table(kAllFields);
    for (const std::uint32_t mask : {1u << kFieldCount, 0x80000000u, kAllFields | (1u << 20)}) {
      log.status_code("evaluate: mask " + std::to_string(mask),
                      evaluator.evaluate(0.0, mask, all_table.data(), stream.get()),
                      StatusCode::invalid_argument);
    }
    // slope_x is requested but its pointer is null.
    log.status_code("evaluate: null pointer for a requested field",
                    evaluator.evaluate(0.0,
                                       elevation_bit | field_bit(TileField::slope_x),
                                       elevation_table.data(),
                                       stream.get()),
                    StatusCode::invalid_argument);
    for (const double t_s : {not_a_number, infinity, -infinity}) {
      log.status_code("evaluate: t " + format(t_s),
                      evaluator.evaluate(t_s, elevation_bit, elevation_table.data(), stream.get()),
                      StatusCode::invalid_argument);
    }
    // The rejected calls leave the evaluator usable.
    HostFields measured;
    if (support::evaluate_fields(log,
                                 evaluator,
                                 fields,
                                 0.0,
                                 elevation_bit,
                                 stream.get(),
                                 measured)) {
      const support::ModalOracle oracle({{5, 2, {0.3, -0.2}}},
                                        tile.size_m,
                                        tile.n,
                                        parameters.current_mps);
      log.at_most(
          "evaluate after the rejected calls: max |GPU - closed form|",
          support::largest_difference(measured[static_cast<int>(TileField::elevation)],
                                      oracle.evaluate(0.0)[static_cast<int>(TileField::elevation)]),
          kGpuRelativeTolerance * oracle.amplitude_scale());
    }
    return log.finish();
  }

  // ---- Values in the excluded bins never reach a field ----

  int excluded_bins_ignored() {
    CheckLog log("ocean_surface.evolution.excluded_bins_ignored");
    const os::TileBand& tile = kSmallTile;
    const int half = tile.n / 2;
    const std::vector<Mode> modes = {{5, 2, {0.3, -0.2}},
                                     {8, 0, {0.2, 0.0}},
                                     {0, -4, {0.0, -0.1}},
                                     {7, -7, {0.05, 0.05}},
                                     {-3, 7, {-0.15, 0.35}}};
    const Spectrum clean = support::spectrum_from_modes(modes, tile.n);
    // Large values at k = 0, on the Nyquist row (j = -N/2), the Nyquist column (i = -N/2)
    // and their corner.
    Spectrum junk = clean;
    junk[support::bin_offset(0, 0, tile.n)] = {1.0e6, -2.0e6};
    for (const int index : {-half, -9, -1, 0, 3, half - 1}) {
      junk[support::bin_offset(index, -half, tile.n)] = {3.0e6, 1.0e6 * index};
      junk[support::bin_offset(-half, index, tile.n)] = {-1.0e6 * index, 4.0e6};
    }
    os::SeaParameters parameters{};
    if (!support::resolve_parameters(log, SeaCase{4, 30.0, 0.6, -0.8, 0}, parameters)) {
      return log.finish();
    }
    const auto same_values = [](const auto& left, const auto& right) {
      return left.size() == right.size() && std::equal(left.begin(), left.end(), right.begin());
    };
    CudaStream stream;
    os::TileEvaluator clean_evaluator;
    os::TileEvaluator junk_evaluator;
    DeviceFields clean_fields;
    DeviceFields junk_fields;
    const bool gpu_ready =
        stream.create(log) &&
        create_evaluator(log, clean_evaluator, parameters, tile, clean, stream.get()) &&
        create_evaluator(log, junk_evaluator, parameters, tile, junk, stream.get()) &&
        clean_fields.allocate(log, tile.n) && junk_fields.allocate(log, tile.n);
    for (const double t_s : {0.0, 13.0, 1.0e9 + 0.123}) {
      const std::string when = "t " + format(t_s, 13) + " s";
      for (int index = 0; index < kFieldCount; ++index) {
        std::vector<double> clean_values;
        std::vector<double> junk_values;
        if (host_field(log, parameters, tile, clean, t_s, field_at(index), clean_values) &&
            host_field(log, parameters, tile, junk, t_s, field_at(index), junk_values)) {
          log.is_true(when + ", host " + field_name(field_at(index)) +
                          ": identical with junk in the excluded bins",
                      same_values(clean_values, junk_values));
        }
      }
      HostFields clean_measured;
      HostFields junk_measured;
      if (gpu_ready &&
          support::evaluate_fields(log,
                                   clean_evaluator,
                                   clean_fields,
                                   t_s,
                                   kAllFields,
                                   stream.get(),
                                   clean_measured) &&
          support::evaluate_fields(log,
                                   junk_evaluator,
                                   junk_fields,
                                   t_s,
                                   kAllFields,
                                   stream.get(),
                                   junk_measured)) {
        for (int index = 0; index < kFieldCount; ++index) {
          log.is_true(when + ", GPU " + field_name(field_at(index)) +
                          ": identical with junk in the excluded bins",
                      same_values(clean_measured[index], junk_measured[index]));
        }
      }
    }
    return log.finish();
  }

  // ---- Device memory at the largest tile ----

  int device_memory() {
    CheckLog log("ocean_surface.evolution.device_memory");
    constexpr int kN = 4096;
    const os::TileBand tile{1000.0, kN, 0.05, 10.0};
    const std::vector<Mode> modes = {{5, 2, {0.3, 0.0}}};
    const Spectrum h0 = support::spectrum_from_modes(modes, kN);
    os::SeaParameters parameters{};
    CudaStream stream;
    if (!support::resolve_parameters(log, SeaCase{}, parameters) || !stream.create(log)) {
      return log.finish();
    }

    // The cuFFT work area of one N x N C2C plan, measured with a plan of the test's own.
    cufftHandle plan{};
    std::size_t work_area_bytes = 0;
    const bool measured_work_area =
        cufftCreate(&plan) == CUFFT_SUCCESS && cufftSetAutoAllocation(plan, 0) == CUFFT_SUCCESS &&
        cufftMakePlan2d(plan, kN, kN, CUFFT_C2C, &work_area_bytes) == CUFFT_SUCCESS;
    cufftDestroy(plan);
    if (!log.is_true("measure the cuFFT C2C work area at N 4096", measured_work_area)) {
      return log.finish();
    }

    os::TileEvaluator evaluator;
    log.equal("device_bytes() before create",
              static_cast<std::int64_t>(evaluator.device_bytes()),
              0);
    if (!create_evaluator(log, evaluator, parameters, tile, h0, stream.get())) {
      return log.finish();
    }
    const double point_count = static_cast<double>(kN) * kN;
    const double held_bytes = static_cast<double>(evaluator.device_bytes());
    // h0 (complex float), the intrinsic frequencies (double) and one scratch spectrum
    // (complex float): 8 bytes each per bin.
    const double table_bytes = 3.0 * 8.0 * point_count;
    log.note("device_bytes() at N 4096: " + format(held_bytes, 12) + " bytes (" +
             format(held_bytes / (1024.0 * 1024.0), 6) + " MiB); cuFFT work area " +
             format(static_cast<double>(work_area_bytes), 12) + " bytes");
    log.at_most("device_bytes() <= 3 * 8 * N^2 + cuFFT work area",
                held_bytes,
                table_bytes + static_cast<double>(work_area_bytes));

    // One field at N 4096: the single wave's crest at the origin.
    support::DeviceArray<float> elevation;
    if (!elevation.allocate(log, static_cast<std::size_t>(kN) * kN)) {
      return log.finish();
    }
    std::array<float*, kFieldCount> pointers{};
    pointers[static_cast<int>(TileField::elevation)] = elevation.data();
    float crest = 0.0f;
    if (support::quiet_status_ok(log,
                                 "evaluate at N 4096",
                                 evaluator.evaluate(0.0,
                                                    field_bit(TileField::elevation),
                                                    pointers.data(),
                                                    stream.get())) &&
        support::cuda_ok(log,
                         "copy crest",
                         cudaMemcpyAsync(&crest,
                                         elevation.data(),
                                         sizeof(float),
                                         cudaMemcpyDeviceToHost,
                                         stream.get())) &&
        support::cuda_ok(log, "synchronize", cudaStreamSynchronize(stream.get()))) {
      const support::ModalOracle oracle(modes, tile.size_m, kN, parameters.current_mps);
      log.near_abs("N 4096: eta at the crest (0, 0)",
                   crest,
                   0.6,
                   kGpuRelativeTolerance * oracle.amplitude_scale());
    }
    return log.finish();
  }

  // ---- The analysis transform itself ----

  int reference_forward_transform() {
    CheckLog log("ocean_surface.evolution.reference_forward_transform");
    constexpr int kN = 64;
    std::vector<float> field(static_cast<std::size_t>(kN) * kN);
    for (int jy = 0; jy < kN; ++jy) {
      for (int ix = 0; ix < kN; ++ix) {
        field[static_cast<std::size_t>(jy) * kN + ix] =
            static_cast<float>(std::cos(kTwoPi * (3 * ix + 5 * jy) / kN) +
                               0.5 * std::sin(kTwoPi * (-7 * ix + 2 * jy) / kN));
      }
    }
    // cos(k.x) puts 1/2 at k and -k; (1/2) sin(q.x) puts -i/4 at q and +i/4 at -q.
    const std::map<std::pair<int, int>, std::complex<double>> expected = {{{3, 5}, {0.5, 0.0}},
                                                                          {{-3, -5}, {0.5, 0.0}},
                                                                          {{-7, 2}, {0.0, -0.25}},
                                                                          {{7, -2}, {0.0, 0.25}}};
    CudaStream stream;
    ForwardSpectrum analysis;
    Spectrum spectrum;
    if (!stream.create(log) || !analysis.create(log, kN, stream.get()) ||
        !measure_spectrum(log, analysis, field, kN, spectrum)) {
      return log.finish();
    }
    double worst = 0.0;
    for (int j = -kN / 2; j < kN / 2; ++j) {
      for (int i = -kN / 2; i < kN / 2; ++i) {
        const auto found = expected.find({i, j});
        const std::complex<double> target =
            found == expected.end() ? std::complex<double>{} : found->second;
        worst =
            support::worst_of(worst, std::abs(spectrum[support::bin_offset(i, j, kN)] - target));
      }
    }
    log.at_most("max |analysis bin - expected| over all bins", worst, kForwardTransformTolerance);
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"sparse_host", sparse_host},
      {"time_derivatives_host", time_derivatives_host},
      {"variance_constant_host", variance_constant_host},
      {"reference_forward_transform", reference_forward_transform},
      {"sparse_gpu", sparse_gpu},
      {"gpu_matches_host", gpu_matches_host},
      {"variance_constant_gpu", variance_constant_gpu},
      {"phase_speed", [] { return phase_speed("phase_speed", 0.0, 0.0); }},
      {"phase_speed_current", [] { return phase_speed("phase_speed_current", 1.0, 0.5); }},
      {"ensemble_variance", ensemble_variance},
      {"ensemble_spectrum", ensemble_spectrum},
      {"crest_sharpening", crest_sharpening},
      {"deterministic_gpu", deterministic_gpu},
      {"gpu_matches_host_large", gpu_matches_host_large},
      {"error_paths", error_paths},
      {"excluded_bins_ignored", excluded_bins_ignored},
      {"device_memory", device_memory},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::cerr << "usage: curf_ocean_surface_evolution_test <check>\n";
    return 2;
  }
  return found->second();
}
