// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host checks of the spectrum: JONSWAP/PM normalization by independent quadrature, the
// formulas of docs/explanation/simulation/physics/ocean-surface.md, cos-2s spreading, the
// wavenumber density and the band limits. The first argument names the check; ctest registers each
// as ocean_surface.spectrum.<check>.

#include "spectrum/spectrum.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <curf/core/constants.hpp>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "spectrum/sea_inputs.hpp"
#include "test_support.hpp"

namespace {

  namespace os = curf::ocean_surface;
  namespace support = ocean_surface_test;
  using curf::kStandardGravity;
  using support::CheckLog;
  using support::format;
  using support::kPi;
  using support::kTwoPi;
  using support::QuadratureResult;

  constexpr double kInfinity = std::numeric_limits<double>::infinity();

  // Tolerances.
  constexpr double kVarianceRelativeTolerance = 1e-9;
  constexpr double kShapeRelativeTolerance = 1e-12;
  constexpr double kPiersonMoskowitzNormalizationTolerance = 1e-12;
  constexpr double kApproximateNormalizationTolerance = 0.015;
  constexpr double kSpreadingIntegralTolerance = 1e-12;
  constexpr double kSpreadingFormulaRelativeTolerance = 1e-10;
  constexpr double kSpreadingExponentRelativeTolerance = 1e-12;
  constexpr double kDensityFormulaRelativeTolerance = 1e-10;
  constexpr double kDensityIntegralRelativeTolerance = 1e-6;
  constexpr double kBandFractionUpper = 1e-6;
  constexpr double kBandFractionLower = 1e-9;
  // The two quadratures that define and measure the fraction below k_min each resolve it to
  // far better than 1e-6 of itself.
  constexpr double kBandFractionQuadratureSlack = 1e-6;

  // A sea set entirely by overrides, so the reference needs nothing from the plugin.
  struct SeaCase {
    double hs_m;
    double tp_s;
    double gamma;
    double spreading_s_max;
    double direction_deg;
  };

  std::string describe(const SeaCase& sea) {
    return "Hs " + format(sea.hs_m) + " m, Tp " + format(sea.tp_s) + " s, gamma " +
           format(sea.gamma) + ", s_max " + format(sea.spreading_s_max) + ", direction " +
           format(sea.direction_deg) + " deg";
  }

  bool resolve(CheckLog& log,
               const SeaCase& sea,
               os::SeaParameters& parameters,
               double spacing_m = 0.25) {
    os::SeaInputs inputs;
    inputs.overrides.hs_m = sea.hs_m;
    inputs.overrides.tp_s = sea.tp_s;
    inputs.overrides.gamma = sea.gamma;
    inputs.overrides.spreading_s_max = sea.spreading_s_max;
    inputs.direction_deg = sea.direction_deg;
    inputs.region.spacing_m = spacing_m;
    const curf::Status status = os::resolve_sea_parameters(inputs, parameters);
    return log.status_ok(describe(sea) + " resolve", status);
  }

  double direction_rad(const SeaCase& sea) {
    return support::degrees_to_radians(sea.direction_deg);
  }

  double peak_rad_s(const SeaCase& sea) { return support::peak_angular_frequency_rad_s(sea.tp_s); }

  double variance_m2(double hs_m) { return hs_m * hs_m / 16.0; }

  // A_gamma by this test's own quadrature: (Hs^2 / 16) / integral of the unnormalized shape.
  double reference_normalization(double gamma) {
    constexpr double kHs_m = 1.0;
    constexpr double kTp_s = 5.0;
    const auto shape = [&](double omega_rad_s) {
      return support::jonswap_shape_m2s(kHs_m, kTp_s, gamma, omega_rad_s);
    };
    const QuadratureResult result =
        support::frequency_integral(shape, kTp_s, 0.0, kInfinity, 1e-14);
    return variance_m2(kHs_m) / result.value;
  }

  // Breakpoints over [start, start + 2 pi]: the peak and the cusp of D, wherever they fall.
  std::vector<double> turn_breakpoints(double start_rad, double mean_direction_rad) {
    std::vector<double> breakpoints{start_rad, start_rad + kTwoPi};
    for (int turn = -3; turn <= 3; ++turn) {
      for (double feature_rad : {mean_direction_rad, mean_direction_rad + kPi}) {
        const double candidate_rad = feature_rad + kTwoPi * turn;
        if (candidate_rad > start_rad && candidate_rad < start_rad + kTwoPi) {
          breakpoints.push_back(candidate_rad);
        }
      }
    }
    std::sort(breakpoints.begin(), breakpoints.end());
    return breakpoints;
  }

  // ---- Checks ----

  // The test's own numerics, with no plugin call: if this fails, the oracle is wrong.
  int reference_quadrature() {
    CheckLog log("ocean_surface.spectrum.reference_quadrature");
    for (double tp_s : {1.0, 5.0, 16.0, 30.0}) {
      constexpr double kHs_m = 2.0;
      const auto pierson_moskowitz = [&](double omega_rad_s) {
        return support::jonswap_shape_m2s(kHs_m, tp_s, 1.0, omega_rad_s);
      };
      const QuadratureResult result =
          support::frequency_integral(pierson_moskowitz, tp_s, 0.0, kInfinity, 1e-14);
      log.is_true("PM Tp " + format(tp_s) + " s quadrature converged", result.converged);
      log.near_rel("PM Tp " + format(tp_s) + " s: integral = Hs^2/16 (closed form)",
                   result.value,
                   variance_m2(kHs_m),
                   1e-13);
    }

    log.near_rel("G(1/2) = 1/4", std::exp(support::log_spreading_normalization(0.5)), 0.25, 1e-14);
    log.near_rel("G(1) = 1/pi",
                 std::exp(support::log_spreading_normalization(1.0)),
                 1.0 / kPi,
                 1e-14);
    log.near_rel("G(2) = 4/(3 pi)",
                 std::exp(support::log_spreading_normalization(2.0)),
                 4.0 / (3.0 * kPi),
                 1e-14);

    for (double s : {0.0032, 0.3125, 1.0, 10.0, 100.0}) {
      for (double mean_direction_rad : {0.0, 2.5}) {
        const std::string label = "s " + format(s) + ", theta0 " + format(mean_direction_rad);
        const auto spreading = [&](double theta_rad) {
          return support::spreading_per_rad(s, mean_direction_rad, theta_rad);
        };
        const auto first_moment = [&](double theta_rad) {
          return spreading(theta_rad) * std::cos(theta_rad - mean_direction_rad);
        };
        const std::vector<double> breakpoints =
            turn_breakpoints(mean_direction_rad - kPi, mean_direction_rad);
        log.near_abs(label + ": integral of D over 2 pi",
                     support::integrate(spreading, breakpoints, 1e-14, 0.0, 4000).value,
                     1.0,
                     kSpreadingIntegralTolerance);
        log.near_abs(label + ": E[cos(theta - theta0)] = s/(s+1)",
                     support::integrate(first_moment, breakpoints, 1e-14, 1e-15, 4000).value,
                     s / (s + 1.0),
                     kSpreadingIntegralTolerance);
      }
    }

    // The 1.5% sanity window on 1 - 0.287 ln gamma must hold for the oracle itself.
    const double approximate = 1.0 - 0.287 * std::log(3.3);
    log.near_rel("reference A_3.3 vs 1 - 0.287 ln 3.3",
                 reference_normalization(3.3),
                 approximate,
                 kApproximateNormalizationTolerance);
    for (double gamma : {1.0, 2.0, 3.3, 5.0, 7.0, 10.0}) {
      log.note("reference A_gamma at gamma " + format(gamma) + ": " +
               format(reference_normalization(gamma), 15));
    }
    return log.finish();
  }

  int normalization() {
    CheckLog log("ocean_surface.spectrum.normalization");
    log.near_abs("A_1 (Pierson-Moskowitz)",
                 os::jonswap_normalization(1.0),
                 1.0,
                 kPiersonMoskowitzNormalizationTolerance);
    for (double gamma : {1.0, 2.0, 3.3, 5.0, 7.0, 10.0}) {
      log.near_rel("A_gamma at gamma " + format(gamma) + " vs independent quadrature",
                   os::jonswap_normalization(gamma),
                   reference_normalization(gamma),
                   kVarianceRelativeTolerance);
    }
    log.near_rel("A_3.3 vs 1 - 0.287 ln 3.3 (sanity)",
                 os::jonswap_normalization(3.3),
                 1.0 - 0.287 * std::log(3.3),
                 kApproximateNormalizationTolerance);
    return log.finish();
  }

  int integral_equals_m0() {
    CheckLog log("ocean_surface.spectrum.integral_equals_m0");
    const std::vector<std::pair<double, double>> heights_and_periods =
        {{0.10, 2.5}, {0.85, 5.0}, {3.0, 8.0}, {16.0, 16.0}, {0.5, 1.0}, {2.0, 30.0}};
    for (const auto& [hs_m, tp_s] : heights_and_periods) {
      for (double gamma : {1.0, 3.3, 7.0}) {
        const SeaCase sea{hs_m, tp_s, gamma, 10.0, 0.0};
        os::SeaParameters parameters{};
        if (!resolve(log, sea, parameters)) {
          continue;
        }
        const auto spectrum = [&](double omega_rad_s) {
          return os::frequency_spectrum(parameters, omega_rad_s);
        };
        const QuadratureResult result =
            support::frequency_integral(spectrum, tp_s, 0.0, kInfinity, 1e-13);
        log.is_true(describe(sea) + " quadrature converged", result.converged);
        log.near_rel(describe(sea) + ": integral of S over (0, inf) = Hs^2/16",
                     result.value,
                     variance_m2(hs_m),
                     kVarianceRelativeTolerance);
      }
    }
    return log.finish();
  }

  int shape_matches_jonswap() {
    CheckLog log("ocean_surface.spectrum.shape_matches_jonswap");
    const std::vector<SeaCase> seas = {{0.85, 5.0, 3.3, 10.0, 0.0},
                                       {3.0, 8.0, 1.0, 10.0, 0.0},
                                       {16.0, 16.0, 7.0, 10.0, 0.0},
                                       {0.5, 1.0, 10.0, 10.0, 0.0},
                                       {2.0, 30.0, 2.0, 10.0, 0.0}};
    for (const SeaCase& sea : seas) {
      os::SeaParameters parameters{};
      if (!resolve(log, sea, parameters)) {
        continue;
      }
      const double normalization = os::jonswap_normalization(sea.gamma);
      std::vector<double> ratios = {1.0, 1.0 - 1e-9, 1.0 + 1e-9};
      for (int i = 0; i <= 200; ++i) {
        ratios.push_back(0.4 * std::pow(25.0, i / 200.0));
      }
      double worst_error = 0.0;
      double worst_ratio = 0.0;
      for (double ratio : ratios) {
        const double omega_rad_s = peak_rad_s(sea) * ratio;
        const double expected =
            normalization * support::jonswap_shape_m2s(sea.hs_m, sea.tp_s, sea.gamma, omega_rad_s);
        const double error =
            std::abs(os::frequency_spectrum(parameters, omega_rad_s) - expected) / expected;
        if (!(error <= worst_error)) {
          worst_error = error;
          worst_ratio = ratio;
        }
      }
      log.at_most(describe(sea) + ": worst relative error of S vs A_gamma x JONSWAP shape over " +
                      "0.4-10 wp (at " + format(worst_ratio) + " wp)",
                  worst_error,
                  kShapeRelativeTolerance);
      log.same(describe(sea) + ": S(0)", os::frequency_spectrum(parameters, 0.0), 0.0);
      log.same(describe(sea) + ": S(-1)", os::frequency_spectrum(parameters, -1.0), 0.0);
    }
    return log.finish();
  }

  int peak_at_peak_frequency() {
    CheckLog log("ocean_surface.spectrum.peak_at_peak_frequency");
    const std::vector<SeaCase> seas = {{0.85, 5.0, 1.0, 10.0, 0.0},
                                       {0.85, 5.0, 3.3, 10.0, 0.0},
                                       {3.0, 8.0, 7.0, 10.0, 0.0},
                                       {16.0, 16.0, 3.3, 10.0, 0.0},
                                       {0.5, 1.0, 10.0, 10.0, 0.0}};
    constexpr double kRelativeStep = 1e-4;
    constexpr int kStepsEachSide = 2000;
    for (const SeaCase& sea : seas) {
      os::SeaParameters parameters{};
      if (!resolve(log, sea, parameters)) {
        continue;
      }
      double best_omega_rad_s = 0.0;
      double best_value = -1.0;
      for (int i = -kStepsEachSide; i <= kStepsEachSide; ++i) {
        const double omega_rad_s = peak_rad_s(sea) * (1.0 + kRelativeStep * i);
        const double value = os::frequency_spectrum(parameters, omega_rad_s);
        if (value > best_value) {
          best_value = value;
          best_omega_rad_s = omega_rad_s;
        }
      }
      log.near_abs(describe(sea) + ": argmax of S over wp (1 +- 0.2) in steps of 1e-4 wp",
                   best_omega_rad_s,
                   peak_rad_s(sea),
                   kRelativeStep * peak_rad_s(sea));
    }
    return log.finish();
  }

  int spreading_exponent() {
    CheckLog log("ocean_surface.spectrum.spreading_exponent");
    for (double spreading_s_max : {1.0, 10.0, 100.0}) {
      for (double tp_s : {2.5, 8.0, 16.0}) {
        const SeaCase sea{1.0, tp_s, 3.3, spreading_s_max, 0.0};
        os::SeaParameters parameters{};
        if (!resolve(log, sea, parameters)) {
          continue;
        }
        double worst_error = 0.0;
        for (double ratio : {0.2, 0.5, 0.9, 0.999, 1.001, 1.1, 2.0, 5.0, 20.0}) {
          const double omega_rad_s = peak_rad_s(sea) * ratio;
          const double expected = support::spreading_exponent(spreading_s_max, tp_s, omega_rad_s);
          const double measured = os::spreading_exponent(parameters, omega_rad_s);
          worst_error = support::worst_of(worst_error, std::abs(measured - expected) / expected);
        }
        log.at_most(describe(sea) + ": worst relative error of s(w) vs the reference formula",
                    worst_error,
                    kSpreadingExponentRelativeTolerance);
        log.near_rel(describe(sea) + ": s(wp) = s_max",
                     os::spreading_exponent(parameters, peak_rad_s(sea)),
                     spreading_s_max,
                     1e-15);
      }
    }
    return log.finish();
  }

  int spreading_normalized() {
    CheckLog log("ocean_surface.spectrum.spreading_normalized");
    for (double spreading_s_max : {10.0, 100.0}) {
      for (double direction_deg : {0.0, 30.0, -150.0, 180.0}) {
        const SeaCase sea{3.0, 8.0, 3.3, spreading_s_max, direction_deg};
        os::SeaParameters parameters{};
        if (!resolve(log, sea, parameters)) {
          continue;
        }
        const double mean_direction_rad = direction_rad(sea);
        for (double ratio : {0.2, 0.5, 0.8, 1.0, 2.0, 5.0, 20.0}) {
          const double omega_rad_s = peak_rad_s(sea) * ratio;
          const double s = support::spreading_exponent(spreading_s_max, sea.tp_s, omega_rad_s);
          const std::string label =
              describe(sea) + ", w " + format(ratio) + " wp (s " + format(s) + ")";
          const auto spreading = [&](double theta_rad) {
            return os::spreading(parameters, omega_rad_s, theta_rad);
          };

          double worst_error = 0.0;
          for (double start_rad : {mean_direction_rad - kPi, 0.0, -7.0}) {
            const QuadratureResult result =
                support::integrate(spreading,
                                   turn_breakpoints(start_rad, mean_direction_rad),
                                   1e-14,
                                   0.0,
                                   4000);
            worst_error = support::worst_of(worst_error, std::abs(result.value - 1.0));
          }
          log.at_most(label + ": |integral of D over 2 pi - 1|, worst of 3 intervals",
                      worst_error,
                      kSpreadingIntegralTolerance);

          const std::vector<double> breakpoints =
              turn_breakpoints(mean_direction_rad - kPi, mean_direction_rad);
          const auto cosine_moment = [&](double theta_rad) {
            return spreading(theta_rad) * std::cos(theta_rad - mean_direction_rad);
          };
          const auto sine_moment = [&](double theta_rad) {
            return spreading(theta_rad) * std::sin(theta_rad - mean_direction_rad);
          };
          log.near_abs(label + ": E[cos(theta - theta0)] = s/(s+1)",
                       support::integrate(cosine_moment, breakpoints, 1e-14, 1e-15, 4000).value,
                       s / (s + 1.0),
                       kSpreadingIntegralTolerance);
          log.near_abs(label + ": E[sin(theta - theta0)] = 0 (mean direction is theta0)",
                       support::integrate(sine_moment, breakpoints, 1e-14, 1e-15, 4000).value,
                       0.0,
                       kSpreadingIntegralTolerance);
        }
      }
    }
    return log.finish();
  }

  int spreading_matches_formula() {
    CheckLog log("ocean_surface.spectrum.spreading_matches_formula");
    for (double spreading_s_max : {1.0, 10.0, 100.0}) {
      for (double direction_deg : {0.0, 30.0, -150.0, 180.0}) {
        const SeaCase sea{3.0, 8.0, 3.3, spreading_s_max, direction_deg};
        os::SeaParameters parameters{};
        if (!resolve(log, sea, parameters)) {
          continue;
        }
        const double mean_direction_rad = direction_rad(sea);
        double worst_error = 0.0;
        std::int64_t nonfinite_or_negative = 0;
        for (double ratio : {0.2, 0.5, 1.0, 2.0, 20.0}) {
          const double omega_rad_s = peak_rad_s(sea) * ratio;
          const double s = support::spreading_exponent(spreading_s_max, sea.tp_s, omega_rad_s);
          for (int turn = -2; turn <= 2; ++turn) {
            for (int step = -60; step <= 60; ++step) {
              const double offset_rad = kPi * step / 60.0;
              const double theta_rad = mean_direction_rad + offset_rad + kTwoPi * turn;
              const double measured = os::spreading(parameters, omega_rad_s, theta_rad);
              nonfinite_or_negative += std::isfinite(measured) && measured >= 0.0 ? 0 : 1;
              // Beyond 3 pi / 4 the 2s power amplifies the rounding of cos near its zero.
              if (std::abs(offset_rad) <= 0.75 * kPi) {
                const double expected =
                    support::spreading_per_rad(s, mean_direction_rad, theta_rad);
                worst_error =
                    support::worst_of(worst_error, std::abs(measured - expected) / expected);
              }
            }
          }
        }
        log.at_most(describe(sea) + ": worst relative error of D vs G(s) cos^2s((theta-theta0)/2)",
                    worst_error,
                    kSpreadingFormulaRelativeTolerance);
        log.equal(describe(sea) + ": nonfinite or negative D values", nonfinite_or_negative, 0);
      }
    }
    return log.finish();
  }

  int spreading_large_s() {
    CheckLog log("ocean_surface.spectrum.spreading_large_s");
    // s_max = 100 at the peak gives s = 100; Gamma(2s + 1) = Gamma(201) overflows a double.
    const SeaCase sea{3.0, 8.0, 3.3, 100.0, 30.0};
    os::SeaParameters parameters{};
    if (!resolve(log, sea, parameters)) {
      return log.finish();
    }
    const double mean_direction_rad = direction_rad(sea);
    const double omega_rad_s = peak_rad_s(sea);
    const double peak_value = os::spreading(parameters, omega_rad_s, mean_direction_rad);
    log.is_true("D(theta0) finite at s = 100", std::isfinite(peak_value), format(peak_value, 15));
    log.near_rel("D(theta0) = G(100) from lgamma",
                 peak_value,
                 std::exp(support::log_spreading_normalization(100.0)),
                 kSpreadingFormulaRelativeTolerance);
    std::int64_t nonfinite_or_negative = 0;
    for (int step = -720; step <= 720; ++step) {
      const double value = os::spreading(parameters, omega_rad_s, kPi * step / 360.0);
      nonfinite_or_negative += std::isfinite(value) && value >= 0.0 ? 0 : 1;
    }
    log.equal("nonfinite or negative D over [-2 pi, 2 pi]", nonfinite_or_negative, 0);
    const double back_value = os::spreading(parameters, omega_rad_s, mean_direction_rad + kPi);
    log.is_true("D(theta0 + pi) finite and >= 0",
                std::isfinite(back_value) && back_value >= 0.0,
                format(back_value, 15));
    return log.finish();
  }

  int wavenumber_density_formula() {
    CheckLog log("ocean_surface.spectrum.wavenumber_density_formula");
    const std::vector<SeaCase> seas = {{0.85, 5.0, 3.3, 10.0, 0.0},
                                       {3.0, 8.0, 1.0, 25.0, 30.0},
                                       {16.0, 16.0, 7.0, 100.0, -150.0},
                                       {0.5, 1.0, 10.0, 1.0, 180.0}};
    for (const SeaCase& sea : seas) {
      os::SeaParameters parameters{};
      if (!resolve(log, sea, parameters)) {
        continue;
      }
      const support::SeaShape shape{sea.hs_m,
                                    sea.tp_s,
                                    sea.gamma,
                                    sea.spreading_s_max,
                                    direction_rad(sea),
                                    os::jonswap_normalization(sea.gamma)};
      const double peak_k_rad_m = peak_rad_s(sea) * peak_rad_s(sea) / curf::kStandardGravity;
      double worst_error = 0.0;
      for (double k_ratio : {0.3, 0.7, 1.0, 1.5, 3.0, 10.0, 50.0}) {
        for (double offset_rad :
             {0.0, 0.25 * kPi, -0.25 * kPi, 0.5 * kPi, -0.5 * kPi, 0.75 * kPi, -0.75 * kPi}) {
          const double k_rad_m = k_ratio * peak_k_rad_m;
          const double theta_rad = shape.direction_rad + offset_rad;
          const double kx_rad_m = k_rad_m * std::cos(theta_rad);
          const double ky_rad_m = k_rad_m * std::sin(theta_rad);
          const double expected = support::wavenumber_density_m4(shape, kx_rad_m, ky_rad_m);
          const double measured = os::wavenumber_density(parameters, kx_rad_m, ky_rad_m);
          worst_error = support::worst_of(worst_error, std::abs(measured - expected) / expected);
        }
      }
      log.at_most(describe(sea) + ": worst relative error of Phi vs S D (dw/dk) / k",
                  worst_error,
                  kDensityFormulaRelativeTolerance);
      log.same(describe(sea) + ": Phi(0, 0)", os::wavenumber_density(parameters, 0.0, 0.0), 0.0);

      const double along = os::wavenumber_density(parameters,
                                                  peak_k_rad_m * std::cos(shape.direction_rad),
                                                  peak_k_rad_m * std::sin(shape.direction_rad));
      const double against = os::wavenumber_density(parameters,
                                                    -peak_k_rad_m * std::cos(shape.direction_rad),
                                                    -peak_k_rad_m * std::sin(shape.direction_rad));
      log.at_most(describe(sea) + ": Phi(-k_p) / Phi(+k_p) along theta0 (directional)",
                  against / along,
                  1e-12);
    }
    return log.finish();
  }

  int wavenumber_density_integral() {
    CheckLog log("ocean_surface.spectrum.wavenumber_density_integral");
    const std::vector<SeaCase> seas = {{0.85, 5.0, 3.3, 10.0, 30.0},
                                       {7.5, 12.0, 1.0, 10.0, -150.0},
                                       {0.1, 2.5, 7.0, 100.0, 180.0}};
    for (const SeaCase& sea : seas) {
      os::SeaParameters parameters{};
      if (!resolve(log, sea, parameters)) {
        continue;
      }
      const auto density = [&parameters](double kx_rad_m, double ky_rad_m) {
        return os::wavenumber_density(parameters, kx_rad_m, ky_rad_m);
      };
      support::PolarIntegrator integrator(density, sea.tp_s, direction_rad(sea));
      const QuadratureResult result = integrator.annulus_integral(0.0, kInfinity, 0, 1e-10);
      log.is_true(describe(sea) + " quadrature converged", result.converged);
      log.equal(describe(sea) + " unconverged angular integrals",
                integrator.unconverged_angular_integrals(),
                0);
      log.near_rel(describe(sea) + ": integral of Phi d^2k = Hs^2/16",
                   result.value,
                   variance_m2(sea.hs_m),
                   kDensityIntegralRelativeTolerance);
    }
    return log.finish();
  }

  int band_limits() {
    CheckLog log("ocean_surface.spectrum.band_limits");
    for (int sea_state : {1, 3, 5, 7, 9}) {
      for (double gamma : {1.0, 3.3, 7.0}) {
        for (double spacing_m : {0.25, 1.0}) {
          os::SeaInputs inputs;
          inputs.sea_state = sea_state;
          inputs.overrides.gamma = gamma;
          inputs.direction_deg = 30.0;
          inputs.region.spacing_m = spacing_m;
          const std::string label = "sea state " + std::to_string(sea_state) + ", gamma " +
                                    format(gamma) + ", spacing " + format(spacing_m) + " m";
          os::SeaParameters parameters{};
          if (!log.status_ok(label + " resolve", os::resolve_sea_parameters(inputs, parameters))) {
            continue;
          }
          os::BandLimits limits{};
          if (!log.status_ok(label + " band_limits", os::band_limits(parameters, limits))) {
            continue;
          }
          log.near_rel(label + ": k_max = pi / spacing",
                       limits.k_max_rad_m,
                       kPi / spacing_m,
                       1e-15);

          const auto density = [&parameters](double kx_rad_m, double ky_rad_m) {
            return os::wavenumber_density(parameters, kx_rad_m, ky_rad_m);
          };
          support::PolarIntegrator integrator(density,
                                              parameters.tp_s,
                                              support::degrees_to_radians(30.0));
          const QuadratureResult below =
              integrator.annulus_integral(0.0, limits.k_min_rad_m, 0, 1e-8);
          log.is_true(label + " quadrature converged",
                      below.converged && integrator.unconverged_angular_integrals() == 0);
          log.within(
              label + ": fraction of m0 below k_min = " + format(limits.k_min_rad_m, 9) + " rad/m",
              below.value / variance_m2(parameters.hs_m),
              kBandFractionLower,
              kBandFractionUpper * (1.0 + kBandFractionQuadratureSlack));
        }
      }
    }
    return log.finish();
  }

  int band_limits_rejects_coarse_raster() {
    CheckLog log("ocean_surface.spectrum.band_limits_rejects_coarse_raster");
    struct CoarseCase {
      std::string label;
      int sea_state;
      std::optional<double> tp_s;
      double spacing_m;
      bool rejected;
    };
    // Sea state 0: k_p = 1.006 rad/m, k_min >= 0.246 rad/m; Tp 1 s: k_p = 4.03, k_min >= 0.98.
    const std::vector<CoarseCase> cases = {
        {"sea state 0, spacing 20 m (k_max 0.157 rad/m)", 0, std::nullopt, 20.0, true},
        {"Tp 1 s, spacing 5 m (k_max 0.628 rad/m)", 3, 1.0, 5.0, true},
        {"sea state 0, spacing 1 m (k_max 3.14 rad/m)", 0, std::nullopt, 1.0, false},
        {"Tp 1 s, spacing 0.25 m (k_max 12.6 rad/m)", 3, 1.0, 0.25, false},
    };
    for (const CoarseCase& entry : cases) {
      os::SeaInputs inputs;
      inputs.sea_state = entry.sea_state;
      inputs.overrides.tp_s = entry.tp_s;
      inputs.region.spacing_m = entry.spacing_m;
      os::SeaParameters parameters{};
      const curf::Status status = os::resolve_sea_parameters(inputs, parameters);
      if (!log.status_ok(entry.label + " resolve", status)) {
        continue;
      }
      os::BandLimits limits{};
      log.status_code(entry.label + (entry.rejected ? " rejected" : " accepted"),
                      os::band_limits(parameters, limits),
                      entry.rejected ? curf::StatusCode::invalid_argument : curf::StatusCode::ok);
    }
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"reference_quadrature", reference_quadrature},
      {"normalization", normalization},
      {"integral_equals_m0", integral_equals_m0},
      {"shape_matches_jonswap", shape_matches_jonswap},
      {"peak_at_peak_frequency", peak_at_peak_frequency},
      {"spreading_exponent", spreading_exponent},
      {"spreading_normalized", spreading_normalized},
      {"spreading_matches_formula", spreading_matches_formula},
      {"spreading_large_s", spreading_large_s},
      {"wavenumber_density_formula", wavenumber_density_formula},
      {"wavenumber_density_integral", wavenumber_density_integral},
      {"band_limits", band_limits},
      {"band_limits_rejects_coarse_raster", band_limits_rejects_coarse_raster},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::cerr << "usage: curf_ocean_surface_spectrum_test <check>\n";
    return 2;
  }
  return found->second();
}
