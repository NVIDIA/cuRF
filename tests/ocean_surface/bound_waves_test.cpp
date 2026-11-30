// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host checks of the second-order kernels and oracles
// (docs/explanation/simulation/physics/ocean-surface.md, "Second-order bound waves"): the
// deep-water kernels of second_order/bound_kernels.hpp against two transcriptions and their limits,
// the FP64 oracle bound_elevation_exact and choppy_mean_drop_m of bound_exact.hpp, and the test's
// Eulerian oracle on one wave against Stokes. The low-rank correction is checked in the
// low_rank_*_test.cpp files. The first argument names the check; ctest registers each as
// ocean_surface.bound_waves.<check>.

#include <array>
#include <cmath>
#include <complex>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "bound_exact.hpp"
#include "bound_waves_support.hpp"
#include "cascade/cascade_plan.hpp"
#include "second_order/bound_kernels.hpp"
#include "test_support.hpp"
#include "tile_support.hpp"

namespace {

  namespace os = curf::ocean_surface;
  namespace support = ocean_surface_test;
  namespace bound = ocean_surface_test::bound;
  using bound::BoundSpectrum;
  using bound::Complex;
  using bound::EulerianValues;
  using bound::FreeMode;
  using bound::LinearSea;
  using support::CheckLog;
  using support::format;
  using support::kPi;
  using support::kTwoPi;
  using support::Spectrum;

  // ---- Tolerances ----

  constexpr double kKernelTolerance = 1e-12;  // of |k_m| + |k_n|
  constexpr double kFormAgreement = 1e-13;    // derived vs Sharma-Dean transcription
  constexpr double kOracleAgreement = 1e-11;  // of the pair L1 sum

  // The plugin kernels (second_order/bound_kernels.hpp) at host wavevectors.
  double plugin_sum_kernel(double kmx, double kmy, double knx, double kny) {
    return os::sum_kernel_of(os::make_wave_vector(kmx, kmy), os::make_wave_vector(knx, kny));
  }

  double plugin_difference_kernel(double kmx, double kmy, double knx, double kny) {
    return os::difference_kernel_of(os::make_wave_vector(kmx, kmy), os::make_wave_vector(knx, kny));
  }

  // ======================================================================================
  // Host checks
  // ======================================================================================

  // The kernels against the Sharma-Dean (Forristall) transcription and the derived form at
  // random pairs, and their limits: one wave, collinear and antiparallel pairs, zero
  // wavevectors, symmetry, inversion, rotation, scaling, and continuity near equal and near
  // collinear wavevectors.
  int kernels_limits() {
    CheckLog log("bound_waves.kernels_limits");
    support::SplitMix64 random(20261102ULL);
    auto uniform = [&random]() { return 0.5 * (random.symmetric() + 1.0); };
    auto magnitude = [&uniform]() { return 1e-3 * std::pow(2000.0, uniform()); };  // 1e-3..2 rad/m

    using Kernel = double (*)(double, double, double, double);
    const std::array<std::pair<const char*, Kernel>, 2> plugin{
        std::pair<const char*, Kernel>{"sum", &plugin_sum_kernel},
        std::pair<const char*, Kernel>{"difference", &plugin_difference_kernel}};
    const std::array<Kernel, 2> transcription{&bound::sharma_dean_sum_kernel,
                                              &bound::sharma_dean_difference_kernel};
    const std::array<Kernel, 2> derived{&bound::derived_sum_kernel,
                                        &bound::derived_difference_kernel};

    // Random pairs.
    std::array<double, 2> worst_plugin{};
    std::array<double, 2> worst_forms{};
    std::array<double, 2> worst_symmetry{};
    std::array<double, 2> worst_inversion{};
    std::array<double, 2> worst_rotation{};
    std::array<double, 2> worst_scaling{};
    for (int pair = 0; pair < 4000; ++pair) {
      const double km = magnitude();
      const double kn = magnitude();
      const double theta_m = kPi * random.symmetric();
      const double theta_n = kPi * random.symmetric();
      const double kmx = km * std::cos(theta_m);
      const double kmy = km * std::sin(theta_m);
      const double knx = kn * std::cos(theta_n);
      const double kny = kn * std::sin(theta_n);
      const double scale = km + kn;
      const double rotation = kPi * random.symmetric();
      const double c = std::cos(rotation);
      const double s = std::sin(rotation);
      constexpr double kStretch = 3.7;
      for (int kind = 0; kind < 2; ++kind) {
        const Kernel kernel = plugin[kind].second;
        const double value = kernel(kmx, kmy, knx, kny);
        const double reference = transcription[kind](kmx, kmy, knx, kny);
        worst_plugin[kind] =
            support::worst_of(worst_plugin[kind], std::abs(value - reference) / scale);
        worst_forms[kind] =
            support::worst_of(worst_forms[kind],
                              std::abs(derived[kind](kmx, kmy, knx, kny) - reference) / scale);
        worst_symmetry[kind] =
            support::worst_of(worst_symmetry[kind],
                              std::abs(kernel(knx, kny, kmx, kmy) - value) / scale);
        worst_inversion[kind] =
            support::worst_of(worst_inversion[kind],
                              std::abs(kernel(-kmx, -kmy, -knx, -kny) - value) / scale);
        worst_rotation[kind] = support::worst_of(
            worst_rotation[kind],
            std::abs(
                kernel(c * kmx - s * kmy, s * kmx + c * kmy, c * knx - s * kny, s * knx + c * kny) -
                value) /
                scale);
        worst_scaling[kind] = support::worst_of(
            worst_scaling[kind],
            std::abs(kernel(kStretch * kmx, kStretch * kmy, kStretch * knx, kStretch * kny) -
                     kStretch * value) /
                (kStretch * scale));
      }
    }
    for (int kind = 0; kind < 2; ++kind) {
      const std::string name = plugin[kind].first;
      log.at_most(name + " kernel vs Sharma-Dean deep water, 4000 random pairs (of |k_m|+|k_n|)",
                  worst_plugin[kind],
                  kKernelTolerance);
      log.at_most(name + " kernel: derived form vs Sharma-Dean transcription",
                  worst_forms[kind],
                  kFormAgreement);
      log.at_most(name + " kernel symmetry B(m, n) = B(n, m)",
                  worst_symmetry[kind],
                  kKernelTolerance);
      log.at_most(name + " kernel inversion B(-m, -n) = B(m, n)",
                  worst_inversion[kind],
                  kKernelTolerance);
      log.at_most(name + " kernel rotation invariance", worst_rotation[kind], kKernelTolerance);
      log.at_most(name + " kernel homogeneity B(s m, s n) = s B",
                  worst_scaling[kind],
                  kKernelTolerance);
    }

    // One wave: B+(k, k) = k/2 (eta2 = 0.5 k a^2 cos 2 psi), B-(k, k) = 0 (no set-down).
    double worst_stokes = 0.0;
    double worst_setdown = 0.0;
    for (int wave = 0; wave < 50; ++wave) {
      const double k = magnitude();
      const double theta = kPi * random.symmetric();
      const double kx = k * std::cos(theta);
      const double ky = k * std::sin(theta);
      worst_stokes =
          support::worst_of(worst_stokes,
                            std::abs(plugin_sum_kernel(kx, ky, kx, ky) - 0.5 * k) / (2.0 * k));
      worst_setdown =
          support::worst_of(worst_setdown,
                            std::abs(plugin_difference_kernel(kx, ky, kx, ky)) / (2.0 * k));
    }
    log.at_most("one wave: B+(k, k) = k/2 (Stokes 0.5 k a^2 cos 2 psi)",
                worst_stokes,
                kKernelTolerance);
    log.at_most("one wave: B-(k, k) = 0 (no deep-water set-down)", worst_setdown, kKernelTolerance);

    // Collinear pairs (Longuet-Higgins 1963): same direction B+ = (k_m + k_n)/4,
    // B- = -|k_m - k_n|/4; opposite directions (derived) B+ = -|k_m - k_n|/4, B- = (k_m + k_n)/4.
    double worst_collinear_sum = 0.0;
    double worst_collinear_difference = 0.0;
    double worst_opposite_sum = 0.0;
    double worst_opposite_difference = 0.0;
    double worst_standing = 0.0;
    for (int pair = 0; pair < 200; ++pair) {
      const double km = magnitude();
      const double ratio = 0.05 * std::pow(400.0, uniform());
      const double kn = ratio * km;
      const double theta = kPi * random.symmetric();
      const double ux = std::cos(theta);
      const double uy = std::sin(theta);
      const double scale = km + kn;
      worst_collinear_sum = support::worst_of(
          worst_collinear_sum,
          std::abs(plugin_sum_kernel(km * ux, km * uy, kn * ux, kn * uy) - 0.25 * (km + kn)) /
              scale);
      worst_collinear_difference =
          support::worst_of(worst_collinear_difference,
                            std::abs(plugin_difference_kernel(km * ux, km * uy, kn * ux, kn * uy) +
                                     0.25 * std::abs(km - kn)) /
                                scale);
      worst_opposite_sum =
          support::worst_of(worst_opposite_sum,
                            std::abs(plugin_sum_kernel(km * ux, km * uy, -kn * ux, -kn * uy) +
                                     0.25 * std::abs(km - kn)) /
                                scale);
      worst_opposite_difference = support::worst_of(
          worst_opposite_difference,
          std::abs(plugin_difference_kernel(km * ux, km * uy, -kn * ux, -kn * uy) -
                   0.25 * (km + kn)) /
              scale);
      worst_standing = support::worst_of(
          worst_standing,
          std::abs(plugin_sum_kernel(km * ux, km * uy, -km * ux, -km * uy)) / (2.0 * km));
    }
    log.at_most("collinear B+ = (k_m + k_n)/4 (Longuet-Higgins)",
                worst_collinear_sum,
                kKernelTolerance);
    log.at_most("collinear B- = -|k_m - k_n|/4 (Longuet-Higgins)",
                worst_collinear_difference,
                kKernelTolerance);
    log.at_most("antiparallel B+ = -|k_m - k_n|/4", worst_opposite_sum, kKernelTolerance);
    log.at_most("antiparallel B- = (k_m + k_n)/4", worst_opposite_difference, kKernelTolerance);
    log.at_most("opposing equal waves B+(k, -k) = 0", worst_standing, kKernelTolerance);

    // A zero wavevector gives 0 (bound_kernels.hpp).
    log.is_true("B+-(0, k) = B+-(k, 0) = 0",
                plugin_sum_kernel(0.0, 0.0, 0.1, 0.2) == 0.0 &&
                    plugin_sum_kernel(0.1, 0.2, 0.0, 0.0) == 0.0 &&
                    plugin_difference_kernel(0.0, 0.0, 0.1, 0.2) == 0.0 &&
                    plugin_difference_kernel(0.1, 0.2, 0.0, 0.0) == 0.0);

    // Near-equal wavevectors k and k + delta: B- = -delta_par^2 / (4 |delta|) + O(delta^2 / k)
    // (continuous, with a direction-dependent slope), B+ = k/2 + delta_par/4 + O(delta^2 / k).
    double worst_near_difference = 0.0;
    double worst_near_sum = 0.0;
    for (const double relative : {1e-3, 1e-5, 1e-7}) {
      for (int direction = 0; direction < 8; ++direction) {
        const double k = 0.37;
        const double theta = 0.4;
        const double kx = k * std::cos(theta);
        const double ky = k * std::sin(theta);
        const double angle = theta + kTwoPi * direction / 8.0 + 0.1;
        const double delta = relative * k;
        const double dx = delta * std::cos(angle);
        const double dy = delta * std::sin(angle);
        const double parallel = delta * std::cos(angle - theta);
        const double allowance = 2.0 * delta * delta / k + kKernelTolerance * 2.0 * k;
        worst_near_difference =
            support::worst_of(worst_near_difference,
                              std::abs(plugin_difference_kernel(kx, ky, kx + dx, ky + dy) +
                                       parallel * parallel / (4.0 * delta)) /
                                  allowance);
        worst_near_sum = support::worst_of(
            worst_near_sum,
            std::abs(plugin_sum_kernel(kx, ky, kx + dx, ky + dy) - (0.5 * k + 0.25 * parallel)) /
                allowance);
      }
    }
    log.at_most("near-equal B- continuity (error / (2 delta^2/k + tol))",
                worst_near_difference,
                1.0);
    log.at_most("near-equal B+ continuity (error / (2 delta^2/k + tol))", worst_near_sum, 1.0);

    // Approaching collinearity (and antiparallel) by an angle theta: |B(theta) - B(0)| <=
    // theta^2 (k_m + k_n), magnitude ratio 1.7.
    double worst_collinearity = 0.0;
    for (const double angle : {1e-2, 1e-4, 1e-6}) {
      for (const double base : {0.0, kPi}) {
        const double km = 0.21;
        const double kn = 1.7 * km;
        const double theta = 0.9;
        const double kmx = km * std::cos(theta);
        const double kmy = km * std::sin(theta);
        const double exact_x = kn * std::cos(theta + base);
        const double exact_y = kn * std::sin(theta + base);
        const double tilted_x = kn * std::cos(theta + base + angle);
        const double tilted_y = kn * std::sin(theta + base + angle);
        const double allowance = angle * angle * (km + kn) + kKernelTolerance * (km + kn);
        for (int kind = 0; kind < 2; ++kind) {
          const Kernel kernel = plugin[kind].second;
          worst_collinearity = support::worst_of(
              worst_collinearity,
              std::abs(kernel(kmx, kmy, tilted_x, tilted_y) - kernel(kmx, kmy, exact_x, exact_y)) /
                  allowance);
        }
      }
    }
    log.at_most("continuity toward collinear pairs (error / (theta^2 (k_m+k_n) + tol))",
                worst_collinearity,
                1.0);
    return log.finish();
  }

  // bound_elevation_exact against the test's own ordered-pair double sum, and its error paths.
  int exact_oracle() {
    CheckLog log("bound_waves.exact_oracle");
    support::SplitMix64 random(77ULL);
    auto uniform = [&random]() { return 0.5 * (random.symmetric() + 1.0); };
    std::vector<std::array<double, 2>> wavevectors;
    std::vector<Complex> amplitudes;
    for (int mode = 0; mode < 40; ++mode) {
      const double k = 0.02 + 0.48 * uniform();
      const double theta = kPi * random.symmetric();
      wavevectors.push_back({k * std::cos(theta), k * std::sin(theta)});
      amplitudes.push_back(std::polar(0.05 + 0.3 * uniform(), kPi * random.symmetric()));
    }

    double worst = 0.0;
    double pair_l1 = 0.0;
    for (std::size_t m = 0; m < wavevectors.size(); ++m) {
      for (std::size_t n = 0; n < wavevectors.size(); ++n) {
        const double kmx = wavevectors[m][0];
        const double kmy = wavevectors[m][1];
        const double knx = wavevectors[n][0];
        const double kny = wavevectors[n][1];
        pair_l1 += std::abs(amplitudes[m]) * std::abs(amplitudes[n]) *
                   (std::abs(bound::derived_sum_kernel(kmx, kmy, knx, kny)) +
                    std::abs(bound::derived_difference_kernel(kmx, kmy, knx, kny)));
      }
    }
    for (const double t_s : {0.0, 17.3, 1.0e6}) {
      std::vector<Complex> evolved;
      for (std::size_t m = 0; m < wavevectors.size(); ++m) {
        const double frequency =
            support::intrinsic_frequency_rad_s(wavevectors[m][0], wavevectors[m][1]);
        evolved.push_back(amplitudes[m] * support::rotation(frequency, t_s));
      }
      for (int point = 0; point < 12; ++point) {
        const double x_m = 500.0 * random.symmetric();
        const double y_m = 500.0 * random.symmetric();
        double expected = 0.0;
        for (std::size_t m = 0; m < wavevectors.size(); ++m) {
          for (std::size_t n = 0; n < wavevectors.size(); ++n) {
            const double kmx = wavevectors[m][0];
            const double kmy = wavevectors[m][1];
            const double knx = wavevectors[n][0];
            const double kny = wavevectors[n][1];
            const Complex sum_phase = std::polar(1.0, (kmx + knx) * x_m + (kmy + kny) * y_m);
            const Complex difference_phase = std::polar(1.0, (kmx - knx) * x_m + (kmy - kny) * y_m);
            expected +=
                (evolved[m] * evolved[n] * bound::derived_sum_kernel(kmx, kmy, knx, kny) *
                     sum_phase +
                 evolved[m] * std::conj(evolved[n]) *
                     bound::derived_difference_kernel(kmx, kmy, knx, kny) * difference_phase)
                    .real();
          }
        }
        double value = 0.0;
        if (!support::quiet_status_ok(
                log,
                "bound_elevation_exact",
                os::bound_elevation_exact(wavevectors, amplitudes, x_m, y_m, t_s, value))) {
          return log.finish();
        }
        worst = support::worst_of(worst, std::abs(value - expected));
      }
    }
    log.at_most(
        "bound_elevation_exact vs ordered-pair sum (of the pair L1 " + format(pair_l1) + " m)",
        worst / pair_l1,
        kOracleAgreement);

    double unused = 0.0;
    std::vector<Complex> short_amplitudes(amplitudes.begin(), amplitudes.end() - 1);
    log.status_code("mismatched sizes",
                    os::bound_elevation_exact(wavevectors, short_amplitudes, 0.0, 0.0, 0.0, unused),
                    curf::StatusCode::invalid_argument);
    log.status_code("nonfinite x",
                    os::bound_elevation_exact(wavevectors,
                                              amplitudes,
                                              std::numeric_limits<double>::quiet_NaN(),
                                              0.0,
                                              0.0,
                                              unused),
                    curf::StatusCode::invalid_argument);
    log.status_code("nonfinite t",
                    os::bound_elevation_exact(wavevectors,
                                              amplitudes,
                                              0.0,
                                              0.0,
                                              std::numeric_limits<double>::infinity(),
                                              unused),
                    curf::StatusCode::invalid_argument);

    // choppy_mean_drop_m: sum over the tile's bins of |k| 2 |h0|^2, k = 0 and the Nyquist row and
    // column excluded (bound_exact.hpp), against the test's sum on a hand-filled 32-point tile.
    constexpr int kTileN = 32;
    const os::TileBand tile{150.0, kTileN, 0.0, kPi * kTileN / 150.0};
    Spectrum h0(static_cast<std::size_t>(kTileN) * kTileN);
    double expected_drop = 0.0;
    for (int j = -kTileN / 2; j < kTileN / 2; ++j) {
      for (int i = -kTileN / 2; i < kTileN / 2; ++i) {
        const Complex value =
            std::polar(0.01 + 0.02 * (0.5 * (random.symmetric() + 1.0)), kPi * random.symmetric());
        h0[support::bin_offset(i, j, kTileN)] = value;
        if (i != -kTileN / 2 && j != -kTileN / 2 && (i != 0 || j != 0)) {
          expected_drop += kTwoPi / tile.size_m *
                           std::hypot(static_cast<double>(i), static_cast<double>(j)) * 2.0 *
                           std::norm(value);
        }
      }
    }
    log.near_rel("choppy_mean_drop_m vs sum of |k| 2 |h0|^2 (Nyquist and k = 0 excluded)",
                 os::choppy_mean_drop_m(tile, h0),
                 expected_drop,
                 1e-12);
    return log.finish();
  }

  // The test's Eulerian oracle on one wave: Stokes to second order for c in {0, 0.5, 1}, the
  // derived third- and fourth-order terms, and its slope against a finite difference.
  int single_wave_choppy_oracle() {
    CheckLog log("bound_waves.single_wave_choppy_oracle");
    const double bin_rad_m = kTwoPi / 200.0;
    const double kx = 5.0 * bin_rad_m;
    const double ky = 2.0 * bin_rad_m;
    const double k = std::hypot(kx, ky);
    const double zero_current[2] = {0.0, 0.0};
    const double carrier_phase = 0.3;
    const double cubic_peak = 2.0 / (3.0 * std::sqrt(3.0));  // max |sin^2 psi cos psi|

    for (const double steepness : {0.05, 0.1}) {
      const double a = steepness / k;
      const std::vector<FreeMode> modes{{5, 2, kx, ky, std::polar(a, carrier_phase), 0}};
      LinearSea sea;
      sea.set(modes, zero_current, 0.0);
      BoundSpectrum bound_spectrum;
      bound_spectrum.build(modes, zero_current, 0.0, bin_rad_m, 1e9);

      for (const double choppiness : {0.0, 0.5, 1.0}) {
        const double third_coefficient = 0.5 * choppiness * choppiness - 2.0 * choppiness;
        double worst_second = 0.0;
        double worst_third = 0.0;
        double worst_fourth = 0.0;
        double worst_slope = 0.0;
        for (int sample = 0; sample < 64; ++sample) {
          // Along k^ through one wavelength, offset 3.7 m across the crests.
          const double along = (sample / 64.0) * kTwoPi / k;
          const double x_m = along * kx / k - 3.7 * ky / k;
          const double y_m = along * ky / k + 3.7 * kx / k;
          const EulerianValues value =
              bound::eulerian_exact(sea, &sea, &bound_spectrum, choppiness, 0.0, 0.0, x_m, y_m);
          const double psi = kx * x_m + ky * y_m + carrier_phase;
          const double sine = std::sin(psi);
          const double cosine = std::cos(psi);
          const double stokes = a * cosine + 0.5 * k * a * a * std::cos(2.0 * psi);
          const double third = third_coefficient * k * k * a * a * a * sine * sine * cosine;
          const double fourth =
              std::pow(steepness, 4) / k *
              (choppiness * choppiness * choppiness *
                   (sine * sine * cosine * cosine - sine * sine * sine * sine / 3.0) -
               choppiness * choppiness *
                   (3.0 * sine * sine * cosine * cosine - sine * sine * sine * sine));
          const double second_allowance =
              std::abs(third_coefficient) * cubic_peak * k * k * a * a * a +
              k * k * k * a * a * a * a + 1e-12 * a;
          worst_second =
              support::worst_of(worst_second, std::abs(value.z - stokes) / second_allowance);
          worst_third = support::worst_of(
              worst_third,
              std::abs(value.z - stokes - third) / (k * k * k * a * a * a * a + 1e-12 * a));
          worst_fourth = support::worst_of(worst_fourth,
                                           std::abs(value.z - stokes - third - fourth) /
                                               (5.0 * std::pow(k, 4) * std::pow(a, 5) + 1e-12 * a));

          constexpr double kStep_m = 1e-3;
          const double forward = bound::eulerian_exact(sea,
                                                       &sea,
                                                       &bound_spectrum,
                                                       choppiness,
                                                       0.0,
                                                       0.0,
                                                       x_m + kStep_m,
                                                       y_m)
                                     .z;
          const double backward = bound::eulerian_exact(sea,
                                                        &sea,
                                                        &bound_spectrum,
                                                        choppiness,
                                                        0.0,
                                                        0.0,
                                                        x_m - kStep_m,
                                                        y_m)
                                      .z;
          worst_slope =
              support::worst_of(worst_slope,
                                std::abs((forward - backward) / (2.0 * kStep_m) - value.slope_x) /
                                    (1e-8 + 1e-6 * k * a));
        }
        const std::string label = "ka " + format(steepness) + ", c " + format(choppiness);
        log.at_most(label + ": |z - (a cos psi + 0.5 k a^2 cos 2psi)| / (third-order bound)",
                    worst_second,
                    1.0);
        log.at_most(label + ": |z - Stokes - eta3| / (k^3 a^4)", worst_third, 1.0);
        log.at_most(label + ": |z - Stokes - eta3 - eta4| / (5 k^4 a^5)", worst_fourth, 1.0);
        log.at_most(label + ": oracle slope vs finite difference (error / tol)", worst_slope, 1.0);
      }
    }
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"kernels_limits", kernels_limits},
      {"exact_oracle", exact_oracle},
      {"single_wave_choppy_oracle", single_wave_choppy_oracle},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::cerr << "usage: curf_ocean_surface_bound_waves_test <check>\n";
    return 2;
  }
  return found->second();
}
