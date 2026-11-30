// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// FP64 host references of the shared sea-surface physics of the wake's consumers. Every
// function here is an independent port of a wake study reference or a closed
// form; none is derived from C++ production output, and production code never includes this
// header:
//   - the Langmuir equation of state and the resonant Marangoni damping ratio:
//     examples/simulation/scenarios/maritime/wake-sar/study/film_common.py
//     (langmuir_modulus, damping_ratio with form "resonant", inextensible_ratio);
//   - Meissner-Wentz sea water: the port
//     examples/simulation/scenarios/maritime/ship-sea-sar/study/permittivity.py
//     (sea_water_permittivity, coefficients from its reference/meissner_wentz_coefficients.json);
//   - Maxwell Garnett and Bruggeman, |R(0)|^2, the first-order SPM coefficients and the bubble
//     factors: examples/simulation/scenarios/maritime/wake-sar/study/bubbles_study.py
//     (maxwell_garnett, bruggeman, normal_reflectivity, spm_g, bragg_factor, reflectivity_factor);
//   - the damped Kudryavtsev spectrum: film_common.DampedSpectrum on the
//     FP64 KHCC reference of tests/sea_clutter/sigma0_reference.hpp (itself the C++ port of
//     examples/simulation/scenarios/maritime/sea-clutter-sar/study/kudryavtsev.py), with the slope
//     moments and the breaking statistics of that reference evaluated on the damped spectrum;
//   - values printed by the wake study scripts, with their printed precision as the reading
//     error.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <vector>

#include "sigma0_reference.hpp"

namespace wake_shared_physics {

  namespace scr = sea_clutter_test::reference;
  using cplx = std::complex<double>;

  inline constexpr double kPi = scr::kPi;
  inline constexpr double kTwoPi = scr::kTwoPi;
  inline double square(double value) { return value * value; }
  inline double db(double ratio) { return 10.0 * std::log10(ratio); }

  // ---- Water and film (film_common.py) ----

  inline constexpr double kGravity = 9.80665;
  inline constexpr double kWaterDensity = 1025.0;
  inline constexpr double kWaterViscosity = 1.0e-6;
  inline constexpr double kDynamicViscosity = kWaterDensity * kWaterViscosity;
  inline constexpr double kSigmaOverRho = 7.4e-5;
  inline constexpr double kGasConstant = 8.314462618;
  inline constexpr double kTemperatureK = 288.15;
  inline constexpr double kGammaInf = 8.3027e-6;  // mol/m^2, 0.20 nm^2 per molecule
  inline constexpr double kCoverageCap = 0.99;
  inline constexpr double kModulusScale =
      kGasConstant * kTemperatureK * kGammaInf;  // R T Gamma_inf
  inline constexpr double kModulusCap = kModulusScale * kCoverageCap / (1.0 - kCoverageCap);
  inline constexpr double kBetaMax = 0.64;  // random close packing

  // E = R T Gamma_inf x / (1 - x), x = min(Gamma / Gamma_inf, 0.99) (langmuir_modulus).
  inline double film_modulus(double gamma_mol_m2) {
    const double x = std::min(gamma_mol_m2 / kGammaInf, kCoverageCap);
    return kModulusScale * x / (1.0 - x);
  }

  // Pi = -R T Gamma_inf ln(1 - x) (langmuir_pressure); E = Gamma dPi/dGamma.
  inline double film_pressure(double gamma_mol_m2) {
    const double x = std::min(gamma_mol_m2 / kGammaInf, kCoverageCap);
    return -kModulusScale * std::log1p(-x);
  }

  inline double omega(double k) { return std::sqrt(kGravity * k + kSigmaOverRho * k * k * k); }

  // X = |E| k^2 / sqrt(2 eta rho omega^3), Y = |E| k / (4 eta omega).
  inline double damping_x(double k, double modulus) {
    const double w = omega(k);
    return modulus * k * k / std::sqrt(2.0 * kDynamicViscosity * kWaterDensity * w * w * w);
  }
  inline double damping_y(double k, double modulus) {
    return modulus * k / (4.0 * kDynamicViscosity * omega(k));
  }

  // Ermakov et al. (2018) eq. 6: y = (1 - X + X Y) / (1 - 2 X + 2 X^2); 1 at E = 0.
  inline double damping_ratio(double k, double modulus) {
    if (modulus == 0.0) return 1.0;
    const double x = damping_x(k, modulus);
    const double y = damping_y(k, modulus);
    return (1.0 - x + x * y) / (1.0 - 2.0 * x + 2.0 * x * x);
  }

  // The inextensible limit sqrt(2 omega / nu) / (8 k) (E -> infinity).
  inline double inextensible_ratio(double k) {
    return std::sqrt(2.0 * omega(k) / kWaterViscosity) / (8.0 * k);
  }

  // The modulus of the Marangoni resonance X(k; E) = 1: E_res = sqrt(2 eta rho omega^3) / k^2.
  inline double resonance_modulus(double k) {
    const double w = omega(k);
    return std::sqrt(2.0 * kDynamicViscosity * kWaterDensity * w * w * w) / (k * k);
  }

  // ---- Meissner-Wentz sea water (permittivity.py, MW04 with the MW12 update) ----

  inline cplx sea_water_permittivity(double frequency_hz, double t = 15.0, double s = 35.0) {
    constexpr double a[11] = {5.723,
                              0.022379,
                              -0.00071237,
                              5.0478,
                              -0.070315,
                              0.00060059,
                              3.6143,
                              0.028841,
                              0.13652,
                              0.0014825,
                              0.00024166};
    constexpr double b[13] = {-0.00356417,
                              4.74868e-06,
                              1.15574e-05,
                              0.00239357,
                              -3.1353e-05,
                              2.52477e-07,
                              -0.00628908,
                              0.000176032,
                              -9.22144e-05,
                              -0.0199723,
                              0.000181176,
                              -0.00204265,
                              0.000157883};
    constexpr double b_prime[3] = {-3.33330e-3, 4.74868e-6, 0.0};
    constexpr double d[5] = {0.23232e-2, -0.79208e-4, 0.36764e-5, -0.35594e-6, 0.89795e-8};
    constexpr double conductivity_factor = 17.97510;
    const double eps_s0 = (3.70886e4 - 8.2168e1 * t) / (4.21854e2 + t);
    const double eps_10 = a[0] + a[1] * t + a[2] * t * t;
    const double nu_10 = (45.0 + t) / (a[3] + a[4] * t + a[5] * t * t);
    const double eps_inf0 = a[6] + a[7] * t;
    const double nu_20 = (45.0 + t) / (a[8] + a[9] * t + a[10] * t * t);
    const double eps_s =
        eps_s0 * std::exp(b_prime[0] * s + b_prime[1] * s * s + b_prime[2] * t * s);
    const double nu_1 =
        nu_10 *
        (1.0 + s * (d[0] + d[1] * t + d[2] * t * t + d[3] * t * t * t + d[4] * t * t * t * t));
    const double eps_1 = eps_10 * std::exp(b[6] * s + b[7] * s * s + b[8] * t * s);
    const double nu_2 = nu_20 * (1.0 + s * (b[9] + b[10] * t));
    const double eps_inf = eps_inf0 * (1.0 + s * (b[11] + b[12] * t));
    const double sigma_35 = 2.903602 + 8.607e-2 * t + 4.738817e-4 * t * t - 2.991e-6 * t * t * t +
                            4.3047e-9 * t * t * t * t;
    const double r15 =
        s * (37.5109 + 5.45216 * s + 1.4409e-2 * s * s) / (1004.75 + 182.283 * s + s * s);
    const double alpha0 = (6.9431 + 3.2841 * s - 9.9486e-2 * s * s) / (84.850 + 69.024 * s + s * s);
    const double alpha1 = 49.843 - 0.2276 * s + 0.198e-2 * s * s;
    const double sigma = sigma_35 * r15 * (1.0 + alpha0 * (t - 15.0) / (alpha1 + t));
    const double nu = frequency_hz / 1e9;
    const cplx j(0.0, 1.0);
    return (eps_s - eps_1) / (1.0 + j * (nu / nu_1)) + (eps_1 - eps_inf) / (1.0 + j * (nu / nu_2)) +
           eps_inf - j * (sigma * conductivity_factor / nu);
  }

  // ---- Mixing rules, reflectivity and the bubble factors ----

  // eps_h [1 + 2 f c] / [1 - f c], c = (eps_i - eps_h) / (eps_i + 2 eps_h).
  inline cplx maxwell_garnett(cplx host, cplx inclusion, double fraction) {
    const cplx contrast = (inclusion - host) / (inclusion + 2.0 * host);
    return host * (1.0 + 2.0 * fraction * contrast) / (1.0 - fraction * contrast);
  }

  // The first-order form eps_h [1 + 3 f c] (a transcription check).
  inline cplx maxwell_garnett_first_order(cplx host, cplx inclusion, double fraction) {
    const cplx contrast = (inclusion - host) / (inclusion + 2.0 * host);
    return host * (1.0 + 3.0 * fraction * contrast);
  }

  // Bruggeman's symmetric rule, the root with Re > 0 (report only).
  inline cplx bruggeman(cplx host, cplx inclusion, double fraction) {
    const cplx b = (2.0 - 3.0 * fraction) * host + (3.0 * fraction - 1.0) * inclusion;
    const cplx root = std::sqrt(b * b + 8.0 * host * inclusion);
    const cplx first = (b + root) / 4.0;
    return first.real() > 0.0 ? first : (b - root) / 4.0;
  }

  inline cplx bubbly_water(cplx water, double void_fraction) {
    return maxwell_garnett(water, 1.0, void_fraction);
  }
  inline cplx foam(cplx water, double foam_void_fraction) {
    return maxwell_garnett(1.0, water, 1.0 - foam_void_fraction);
  }

  // |(1 - sqrt(eps)) / (1 + sqrt(eps))|^2.
  inline double normal_reflectivity(cplx eps) {
    const cplx n = std::sqrt(eps);
    return std::norm((1.0 - n) / (1.0 + n));
  }

  // The first-order SPM coefficients (of the bubble Bragg factor).
  inline cplx spm_g(double theta, cplx eps, bool vertical) {
    const double s2 = square(std::sin(theta));
    const cplx root = std::sqrt(eps - s2);
    if (!vertical) return (eps - 1.0) / ((std::cos(theta) + root) * (std::cos(theta) + root));
    const cplx denominator = eps * std::cos(theta) + root;
    return (eps - 1.0) * (eps * (1.0 + s2) - s2) / (denominator * denominator);
  }

  // The bubble factors: the Bragg factor |G_p(theta_l; eps_eff)|^2 / |G_p(theta_l; eps_MW)|^2 and
  // the specular and breaking factor |R(0; eps_eff)|^2 / |R(0; eps_MW)|^2; exactly 1 at beta = 0.
  inline double bubble_bragg_factor(double theta, cplx water, double beta, bool vertical) {
    if (beta == 0.0) return 1.0;
    return std::norm(spm_g(theta, bubbly_water(water, beta), vertical)) /
           std::norm(spm_g(theta, water, vertical));
  }
  inline double bubble_reflectivity_factor(cplx water, double beta) {
    if (beta == 0.0) return 1.0;
    return normal_reflectivity(bubbly_water(water, beta)) / normal_reflectivity(water);
  }

  // Fresnel in the grazing form (permittivity.py fresnel).
  inline std::array<cplx, 2> fresnel(cplx eps, double grazing) {
    const double sin_psi = std::sin(grazing);
    const cplx root = std::sqrt(eps - square(std::cos(grazing)));
    return {(sin_psi - root) / (sin_psi + root), (eps * sin_psi - root) / (eps * sin_psi + root)};
  }

  // ---- The damped Kudryavtsev spectrum (film_common.DampedSpectrum on the KHCC reference) ----

  // beta_nu = (C_beta u*^2/c^2 - 4 nu k^2 y(k; E)/omega) exp(-dphi^2); E = 0 is the reference
  // spectrum term for term.
  class DampedSpectrum {
   public:
    // The breaking source of short waves I_sw is the clean wind's: J from the clean-sea
    // reference spectrum of the same U10 (shared, built once per wind).
    DampedSpectrum(double wind_speed_mps, double modulus_n_m)
        : wind_(scr::wind_from_speed(wind_speed_mps)), modulus_(modulus_n_m) {
      if (wind_.speed_mps > 0.0) {
        clean_ = scr::shared_spectrum(wind_speed_mps);
        find_breakpoints();
      }
    }

    const scr::Wind& wind() const { return wind_; }
    double modulus() const { return modulus_; }
    const std::vector<double>& breakpoints() const { return breakpoints_; }
    const std::vector<double>& growth_roots() const { return roots_; }

    double growth_parameter(double k) const {
      return scr::kGrowthCoefficient * scr::kAirWaterDensity *
             (std::log(kPi / (k * wind_.roughness_m)) / scr::kVonKarman -
              scr::phase_speed(k) / wind_.friction_mps);
    }

    // The reference's effective growth with D(k; E) on the viscous term; at E = 0 the same
    // operations in the same order.
    double effective_growth(double k, double phi) const {
      const double ratio = wind_.friction_mps / scr::phase_speed(k);
      const double viscous = 4.0 * scr::kWaterViscosity * k * k / scr::angular_frequency(k);
      const double damped = modulus_ == 0.0 ? viscous : viscous * damping_ratio(k, modulus_);
      return (growth_parameter(k) * ratio * ratio - damped) *
             std::exp(-square(scr::wrap_angle(phi)));
    }

    double alpha(double k) const {
      return std::exp(std::log(scr::kSaturationLevel) -
                      scr::inverse_n(k) * std::log(scr::kMeanGrowthParameter));
    }

    // I_sw(k, phi) = N exp(-dphi^2) c_b omega^-1 J_0(k_m): the clean wind's source.
    double breaking_source(double k, double phi) const {
      return clean_ ? clean_->breaking_source(k, phi) : 0.0;
    }

    // B_r: the root of eq. (13) with the breaking source only.
    double regular(double k, double phi) const {
      if (!(wind_.speed_mps > 0.0) || !(k > 0.0)) return 0.0;
      const double a = alpha(k);
      return a * scr::solve_balance(effective_growth(k, phi),
                                    breaking_source(k, phi) / a,
                                    1.0 / scr::inverse_n(k));
    }

    // I_pc(k) = beta_nu+(k_g) B_r(k_g) phi(k / k_gamma), k_g = k_gamma^2 / k.
    double parasitic_source(double k, double phi) const {
      const double filter = scr::capillary_filter(k / scr::k_gamma());
      if (!(filter > 0.0)) return 0.0;
      const double generating = scr::k_gamma() * scr::k_gamma() / k;
      const double beta = std::max(effective_growth(generating, phi), 0.0);
      if (!(beta > 0.0)) return 0.0;
      return beta * regular(generating, phi) * filter;
    }

    // B_K: the root of eq. (13) with both sources.
    double saturation(double k, double phi) const {
      if (!(wind_.speed_mps > 0.0) || !(k > 0.0)) return 0.0;
      const double a = alpha(k);
      return a * scr::solve_balance(effective_growth(k, phi),
                                    (breaking_source(k, phi) + parasitic_source(k, phi)) / a,
                                    1.0 / scr::inverse_n(k));
    }

    // The direction average (1/2pi) int B dphi on n midpoint nodes.
    double omnidirectional(double k, int nodes = scr::kAngleNodes) const {
      double sum = 0.0;
      for (const double phi : scr::angle_nodes(nodes)) sum += saturation(k, phi);
      return sum / nodes;
    }

   private:
    // The damped growth roots and their parasitic images, plus the clean spectrum's breakpoints
    // (its roots and the onsets and ends of the clean source).
    void find_breakpoints() {
      const int samples = 8001;
      double previous_k = 1e-3;
      double previous = effective_growth(previous_k, 0.0);
      for (int index = 1; index < samples; ++index) {
        const double k = std::pow(10.0, -3.0 + 8.0 * index / (samples - 1));
        const double value = effective_growth(k, 0.0);
        if ((value > 0.0) != (previous > 0.0)) {
          double low = previous_k;
          double high = k;
          for (int iteration = 0; iteration < 100; ++iteration) {
            const double middle = std::sqrt(low * high);
            if ((effective_growth(middle, 0.0) > 0.0) == (previous > 0.0)) {
              low = middle;
            } else {
              high = middle;
            }
          }
          roots_.push_back(std::sqrt(low * high));
        }
        previous_k = k;
        previous = value;
      }
      for (const double root : roots_) {
        breakpoints_.push_back(root);
        breakpoints_.push_back(scr::k_gamma() * scr::k_gamma() / root);
      }
      for (const double k : clean_->breakpoints()) breakpoints_.push_back(k);
      std::sort(breakpoints_.begin(), breakpoints_.end());
      breakpoints_.erase(std::unique(breakpoints_.begin(), breakpoints_.end()), breakpoints_.end());
    }

    scr::Wind wind_;
    double modulus_ = 0.0;
    std::shared_ptr<const scr::ShortWaveSpectrum> clean_;
    std::vector<double> breakpoints_;
    std::vector<double> roots_;
  };

  // The roughness ratio of scene_sbr (damping_study.roughness_ratio):
  // r(k; E) = int B_E(k, phi) dphi / int B_0(k, phi) dphi, 1 where the clean integral is 0.
  inline double roughness_ratio(const DampedSpectrum& clean,
                                const DampedSpectrum& damped,
                                double k,
                                int nodes = scr::kAngleNodes) {
    if (damped.modulus() == 0.0) return 1.0;
    const double sum = clean.omnidirectional(k, nodes);
    return sum > 0.0 ? damped.omnidirectional(k, nodes) / sum : 1.0;
  }

  inline double roughness_ratio(double wind_speed_mps,
                                double k,
                                double modulus,
                                int nodes = scr::kAngleNodes) {
    const double clean = DampedSpectrum(wind_speed_mps, 0.0).omnidirectional(k, nodes);
    if (modulus == 0.0) return 1.0;
    return clean > 0.0 ? DampedSpectrum(wind_speed_mps, modulus).omnidirectional(k, nodes) / clean
                       : 1.0;
  }

  // The slope variances of B_K over [k_low, k_high) on the damped spectrum (the KHCC reference's
  // slope_moments, its panels split at the damped breakpoints).
  inline scr::SlopeMoments slope_moments(const DampedSpectrum& spectrum,
                                         double k_low,
                                         double k_high) {
    scr::SlopeMoments moments;
    if (!(k_high > k_low) || !(spectrum.wind().speed_mps > 0.0)) return moments;
    const std::vector<double> angles = scr::angle_nodes(scr::kAngleNodes);
    const double angle_weight = kTwoPi / scr::kAngleNodes;
    std::vector<double> splits;
    for (const double k : spectrum.breakpoints()) splits.push_back(std::log(k));
    const auto along = [&](double u, bool up) {
      const double k = std::exp(u);
      double sum = 0.0;
      for (const double phi : angles) {
        const double c = std::cos(phi);
        const double s = std::sin(phi);
        sum += spectrum.saturation(k, phi) * (up ? c * c : s * s);
      }
      return sum * angle_weight;
    };
    moments.up = scr::integrate_split([&](double u) { return along(u, true); },
                                      std::log(k_low),
                                      std::log(k_high),
                                      splits,
                                      scr::kLogPanelWidth);
    moments.cross = scr::integrate_split([&](double u) { return along(u, false); },
                                         std::log(k_low),
                                         std::log(k_high),
                                         splits,
                                         scr::kLogPanelWidth);
    moments.total = moments.up + moments.cross;
    return moments;
  }

  // q_T and <cos> of the breaking-crest length over [k_upper / 100, k_upper] on the damped
  // spectrum.
  inline scr::BreakingStatistics breaking_statistics(const DampedSpectrum& spectrum,
                                                     double k_upper) {
    scr::BreakingStatistics statistics;
    if (!(spectrum.wind().speed_mps > 0.0)) return statistics;
    const std::vector<double> angles = scr::angle_nodes(scr::kAngleNodes);
    const double angle_weight = kTwoPi / scr::kAngleNodes;
    std::vector<double> splits;
    for (const double k : spectrum.breakpoints()) splits.push_back(std::log(k));
    const auto lengths = [&](double u, bool weighted) {
      const double k = std::exp(u);
      const double a = spectrum.alpha(k);
      const double power = 1.0 / scr::inverse_n(k) + 1.0;
      double sum = 0.0;
      for (const double phi : angles) {
        const double value = 0.5 * std::pow(spectrum.saturation(k, phi) / a, power);
        sum += weighted ? value * std::cos(phi) : value;
      }
      return sum * angle_weight;
    };
    const double low = std::log(scr::kBreakingLowerRatio * k_upper);
    const double high = std::log(k_upper);
    const double total = scr::integrate_split([&](double u) { return lengths(u, false); },
                                              low,
                                              high,
                                              splits,
                                              scr::kLogPanelWidth);
    const double first = scr::integrate_split([&](double u) { return lengths(u, true); },
                                              low,
                                              high,
                                              splits,
                                              scr::kLogPanelWidth);
    statistics.fraction = scr::kBreakingCq * total;
    statistics.mean_cos = total > 0.0 ? first / total : 0.0;
    return statistics;
  }

  // The radar wavenumbers of the X and C bands and the Bragg wavenumber.
  inline constexpr double kXBandHz = 9.65e9;
  inline constexpr double kCBandHz = 5.405e9;
  inline double radar_wavenumber(double frequency_hz) {
    return scr::radar_wavenumber(frequency_hz);
  }
  inline double bragg_wavenumber(double frequency_hz, double incidence_rad) {
    return 2.0 * radar_wavenumber(frequency_hz) * std::sin(incidence_rad);
  }

  // The two-point closed-form Bragg damping of one Bragg direction:
  // rho = [P_E(theta + s_E) + P_E(theta - s_E)] / [P_0(theta + s_0) + P_0(theta - s_0)], with
  // P_E(t) = |G_p(t)|^2 B_E(2 k_r sin t, phi_d) / sin^4 t for sin t >= 1/8 and cos t > 0 (else 0:
  // back-facing facets scatter nothing, as in the clean table), |G_p|^2 the
  // tables' eps = 81 coefficients (KHCC eqs. 3-4), s the in-plane tilt slope deviation of each
  // state; 0 when the clean sum is 0; exactly 1 at E = 0.
  inline double bragg_point(const DampedSpectrum& spectrum,
                            double k_radar,
                            double t,
                            double phi_d,
                            bool vertical) {
    const double sine = std::sin(t);
    // A back-facing facet (cos t <= 0) scatters nothing, as the clean table's add_facet.
    if (!(sine >= scr::bragg_cutoff_sine()) || !(std::cos(t) > 0.0)) return 0.0;
    const double coefficient = vertical ? scr::vv_coefficient(t) : scr::hh_coefficient(t);
    return coefficient * spectrum.saturation(2.0 * k_radar * sine, phi_d) / square(square(sine));
  }

  inline double bragg_damping(const DampedSpectrum& clean,
                              const DampedSpectrum& damped,
                              double k_radar,
                              double theta,
                              double phi_d,
                              bool vertical,
                              double clean_slope,
                              double damped_slope) {
    if (damped.modulus() == 0.0) return 1.0;
    const double denominator = bragg_point(clean, k_radar, theta + clean_slope, phi_d, vertical) +
                               bragg_point(clean, k_radar, theta - clean_slope, phi_d, vertical);
    if (!(denominator > 0.0)) return 0.0;
    return (bragg_point(damped, k_radar, theta + damped_slope, phi_d, vertical) +
            bragg_point(damped, k_radar, theta - damped_slope, phi_d, vertical)) /
           denominator;
  }

  // ---- Values printed by the wake study scripts, with half of the last printed digit as the
  // reading error ----

  struct StoredValue {
    double value;
    double half_unit;  // half of the last printed digit
  };

  // R T Gamma_inf = 19.8917 mN/m (the study's equation-of-state check).
  inline constexpr StoredValue kStoredModulusScale{19.8917e-3, 0.00005e-3};

  // Damping at the Bragg wavenumbers (theta = 0, the resonant form): the FP64 values
  // damping_study.py writes for the Bragg table, computed at k_B = 2 k_r sin(theta_i) exactly. The
  // peak and its E are the maximum over a 2001-node log grid of E in [1e-8, E_cap] (Delta ln E =
  // 0.0096): the grid peak is within 1e-4 of the true peak (curvature 1/2 in ln E at X = 1: 1.2e-5
  // at half a step) and its E within one step, 1 %; y_inext and y(E_cap) are closed forms at the
  // same k.
  struct DampingPeakRow {
    const char* name;
    double k_bragg;
    double peak;
    double modulus_at_peak;
    double inextensible;
    double at_cap;
  };
  inline constexpr double kStoredPeakRelative = 1e-4;
  inline constexpr double kStoredPeakModulusRelative = 1e-2;
  inline constexpr double kStoredClosedFormRelative = 1e-12;
  inline const std::array<DampingPeakRow, 8> kStoredDampingPeaks{{
      {"X 20 deg",
       138.34649445568655,
       16.0584992565414,
       0.018115690620141196,
       8.020954483117348,
       8.092862014232894},
      {"X 30 deg",
       202.24904461833725,
       12.499213511680473,
       0.012364277628969227,
       6.23874511621377,
       6.276432366587366},
      {"X 45 deg",
       286.02334187625377,
       10.171820310002074,
       0.009284406307689943,
       5.072282223561307,
       5.095085551891915},
      {"X 60 deg",
       350.30562106122494,
       9.13310953443388,
       0.008200515242596317,
       4.551276619723058,
       4.569148401733535},
      {"C 20 deg",
       77.48837331948042,
       24.233255375618665,
       0.03534725170018177,
       12.111249204419918,
       12.32626782288823},
      {"C 30 deg",
       113.28042343648839,
       18.4537870375614,
       0.022565212604856777,
       9.219855219485497,
       9.323656370655725},
      {"C 45 deg",
       160.2027111752489,
       14.541320481848715,
       0.015548927421817819,
       7.261450537140848,
       7.316956451450241},
      {"C 60 deg",
       196.2074488949141,
       12.741283164913673,
       0.01272360591130287,
       6.360010495342637,
       6.399567818162862},
  }};

  // r(k; E) at U10 7 m/s, k = 1, 10, 30, 100, 200 rad/m: this header's DampedSpectrum with the
  // clean wind's breaking source J (roughness_ratio, 256 midpoint directions), from a separate
  // FP64 host evaluation, six decimals.
  inline constexpr std::array<double, 5> kStoredRoughnessK{1.0, 10.0, 30.0, 100.0, 200.0};
  inline constexpr std::array<double, 4> kStoredRoughnessModulus{1e-3, 1e-2, 0.1, 1.0};
  inline constexpr std::array<std::array<double, 5>, 4> kStoredRoughness{{
      {1.000000, 0.999987, 0.999894, 0.997439, 0.980029},
      {0.999996, 0.999636, 0.995480, 0.755657, 0.125726},
      {0.999797, 0.957486, 0.041605, 0.277198, 0.300101},
      {0.976213, 0.025075, 0.233928, 0.494278, 0.362135},
  }};
  inline constexpr double kStoredRoughnessHalfUnit = 0.0000005;

  // eps_MW at 15 C, 35 psu, two decimals.
  inline constexpr std::array<double, 2> kStoredWaterX{53.87, -38.87};
  inline constexpr std::array<double, 2> kStoredWaterC{65.80, -35.82};
  inline constexpr double kStoredWaterHalfUnit = 0.005;
  // Maxwell Garnett, X band: beta, eps_eff (two decimals), |R(0)|^2 (three decimals).
  struct BubbleRow {
    double beta;
    double eps_real;
    double eps_imag;
    double reflectivity;
  };
  inline constexpr std::array<BubbleRow, 3> kStoredBubblesX{{
      {0.01, 53.09, -38.29, 0.624},
      {0.1, 46.38, -33.32, 0.603},
      {0.64, 15.52, -10.60, 0.410},
  }};
  inline constexpr double kStoredCleanReflectivityX = 0.626;
  inline constexpr double kStoredReflectivityHalfUnit = 0.0005;

  // E_lo (max over the Bragg and tilt band of |y - 1| = 1e-3, at k = 350
  // rad/m) and E_hi = E(x = 0.99).
  inline constexpr StoredValue kStoredElasticityLow{8.588e-6, 0.0005e-6};
  inline constexpr StoredValue kStoredElasticityHigh{1.9693, 0.00005};

  // E_res,C at 20 / 30 / 45 / 60 deg, two significant digits.
  inline constexpr std::array<double, 4> kStoredResonanceIncidenceDeg{20.0, 30.0, 45.0, 60.0};
  inline constexpr std::array<StoredValue, 4> kStoredResonanceC{
      {{0.036, 0.0005}, {0.023, 0.0005}, {0.016, 0.0005}, {0.013, 0.0005}}};

}  // namespace wake_shared_physics
