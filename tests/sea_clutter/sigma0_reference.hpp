// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// FP64 host reference of the sea-clutter sigma0 model
// (docs/explanation/simulation/physics/sea-clutter.md):
//   - the physics engine: the KHCC 2003 short-wave spectrum (Kudryavtsev, Hauser, Caudal and
//     Chapron 2003, JGR 108(C3) 8054) as the root of its energy balance, eq. (13), with the
//     breaking source of short waves of Kudryavtsev et al. (2005, eq. 5) beside the parasitic
//     capillaries, carrying the angular factor of eq. (20) like the effective growth rate; joined
//     to the plug-in's sea spectrum at 2 pi, two-scale Bragg toward and away in the full Valenzuela
//     local frame, the quasi-specular term of the bivariate Gaussian tilt distribution (KHCC eq.
//     8), breaking sigma_wb q (eqs. 55-60), and the relaxation coefficients of hydrodynamic
//     modulation;
//   - the breaking fraction q = K q_T: q_T of KHCC eqs. (56)-(57) and one level K per band and sea
//     state from the dual co-polarized decomposition of the empirical mean (Kudryavtsev et al.
//     2013; Hansen et al. 2016 eq. 8);
//   - the empirical mean: VV from CMOD5.N (C band) or XMOD2 (X band), HH = VV / PR with
//     Mouche (2005) at C band, and the calibration split by the dual co-polarized decomposition per
//     node (with its share condition and uniform fallback) against the physics mean over the full
//     tilt distribution, with its validity carry and its blend to the physics alone toward nadir,
//     both applied to the uniform ratio E/M;
//   - X band: breaking calibrated at C band only. X takes
//     the C-band level K_C and C's per-node breaking factor at the same wind and look, held at the
//     edge of C's HH box, with its own q_T and sigma_wb; one polarized factor calibrates X VV to
//     XMOD2 and keeps the Bragg ratio, so X HH is a prediction (the TS-X T_PR is a check only).
// Production code never includes this header; expected values come from it, the published curves
// and the GMFs.
//
// Angles: phi is a direction from the direction the wind blows toward. For a look, phi_h is the
// horizontal direction from the radar to the cell: 0 looks downwind, pi looks upwind.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <curf/core/constants.hpp>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numbers>
#include <utility>
#include <vector>

#include "published_references.hpp"

namespace sea_clutter_test::reference {

  inline constexpr double kPi = std::numbers::pi;
  inline constexpr double kTwoPi = 2.0 * std::numbers::pi;

  // ---- KHCC constants confirmed in the typeset scan ----
  inline constexpr double kVonKarman = 0.4;                    // eq. (19) text
  inline constexpr double kCharnock = 0.018;                   // a*, eq. (21)
  inline constexpr double kSmoothFlow = 0.1;                   // a_nu, eq. (21)
  inline constexpr double kGrowthCoefficient = 1.5;            // eq. (19)
  inline constexpr double kGravityExponent = 5.0;              // n_g, [26]
  inline constexpr double kSaturationLevel = 2.5e-3;           // a, [27]
  inline constexpr double kBreakingScaleK = 2.0 * kPi / 0.15;  // k_wb, [21], [24], [56]
  inline constexpr double kFilterLow = 1.5;                    // k_l hat, eq. (24)
  inline constexpr double kBreakingCq = 10.5;                  // c_q, [64]
  inline constexpr double kBreakerMss = 0.19;                  // s_wb^2, [64]
  inline constexpr double kBreakerSide = 0.005;                // eps_wb, [64]
  inline constexpr double kBreakerTilt = 0.05;                 // theta_wb bar, [66]
  inline constexpr double kBreakerRadarRatio = 0.1;            // b_r, [56]
  inline constexpr double kTiltDividing = 0.25;                // d: tilt band k < d k_r (K05)

  // ---- Not printed in KHCC: standard values (unconfirmed) ----
  inline constexpr double kAirWaterDensity = 1.225 / 1025.0;
  inline constexpr double kAirViscosity = 1.5e-5;        // m^2/s
  inline constexpr double kWaterViscosity = 1.0e-6;      // m^2/s
  inline constexpr double kSurfaceTension = 7.4e-5;      // gamma = sigma / rho_w, m^3/s^2
  inline constexpr double kSpecularReflectivity = 0.64;  // |R(0)|^2, Fresnel for eps = 81
  // f of eq. (25) is normalized at k = 2 k_gamma, where its integral has converged to 1e-5.
  inline constexpr double kTransitionNormalizationX = 2.0;
  // The breaking integrals run over k_wb/100 <= k <= k_wb (the part below is under 1%).
  inline constexpr double kBreakingLowerRatio = 0.01;

  // ---- Model choices ----
  // C_beta bar of eq. (26) is a wind-independent constant, set from KHCC Figs. 2-4 (the
  // 2013 revision of the model, Yurovskaya et al. eq. A14, also uses a constant).
  inline constexpr double kMeanGrowthParameter = 0.024;
  // The breaking fraction q is q_T of eqs. (56)-(57), unscaled. The scaled
  // q_S = kappa_q q_T, kappa_q the least-squares fit of q_T at k_wb = 2 pi/0.15 to KHCC [65]'s
  // q = 3% (10 m/s) and 18% (20 m/s), is only reported (khcc_published_report).
  inline constexpr std::array<std::array<double, 2>, 2> kPublishedBreakingFraction{
      {{10.0, 0.03}, {20.0, 0.18}}};
  // theta_wb bar is KHCC's 0.05 (kBreakerTilt above).

  // ---- The breaking source of short waves ----
  // Isotropic level I_bar(k) = c_b omega(k)^-1 int_{k_lo}^{k_m} int omega (1/2)(B/alpha)^(n+1)
  // dphi d ln k': c_b times the omega-weighted breaking-crest length of the waves longer than k_m
  // (Kudryavtsev et al. 2005 eq. 5 and KHCC eq. 57; Hansen et al. 2016 eq. 14), c_b of Yurovskaya
  // et al. (2013) eq. (A4). It enters the balance as I_sw(k, phi) = N exp(-dphi^2) I_bar(k), the
  // angular factor of eq. (20) normalized to an angular mean of 1.
  inline constexpr double kBreakingSourceLevel = 4.5e-3;  // c_b
  inline constexpr double kBreakingSourceRatio = 0.1;     // k_m = min(k/10, k_wb)
  // N = 2 pi / int_{-pi}^{pi} exp(-phi^2) dphi = 2 sqrt(pi)/erf(pi).
  inline double source_shape_normalization() { return 2.0 * std::sqrt(kPi) / std::erf(kPi); }
  // k_lo = k_wb/100 (kBreakingLowerRatio), the breaking integral's lower end. The source table:
  // a uniform ln k grid with 400 steps per decade, so k/10 of a node is a node.
  inline constexpr int kSourceStepsPerDecade = 400;
  inline constexpr int kSourceAngles = 256;

  inline double square(double value) { return value * value; }
  inline double k_gamma() { return std::sqrt(curf::kStandardGravity / kSurfaceTension); }
  inline double radar_wavenumber(double frequency_hz) {
    return kTwoPi * frequency_hz / curf::kSpeedOfLight;
  }
  inline double wrap_angle(double angle) { return std::remainder(angle, kTwoPi); }
  inline double to_db(double value) { return 10.0 * std::log10(value); }

  // ---- Quadrature ----

  struct Rule {
    std::vector<double> nodes;  // on [-1, 1]
    std::vector<double> weights;
  };

  inline Rule gauss_legendre(int count) {
    Rule rule;
    rule.nodes.resize(count);
    rule.weights.resize(count);
    const auto legendre = [count](double x) {
      double previous = 1.0;
      double current = x;
      for (int order = 2; order <= count; ++order) {
        const double next = ((2.0 * order - 1.0) * x * current - (order - 1.0) * previous) / order;
        previous = current;
        current = next;
      }
      const double derivative = count * (x * current - previous) / (x * x - 1.0);
      return std::pair<double, double>{current, derivative};
    };
    for (int index = 0; index < count; ++index) {
      double x = std::cos(kPi * (index + 0.75) / (count + 0.5));
      for (int iteration = 0; iteration < 100; ++iteration) {
        const auto [value, derivative] = legendre(x);
        const double step = value / derivative;
        x -= step;
        if (std::abs(step) < 1e-16) break;
      }
      const double derivative = legendre(x).second;
      rule.nodes[index] = x;
      rule.weights[index] = 2.0 / ((1.0 - x * x) * derivative * derivative);
    }
    return rule;
  }

  inline const Rule& rule8() {
    static const Rule rule = gauss_legendre(8);
    return rule;
  }

  // Integral of f over [low, high] with `panels` equal Gauss-Legendre-8 panels.
  template <typename Function>
  double integrate(const Function& f, double low, double high, int panels) {
    if (!(high > low)) return 0.0;
    const Rule& rule = rule8();
    const double width = (high - low) / panels;
    double sum = 0.0;
    for (int panel = 0; panel < panels; ++panel) {
      const double center = low + (panel + 0.5) * width;
      for (std::size_t node = 0; node < rule.nodes.size(); ++node) {
        sum += rule.weights[node] * f(center + 0.5 * width * rule.nodes[node]);
      }
    }
    return 0.5 * width * sum;
  }

  // The same over [low, high] split at the given points, with panels no wider than max_width.
  template <typename Function>
  double integrate_split(const Function& f,
                         double low,
                         double high,
                         std::vector<double> splits,
                         double max_width) {
    if (!(high > low)) return 0.0;
    splits.push_back(low);
    splits.push_back(high);
    std::sort(splits.begin(), splits.end());
    double sum = 0.0;
    for (std::size_t index = 0; index + 1 < splits.size(); ++index) {
      const double a = std::max(splits[index], low);
      const double b = std::min(splits[index + 1], high);
      if (!(b > a)) continue;
      const int panels = std::max(1, static_cast<int>(std::ceil((b - a) / max_width)));
      sum += integrate(f, a, b, panels);
    }
    return sum;
  }

  // Midpoint nodes on [-pi, pi): spectrally accurate for smooth periodic integrands.
  inline std::vector<double> angle_nodes(int count) {
    std::vector<double> angles(count);
    for (int index = 0; index < count; ++index)
      angles[index] = -kPi + (index + 0.5) * kTwoPi / count;
    return angles;
  }

  // ---- Wind (KHCC eq. 21 and the log profile) ----

  struct Wind {
    double speed_mps = 0.0;     // U10
    double friction_mps = 0.0;  // u*
    double roughness_m = 0.0;   // z0
  };

  inline double roughness_length(double friction_mps) {
    return kCharnock * friction_mps * friction_mps / curf::kStandardGravity +
           kSmoothFlow * kAirViscosity / friction_mps;
  }

  // u* from U10 = (u*/kappa) ln(10/z0).
  inline Wind wind_from_speed(double speed_mps) {
    if (!(speed_mps > 0.0)) return {};
    double friction = 0.035 * speed_mps;
    for (int iteration = 0; iteration < 500; ++iteration) {
      const double next = kVonKarman * speed_mps / std::log(10.0 / roughness_length(friction));
      const bool converged = std::abs(next - friction) <= 1e-15 * speed_mps;
      friction = next;
      if (converged) break;
    }
    return {speed_mps, friction, roughness_length(friction)};
  }

  // ---- Short-wave spectrum B_K (KHCC eqs. 12-26) ----

  inline double angular_frequency(double k) {
    return std::sqrt(curf::kStandardGravity * k + kSurfaceTension * k * k * k);
  }
  inline double phase_speed(double k) { return angular_frequency(k) / k; }

  inline double erf_step(double x) { return 0.5 * (std::erf(2.0 * x) + 1.0); }  // eq. (24) U

  // phi(k hat) = U(k hat - k_l) - U(k hat - k_h), k_h = k_gamma / k_wb (eq. 24).
  inline double capillary_filter(double k_hat) {
    return erf_step(k_hat - kFilterLow) - erf_step(k_hat - k_gamma() / kBreakingScaleK);
  }

  // f(x) = int_0^x phi(1/x') dx' / int_0^2 phi(1/x') dx' (eqs. 23, 25), clamped to [0, 1].
  class TransitionFunction {
   public:
    TransitionFunction() : cumulative_(kPanels + 1, 0.0) {
      for (int panel = 0; panel < kPanels; ++panel) {
        cumulative_[panel + 1] = cumulative_[panel] + piece(panel * kWidth, (panel + 1) * kWidth);
      }
    }

    double operator()(double x) const {
      if (!(x > 0.0)) return 0.0;
      if (x >= kTransitionNormalizationX) return 1.0;
      const int panel = std::min(static_cast<int>(x / kWidth), kPanels - 1);
      const double value = (cumulative_[panel] + piece(panel * kWidth, x)) / cumulative_.back();
      return std::clamp(value, 0.0, 1.0);
    }

   private:
    static constexpr int kPanels = 20000;
    static constexpr double kWidth = kTransitionNormalizationX / kPanels;

    static double piece(double low, double high) {
      return integrate([](double x) { return capillary_filter(1.0 / x); }, low, high, 1);
    }

    std::vector<double> cumulative_;
  };

  inline const TransitionFunction& transition() {
    static const TransitionFunction function;
    return function;
  }

  // 1/n = (1 - 1/n_g) f(k/k_gamma) + 1/n_g (eq. 22).
  inline double inverse_n(double k) {
    return (1.0 - 1.0 / kGravityExponent) * transition()(k / k_gamma()) + 1.0 / kGravityExponent;
  }

  // x >= 0 with x^(n+1) = beta x + q (q >= 0): B/alpha at the balance of eq. (13) divided by
  // alpha, beta the effective growth rate and q the sources over alpha. For q = 0 the root is
  // beta^(1/n) (beta > 0) or 0. For q > 0 the positive root is unique: Newton in y = ln x on
  // (n + 1) y - ln(beta e^y + q), increasing in y, safeguarded by a bisection bracket.
  inline double solve_balance(double beta, double q, double n) {
    if (!(q > 0.0)) return beta > 0.0 ? std::pow(beta, 1.0 / n) : 0.0;
    double low = 0.0;
    double high = 0.0;
    if (beta >= 0.0) {
      low = std::log(q) / (n + 1.0);
      if (beta > 0.0) low = std::max(low, std::log(beta) / n);
      high = std::log(std::max(std::pow(2.0 * beta, 1.0 / n), std::pow(2.0 * q, 1.0 / (n + 1.0))));
    } else {
      low = std::log(std::min(std::pow(0.5 * q, 1.0 / (n + 1.0)), 0.5 * q / -beta));
      high = std::min(std::log(q) / (n + 1.0), std::log(q / -beta));
    }
    const auto residual = [&](double y) {
      const double argument = beta * std::exp(y) + q;
      return argument > 0.0 ? (n + 1.0) * y - std::log(argument)
                            : std::numeric_limits<double>::infinity();
    };
    double y = 0.5 * (low + high);
    for (int iteration = 0; iteration < 200; ++iteration) {
      const double value = residual(y);
      if (value > 0.0) {
        high = y;
      } else {
        low = y;
      }
      double next = 0.5 * (low + high);
      if (std::isfinite(value)) {
        const double argument = beta * std::exp(y) + q;
        const double newton = y - value / ((n + 1.0) - beta * std::exp(y) / argument);
        if (newton > low && newton < high) next = newton;
      }
      const bool converged =
          std::abs(next - y) <= 1e-15 * std::max(1.0, std::abs(y)) || high - low <= 1e-15;
      y = next;
      if (converged) break;
    }
    return std::exp(y);
  }

  // The KHCC short-wave spectrum B_K(k, phi), the root of the energy balance KHCC eq. (13),
  //   beta_nu B - B (B/alpha)^n + I_pc + I_sw = 0,
  // with the parasitic-capillary source I_pc (eqs. 14-16) and the breaking source of short waves
  // I_sw (Kudryavtsev et al. 2005 eq. 5). Without sources the root is eq. (17)'s alpha
  // beta_nu^(1/n); with I_pc alone at n = 1 it is eq. (17).
  class ShortWaveSpectrum {
   public:
    explicit ShortWaveSpectrum(const Wind& wind, double mean_growth = kMeanGrowthParameter)
        : wind_(wind) {
      if (wind_.speed_mps > 0.0) {
        mean_growth_ = mean_growth;
        find_breakpoints();
        build_source();
      }
    }

    const Wind& wind() const { return wind_; }
    double mean_growth() const { return mean_growth_; }
    // Wavenumbers where B_K may have a kink: the zeros of beta_nu along the wind, their parasitic
    // images and ten times them (where k_m reaches them), and the two ends of the breaking source's
    // k_m (10 k_lo and 10 k_wb).
    const std::vector<double>& breakpoints() const { return breakpoints_; }
    // The sign changes of beta_nu(k) along the wind, ascending.
    const std::vector<double>& growth_roots() const { return roots_; }

    // C_beta = 1.5 (rho_a/rho_w)(kappa^-1 ln(pi/(k z0)) - c/u*) (eq. 19).
    double growth_parameter(double k) const {
      return kGrowthCoefficient * kAirWaterDensity *
             (std::log(kPi / (k * wind_.roughness_m)) / kVonKarman -
              phase_speed(k) / wind_.friction_mps);
    }

    // beta_nu = (C_beta u*^2/c^2 - 4 nu k^2/omega) exp(-dphi^2) (eq. 20): the angular factor
    // multiplies the whole effective growth rate, as printed.
    double effective_growth(double k, double phi) const {
      const double ratio = wind_.friction_mps / phase_speed(k);
      return (growth_parameter(k) * ratio * ratio -
              4.0 * kWaterViscosity * k * k / angular_frequency(k)) *
             std::exp(-square(wrap_angle(phi)));
    }

    // ln alpha = ln a - (1/n) ln C_beta bar (eq. 26).
    double alpha(double k) const {
      return std::exp(std::log(kSaturationLevel) - inverse_n(k) * std::log(mean_growth_));
    }

    // The cumulative source integral J(K) = int_{k_lo}^{K} omega int (1/2)(B/alpha)^(n+1) dphi
    // d ln k' (0 below k_lo, constant above k_wb). Catmull-Rom on the uniform ln k table.
    double source_integral(double k) const {
      if (cumulative_.empty() || !(k > 0.0)) return 0.0;
      const double u = (std::log(k) - grid_start_) / grid_step_;
      if (!(u > 0.0)) return 0.0;
      const int last = static_cast<int>(cumulative_.size()) - 1;
      if (u >= last) return cumulative_.back();
      const int i = static_cast<int>(u);
      const double t = u - i;
      const auto at = [&](int j) { return cumulative_[std::clamp(j, 0, last)]; };
      const double p0 = at(i - 1), p1 = at(i), p2 = at(i + 1), p3 = at(i + 2);
      return p1 + 0.5 * t *
                      (p2 - p0 +
                       t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)));
    }
    // The integrand of J at k: omega int (1/2)(B/alpha)^(n+1) dphi, kSourceAngles midpoints.
    double source_integrand(double k) const {
      const double a = alpha(k);
      const double power = 1.0 / inverse_n(k) + 1.0;
      double sum = 0.0;
      for (int index = 0; index < kSourceAngles; ++index) {
        const double phi = -kPi + (index + 0.5) * kTwoPi / kSourceAngles;
        sum += 0.5 * std::pow(regular(k, phi) / a, power);
      }
      return angular_frequency(k) * sum * kTwoPi / kSourceAngles;
    }
    // The upper end of the source integral, k_m = min(k/10, k_wb).
    static double source_limit(double k) {
      return std::min(kBreakingSourceRatio * k, kBreakingScaleK);
    }
    // I_bar(k) = c_b omega(k)^-1 J(k_m): the angular mean of the source.
    double breaking_source(double k) const {
      if (!(wind_.speed_mps > 0.0) || !(k > 0.0)) return 0.0;
      return kBreakingSourceLevel / angular_frequency(k) * source_integral(source_limit(k));
    }
    // I_sw(k, phi) = N exp(-dphi^2) I_bar(k).
    double breaking_source(double k, double phi) const {
      return source_shape_normalization() * std::exp(-square(wrap_angle(phi))) * breaking_source(k);
    }

    // B_r: the root of eq. (13) with the breaking source only (the regular waves that generate
    // parasitic capillaries and break).
    double regular(double k, double phi) const {
      if (!(wind_.speed_mps > 0.0) || !(k > 0.0)) return 0.0;
      const double a = alpha(k);
      return a * solve_balance(effective_growth(k, phi),
                               breaking_source(k, phi) / a,
                               1.0 / inverse_n(k));
    }

    // I_pc(k) = beta_nu+(k_g) B_r(k_g) phi(k/k_gamma), k_g = k_gamma^2/k (eqs. 14-16).
    double parasitic_source(double k, double phi) const {
      const double filter = capillary_filter(k / k_gamma());
      if (!(filter > 0.0)) return 0.0;
      const double generating = k_gamma() * k_gamma() / k;
      const double beta = std::max(effective_growth(generating, phi), 0.0);
      if (!(beta > 0.0)) return 0.0;
      return beta * regular(generating, phi) * filter;
    }

    // B_K: the root of eq. (13) with both sources.
    double saturation(double k, double phi) const {
      if (!(wind_.speed_mps > 0.0) || !(k > 0.0)) return 0.0;
      const double a = alpha(k);
      return a * solve_balance(effective_growth(k, phi),
                               (breaking_source(k, phi) + parasitic_source(k, phi)) / a,
                               1.0 / inverse_n(k));
    }

    // The residual of eq. (13) at B, for the identity checks.
    double balance(double b, double k, double phi) const {
      return effective_growth(k, phi) * b - b * std::pow(b / alpha(k), 1.0 / inverse_n(k)) +
             breaking_source(k, phi) + parasitic_source(k, phi);
    }

    // B_K for the Bragg quadratures (Bragg band k_r/4 <= k <= 2 k_r of C and X): a tabulated
    // ln B_K(ln k, v), v = dphi^2, with 4-point Lagrange interpolation in both. B_K depends on phi
    // only through exp(-dphi^2) (every term of eq. 13 carries it), so it is smooth in v on
    // [0, pi^2]. The ln k table is split at the breakpoints (the kinks of I_pc at the images of the
    // beta_nu roots), each piece with its own uniform nodes. Outside [kTableLowK, kTableHighK] it
    // is the exact root. Accuracy: max relative error against the exact root below 1e-6.
    static constexpr double kTableLowK = 25.0;
    static constexpr double kTableHighK = 410.0;
    static constexpr double kTableStepLnK = 0.005;
    static constexpr int kTableAngleSteps = 256;
    static constexpr double kOnsetExactLnK = 0.6931;  // ln 2
    double bragg_saturation(double k, double phi) const {
      if (!(wind_.speed_mps > 0.0) || !(k >= kTableLowK && k <= kTableHighK))
        return saturation(k, phi);
      std::call_once(table_->once, [this] { build_table(); });
      const double u = std::log(k);
      std::size_t piece = 0;
      while (piece + 1 < table_->pieces.size() && u > table_->pieces[piece].end) ++piece;
      const TablePiece& t = table_->pieces[piece];
      if (t.exact) return saturation(k, phi);
      const double v = square(wrap_angle(phi));
      const double angle_step = kPi * kPi / kTableAngleSteps;
      double wk[4], wv[4];
      const int ik = lagrange4((u - t.start) / t.step, t.count, wk);
      const int iv = lagrange4(v / angle_step, kTableAngleSteps + 1, wv);
      double value = 0.0;
      for (int a = 0; a < 4; ++a) {
        const double* row =
            t.log_b.data() + static_cast<std::size_t>(ik + a) * (kTableAngleSteps + 1) + iv;
        value += wk[a] * (wv[0] * row[0] + wv[1] * row[1] + wv[2] * row[2] + wv[3] * row[3]);
      }
      return std::exp(value);
    }

    // B_f = (B(phi) + B(phi + pi))/2 (eq. 2).
    double folded(double k, double phi) const {
      return 0.5 * (saturation(k, phi) + saturation(k, phi + kPi));
    }

   private:
    void find_breakpoints() {
      std::vector<double> roots;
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
          roots.push_back(std::sqrt(low * high));
        }
        previous_k = k;
        previous = value;
      }
      roots_ = roots;
      for (const double root : roots) {
        breakpoints_.push_back(root);
        breakpoints_.push_back(k_gamma() * k_gamma() / root);
        breakpoints_.push_back(
            root / kBreakingSourceRatio);  // where the source can switch on (k_m = root)
      }
      breakpoints_.push_back(kBreakingLowerRatio * kBreakingScaleK / kBreakingSourceRatio);
      breakpoints_.push_back(kBreakingScaleK / kBreakingSourceRatio);
      std::sort(breakpoints_.begin(), breakpoints_.end());
    }

    // March up the ln k grid from k_lo to k_wb: B_r at node j needs J(k_j/10), the node
    // j - kSourceStepsPerDecade, already integrated. Cumulative trapezoid.
    void build_source() {
      grid_step_ = std::log(10.0) / kSourceStepsPerDecade;
      grid_start_ = std::log(kBreakingLowerRatio * kBreakingScaleK);
      const int count = 2 * kSourceStepsPerDecade + 1;  // k_lo .. k_wb = 100 k_lo
      cumulative_.clear();
      double previous = 0.0;
      for (int node = 0; node < count; ++node) {
        const double integrand = source_integrand(std::exp(grid_start_ + node * grid_step_));
        cumulative_.push_back(
            node == 0 ? 0.0 : cumulative_.back() + 0.5 * grid_step_ * (previous + integrand));
        previous = integrand;
      }
    }

    // 4-point Lagrange weights at position x (node units) on nodes 0..count-1: the first node
    // index.
    static int lagrange4(double x, int count, double w[4]) {
      const int first = std::clamp(static_cast<int>(std::floor(x)) - 1, 0, count - 4);
      const double t = x - first;  // nodes at t = 0, 1, 2, 3
      w[0] = -(t - 1.0) * (t - 2.0) * (t - 3.0) / 6.0;
      w[1] = t * (t - 2.0) * (t - 3.0) / 2.0;
      w[2] = -t * (t - 1.0) * (t - 3.0) / 2.0;
      w[3] = t * (t - 1.0) * (t - 2.0) / 6.0;
      return first;
    }

    struct TablePiece {
      double start = 0.0;  // ln k of node 0
      double end = 0.0;    // ln k of the last node
      double step = 0.0;
      int count = 0;  // nodes (>= 4)
      bool exact =
          false;  // B_K = 0 somewhere in the piece (no source yet, beta_nu <= 0): exact root
      std::vector<double> log_b;  // [node][angle]
    };
    struct Table {
      std::once_flag once;
      std::vector<TablePiece> pieces;
    };

    void build_table() const {
      // Where B_K leaves 0 it does so as a power of the distance (k - 10 k_root)^2.2 just above a
      // source onset (k_m = a beta_nu root), or beta_nu^(1/n) at a beta_nu root without source).
      // ln B does not interpolate there: the exact root is used within a factor 2 of those points.
      std::vector<std::array<double, 2>> zones;
      for (const double root : roots_) {
        const double onset = std::log(root / kBreakingSourceRatio);
        zones.push_back({onset, onset + kOnsetExactLnK});
        if (!(breaking_source(root) > 0.0))
          zones.push_back({std::log(root) - kOnsetExactLnK, std::log(root) + kOnsetExactLnK});
      }
      std::vector<double> ends = {std::log(kTableLowK), std::log(kTableHighK)};
      for (const double b : breakpoints_) ends.push_back(std::log(b));
      for (const auto& zone : zones) {
        ends.push_back(zone[0]);
        ends.push_back(zone[1]);
      }
      std::sort(ends.begin(), ends.end());
      ends.erase(std::remove_if(ends.begin(),
                                ends.end(),
                                [](double e) {
                                  return !(e >= std::log(kTableLowK) && e <= std::log(kTableHighK));
                                }),
                 ends.end());
      ends.erase(
          std::unique(ends.begin(), ends.end(), [](double a, double b) { return b - a < 1e-9; }),
          ends.end());
      const double angle_step = kPi * kPi / kTableAngleSteps;
      for (std::size_t index = 0; index + 1 < ends.size(); ++index) {
        TablePiece t;
        t.start = ends[index];
        t.end = ends[index + 1];
        const int intervals =
            std::max(3, static_cast<int>(std::ceil((t.end - t.start) / kTableStepLnK)));
        t.count = intervals + 1;
        t.step = (t.end - t.start) / intervals;
        t.log_b.resize(static_cast<std::size_t>(t.count) * (kTableAngleSteps + 1));
        for (int i = 0; i < t.count; ++i) {
          const double k = std::exp(i == intervals ? t.end : t.start + i * t.step);
          for (int j = 0; j <= kTableAngleSteps; ++j) {
            t.log_b[static_cast<std::size_t>(i) * (kTableAngleSteps + 1) + j] =
                std::log(saturation(k, std::sqrt(j * angle_step)));
          }
        }
        for (const double value : t.log_b) t.exact = t.exact || !std::isfinite(value);
        const double middle = 0.5 * (t.start + t.end);
        for (const auto& zone : zones) t.exact = t.exact || (middle > zone[0] && middle < zone[1]);
        table_->pieces.push_back(std::move(t));
      }
    }

    Wind wind_;
    double mean_growth_ = 0.0;
    std::shared_ptr<Table> table_ = std::make_shared<Table>();
    std::vector<double> breakpoints_;
    std::vector<double> roots_;
    double grid_start_ = 0.0;
    double grid_step_ = 0.0;
    std::vector<double> cumulative_;
  };

  // One spectrum per U10, shared: building the breaking-source table takes about 0.2 M roots.
  inline std::shared_ptr<const ShortWaveSpectrum> shared_spectrum(double speed_mps) {
    static std::mutex mutex;
    static std::map<double, std::shared_ptr<const ShortWaveSpectrum>> cache;
    const std::lock_guard<std::mutex> lock(mutex);
    auto& entry = cache[speed_mps];
    if (!entry) entry = std::make_shared<const ShortWaveSpectrum>(wind_from_speed(speed_mps));
    return entry;
  }

  // ---- Slope moments and breaking statistics of B_K ----

  inline constexpr int kAngleNodes = 256;
  inline constexpr double kLogPanelWidth = 0.05;

  struct SlopeMoments {
    double total = 0.0;
    double up = 0.0;     // along the wind: int int B cos^2(phi) dphi d ln k (eq. 36)
    double cross = 0.0;  // across: sin^2 (eq. 37)
  };

  inline std::vector<double> log_splits(const ShortWaveSpectrum& spectrum) {
    std::vector<double> splits;
    for (const double k : spectrum.breakpoints()) splits.push_back(std::log(k));
    return splits;
  }

  // Slope variances of B_K over k_low <= k < k_high.
  inline SlopeMoments slope_moments(const ShortWaveSpectrum& spectrum,
                                    double k_low,
                                    double k_high) {
    SlopeMoments moments;
    if (!(k_high > k_low) || !(spectrum.wind().speed_mps > 0.0)) return moments;
    const std::vector<double> angles = angle_nodes(kAngleNodes);
    const double angle_weight = kTwoPi / kAngleNodes;
    const auto along = [&](double u) {
      const double k = std::exp(u);
      double up = 0.0;
      double cross = 0.0;
      for (const double phi : angles) {
        const double b = spectrum.saturation(k, phi);
        up += b * square(std::cos(phi));
        cross += b * square(std::sin(phi));
      }
      return std::pair<double, double>{up * angle_weight, cross * angle_weight};
    };
    const std::vector<double> splits = log_splits(spectrum);
    moments.up = integrate_split([&](double u) { return along(u).first; },
                                 std::log(k_low),
                                 std::log(k_high),
                                 splits,
                                 kLogPanelWidth);
    moments.cross = integrate_split([&](double u) { return along(u).second; },
                                    std::log(k_low),
                                    std::log(k_high),
                                    splits,
                                    kLogPanelWidth);
    moments.total = moments.up + moments.cross;
    return moments;
  }

  struct BreakingStatistics {
    double fraction = 0.0;  // q_T = c_q int int Lambda dphi dk (eqs. 56-57), before kappa_q
    double mean_cos = 0.0;  // <cos phi> of Lambda: A_wb(phi) = mean_cos cos(phi) (eqs. 54-55)
  };

  // Over k_upper/100 <= k <= k_upper, Lambda dk = (1/2)(B/alpha)^(n+1) d ln k.
  inline BreakingStatistics breaking_statistics(const ShortWaveSpectrum& spectrum, double k_upper) {
    BreakingStatistics statistics;
    if (!(spectrum.wind().speed_mps > 0.0)) return statistics;
    const std::vector<double> angles = angle_nodes(kAngleNodes);
    const double angle_weight = kTwoPi / kAngleNodes;
    const auto lengths = [&](double u, bool weighted) {
      const double k = std::exp(u);
      const double a = spectrum.alpha(k);
      const double power = 1.0 / inverse_n(k) + 1.0;
      double sum = 0.0;
      for (const double phi : angles) {
        const double value = 0.5 * std::pow(spectrum.saturation(k, phi) / a, power);
        sum += weighted ? value * std::cos(phi) : value;
      }
      return sum * angle_weight;
    };
    const double low = std::log(kBreakingLowerRatio * k_upper);
    const double high = std::log(k_upper);
    const std::vector<double> splits = log_splits(spectrum);
    const double total = integrate_split([&](double u) { return lengths(u, false); },
                                         low,
                                         high,
                                         splits,
                                         kLogPanelWidth);
    const double first = integrate_split([&](double u) { return lengths(u, true); },
                                         low,
                                         high,
                                         splits,
                                         kLogPanelWidth);
    statistics.fraction = kBreakingCq * total;
    statistics.mean_cos = total > 0.0 ? first / total : 0.0;
    return statistics;
  }

  inline double breaking_limit(double k_radar) {
    return std::min(kBreakerRadarRatio * k_radar,
                    kBreakingScaleK);  // k_wb = min(b_r k_r, 2 pi/0.15)
  }

  // The reported kappa_q = sum q_T,i Q_i / sum q_T,i^2 over the published (U10, Q), q_T at
  // 2 pi/0.15 (reported only).
  inline double breaking_fraction_scale() {
    static const double scale = [] {
      double numerator = 0.0;
      double denominator = 0.0;
      for (const auto& [wind, published] : kPublishedBreakingFraction) {
        const double q_t =
            breaking_statistics(ShortWaveSpectrum(wind_from_speed(wind)), kBreakingScaleK).fraction;
        numerator += q_t * published;
        denominator += q_t * q_t;
      }
      return numerator / denominator;
    }();
    return scale;
  }

  // ---- The sea's expected spectrum and its band moments (plug-in definition) ----

  struct SeaState {
    double hs_m = 0.0;
    double tp_s = 0.0;
    double gamma = 3.3;
    double spreading_s_max = 10.0;
  };

  // [slope along, slope across, horizontal velocity along, across, vertical velocity, elevation].
  using SeaMoments = std::array<double, 6>;

  // JONSWAP with peak widths 0.07/0.09 normalized to H_s^2/16, cos-2s spreading with the
  // Mitsuyasu/Goda s(omega), deep water omega^2 = g k. Moments over k_low <= |k| < k_high reduce
  // to integrals over omega with <cos 2 dtheta> = s(s-1)/((s+1)(s+2)) of cos-2s spreading.
  class SeaSpectrum {
   public:
    explicit SeaSpectrum(const SeaState& state) : state_(state) {
      peak_rad_s_ = kTwoPi / state_.tp_s;
      const double log_gamma = std::log(state_.gamma);
      const auto excess = [log_gamma](double x) {
        return shape(x) * std::expm1(peak(x) * log_gamma);
      };
      const double excess_integral = integrate(excess, 1.0 - 12.0 * 0.07, 1.0, 400) +
                                     integrate(excess, 1.0, 1.0 + 12.0 * 0.09, 400);
      normalization_ = 1.0 / (1.0 + excess_integral);  // int_0^inf of the PM shape is 1
    }

    static double shape(double x) {
      if (!(x > 0.0)) return 0.0;
      const double inverse4 = 1.0 / (x * x * x * x);
      const double exponent = 1.25 * inverse4;
      return exponent < 745.0 ? 5.0 * inverse4 / x * std::exp(-exponent) : 0.0;
    }
    static double peak(double x) {
      const double sigma = x <= 1.0 ? 0.07 : 0.09;
      return std::exp(-square(x - 1.0) / (2.0 * sigma * sigma));
    }

    double frequency_spectrum(double omega) const {
      const double x = omega / peak_rad_s_;
      return normalization_ * square(state_.hs_m) / 16.0 / peak_rad_s_ * shape(x) *
             std::exp(peak(x) * std::log(state_.gamma));
    }

    double spreading_exponent(double omega) const {
      const double x = omega / peak_rad_s_;
      return x <= 1.0 ? state_.spreading_s_max * std::pow(x, 5.0)
                      : state_.spreading_s_max * std::pow(x, -2.5);
    }

    SeaMoments moments(double k_low, double k_high) const {
      SeaMoments result{};
      if (!(k_high > k_low)) return result;
      const double low =
          std::log(std::sqrt(curf::kStandardGravity * std::max(k_low, 0.0)) / peak_rad_s_);
      const double high = std::log(std::sqrt(curf::kStandardGravity * k_high) / peak_rad_s_);
      const double start = std::isfinite(low) ? low : std::log(0.05);  // the PM shape is 0 below
      const std::vector<double> splits = {std::log(1.0 - 12.0 * 0.07),
                                          0.0,
                                          std::log(1.0 + 12.0 * 0.09)};
      for (int index = 0; index < 6; ++index) {
        result[index] = integrate_split(
            [&](double u) {
              const double omega = peak_rad_s_ * std::exp(u);
              const double density = frequency_spectrum(omega) * omega;  // d omega = omega du
              const double s = spreading_exponent(omega);
              const double cos2 = s * (s - 1.0) / ((s + 1.0) * (s + 2.0));
              const double along = 0.5 * (1.0 + cos2);
              const double across = 0.5 * (1.0 - cos2);
              const double w2 = omega * omega;
              const double k2 = square(w2 / curf::kStandardGravity);
              switch (index) {
                case 0:
                  return density * k2 * along;
                case 1:
                  return density * k2 * across;
                case 2:
                  return density * w2 * along;
                case 3:
                  return density * w2 * across;
                case 4:
                  return density * w2;
                default:
                  return density;
              }
            },
            start,
            high,
            splits,
            0.01);
      }
      return result;
    }

    // The plug-in's wavenumber density Phi(k, theta) with theta from the sea's direction; for the
    // independent polar check of moments().
    double wavenumber_density(double k, double theta) const {
      if (!(k > 0.0)) return 0.0;
      const double omega = std::sqrt(curf::kStandardGravity * k);
      const double s = spreading_exponent(omega);
      const double log_norm = (2.0 * s - 1.0) * std::numbers::ln2 + 2.0 * std::lgamma(s + 1.0) -
                              std::lgamma(2.0 * s + 1.0) - std::log(kPi);
      const double spreading =
          std::exp(log_norm) * std::pow(std::abs(std::cos(0.5 * wrap_angle(theta))), 2.0 * s);
      return frequency_spectrum(omega) * spreading * curf::kStandardGravity / (2.0 * omega) / k;
    }

    const SeaState& state() const { return state_; }
    double peak_rad_s() const { return peak_rad_s_; }

   private:
    SeaState state_;
    double peak_rad_s_ = 0.0;
    double normalization_ = 1.0;
  };

  // ---- sigma0 components (KHCC eqs. 1-8, 54-60; K05 composite; local frame) ----

  enum class Pol { hh, vv };

  // The two Bragg components: waves traveling toward the radar, B(k_B, phi_h + pi), and
  // away from it, B(k_B, phi_h). Each carries half of the folded spectrum's weight.
  enum class BraggDirection { toward, away };

  inline double bragg_direction_angle(double phi_h, BraggDirection direction) {
    return direction == BraggDirection::toward ? phi_h + kPi : phi_h;
  }

  inline double vv_coefficient(double theta) {  // |G_v|^2, eq. (3)
    const double c = std::cos(theta);
    return std::pow(c, 4) * square(1.0 + square(std::sin(theta))) / std::pow(c + 0.111, 4);
  }
  inline double hh_coefficient(double theta) {  // |G_h|^2, eq. (4)
    const double c = std::cos(theta);
    return std::pow(c, 4) / std::pow(0.111 * c + 1.0, 4);
  }

  // The Bragg band starts at k_B = d k_r, so Bragg scattering needs sin(theta_l) >= d/2.
  inline double bragg_cutoff_sine() { return 0.5 * kTiltDividing; }
  inline double bragg_cutoff_rad() { return std::asin(bragg_cutoff_sine()); }

  inline double gaussian_pdf(double x, double variance) {
    return std::exp(-0.5 * x * x / variance) / std::sqrt(kTwoPi * variance);
  }

  // Each component's share of the composite.
  struct Sigma0 {
    double bragg_toward = 0.0;  // sigma_br,toward (1 - q)
    double bragg_away = 0.0;    // sigma_br,away (1 - q)
    double specular = 0.0;      // sigma_sp (1 - q)
    double breaking = 0.0;      // sigma_wb q
    double bragg() const { return bragg_toward + bragg_away; }
    double total() const { return bragg_toward + bragg_away + specular + breaking; }
  };

  // The coefficients of the per-patch relaxation equation for one Bragg component:
  //   db/dt = -rate b + forcing D,  sigma_br -> sigma_br (1 + b),  D = div(u) of the long waves.
  struct ModulationCoefficients {
    double rate_per_s = 0.0;  // 1/T = omega ((n + 1)(B/alpha)^n - beta_nu): eq. (13) linearized
    double forcing = 0.0;     // m_N = d ln N / d ln k, N = omega k^-5 B (eq. 39 at phi = 0 or pi)
  };

  // KHCC eq. (38) for a long wave of frequency Omega along the Bragg axis: the complex MTF
  // M = -(1 - i tau)/(1 + tau^2) m_N with tau = 1/(T Omega) = rate/Omega.
  inline std::complex<double> khcc_mtf(const ModulationCoefficients& c, double omega_long) {
    const double tau = c.rate_per_s / omega_long;
    return -std::complex<double>(1.0, -tau) / (1.0 + tau * tau) * c.forcing;
  }

  // The steady state of db/dt = -rate b + forcing D for eta = A exp(i(Kx - Omega t)), whose
  // horizontal orbital velocity is u = Omega eta and D = du/dx = i K Omega eta: b/(K A) =
  // i Omega forcing / (rate - i Omega).
  inline std::complex<double> relaxation_response(const ModulationCoefficients& c,
                                                  double omega_long) {
    const std::complex<double> i(0.0, 1.0);
    return i * omega_long * c.forcing / (c.rate_per_s - i * omega_long);
  }

  // The tilt band's slope variances along and across the wind: the sea's moments over
  // [k_lo, join) plus B_K over [join, k_r/4). k_lo = cut_k for a patch table (the intermediate
  // band), k_lo = 0 for the physics mean over every tilt the patches see.
  struct TiltBand {
    double up = 0.0;
    double cross = 0.0;
  };

  // Slope covariance in the look frame (x along the look, y 90 deg counterclockwise).
  struct LookCovariance {
    double xx = 0.0;
    double yy = 0.0;
    double xy = 0.0;
  };

  // The four local Bragg cross sections of one facet: [pol hh, vv][toward, away].
  struct BraggFacet {
    double values[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
  };

  class Sigma0Model {
   public:
    // sea_moments: the sea's SeaMoments over [k_lo, join_k) (see TiltBand). breaking_scale: the
    // level K of the band and sea state (Calibration::breaking_scale() or breaking_scale() below),
    // so the breaking fraction is q = K q_T; 1 gives the unscaled engine (q = q_T), which only the
    // identity checks and the level estimator itself use.
    Sigma0Model(double frequency_hz,
                double wind_speed_mps,
                double join_k,
                const SeaMoments& sea_moments,
                double breaking_scale = 1.0)
        : spectrum_(shared_spectrum(wind_speed_mps)), k_radar_(radar_wavenumber(frequency_hz)) {
      const SlopeMoments short_part = slope_moments(*spectrum_, join_k, kTiltDividing * k_radar_);
      tilt_.up = sea_moments[0] + short_part.up;
      tilt_.cross = sea_moments[1] + short_part.cross;
      unscaled_ = breaking_statistics(*spectrum_, breaking_limit(k_radar_));
      set_breaking_scale(breaking_scale);
    }

    // q = K q_T.
    void set_breaking_scale(double scale) {
      scale_ = scale;
      breaking_ = {scale * unscaled_.fraction, unscaled_.mean_cos};
    }
    double breaking_scale() const { return scale_; }
    double unscaled_fraction() const { return unscaled_.fraction; }  // q_T of eqs. (56)-(57)

    // Override for the identity checks: the tilt-band variances.
    void set_tilt(const TiltBand& tilt) {
      tilt_ = tilt;
      for (CacheSlot& slot : cache_) slot.valid = false;
    }

    const ShortWaveSpectrum& spectrum() const { return *spectrum_; }
    const TiltBand& tilt() const { return tilt_; }
    const BreakingStatistics& breaking() const { return breaking_; }  // fraction is q = K q_T
    double k_radar() const { return k_radar_; }

    // The tilt-band slope covariance in the frame of look phi_h (KHCC eqs. 34-35 on the wind axes,
    // rotated).
    LookCovariance covariance(double phi_h) const {
      const double c = std::cos(phi_h);
      const double s = std::sin(phi_h);
      return {tilt_.up * c * c + tilt_.cross * s * s,
              tilt_.up * s * s + tilt_.cross * c * c,
              (tilt_.cross - tilt_.up) * s * c};
    }

    // The local Bragg cross sections of a facet with look-frame slopes (zx, zy) (Valenzuela
    // 1968): local incidence cos theta_l = (cos theta + zx sin theta)/N, N^2 = 1 + zx^2 + zy^2; the
    // local frame turns the polarizations by psi, sin^2 psi = zy^2/(N^2 sin^2 theta_l), so
    // S_hh = cos^2 psi G_h(theta_l) + sin^2 psi G_v(theta_l) and S_vv = cos^2 psi G_v + sin^2 psi
    // G_h; the Bragg wave is 2 k_r times the incident direction projected on the facet, |k_B| = 2
    // k_r sin theta_l, at the azimuth of its horizontal projection. Each direction carries pi S^2
    // (B(k_B, dir)/2)/sin^4 theta_l. Zero for back-facing facets and below the Bragg band.
    BraggFacet bragg_facet(double theta, double phi_h, double zx, double zy) const {
      BraggFacet facet;
      const double c0 = std::cos(theta);
      const double s0 = std::sin(theta);
      const double n2 = 1.0 + zx * zx + zy * zy;
      const double projection = c0 + zx * s0;  // N cos theta_l
      if (!(projection > 0.0)) return facet;
      const double cos_l2 = projection * projection / n2;
      const double sin_l2 = 1.0 - cos_l2;
      if (sin_l2 < square(bragg_cutoff_sine())) return facet;
      const double sin_l = std::sqrt(sin_l2);
      const double theta_l = std::atan2(sin_l, std::sqrt(cos_l2));
      const double plane = s0 - c0 * zx;
      const double rotation = zy == 0.0 ? 0.0 : zy * zy / (plane * plane + zy * zy);  // sin^2 psi
      const double gv = std::sqrt(vv_coefficient(theta_l));
      const double gh = std::sqrt(hh_coefficient(theta_l));
      const double s_hh = (1.0 - rotation) * gh + rotation * gv;
      const double s_vv = (1.0 - rotation) * gv + rotation * gh;
      const double delta = std::atan2(-projection * zy / n2, s0 - projection * zx / n2);
      const double k = 2.0 * k_radar_ * sin_l;
      const double away = spectrum_->bragg_saturation(k, phi_h + delta);
      const double toward = spectrum_->bragg_saturation(k, phi_h + delta + kPi);
      const double common = 0.5 * kPi / (sin_l2 * sin_l2);
      facet.values[0][0] = common * s_hh * s_hh * toward;
      facet.values[0][1] = common * s_hh * s_hh * away;
      facet.values[1][0] = common * s_vv * s_vv * toward;
      facet.values[1][1] = common * s_vv * s_vv * away;
      return facet;
    }

    // The facet sections averaged over the 2-D Gaussian tilt distribution of the tilt band: zy
    // outer, zx | zy inner (conditional Gaussian), Gauss-Legendre-8 panels over +-7 sigma. The
    // integrand has edges on conics sin(theta_l) = const of the facet plane: the Bragg cutoff
    // (B jumps to 0) and each sign change of beta_nu inside the Bragg band (B ~ distance^(1/n)
    // vanishes on one side). The inner integral is split where the facet turns away and where
    // the line crosses each conic, and graded toward a beta_nu crossing; the outer integral is
    // split at each conic's tangency +-zy* (its chord grows as (zy*^2 - zy^2)^(1/2) inside) and
    // at zy = 0, with panels of at most kOuterPanelSigmas sigma_y.
    static constexpr double kOuterPanelSigmas = 1.0;
    static constexpr double kInnerPanelSigmas = 2.0;
    static constexpr int kCrossingGradingLevels = 6;  // panels shrinking by 4 toward a crossing

    // A conic as cos^2(theta_l) = r on it.
    struct Conic {
      double r;
      bool crossing;  // a sign change of beta_nu (graded), else the Bragg cutoff
    };

    std::vector<Conic> conics() const {
      std::vector<Conic> list = {{1.0 - square(bragg_cutoff_sine()), false}};
      for (const double root : spectrum_->growth_roots()) {
        const double sine = root / (2.0 * k_radar_);
        if (sine > bragg_cutoff_sine() && sine < 1.0) list.push_back({1.0 - sine * sine, true});
      }
      return list;
    }

    // Gauss-Legendre-8 panels at most max_width wide on [a, b]; toward an end marked singular,
    // the last max_width is graded geometrically (ratio 4, kCrossingGradingLevels panels plus
    // the end panel). visit(x, weight).
    template <typename Visit>
    static void graded_rule(double a,
                            double b,
                            double max_width,
                            bool grade_a,
                            bool grade_b,
                            const Visit& visit) {
      if (!(b > a)) return;
      const Rule& rule = rule8();
      const auto panel = [&](double lo, double hi) {
        const double half = 0.5 * (hi - lo);
        const double mid = 0.5 * (hi + lo);
        for (std::size_t node = 0; node < rule.nodes.size(); ++node)
          visit(mid + half * rule.nodes[node], half * rule.weights[node]);
      };
      const auto regular = [&](double lo, double hi) {
        if (!(hi > lo)) return;
        const int count = std::max(1, static_cast<int>(std::ceil((hi - lo) / max_width - 1e-12)));
        const double width = (hi - lo) / count;
        for (int p = 0; p < count; ++p) panel(lo + p * width, lo + (p + 1) * width);
      };
      if (!grade_a && !grade_b) {
        regular(a, b);
        return;
      }
      if (grade_a && grade_b) {
        const double middle = 0.5 * (a + b);
        graded_rule(a, middle, max_width, true, false, visit);
        graded_rule(middle, b, max_width, false, true, visit);
        return;
      }
      const double block = std::min(max_width, b - a);
      double d = block;
      if (grade_b) {
        regular(a, b - block);
        for (int level = 0; level < kCrossingGradingLevels; ++level, d *= 0.25)
          panel(b - d, b - 0.25 * d);
        panel(b - d, b);
      } else {
        regular(a + block, b);
        for (int level = 0; level < kCrossingGradingLevels; ++level, d *= 0.25)
          panel(a + 0.25 * d, a + d);
        panel(a, a + d);
      }
    }

    BraggFacet bragg_average(double theta, double phi_h) const {
      for (const CacheSlot& slot : cache_) {
        if (slot.valid && slot.theta == theta && slot.phi == phi_h) return slot.value;
      }
      const LookCovariance cov = covariance(phi_h);
      BraggFacet result;
      const double c0 = std::cos(theta);
      const double s0 = std::sin(theta);
      const std::vector<Conic> list = conics();
      if (!(cov.xx > 0.0)) {
        result = bragg_facet(theta, phi_h, 0.0, 0.0);
      } else if (!(cov.yy > 0.0)) {  // no cross tilt: the in-plane average alone
        result = inner_all(theta, phi_h, 0.0, 0.0, std::sqrt(cov.xx), c0, s0, list);
      } else {
        const double sigma_y = std::sqrt(cov.yy);
        const double slope = cov.xy / cov.yy;
        const double sigma_x = std::sqrt(std::max(cov.xx - cov.xy * cov.xy / cov.yy, 1e-300));
        const double range = 7.0 * sigma_y;
        // zy = 0 is an edge: at the looks along the wind axis (phi_h = 0, pi) the facets there
        // have delta = 0, where one Bragg direction sees the cusp of exp(-dphi^2) at dphi = pi.
        std::vector<double> edges = {-range, 0.0, range};
        for (const Conic& conic : list) {
          if (!(conic.r > s0 * s0)) continue;  // the inner roots exist for |zy| <= zy*
          const double tangency = std::sqrt((1.0 - conic.r) / (conic.r - s0 * s0));
          if (tangency < range) {
            edges.push_back(-tangency);
            edges.push_back(tangency);
          }
        }
        std::sort(edges.begin(), edges.end());
        for (std::size_t segment = 0; segment + 1 < edges.size(); ++segment) {
          graded_rule(edges[segment],
                      edges[segment + 1],
                      kOuterPanelSigmas * sigma_y,
                      false,
                      false,
                      [&](double zy, double w) {
                        const double weight = w * gaussian_pdf(zy, cov.yy);
                        const BraggFacet column =
                            inner_all(theta, phi_h, zy, slope * zy, sigma_x, c0, s0, list);
                        for (int pol = 0; pol < 2; ++pol) {
                          for (int dir = 0; dir < 2; ++dir)
                            result.values[pol][dir] += weight * column.values[pol][dir];
                        }
                      });
        }
      }
      CacheSlot& slot = cache_[cache_next_];
      cache_next_ = (cache_next_ + 1) % cache_.size();
      slot = {true, theta, phi_h, result};
      return result;
    }

    // One Bragg component averaged over the tilt distribution.
    double bragg(double theta, double phi_h, Pol pol, BraggDirection direction) const {
      return bragg_average(theta, phi_h)
          .values[pol == Pol::hh ? 0 : 1][direction == BraggDirection::toward ? 0 : 1];
    }
    double bragg(double theta, double phi_h, Pol pol) const {
      return bragg(theta, phi_h, pol, BraggDirection::toward) +
             bragg(theta, phi_h, pol, BraggDirection::away);
    }

    // Pure Bragg, one direction phi of travel: pi G_p^2 (B(2 k_r sin theta, phi)/2)/sin^4 theta.
    double pure_bragg(double theta, double phi, Pol pol) const {
      const double angle = std::abs(theta);
      if (std::sin(angle) < bragg_cutoff_sine() || angle >= 0.5 * kPi) return 0.0;
      const double g2 = pol == Pol::vv ? vv_coefficient(angle) : hh_coefficient(angle);
      return 0.5 * kPi * g2 * spectrum_->bragg_saturation(2.0 * k_radar_ * std::sin(angle), phi) /
             std::pow(std::sin(angle), 4);
    }

    // The KHCC form the local_frame check compares against: the exact Gaussian in-plane average of
    // theta_l = theta - zx, with the eq. (7) cross-plane mixing for HH averaged in closed form over
    // zy ~ N(0, s_yy): |G_h(theta_l)|^2 + 2 |G_h| |G_v(theta)| s_yy/sin^2 theta + 3 |G_v(theta)|^2
    // s_yy^2/sin^4 theta. Principal-axis looks only (s_xy = 0).
    double bragg_eq7(double theta, double phi_h, Pol pol, BraggDirection direction) const {
      const LookCovariance cov = covariance(phi_h);
      const double phi = bragg_direction_angle(phi_h, direction);
      const auto local = [&](double theta_l) {
        const double angle = std::abs(theta_l);
        if (std::sin(angle) < bragg_cutoff_sine() || angle >= 0.5 * kPi) return 0.0;
        double coefficient = 0.0;
        if (pol == Pol::vv) {
          coefficient = vv_coefficient(angle);
        } else {
          const double gh = std::sqrt(hh_coefficient(angle));
          const double gv = std::sqrt(vv_coefficient(theta));
          const double mix = cov.yy / square(std::sin(theta));
          coefficient = gh * gh + 2.0 * gh * gv * mix + 3.0 * gv * gv * mix * mix;
        }
        return 0.5 * kPi * coefficient *
               spectrum_->bragg_saturation(2.0 * k_radar_ * std::sin(angle), phi) /
               std::pow(std::sin(angle), 4);
      };
      if (!(cov.xx > 0.0)) return local(theta);
      const double sigma = std::sqrt(cov.xx);
      const double cut = bragg_cutoff_rad();
      return integrate_split(
          [&](double zeta) { return gaussian_pdf(zeta, cov.xx) * local(theta - zeta); },
          -8.0 * sigma,
          8.0 * sigma,
          {theta - cut, theta + cut, theta - 0.5 * kPi},
          0.25 * sigma);
    }

    // The derived second-order difference (full local frame) - (eq. 7 form) for one direction at a
    // principal-axis look, from the expansion of the facet section in the cross tilt u = zy
    // (theta_l = theta + u^2 cot(theta)/2, sin^2 psi = u^2/sin^2 theta, azimuth -u cot(theta)):
    //   HH: s_yy [cot/2 dF/dtheta + cot^2/2 d2F/dphi2 - 2 F/sin^2]
    //   VV: s_yy [cot/2 dF/dtheta + cot^2/2 d2F/dphi2 + 2 (G_h/G_v - 1) F/sin^2],
    // F = the pure Bragg of that direction. Derivatives by central differences.
    double local_frame_difference(double theta,
                                  double phi_h,
                                  Pol pol,
                                  BraggDirection direction) const {
      const LookCovariance cov = covariance(phi_h);
      const double phi = bragg_direction_angle(phi_h, direction);
      const double h_theta = 1e-4;
      const double h_phi = 1e-3;
      const double f = pure_bragg(theta, phi, pol);
      const double f_theta =
          (pure_bragg(theta + h_theta, phi, pol) - pure_bragg(theta - h_theta, phi, pol)) /
          (2.0 * h_theta);
      const double f_phi2 =
          (pure_bragg(theta, phi + h_phi, pol) - 2.0 * f + pure_bragg(theta, phi - h_phi, pol)) /
          (h_phi * h_phi);
      const double cot = 1.0 / std::tan(theta);
      const double s2 = square(std::sin(theta));
      const double ratio =
          pol == Pol::hh ? -1.0 : std::sqrt(hh_coefficient(theta) / vv_coefficient(theta)) - 1.0;
      return cov.yy * (0.5 * cot * f_theta + 0.5 * cot * cot * f_phi2 + 2.0 * ratio * f / s2);
    }

    // The specular term of the bivariate Gaussian tilt distribution, |R|^2 sec^4 theta pi
    // p(tan theta, 0) = |R|^2 sec^4/(2 sqrt(det)) exp(-tan^2 s_yy/(2 det)); on the wind axes this
    // is KHCC eq. (8).
    double specular(double theta, double phi_h) const {
      const LookCovariance cov = covariance(phi_h);
      const double det = cov.xx * cov.yy - cov.xy * cov.xy;
      if (!(det > 0.0) || std::abs(theta) >= 0.5 * kPi) return 0.0;
      return kSpecularReflectivity / std::pow(std::cos(theta), 4) / (2.0 * std::sqrt(det)) *
             std::exp(-square(std::tan(theta)) * cov.yy / (2.0 * det));
    }

    // sigma_0wb = (sec^4 exp(-tan^2/s^2) + eps)/s^2 (eq. 60) and d ln sigma_0wb / d theta.
    static double breaker_zone(double theta) {
      if (std::abs(theta) >= 0.5 * kPi) return kBreakerSide / kBreakerMss;
      return (std::exp(-square(std::tan(theta)) / kBreakerMss) / std::pow(std::cos(theta), 4) +
              kBreakerSide) /
             kBreakerMss;
    }
    static double breaker_zone_slope(double theta) {
      if (std::abs(theta) >= 0.5 * kPi) return 0.0;
      const double t = std::tan(theta);
      const double sec2 = 1.0 / square(std::cos(theta));
      const double e = std::exp(-t * t / kBreakerMss);
      const double derivative =
          e * sec2 * sec2 * (4.0 * t - 2.0 * t * sec2 / kBreakerMss) / kBreakerMss;
      return derivative / breaker_zone(theta);
    }

    // sigma_wb(theta, phi) = sigma_0wb (1 + M_wb theta_wb A_wb(phi)) (eq. 55). The same for HH and
    // VV.
    double breaker(double theta, double phi_h) const {
      return breaker_zone(theta) * (1.0 + breaker_zone_slope(theta) * kBreakerTilt *
                                              breaking_.mean_cos * std::cos(phi_h));
    }

    // sigma0 = (sigma_br + sigma_sp)(1 - q) + sigma_wb q (J05 eq. 1).
    Sigma0 evaluate(double theta, double phi_h, Pol pol) const {
      const double q = breaking_.fraction;
      Sigma0 result;
      result.bragg_toward = bragg(theta, phi_h, pol, BraggDirection::toward) * (1.0 - q);
      result.bragg_away = bragg(theta, phi_h, pol, BraggDirection::away) * (1.0 - q);
      result.specular = specular(theta, phi_h) * (1.0 - q);
      result.breaking = breaker(theta, phi_h) * q;
      return result;
    }

    // Relaxation coefficients of one Bragg component at local incidence theta_l, evaluated
    // at k_B = 2 k_r sin(theta_l) in the component's direction: the rate is eq. (13) linearized in
    // B with its sources held fixed, omega ((n + 1)(B/alpha)^n - beta_nu) = omega (n beta_nu +
    // (n + 1)(I_sw + I_pc)/B), positive wherever B > 0; the forcing is d ln N/d ln k. Zero where
    // Bragg is undefined or B = 0 (no waves: the component is not modulated).
    ModulationCoefficients modulation(double theta_l,
                                      double phi_h,
                                      BraggDirection direction) const {
      const double angle = std::abs(theta_l);
      if (std::sin(angle) < bragg_cutoff_sine() || angle >= 0.5 * kPi) return {};
      const double k = 2.0 * k_radar_ * std::sin(angle);
      const double phi = bragg_direction_angle(phi_h, direction);
      const double step = 1e-4;
      const double b = spectrum_->saturation(k, phi);
      const double beta = spectrum_->effective_growth(k, phi);
      const double b_up = spectrum_->saturation(k * std::exp(step), phi);
      const double b_down = spectrum_->saturation(k * std::exp(-step), phi);
      if (!(b > 0.0) || !(b_up > 0.0) || !(b_down > 0.0)) return {};
      const double log_omega_slope =
          0.5 * (curf::kStandardGravity * k + 3.0 * kSurfaceTension * k * k * k) /
          (curf::kStandardGravity * k + kSurfaceTension * k * k * k);
      ModulationCoefficients coefficients;
      const double n = 1.0 / inverse_n(k);
      coefficients.rate_per_s =
          angular_frequency(k) * ((n + 1.0) * std::pow(b / spectrum_->alpha(k), n) - beta);
      coefficients.forcing =
          log_omega_slope - 5.0 + (std::log(b_up) - std::log(b_down)) / (2.0 * step);
      return coefficients;
    }

   private:
    // The inner (zx | zy) integrals of all four values at one zy.
    // The inner (zx | zy) integral at one zy, split where the facet turns away (cos theta_l = 0)
    // and where the line crosses each conic, the roots of (c0 + zx s0)^2 = r (1 + zx^2 + zy^2);
    // graded toward the roots of a beta_nu crossing conic, where B ~ distance^(1/n).
    BraggFacet inner_all(double theta,
                         double phi_h,
                         double zy,
                         double mean,
                         double sigma_x,
                         double c0,
                         double s0,
                         const std::vector<Conic>& list) const {
      std::vector<std::pair<double, bool>> splits;  // (zx, graded)
      if (s0 > 0.0) splits.push_back({-c0 / s0, false});
      for (const Conic& conic : list) {
        const double qa = s0 * s0 - conic.r;
        const double qb = 2.0 * c0 * s0;
        const double qc = c0 * c0 - conic.r * (1.0 + zy * zy);
        if (std::abs(qa) > 1e-14) {
          const double disc = qb * qb - 4.0 * qa * qc;
          if (disc >= 0.0) {
            splits.push_back({(-qb + std::sqrt(disc)) / (2.0 * qa), conic.crossing});
            splits.push_back({(-qb - std::sqrt(disc)) / (2.0 * qa), conic.crossing});
          }
        } else if (std::abs(qb) > 0.0) {
          splits.push_back({-qc / qb, conic.crossing});
        }
      }
      const double low = mean - 7.0 * sigma_x;
      const double high = mean + 7.0 * sigma_x;
      splits.push_back({low, false});
      splits.push_back({high, false});
      std::sort(splits.begin(), splits.end());
      BraggFacet sum;
      const double max_width = kInnerPanelSigmas * sigma_x;
      for (std::size_t index = 0; index + 1 < splits.size(); ++index) {
        const double a = std::max(splits[index].first, low);
        const double b = std::min(splits[index + 1].first, high);
        if (!(b > a)) continue;
        const bool grade_a = splits[index].second && splits[index].first > low;
        const bool grade_b = splits[index + 1].second && splits[index + 1].first < high;
        graded_rule(a, b, max_width, grade_a, grade_b, [&](double zx, double w) {
          const double weight = w * gaussian_pdf(zx - mean, sigma_x * sigma_x);
          const BraggFacet facet = bragg_facet(theta, phi_h, zx, zy);
          for (int pol = 0; pol < 2; ++pol) {
            for (int dir = 0; dir < 2; ++dir)
              sum.values[pol][dir] += weight * facet.values[pol][dir];
          }
        });
      }
      return sum;
    }

    std::shared_ptr<const ShortWaveSpectrum> spectrum_;
    double k_radar_;
    TiltBand tilt_;
    BreakingStatistics unscaled_;  // q_T and <cos phi>
    BreakingStatistics breaking_;  // q = K q_T and <cos phi>
    double scale_ = 1.0;
    // The last few Bragg averages (a calibration node needs the node and its clamped incidence for
    // both polarizations).
    struct CacheSlot {
      bool valid = false;
      double theta = 0.0;
      double phi = 0.0;
      BraggFacet value;
    };
    mutable std::array<CacheSlot, 8> cache_{};
    mutable std::size_t cache_next_ = 0;
  };

  // ---- The empirical mean and the calibration factor ----

  enum class Band { c, x };

  // C band [4, 8) GHz uses CMOD5.N, X band [8, 12) GHz uses XMOD2; other frequencies have no
  // empirical model (Ku and L band are deferred) and are an error.
  inline bool band_of(double frequency_hz, Band& band) {
    if (frequency_hz >= 4e9 && frequency_hz < 8e9) {
      band = Band::c;
      return true;
    }
    if (frequency_hz >= 8e9 && frequency_hz < 12e9) {
      band = Band::x;
      return true;
    }
    return false;
  }

  inline double degrees(double radians) { return radians * 180.0 / kPi; }
  inline double radians(double degrees) { return degrees * kPi / 180.0; }

  // The GMFs' relative direction: 0 when the radar looks upwind (phi_h = pi), in degrees.
  inline double gmf_direction_deg(double phi_h) { return degrees(wrap_angle(phi_h - kPi)); }

  // The validity box of the empirical sigma0 per band and polarization: VV is the GMF's; HH needs
  // the GMF and the band's polarization ratio, so it is the intersection.
  inline published::Validity validity(Band band, Pol pol) {
    const published::Validity vv =
        band == Band::c ? published::kCmod5nValidity : published::kXmod2Validity;
    if (pol == Pol::vv) return vv;
    const published::Validity& pr =
        band == Band::c ? published::kMoucheValidity : published::kTsxRatioValidity;
    return {std::max(vv.incidence_low_deg, pr.incidence_low_deg),
            std::min(vv.incidence_high_deg, pr.incidence_high_deg),
            std::max(vv.wind_low_mps, pr.wind_low_mps),
            std::min(vv.wind_high_mps, pr.wind_high_mps)};
  }

  // VV/HH of the band: Mouche (2005) at C band, the XMOD2 paper's TS-X T_PR at X band.
  inline double polarization_ratio(Band band, double theta, double phi_h) {
    const double theta_deg = degrees(std::abs(theta));
    return band == Band::c ? published::mouche_ratio(gmf_direction_deg(phi_h), theta_deg)
                           : published::tsx_thompson_ratio(theta_deg);
  }

  // VV: CMOD5.N or XMOD2; HH = VV / PR. theta in radians, phi_h as above.
  inline double empirical_sigma0(Band band, Pol pol, double wind_mps, double theta, double phi_h) {
    const double phi = gmf_direction_deg(phi_h);
    const double theta_deg = degrees(std::abs(theta));
    const double vv = band == Band::c ? published::cmod5n(wind_mps, phi, theta_deg)
                                      : published::xmod2(wind_mps, phi, theta_deg);
    return pol == Pol::vv ? vv : vv / polarization_ratio(band, theta, phi_h);
  }

  // Below the lowest valid incidence theta_lo the calibration blends to the physics alone toward
  // near-specular incidence: the logarithm of the uniform ratio E/M is weighted by
  // w = t^2 (3 - 2 t), t = (theta - theta_s)/(theta_lo - theta_s) clamped to [0, 1], with
  // theta_s = 10 deg (the near-specular limit).
  inline constexpr double kSpecularBlendDeg = 10.0;
  inline double blend_weight(double theta, double low_rad) {
    const double start = radians(kSpecularBlendDeg);
    const double t = std::clamp((std::abs(theta) - start) / (low_rad - start), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
  }

  // The share threshold of the decomposed split.
  inline constexpr double kPreservingShare = 0.1;

  // The calibration of one polarization at one nominal look. The per-patch sigma0 is
  //   polarized x (bragg_toward (1 + b) + bragg_away (1 + b) + specular) + breaking x
  //   breaking_term.
  struct CalibrationFactors {
    double polarized = 1.0;  // P: Bragg toward/away and specular
    double breaking = 1.0;   // the breaking factor: NP/W where decomposed, G in a fallback
    bool fallback = false;   // the uniform ratio G scales every component (both polarizations)
  };

  // The split of one node. Per polarization p (index
  // 0 HH, 1 VV): G_p the uniform ratio, X_p the polarized part (Bragg + specular) and W_p the
  // breaking term of the physics mean M_p = X_p + W_p at the node, each from that polarization's
  // mean model. T_p = G_p M_p, p_r = X_HH/X_VV and
  //   NP = T_VV - (T_VV - T_HH)/(1 - p_r)                (H16 eq. 8 on the calibrated means).
  // Decomposed where p_r < 1, NP >= 0 and, for both polarizations, W_p > 0, X_p >= 0.1 M_p and
  // T_p - NP >= 0.1 T_p:  P_p = (T_p - NP)/X_p (equal for HH and VV), b_p = NP/W_p.
  // Otherwise (fallback, both polarizations): P_p = b_p = G_p. Where G_HH = G_VV = 1 both factors
  // are exactly 1 (not a fallback). Either way P_p X_p + b_p W_p = T_p. The factors depend on M
  // only through x_p = X_p/M_p and r = M_HH/M_VV, so a lookup may interpolate G_p, x_p and r.
  struct NodeSplit {
    CalibrationFactors factors[2];
    double non_polarized = 0.0;  // NP (0 where G_HH = G_VV = 1 and not formed)
    bool formed = false;         // NP was formed (some G != 1)
  };

  inline NodeSplit split_node(const double ratio[2],
                              const double polarized[2],
                              const double breaking[2]) {
    NodeSplit split;
    if (ratio[0] == 1.0 && ratio[1] == 1.0) return split;
    split.formed = true;
    double target[2];
    for (int i = 0; i < 2; ++i) target[i] = ratio[i] * (polarized[i] + breaking[i]);
    const double p_r = polarized[0] / polarized[1];
    const double np = target[1] - (target[1] - target[0]) / (1.0 - p_r);
    split.non_polarized = np;
    bool decomposed = p_r < 1.0 && np >= 0.0;
    for (int i = 0; i < 2; ++i) {
      const double total = polarized[i] + breaking[i];
      decomposed = decomposed && breaking[i] > 0.0 && polarized[i] >= kPreservingShare * total &&
                   target[i] - np >= kPreservingShare * target[i];
    }
    for (int i = 0; i < 2; ++i) {
      split.factors[i] =
          decomposed ? CalibrationFactors{(target[i] - np) / polarized[i], np / breaking[i], false}
                     : CalibrationFactors{ratio[i], ratio[i], true};
    }
    return split;
  }

  // ---- The breaking level K ----
  // The non-polarized part of the empirical mean by the dual co-polarized decomposition
  // (Kudryavtsev et al. 2013; Hansen et al. 2016 eq. 8), with p = X_HH/X_VV the engine's polarized
  // (Bragg + specular) ratio over the full tilt band:  NP = E_VV - (E_VV - E_HH)/(1 - p).
  // K matches the box mean of the modeled breaking share of VV to that of NP:
  //   K = <NP/E_VV> / <sigma_wb q_T/E_VV>,
  // <.> the uniform mean over the HH validity box (theta_lo..theta_hi, all phi_h), everything at
  // the level wind U_K = U10 clamped to the HH box's wind range. Quadrature: Gauss-Legendre, 8
  // nodes on panels of at most 5 deg in theta; 12 midpoints on [0, pi] in phi_h (the means are
  // even).
  inline constexpr double kLevelPanelDeg = 5.0;
  inline constexpr int kLevelAzimuths = 12;

  struct BreakingLevel {
    double scale = 1.0;           // K
    double derived_share = 0.0;   // <NP/E_VV>
    double unscaled_share = 0.0;  // <sigma_wb q_T/E_VV>
    int negative_nodes = 0;       // nodes with NP < 0 (kept in the mean, not clipped)
    int nodes = 0;
    double wind_mps = 0.0;  // U_K
  };

  // model: the unscaled (K = 1) full-band physics model at U_K.
  inline BreakingLevel breaking_level(Band band, const Sigma0Model& model) {
    const published::Validity box = validity(band, Pol::hh);
    BreakingLevel level;
    level.wind_mps = model.spectrum().wind().speed_mps;
    const double low = radians(box.incidence_low_deg);
    const double high = radians(box.incidence_high_deg);
    const int panels = static_cast<int>(
        std::ceil((box.incidence_high_deg - box.incidence_low_deg) / kLevelPanelDeg - 1e-12));
    const Rule rule = gauss_legendre(8);
    const double q_t = model.unscaled_fraction();
    double derived = 0.0;
    double unscaled = 0.0;
    double weight_sum = 0.0;
    for (int panel = 0; panel < panels; ++panel) {
      const double a = low + (high - low) * panel / panels;
      const double b = low + (high - low) * (panel + 1) / panels;
      for (std::size_t node = 0; node < rule.nodes.size(); ++node) {
        const double theta = 0.5 * (a + b) + 0.5 * (b - a) * rule.nodes[node];
        const double weight = 0.5 * (b - a) * rule.weights[node];
        for (int j = 0; j < kLevelAzimuths; ++j) {
          const double phi_h = (j + 0.5) * kPi / kLevelAzimuths;
          const Sigma0 hh = model.evaluate(theta, phi_h, Pol::hh);
          const Sigma0 vv = model.evaluate(theta, phi_h, Pol::vv);
          const double p = (hh.bragg() + hh.specular) / (vv.bragg() + vv.specular);
          const double e_vv = empirical_sigma0(band, Pol::vv, level.wind_mps, theta, phi_h);
          const double e_hh = empirical_sigma0(band, Pol::hh, level.wind_mps, theta, phi_h);
          const double np = e_vv - (e_vv - e_hh) / (1.0 - p);
          level.negative_nodes += np < 0.0 ? 1 : 0;
          ++level.nodes;
          derived += weight * np / e_vv;
          unscaled += weight * model.breaker(theta, phi_h) * q_t / e_vv;
          weight_sum += weight;
        }
      }
    }
    level.derived_share = derived / (weight_sum);
    level.unscaled_share = unscaled / (weight_sum);
    level.scale = level.derived_share / level.unscaled_share;
    return level;
  }

  // The C-band frequency whose breaking calibration X band carries (Sentinel-1's C band; also
  // Radarsat-2's, the frequency of the H16 PRs the C split is checked against).
  inline constexpr double kCarrierFrequency_hz = 5.405e9;

  // The calibration. E is the empirical sigma0, M the physics total over the full
  // tilt band [0, k_r/4) (the sea's moments over [0, join) and B_K at U_e over [join, k_r/4)) and W
  // its breaking term sigma_wb q (polarization-independent); theta_c = theta clamped to the
  // incidence validity and U_e = U10 clamped to the wind validity; E, M and W are taken at U_e.
  //   uniform ratio    G(theta, phi) = exp(w(theta) ln[E/M](theta_c, phi)), exactly 1 at w = 0;
  //   calibrated mean  T(theta, phi) = G M(theta, phi), = E in the validity box;
  //   factors          split_node of both polarizations' G, X and W at (theta, phi); at X
  //                    band carried_node: C's breaking calibration, VV calibrated, HH predicted.
  // T is continuous in theta, phi and U10, so the calibrated mean is continuous across the
  // validity edges, through the blend and across the fallback contour, where the factors jump.
  class Calibration {
   public:
    // full_moments: the sea's SeaMoments over [0, join_k).
    Calibration(double frequency_hz,
                double wind_speed_mps,
                double join_k,
                const SeaMoments& full_moments)
        : wind_(wind_speed_mps) {
      band_of(frequency_hz, band_);
      if (band_ == Band::x) {
        build_carried(frequency_hz, join_k, full_moments);
        return;
      }
      for (const Pol pol : {Pol::hh, Pol::vv}) {
        const published::Validity v = validity(band_, pol);
        const double edge = std::clamp(wind_speed_mps, v.wind_low_mps, v.wind_high_mps);
        edge_wind_[index(pol)] = edge;
        if (pol == Pol::vv && edge == edge_wind_[index(Pol::hh)]) {
          models_[index(pol)] = models_[index(Pol::hh)];
        } else {
          models_[index(pol)] =
              std::make_shared<Sigma0Model>(frequency_hz, edge, join_k, full_moments);
        }
      }
      // The HH model sits at the level wind U_K (the HH box's wind clamp), unscaled: K from it,
      // then q = K q_T in every model of this sea state.
      level_ = breaking_level(band_, *models_[index(Pol::hh)]);
      for (const auto& model : models_) model->set_breaking_scale(level_.scale);
    }

    Band band() const { return band_; }
    // K of this band and sea state, and its estimator's diagnostics.
    double breaking_scale() const { return level_.scale; }
    const BreakingLevel& breaking_level_result() const { return level_; }
    double edge_wind(Pol pol) const { return edge_wind_[index(pol)]; }
    // The full-band physics model at U_e of this polarization.
    const Sigma0Model& mean_model(Pol pol) const { return *models_[index(pol)]; }

    // X band: the C-band calibration it carries, at U_C = U10 clamped to C's HH wind box;
    // null at C band.
    const Calibration* carrier() const { return carrier_.get(); }
    double carrier_wind() const { return carrier_wind_; }

    // X band: the carried breaking factor b_X(theta, phi_h) = b_C(theta_c, phi_h)^w, b_C the
    // C-band VV breaking factor at U_C (NP/W where C decomposes, G_VV,C where C falls back),
    // theta_c = |theta| clamped to C's HH incidence box [18, 43] deg and w = blend_weight(theta,
    // 18 deg), C's own blend toward the physics alone (1 at and above 18 deg, 0 at and below 10).
    double carried_breaking(double theta, double phi_h) const {
      const published::Validity box = validity(Band::c, Pol::hh);
      const double low = radians(box.incidence_low_deg);
      const double w = blend_weight(theta, low);
      if (w == 0.0) return 1.0;
      const double clamped = std::clamp(std::abs(theta), low, radians(box.incidence_high_deg));
      const double b = carrier_->factors(clamped, phi_h, Pol::vv).breaking;
      return w == 1.0 ? b : std::exp(w * std::log(b));
    }

    double clamped_incidence(double theta, Pol pol) const {
      pol = calibrated(pol);
      const published::Validity v = validity(band_, pol);
      return std::clamp(std::abs(theta),
                        radians(v.incidence_low_deg),
                        radians(v.incidence_high_deg));
    }

    // ln(E/M) at the clamped incidence: the uniform ratio before the blend.
    double edge_log_ratio(double theta, double phi_h, Pol pol) const {
      pol = calibrated(pol);
      const double clamped = clamped_incidence(theta, pol);
      const double empirical = empirical_sigma0(band_, pol, edge_wind(pol), clamped, phi_h);
      return std::log(empirical / mean_model(pol).evaluate(clamped, phi_h, pol).total());
    }

    // G, from ln(E/M) at the clamped incidence.
    // At X band both polarizations take G_VV (HH has no empirical mean there).
    double total_ratio(double theta, Pol pol, double edge_log) const {
      pol = calibrated(pol);
      const double w = blend_weight(theta, radians(validity(band_, pol).incidence_low_deg));
      return w == 0.0 ? 1.0 : std::exp(w * edge_log);
    }
    double total_ratio(double theta, double phi_h, Pol pol) const {
      return total_ratio(theta, pol, edge_log_ratio(theta, phi_h, pol));
    }

    // The node's split: both polarizations' G, X and W at (theta, phi_h).
    NodeSplit node(double theta, double phi_h) const {
      if (band_ == Band::x) return carried_node(theta, phi_h);
      double ratio[2], polarized[2], breaking[2];
      for (const Pol pol : {Pol::hh, Pol::vv}) {
        const int i = index(pol);
        const Sigma0 mean = mean_model(pol).evaluate(theta, phi_h, pol);
        ratio[i] = total_ratio(theta, phi_h, pol);
        polarized[i] = mean.bragg() + mean.specular;
        breaking[i] = mean.breaking;
      }
      return split_node(ratio, polarized, breaking);
    }

    CalibrationFactors factors(double theta, double phi_h, Pol pol) const {
      if (!(cache_valid_ && cache_theta_ == theta && cache_phi_ == phi_h)) {
        cache_ = node(theta, phi_h);
        cache_theta_ = theta;
        cache_phi_ = phi_h;
        cache_valid_ = true;
      }
      return cache_.factors[index(pol)];
    }

    // The node falls back (both polarizations together).
    bool fallback(double theta, double phi_h) const {
      return factors(theta, phi_h, Pol::vv).fallback;
    }

    // The calibrated mean of the full tilt band at U_e: P X + (breaking factor) W = T.
    double calibrated_mean(double theta, double phi_h, Pol pol) const {
      const CalibrationFactors f = factors(theta, phi_h, pol);
      const Sigma0 mean = mean_model(pol).evaluate(theta, phi_h, pol);
      return f.polarized * (mean.bragg() + mean.specular) + f.breaking * mean.breaking;
    }

   private:
    static int index(Pol pol) { return pol == Pol::hh ? 0 : 1; }
    // The polarization whose empirical mean calibrates pol: VV for both at X band.
    Pol calibrated(Pol pol) const { return band_ == Band::x ? Pol::vv : pol; }

    // X band: the C-band calibration at U_C = U10 clamped to C's HH wind box (its level
    // K_C is the edge wind's outside it), and one X mean model at U_e = U10 clamped to
    // XMOD2's wind box for both polarizations, with q = K_C q_T,X.
    void build_carried(double frequency_hz, double join_k, const SeaMoments& full_moments) {
      const published::Validity c_box = validity(Band::c, Pol::hh);
      carrier_wind_ = std::clamp(wind_, c_box.wind_low_mps, c_box.wind_high_mps);
      carrier_ =
          std::make_shared<Calibration>(kCarrierFrequency_hz, carrier_wind_, join_k, full_moments);
      const published::Validity vv = validity(Band::x, Pol::vv);
      const double edge = std::clamp(wind_, vv.wind_low_mps, vv.wind_high_mps);
      edge_wind_[0] = edge_wind_[1] = edge;
      models_[0] = models_[1] =
          std::make_shared<Sigma0Model>(frequency_hz, edge, join_k, full_moments);
      level_ = carrier_->breaking_level_result();
      models_[0]->set_breaking_scale(level_.scale);
    }

    // X band: T_VV = G_VV M_VV and NP = b_X W (W the same for HH and VV). Decomposed where
    // W > 0, X_VV >= 0.1 M_VV and T_VV - NP >= 0.1 T_VV: P_HH = P_VV = (T_VV - NP)/X_VV and
    // b_HH = b_VV = b_X, so VV = T_VV and HH = P X_HH + NP is a prediction. Otherwise both
    // polarizations take G_VV. G_VV = 1 (theta <= 10 deg, where b_X = 1 too): both factors 1.
    NodeSplit carried_node(double theta, double phi_h) const {
      NodeSplit split;
      const double ratio = total_ratio(theta, phi_h, Pol::vv);
      if (ratio == 1.0) return split;
      split.formed = true;
      const Sigma0 vv = mean_model(Pol::vv).evaluate(theta, phi_h, Pol::vv);
      const double polarized = vv.bragg() + vv.specular;
      const double total = vv.total();
      const double target = ratio * total;
      const double breaking = carried_breaking(theta, phi_h);
      const double np = breaking * vv.breaking;
      split.non_polarized = np;
      const bool decomposed = vv.breaking > 0.0 && polarized >= kPreservingShare * total &&
                              target - np >= kPreservingShare * target;
      const CalibrationFactors factors =
          decomposed ? CalibrationFactors{(target - np) / polarized, breaking, false}
                     : CalibrationFactors{ratio, ratio, true};
      split.factors[0] = factors;
      split.factors[1] = factors;
      return split;
    }

    Band band_ = Band::x;
    double wind_;
    double edge_wind_[2] = {0.0, 0.0};
    std::shared_ptr<Sigma0Model> models_[2];
    BreakingLevel level_;
    std::shared_ptr<Calibration> carrier_;
    double carrier_wind_ = 0.0;
    mutable bool cache_valid_ = false;
    mutable double cache_theta_ = 0.0;
    mutable double cache_phi_ = 0.0;
    mutable NodeSplit cache_;
  };

  // ---- Conditioning of the calibration factors ----
  // kappa_f bounds |df/f| <= kappa_f eps when every physics input of the node's split (X_p, W_p and
  // M_p of both polarizations' mean models, at the node and at the clamped incidence G is formed
  // at) is off by at most eps relative to its total M_p, the measure of the table and node
  // budgets. T_p = G_p M_p is exact where theta lies in the polarization's incidence box (G = E/M
  // at the node itself), else off by up to (1 + w) eps. Decomposed C node (p = X_HH/X_VV,
  // x_p = X_p/M_p, s = NP):
  //   |dNP| <= eps [e_VV T_VV p/(1 - p) + e_HH T_HH/(1 - p) + (T_VV - NP) p (1/x_HH + 1/x_VV)/(1 -
  //   p)], kappa_b = |dNP|/(eps NP) + 1/(1 - x_pol),   kappa_P = (e_pol T_pol + |dNP|/eps)/(T_pol -
  //   NP) + 1/x_pol.
  // X node: b_X = b_C^w_C, so kappa_b = w_C kappa_b,C (C's node at theta_C); P = (T_VV - b W)/X_VV:
  //   kappa_P = (e_VV T_VV + b W (kappa_b + 1/(1 - x_VV)))/(T_VV - b W) + 1/x_VV.
  // Fallback: P = b = G, kappa = w (G's blend weight). G = 1: kappa = 0. kappa_b grows as 1/s where
  // the non-polarized share s = NP/T_VV is small: b = NP/W then magnifies an input error by 1/s.
  struct FactorCondition {
    double polarized = 0.0;
    double breaking = 0.0;
  };

  inline FactorCondition factor_condition(const Calibration& cal,
                                          double theta,
                                          double phi_h,
                                          Pol pol) {
    const auto in_box = [&](Pol p) {
      const published::Validity v = validity(cal.band(), cal.band() == Band::x ? Pol::vv : p);
      const double d = degrees(std::abs(theta));
      return d >= v.incidence_low_deg && d <= v.incidence_high_deg;
    };
    const auto weight = [&](Pol p) {
      return blend_weight(
          theta,
          radians(validity(cal.band(), cal.band() == Band::x ? Pol::vv : p).incidence_low_deg));
    };
    const NodeSplit node = cal.node(theta, phi_h);
    if (!node.formed) return {};
    const int i = pol == Pol::hh ? 0 : 1;
    if (node.factors[i].fallback) return {weight(pol), weight(pol)};
    const double e_vv = in_box(Pol::vv) ? 0.0 : 1.0 + weight(Pol::vv);
    if (cal.band() == Band::x) {
      const published::Validity box = validity(Band::c, Pol::hh);
      const double w_c = blend_weight(theta, radians(box.incidence_low_deg));
      const double theta_c = std::clamp(std::abs(theta),
                                        radians(box.incidence_low_deg),
                                        radians(box.incidence_high_deg));
      const double kappa_b =
          w_c == 0.0 ? 0.0
                     : w_c * factor_condition(*cal.carrier(), theta_c, phi_h, Pol::vv).breaking;
      const Sigma0 m = cal.mean_model(Pol::vv).evaluate(theta, phi_h, Pol::vv);
      const double x = (m.bragg() + m.specular) / m.total();
      const double t = cal.total_ratio(theta, phi_h, Pol::vv) * m.total();
      const double np = node.non_polarized;
      return {(e_vv * t + np * (kappa_b + 1.0 / (1.0 - x))) / (t - np) + 1.0 / x, kappa_b};
    }
    double t[2], x[2];
    for (const Pol p : {Pol::hh, Pol::vv}) {
      const int k = p == Pol::hh ? 0 : 1;
      const Sigma0 m = cal.mean_model(p).evaluate(theta, phi_h, p);
      x[k] = (m.bragg() + m.specular) / m.total();
      t[k] = cal.total_ratio(theta, phi_h, p) * m.total();
    }
    const double e_hh = in_box(Pol::hh) ? 0.0 : 1.0 + weight(Pol::hh);
    const Sigma0 hh = cal.mean_model(Pol::hh).evaluate(theta, phi_h, Pol::hh);
    const Sigma0 vv = cal.mean_model(Pol::vv).evaluate(theta, phi_h, Pol::vv);
    const double p = (hh.bragg() + hh.specular) / (vv.bragg() + vv.specular);
    const double np = node.non_polarized;
    const double d_np = e_vv * t[1] * p / (1.0 - p) + e_hh * t[0] / (1.0 - p) +
                        (t[1] - np) * p * (1.0 / x[0] + 1.0 / x[1]) / (1.0 - p);
    const double e_pol = i == 0 ? e_hh : e_vv;
    return {(e_pol * t[i] + d_np) / (t[i] - np) + 1.0 / x[i], d_np / np + 1.0 / (1.0 - x[i])};
  }

  // The node bound of a factor: the frozen bound where kappa <= 10 (the node budget is a tenth of
  // the table budget, so a factor held to it at kappa = 10 already needs its inputs to a tenth of
  // it), and kappa/10 times it where the split amplifies its inputs more: the inputs are held to
  // the same tenth everywhere.
  inline constexpr double kWellConditioned = 10.0;
  inline double conditioned_bound(double bound, double kappa) {
    return bound * std::max(1.0, kappa / kWellConditioned);
  }

  // K for a sea state without a Calibration at hand: the level of Calibration(frequency, wind,
  // join_k, full_moments), cached per argument set (one level costs about 1000 Bragg averages).
  inline double breaking_scale(double frequency_hz,
                               double wind_speed_mps,
                               double join_k,
                               const SeaMoments& full_moments) {
    static std::mutex mutex;
    static std::map<std::array<double, 9>, double> cache;
    const std::array<double, 9> key{frequency_hz,
                                    wind_speed_mps,
                                    join_k,
                                    full_moments[0],
                                    full_moments[1],
                                    full_moments[2],
                                    full_moments[3],
                                    full_moments[4],
                                    full_moments[5]};
    {
      const std::lock_guard<std::mutex> lock(mutex);
      const auto found = cache.find(key);
      if (found != cache.end()) return found->second;
    }
    const double scale =
        Calibration(frequency_hz, wind_speed_mps, join_k, full_moments).breaking_scale();
    const std::lock_guard<std::mutex> lock(mutex);
    cache[key] = scale;
    return scale;
  }

}  // namespace sea_clutter_test::reference
