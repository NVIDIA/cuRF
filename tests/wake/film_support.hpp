// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Helpers for the wake.film checks: the film, bubble and foam fields of curf.wake.vessels
// (docs/explanation/simulation/physics/wake.md).
// - The frozen constants: the wake study's rules and the FP64 values they produced
//   (width-law fit, tau_f, the film-calibration per-ship values, T_D), each with its provenance.
// - Closed forms ported from the wake study (host FP64): the Langmuir EOS and its inverse, the
//   width law, the film content with the bubble exchange (in a form that stays exact at
//   tau_f = tau_b), the film calibration, the foam lifetime, the moving point source (K0) and the
//   slender form (a Gaussian).
// - Independent numerics: the exact age integral of a straight track, the emission-time
//   integral of the age-structured superposition on any track, the foam's nearest emitting
//   track points on any track, and the peak-relative metric.
// - Test models and plumbing: ProgramKinematics (straight, stopping, circle, hairpin and
//   serpentine tracks with the current), the ocean sea and wake creation, sampling at one time,
//   and the "film_vessel" diagnostics records.
// Expected values never come from the wake plug-in.

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

#include "wake_support.hpp"

namespace wake_film {

  namespace support = ocean_surface_test;
  using support::CheckLog;
  using wake_test::Plugins;
  using wake_test::Wake;

  inline constexpr double kPi = std::numbers::pi;
  inline constexpr double kSqrtTwoPi = 2.5066282746310002;     // sqrt(2 pi)
  inline constexpr double kFwhmPerSigma = 2.3548200450309493;  // 2 sqrt(2 ln 2)

  // ---- Frozen constants ----

  inline constexpr double kGasConstant = 8.314462618;  // J mol^-1 K^-1
  inline constexpr double kTemperatureK = 288.15;      // 15 C
  inline constexpr double kGammaInf = 8.3027e-6;       // mol m^-2: 0.20 nm^2 per molecule
  inline constexpr double kXCap = 0.99;                // x = Gamma / Gamma_inf <= 0.99
  inline constexpr double kRTGammaInf = kGasConstant * kTemperatureK * kGammaInf;  // 19.89 mN/m
  inline constexpr double kTauB = 150.0;    // s, bubble lifetime (T94)
  inline constexpr double kX0 = 0.5;        // film calibration: the peak film is half close-packed
  inline constexpr double kPhiS = 0.5;      // film calibration: bubble share of deposited film
  inline constexpr double kBetaMax = 0.64;  // random close packing
  inline constexpr double kFoamCoverage = 1.0;        // f0
  inline constexpr double kFoamWidthDivisor = 2.355;  // sigma_foam = B / 2.355 (FWHM = B)
  inline constexpr double kFoamLifetimeCap = 10.4;    // s, foam lifetime cap (CDS12)
  inline constexpr double kFoamFloor = 1e-6;          // foam below this may be zero
  // Bubbles keep their own window, the age where M_b falls to 1e-6 of
  // M_b0, tau_b ln 10^6 (capped by max_age_s); T_D bounds the film only.
  inline constexpr double kBubbleFloor = 1e-6;

  // The wake study's FP64 values
  // (examples/simulation/scenarios/maritime/wake-sar/study/params_study.py): the width-law fit
  // (kappa_e ends on its bound 0) and tau_f by the film calibration.
  inline constexpr double kWidthS0 = 1.1558542839717736;
  inline constexpr double kWidthKappaK = 0.05523630039805482;
  inline constexpr double kWidthKappaE = 0.0;
  inline constexpr double kTauF = 1671.0441043253882;  // s
  // The width law the fit approximates (RM02 sections 4.1 and 4.3): W = 2.5 B (x / L)^(1/5),
  // fitted over 20 log-spaced x in [L, 50 L]; the fit's largest |ln residual| there.
  inline constexpr double kLawBeams = 2.5;
  inline constexpr double kLawExponent = 0.2;
  inline constexpr double kFitMaxLnResidual = 0.12473722824840006;

  // The reference vessels as boxes of the wake study's length and beam
  // (reference/hull_particulars.json: trawler L 81.2, B_wl 15.68; Hobart L 147.2, B 18.6;
  // container L_pp 350, B 48.2) at their reference speeds, with the study's per-ship values for
  // each.
  struct ReferenceVessel {
    const char* name;
    double length_m, beam_m, draft_m, speed_mps;
    double m_f0_mol_m;  // film calibration, = Y_s M_b0 (phi_s = 0.5)
    double a_peak_s;    // age of the straight-track peak
    double sigma0_m, diffusivity_m2_s, foam_lifetime_s;
    // T_D at U10 3, 7 and 15 m/s on the clean-sea model, computed by the wake study's parameter
    // scripts (examples/simulation/scenarios/maritime/wake-sar/study) with tau_f 1671.0441043253882
    // s.
    double t_d_s[3];
  };
  inline constexpr std::array<ReferenceVessel, 6> kReferenceVessels{{
      {"trawler 4 m/s",
       81.2,
       15.68,
       6.5,
       4.0,
       1.576155292606726e-4,
       126.91622891142018,
       18.123795172677408,
       0.6689915952210204,
       3.404868738121494,
       {4556.916111748053, 2276.880826338286, 1449.512375556525}},
      {"trawler 7 m/s",
       81.2,
       15.68,
       6.5,
       7.0,
       1.74280033420505e-4,
       81.03510112551177,
       18.123795172677408,
       1.1707352916367855,
       1.9456392789265682,
       {4319.19379296396, 2082.7908063978084, 1290.9843836676484}},
      {"Hobart 8 m/s",
       147.2,
       18.6,
       5.17,
       8.0,
       1.9016581431363947e-4,
       119.53040161787396,
       21.49888968187499,
       1.0385625263973395,
       2.019469340850121,
       {4514.592640226198, 2242.378358104917, 1421.331285210516}},
      {"Hobart 15 m/s",
       147.2,
       18.6,
       5.17,
       15.0,
       2.1306114389398157e-4,
       64.28128976633336,
       21.49888968187499,
       1.9473047369950116,
       1.0770503151200643,
       {4247.477853544236, 2024.1294687667203, 1243.0786392707746}},
      {"container 8 m/s",
       350.0,
       48.2,
       14.5,
       8.0,
       4.3204159447791555e-4,
       178.72321270865163,
       55.71217648743949,
       2.9331927436977576,
       5.233248506934184,
       {4903.8928693706075, 2558.1091547294927, 1678.7982315560541}},
      {"container 12 m/s",
       350.0,
       48.2,
       14.5,
       12.0,
       4.5703960460638586e-4,
       152.5728812452192,
       55.71217648743949,
       4.399789115546636,
       3.488832337956123,
       {4716.940190089854, 2407.012552444644, 1555.744033639609}},
  }};
  inline constexpr std::array<double, 3> kFadeWinds{3.0, 7.0, 15.0};
  inline constexpr std::size_t kTrawler4 = 0, kHobart8 = 2, kHobart15 = 3, kContainer8 = 4;

  // ---- Closed forms ----

  // Langmuir EOS: E = R T Gamma_inf x / (1 - x), x = min(Gamma / Gamma_inf, 0.99).
  inline double eos_modulus(double gamma) {
    const double x = std::min(gamma / kGammaInf, kXCap);
    return kRTGammaInf * x / (1.0 - x);
  }
  // Its inverse below the cap: x = E / (R T Gamma_inf + E).
  inline double eos_fraction(double modulus) { return modulus / (kRTGammaInf + modulus); }
  inline double gamma_from_modulus(double modulus) { return kGammaInf * eos_fraction(modulus); }
  inline double cap_modulus() { return kRTGammaInf * kXCap / (1.0 - kXCap); }

  // sigma(a) = sqrt(sigma0^2 + 2 K a) + w_e a.
  struct Width {
    double sigma0_m = 0.0, diffusivity_m2_s = 0.0, entrainment_m_s = 0.0;
    double operator()(double age_s) const {
      return std::sqrt(sigma0_m * sigma0_m + 2.0 * diffusivity_m2_s * age_s) +
             entrainment_m_s * age_s;
    }
  };

  // The width rule at a water-relative speed U: sigma0 = s0 B, K = kK U B^2 / L,
  // w_e = ke U B / L.
  inline Width rule_width(double length_m, double beam_m, double speed_mps) {
    return {kWidthS0 * beam_m,
            kWidthKappaK * speed_mps * beam_m * beam_m / length_m,
            kWidthKappaE * speed_mps * beam_m / length_m};
  }

  // The film exchange: the term per unit Y_s M_b0, (e^(-a/tau_b) - e^(-a/tau_f)) / (tau_b/tau_f -
  // 1), written as e^(-a/tau_f) expm1(-a d) / (-tau_b d), d = 1/tau_b - 1/tau_f, so it stays exact
  // as tau_f -> tau_b, where it is (a / tau_b) e^(-a / tau_b).
  inline double exchange_shape(double age_s, double tau_f, double tau_b) {
    const double d = 1.0 / tau_b - 1.0 / tau_f;
    if (d == 0.0) return age_s / tau_b * std::exp(-age_s / tau_b);
    return std::exp(-age_s / tau_f) * std::expm1(-age_s * d) / (-tau_b * d);
  }

  // Per unit track length: film M_f(a) (mol/m) and bubbles M_b(a) (m).
  struct Contents {
    double m_f0 = 0.0;      // mol/m
    double exchange = 0.0;  // Y_s M_b0, mol/m
    double tau_f = kTauF;
    double m_b0 = 0.0;  // m
    double tau_b = kTauB;
    double film(double age_s) const {
      return m_f0 * std::exp(-age_s / tau_f) + exchange * exchange_shape(age_s, tau_f, tau_b);
    }
    double bubbles(double age_s) const { return m_b0 * std::exp(-age_s / tau_b); }
  };

  // The foam lifetime at a water-relative emission speed U: min(2B / (U ln 10), 10.4 s).
  inline double rule_foam_lifetime(double beam_m, double speed_mps) {
    if (!(speed_mps > 0.0)) return kFoamLifetimeCap;
    return std::min(2.0 * beam_m / (speed_mps * std::log(10.0)), kFoamLifetimeCap);
  }
  inline double rule_foam_width(double beam_m) { return beam_m / kFoamWidthDivisor; }

  // The maximum of fn over a >= 0: a = 0 and 6001 log-spaced ages in [1e-3, top], then a golden
  // section between the best node's neighbors (as the wake study's _calibration).
  struct Maximum {
    double age_s = 0.0, value = 0.0;
  };
  template <typename Function>
  Maximum maximize_over_age(const Function& fn, double top_s) {
    std::vector<double> ages{0.0};
    for (int i = 0; i <= 6000; ++i)
      ages.push_back(std::pow(10.0, -3.0 + (std::log10(top_s) + 3.0) * i / 6000.0));
    std::size_t best = 0;
    for (std::size_t i = 1; i < ages.size(); ++i)
      if (fn(ages[i]) > fn(ages[best])) best = i;
    Maximum result{ages[best], fn(ages[best])};
    if (best == 0 || best + 1 == ages.size()) return result;
    const double ratio = 0.5 * (std::sqrt(5.0) - 1.0);
    double a = ages[best - 1], b = ages[best + 1];
    double c = b - ratio * (b - a), d = a + ratio * (b - a);
    double fc = fn(c), fd = fn(d);
    for (int i = 0; i < 300 && (b - a) > 1e-13 * b; ++i) {
      if (fc > fd) {
        b = d;
        d = c;
        fd = fc;
        c = b - ratio * (b - a);
        fc = fn(c);
      } else {
        a = c;
        c = d;
        fc = fd;
        d = a + ratio * (b - a);
        fd = fn(d);
      }
    }
    const double age = 0.5 * (a + b);
    if (fn(age) > result.value) result = {age, fn(age)};
    return result;
  }

  // The film calibration: M_f0 = (1 - phi_s) S and Y_s M_b0 = phi_s S, with S such that the maximum
  // over age of the straight-track peak M_f(a) / (sqrt(2 pi) sigma(a)) is x0 Gamma_inf.
  struct Calibration {
    double m_f0 = 0.0, exchange = 0.0, a_peak_s = 0.0;
  };
  inline Calibration film_calibration(const Width& width, double tau_f, double tau_b) {
    const auto shape = [&](double age) {
      return ((1.0 - kPhiS) * std::exp(-age / tau_f) + kPhiS * exchange_shape(age, tau_f, tau_b)) /
             (kSqrtTwoPi * width(age));
    };
    const Maximum peak = maximize_over_age(shape, 50.0 * std::max(tau_f, tau_b));
    const double scale = kX0 * kGammaInf / peak.value;
    return {(1.0 - kPhiS) * scale, kPhiS * scale, peak.age_s};
  }

  // The maximum over age of the straight-track peak x = M_f(a) / (sqrt(2 pi) sigma(a) Gamma_inf).
  inline Maximum peak_film_fraction(const Width& width, const Contents& contents) {
    return maximize_over_age(
        [&](double age) { return contents.film(age) / (kSqrtTwoPi * width(age) * kGammaInf); },
        50.0 * std::max(contents.tau_f, contents.tau_b));
  }

  // The default contents of a ship at speed U (the width rule and the film calibration), with the
  // given M_b0.
  inline Contents rule_contents(double length_m, double beam_m, double speed_mps, double m_b0) {
    const Calibration calibration =
        film_calibration(rule_width(length_m, beam_m, speed_mps), kTauF, kTauB);
    return {calibration.m_f0, calibration.exchange, kTauF, m_b0, kTauB};
  }

  // e^z K0(z) = int_0^inf exp(-z (cosh t - 1)) dt, z > 0 (cosh t - 1 = 2 sinh^2(t/2)).
  inline double k0_scaled(double z) {
    const double end = std::acosh(1.0 + 80.0 / z);
    const auto integrand = [z](double t) {
      const double half = std::sinh(0.5 * t);
      return std::exp(-2.0 * z * half * half);
    };
    std::vector<double> breakpoints;
    for (int i = 0; i <= 32; ++i) breakpoints.push_back(end * i / 32.0);
    return support::integrate(integrand, breakpoints, 1e-13).value;
  }

  // The moving point source: C = (q / 2 pi K) exp(-U xi / 2K) K0(lambda r), lambda^2 = U^2/(4K^2) +
  // 1/(K tau), ship frame xi = x - U t (stern at 0, wake at xi < 0), rate q per second.
  inline double point_source_field(double xi,
                                   double y,
                                   double speed,
                                   double diffusivity,
                                   double tau,
                                   double rate) {
    const double lambda =
        std::sqrt(speed * speed / (4.0 * diffusivity * diffusivity) + 1.0 / (diffusivity * tau));
    const double r = std::hypot(xi, y);
    return rate / (2.0 * kPi * diffusivity) * k0_scaled(lambda * r) *
           std::exp(-lambda * r - speed * xi / (2.0 * diffusivity));
  }

  // The point source with sigma0 > 0 (the schema requires initial_width_m > 0): sigma^2 = 2K(a +
  // a0), a0 = sigma0^2/(2K), so the field is exactly e^(a0/tau) C(xi - U a0) up to the elements
  // younger than a0, which lie within sigma0 of the stern and do not reach the sample points.
  inline double point_source_shifted(double xi,
                                     double y,
                                     double speed,
                                     double diffusivity,
                                     double tau,
                                     double content0,
                                     double sigma0) {
    const double a0 = sigma0 * sigma0 / (2.0 * diffusivity);
    return std::exp(a0 / tau) *
           point_source_field(xi - speed * a0, y, speed, diffusivity, tau, speed * content0);
  }

  // The slender form: content(a) (2 pi sigma^2)^(-1/2) exp(-y^2 / (2 sigma^2)).
  inline double slender_field(double y, double sigma, double content) {
    return content * std::exp(-y * y / (2.0 * sigma * sigma)) / (kSqrtTwoPi * sigma);
  }

  // The exact straight-track superposition at ship-frame (xi, y), no current in the ship frame:
  // int_0^H content(a) U G_sigma(a)(xi + U a, y) da, adaptively (as the wake study's
  // age_integral, window +-15 sigma / U about a_p = -xi / U).
  inline double straight_age_integral(double xi,
                                      double y,
                                      double speed,
                                      const Width& width,
                                      const std::function<double(double)>& content,
                                      double history_s) {
    const double a_p = std::max(0.0, -xi / speed);
    const double reach = 15.0 * width(a_p) / speed;
    const double lo = std::max(0.0, a_p - reach), hi = std::min(history_s, a_p + reach);
    if (!(hi > lo)) return 0.0;
    const auto integrand = [&](double age) {
      const double sigma = width(age);
      const double along = xi + speed * age;
      return content(age) * speed * std::exp(-(along * along + y * y) / (2.0 * sigma * sigma)) /
             (2.0 * kPi * sigma * sigma);
    };
    std::vector<double> breakpoints{lo};
    if (a_p > lo && a_p < hi) breakpoints.push_back(a_p);
    breakpoints.push_back(hi);
    return support::integrate(integrand, breakpoints, 1e-11, 0.0, 4000).value;
  }

  // The peak-relative metric: max |F_num - F_ref| / max F_ref over the masked points with
  // F_ref >= 1e-2 max F_ref; NaN wins.
  inline double peak_relative_metric(const std::vector<double>& numeric,
                                     const std::vector<double>& reference,
                                     const std::vector<char>& mask) {
    double peak = 0.0;
    for (std::size_t i = 0; i < reference.size(); ++i)
      if (mask[i] != 0) peak = std::max(peak, reference[i]);
    double worst = 0.0;
    for (std::size_t i = 0; i < reference.size(); ++i)
      if (mask[i] != 0 && reference[i] >= 1e-2 * peak)
        worst = support::worst_of(worst, std::abs(numeric[i] - reference[i]) / peak);
    return peak > 0.0 ? worst : std::numeric_limits<double>::quiet_NaN();
  }

  // ---- Tracks ----

  struct Current {
    double x = 0.0, y = 0.0;
  };

  // The base track's reference point (the hull mesh origin) at t seconds since the collection
  // epoch: scene position, ground velocity, heading of the bow (x body axis), heading rate.
  struct TrackState {
    double x = 0.0, y = 0.0, vx = 0.0, vy = 0.0, heading = 0.0, heading_rate = 0.0;
  };
  using TrackFunction = std::function<TrackState(double)>;

  // Water speed `speed` along a fixed heading, plus the current; at (x0, y0) at t = 0.
  inline TrackFunction straight_track(double speed,
                                      double heading,
                                      Current current,
                                      double x0,
                                      double y0) {
    return [=](double t) {
      const double vx = speed * std::cos(heading) + current.x;
      const double vy = speed * std::sin(heading) + current.y;
      return TrackState{x0 + vx * t, y0 + vy * t, vx, vy, heading, 0.0};
    };
  }

  // Water speed `speed` until t_brake, falling linearly to 0 at t_stop (t_stop == t_brake: an
  // instant stop), 0 after; fixed heading; the ship drifts with the current throughout.
  inline TrackFunction stopping_track(double speed,
                                      double heading,
                                      Current current,
                                      double t_brake,
                                      double t_stop,
                                      double x0,
                                      double y0) {
    return [=](double t) {
      double distance = 0.0, water_speed = 0.0;
      if (t <= t_brake) {
        distance = speed * t;
        water_speed = speed;
      } else if (t < t_stop) {
        const double since = t - t_brake, span = t_stop - t_brake;
        distance = speed * t_brake + speed * since - speed * since * since / (2.0 * span);
        water_speed = speed * (1.0 - since / span);
      } else {
        distance = speed * t_brake + 0.5 * speed * (t_stop - t_brake);
      }
      const double ex = std::cos(heading), ey = std::sin(heading);
      return TrackState{x0 + distance * ex + current.x * t,
                        y0 + distance * ey + current.y * t,
                        water_speed * ex + current.x,
                        water_speed * ey + current.y,
                        heading,
                        0.0};
    };
  }

  // Counterclockwise water-frame circle of radius R about (cx, cy) at water speed U; at angle 0
  // at t = 0.
  inline TrackFunction circle_track(double radius,
                                    double speed,
                                    double cx,
                                    double cy,
                                    Current current) {
    const double rate = speed / radius;
    return [=](double t) {
      const double angle = rate * t;
      return TrackState{cx + radius * std::cos(angle) + current.x * t,
                        cy + radius * std::sin(angle) + current.y * t,
                        -speed * std::sin(angle) + current.x,
                        speed * std::cos(angle) + current.y,
                        angle + 0.5 * kPi,
                        rate};
    };
  }

  // +x along y = 0 until t = 0, a left half circle of radius r about (0, r) for pi r / U
  // seconds, then -x along y = 2r (no current).
  inline TrackFunction hairpin_track(double speed, double radius) {
    const double turn = kPi * radius / speed, rate = speed / radius;
    return [=](double t) {
      if (t <= 0.0) return TrackState{speed * t, 0.0, speed, 0.0, 0.0, 0.0};
      if (t < turn) {
        const double angle = -0.5 * kPi + rate * t;
        return TrackState{radius * std::cos(angle),
                          radius + radius * std::sin(angle),
                          -speed * std::sin(angle),
                          speed * std::cos(angle),
                          angle + 0.5 * kPi,
                          rate};
      }
      return TrackState{-speed * (t - turn), 2.0 * radius, -speed, 0.0, kPi, 0.0};
    };
  }

  // Heading A sin(2 pi t / P) at water speed U, plus the current; at the origin at t = 0. The
  // position integrates U e(psi) exactly per period (P J0(A) along x, 0 across) and adaptively
  // over the remainder.
  inline TrackFunction serpentine_track(double speed,
                                        double amplitude_rad,
                                        double period_s,
                                        Current current) {
    const double rate = 2.0 * kPi / period_s;
    const auto along = [=](double t) { return std::cos(amplitude_rad * std::sin(rate * t)); };
    const auto across = [=](double t) { return std::sin(amplitude_rad * std::sin(rate * t)); };
    std::vector<double> period_breaks;
    for (int k = 0; k <= 8; ++k) period_breaks.push_back(period_s * k / 8.0);
    const double mean = support::integrate(along, period_breaks, 1e-14, 1e-15).value / period_s;
    return [=](double t) {
      const double periods = std::floor(t / period_s);
      const double rest = t - periods * period_s;
      double ix = 0.0, iy = 0.0;
      if (rest > 0.0) {
        std::vector<double> breaks;
        for (int k = 0; k < 8 && period_s * k / 8.0 < rest; ++k)
          breaks.push_back(period_s * k / 8.0);
        breaks.push_back(rest);
        ix = support::integrate(along, breaks, 1e-14, 1e-15 * period_s).value;
        iy = support::integrate(across, breaks, 1e-14, 1e-15 * period_s).value;
      }
      const double heading = amplitude_rad * std::sin(rate * t);
      return TrackState{speed * (periods * period_s * mean + ix) + current.x * t,
                        speed * iy + current.y * t,
                        speed * std::cos(heading) + current.x,
                        speed * std::sin(heading) + current.y,
                        heading,
                        amplitude_rad * rate * std::cos(rate * t)};
    };
  }

  // The stern point (x_stern = -L/2 on the centerline of a centered box) and the water-relative
  // speed of the base track.
  inline std::array<double, 2> stern_of(const TrackState& state, double length_m) {
    return {state.x - 0.5 * length_m * std::cos(state.heading),
            state.y - 0.5 * length_m * std::sin(state.heading)};
  }
  inline double water_speed(const TrackState& state, Current current) {
    return std::hypot(state.vx - current.x, state.vy - current.y);
  }

  // An IKinematics that follows a TrackFunction (z = 0, yaw only), covering all time.
  class ProgramKinematics final : public curf::IKinematics {
   public:
    ProgramKinematics(std::uint64_t entity, TrackFunction track)
        : entity_(entity), track_(std::move(track)) {}

    curf::ModelInfo info() const noexcept override {
      return {"wake_test.program_kinematics",
              "IKinematics",
              1,
              0,
              0,
              curf::ReusePolicy::immutable_model};
    }
    curf::Status prepare(const curf::RunContext&) noexcept override { return curf::success(); }
    std::uint64_t entity_id() const noexcept override { return entity_; }

    curf::Status pose(curf::Epoch epoch,
                      const curf::TensorView& t_s,
                      curf::TensorView pos,
                      curf::TensorView vel,
                      curf::TensorView attitude,
                      curf::TensorView angular_velocity) const noexcept override {
      try {
        std::vector<double> times;
        curf::Status status = wake_test::read_f64(t_s, times);
        if (!curf::is_ok(status)) return status;
        const std::size_t n = times.size();
        std::vector<double> p(3 * n, 0.0), v(3 * n, 0.0), q(4 * n, 0.0), w(3 * n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
          const TrackState state = track_(wake_test::seconds_since_collection(epoch, times[i]));
          p[3 * i] = state.x;
          p[3 * i + 1] = state.y;
          v[3 * i] = state.vx;
          v[3 * i + 1] = state.vy;
          q[4 * i] = std::cos(0.5 * state.heading);
          q[4 * i + 3] = std::sin(0.5 * state.heading);
          w[3 * i + 2] = state.heading_rate;
        }
        status = wake_test::put(pos, p);
        if (curf::is_ok(status)) status = wake_test::put(vel, v);
        if (curf::is_ok(status)) status = wake_test::put(attitude, q);
        if (curf::is_ok(status)) status = wake_test::put(angular_velocity, w);
        return status;
      } catch (...) {
        return curf::failure(curf::StatusCode::internal, "program kinematics: exception");
      }
    }

    TrackState state(double t) const { return track_(t); }
    const TrackFunction& track() const { return track_; }

   private:
    std::uint64_t entity_;
    TrackFunction track_;
  };

  // A box hull on a program track: the kinematics and the mesh (FakeMesh, centered box).
  struct Ship {
    double length_m, beam_m, draft_m;
    std::unique_ptr<ProgramKinematics> kinematics;
    std::unique_ptr<wake_test::FakeMesh> mesh;

    Ship(std::int64_t mesh_id, double length, double beam, double draft, TrackFunction track)
        : length_m(length), beam_m(beam), draft_m(draft) {
      kinematics = std::make_unique<ProgramKinematics>(static_cast<std::uint64_t>(mesh_id) + 100,
                                                       std::move(track));
      mesh = std::make_unique<wake_test::FakeMesh>(mesh_id,
                                                   kinematics.get(),
                                                   length,
                                                   beam,
                                                   draft,
                                                   4.0);
    }
    TrackState state(double t) const { return kinematics->state(t); }
    std::array<double, 2> stern(double t) const { return stern_of(state(t), length_m); }
    // The water-frame center at time t of the element emitted at tau.
    std::array<double, 2> center(double tau, double t, Current current) const {
      const std::array<double, 2> at = stern(tau);
      return {at[0] + current.x * (t - tau), at[1] + current.y * (t - tau)};
    }
  };

  // ---- Independent numerics on any track ----

  // The age-structured superposition at scene (x, y) and time t:
  // int_0^H content(a) U_w(t - a) G_sigma(a)(x - c(t - a, t)) da, by adaptive quadrature with
  // breakpoints every step_s. The parameters are constant along the track (overrides).
  inline double film_on_track(const Ship& ship,
                              Current current,
                              double x,
                              double y,
                              double t,
                              double history_s,
                              const Width& width,
                              const std::function<double(double)>& content,
                              double step_s,
                              double absolute_tolerance) {
    const auto integrand = [&](double age) {
      const double tau = t - age;
      const TrackState state = ship.state(tau);
      const double speed = water_speed(state, current);
      if (!(speed > 0.0)) return 0.0;
      const std::array<double, 2> at = stern_of(state, ship.length_m);
      const double dx = x - (at[0] + current.x * age), dy = y - (at[1] + current.y * age);
      const double sigma = width(age);
      return content(age) * speed * std::exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma)) /
             (2.0 * kPi * sigma * sigma);
    };
    std::vector<double> breakpoints;
    for (double age = 0.0; age < history_s; age += step_s) breakpoints.push_back(age);
    breakpoints.push_back(history_s);
    return support::integrate(integrand, breakpoints, 1e-10, absolute_tolerance, 40000).value;
  }

  // The stern foam at scene (x, y) and time t (the foam-lifetime rule): the maximum,
  // over the local minima in emission time tau of the water-frame distance d(tau) from (x, y) to
  // the emitting track points (water speed > 0) of the last scan_s seconds (history ends count),
  // of f0 exp(-a / tau_foam(U_w(tau))) exp(-d^2 / (2 sigma_foam^2)). A dense scan at dt, each
  // minimum refined by a golden section. nearest_only returns the value at the global minimum.
  struct FoamReference {
    double value = 0.0;         // maximum over the local minima
    double nearest_only = 0.0;  // at the nearest emitting point only
  };
  inline FoamReference foam_on_track(const Ship& ship,
                                     Current current,
                                     double x,
                                     double y,
                                     double t,
                                     double scan_s,
                                     double dt,
                                     double coverage,
                                     double width_m,
                                     const std::function<double(double)>& lifetime_of_speed) {
    const auto distance = [&](double tau, double& speed) {
      const TrackState state = ship.state(tau);
      speed = water_speed(state, current);
      const std::array<double, 2> at = stern_of(state, ship.length_m);
      return std::hypot(x - (at[0] + current.x * (t - tau)), y - (at[1] + current.y * (t - tau)));
    };
    const auto value_at = [&](double tau) {
      double speed = 0.0;
      const double d = distance(tau, speed);
      return coverage * std::exp(-(t - tau) / lifetime_of_speed(speed)) *
             std::exp(-d * d / (2.0 * width_m * width_m));
    };
    const int count = static_cast<int>(scan_s / dt) + 1;
    std::vector<double> d(count);
    std::vector<char> emitting(count);
    for (int k = 0; k < count; ++k) {
      double speed = 0.0;
      d[k] = distance(t - k * dt, speed);
      emitting[k] = speed > 0.0 ? 1 : 0;
    }
    FoamReference result;
    double nearest = std::numeric_limits<double>::infinity();
    const double infinity = std::numeric_limits<double>::infinity();
    for (int k = 0; k < count; ++k) {
      if (emitting[k] == 0) continue;
      const double younger = (k > 0 && emitting[k - 1] != 0) ? d[k - 1] : infinity;
      const double older = (k + 1 < count && emitting[k + 1] != 0) ? d[k + 1] : infinity;
      if (!(d[k] <= younger && d[k] <= older)) continue;
      // Refine on [tau_k - dt, tau_k + dt] within the emitting samples.
      double lo = t - k * dt - (older < infinity ? dt : 0.0);
      double hi = t - k * dt + (younger < infinity ? dt : 0.0);
      double best_tau = t - k * dt;
      if (hi > lo) {
        const double ratio = 0.5 * (std::sqrt(5.0) - 1.0);
        double speed = 0.0;
        double c = hi - ratio * (hi - lo), e = lo + ratio * (hi - lo);
        double dc = distance(c, speed), de = distance(e, speed);
        for (int i = 0; i < 100 && hi - lo > 1e-9; ++i) {
          if (dc < de) {
            hi = e;
            e = c;
            de = dc;
            c = hi - ratio * (hi - lo);
            dc = distance(c, speed);
          } else {
            lo = c;
            c = e;
            dc = de;
            e = lo + ratio * (hi - lo);
            de = distance(e, speed);
          }
        }
        const double middle = 0.5 * (lo + hi);
        if (distance(middle, speed) < d[k] && speed > 0.0) best_tau = middle;
      }
      double speed = 0.0;
      const double minimum = distance(best_tau, speed);
      const double value = value_at(best_tau);
      result.value = std::max(result.value, value);
      if (minimum < nearest || (minimum == nearest && value > result.nearest_only)) {
        nearest = minimum;
        result.nearest_only = value;
      }
    }
    return result;
  }

  // ---- The base sea, the wake model and sampling ----

  inline constexpr std::uint32_t kFilm = curf::kEnvFilmElasticity;
  inline constexpr std::uint32_t kBubbles = curf::kEnvBubbleFraction;
  inline constexpr std::uint32_t kFoam = curf::kEnvFoamCoverage;
  inline constexpr std::uint32_t kFilmBits = kFilm | kBubbles | kFoam;
  inline constexpr std::int64_t kChunk = 32768;  // points per sample() call in the box sums

  // The receive span of FakeTimeline windows: 16 samples from 10 us at 10 ns.
  inline constexpr double kReceiveSpan_s = 1e-5 + 16.0 * 1e-8;

  struct SeaSettings {
    Current current{};
    double wind_mps = 8.0;
  };

  // The base ocean sea with the given current and U10.
  inline std::string film_sea_yaml(const SeaSettings& settings) {
    return "epoch_gps_ns: 1300000000000000000\n"
           "seed: 7\n"
           "sea_state: 3\n"
           "direction_deg: 30.0\n"
           "current_mps: [" +
           support::yaml_real(settings.current.x) + ", " + support::yaml_real(settings.current.y) +
           "]\n"
           "choppiness: 1.0\n"
           "mean_level_m: 0.0\n"
           "overrides: {wind_speed_mps: " +
           support::yaml_real(settings.wind_mps) +
           "}\n"
           "region: {center_m: [0.0, 0.0], extent_m: [64.0, 64.0], spacing_m: 1.0}\n"
           "cascade: []\n"
           "second_order: {enabled: false, rank: 8}\n";
  }

  // Per-vessel overrides, written only when set.
  struct VesselOverrides {
    std::int64_t mesh_id = 0;
    std::optional<double> initial_width_m, diffusivity_m2_s, entrainment_m_s, film_source_mol_m,
        film_yield_mol_m2, film_lifetime_s, bubble_source_m, bubble_lifetime_s, foam_coverage,
        foam_width_m, foam_lifetime_s;

    std::string yaml() const {
      std::string text = "{mesh_id: " + std::to_string(mesh_id);
      const auto add = [&](const char* key, const std::optional<double>& value) {
        if (value) text += std::string(", ") + key + ": " + support::yaml_real(*value);
      };
      add("initial_width_m", initial_width_m);
      add("diffusivity_m2_s", diffusivity_m2_s);
      add("entrainment_m_s", entrainment_m_s);
      add("film_source_mol_m", film_source_mol_m);
      add("film_yield_mol_m2", film_yield_mol_m2);
      add("film_lifetime_s", film_lifetime_s);
      add("bubble_source_m", bubble_source_m);
      add("bubble_lifetime_s", bubble_lifetime_s);
      add("foam_coverage", foam_coverage);
      add("foam_width_m", foam_width_m);
      add("foam_lifetime_s", foam_lifetime_s);
      return text + "}";
    }
  };

  // The wake parameters: Kelvin off except in kelvin_horizon (the Kelvin field has its own
  // checks).
  struct FilmParams {
    bool kelvin = false;  // the Kelvin component; on only in kelvin_horizon
    bool film = true, bubbles = false, foam = false;
    std::optional<double> max_age_s;
    std::optional<double> fade_threshold_db;
    bool diagnostics = false;
    std::string evaluation;  // extra YAML lines (evaluation, frozen_epoch_gps_ns, Kelvin keys)
    std::vector<VesselOverrides> vessels;
  };

  inline std::string film_yaml(const FilmParams& params) {
    std::string yaml = "components: {kelvin: " + wake_test::flag(params.kelvin) +
                       ", film: " + wake_test::flag(params.film) +
                       ", bubbles: " + wake_test::flag(params.bubbles) +
                       ", foam: " + wake_test::flag(params.foam) + "}\n";
    if (params.max_age_s) yaml += "max_age_s: " + support::yaml_real(*params.max_age_s) + "\n";
    if (params.fade_threshold_db)
      yaml += "fade_threshold_db: " + support::yaml_real(*params.fade_threshold_db) + "\n";
    yaml += "diagnostics: " + wake_test::flag(params.diagnostics) + "\n";
    yaml += params.evaluation;
    if (!params.vessels.empty()) {
      yaml += "vessels: [";
      for (std::size_t i = 0; i < params.vessels.size(); ++i)
        yaml += (i == 0 ? "" : ", ") + params.vessels[i].yaml();
      yaml += "]\n";
    }
    return yaml;
  }

  struct BaseSea {
    support::CreatedModel model;
    curf::IEnvironmentModel* environment = nullptr;
    curf::IModel* object() const { return model.handle.object; }
  };

  // The capacity a wake is reserved with: every field it provides, a scene-frame box.
  struct Reserve {
    std::int64_t max_points = 4096;
    std::int32_t max_times = 16;
    double box[4] = {-2.0e5, -2.0e5, 2.0e5, 2.0e5};  // min x, min y, max x, max y
    double time_before_s = 0.0;                      // EnvSampleCapacity's time reach
    double time_after_s = 0.0;
    curf::EnvSampleCapacity capacity(std::uint32_t fields) const {
      curf::EnvSampleCapacity result =
          wake_test::capacity_box(max_points, max_times, fields, box[0], box[1], box[2], box[3]);
      result.time_before_s = time_before_s;
      result.time_after_s = time_after_s;
      return result;
    }
  };

  class FilmFixture {
   public:
    Plugins plugins;
    support::ModelRuntime runtime;
    wake_test::CompleteContext context;

    bool start(CheckLog& log, const std::string& ocean_plugin, const std::string& wake_plugin) {
      return plugins.load(log, ocean_plugin) && plugins.load(log, wake_plugin) &&
             runtime.create(log);
    }

    // A prepared and reserved curf.ocean_surface.sea; owned by the fixture.
    BaseSea* sea(CheckLog& log, const SeaSettings& settings) {
      auto sea = std::make_unique<BaseSea>();
      if (!wake_test::create(log,
                             plugins,
                             wake_test::kOceanSea,
                             film_sea_yaml(settings),
                             sea->model))
        return nullptr;
      sea->environment = sea->model.environment();
      if (!log.is_true("the base sea is an IEnvironmentModel", sea->environment != nullptr) ||
          !log.status_ok("prepare the base sea", sea->environment->prepare(context.run(runtime))) ||
          !runtime.lease_workspace(log, *sea->environment) ||
          !support::reserve_samples(log,
                                    *sea->environment,
                                    runtime,
                                    {64, 8, sea->environment->fields()}))
        return nullptr;
      seas_.push_back(std::move(sea));
      return seas_.back().get();
    }

    curf::Status prepare(Wake& wake) { return wake.environment->prepare(context.run(runtime)); }

    // Create, bind, prepare, lease and reserve a wake; false (logged) at the first failure.
    bool ready(CheckLog& log,
               Wake& wake,
               BaseSea& sea,
               const std::string& yaml,
               const std::vector<curf::IModel*>& vessels,
               curf::IModel* timeline,
               const Reserve& reserve = {}) {
      if (!wake.create_yaml(log, plugins, yaml)) {
        log.note("wake YAML:\n" + yaml);
        return false;
      }
      return log.status_ok("bind the wake", wake.bind(plugins, sea.object(), vessels, timeline)) &&
             log.status_ok("prepare the wake", prepare(wake)) &&
             runtime.lease_workspace(log, *wake.environment) &&
             log.status_ok(
                 "reserve the wake",
                 wake.environment->reserve_samples(reserve.capacity(wake.environment->fields()),
                                                   runtime.context())) &&
             support::cuda_ok(log,
                              "synchronize after reserve",
                              cudaStreamSynchronize(runtime.stream()));
    }

   private:
    std::vector<std::unique_ptr<BaseSea>> seas_;
  };

  // Scene points as an f64 anchor plus f32 offsets; position() is the exact FP64 point sampled.
  struct ScenePoints {
    double anchor_x = 0.0, anchor_y = 0.0;
    std::vector<std::array<float, 2>> offsets;

    void add(double x, double y) {
      offsets.push_back({static_cast<float>(x - anchor_x), static_cast<float>(y - anchor_y)});
    }
    std::array<double, 2> position(std::size_t i) const {
      return {anchor_x + static_cast<double>(offsets[i][0]),
              anchor_y + static_cast<double>(offsets[i][1])};
    }
    std::size_t size() const { return offsets.size(); }
  };

  // sample() of `mask` at every point at one time t (s since the collection epoch), in calls
  // of at most `chunk` points; out is [N, columns] on the host.
  inline bool sample_at(CheckLog& log,
                        const curf::IEnvironmentModel& model,
                        support::ModelRuntime& runtime,
                        std::uint32_t mask,
                        const ScenePoints& points,
                        double t,
                        std::vector<float>& out,
                        const curf::EnvSampleOptions& options = {},
                        std::int64_t chunk = kChunk) {
    const int columns = wake_test::mask_columns(mask);
    out.clear();
    out.reserve(points.size() * static_cast<std::size_t>(columns));
    for (std::size_t first = 0; first < points.size(); first += static_cast<std::size_t>(chunk)) {
      const std::size_t last = std::min(points.size(), first + static_cast<std::size_t>(chunk));
      wake_test::Query query;
      query.points.anchor = {points.anchor_x, points.anchor_y, 0.0};
      for (std::size_t i = first; i < last; ++i)
        query.points.points.push_back({points.offsets[i][0], points.offsets[i][1], 0.0F});
      query.table.times_s = {t};
      query.table.index.assign(last - first, 0u);
      query.invalid.assign(last - first, false);
      std::vector<float> part;
      const curf::Status status = wake_test::sample_into(log,
                                                         model,
                                                         runtime,
                                                         mask,
                                                         query,
                                                         curf::Epoch{wake_test::kCollectionEpochNs},
                                                         options,
                                                         part);
      if (!curf::is_ok(status)) {
        log.status_ok("sample " + std::to_string(last - first) + " points at t " +
                          support::format(t, 12) + " s",
                      status);
        return false;
      }
      out.insert(out.end(), part.begin(), part.end());
    }
    return true;
  }

  // Column `column` of [N, columns] as doubles.
  inline std::vector<double> column_of(const std::vector<float>& values, int columns, int column) {
    std::vector<double> result(values.size() / static_cast<std::size_t>(columns));
    for (std::size_t i = 0; i < result.size(); ++i)
      result[i] = static_cast<double>(
          values[i * static_cast<std::size_t>(columns) + static_cast<std::size_t>(column)]);
    return result;
  }

  inline std::vector<double> film_gamma(const std::vector<double>& modulus) {
    std::vector<double> result(modulus.size());
    for (std::size_t i = 0; i < modulus.size(); ++i) result[i] = gamma_from_modulus(modulus[i]);
    return result;
  }

  // ---- "film_vessel" diagnostics records ----

  inline std::vector<std::string> diagnostics_records(const std::string& text,
                                                      const std::string& event) {
    std::vector<std::string> records;
    std::size_t start = 0;
    const std::string want = "\"" + event + "\"";
    while (start < text.size()) {
      std::size_t stop = text.find('\n', start);
      if (stop == std::string::npos) stop = text.size();
      const std::string line = text.substr(start, stop - start);
      start = stop + 1;
      const std::size_t prefix = line.find(wake_test::kDiagnosticsLine);
      if (prefix == std::string::npos) continue;
      const std::string record = line.substr(prefix + std::strlen(wake_test::kDiagnosticsLine));
      const std::size_t at = wake_test::json_value(record, "event");
      if (at != std::string::npos && record.compare(at, want.size(), want) == 0)
        records.push_back(record);
    }
    return records;
  }

  // A number, or nullopt for JSON null, a missing key or text that is not a number.
  inline std::optional<double> json_number(const std::string& record, const std::string& key) {
    const std::size_t at = wake_test::json_value(record, key);
    if (at == std::string::npos || record.compare(at, 4, "null") == 0) return std::nullopt;
    const char* begin = record.c_str() + at;
    char* end = nullptr;
    const double value = std::strtod(begin, &end);
    if (end == begin) return std::nullopt;
    return value;
  }

  inline bool json_null(const std::string& record, const std::string& key) {
    const std::size_t at = wake_test::json_value(record, key);
    return at != std::string::npos && record.compare(at, 4, "null") == 0;
  }

  // The last film_vessel record of a mesh id, or nullopt.
  inline std::optional<std::string> film_vessel_record(const std::string& text,
                                                       std::int64_t mesh_id) {
    std::optional<std::string> found;
    for (const std::string& record : diagnostics_records(text, "film_vessel")) {
      const std::optional<double> id = json_number(record, "mesh_id");
      if (id && *id == static_cast<double>(mesh_id)) found = record;
    }
    return found;
  }

  // Checks one record value against an expectation (relative tolerance; abs for 0).
  inline void check_record(CheckLog& log,
                           const std::string& record,
                           const std::string& key,
                           double expected,
                           double relative,
                           const std::string& what) {
    const std::optional<double> value = json_number(record, key);
    if (!log.is_true(what + ": record has " + key, value.has_value())) return;
    if (expected == 0.0)
      log.near_abs(what + ": " + key, *value, 0.0, relative);
    else
      log.near_rel(what + ": " + key, *value, expected, relative);
  }

}  // namespace wake_film
