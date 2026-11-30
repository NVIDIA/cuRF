// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host checks of the FP64 sigma0 reference (docs/explanation/simulation/physics/sea-clutter.md). X
// carries C's breaking calibration and X HH is predicted; the X-specific checks are in
// clean_sea_x_reference_test.cpp:
//   physics engine (hard)
//     identities          internal identities of the reference;
//     local_frame         the local-frame Bragg against the eq. (7) form plus its derived
//                         second-order difference, and the finite nadir;
//     specular_term       the bivariate Gaussian specular term against KHCC eq. (8);
//     sea_moments         the 1-D band moments of the sea against a polar quadrature of the
//                         plug-in's wavenumber density, and H_s^2/16;
//     breaker_zone     KHCC eq. (60) at 45 deg;
//     breaking_fraction   q = K q_T;
//     breaking_source     the breaking source of short waves in the balance;
//     low_wind_bragg      Bragg waves at the low-wind slick rows;
//     breaking_level      the breaking level K of the dual co-polarized decomposition;
//     clean_polarization  H16 Table I shares, TerraSAR-X HH - VV, the calibrated Bragg ratio;
//     modulation_coefficients
//                         the relaxation coefficients and their steady state against KHCC eq. (38);
//   empirical mean (hard)
//     xmod2_transcription the transcribed XMOD2 against the authors' Fig. 6.3 (Fig. 6.4
//                         reported);
//     empirical_mean      the breaking-preserving calibrated mean against CMOD5.N/XMOD2
//                         and the band's polarization ratio, the validity carry, continuity,
//                         the blend, nadir, and breaking kept at the physics value;
//     calibration_resolution
//                         the interpolation bound of the calibrated mean at the largest table
//                         steps;
//   reports (never fail)
//     khcc_published_report
//                         KHCC's q, the mss of Fig. 2, A0 of Fig. 12, the polarization ratio of
//                         Fig. 14, Fig. 2 cross/up and Figs. 3-4 (reported);
//     calibration_report  the factors, the uniform ratio, the empirical and physics means, the
//                         shares and the component split;
//     calibration_fallback_report
//                         the fallback cells on a 1 deg x 4 deg node grid.
// Arguments: the check name; ctest registers sea_clutter.sigma0_reference.<check>. No GPU.

#include "sigma0_reference.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <curf/core/constants.hpp>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "published_references.hpp"
#include "test_support.hpp"

namespace {

  namespace ref = sea_clutter_test::reference;
  namespace pub = sea_clutter_test::published;
  using sea_clutter_test::CheckLog;

  constexpr double kCBandKhcc_hz = 5.3e9;    // ERS/ASCAT band of KHCC Figs. 12, 14 and CMOD5.N
  constexpr double kCBand_hz = 5.405e9;      // Sentinel-1
  constexpr double kXBand_hz = 9.65e9;       // TerraSAR-X (XMOD2)
  constexpr double kJoinK = 2.0 * ref::kPi;  // the join of the sea spectrum and B_K
  constexpr double kNoResolvedBandK = 1e-3;  // every preset's spectrum is 0 below it
  constexpr double kMssLowK = 1e-2;          // mss integration range (B_K vanishes outside)
  constexpr double kMssHighK = 3e4;
  // The GPU tables' budget: 0.015 dB of the total; calibration_resolution bounds the calibrated
  // mean's share.
  const double kTableRelative = std::pow(10.0, 0.0015) - 1.0;
  // The largest table steps the GPU tables may use.
  constexpr double kMaxIncidenceStepDeg = 0.10;
  constexpr double kMaxAzimuthStepDeg = 3.0;

  double radians(double degrees) { return degrees * ref::kPi / 180.0; }

  std::string fixed(double value, int digits = 4) {
    std::ostringstream text;
    text << std::fixed << std::setprecision(digits) << value;
    return text.str();
  }

  std::string sci(double value) {
    std::ostringstream text;
    text << std::scientific << std::setprecision(2) << value;
    return text.str();
  }

  const char* pol_name(ref::Pol pol) { return pol == ref::Pol::vv ? "VV" : "HH"; }
  const char* direction_name(ref::BraggDirection d) {
    return d == ref::BraggDirection::toward ? "toward" : "away";
  }
  const char* band_name(ref::Band band) { return band == ref::Band::c ? "C" : "X"; }

  // The preset nearest each wind, with the wind overridden.
  ref::SeaState sea_for_wind(double wind_mps) {
    if (wind_mps < 7.5) return {0.35, 3.5, 3.3, 10.0};   // sea state 2
    if (wind_mps < 12.5) return {1.75, 6.5, 3.3, 10.0};  // sea state 4
    return {5.0, 10.0, 3.3, 10.0};                       // sea state 6
  }

  // The area-mean physics model: no resolved band, the sea below the join and B_K above it.
  ref::Sigma0Model area_mean_model(double frequency_hz, double wind_mps) {
    const ref::SeaSpectrum sea(sea_for_wind(wind_mps));
    return ref::Sigma0Model(frequency_hz, wind_mps, kJoinK, sea.moments(kNoResolvedBandK, kJoinK));
  }

  // The calibration of a case: the sea's moments over [0, join). Built once per (frequency, wind)
  // and shared by every check of the run (its breaking level costs about 1000 Bragg averages).
  const ref::Calibration& calibration(double frequency_hz, double wind_mps) {
    static std::map<std::pair<double, double>, std::unique_ptr<ref::Calibration>> cache;
    auto& entry = cache[{frequency_hz, wind_mps}];
    if (!entry) {
      const ref::SeaSpectrum sea(sea_for_wind(wind_mps));
      entry = std::make_unique<ref::Calibration>(frequency_hz,
                                                 wind_mps,
                                                 kJoinK,
                                                 sea.moments(0.0, kJoinK));
    }
    return *entry;
  }

  struct Look {
    const char* name;
    double phi_h;    // from the wind's direction of travel
    double phi_gmf;  // GMF convention: 0 upwind
  };
  const std::array<Look, 3> kLooks{
      {{"upwind", ref::kPi, 0.0}, {"crosswind", 0.5 * ref::kPi, 90.0}, {"downwind", 0.0, 180.0}}};

  // ---- identities ----

  int identities() {
    CheckLog log("identities");
    log.near_abs("C_beta bar is the constant 0.024",
                 ref::ShortWaveSpectrum(ref::wind_from_speed(7.0)).mean_growth(),
                 0.024,
                 0.0);
    const ref::Wind wind = ref::wind_from_speed(10.0);
    log.near_rel("u* solves the log profile with the eq. (21) roughness",
                 wind.friction_mps / ref::kVonKarman * std::log(10.0 / wind.roughness_m),
                 10.0,
                 1e-12);
    log.near_abs("f(x) = 0 below k_wb",
                 ref::transition()(0.9 * ref::kBreakingScaleK / ref::k_gamma()),
                 0.0,
                 1e-3);
    log.near_abs("f(2) = 1", ref::transition()(2.0 - 1e-9), 1.0, 1e-9);
    const ref::ShortWaveSpectrum spectrum(wind);
    const double k =
        4.0;  // below 10 k_lo = 4.19 rad/m: no breaking source, no parasitic capillaries
    const double phi = 0.3;
    log.near_rel("eq. (17) is alpha beta^(1/n) without sources (k = 4)",
                 spectrum.saturation(k, phi),
                 spectrum.alpha(k) * std::pow(spectrum.effective_growth(k, phi), ref::inverse_n(k)),
                 1e-12);
    for (const double kk : {1.0, 30.0, 300.0, 1500.0}) {
      log.near_rel("B(k, phi) = B(k, -phi) at k = " + fixed(kk, 0),
                   spectrum.saturation(kk, -0.7),
                   spectrum.saturation(kk, 0.7),
                   1e-13);
    }
    const ref::SlopeMoments whole = ref::slope_moments(spectrum, kMssLowK, kMssHighK);
    const ref::SlopeMoments lower = ref::slope_moments(spectrum, kMssLowK, 50.0);
    const ref::SlopeMoments upper = ref::slope_moments(spectrum, 50.0, kMssHighK);
    log.near_rel("mss additive over bands", lower.total + upper.total, whole.total, 1e-6);
    ref::Sigma0Model model = area_mean_model(kXBand_hz, 10.0);
    model.set_tilt({0.0, 0.0});
    for (const ref::Pol pol : {ref::Pol::vv, ref::Pol::hh}) {
      log.near_rel(std::string("zero tilt: Bragg = pure Bragg, ") + pol_name(pol),
                   model.bragg(radians(35.0), 1.0, pol),
                   model.pure_bragg(radians(35.0), 1.0, pol) +
                       model.pure_bragg(radians(35.0), 1.0 + ref::kPi, pol),
                   1e-14);
    }
    // Crosswind the toward and away components are equal (B(phi) = B(-phi), zy -> -zy).
    model.set_tilt({2e-3, 1.5e-3});
    for (const ref::Pol pol : {ref::Pol::vv, ref::Pol::hh}) {
      log.near_rel(std::string("crosswind: toward = away, ") + pol_name(pol),
                   model.bragg(radians(35.0), 0.5 * ref::kPi, pol, ref::BraggDirection::toward),
                   model.bragg(radians(35.0), 0.5 * ref::kPi, pol, ref::BraggDirection::away),
                   1e-10);
    }
    for (const double degrees : {20.0, 30.0, 40.0, 50.0}) {
      const double theta = radians(degrees);
      const double ratio = ref::vv_coefficient(theta) / ref::hh_coefficient(theta);
      const double closed = std::pow(1.0 + std::pow(std::sin(theta), 2), 2) *
                            std::pow(0.111 * std::cos(theta) + 1.0, 4) /
                            std::pow(std::cos(theta) + 0.111, 4);
      log.near_rel("pure Bragg ratio = |G_v|^2/|G_h|^2 closed form at " + fixed(degrees, 0),
                   ratio,
                   closed,
                   1e-14);
    }
    const ref::BreakingStatistics statistics =
        ref::breaking_statistics(spectrum, ref::kBreakingScaleK);
    log.at_least("breakers move downwind on average (<cos phi> of Lambda > 0)",
                 statistics.mean_cos,
                 0.0);
    return log.finish();
  }

  // ---- The full local frame against the eq. (7) expansion ----

  int local_frame() {
    CheckLog log("local_frame");
    ref::Sigma0Model model = area_mean_model(kXBand_hz, 10.0);
    // At small tilts, full - (eq. 7 form + derived second-order difference) is O(s^4): relative
    // to the full second-order change it is at most 1000 s^2. The expansion needs a Bragg spectrum
    // twice differentiable in azimuth; KHCC's exp(-dphi^2) (eq. 20, dphi wrapped to [-pi, pi]) has
    // a cusp at dphi = pi, so the Bragg waves traveling exactly against the wind (away at the
    // upwind look, toward at the downwind look) are outside its domain and only reported.
    struct Case {
      double phi_h;
      ref::BraggDirection direction;
      bool checked;
    };
    const std::array<Case, 6> cases{{{ref::kPi, ref::BraggDirection::toward, true},
                                     {0.0, ref::BraggDirection::away, true},
                                     {0.5 * ref::kPi, ref::BraggDirection::toward, true},
                                     {0.5 * ref::kPi, ref::BraggDirection::away, true},
                                     {ref::kPi, ref::BraggDirection::away, false},
                                     {0.0, ref::BraggDirection::toward, false}}};
    for (const double variance : {1e-4, 4e-4}) {
      model.set_tilt({variance, 0.7 * variance});
      for (const double degrees : {30.0, 40.0, 50.0}) {
        const double theta = radians(degrees);
        for (const ref::Pol pol : {ref::Pol::vv, ref::Pol::hh}) {
          for (const Case& c : cases) {
            const ref::BraggDirection d = c.direction;
            const double full = model.bragg(theta, c.phi_h, pol, d);
            const double eq7 = model.bragg_eq7(theta, c.phi_h, pol, d);
            const double difference = model.local_frame_difference(theta, c.phi_h, pol, d);
            const double pure =
                model.pure_bragg(theta, ref::bragg_direction_angle(c.phi_h, d), pol);
            const double ratio = std::abs(full - eq7 - difference) / std::abs(full - pure);
            const std::string tag = std::string(pol_name(pol)) + " " + direction_name(d) +
                                    " phi_h " + fixed(c.phi_h, 2) + " " + fixed(degrees, 0) +
                                    " deg, s^2 = " + fixed(variance, 4);
            log.note(
                "local frame, " + tag + ": full/pure - 1 = " + fixed(full / pure - 1.0, 6) +
                ", eq7/pure - 1 = " + fixed(eq7 / pure - 1.0, 6) +
                ", derived difference/pure = " + fixed(difference / pure, 6) +
                (c.checked ? "" : " (against the wind: reported, ratio " + fixed(ratio, 3) + ")"));
            if (c.checked)
              log.at_most("|full - eq. 7 - derived| / |full - pure|, " + tag,
                          ratio,
                          1000.0 * variance);
          }
        }
      }
    }
    // Finite at nadir and continuous there, with the area-mean tilts of each band.
    for (const double f : {kCBand_hz, kXBand_hz}) {
      const ref::Sigma0Model m = area_mean_model(f, 10.0);
      for (const ref::Pol pol : {ref::Pol::vv, ref::Pol::hh}) {
        const double at_nadir = m.bragg(0.0, 0.4, pol);
        const double near_nadir = m.bragg(1e-4, 0.4, pol);
        log.is_true(std::string("Bragg finite and positive at nadir, ") + pol_name(pol) + " " +
                        fixed(f / 1e9, 2) + " GHz",
                    std::isfinite(at_nadir) && at_nadir > 0.0,
                    fixed(at_nadir, 8));
        log.near_rel(std::string("continuous at nadir (theta = 1e-4), ") + pol_name(pol) + " " +
                         fixed(f / 1e9, 2) + " GHz",
                     near_nadir,
                     at_nadir,
                     1e-2);
      }
    }
    return log.finish();
  }

  // ---- The specular term ----

  int specular_term() {
    CheckLog log("specular_term");
    const ref::Sigma0Model model = area_mean_model(kXBand_hz, 10.0);
    const double up = model.tilt().up;
    const double cross = model.tilt().cross;
    const double r2 = ref::kSpecularReflectivity;
    // On the wind axes the bivariate form is KHCC eq. (8) with s_i^2 = the in-plane variance.
    for (const double degrees : {5.0, 15.0, 25.0}) {
      const double theta = radians(degrees);
      using Axis =
          std::tuple<const char*, double, double, double>;  // look, phi_h, in-plane, cross-plane
      const std::array<Axis, 3> axes{{Axis{"downwind", 0.0, up, cross},
                                      Axis{"upwind", ref::kPi, up, cross},
                                      Axis{"crosswind", 0.5 * ref::kPi, cross, up}}};
      for (const auto& [name, phi_h, in, perp] : axes) {
        const double eq8 = r2 / std::pow(std::cos(theta), 4) / (2.0 * std::sqrt(in * perp)) *
                           std::exp(-std::pow(std::tan(theta), 2) / (2.0 * in));
        log.near_rel(
            std::string("specular = KHCC eq. (8) ") + name + " " + fixed(degrees, 0) + " deg",
            model.specular(theta, phi_h),
            eq8,
            1e-13);
      }
    }
    // At nadir |R|^2/(2 sqrt(s_up s_cr)) for every look.
    for (const double phi_h : {0.0, 0.7, 2.0}) {
      log.near_rel("nadir specular = |R|^2/(2 sqrt(s_up s_cr)), phi_h = " + fixed(phi_h, 1),
                   model.specular(0.0, phi_h),
                   r2 / (2.0 * std::sqrt(up * cross)),
                   1e-13);
    }
    // The slope distribution is symmetric: phi_h -> -phi_h and phi_h -> phi_h + pi.
    for (const double phi_h : {0.3, 1.1}) {
      const double theta = radians(12.0);
      log.near_rel("specular(-phi_h) = specular(phi_h), phi_h = " + fixed(phi_h, 1),
                   model.specular(theta, -phi_h),
                   model.specular(theta, phi_h),
                   1e-13);
      log.near_rel("specular(phi_h + pi) = specular(phi_h), phi_h = " + fixed(phi_h, 1),
                   model.specular(theta, phi_h + ref::kPi),
                   model.specular(theta, phi_h),
                   1e-13);
    }
    return log.finish();
  }

  // ---- sea_moments ----

  int sea_moments() {
    CheckLog log("sea_moments");
    const ref::SeaSpectrum sea({1.75, 6.5, 3.3, 10.0});
    const ref::SeaMoments full = sea.moments(1e-6, 1e6);
    log.near_rel("elevation variance over all k = H_s^2/16", full[5], 1.75 * 1.75 / 16.0, 1e-8);
    const ref::SeaMoments from_zero = sea.moments(0.0, 1e6);
    log.near_rel("moments from k = 0 equal those from 1e-6 (the spectrum is 0 below)",
                 from_zero[0],
                 full[0],
                 1e-12);
    for (const auto& band : {std::array<double, 2>{ref::kPi / 2.0, 2.0 * ref::kPi},
                             std::array<double, 2>{2.0 * ref::kPi, 50.0}}) {
      const ref::SeaMoments one_d = sea.moments(band[0], band[1]);
      for (int index = 0; index < 6; ++index) {
        // Phi is even in theta (direction 0). |cos(theta/2)|^(2s) has a cusp at theta = pi, so
        // theta = pi (1 - (1 - v)^4) makes the integrand smooth there before Gauss-Legendre.
        const double polar = ref::integrate(
            [&](double u) {
              const double k = std::exp(u);
              const double omega2 = curf::kStandardGravity * k;
              const auto angular = [&](double v) {
                const double theta = ref::kPi * (1.0 - std::pow(1.0 - v, 4));
                const double jacobian = 4.0 * ref::kPi * std::pow(1.0 - v, 3);
                const double phi =
                    sea.wavenumber_density(k, theta) * k * k;  // d^2k = k^2 d ln k dtheta
                const double c2 = std::cos(theta) * std::cos(theta);
                const double s2 = 1.0 - c2;
                const double weights[6] =
                    {k * k * c2, k * k * s2, omega2 * c2, omega2 * s2, omega2, 1.0};
                return phi * weights[index] * jacobian;
              };
              return 2.0 * ref::integrate(angular, 0.0, 1.0, 64);
            },
            std::log(band[0]),
            std::log(band[1]),
            200);
        log.near_rel("1-D band moment " + std::to_string(index) + " = polar quadrature on [" +
                         fixed(band[0], 3) + ", " + fixed(band[1], 3) + ")",
                     one_d[index],
                     polar,
                     1e-6);
      }
    }
    return log.finish();
  }

  int breaker_zone() {
    CheckLog log("breaker_zone");
    log.near_abs("sigma_0wb(45 deg) in dB",
                 ref::to_db(ref::Sigma0Model::breaker_zone(radians(45.0))),
                 pub::kBreakerZone45Db,
                 pub::kBreakerZoneToleranceDb);
    log.note("sigma_0wb(40 deg) = " +
             fixed(ref::to_db(ref::Sigma0Model::breaker_zone(radians(40.0))), 3) +
             " dB (KHCC [65] prints -3.4 dB, inconsistent with its own eq. (60); not checked)");
    return log.finish();
  }

  // q = K q_T, q_T of eqs. (56)-(57) at the radar's k_wb and K the band's breaking level.
  int breaking_fraction() {
    CheckLog log("breaking_fraction");
    for (const double f : {kCBand_hz, kXBand_hz}) {
      for (const double wind : {5.0, 10.0, 15.0}) {
        const ref::Calibration& cal = calibration(f, wind);
        const ref::SeaSpectrum sea(sea_for_wind(wind));
        const ref::Sigma0Model model(f,
                                     wind,
                                     kJoinK,
                                     sea.moments(kNoResolvedBandK, kJoinK),
                                     cal.breaking_scale());
        const double q_t =
            ref::breaking_statistics(model.spectrum(), ref::breaking_limit(model.k_radar()))
                .fraction;
        const std::string where = fixed(f / 1e9, 3) + " GHz, " + fixed(wind, 0) + " m/s";
        log.near_rel("q = K q_T at " + where,
                     model.breaking().fraction,
                     cal.breaking_scale() * q_t,
                     1e-15);
        log.is_true("0 < q < 0.5 at " + where,
                    model.breaking().fraction > 0.0 && model.breaking().fraction < 0.5,
                    fixed(model.breaking().fraction, 5));
      }
    }
    return log.finish();
  }

  // The breaking source of short waves inside the balance.
  int breaking_source() {
    CheckLog log("breaking_source");
    // The angular factor of the source has mean 1 (closed form 2 sqrt(pi) erf(pi)/(2 pi) N = 1),
    // by a 4096-point midpoint rule (spectrally accurate for the periodic exp(-wrap(phi)^2) up to
    // its derivative jump at pi: error below 1e-9).
    double mean = 0.0;
    for (int index = 0; index < 4096; ++index) {
      const double phi = -ref::kPi + (index + 0.5) * ref::kTwoPi / 4096;
      mean += ref::source_shape_normalization() * std::exp(-phi * phi) / 4096;
    }
    log.near_rel("the source's angular factor has mean 1", mean, 1.0, 1e-9);
    for (const double wind_mps : {2.5, 5.0, 15.0}) {
      const ref::ShortWaveSpectrum spectrum(ref::wind_from_speed(wind_mps));
      // B_K is the root of eq. (13) with both sources, relative to the largest term.
      double worst = 0.0;
      for (const double k : {30.0, 214.0, 350.0, 1200.0}) {
        for (const double phi : {0.0, 0.5 * ref::kPi, ref::kPi}) {
          const double b = spectrum.saturation(k, phi);
          const double scale = std::abs(spectrum.effective_growth(k, phi) * b) +
                               b * std::pow(b / spectrum.alpha(k), 1.0 / ref::inverse_n(k)) +
                               spectrum.breaking_source(k, phi) + spectrum.parasitic_source(k, phi);
          worst = std::max(worst, std::abs(spectrum.balance(b, k, phi)) / scale);
        }
      }
      log.at_most("eq. (13) residual at B_K over the largest term, " + fixed(wind_mps, 1) + " m/s",
                  worst,
                  1e-12);
      // The cumulative source table against Gauss-Legendre of its integrand (8 nodes on ln k panels
      // of 0.01). The table is a trapezoid rule with h = ln 10/400: error <= h^2/12 max|f''/f| =
      // 2.8e-6 x 36 = 1e-4 for an integrand varying at most as k^6 in ln k ((B/alpha)^(n+1), n =
      // 5).
      for (const double upper : {5.0, 20.0, ref::kBreakingScaleK}) {
        const double low = std::log(ref::kBreakingLowerRatio * ref::kBreakingScaleK);
        const int panels = static_cast<int>(std::ceil((std::log(upper) - low) / 0.01));
        const ref::Rule rule = ref::gauss_legendre(8);
        double integral = 0.0;
        for (int panel = 0; panel < panels; ++panel) {
          const double a = low + (std::log(upper) - low) * panel / panels;
          const double b = low + (std::log(upper) - low) * (panel + 1) / panels;
          for (std::size_t node = 0; node < rule.nodes.size(); ++node) {
            integral += 0.5 * (b - a) * rule.weights[node] *
                        spectrum.source_integrand(
                            std::exp(0.5 * (a + b) + 0.5 * (b - a) * rule.nodes[node]));
          }
        }
        log.near_rel("source integral J(" + fixed(upper, 1) + ") against Gauss-Legendre, " +
                         fixed(wind_mps, 1) + " m/s",
                     spectrum.source_integral(upper),
                     integral,
                     1e-4);
      }
      // I_sw = 0 below 10 k_lo and I_bar(k) = c_b J(min(k/10, k_wb))/omega(k).
      log.near_abs("no source below 10 k_lo, " + fixed(wind_mps, 1) + " m/s",
                   spectrum.breaking_source(4.0),
                   0.0,
                   0.0);
      for (const double k : {214.0, 1000.0}) {
        log.near_rel(
            "I_bar(" + fixed(k, 0) + ") = c_b J(k_m)/omega, " + fixed(wind_mps, 1) + " m/s",
            spectrum.breaking_source(k),
            ref::kBreakingSourceLevel *
                spectrum.source_integral(std::min(0.1 * k, ref::kBreakingScaleK)) /
                ref::angular_frequency(k),
            1e-14);
      }
    }
    return log.finish();
  }

  // ---- Clean sea ----

  ref::Band band_for(double frequency_hz) {
    ref::Band band = ref::Band::x;
    ref::band_of(frequency_hz, band);
    return band;
  }

  // Bragg waves at every Bragg wavenumber of the low-wind slick rows (E12), at X and at C.
  int low_wind_bragg() {
    CheckLog log("low_wind_bragg");
    for (const pub::LowWindSlick& row : pub::kErmakov2012LowWind) {
      for (const double f : {row.frequency_hz, kCBand_hz}) {
        const std::string where = std::string(band_name(band_for(f))) + " " +
                                  fixed(row.incidence_deg, 0) + " deg, " + fixed(row.wind_mps, 2) +
                                  " m/s";
        const ref::Calibration& cal = calibration(f, row.wind_mps);
        const ref::Sigma0Model& model = cal.mean_model(ref::Pol::vv);
        const double theta = radians(row.incidence_deg);
        const double k_b = 2.0 * model.k_radar() * std::sin(theta);
        double smallest = std::numeric_limits<double>::infinity();
        for (int j = 0; j < 72; ++j)
          smallest = std::min(smallest, model.spectrum().saturation(k_b, j * ref::kTwoPi / 72));
        log.is_true("B_K(k_B = " + fixed(k_b, 0) + ") > 0 in every direction, " + where,
                    smallest > 0.0,
                    sci(smallest));
        for (const Look& look : kLooks) {
          const ref::Sigma0 mean = model.evaluate(theta, look.phi_h, ref::Pol::vv);
          const ref::CalibrationFactors factors = cal.factors(theta, look.phi_h, ref::Pol::vv);
          const double calibrated =
              factors.polarized * (mean.bragg() + mean.specular) + factors.breaking * mean.breaking;
          log.is_true("physics Bragg share > 0, " + where + ", " + look.name,
                      mean.bragg() > 0.0,
                      fixed(mean.bragg() / mean.total(), 3));
          log.note(
              "low-wind slick row, " + where + " " + look.name + ": physics VV " +
              fixed(ref::to_db(mean.total()), 1) + " dB, Bragg share " +
              fixed(mean.bragg() / mean.total(), 3) + ", breaking share " +
              fixed(mean.breaking / mean.total(), 3) + "; calibrated VV " +
              fixed(ref::to_db(calibrated), 1) + " dB, calibrated Bragg share " +
              fixed(factors.polarized * mean.bragg() / calibrated, 3) +
              (factors.fallback ? " (fallback)" : "") + "; K " + fixed(cal.breaking_scale(), 2) +
              "; E12 contrast " + fixed(row.contrast_db, 1) + " dB needs a damped share >= " +
              fixed(1.0 - std::pow(10.0, -0.1 * row.contrast_db), 3) + " if only Bragg is damped");
          const pub::Validity box = ref::validity(band_for(f), ref::Pol::vv);
          if (f == row.frequency_hz && row.incidence_deg >= box.incidence_low_deg &&
              row.incidence_deg <= box.incidence_high_deg) {
            log.at_least("calibrated clean VV above the TerraSAR-X noise floor (dB), " + where +
                             ", " + look.name,
                         ref::to_db(calibrated),
                         pub::kTsxNoiseFloorDb);
          }
        }
      }
    }
    return log.finish();
  }

  // The breaking level of the dual co-polarized decomposition.
  struct LevelValue {
    double frequency_hz;
    double wind_mps;
    double scale;  // K of independent numpy numerics
  };
  // X band carries C's level: its K is C's
  // independent value at the same wind. X 3 m/s carries C's 4 m/s level (no independent value; the
  // exact identity is carried_level in clean_sea_x_reference_test.cpp).
  constexpr std::array<LevelValue, 4> kIndependentLevels{{{kCBand_hz, 5.0, 10.89324},
                                                          {kCBand_hz, 10.0, 2.54591},
                                                          {kXBand_hz, 5.0, 10.89324},
                                                          {kXBand_hz, 10.0, 2.54591}}};

  int breaking_level() {
    CheckLog log("breaking_level");
    for (const double f : {kCBand_hz, kXBand_hz}) {
      const ref::Band band = band_for(f);
      const pub::Validity hh = ref::validity(band, ref::Pol::hh);
      const std::vector<double> winds =
          band == ref::Band::c
              ? std::vector<double>{1.5, 2.0, 3.0, 4.0, 5.0, 8.0, 12.0, 16.0, 20.0, 35.0}
              : std::vector<double>{1.5, 2.0, 3.0, 5.0, 10.0, 15.0, 20.0, 25.0};
      for (const double wind : winds) {
        const std::string where = std::string(band_name(band)) + " " + fixed(wind, 1) + " m/s";
        const ref::Calibration& cal = calibration(f, wind);
        const double k = cal.breaking_scale();
        const ref::BreakingLevel& level = cal.breaking_level_result();
        // One K for the sea state, q = K q_T in both polarizations' models.
        for (const ref::Pol pol : {ref::Pol::hh, ref::Pol::vv}) {
          const ref::Sigma0Model& m = cal.mean_model(pol);
          log.near_rel(std::string("q = K q_T in the ") + pol_name(pol) + " mean model, " + where,
                       m.breaking().fraction,
                       k * m.unscaled_fraction(),
                       1e-15);
        }
        log.near_rel("the box-mean breaking share of VV equals the derived NP share, " + where,
                     k * level.unscaled_share,
                     level.derived_share,
                     1e-12);
        // Outside the HH wind box K is the edge wind's (the sea preset is the same there). At X
        // band the level is C's: C's HH wind box.
        const pub::Validity level_box =
            band == ref::Band::x ? ref::validity(ref::Band::c, ref::Pol::hh) : hh;
        const double edge = std::clamp(wind, level_box.wind_low_mps, level_box.wind_high_mps);
        log.near_abs(std::string("level wind is U10 clamped to the ") +
                         (band == ref::Band::x ? "C-band " : "") + "HH box, " + where,
                     level.wind_mps,
                     edge,
                     0.0);
        if (edge != wind) {
          log.near_rel("K equals the edge wind's, " + where,
                       k,
                       calibration(f, edge).breaking_scale(),
                       1e-12);
        }
        // Bounds.
        const ref::Sigma0Model& vv = cal.mean_model(ref::Pol::vv);
        const double q =
            k * ref::breaking_statistics(vv.spectrum(), ref::breaking_limit(vv.k_radar())).fraction;
        log.is_true("K > 0 and 0 < q < 0.5 at U10, " + where,
                    k > 0.0 && q > 0.0 && q < 0.5,
                    fixed(q, 4));
        log.note("breaking level, " + where + ": K " + fixed(k, 4) + ", q " + fixed(q, 5) +
                 ", derived NP/VV " + fixed(level.derived_share, 3) + ", negative-NP nodes " +
                 std::to_string(level.negative_nodes) + "/" + std::to_string(level.nodes));
      }
    }
    // Against the independent numerics (same estimator nodes; Bragg and spectrum by other
    // quadratures, relative accuracy <= 1e-4 each, K's sensitivity <= 0.5 dp/p + dW/W).
    for (const LevelValue& value : kIndependentLevels) {
      log.near_rel("K against the independent numerics, " +
                       std::string(band_name(band_for(value.frequency_hz))) + " " +
                       fixed(value.wind_mps, 0) + " m/s",
                   calibration(value.frequency_hz, value.wind_mps).breaking_scale(),
                   value.scale,
                   1e-3);
    }
    return log.finish();
  }

  // The clean polarization against H16 Table I and the TerraSAR-X clean sea, and the calibrated
  // Bragg ratio over the HH box.
  int clean_polarization() {
    CheckLog log("clean_polarization");
    double model_vv = 0.0, derived_vv = 0.0, model_hh = 0.0, derived_hh = 0.0;
    double tolerance_vv = 0.0, tolerance_hh = 0.0;
    std::vector<double> near30_vv, near30_hh;
    const double e = pub::kHansen2016PrintedError;
    for (const pub::H16Case& c : pub::kHansen2016TableI) {
      const double theta = radians(c.incidence_deg);
      const double phi_h = ref::kPi + radians(c.dphi_deg);
      const ref::Calibration& cal = calibration(kCBand_hz, c.wind_mps);
      const double pr = c.pr_measured, p = c.pr_bragg;
      const double s_vv = 1.0 - (1.0 - pr) / (1.0 - p);  // H16 eq. (8) over sigma_VV
      const double s_hh = s_vv / pr;
      double share[2] = {0.0, 0.0};
      double e_p[2] = {0.0, 0.0};
      for (const ref::Pol pol : {ref::Pol::hh, ref::Pol::vv}) {
        const int i = pol == ref::Pol::hh ? 0 : 1;
        const ref::Sigma0 mean = cal.mean_model(pol).evaluate(theta, phi_h, pol);
        const ref::CalibrationFactors f = cal.factors(theta, phi_h, pol);
        const double t = f.polarized * (mean.bragg() + mean.specular) + f.breaking * mean.breaking;
        share[i] = f.breaking * mean.breaking / t;
        e_p[i] = t;
      }
      const double pr_model = e_p[0] / e_p[1];
      // Tolerance parts: the printed precision of PR and p_B, and the published PR model's
      // departure from the measured one (the calibrated mean follows Mouche (2005), here evaluated
      // at the case also above its 43 deg edge, not the measurement).
      const double pr_mouche = 1.0 / ref::polarization_ratio(ref::Band::c, theta, phi_h);
      const double d_vv_pr = 1.0 / (1.0 - p), d_vv_p = (1.0 - pr) / ((1.0 - p) * (1.0 - p));
      const double d_hh_pr = p / (pr * pr * (1.0 - p)),
                   d_hh_p = (1.0 - pr) / (pr * (1.0 - p) * (1.0 - p));
      tolerance_vv += (d_vv_pr * (e + std::abs(pr_mouche - pr)) + d_vv_p * e) / 7.0;
      tolerance_hh += (d_hh_pr * (e + std::abs(pr_mouche - pr)) + d_hh_p * e) / 7.0;
      model_vv += share[1] / 7.0;
      derived_vv += s_vv / 7.0;
      model_hh += share[0] / 7.0;
      derived_hh += s_hh / 7.0;
      if (std::abs(c.incidence_deg - 30.0) <= 1.0) {
        near30_vv.push_back(s_vv);
        near30_hh.push_back(s_hh);
      }
      const ref::Sigma0 hh = cal.mean_model(ref::Pol::hh).evaluate(theta, phi_h, ref::Pol::hh);
      const ref::Sigma0 vv = cal.mean_model(ref::Pol::vv).evaluate(theta, phi_h, ref::Pol::vv);
      log.note("H16 case " + std::to_string(c.id) + " (" + fixed(c.incidence_deg, 0) + " deg, " +
               fixed(c.wind_mps, 1) + " m/s): PR measured " + fixed(pr, 2) + ", calibrated " +
               fixed(pr_model, 3) + "; p_B " + fixed(p, 2) + ", engine " +
               fixed((hh.bragg() + hh.specular) / (vv.bragg() + vv.specular), 3) +
               "; NP/VV derived " + fixed(s_vv, 3) + " model " + fixed(share[1], 3) +
               "; NP/HH derived " + fixed(s_hh, 3) + " model " + fixed(share[0], 3) + "; K " +
               fixed(cal.breaking_scale(), 3));
    }
    // The data's own scatter at fixed incidence: the sample standard deviation of the derived
    // shares of the 29-31 deg cases, as the 2-sigma error of a 7-case mean.
    const auto spread = [](const std::vector<double>& v) {
      double m = 0.0, s = 0.0;
      for (const double x : v) m += x / v.size();
      for (const double x : v) s += (x - m) * (x - m) / (v.size() - 1);
      return 2.0 * std::sqrt(s / 7.0);
    };
    log.near_abs("7-case mean NP share of VV against H16 eq. (8) from the measured PR",
                 model_vv,
                 derived_vv,
                 tolerance_vv + spread(near30_vv));
    log.near_abs("7-case mean NP share of HH against H16 eq. (8) from the measured PR",
                 model_hh,
                 derived_hh,
                 tolerance_hh + spread(near30_hh));
    // TerraSAR-X clean HH - VV (two readings of +-1 dB each, root-sum-square).
    for (const pub::TsxCleanCase& c : pub::kErmakovTsxClean) {
      const ref::Calibration& cal = calibration(kXBand_hz, c.wind_mps);
      const double theta = radians(c.incidence_deg), phi_h = radians(c.look_to_wind_deg);
      double t[2] = {0.0, 0.0};
      for (const ref::Pol pol : {ref::Pol::hh, ref::Pol::vv}) {
        const ref::Sigma0 mean = cal.mean_model(pol).evaluate(theta, phi_h, pol);
        const ref::CalibrationFactors f = cal.factors(theta, phi_h, pol);
        t[pol == ref::Pol::hh ? 0 : 1] =
            f.polarized * (mean.bragg() + mean.specular) + f.breaking * mean.breaking;
      }
      log.near_abs(std::string("calibrated clean HH - VV (dB) against TerraSAR-X, ") + c.date,
                   ref::to_db(t[0] / t[1]),
                   c.hh_db - c.vv_db,
                   std::sqrt(2.0) * pub::kErmakovTsxReadingDb);
      log.note(std::string("TerraSAR-X ") + c.date + ": calibrated VV " +
               fixed(ref::to_db(t[1]), 1) + " dB, measured " + fixed(c.vv_db, 1) +
               " dB (reported)");
    }
    // The calibrated polarized ratio is the engine's Bragg ratio, P_HH = P_VV, at every
    // decomposed node of the HH box (2.5 deg x 15 deg, 4-12 m/s); the fallback nodes are counted
    // (reported).
    for (const double f : {kCBand_hz, kXBand_hz}) {
      const ref::Band band = band_for(f);
      const pub::Validity box = ref::validity(band, ref::Pol::hh);
      for (const double wind : {4.0, 6.0, 8.0, 10.0, 12.0}) {
        const ref::Calibration& cal = calibration(f, wind);
        double worst = 0.0;
        int count = 0, fallbacks = 0, negative = 0;
        for (double deg = box.incidence_low_deg; deg <= box.incidence_high_deg + 1e-9; deg += 2.5) {
          for (int az = 0; az <= 180; az += 15) {
            const ref::NodeSplit node = cal.node(radians(deg), radians(az));
            ++count;
            negative += node.non_polarized < 0.0 ? 1 : 0;
            if (node.factors[0].fallback) {
              ++fallbacks;
              continue;
            }
            worst =
                std::max(worst,
                         std::abs(std::log(node.factors[0].polarized / node.factors[1].polarized)));
          }
        }
        const std::string where = std::string(band_name(band)) + " " + fixed(wind, 0) + " m/s";
        log.at_most("max |ln(P_HH/P_VV)| over the decomposed HH-box nodes, " + where, worst, 1e-12);
        log.note("Bragg ratio, " + where + ": fallback nodes " + std::to_string(fallbacks) + "/" +
                 std::to_string(count) + " (NP < 0 at " + std::to_string(negative) + ")");
      }
    }
    return log.finish();
  }

  // The relaxation coefficients against closed forms, and the steady state of the relaxation
  // equation for one long wave against KHCC eq. (38). The time-domain check is in
  // mechanism_single_wave_test.cu.
  int modulation_coefficients() {
    CheckLog log("modulation_coefficients");
    const double frequency = kCBand_hz;
    const ref::Sigma0Model model = area_mean_model(frequency, 10.0);
    const ref::Wind wind = ref::wind_from_speed(10.0);
    const ref::ShortWaveSpectrum& spectrum = model.spectrum();
    // Gravity range, k_B = 30 rad/m: n = n_g and alpha constant, I_pc = 0, I_sw = I_bar N
    // exp(-phi^2) with d ln I_sw/d ln k = -d ln omega/d ln k + J'(k/10)/J(k/10). With x = B/alpha
    // and q = I_sw/alpha, the implicit derivative of x^(n+1) = beta x + q gives
    //   d ln B/d ln k = (beta' + (q/x) d ln q/d ln k) / ((n + 1) x^n - beta),  beta' = d beta/d ln
    //   k,
    // which is (1/n) d ln beta/d ln k at q = 0.
    const double k = 30.0;
    const double theta = std::asin(k / (2.0 * model.k_radar()));
    const ref::ModulationCoefficients c = model.modulation(theta, 0.0, ref::BraggDirection::away);
    const double omega = ref::angular_frequency(k);
    const double slope_omega =
        0.5 * (curf::kStandardGravity * k + 3.0 * ref::kSurfaceTension * k * k * k) /
        (curf::kStandardGravity * k + ref::kSurfaceTension * k * k * k);
    const double c_phase = ref::phase_speed(k);
    const double ratio2 = ref::square(wind.friction_mps / c_phase);
    const double c_beta = spectrum.growth_parameter(k);
    const double d_c_beta =
        ref::kGrowthCoefficient * ref::kAirWaterDensity *
        (-1.0 / ref::kVonKarman - c_phase / wind.friction_mps * (slope_omega - 1.0));
    const double viscous = 4.0 * ref::kWaterViscosity * k * k / omega;
    const double beta = c_beta * ratio2 - viscous;
    const double d_beta = d_c_beta * ratio2 - 2.0 * (slope_omega - 1.0) * c_beta * ratio2 -
                          viscous * (2.0 - slope_omega);
    const double n = 1.0 / ref::inverse_n(k);
    const double a = spectrum.alpha(k);
    const double x = spectrum.saturation(k, 0.0) / a;
    const double source = spectrum.breaking_source(k, 0.0);
    const double k_m = ref::ShortWaveSpectrum::source_limit(k);
    const double d_ln_source =
        -slope_omega + spectrum.source_integrand(k_m) / spectrum.source_integral(k_m);
    const double d_ln_b =
        (d_beta + source / a / x * d_ln_source) / ((n + 1.0) * std::pow(x, n) - beta);
    log.near_rel(
        "forcing m_N = d ln omega/d ln k - 5 + d ln B/d ln k (implicit derivative of eq. 13 with "
        "I_sw)",
        c.forcing,
        slope_omega - 5.0 + d_ln_b,
        1e-4);
    log.near_rel("rate = omega ((n + 1)(B/alpha)^n - beta_nu) = omega (n beta_nu + (n + 1) I_sw/B)",
                 c.rate_per_s,
                 omega * (n * beta + (n + 1.0) * source / (a * x)),
                 1e-10);
    log.note("source part of the rate over n beta_nu at 10 m/s, k = 30: " +
             sci((n + 1.0) * source / (a * x) / (n * beta)));
    log.at_most("convergence raises roughness: forcing < 0", c.forcing, 0.0);
    for (const double omega_long : {0.3, 1.0, 3.0}) {
      const std::complex<double> ode = ref::relaxation_response(c, omega_long);
      const std::complex<double> khcc = ref::khcc_mtf(c, omega_long);
      log.near_abs("steady state = KHCC eq. (38), Omega = " + fixed(omega_long, 1) +
                       " (tau = " + fixed(c.rate_per_s / omega_long, 4) + ")",
                   std::abs(ode - khcc),
                   0.0,
                   1e-12 * std::abs(khcc));
    }
    // Both directions, across incidence, at X and C: finite, rate >= 0.
    for (const double f : {kCBand_hz, kXBand_hz}) {
      const ref::Sigma0Model m = area_mean_model(f, 10.0);
      bool ok = true;
      for (double degrees = 10.0; degrees < 89.0; degrees += 1.0) {
        for (const ref::BraggDirection d :
             {ref::BraggDirection::toward, ref::BraggDirection::away}) {
          const ref::ModulationCoefficients value = m.modulation(radians(degrees), 0.4, d);
          ok = ok && std::isfinite(value.rate_per_s) && std::isfinite(value.forcing) &&
               value.rate_per_s >= 0.0;
        }
      }
      log.is_true("coefficients finite and rate >= 0 at " + fixed(f / 1e9, 3) + " GHz", ok);
    }
    // With the breaking source B > 0 at every Bragg wavenumber, so the rate is positive and the
    // coefficients finite there, also where beta_nu < 0 (low wind; both directions, 20-88 deg).
    for (const double f : {kCBand_hz, kXBand_hz}) {
      for (const double wind_mps : {2.5, 3.0}) {
        const ref::Sigma0Model m = area_mean_model(f, wind_mps);
        int negative_growth = 0;
        bool ok = true;
        for (double degrees = 20.0; degrees < 89.0; degrees += 2.0) {
          for (const double phi : {0.0, 0.5 * ref::kPi, ref::kPi}) {
            for (const ref::BraggDirection d :
                 {ref::BraggDirection::toward, ref::BraggDirection::away}) {
              const ref::ModulationCoefficients value = m.modulation(radians(degrees), phi, d);
              const double k_b = 2.0 * m.k_radar() * std::sin(radians(degrees));
              const double dir = ref::bragg_direction_angle(phi, d);
              negative_growth += m.spectrum().effective_growth(k_b, dir) < 0.0 ? 1 : 0;
              ok = ok && std::isfinite(value.rate_per_s) && std::isfinite(value.forcing) &&
                   value.rate_per_s > 0.0;
            }
          }
        }
        log.is_true("rate > 0 and coefficients finite at every Bragg look, " + fixed(f / 1e9, 3) +
                        " GHz, " + fixed(wind_mps, 1) + " m/s (" + std::to_string(negative_growth) +
                        " looks with beta_nu < 0)",
                    ok && negative_growth > 0);
      }
    }
    return log.finish();
  }

  // ---- The empirical mean ----

  // XMOD2 as transcribed from the accepted manuscript (the frozen XMOD2) against the
  // authors' Fig. 6.3 (Li and Lehner 2017, 10 m/s), within its reading error. Fig. 6.4 (5 and
  // 15 m/s) is reported only.
  int xmod2_transcription() {
    CheckLog log("xmod2_transcription");
    const auto line =
        [&log](const pub::XmodValue& value, const char* figure, double model, double phi) {
          // Reported beside it: the other reading of (A1), sigma0 = z, and CMOD5.N at the same
          // point.
          log.note(std::string("XMOD2 ") + figure + " " + kLooks[value.look].name + " " +
                   fixed(value.incidence_deg, 0) + " deg " + fixed(value.wind_mps, 0) +
                   " m/s: sigma0 = z^(1/p) " + fixed(model, 2) + " dB, sigma0 = z " +
                   fixed(0.625 * model, 2) + " dB, CMOD5.N " +
                   fixed(ref::to_db(pub::cmod5n(value.wind_mps, phi, value.incidence_deg)), 2) +
                   " dB, digitized " + fixed(value.sigma0_db, 2) + " (difference " +
                   fixed(model - value.sigma0_db, 2) + ", reading " + fixed(value.reading_db, 2) +
                   ")");
        };
    for (const pub::XmodValue& value : pub::kXmod2Figure63) {
      const double phi = kLooks[value.look].phi_gmf;
      const double model = ref::to_db(pub::xmod2(value.wind_mps, phi, value.incidence_deg));
      line(value, "Fig. 6.3", model, phi);
      log.near_abs(std::string("XMOD2 VV ") + kLooks[value.look].name + " " +
                       fixed(value.incidence_deg, 0) + " deg, " + fixed(value.wind_mps, 0) +
                       " m/s against Fig. 6.3",
                   model,
                   value.sigma0_db,
                   value.reading_db);
    }
    for (const pub::XmodValue& value : pub::kXmod2Figure64) {
      const double phi = kLooks[value.look].phi_gmf;
      line(value,
           "Fig. 6.4 (reported)",
           ref::to_db(pub::xmod2(value.wind_mps, phi, value.incidence_deg)),
           phi);
    }
    return log.finish();
  }

  // The edge-jump measure. Quantities: ln G (the uniform ratio T/M) at every look, and ln P and
  // ln(breaking factor) where all four evaluations share a regime (where the fallback contour lies
  // on the edge the factors jump by design and the calibrated mean does not; such looks are
  // counted). For each, the signed change across the edge D(delta) = q(+delta) - q(-delta) =
  // j + 2 delta q' + O(delta^2) contains the slope; the jump j is extrapolated from delta and
  // delta/100 as j = (100 D(delta/100) - D(delta))/99. The raw D(delta) is reported beside it.
  struct Sample {
    double log_ratio = 0.0;
    double log_polarized = 0.0;
    double log_breaking = 0.0;
    bool fallback = false;
  };
  Sample sample(const ref::Calibration& cal, double theta, double phi_h, ref::Pol pol) {
    const ref::CalibrationFactors f = cal.factors(theta, phi_h, pol);
    return {std::log(cal.total_ratio(theta, phi_h, pol)),
            std::log(f.polarized),
            std::log(f.breaking),
            f.fallback};
  }
  struct Jump {
    double extrapolated = 0.0;
    double raw = 0.0;
    int regime_changes = 0;
  };
  // Samples at +delta, -delta, +delta/100 and -delta/100.
  void add_jump(Jump& jump,
                const Sample& wide_above,
                const Sample& wide_below,
                const Sample& narrow_above,
                const Sample& narrow_below) {
    const auto take = [&jump](double wa, double wb, double na, double nb) {
      const double wide = wa - wb;
      const double narrow = na - nb;
      jump.raw = std::max(jump.raw, std::abs(wide));
      jump.extrapolated = std::max(jump.extrapolated, std::abs((100.0 * narrow - wide) / 99.0));
    };
    take(wide_above.log_ratio,
         wide_below.log_ratio,
         narrow_above.log_ratio,
         narrow_below.log_ratio);
    if (wide_above.fallback != wide_below.fallback ||
        narrow_above.fallback != narrow_below.fallback ||
        wide_above.fallback != narrow_above.fallback) {
      ++jump.regime_changes;
      return;
    }
    take(wide_above.log_polarized,
         wide_below.log_polarized,
         narrow_above.log_polarized,
         narrow_below.log_polarized);
    take(wide_above.log_breaking,
         wide_below.log_breaking,
         narrow_above.log_breaking,
         narrow_below.log_breaking);
  }

  // The breaking-preserving calibration against the empirical models.
  int empirical_mean() {
    CheckLog log("empirical_mean");
    const std::array<double, 4> looks = {0.0, 0.8, 0.5 * ref::kPi, ref::kPi};
    for (const double f : {kCBand_hz, kXBand_hz}) {
      for (const double wind : {1.5, 3.0, 5.0, 10.0, 15.0, 22.0}) {
        const ref::Calibration& cal = calibration(f, wind);
        const std::string tag = std::string(band_name(cal.band())) + " " + fixed(wind, 1) + " m/s";
        for (const ref::Pol pol : {ref::Pol::vv, ref::Pol::hh}) {
          const pub::Validity v = ref::validity(cal.band(), pol);
          const bool wind_valid = wind >= v.wind_low_mps && wind <= v.wind_high_mps;
          const std::string ptag = tag + " " + pol_name(pol);
          // In the validity box the calibrated mean P (M - W) + (breaking factor) W is the
          // empirical model, in either regime. X HH is a prediction: its checks against TerraSAR-X
          // are clean_polarization and clean_sea_x tsx_polarization.
          const bool calibrated_pol = !(cal.band() == ref::Band::x && pol == ref::Pol::hh);
          if (wind_valid && calibrated_pol) {
            double worst = 0.0;
            int fallbacks = 0;
            int points = 0;
            for (double degrees = v.incidence_low_deg; degrees <= v.incidence_high_deg + 1e-9;
                 degrees += 2.5) {
              for (const double phi_h : looks) {
                const double theta = radians(std::min(degrees, v.incidence_high_deg));
                const double empirical = ref::empirical_sigma0(cal.band(), pol, wind, theta, phi_h);
                worst =
                    std::max(worst,
                             std::abs(cal.calibrated_mean(theta, phi_h, pol) / empirical - 1.0));
                fallbacks += cal.factors(theta, phi_h, pol).fallback ? 1 : 0;
                ++points;
              }
            }
            log.note("fallback count, " + ptag + ": " + std::to_string(fallbacks) + " of " +
                     std::to_string(points) + " points use the uniform fallback");
            log.at_most("calibrated mean = empirical model in the validity box, " + ptag,
                        worst,
                        1e-12);
          }
          // Where the node is decomposed, the calibrated breaking is the decomposed NP in
          // both polarizations (b_p W_p = NP) and the polarized factors are equal; in a fallback
          // both factors are G; each polarization's flag is the node's.
          {
            bool split_ok = true;
            for (double degrees = 0.0; degrees <= 88.0; degrees += 4.0) {
              for (const double phi_h : looks) {
                const double theta = radians(degrees);
                const ref::NodeSplit node = cal.node(theta, phi_h);
                const ref::CalibrationFactors c = node.factors[pol == ref::Pol::hh ? 0 : 1];
                const ref::CalibrationFactors other = node.factors[pol == ref::Pol::hh ? 1 : 0];
                const double w = cal.mean_model(pol).evaluate(theta, phi_h, pol).breaking;
                const double g = cal.total_ratio(theta, phi_h, pol);
                if (c.fallback) {
                  split_ok = split_ok && other.fallback && c.breaking == g && c.polarized == g;
                } else if (node.formed) {
                  split_ok = split_ok && !other.fallback &&
                             std::abs(c.breaking * w / node.non_polarized - 1.0) <= 1e-12 &&
                             std::abs(c.polarized / other.polarized - 1.0) <= 1e-12;
                } else {
                  split_ok = split_ok && c.breaking == 1.0 && c.polarized == 1.0;
                }
              }
            }
            log.is_true(
                "decomposed: b W = NP and P_HH = P_VV; fallback: both factors G, jointly, " + ptag,
                split_ok);
          }
          // Outside the wind validity this polarization's uniform ratio G and mean M (so its
          // calibrated mean T = G M) are carried from the edge wind. The node's factors also depend
          // on the other polarization's mean, so they equal the edge wind's where the edge-wind
          // calibration has the same two mean-model winds (U_e,HH, U_e,VV); elsewhere (C band,
          // where the HH and VV wind boxes differ) only T is carried.
          if (!wind_valid) {
            const ref::Calibration& edge = calibration(f, cal.edge_wind(pol));
            const bool same_models = edge.edge_wind(ref::Pol::hh) == cal.edge_wind(ref::Pol::hh) &&
                                     edge.edge_wind(ref::Pol::vv) == cal.edge_wind(ref::Pol::vv);
            double worst_mean = 0.0;
            double worst = 0.0;
            for (const double degrees : {0.0, 12.0, 30.0, 50.0, 70.0}) {
              for (const double phi_h : looks) {
                const double theta = radians(degrees);
                const double t_here = cal.total_ratio(theta, phi_h, pol) *
                                      cal.mean_model(pol).evaluate(theta, phi_h, pol).total();
                const double t_there = edge.total_ratio(theta, phi_h, pol) *
                                       edge.mean_model(pol).evaluate(theta, phi_h, pol).total();
                worst_mean = std::max(worst_mean, std::abs(t_here / t_there - 1.0));
                if (!same_models) continue;
                const ref::CalibrationFactors here = cal.factors(theta, phi_h, pol);
                const ref::CalibrationFactors there = edge.factors(theta, phi_h, pol);
                worst = std::max({worst,
                                  std::abs(here.polarized / there.polarized - 1.0),
                                  std::abs(here.breaking / there.breaking - 1.0)});
              }
            }
            log.at_most("calibrated mean G M carried from the edge wind " +
                            fixed(cal.edge_wind(pol), 0) + " m/s, " + ptag,
                        worst_mean,
                        1e-12);
            if (same_models) {
              log.at_most("both factors carried from the edge wind " +
                              fixed(cal.edge_wind(pol), 0) + " m/s (same mean-model winds), " +
                              ptag,
                          worst,
                          1e-12);
            }
          }
          // Continuity across the incidence validity edges, delta = 1e-7 rad (measure above).
          for (const double edge_deg : {v.incidence_low_deg, v.incidence_high_deg}) {
            const double edge = radians(edge_deg);
            const double delta = 1e-7;
            Jump worst;
            for (const double phi_h : looks) {
              add_jump(worst,
                       sample(cal, edge + delta, phi_h, pol),
                       sample(cal, edge - delta, phi_h, pol),
                       sample(cal, edge + 0.01 * delta, phi_h, pol),
                       sample(cal, edge - 0.01 * delta, phi_h, pol));
            }
            log.note("incidence edge, " + ptag + " at " + fixed(edge_deg, 0) +
                     " deg: raw change across +-1e-7 rad " + sci(worst.raw) +
                     "; looks with the fallback contour on the edge " +
                     std::to_string(worst.regime_changes));
            log.at_most("ln G and the factors continuous at the incidence edge " +
                            fixed(edge_deg, 0) + " deg, " + ptag,
                        worst.extrapolated,
                        1e-5);
          }
          // The blend: both factors are exactly 1 at and below 10 deg; on
          // [10 deg, theta_lo] the calibrated mean over the physics mean, ln(T/M) /
          // ln(E/M)(theta_lo), equals w(theta) and rises monotonically from 0 to 1 (T rebuilt from
          // the two factors).
          bool blended = true;
          bool unity = true;
          for (const double phi_h : looks) {
            for (double degrees = 0.0; degrees <= ref::kSpecularBlendDeg + 1e-9; degrees += 1.0) {
              const ref::CalibrationFactors c = cal.factors(radians(degrees), phi_h, pol);
              unity = unity && c.polarized == 1.0 && c.breaking == 1.0;
            }
            const double edge = cal.edge_log_ratio(radians(v.incidence_low_deg), phi_h, pol);
            // |ln(E/M)| < 0.01 (0.04 dB): too little to blend for a 1e-12 test of the fraction. X
            // HH has no calibrated mean: only the unity part applies.
            if (std::abs(edge) < 1e-2 || !calibrated_pol) continue;
            double previous = 0.0;
            for (int step = 0; ref::kSpecularBlendDeg + 0.1 * step <= v.incidence_low_deg + 1e-9;
                 ++step) {
              const double theta = radians(ref::kSpecularBlendDeg + 0.1 * step);
              const double mean = cal.mean_model(pol).evaluate(theta, phi_h, pol).total();
              const double fraction =
                  std::log(cal.calibrated_mean(theta, phi_h, pol) / mean) / edge;
              const double w = ref::blend_weight(theta, radians(v.incidence_low_deg));
              blended = blended && std::abs(fraction - w) <= 1e-12 && fraction >= previous - 1e-12;
              previous = fraction;
            }
          }
          log.is_true("P = 1 and the breaking factor = 1 exactly for theta <= 10 deg, " + ptag,
                      unity);
          log.is_true(
              "ln(T/M) / ln(E/M)(theta_lo) = w(theta), rising monotonically from 0 (10 deg) to "
              "1, " +
                  ptag,
              blended);
          // theta -> 0: the full-band physics mean is finite and positive, both factors 1.
          for (const double theta : {0.0, 1e-4}) {
            const ref::Sigma0 mean = cal.mean_model(pol).evaluate(theta, 0.4, pol);
            const ref::CalibrationFactors c = cal.factors(theta, 0.4, pol);
            log.is_true("finite at theta = " + fixed(theta, 4) +
                            ": both factors 1 and the physics mean finite and positive, " + ptag,
                        c.polarized == 1.0 && c.breaking == 1.0 && std::isfinite(mean.total()) &&
                            mean.total() > 0.0 && mean.bragg_toward >= 0.0 &&
                            mean.bragg_away >= 0.0 && mean.specular >= 0.0 && mean.breaking >= 0.0,
                        fixed(ref::to_db(mean.total()), 3) + " dB");
          }
        }
        // VV/HH of the calibrated means is the band's polarization ratio where both are valid.
        // C band only: X HH/VV is a prediction (reported against T_PR by clean_sea_x
        // tsx_polarization).
        const pub::Validity hh = ref::validity(cal.band(), ref::Pol::hh);
        if (cal.band() == ref::Band::c && wind >= hh.wind_low_mps && wind <= hh.wind_high_mps) {
          double worst = 0.0;
          for (double degrees = hh.incidence_low_deg; degrees <= hh.incidence_high_deg + 1e-9;
               degrees += 2.5) {
            for (const double phi_h : looks) {
              const double theta = radians(std::min(degrees, hh.incidence_high_deg));
              const double vv = cal.calibrated_mean(theta, phi_h, ref::Pol::vv);
              const double hh_value = cal.calibrated_mean(theta, phi_h, ref::Pol::hh);
              worst = std::max(
                  worst,
                  std::abs(vv / hh_value / ref::polarization_ratio(cal.band(), theta, phi_h) -
                           1.0));
            }
          }
          log.at_most(std::string("calibrated VV/HH = ") +
                          (cal.band() == ref::Band::c ? "Mouche (2005)" : "TS-X T_PR") +
                          " ratio, " + tag,
                      worst,
                      1e-12);
        }
        // The per-patch breaking term (the physics table's breaking at the actual wind times the
        // breaking factor) is the same for HH and VV wherever the node is decomposed and both
        // polarizations' means sit at the same wind (then W_HH = W_VV, so b_HH = b_VV = NP/W).
        if (cal.edge_wind(ref::Pol::hh) == cal.edge_wind(ref::Pol::vv)) {
          const ref::Sigma0Model patch(
              f,
              wind,
              kJoinK,
              ref::SeaSpectrum(sea_for_wind(wind)).moments(kNoResolvedBandK, kJoinK),
              cal.breaking_scale());
          bool identical = true;
          int compared = 0;
          for (double degrees = 0.0; degrees <= 88.0; degrees += 8.0) {
            for (const double phi_h : looks) {
              const double theta = radians(degrees);
              const ref::CalibrationFactors c_hh = cal.factors(theta, phi_h, ref::Pol::hh);
              const ref::CalibrationFactors c_vv = cal.factors(theta, phi_h, ref::Pol::vv);
              if (c_hh.fallback || c_vv.fallback) continue;
              ++compared;
              const double hh = c_hh.breaking * patch.evaluate(theta, phi_h, ref::Pol::hh).breaking;
              const double vv = c_vv.breaking * patch.evaluate(theta, phi_h, ref::Pol::vv).breaking;
              identical =
                  identical && std::abs(hh - vv) <= 1e-12 * std::abs(vv);  // also where q = 0
            }
          }
          log.is_true("calibrated breaking equal for HH and VV where decomposed (" +
                          std::to_string(compared) + " points, rel 1e-12), " + tag,
                      identical);
        }
      }
    }
    // Continuity across the wind validity edges, delta = 1e-6 m/s (measure above):
    // XMOD2 and T_PR at 20 m/s, Mouche at 4 m/s (C HH), CMOD5.N at 2 m/s (C VV) and XMOD2 at
    // 2 m/s.
    const std::array<std::pair<double, double>, 4> wind_edges{
        {{kXBand_hz, pub::kXmod2Validity.wind_high_mps},
         {kCBand_hz, pub::kMoucheValidity.wind_low_mps},
         {kCBand_hz, pub::kCmod5nValidity.wind_low_mps},
         {kXBand_hz, pub::kXmod2Validity.wind_low_mps}}};
    for (const auto& [f, edge] : wind_edges) {
      const double delta = 1e-6;
      const ref::Calibration& wide_above = calibration(f, edge + delta);
      const ref::Calibration& wide_below = calibration(f, edge - delta);
      const ref::Calibration& narrow_above = calibration(f, edge + 0.01 * delta);
      const ref::Calibration& narrow_below = calibration(f, edge - 0.01 * delta);
      Jump worst;
      for (const ref::Pol pol : {ref::Pol::vv, ref::Pol::hh}) {
        for (const double degrees : {15.0, 30.0, 50.0}) {
          for (const double phi_h : {0.0, ref::kPi}) {
            const double theta = radians(degrees);
            add_jump(worst,
                     sample(wide_above, theta, phi_h, pol),
                     sample(wide_below, theta, phi_h, pol),
                     sample(narrow_above, theta, phi_h, pol),
                     sample(narrow_below, theta, phi_h, pol));
          }
        }
      }
      log.note("wind edge " + fixed(edge, 0) + " m/s, " + fixed(f / 1e9, 3) +
               " GHz: raw change across +-1e-6 m/s " + sci(worst.raw) +
               "; looks with the fallback contour on the edge " +
               std::to_string(worst.regime_changes));
      log.at_most("ln G and the factors continuous at the wind edge " + fixed(edge, 0) + " m/s, " +
                      fixed(f / 1e9, 3) + " GHz",
                  worst.extrapolated,
                  1e-5);
    }
    return log.finish();
  }

  // The interpolation error of the calibrated mean at the largest table steps (0.10 deg, 3 deg)
  // is within the table budget, relative to T = G M, for two lookup schemes:
  //  (a) the factor nodes interpolated linearly: the factors are off by
  //      h^2/8 |P''| and h^2/8 |b''|, so the calibrated mean P X + b W by at most
  //      h^2/8 (|P''| X + |b''| W)/T. Measured away from the fallback contour, where the factors
  //      jump; a cell straddling it is off by about (1/4)(|dP| |dX| + |db| |dW|)/T to first order
  //      (reported as the straddle estimate).
  //  (b) G_p, x_p = X_p/M_p and r = M_HH/M_VV interpolated linearly and the node split made at the
  //      lookup. To first order NP cancels from P X + b W, so
  //      the calibrated mean is off by h^2/8 (|G''|/G + |x''| |b - P|/G); |b - P| = 0 in a
  //      fallback. Both regimes give T to first order, so this holds across the contour.
  // Both away from the kinks (10 deg and the validity edges, which the GPU tables make nodes); at
  // the kinks h/4 times the weighted slope jump of (a) is reported.
  struct Evaluated {
    ref::CalibrationFactors f;
    double polarized = 0.0;  // X = Bragg + specular of the full-band physics mean
    double breaking = 0.0;   // W
    double target = 0.0;     // T = P X + (breaking factor) W
    double ratio = 0.0;      // G
    double share = 0.0;      // x = X/M
  };
  Evaluated evaluate_calibration(const ref::Calibration& cal,
                                 double theta,
                                 double phi_h,
                                 ref::Pol pol) {
    Evaluated e;
    e.f = cal.factors(theta, phi_h, pol);
    e.ratio = cal.total_ratio(theta, phi_h, pol);
    const ref::Sigma0 mean = cal.mean_model(pol).evaluate(theta, phi_h, pol);
    e.polarized = mean.bragg() + mean.specular;
    e.breaking = mean.breaking;
    e.share = e.polarized / mean.total();
    e.target = e.f.polarized * e.polarized + e.f.breaking * e.breaking;
    return e;
  }

  struct Resolution {
    double curvature = 0.0;  // (a): max (|P''| X + |b''| W)/T away from the contour
    double split = 0.0;      // (b): max |G''|/G + |x''| |b - P|/G
    double straddle = 0.0;   // (a) at the contour: max (1/4)(|dP| |dX| + |db| |dW|)/T per unit step
    int contour_cells = 0;
  };

  // One sweep: values at x_k = x0 + k dx; the bounds at interior points (skip(k) excludes kinks).
  template <typename Skip>
  void sweep_resolution(const std::vector<Evaluated>& values,
                        double dx,
                        bool periodic,
                        Skip skip,
                        Resolution& r) {
    const int n = static_cast<int>(values.size());
    for (int k = 0; k < n; ++k) {
      const int lo = k - 1;
      const int hi = k + 1;
      if (!periodic && (lo < 0 || hi >= n)) continue;
      const Evaluated& a = values[(lo + n) % n];
      const Evaluated& b = values[k];
      const Evaluated& c = values[hi % n];
      if (skip(k)) continue;
      const double g2 = std::abs(a.ratio - 2.0 * b.ratio + c.ratio) / (dx * dx) / b.ratio;
      const double x2 = std::abs(a.share - 2.0 * b.share + c.share) / (dx * dx);
      r.split = std::max(r.split, g2 + std::abs(b.f.breaking - b.f.polarized) / b.ratio * x2);
      if (a.f.fallback != b.f.fallback || b.f.fallback != c.f.fallback) {
        // The contour lies in [x_lo, x_hi]: the straddle estimate of the first pair that differs.
        const Evaluated& left = a.f.fallback != b.f.fallback ? a : b;
        const Evaluated& right = a.f.fallback != b.f.fallback ? b : c;
        ++r.contour_cells;
        const double estimate = 0.25 *
                                (std::abs(right.f.polarized - left.f.polarized) *
                                     std::abs(right.polarized - left.polarized) +
                                 std::abs(right.f.breaking - left.f.breaking) *
                                     std::abs(right.breaking - left.breaking)) /
                                (dx * b.target);
        r.straddle = std::max(r.straddle, estimate);
        continue;
      }
      const double p2 = std::abs(a.f.polarized - 2.0 * b.f.polarized + c.f.polarized) / (dx * dx);
      const double b2 = std::abs(a.f.breaking - 2.0 * b.f.breaking + c.f.breaking) / (dx * dx);
      r.curvature = std::max(r.curvature, (p2 * b.polarized + b2 * b.breaking) / b.target);
    }
  }

  int calibration_resolution() {
    CheckLog log("calibration_resolution");
    const double h_theta = radians(kMaxIncidenceStepDeg);
    const double h_phi = radians(kMaxAzimuthStepDeg);
    const double step = radians(0.5);
    const double dphi = radians(5.0);
    // C band; X band's lookup has its own bound (clean_sea_x x_resolution).
    for (const double f : {kCBand_hz}) {
      for (const double wind :
           {2.0, 5.0, 10.0, 15.0, 20.0}) {  // 2 and 20: the GPU cases' edge winds
        const ref::Calibration& cal = calibration(f, wind);
        for (const ref::Pol pol : {ref::Pol::vv, ref::Pol::hh}) {
          const pub::Validity v = ref::validity(cal.band(), pol);
          const std::vector<double> kinks = {radians(ref::kSpecularBlendDeg),
                                             radians(v.incidence_low_deg),
                                             radians(v.incidence_high_deg)};
          Resolution incidence;
          double kink_jump = 0.0;  // max weighted slope jump (|dP'| X + |db'| W)/T at a kink
          for (double phi_h = 0.0; phi_h <= ref::kPi + 1e-9; phi_h += ref::kPi / 6.0) {
            std::vector<Evaluated> values;
            std::vector<double> thetas;
            for (double theta = 0.0; theta < radians(88.0) + 0.5 * step; theta += step) {
              thetas.push_back(theta);
              values.push_back(evaluate_calibration(cal, theta, phi_h, pol));
            }
            sweep_resolution(
                values,
                step,
                false,
                [&](int k) {
                  for (const double kink : kinks) {
                    if (std::abs(thetas[k] - kink) < 1.5 * step) return true;
                  }
                  return false;
                },
                incidence);
            for (const double kink : kinks) {
              const double small = 1e-4;
              const Evaluated l2 = evaluate_calibration(cal, kink - 2.0 * small, phi_h, pol);
              const Evaluated l1 = evaluate_calibration(cal, kink - small, phi_h, pol);
              const Evaluated r1 = evaluate_calibration(cal, kink + small, phi_h, pol);
              const Evaluated r2 = evaluate_calibration(cal, kink + 2.0 * small, phi_h, pol);
              if (l2.f.fallback != r2.f.fallback || l1.f.fallback != r1.f.fallback) continue;
              const double dp =
                  std::abs((r2.f.polarized - r1.f.polarized) - (l1.f.polarized - l2.f.polarized)) /
                  small;
              const double db =
                  std::abs((r2.f.breaking - r1.f.breaking) - (l1.f.breaking - l2.f.breaking)) /
                  small;
              kink_jump = std::max(kink_jump, (dp * r1.polarized + db * r1.breaking) / r1.target);
            }
          }
          Resolution azimuth;
          for (const double degrees : {v.incidence_low_deg,
                                       0.5 * (v.incidence_low_deg + v.incidence_high_deg),
                                       v.incidence_high_deg}) {
            std::vector<Evaluated> values;
            for (int j = 0; j < 72; ++j)
              values.push_back(evaluate_calibration(cal, radians(degrees), j * dphi, pol));
            sweep_resolution(values, dphi, true, [](int) { return false; }, azimuth);
          }
          const std::string tag =
              std::string(band_name(cal.band())) + " " + fixed(wind, 0) + " m/s " + pol_name(pol);
          log.note("interpolation, " + tag + ": (a) max (|P''| X + |b''| W)/T " +
                   fixed(incidence.curvature, 2) + " per rad^2 (incidence), " +
                   fixed(azimuth.curvature, 3) + " (azimuth); (b) " + fixed(incidence.split, 2) +
                   " (incidence), " + fixed(azimuth.split, 3) +
                   " (azimuth); (a) weighted slope jump at the kinks " + fixed(kink_jump, 3) +
                   " per rad (h/4 x jump at the largest table step = " +
                   fixed(h_theta / 4.0 * kink_jump, 5) + ": the kinks are nodes)");
          log.note("(reported) fallback contour, " + tag + ": " +
                   std::to_string(incidence.contour_cells) + " + " +
                   std::to_string(azimuth.contour_cells) +
                   " sweep cells; (a) straddle estimate at the largest table steps " +
                   fixed(incidence.straddle * h_theta, 5) + " (incidence), " +
                   fixed(azimuth.straddle * h_phi, 5) + " (azimuth) (budget " +
                   fixed(kTableRelative, 5) + ")");
          // The implementation uses scheme (b); scheme (a) is reported only.
          log.note(
              "(reported) (a) factor nodes: incidence bound at the largest table step off the "
              "contour, " +
              tag + ": " + fixed(h_theta * h_theta / 8.0 * incidence.curvature, 5) +
              "; azimuth bound at 3 deg: " + fixed(h_phi * h_phi / 8.0 * azimuth.curvature, 5) +
              " (budget " + fixed(kTableRelative, 5) + ")");
          log.at_most(
              "(b) split at the lookup: incidence bound of the calibrated mean at the largest "
              "table step, " +
                  tag,
              h_theta * h_theta / 8.0 * incidence.split,
              kTableRelative);
          log.at_most(
              "(b) split at the lookup: azimuth bound of the calibrated mean at 3 deg, " + tag,
              h_phi * h_phi / 8.0 * azimuth.split,
              kTableRelative);
        }
      }
    }
    return log.finish();
  }

  // ---- Reports (never fail) ----

  // A0 of KHCC's composite (eq. 59: no specular term), 72 looks.
  double khcc_a0(const ref::Sigma0Model& model, double theta, ref::Pol pol, bool breaking) {
    const int looks = 72;
    const double q = model.breaking().fraction;
    double sum = 0.0;
    for (int look = 0; look < looks; ++look) {
      const double phi = ref::kTwoPi * look / looks;
      sum += model.bragg(theta, phi, pol) * (1.0 - q) +
             (breaking ? model.breaker(theta, phi) * q : 0.0);
    }
    return sum / looks;
  }

  // The KHCC 2003 published checks, reported only: the mean level comes from the empirical
  // models (the calibration replaces the engine's own level), KHCC's figures are not mutually
  // consistent, the mss constant was chosen from Figs. 2-4 and the published q_S is not used
  // (q = q_T).
  // Printed with each value's tolerance for comparison.
  int khcc_published_report() {
    CheckLog log("khcc_published_report");
    const double scale = ref::breaking_fraction_scale();
    double normal_equation = 0.0;
    for (const pub::WindValue& anchor : pub::kBreakingFraction) {
      const double q_t =
          ref::breaking_statistics(ref::ShortWaveSpectrum(ref::wind_from_speed(anchor.wind_mps)),
                                   ref::kBreakingScaleK)
              .fraction;
      normal_equation += q_t * (anchor.value - scale * q_t);
      log.note("breaking fraction at " + fixed(anchor.wind_mps, 0) + " m/s: q_T " + fixed(q_t, 5) +
               ", q_S " + fixed(scale * q_t, 5) + " (published " + fixed(anchor.value, 2) + " +- " +
               fixed(pub::kBreakingFractionTolerance, 3) + ")");
    }
    log.note("kappa_q " + fixed(scale, 5) + ", normal equation residual " +
             std::to_string(normal_equation));
    for (const pub::WindValue& anchor : pub::kFigure2Mss) {
      const ref::SlopeMoments mss =
          ref::slope_moments(ref::ShortWaveSpectrum(ref::wind_from_speed(anchor.wind_mps)),
                             kMssLowK,
                             kMssHighK);
      log.note("total mss at " + fixed(anchor.wind_mps, 0) + " m/s: " + fixed(mss.total, 4) +
               " (Fig. 2 " + fixed(anchor.value, 4) + " +- " + fixed(pub::kFigure2MssTolerance, 3) +
               "), cross/up " + fixed(mss.cross / mss.up, 3));
    }
    for (const pub::WindValue& value : pub::kFigure2CrossUp) {
      log.note("Fig. 2 cross/up at " + fixed(value.wind_mps, 0) + " m/s digitized " +
               fixed(value.value, 3));
    }
    for (const pub::SpectrumValue& value : pub::kCapillarySpectrum) {
      const ref::ShortWaveSpectrum spectrum(ref::wind_from_speed(value.wind_mps));
      double omni = 0.0;
      for (const double phi : ref::angle_nodes(ref::kAngleNodes))
        omni += spectrum.saturation(value.k_rad_m, phi);
      omni *= ref::kTwoPi / ref::kAngleNodes;
      log.note("Figs. 3-4 B(" + fixed(value.k_rad_m, 0) + ") at " + fixed(value.wind_mps, 0) +
               " m/s: " + fixed(omni, 5) + " (digitized " + fixed(value.omnidirectional, 5) + ")");
    }
    for (const pub::A0Value& value : pub::kFigure12A0) {
      const ref::Sigma0Model model = area_mean_model(kCBandKhcc_hz, value.wind_mps);
      for (const ref::Pol pol : {ref::Pol::vv, ref::Pol::hh}) {
        log.note(std::string("A0 ") + pol_name(pol) + " 45 deg " + fixed(value.wind_mps, 0) +
                 " m/s: " + fixed(ref::to_db(khcc_a0(model, radians(45.0), pol, true)), 2) +
                 " dB (Fig. 12 " + fixed(pol == ref::Pol::vv ? value.vv_db : value.hh_db, 2) + ")");
      }
    }
    const ref::Sigma0Model model = area_mean_model(kCBandKhcc_hz, 10.0);
    for (const pub::RatioValue& value : pub::kFigure14Ratio) {
      const double theta = radians(value.incidence_deg);
      const auto ratio = [&](bool breaking) {
        return ref::to_db(khcc_a0(model, theta, ref::Pol::vv, breaking) /
                          khcc_a0(model, theta, ref::Pol::hh, breaking));
      };
      log.note("VV/HH at " + fixed(value.incidence_deg, 0) + " deg: pure " +
               fixed(ref::to_db(ref::vv_coefficient(theta) / ref::hh_coefficient(theta)), 2) +
               " (Fig. 14 " + fixed(value.pure_db, 2) + "), composite Bragg " +
               fixed(ratio(false), 2) + " (" + fixed(value.bragg_db, 2) + "), full " +
               fixed(ratio(true), 2) + " (" + fixed(value.full_db, 2) + ")");
    }
    log.is_true("report written", true);
    return log.finish();
  }

  // The factors P and breaking (dB) beside the uniform ratio G they split, the empirical and
  // full-band physics means, the shares X/M and (T - W)/T, the split of the physics mean and
  // the fallback flag.
  int calibration_report() {
    CheckLog log("calibration_report");
    for (const double f : {kCBand_hz, kXBand_hz}) {
      for (const double wind : {1.5, 3.0, 5.0, 10.0, 15.0, 22.0}) {
        const ref::Calibration& cal = calibration(f, wind);
        for (const ref::Pol pol : {ref::Pol::vv, ref::Pol::hh}) {
          for (const Look& look : kLooks) {
            std::string line = std::string(band_name(cal.band())) + " " + fixed(wind, 1) +
                               " m/s (U_e " + fixed(cal.edge_wind(pol), 0) + ") " + pol_name(pol) +
                               " " + look.name + ":";
            for (const double degrees : {0.0, 10.0, 15.0, 20.0, 30.0, 40.0, 45.0, 50.0, 60.0}) {
              const double theta = radians(degrees);
              const double clamped = cal.clamped_incidence(theta, pol);
              const double empirical =
                  ref::empirical_sigma0(cal.band(), pol, cal.edge_wind(pol), clamped, look.phi_h);
              const double ratio = cal.total_ratio(theta, look.phi_h, pol);
              const ref::CalibrationFactors c = cal.factors(theta, look.phi_h, pol);
              const ref::Sigma0 mean = cal.mean_model(pol).evaluate(theta, look.phi_h, pol);
              const double target = ratio * mean.total();
              line += " [" + fixed(degrees, 0) + " P " + fixed(ref::to_db(c.polarized), 2) +
                      " dB, b " + fixed(ref::to_db(c.breaking), 2) + " dB (G " +
                      fixed(ref::to_db(ratio), 2) + ")" + (c.fallback ? " FALLBACK" : "") + ", M " +
                      fixed(ref::to_db(mean.total()), 2) + ", E " +
                      fixed(ref::to_db(empirical), 2) + ", X/M " +
                      fixed((mean.bragg() + mean.specular) / mean.total(), 4) + ", (T-W)/T " +
                      fixed((target - mean.breaking) / target, 4) + ", br/sp/wb " +
                      fixed(mean.bragg() / mean.total(), 2) + "/" +
                      fixed(mean.specular / mean.total(), 2) + "/" +
                      fixed(mean.breaking / mean.total(), 4) + "]";
            }
            log.note(line);
          }
        }
      }
    }
    log.is_true("report written", true);
    return log.finish();
  }

  // The fallback nodes of the node split (both polarizations together) on a 1 deg x 30 deg grid (90
  // incidences on [0, 89] deg, every kink among them; 12 azimuths: the split needs both
  // polarizations' Bragg quadrature at every node), per band and wind: the fallback fraction, which
  // scales to a table's count, and how many lie in the HH validity box.
  int calibration_fallback_report() {
    CheckLog log("calibration_fallback_report");
    constexpr int kIncidences = 90;
    constexpr int kAzimuths = 12;
    long long total = 0;
    for (const double f : {kCBand_hz, kXBand_hz}) {
      for (const double wind : {1.5, 3.0, 5.0, 10.0, 15.0, 22.0, 30.0}) {
        const ref::Calibration& cal = calibration(f, wind);
        const pub::Validity v = ref::validity(cal.band(), ref::Pol::hh);
        long long count = 0;
        long long in_box = 0;
        for (int j = 0; j < kAzimuths; ++j) {
          const double phi_h = ref::kTwoPi * j / kAzimuths;
          for (int i = 0; i < kIncidences; ++i) {
            const double degrees = 89.0 * i / (kIncidences - 1);
            if (!cal.fallback(radians(degrees), phi_h)) continue;
            ++count;
            if (degrees >= v.incidence_low_deg && degrees <= v.incidence_high_deg) ++in_box;
          }
        }
        total += count;
        log.note(std::string(band_name(cal.band())) + " " + fixed(wind, 1) + " m/s: " +
                 std::to_string(count) + " of " + std::to_string(kIncidences * kAzimuths) +
                 " nodes fall back (" + std::to_string(in_box) + " in the HH validity box), K " +
                 fixed(cal.breaking_scale(), 4));
      }
    }
    log.note("total fallback nodes " + std::to_string(total));
    log.is_true("report written", true);
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::map<std::string, std::function<int()>> checks = {
      {"identities", identities},
      {"local_frame", local_frame},
      {"specular_term", specular_term},
      {"sea_moments", sea_moments},
      {"breaker_zone", breaker_zone},
      {"breaking_fraction", breaking_fraction},
      {"modulation_coefficients", modulation_coefficients},
      {"breaking_source", breaking_source},
      {"low_wind_bragg", low_wind_bragg},
      {"breaking_level", breaking_level},
      {"clean_polarization", clean_polarization},
      {"xmod2_transcription", xmod2_transcription},
      {"empirical_mean", empirical_mean},
      {"calibration_resolution", calibration_resolution},
      {"khcc_published_report", khcc_published_report},
      {"calibration_report", calibration_report},
      {"calibration_fallback_report", calibration_fallback_report},
  };
  if (argc != 2 || checks.find(argv[1]) == checks.end()) {
    std::cerr << "usage: " << argv[0] << " <check>\n";
    return 2;
  }
  return checks.at(argv[1])();
}
