// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host checks of X-band breaking calibrated at C band
// (docs/explanation/simulation/physics/sea-clutter.md, "Calibration to the empirical mean"), on the
// FP64 reference (sigma0_reference.hpp, Calibration::carried_node):
//   carried_level     K_X = K_C(U10 clamped to C's HH wind box), q_X = K_C q_T,X with X's own
//                     k_wb = min(0.1 k_r, 2 pi/0.15), K against the independent numerics;
//   carried_split     X VV = XMOD2 at every node of its box, the Bragg ratio kept, the carried
//                     breaking factor and its edge holds, the fallback rule, continuity at C's box
//                     edges, the blend toward nadir;
//   tsx_polarization  hard: the two-case mean of X HH - VV against the TerraSAR-X clean readings,
//                     tolerance from the reading error and the C-band PR model's spread; reported:
//                     HH - VV against T_PR, the X breaker share of VV, the TS-X cases' wind
//                     sensitivity;
//   x_resolution      the interpolation bound of the X calibrated VV and of the predicted HH at the
//                     largest table steps (the X part of calibration_resolution in
//                     sigma0_reference_test.cpp);
//   dark_wake_report  the clean X and C shares at the wake's low-wind look (reported);
//   factor_condition  the factors' condition numbers bound the split's response.
// Arguments: the check name; ctest registers sea_clutter.clean_sea_x.<check>. No GPU.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "published_references.hpp"
#include "sigma0_reference.hpp"
#include "test_support.hpp"

namespace {

  namespace ref = sea_clutter_test::reference;
  namespace pub = sea_clutter_test::published;
  using sea_clutter_test::CheckLog;

  constexpr double kCBand_hz = 5.405e9;
  constexpr double kXBand_hz = 9.65e9;
  constexpr double kJoinK = 2.0 * ref::kPi;
  constexpr double kNoResolvedBandK = 1e-3;
  // The table budget (0.015 dB) and the largest table steps, as in sigma0_reference_test.cpp.
  const double kTableRelative = std::pow(10.0, 0.0015) - 1.0;
  constexpr double kMaxIncidenceStepDeg = 0.10;
  constexpr double kMaxAzimuthStepDeg = 3.0;
  // K of the independent numpy numerics at C band. X band carries these: K_X(U10) = K_C(U10).
  constexpr std::array<std::pair<double, double>, 2> kIndependentLevelsC{
      {{5.0, 10.89324}, {10.0, 2.54591}}};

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

  ref::SeaState sea_for_wind(double wind_mps) {
    if (wind_mps < 7.5) return {0.35, 3.5, 3.3, 10.0};
    if (wind_mps < 12.5) return {1.75, 6.5, 3.3, 10.0};
    return {5.0, 10.0, 3.3, 10.0};
  }
  ref::SeaMoments full_moments(double wind_mps) {
    return ref::SeaSpectrum(sea_for_wind(wind_mps)).moments(0.0, kJoinK);
  }

  const ref::Calibration& calibration(double frequency_hz, double wind_mps) {
    static std::map<std::pair<double, double>, std::unique_ptr<ref::Calibration>> cache;
    auto& entry = cache[{frequency_hz, wind_mps}];
    if (!entry)
      entry = std::make_unique<ref::Calibration>(frequency_hz,
                                                 wind_mps,
                                                 kJoinK,
                                                 full_moments(wind_mps));
    return *entry;
  }

  const pub::Validity kCBox =
      pub::Validity{18.0, 43.0, 4.0, 16.0};  // C's HH box (CMOD5.N x Mouche)

  // The calibrated means and their split at one look.
  struct Look {
    double vv = 0.0, hh = 0.0;  // calibrated means
    double share_vv = 0.0;      // b W / T_VV, the breaker share of VV
    double share_hh = 0.0;
    double p = 0.0;             // X_HH / X_VV, the engine's polarized ratio
    ref::CalibrationFactors f;  // VV (= HH) factors
  };
  Look look_at(const ref::Calibration& cal, double theta, double phi_h) {
    Look l;
    const ref::Sigma0 v = cal.mean_model(ref::Pol::vv).evaluate(theta, phi_h, ref::Pol::vv);
    const ref::Sigma0 h = cal.mean_model(ref::Pol::hh).evaluate(theta, phi_h, ref::Pol::hh);
    l.f = cal.factors(theta, phi_h, ref::Pol::vv);
    const ref::CalibrationFactors fh = cal.factors(theta, phi_h, ref::Pol::hh);
    l.vv = l.f.polarized * (v.bragg() + v.specular) + l.f.breaking * v.breaking;
    l.hh = fh.polarized * (h.bragg() + h.specular) + fh.breaking * h.breaking;
    l.share_vv = l.f.breaking * v.breaking / l.vv;
    l.share_hh = fh.breaking * h.breaking / l.hh;
    l.p = (h.bragg() + h.specular) / (v.bragg() + v.specular);
    return l;
  }

  // ---- carried_level ----
  int carried_level() {
    CheckLog log("carried_level");
    for (const double wind : {1.5, 2.0, 3.0, 4.0, 5.0, 10.0, 15.0, 16.0, 20.0, 25.0}) {
      const std::string where = "X " + fixed(wind, 1) + " m/s";
      const ref::Calibration& x = calibration(kXBand_hz, wind);
      const double u_c = std::clamp(wind, kCBox.wind_low_mps, kCBox.wind_high_mps);
      // The level is C's at U_C (outside 4-16 m/s C's own level is the box edge's).
      log.near_abs("carrier wind U_C = U10 clamped to C's HH wind box, " + where,
                   x.carrier_wind(),
                   u_c,
                   0.0);
      log.near_abs("K_X = K_C(U_C) exactly, " + where,
                   x.breaking_scale(),
                   calibration(kCBand_hz, u_c).breaking_scale(),
                   0.0);
      log.near_abs("level wind of the carried level = U_C, " + where,
                   x.breaking_level_result().wind_mps,
                   u_c,
                   0.0);
      // q = K_C q_T,X in the X mean model (both polarizations share it) and in the patch tables,
      // q_T,X over [k_wb/100, k_wb] with X's own k_wb = min(0.1 k_r, 2 pi/0.15) = 0.1 k_r.
      const ref::Sigma0Model& mean = x.mean_model(ref::Pol::vv);
      const double k_wb = std::min(0.1 * mean.k_radar(), 2.0 * ref::kPi / 0.15);
      log.near_rel("k_wb,X = 0.1 k_r,X (" + fixed(k_wb, 3) + " rad/m)",
                   ref::breaking_limit(mean.k_radar()),
                   0.1 * ref::radar_wavenumber(kXBand_hz),
                   1e-15);
      const double q_t = ref::breaking_statistics(mean.spectrum(), k_wb).fraction;
      log.is_true("one mean model for HH and VV at X, " + where,
                  &x.mean_model(ref::Pol::hh) == &x.mean_model(ref::Pol::vv) &&
                      x.edge_wind(ref::Pol::hh) == x.edge_wind(ref::Pol::vv));
      log.near_rel("q = K_C q_T,X in the X mean model, " + where,
                   mean.breaking().fraction,
                   x.breaking_scale() * q_t,
                   1e-15);
      const ref::Sigma0Model patch(
          kXBand_hz,
          wind,
          kJoinK,
          ref::SeaSpectrum(sea_for_wind(wind)).moments(kNoResolvedBandK, kJoinK),
          x.breaking_scale());
      const double q_patch_t = ref::breaking_statistics(patch.spectrum(), k_wb).fraction;
      if (q_patch_t == 0.0) {  // X 1.5 m/s: beta_nu <= 0 at every k, so B_K = 0 and q_T = 0
        log.near_abs("q = K_C q_T,X(U10) = 0 in the patch tables (q_T = 0), " + where,
                     patch.breaking().fraction,
                     0.0,
                     0.0);
      } else {
        log.near_rel("q = K_C q_T,X(U10) in the patch tables, " + where,
                     patch.breaking().fraction,
                     x.breaking_scale() * q_patch_t,
                     1e-15);
      }
      // Bounds (K > 0; 0 < q < 0.5 in the mean model; patch q in [0, 0.5): q_T = 0 at 1.5 m/s).
      log.is_true("K > 0, 0 < q < 0.5 (mean model), 0 <= q < 0.5 (patch), " + where,
                  x.breaking_scale() > 0.0 && mean.breaking().fraction > 0.0 &&
                      mean.breaking().fraction < 0.5 && patch.breaking().fraction >= 0.0 &&
                      patch.breaking().fraction < 0.5,
                  fixed(mean.breaking().fraction, 5) + ", " + fixed(patch.breaking().fraction, 5));
      const ref::Sigma0Model& c_mean = calibration(kCBand_hz, wind).mean_model(ref::Pol::vv);
      log.note("carried level, " + where + ": K " + fixed(x.breaking_scale(), 5) + " (U_C " +
               fixed(u_c, 1) + "), q_T,X " + sci(q_t) + ", q_X " +
               fixed(mean.breaking().fraction, 5) + " (patch " +
               fixed(patch.breaking().fraction, 5) + "); C at U10: q_T,C " +
               sci(c_mean.unscaled_fraction()) + ", q_C " + fixed(c_mean.breaking().fraction, 5) +
               "; q_T,X/q_T,C " + fixed(q_t / c_mean.unscaled_fraction(), 3));
    }
    // Against the independent numerics of C's level (rel 1e-3).
    for (const auto& [wind, value] : kIndependentLevelsC) {
      log.near_rel("K_X against the independent numerics of K_C, X " + fixed(wind, 0) + " m/s",
                   calibration(kXBand_hz, wind).breaking_scale(),
                   value,
                   1e-3);
    }
    return log.finish();
  }

  // ---- carried_split ----
  struct Sample {
    double log_ratio = 0.0, log_polarized = 0.0, log_breaking = 0.0;
    bool fallback = false;
  };
  Sample sample(const ref::Calibration& cal, double theta, double phi_h) {
    const ref::CalibrationFactors f = cal.factors(theta, phi_h, ref::Pol::vv);
    return {std::log(cal.total_ratio(theta, phi_h, ref::Pol::vv)),
            std::log(f.polarized),
            std::log(f.breaking),
            f.fallback};
  }
  struct Jump {
    double extrapolated = 0.0, raw = 0.0;
    int regime_changes = 0;
  };
  // The edge-jump measure of empirical_mean (sigma0_reference_test.cpp): D(d) = q(+d) - q(-d);
  // the jump extrapolated from d and d/100.
  void add_jump(Jump& jump,
                const Sample& wa,
                const Sample& wb,
                const Sample& na,
                const Sample& nb) {
    const auto take = [&jump](double a, double b, double c, double d) {
      const double wide = a - b, narrow = c - d;
      jump.raw = std::max(jump.raw, std::abs(wide));
      jump.extrapolated = std::max(jump.extrapolated, std::abs((100.0 * narrow - wide) / 99.0));
    };
    take(wa.log_ratio, wb.log_ratio, na.log_ratio, nb.log_ratio);
    if (wa.fallback != wb.fallback || na.fallback != nb.fallback || wa.fallback != na.fallback) {
      ++jump.regime_changes;
      return;
    }
    take(wa.log_polarized, wb.log_polarized, na.log_polarized, nb.log_polarized);
    take(wa.log_breaking, wb.log_breaking, na.log_breaking, nb.log_breaking);
  }

  int carried_split() {
    CheckLog log("carried_split");
    const pub::Validity box = pub::kXmod2Validity;
    for (const double wind : {2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0}) {
      const ref::Calibration& x = calibration(kXBand_hz, wind);
      const std::string where = "X " + fixed(wind, 0) + " m/s";
      // In XMOD2's box the calibrated VV is XMOD2 at every node, in either regime.
      double worst_vv = 0.0;
      int nodes = 0, fallbacks = 0;
      for (double degrees = box.incidence_low_deg; degrees <= box.incidence_high_deg + 1e-9;
           degrees += 2.5) {
        for (int az = 0; az <= 180; az += 15) {
          const double theta = radians(degrees), phi_h = radians(az);
          const double e = ref::empirical_sigma0(ref::Band::x, ref::Pol::vv, wind, theta, phi_h);
          worst_vv =
              std::max(worst_vv, std::abs(x.calibrated_mean(theta, phi_h, ref::Pol::vv) / e - 1.0));
          ++nodes;
          fallbacks += x.fallback(theta, phi_h) ? 1 : 0;
        }
      }
      log.at_most("calibrated X VV = XMOD2 at every node of its box (2.5 deg x 15 deg), " + where,
                  worst_vv,
                  1e-12);
      log.note("XMOD2 box, " + where + ": " + std::to_string(fallbacks) + " of " +
               std::to_string(nodes) + " box nodes fall back");
      // The Bragg ratio, the carried factor and the fallback rule on 0-88 deg x 0-180 deg (4 deg x
      // 15 deg).
      const double u_c = std::clamp(wind, kCBox.wind_low_mps, kCBox.wind_high_mps);
      const ref::Calibration c_ind(kCBand_hz,
                                   u_c,
                                   kJoinK,
                                   full_moments(wind));  // built apart from the carrier
      double worst_ratio = 0.0, worst_carried = 0.0;
      bool rule = true, same = true;
      int decomposed = 0, total = 0;
      for (double degrees = 0.0; degrees <= 88.0; degrees += 4.0) {
        for (int az = 0; az <= 180; az += 15) {
          const double theta = radians(degrees), phi_h = radians(az);
          ++total;
          const ref::NodeSplit node = x.node(theta, phi_h);
          const ref::CalibrationFactors hh = node.factors[0], vv = node.factors[1];
          same = same && hh.polarized == vv.polarized && hh.breaking == vv.breaking &&
                 hh.fallback == vv.fallback;
          const ref::Sigma0 mv = x.mean_model(ref::Pol::vv).evaluate(theta, phi_h, ref::Pol::vv);
          const ref::Sigma0 mh = x.mean_model(ref::Pol::hh).evaluate(theta, phi_h, ref::Pol::hh);
          const double g = x.total_ratio(theta, phi_h, ref::Pol::vv);
          // The carried factor b_C(theta_c, phi_h; U_C)^w from a C calibration built apart.
          const double w = ref::blend_weight(theta, radians(kCBox.incidence_low_deg));
          const double theta_c = std::clamp(theta,
                                            radians(kCBox.incidence_low_deg),
                                            radians(kCBox.incidence_high_deg));
          const double b_c = c_ind.factors(theta_c, phi_h, ref::Pol::vv).breaking;
          const double b_expected = w == 0.0 ? 1.0 : std::exp(w * std::log(b_c));
          worst_carried = std::max(worst_carried,
                                   std::abs(x.carried_breaking(theta, phi_h) / b_expected - 1.0));
          // The rule. G = 1: both factors 1. Else decomposed iff W > 0, X_VV >= 0.1 M_VV and
          // T_VV - b W >= 0.1 T_VV; then P = (T_VV - b W)/X_VV, breaking b; otherwise both G_VV.
          if (g == 1.0) {
            rule =
                rule && !node.formed && vv.polarized == 1.0 && vv.breaking == 1.0 && !vv.fallback;
            continue;
          }
          const double xv = mv.bragg() + mv.specular, t = g * mv.total(),
                       np = b_expected * mv.breaking;
          const bool expect = mv.breaking > 0.0 && xv >= 0.1 * mv.total() && t - np >= 0.1 * t;
          rule = rule && vv.fallback == !expect;
          if (expect) {
            ++decomposed;
            rule = rule && std::abs(vv.polarized / ((t - np) / xv) - 1.0) <= 1e-12 &&
                   std::abs(vv.breaking / b_expected - 1.0) <= 1e-12;
            // The Bragg ratio kept: (T_HH - NP)/(T_VV - NP) = X_HH/X_VV.
            const double t_hh =
                hh.polarized * (mh.bragg() + mh.specular) + hh.breaking * mh.breaking;
            const double t_vv = vv.polarized * xv + vv.breaking * mv.breaking;
            const double ratio =
                (t_hh - hh.breaking * mh.breaking) / (t_vv - vv.breaking * mv.breaking);
            worst_ratio = std::max(worst_ratio,
                                   std::abs(std::log(ratio / ((mh.bragg() + mh.specular) / xv))));
          } else {
            rule = rule && vv.polarized == g && vv.breaking == g;
          }
        }
      }
      log.is_true("one factor pair and one flag for HH and VV at every node, " + where, same);
      log.at_most(
          "Bragg ratio kept: max |ln[(T_HH - NP)/(T_VV - NP) / (X_HH/X_VV)]| at decomposed nodes "
          "(" +
              std::to_string(decomposed) + " of " + std::to_string(total) + "), " + where,
          worst_ratio,
          1e-12);
      log.at_most(
          "carried breaking factor = b_C(theta_c, phi_h; U_C)^w, C calibration built apart, " +
              where,
          worst_carried,
          1e-12);
      log.is_true("fallback rule and factors (VV share condition, uniform G_VV in both), " + where,
                  rule);
    }
    // Edge holds. Incidence: b_X(theta) = b_X(43 deg) above 43 deg. Wind: outside 4-16 m/s the
    // carried factor is the edge wind's (the same C calibration).
    for (const double wind : {5.0, 10.0}) {
      const ref::Calibration& x = calibration(kXBand_hz, wind);
      double worst = 0.0;
      for (const double degrees : {45.0, 55.0, 70.0, 88.0}) {
        for (int az = 0; az <= 180; az += 30) {
          worst = std::max(
              worst,
              std::abs(x.carried_breaking(radians(degrees), radians(az)) /
                           x.carried_breaking(radians(kCBox.incidence_high_deg), radians(az)) -
                       1.0));
        }
      }
      log.near_abs("carried factor above 43 deg = its 43 deg value, X " + fixed(wind, 0) + " m/s",
                   worst,
                   0.0,
                   0.0);
    }
    for (const auto& [wind, edge] : std::array<std::pair<double, double>, 4>{
             {{2.0, 4.0}, {3.0, 4.0}, {18.0, 16.0}, {25.0, 16.0}}}) {
      const ref::Calibration& here = calibration(kXBand_hz, wind);
      const ref::Calibration& there = calibration(kXBand_hz, edge);
      double worst = 0.0;
      for (const double degrees : {15.0, 25.0, 35.0, 50.0}) {
        for (int az = 0; az <= 180; az += 30) {
          worst = std::max(worst,
                           std::abs(here.carried_breaking(radians(degrees), radians(az)) /
                                        there.carried_breaking(radians(degrees), radians(az)) -
                                    1.0));
        }
      }
      log.near_abs("carried factor at X " + fixed(wind, 0) + " m/s = its value at the C box edge " +
                       fixed(edge, 0) + " m/s",
                   worst,
                   0.0,
                   0.0);
    }
    // Continuity of ln G_VV, ln P and ln b at C's box edges, in incidence (18, 43 deg, delta
    // 1e-7 rad) and wind (4, 16 m/s, delta 1e-6 m/s); jumps extrapolated as in empirical_mean,
    // bound 1e-5.
    for (const double wind : {5.0, 10.0}) {
      const ref::Calibration& x = calibration(kXBand_hz, wind);
      for (const double edge_deg : {kCBox.incidence_low_deg, kCBox.incidence_high_deg}) {
        const double edge = radians(edge_deg), d = 1e-7;
        Jump worst;
        for (int az = 0; az <= 180; az += 30) {
          const double phi_h = radians(az);
          add_jump(worst,
                   sample(x, edge + d, phi_h),
                   sample(x, edge - d, phi_h),
                   sample(x, edge + 0.01 * d, phi_h),
                   sample(x, edge - 0.01 * d, phi_h));
        }
        log.note("X " + fixed(wind, 0) + " m/s at " + fixed(edge_deg, 0) + " deg: raw " +
                 sci(worst.raw) + ", looks with the fallback contour on the edge " +
                 std::to_string(worst.regime_changes));
        log.at_most("ln G, ln P and ln b continuous at C's incidence edge " + fixed(edge_deg, 0) +
                        " deg, X " + fixed(wind, 0) + " m/s",
                    worst.extrapolated,
                    1e-5);
      }
    }
    for (const double edge : {kCBox.wind_low_mps, kCBox.wind_high_mps}) {
      const double d = 1e-6;
      const ref::Calibration& wa = calibration(kXBand_hz, edge + d);
      const ref::Calibration& wb = calibration(kXBand_hz, edge - d);
      const ref::Calibration& na = calibration(kXBand_hz, edge + 0.01 * d);
      const ref::Calibration& nb = calibration(kXBand_hz, edge - 0.01 * d);
      Jump worst;
      for (const double degrees : {15.0, 30.0, 50.0}) {
        for (const double phi_h : {0.0, 0.5 * ref::kPi, ref::kPi}) {
          const double theta = radians(degrees);
          add_jump(worst,
                   sample(wa, theta, phi_h),
                   sample(wb, theta, phi_h),
                   sample(na, theta, phi_h),
                   sample(nb, theta, phi_h));
        }
      }
      log.note("X at C's wind edge " + fixed(edge, 0) + " m/s: raw " + sci(worst.raw) +
               ", looks with the contour on it " + std::to_string(worst.regime_changes));
      log.at_most("ln G, ln P and ln b continuous at C's wind edge " + fixed(edge, 0) + " m/s",
                  worst.extrapolated,
                  1e-5);
    }
    // The blend. Both factors exactly 1 at and below 10 deg; on [10, 20] deg ln(T_VV/M_VV) is
    // w_X(theta) ln(E/M)(20 deg) (the VV calibration as before), and ln b_X = w_C(theta) ln b_C(18
    // deg).
    {
      const ref::Calibration& x = calibration(kXBand_hz, 7.0);
      bool unity = true;
      double worst_blend = 0.0;
      for (int az = 0; az <= 180; az += 30) {
        const double phi_h = radians(az);
        for (double degrees = 0.0; degrees <= 10.0 + 1e-9; degrees += 1.0) {
          const ref::CalibrationFactors f = x.factors(radians(degrees), phi_h, ref::Pol::hh);
          unity = unity && f.polarized == 1.0 && f.breaking == 1.0 && !f.fallback;
        }
        const double edge_log =
            x.edge_log_ratio(radians(box.incidence_low_deg), phi_h, ref::Pol::vv);
        const double b18 = x.carried_breaking(radians(kCBox.incidence_low_deg), phi_h);
        for (double degrees = 10.5; degrees < 20.0; degrees += 0.5) {
          const double theta = radians(degrees);
          const double m = x.mean_model(ref::Pol::vv).evaluate(theta, phi_h, ref::Pol::vv).total();
          const double w_x = ref::blend_weight(theta, radians(box.incidence_low_deg));
          const double w_c = ref::blend_weight(theta, radians(kCBox.incidence_low_deg));
          const double e1 = std::abs(std::log(x.calibrated_mean(theta, phi_h, ref::Pol::vv) / m) -
                                     w_x * edge_log);
          // Below C's 18 deg edge the factor is held there and blended; above it, it is C's own.
          const double e2 =
              degrees < kCBox.incidence_low_deg
                  ? std::abs(std::log(x.carried_breaking(theta, phi_h)) - w_c * std::log(b18))
                  : 0.0;
          worst_blend = std::max({worst_blend, e1, e2});
        }
      }
      log.is_true("P = b = 1 (not flagged) for theta <= 10 deg, X 7 m/s", unity);
      log.at_most(
          "on [10, 20] deg ln(T_VV/M_VV) = w_X ln(E/M)(20 deg); on [10, 18] deg ln b_X = w_C ln "
          "b_C(18 deg), X 7 m/s",
          worst_blend,
          1e-12);
    }
    return log.finish();
  }

  // ---- tsx_polarization ----
  int tsx_polarization() {
    CheckLog log("tsx_polarization");
    const double reading = pub::kErmakovTsxReadingDb;
    // The model spread: the C split's input is Mouche's PR, whose departure from Radarsat-2's
    // measured PR (H16 Table I) moves the C share s_C = 1 - (1 - PR)/(1 - p_C) (p_C the engine's
    // ratio at the case) by a relative amount r_i. X carries s_C's level: s_X = s_C
    // (W_X/T_X)/(W_C/T_C), so ds_X/s_X = ds_C/s_C. The spread is the rms of r_i over the cases
    // inside C's HH incidence box.
    double sum_r2 = 0.0;
    int n_r = 0;
    for (const pub::H16Case& c : pub::kHansen2016TableI) {
      if (c.incidence_deg > kCBox.incidence_high_deg) continue;
      const double theta = radians(c.incidence_deg), phi_h = ref::kPi + radians(c.dphi_deg);
      const Look l = look_at(calibration(kCBand_hz, c.wind_mps), theta, phi_h);
      const double pr_m = 1.0 / ref::polarization_ratio(ref::Band::c, theta, phi_h);
      const double s_m = 1.0 - (1.0 - pr_m) / (1.0 - l.p);
      const double s_meas = 1.0 - (1.0 - c.pr_measured) / (1.0 - l.p);
      const double r = (s_meas - s_m) / s_m;
      sum_r2 += r * r;
      ++n_r;
      log.note("spread input, H16 case " + std::to_string(c.id) + " (" + fixed(c.incidence_deg, 0) +
               " deg): s_C(Mouche) " + fixed(s_m, 4) + ", s_C(measured PR) " + fixed(s_meas, 4) +
               ", relative " + fixed(r, 4));
    }
    const double spread = std::sqrt(sum_r2 / n_r);
    log.note("relative spread of the carried share, rms over " + std::to_string(n_r) +
             " H16 cases: " + fixed(spread, 4));
    double model_sum = 0.0, measured_sum = 0.0, sigma_sum = 0.0;
    for (const pub::TsxCleanCase& c : pub::kErmakovTsxClean) {
      const double theta = radians(c.incidence_deg), phi_h = radians(c.look_to_wind_deg);
      const Look l = look_at(calibration(kXBand_hz, c.wind_mps), theta, phi_h);
      const double ratio = l.hh / l.vv;
      const double d_model = ref::to_db(ratio);
      // D = 10 log10(s + (1 - s) p): dD/ds = (10/ln 10)(1 - p)/R.
      const double sigma = 10.0 / std::log(10.0) * (1.0 - l.p) / ratio * l.share_vv * spread;
      model_sum += d_model / 2.0;
      measured_sum += (c.hh_db - c.vv_db) / 2.0;
      sigma_sum += sigma / 2.0;
      log.note(std::string("TerraSAR-X ") + c.date + ": X HH - VV " + fixed(d_model, 3) +
               " dB against " + fixed(c.hh_db - c.vv_db, 2) + " measured (T_PR " +
               fixed(-ref::to_db(pub::tsx_thompson_ratio(c.incidence_deg)), 3) + "); share of VV " +
               fixed(l.share_vv, 4) + ", p " + fixed(ref::to_db(l.p), 3) + " dB, model spread " +
               fixed(sigma, 3) + " dB; per-case derived tolerance sqrt(2 r^2 + spread^2) = " +
               fixed(std::sqrt(2.0 * reading * reading + sigma * sigma), 3) +
               " dB, looser than clean_polarization's frozen sqrt(2) r = " +
               fixed(std::sqrt(2.0) * reading, 3) +
               " dB, which stays the per-case bound (clean_polarization)" +
               (l.f.fallback ? " (fallback node)" : ""));
      for (const double dw : {-1.0, 1.0}) {
        const Look m = look_at(calibration(kXBand_hz, c.wind_mps + dw), theta, phi_h);
        log.note(std::string("wind sensitivity, TerraSAR-X ") + c.date + " at U10 " +
                 fixed(c.wind_mps + dw, 3) + ": HH - VV " + fixed(ref::to_db(m.hh / m.vv), 3) +
                 " dB, share " + fixed(m.share_vv, 4) + (m.f.fallback ? " (fallback)" : ""));
      }
    }
    // Two independent cases: the reading error of the mean difference is sqrt(2) r / sqrt(2) = r;
    // the model spread is common to both (the same PR model), so its mean adds in full.
    log.near_abs("two-case mean of X HH - VV (dB) against the TerraSAR-X clean readings",
                 model_sum,
                 measured_sum,
                 std::sqrt(reading * reading + sigma_sum * sigma_sum));
    // Reported: HH - VV against T_PR, and the breaker share of VV, over XMOD2's box.
    for (const double wind : {5.0, 7.0, 10.0, 12.0, 15.0, 16.0, 18.0, 20.0}) {
      const ref::Calibration& x = calibration(kXBand_hz, wind);
      double share = 0.0, diff = 0.0, lo = 1e9, hi = -1e9;
      int n = 0, fb = 0;
      for (double degrees = 20.0; degrees <= 45.0 + 1e-9; degrees += 2.5) {
        for (int az = 0; az <= 180; az += 15) {
          const Look l = look_at(x, radians(degrees), radians(az));
          const double d = ref::to_db(l.hh / l.vv) + ref::to_db(pub::tsx_thompson_ratio(degrees));
          share += l.share_vv;
          diff += d;
          lo = std::min(lo, d);
          hi = std::max(hi, d);
          fb += l.f.fallback ? 1 : 0;
          ++n;
        }
      }
      std::string looks;
      for (const double phi_h : {ref::kPi, 0.5 * ref::kPi, 0.0}) {
        const Look l = look_at(x, radians(35.0), phi_h);
        looks += " " + fixed(l.share_vv, 3) + (l.f.fallback ? "(fb)" : "");
      }
      log.note("X " + fixed(wind, 0) +
               " m/s: box-mean breaker share of VV (20-45 deg, 2.5 x 15 deg) " +
               fixed(share / n, 4) + "; at 35 deg up/cross/down" + looks + "; fallback " +
               std::to_string(fb) + " of " + std::to_string(n));
      log.note("X " + fixed(wind, 0) + " m/s: (HH - VV) - T_PR's, box mean " + fixed(diff / n, 3) +
               " dB, range " + fixed(lo, 3) + " to " + fixed(hi, 3) + " dB");
    }
    // Reported, high wind: the smallest carried breaking factor b_X on 10-43 deg x 1 deg, all
    // phi_h x 2 deg (above 43 deg it is held). Every X wind >= 16 m/s carries C at 16 m/s (the
    // wind hold of carried_split), so 18 and 20 m/s have the 16 m/s factors; there C's NP share
    // near 18-20 deg falls to 4e-5.
    for (const double wind : {15.0, 16.0}) {
      const ref::Calibration& x = calibration(kXBand_hz, wind);
      double smallest = 1e300, at_deg = 0.0;
      int at_az = 0;
      for (double degrees = 10.0; degrees <= 43.0 + 1e-9; degrees += 1.0) {
        for (int az = 0; az < 360; az += 2) {
          const double b = x.carried_breaking(radians(degrees), radians(az));
          if (b < smallest) {
            smallest = b;
            at_deg = degrees;
            at_az = az;
          }
        }
      }
      const Look l = look_at(x, radians(at_deg), radians(at_az));
      log.note("X " + fixed(wind, 0) + " m/s (U_C " + fixed(x.carrier_wind(), 0) +
               "): smallest carried b_X " + fixed(smallest, 5) + " at " + fixed(at_deg, 0) +
               " deg, phi_h " + std::to_string(at_az) +
               " deg (1 x 2 deg grid), breaker share of VV " + fixed(l.share_vv, 5) +
               (l.f.fallback ? " (fallback)" : "") +
               (wind == 16.0 ? "; X 18 and 20 m/s carry the same factor" : ""));
    }
    return log.finish();
  }

  // ---- x_resolution ----
  // The X lookup interpolates u = (G_VV, x = X_VV/M_VV, x_h = X_HH/M_HH, r = M_HH/M_VV, b) linearly
  // and splits at the lookup (M_VV = 1): NP = b (1 - x), P = (G - NP)/x, VV = P x + NP = G and
  // HH = r Q, Q = x_h P + b (1 - x_h). To first order the VV error is h^2/8 (|G''|/G + |x''| |b -
  // P|/G) (b's own error cancels); the HH error is h^2/8 [|r''|/r + (|G''| x_h/x + |x''| x_h |G -
  // b|/x^2 + |x_h''| |P - b| + |b''| |(1 - x_h) - x_h (1 - x)/x|)/Q]. In a fallback VV = G, HH = G
  // r: h^2/8 |G''|/G and h^2/8 (|G''|/G + |r''|/r).
  struct Point {
    double g = 1.0, x = 0.0, xh = 0.0, r = 0.0, b = 1.0, p = 1.0;
    bool fallback = false;
  };
  Point point(const ref::Calibration& cal, double theta, double phi_h) {
    Point pt;
    const ref::Sigma0 v = cal.mean_model(ref::Pol::vv).evaluate(theta, phi_h, ref::Pol::vv);
    const ref::Sigma0 h = cal.mean_model(ref::Pol::hh).evaluate(theta, phi_h, ref::Pol::hh);
    const ref::CalibrationFactors f = cal.factors(theta, phi_h, ref::Pol::vv);
    pt.g = cal.total_ratio(theta, phi_h, ref::Pol::vv);
    pt.x = (v.bragg() + v.specular) / v.total();
    pt.xh = (h.bragg() + h.specular) / h.total();
    pt.r = h.total() / v.total();
    pt.b = cal.carried_breaking(theta, phi_h);
    pt.p = f.polarized;
    pt.fallback = f.fallback;
    return pt;
  }
  struct Bound {
    double vv = 0.0, hh = 0.0;  // per unit h^2 (before h^2/8)
    int contour = 0;
  };
  void sweep(const std::vector<Point>& v,
             double dx,
             bool periodic,
             const std::function<bool(int)>& skip,
             Bound& out) {
    const int n = static_cast<int>(v.size());
    for (int k = 0; k < n; ++k) {
      if (!periodic && (k == 0 || k + 1 >= n)) continue;
      if (skip(k)) continue;
      const Point& a = v[(k - 1 + n) % n];
      const Point& m = v[k];
      const Point& c = v[(k + 1) % n];
      if (a.fallback != m.fallback || m.fallback != c.fallback) {
        ++out.contour;
        continue;
      }
      const auto d2 = [dx](double l, double mid, double r) {
        return std::abs(l - 2.0 * mid + r) / (dx * dx);
      };
      const double g2 = d2(a.g, m.g, c.g), x2 = d2(a.x, m.x, c.x), xh2 = d2(a.xh, m.xh, c.xh),
                   r2 = d2(a.r, m.r, c.r), b2 = d2(a.b, m.b, c.b);
      if (m.fallback) {
        out.vv = std::max(out.vv, g2 / m.g);
        out.hh = std::max(out.hh, g2 / m.g + r2 / m.r);
        continue;
      }
      out.vv = std::max(out.vv, g2 / m.g + x2 * std::abs(m.b - m.p) / m.g);
      const double q = m.xh * m.p + m.b * (1.0 - m.xh);
      out.hh =
          std::max(out.hh,
                   r2 / m.r + (g2 * m.xh / m.x + x2 * m.xh * std::abs(m.g - m.b) / (m.x * m.x) +
                               xh2 * std::abs(m.p - m.b) +
                               b2 * std::abs((1.0 - m.xh) - m.xh * (1.0 - m.x) / m.x)) /
                                  q);
    }
  }

  int x_resolution() {
    CheckLog log("x_resolution");
    const double h_theta = radians(kMaxIncidenceStepDeg), h_phi = radians(kMaxAzimuthStepDeg);
    const double step = radians(0.5), dphi = radians(5.0);
    const std::vector<double> kinks = {10.0,
                                       kCBox.incidence_low_deg,
                                       pub::kXmod2Validity.incidence_low_deg,
                                       kCBox.incidence_high_deg,
                                       pub::kXmod2Validity.incidence_high_deg};
    for (const double wind : {2.0, 5.0, 10.0, 15.0, 20.0}) {
      const ref::Calibration& x = calibration(kXBand_hz, wind);
      Bound incidence, azimuth;
      for (double phi_h = 0.0; phi_h <= ref::kPi + 1e-9; phi_h += ref::kPi / 6.0) {
        std::vector<Point> values;
        std::vector<double> degrees;
        for (double d = 0.0; d < 88.0 + 0.25; d += 0.5) {
          degrees.push_back(d);
          values.push_back(point(x, radians(d), phi_h));
        }
        sweep(
            values,
            step,
            false,
            [&](int k) {
              for (const double kink : kinks) {
                if (std::abs(degrees[k] - kink) < 0.75) return true;
              }
              return false;
            },
            incidence);
      }
      for (const double d : {20.0, 30.0, 43.0, 45.0}) {
        std::vector<Point> values;
        for (int j = 0; j < 72; ++j) values.push_back(point(x, radians(d), j * dphi));
        sweep(values, dphi, true, [](int) { return false; }, azimuth);
      }
      const std::string tag = "X " + fixed(wind, 0) + " m/s";
      log.note("X resolution, " + tag + ": fallback contour cells " +
               std::to_string(incidence.contour) + " + " + std::to_string(azimuth.contour) +
               " (both regimes give T_VV to first order; HH jumps there by design)");
      log.at_most("VV: incidence bound of the calibrated VV at the largest table step, " + tag,
                  h_theta * h_theta / 8.0 * incidence.vv,
                  kTableRelative);
      log.at_most("VV: azimuth bound at 3 deg, " + tag,
                  h_phi * h_phi / 8.0 * azimuth.vv,
                  kTableRelative);
      log.at_most("HH: incidence bound of the predicted HH at the largest table step, " + tag,
                  h_theta * h_theta / 8.0 * incidence.hh,
                  kTableRelative);
      log.at_most("HH: azimuth bound at 3 deg, " + tag,
                  h_phi * h_phi / 8.0 * azimuth.hh,
                  kTableRelative);
    }
    return log.finish();
  }

  // The clean shares at the wake's low-wind look (Hobart 8 m/s, U10 3, X-VV, 30 deg). If a film
  // removed every Bragg wave and no breaker, the contrast would be 10 log10(share of breaking): the
  // floor the dark wake sits on (reported).
  int dark_wake_report() {
    CheckLog log("dark_wake_report");
    for (const double f : {kXBand_hz, kCBand_hz}) {
      for (const double wind : {3.0, 7.0}) {
        const ref::Calibration& cal = calibration(f, wind);
        for (const double phi_h : {ref::kPi, 0.5 * ref::kPi, 0.0}) {
          const Look l = look_at(cal, radians(30.0), phi_h);
          log.note(std::string(f > 8e9 ? "X" : "C") + " " + fixed(wind, 0) + " m/s 30 deg, look " +
                   (phi_h == 0.0        ? "downwind"
                    : phi_h == ref::kPi ? "upwind"
                                        : "crosswind") +
                   ": breaker share VV " + fixed(l.share_vv, 3) + " (floor " +
                   fixed(ref::to_db(l.share_vv), 2) + " dB), HH " + fixed(l.share_hh, 3) +
                   " (floor " + fixed(ref::to_db(l.share_hh), 2) + " dB)" +
                   (l.f.fallback ? ", fallback node" : "") + ", q " +
                   fixed(cal.mean_model(ref::Pol::vv).breaking().fraction, 5));
        }
      }
    }
    log.is_true("report written", true);
    return log.finish();
  }

  // ref::factor_condition bounds the split's response to its inputs. At decomposed
  // in-box nodes of C (5, 16 m/s, where T_p = E_p is exact) every sign corner of X_p and W_p moved
  // by eps M_p (eps = 1e-7) changes P and b by at most kappa eps (first order: 1 % slack). At X
  // nodes (20 m/s) the same holds for P with X_VV, W moved and b moved by kappa_b eps.
  int factor_condition() {
    CheckLog log("factor_condition");
    const double eps = 1e-7;
    for (const double wind : {5.0, 16.0}) {
      const ref::Calibration& c = calibration(kCBand_hz, wind);
      double worst = 0.0;
      int nodes = 0;
      double largest = 0.0;
      for (double degrees = 18.0; degrees <= 43.0 + 1e-9; degrees += 1.0) {
        for (int az = 0; az < 360; az += 15) {
          const double theta = radians(degrees), phi_h = radians(az);
          const ref::NodeSplit node = c.node(theta, phi_h);
          if (!node.formed || node.factors[1].fallback) continue;
          double x[2], w[2], t[2];
          for (const ref::Pol pol : {ref::Pol::hh, ref::Pol::vv}) {
            const int k = pol == ref::Pol::hh ? 0 : 1;
            const ref::Sigma0 m = c.mean_model(pol).evaluate(theta, phi_h, pol);
            x[k] = m.bragg() + m.specular;
            w[k] = m.breaking;
            t[k] = c.total_ratio(theta, phi_h, pol) * m.total();
          }
          ++nodes;
          for (int corner = 0; corner < 16; ++corner) {
            double xp[2], wp[2], ratio[2];
            for (int k = 0; k < 2; ++k) {
              const double m = x[k] + w[k];
              xp[k] = x[k] + ((corner >> (2 * k)) & 1 ? 1.0 : -1.0) * eps * m;
              wp[k] = w[k] + ((corner >> (2 * k + 1)) & 1 ? 1.0 : -1.0) * eps * m;
              ratio[k] = t[k] / (xp[k] + wp[k]);
            }
            const ref::NodeSplit moved = ref::split_node(ratio, xp, wp);
            if (moved.factors[1].fallback) continue;
            for (const ref::Pol pol : {ref::Pol::hh, ref::Pol::vv}) {
              const int k = pol == ref::Pol::hh ? 0 : 1;
              const ref::FactorCondition kappa = ref::factor_condition(c, theta, phi_h, pol);
              largest = std::max(largest, kappa.breaking);
              const double dp =
                  std::abs(moved.factors[k].polarized / node.factors[k].polarized - 1.0) / eps;
              const double db =
                  std::abs(moved.factors[k].breaking / node.factors[k].breaking - 1.0) / eps;
              worst = std::max({worst, dp / kappa.polarized, db / kappa.breaking});
            }
          }
        }
      }
      log.at_most("|df/f| / (kappa_f eps) over the sign corners, C " + fixed(wind, 0) + " m/s (" +
                      std::to_string(nodes) + " decomposed nodes, largest kappa_b " +
                      fixed(largest, 0) + ")",
                  worst,
                  1.01);
    }
    {
      const ref::Calibration& x = calibration(kXBand_hz, 20.0);
      double worst = 0.0;
      for (double degrees = 20.0; degrees <= 45.0 + 1e-9; degrees += 1.0) {
        for (int az = 0; az < 360; az += 15) {
          const double theta = radians(degrees), phi_h = radians(az);
          const ref::NodeSplit node = x.node(theta, phi_h);
          if (!node.formed || node.factors[1].fallback) continue;
          const ref::Sigma0 m = x.mean_model(ref::Pol::vv).evaluate(theta, phi_h, ref::Pol::vv);
          const double xv = m.bragg() + m.specular, w = m.breaking,
                       t = x.total_ratio(theta, phi_h, ref::Pol::vv) * m.total();
          const double b = x.carried_breaking(theta, phi_h);
          const ref::FactorCondition kappa = ref::factor_condition(x, theta, phi_h, ref::Pol::vv);
          for (int corner = 0; corner < 8; ++corner) {
            const double xp = xv + (corner & 1 ? 1.0 : -1.0) * eps * m.total();
            const double wp = w + (corner & 2 ? 1.0 : -1.0) * eps * m.total();
            const double bp = b * (1.0 + (corner & 4 ? 1.0 : -1.0) * kappa.breaking * eps);
            const double p = (t - bp * wp) / xp;
            worst = std::max(worst,
                             std::abs(p / node.factors[1].polarized - 1.0) / eps / kappa.polarized);
          }
        }
      }
      log.at_most("|dP/P| / (kappa_P eps) over the sign corners (b moved by kappa_b eps), X 20 m/s",
                  worst,
                  1.01);
    }
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::map<std::string, std::function<int()>> checks = {
      {"carried_level", carried_level},
      {"carried_split", carried_split},
      {"tsx_polarization", tsx_polarization},
      {"x_resolution", x_resolution},
      {"dark_wake_report", dark_wake_report},
      {"factor_condition", factor_condition},
  };
  if (argc != 2 || checks.find(argv[1]) == checks.end()) {
    std::cerr << "usage: " << argv[0] << " <check>\n";
    return 2;
  }
  const auto start = std::chrono::steady_clock::now();
  const int result = checks.at(argv[1])();
  std::cout << argv[1] << ": elapsed "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
            << " s\n";
  return result;
}
