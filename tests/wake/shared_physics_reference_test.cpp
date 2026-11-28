// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// wake.shared_physics.reference.<check>: the FP64 references of shared_physics_reference.hpp
// against the wake study's stored values and their identities. Host only; no CUDA.
//   eos            R T Gamma_inf against the study; the dilute limit; E = Gamma dPi/dGamma
//   damping        the limits (E -> 0, E -> infinity, y = 2 y_inext at X = 1, y >= 1) and the
//                  study's FP64 peak table
//   water          Meissner-Wentz, Maxwell Garnett and |R(0)|^2 against the study; the
//                  first-order form; |G_p(0)|^2 = |R(0)|^2
//   roughness      r(k; E) at U10 7 m/s against the stored table
//   resonance      E_res,C at 20-60 deg against the study
//   axis_ends      E_lo and E_hi of the elasticity axis against the study
//   clean_spectrum the damped spectrum at E = 0 is the KHCC reference bitwise

#include "shared_physics_reference.hpp"

#include <cmath>
#include <iostream>
#include <string>

#include "test_support.hpp"

namespace {

  using sea_clutter_test::CheckLog;
  namespace shared = wake_shared_physics;
  namespace scr = sea_clutter_test::reference;

  // A stored value of the wake study: the printed half unit plus the stated allowance.
  bool stored(CheckLog& log,
              const std::string& what,
              double measured,
              const shared::StoredValue& value,
              double allowance = 0.0) {
    return log.near_abs(what, measured, value.value, value.half_unit + allowance);
  }

  int eos() {
    CheckLog log("wake.shared_physics.reference.eos");
    stored(log, "R T Gamma_inf (N/m)", shared::kModulusScale, shared::kStoredModulusScale);
    const double dilute = 1e-6 * shared::kGammaInf;
    log.near_rel("dilute limit E / (R T Gamma)",
                 shared::film_modulus(dilute) / (shared::kModulusScale * 1e-6),
                 1.0,
                 1e-5);
    log.near_rel("dilute limit Pi / (R T Gamma)",
                 shared::film_pressure(dilute) / (shared::kModulusScale * 1e-6),
                 1.0,
                 1e-5);
    for (const double x : {0.1, 0.5, 0.9}) {
      const double gamma = x * shared::kGammaInf;
      const double h = 1e-6 * gamma;
      const double derivative =
          (shared::film_pressure(gamma + h) - shared::film_pressure(gamma - h)) / (2.0 * h);
      log.near_rel("E = Gamma dPi/dGamma at x " + std::to_string(x),
                   shared::film_modulus(gamma),
                   gamma * derivative,
                   1e-8);
    }
    log.near_rel("E at the cap (x = 0.99)",
                 shared::film_modulus(2.0 * shared::kGammaInf),
                 shared::kModulusCap,
                 0.0);
    return log.finish();
  }

  // The maximum of y over ln E in [ln 1e-6, ln E_cap] by golden section after a 2001-node scan.
  void peak_over_modulus(double k, double& peak, double& at) {
    const double low = std::log(1e-6);
    const double high = std::log(shared::kModulusCap);
    int best = 0;
    double best_value = 0.0;
    for (int i = 0; i <= 2000; ++i) {
      const double value = shared::damping_ratio(k, std::exp(low + (high - low) * i / 2000.0));
      if (value > best_value) best_value = value, best = i;
    }
    double a = low + (high - low) * std::max(best - 1, 0) / 2000.0;
    double b = low + (high - low) * std::min(best + 1, 2000) / 2000.0;
    const double ratio = (std::sqrt(5.0) - 1.0) / 2.0;
    while (b - a > 1e-12) {
      const double c = b - ratio * (b - a);
      const double d = a + ratio * (b - a);
      if (shared::damping_ratio(k, std::exp(c)) > shared::damping_ratio(k, std::exp(d)))
        b = d;
      else
        a = c;
    }
    at = std::exp(0.5 * (a + b));
    peak = shared::damping_ratio(k, at);
  }

  int damping() {
    CheckLog log("wake.shared_physics.reference.damping");
    double worst_low = 0.0, worst_high = 0.0, worst_resonance = 0.0, smallest = 2.0;
    for (int i = 0; i <= 200; ++i) {
      const double k =
          std::pow(10.0, std::log10(1.0) + (std::log10(2000.0) - std::log10(1.0)) * i / 200.0);
      if (shared::damping_ratio(k, 0.0) != 1.0)
        log.is_true("y(E = 0) = 1 exactly at k " + std::to_string(k), false);
      worst_low = std::max(worst_low, std::abs(shared::damping_ratio(k, 1e-12) - 1.0));
      worst_high =
          std::max(worst_high,
                   std::abs(shared::damping_ratio(k, 1e12) / shared::inextensible_ratio(k) - 1.0));
      const double resonant = shared::resonance_modulus(k);
      worst_resonance = std::max(
          worst_resonance,
          std::abs(shared::damping_ratio(k, resonant) / (2.0 * shared::inextensible_ratio(k)) -
                   1.0));
      for (int e = 0; e <= 120; ++e) {
        smallest =
            std::min(smallest, shared::damping_ratio(k, std::pow(10.0, -6.0 + 6.3 * e / 120.0)));
      }
    }
    log.at_most("|y(1e-12) - 1| over k 1-2000 rad/m", worst_low, 1e-6);
    log.at_most("|y(1e12) / y_inext - 1| over k 1-2000 rad/m", worst_high, 1e-6);
    log.at_most("resonance identity |y(X = 1) / (2 y_inext) - 1|", worst_resonance, 1e-12);
    log.at_least("y >= 1 on the grid (E 1e-6 to 2 N/m)", smallest, 1.0);
    for (const shared::DampingPeakRow& row : shared::kStoredDampingPeaks) {
      double peak = 0.0, at = 0.0;
      peak_over_modulus(row.k_bragg, peak, at);
      log.near_rel(std::string("peak y (grid peak of the wake study), ") + row.name,
                   peak,
                   row.peak,
                   shared::kStoredPeakRelative);
      log.near_rel(std::string("E at the peak (N/m, within one grid step), ") + row.name,
                   at,
                   row.modulus_at_peak,
                   shared::kStoredPeakModulusRelative);
      log.near_rel(std::string("y_inext, ") + row.name,
                   shared::inextensible_ratio(row.k_bragg),
                   row.inextensible,
                   shared::kStoredClosedFormRelative);
      log.near_rel(std::string("y(E_cap), ") + row.name,
                   shared::damping_ratio(row.k_bragg, shared::kModulusCap),
                   row.at_cap,
                   shared::kStoredClosedFormRelative);
    }
    return log.finish();
  }

  int water() {
    CheckLog log("wake.shared_physics.reference.water");
    const shared::cplx x_band = shared::sea_water_permittivity(shared::kXBandHz);
    const shared::cplx c_band = shared::sea_water_permittivity(shared::kCBandHz);
    log.near_abs("eps_MW X real",
                 x_band.real(),
                 shared::kStoredWaterX[0],
                 shared::kStoredWaterHalfUnit);
    log.near_abs("eps_MW X imag",
                 x_band.imag(),
                 shared::kStoredWaterX[1],
                 shared::kStoredWaterHalfUnit);
    log.near_abs("eps_MW C real",
                 c_band.real(),
                 shared::kStoredWaterC[0],
                 shared::kStoredWaterHalfUnit);
    log.near_abs("eps_MW C imag",
                 c_band.imag(),
                 shared::kStoredWaterC[1],
                 shared::kStoredWaterHalfUnit);
    log.near_abs("|R(0)|^2 clean X",
                 shared::normal_reflectivity(x_band),
                 shared::kStoredCleanReflectivityX,
                 shared::kStoredReflectivityHalfUnit);
    for (const shared::BubbleRow& row : shared::kStoredBubblesX) {
      const shared::cplx eps = shared::bubbly_water(x_band, row.beta);
      const std::string at = " at beta " + std::to_string(row.beta);
      log.near_abs("MG X real" + at, eps.real(), row.eps_real, shared::kStoredWaterHalfUnit);
      log.near_abs("MG X imag" + at, eps.imag(), row.eps_imag, shared::kStoredWaterHalfUnit);
      log.near_abs("|R(0)|^2 X" + at,
                   shared::normal_reflectivity(eps),
                   row.reflectivity,
                   shared::kStoredReflectivityHalfUnit);
    }
    const shared::cplx first = shared::maxwell_garnett_first_order(x_band, 1.0, 1e-3);
    log.at_most("MG against its first-order form at beta 1e-3",
                std::abs(shared::bubbly_water(x_band, 1e-3) - first) / std::abs(first),
                1e-4);
    log.is_true("MG at beta 0 is eps_MW exactly", shared::bubbly_water(c_band, 0.0) == c_band);
    for (const shared::cplx eps : {x_band, c_band, shared::cplx(81.0, 0.0)}) {
      log.near_rel("|G_HH(0)|^2 = |R(0)|^2",
                   std::norm(shared::spm_g(0.0, eps, false)),
                   shared::normal_reflectivity(eps),
                   1e-13);
      log.near_rel("|G_VV(0)|^2 = |R(0)|^2",
                   std::norm(shared::spm_g(0.0, eps, true)),
                   shared::normal_reflectivity(eps),
                   1e-13);
      const auto normal = shared::fresnel(eps, 0.5 * shared::kPi);
      log.near_rel("|Gamma_H(90 deg grazing)|^2 = |R(0)|^2",
                   std::norm(normal[0]),
                   shared::normal_reflectivity(eps),
                   1e-13);
    }
    return log.finish();
  }

  int roughness() {
    CheckLog log("wake.shared_physics.reference.roughness");
    for (std::size_t e = 0; e < shared::kStoredRoughnessModulus.size(); ++e) {
      for (std::size_t i = 0; i < shared::kStoredRoughnessK.size(); ++i) {
        const double k = shared::kStoredRoughnessK[i];
        const double modulus = shared::kStoredRoughnessModulus[e];
        // The half unit plus 1e-4 (the values are this reference's own, with J, so this is a
        // tripwire on the reference).
        log.near_abs("r(k " + std::to_string(k) + ", E " + std::to_string(modulus) + ") at U10 7",
                     shared::roughness_ratio(7.0, k, modulus),
                     shared::kStoredRoughness[e][i],
                     shared::kStoredRoughnessHalfUnit + 1e-4);
      }
    }
    log.is_true("r(k; 0) = 1 exactly", shared::roughness_ratio(7.0, 100.0, 0.0) == 1.0);
    return log.finish();
  }

  int resonance() {
    CheckLog log("wake.shared_physics.reference.resonance");
    for (std::size_t i = 0; i < shared::kStoredResonanceIncidenceDeg.size(); ++i) {
      const double theta = shared::kStoredResonanceIncidenceDeg[i] * shared::kPi / 180.0;
      const double k = shared::bragg_wavenumber(shared::kCBandHz, theta);
      stored(log,
             "E_res,C at " + std::to_string(shared::kStoredResonanceIncidenceDeg[i]) + " deg",
             shared::resonance_modulus(k),
             shared::kStoredResonanceC[i]);
      log.near_abs("X(k_B, E_res) = 1",
                   shared::damping_x(k, shared::resonance_modulus(k)),
                   1.0,
                   1e-13);
    }
    return log.finish();
  }

  // E_lo: the largest E with max over k in [1, k_B(X, 60 deg)] of |y - 1| <= 1e-3 (the
  // Bragg and tilt band), by bisection in ln E.
  double elasticity_low() {
    const double k_top = shared::bragg_wavenumber(shared::kXBandHz, 60.0 * shared::kPi / 180.0);
    const auto excess = [k_top](double modulus) {
      double worst = 0.0;
      for (int i = 0; i <= 2000; ++i) {
        const double k = std::exp(std::log(k_top) * i / 2000.0);
        worst = std::max(worst, std::abs(shared::damping_ratio(k, modulus) - 1.0));
      }
      return worst;
    };
    double low = std::log(1e-9), high = std::log(1e-2);
    for (int step = 0; step < 100; ++step) {
      const double middle = 0.5 * (low + high);
      if (excess(std::exp(middle)) <= 1e-3)
        low = middle;
      else
        high = middle;
    }
    return std::exp(low);
  }

  int axis_ends() {
    CheckLog log("wake.shared_physics.reference.axis_ends");
    stored(log, "E_lo (N/m)", elasticity_low(), shared::kStoredElasticityLow);
    stored(log, "E_hi = E(x = 0.99) (N/m)", shared::kModulusCap, shared::kStoredElasticityHigh);
    return log.finish();
  }

  int clean_spectrum() {
    CheckLog log("wake.shared_physics.reference.clean_spectrum");
    for (const double wind : {3.0, 7.0, 12.0}) {
      const scr::ShortWaveSpectrum reference(scr::wind_from_speed(wind));
      const shared::DampedSpectrum clean(wind, 0.0);
      bool identical = true;
      for (int i = 0; i <= 80; ++i) {
        const double k = std::pow(10.0, -1.0 + 5.0 * i / 80.0);
        for (const double phi : {0.0, 0.7, 2.0, shared::kPi}) {
          identical = identical && clean.saturation(k, phi) == reference.saturation(k, phi);
        }
      }
      log.is_true("damped spectrum at E = 0 equals the sea-clutter reference bitwise, U10 " +
                      std::to_string(wind),
                  identical);
    }
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: curf_wake_shared_physics_reference_test <check>\n";
    return 2;
  }
  const std::string check = argv[1];
  if (check == "eos") return eos();
  if (check == "damping") return damping();
  if (check == "water") return water();
  if (check == "roughness") return roughness();
  if (check == "resonance") return resonance();
  if (check == "axis_ends") return axis_ends();
  if (check == "clean_spectrum") return clean_spectrum();
  std::cerr << "unknown check " << check << '\n';
  return 2;
}
