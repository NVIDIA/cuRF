// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host checks of the mechanism references (mechanism_reference.hpp). They need no mechanism:
//   nested_mean    the decided per-patch model (resolved Gaussian tilt outside, the patch
//                  table inside, the polarization rotation, forward-face placement of breakers
//                  whose sigma0 is taken at the nominal look) averaged by quadrature reproduces
//                  the calibrated mean T within 0.2 dB per polarization;
//   linear_theory  on a one-wave sea the exact first harmonic of the tilt modulation equals
//                  linear theory -i (k.h) d ln sigma / d theta within the third-order remainder;
//                  the relaxation scheme (exact integration, D piecewise linear) reaches
//                  the closed-form steady state i Omega S / (r - i Omega) within its O(dt^2) bound;
//   doppler_model  the binomial pool capacity against a direct CDF sum; the Blackman-Tukey
//                  chain keeps the model centroid (circular centroid, within its derived bias
//                  bound); the Doppler models of doppler_centroid_cdop and
//                  doppler_spectrum (mechanism_modal_sea_test.cu) are reported.
// Arguments: the check name. FP64, host only.

#include "mechanism_reference.hpp"

#include <cmath>
#include <complex>
#include <curf/core/constants.hpp>
#include <iostream>
#include <string>
#include <vector>

#include "test_support.hpp"

namespace {

  namespace ref = sea_clutter_test::reference;
  namespace mref = sea_clutter_test::mechanism_reference;
  using sea_clutter_test::CheckLog;
  constexpr double kDeg = ref::kPi / 180.0;

  // Bound: 0.2 dB (4.7%) per polarization, the KHCC Fig. 12 reading accuracy, taken
  // as the level below which a mean difference is not observable against the published curves.
  int nested_mean() {
    CheckLog log("nested_mean");
    const double bound = std::pow(10.0, 0.02) - 1.0;
    struct Case {
      const char* name;
      double frequency_hz, wind_mps;
      ref::SeaState sea;
      double phi_h;
    };
    const Case cases[] = {{"C SS3 upwind", 5.405e9, 6.5, mref::kSeaState3, ref::kPi},
                          {"C SS3 crosswind", 5.405e9, 6.5, mref::kSeaState3, 0.5 * ref::kPi},
                          {"X SS4 upwind", 9.65e9, 9.0, mref::kSeaState4, ref::kPi}};
    for (const Case& c : cases) {
      mref::NestedCase nc;
      nc.frequency_hz = c.frequency_hz;
      nc.wind_mps = c.wind_mps;
      nc.spacing_m = 2.0;
      nc.bands = mref::bands_of(ref::SeaSpectrum(c.sea), ref::kPi / nc.spacing_m);
      nc.theta = 35.0 * kDeg;
      nc.phi_h = c.phi_h;
      const mref::NestedResult r = mref::nested_mean(nc);
      log.note(std::string(c.name) + ": resolved slope std " +
               std::to_string(r.resolved_slope_std));
      for (int p = 0; p < 2; ++p) {
        const std::string pol = p == 0 ? " HH" : " VV";
        log.near_rel(std::string(c.name) + pol + " nested mean / T",
                     r.nested[p],
                     r.calibrated[p],
                     bound);
        log.note(std::string(c.name) + pol + " components / T: toward " +
                 std::to_string(r.component[p][0] / r.calibrated[p]) + ", away " +
                 std::to_string(r.component[p][1] / r.calibrated[p]) + ", specular " +
                 std::to_string(r.component[p][2] / r.calibrated[p]) + ", breaking " +
                 std::to_string(r.component[p][3] / r.calibrated[p]) + "; without the rotation " +
                 std::to_string(r.nested_no_rotation[p] / r.calibrated[p]) + "; factors P " +
                 std::to_string(r.factors[p].polarized) + " b " +
                 std::to_string(r.factors[p].breaking));
      }
      log.note(std::string(c.name) +
               " VV breaking / decided (nominal sigma_wb): local-incidence sigma_wb " +
               "with the forward-face weight (rejected) " +
               std::to_string(r.breaking_local_forward / r.component[1][3]) +
               ", local-incidence with p = q " +
               std::to_string(r.breaking_local_uniform / r.component[1][3]));
    }
    return log.finish();
  }

  int linear_theory() {
    CheckLog log("linear_theory");
    const double frequency = 5.405e9, wind = 10.0, theta = 35.0 * kDeg, epsilon = 0.05;
    const double k_wave = ref::kTwoPi / 32.0, omega = std::sqrt(curf::kStandardGravity * k_wave);
    const ref::Sigma0Model patch(frequency, wind, mref::kJoinK, ref::SeaMoments{});
    for (const double phi_h : {0.0, ref::kPi}) {
      const double along = std::cos(phi_h);  // k.h for a wave traveling with the wind
      const std::string look = phi_h == 0.0 ? "downwind" : "upwind";
      const auto sigma = [&](double t, int c) {
        const mref::PatchValues v = mref::patch_values(patch, t, phi_h);
        return c == 0   ? v.bragg[1][0]
               : c == 1 ? v.bragg[1][1]
               : c == 2 ? v.specular
                        : v.bragg[0][0];
      };
      const char* names[] = {"VV toward", "VV away", "specular", "HH toward"};
      for (int c = 0; c < 4; ++c) {
        const double h = 1e-3;
        const double s0 = sigma(theta, c), sp = sigma(theta + h, c), sm = sigma(theta - h, c);
        const double sp2 = sigma(theta + 2 * h, c), sm2 = sigma(theta - 2 * h, c);
        const double m1 = (sp - sm) / (2 * h) / s0;
        const double m2 = (sp - 2 * s0 + sm) / (h * h) / s0;
        const double m3 = (sp2 - 2 * sp + 2 * sm - sm2) / (2 * h * h * h) / s0;
        const int n = 64;
        std::vector<double> values(n);
        double mean = 0.0;
        for (int j = 0; j < n; ++j) {
          const double psi = ref::kTwoPi * j / n;
          const double zx = -epsilon * along * std::sin(psi);  // slope along the look, c = 0
          values[j] = sigma(mref::facet(theta, zx, 0.0).theta_l, c);
          mean += values[j] / n;
        }
        std::complex<double> exact = 0.0;
        for (int j = 0; j < n; ++j)
          exact += 2.0 / n * (values[j] / mean - 1.0) *
                   std::exp(std::complex<double>(0.0, -ref::kTwoPi * j / n)) / epsilon;
        const std::complex<double> linear(0.0, -along * m1);
        const double remainder =
            epsilon * epsilon *
                (std::abs(m3) / 8.0 + std::abs(m1 * m2) / 4.0 + std::abs(m1) / 4.0) +
            1e-6;
        log.near_abs(look + " " + names[c] + " tilt MTF, real part",
                     exact.real(),
                     linear.real(),
                     remainder);
        log.near_abs(look + " " + names[c] + " tilt MTF, imaginary part",
                     exact.imag(),
                     linear.imag(),
                     remainder);
      }
      // db/dt = -r b + S D, D = -A Omega K sin(psi) piecewise linear between pulses.
      for (const ref::BraggDirection direction :
           {ref::BraggDirection::toward, ref::BraggDirection::away}) {
        const ref::ModulationCoefficients co = patch.modulation(theta, phi_h, direction);
        const std::string name =
            look + (direction == ref::BraggDirection::toward ? " toward" : " away");
        if (!(co.rate_per_s > 0.0)) {
          log.note(name + ": r = 0, not modulated");
          continue;
        }
        const double dt = 0.05, amplitude = epsilon / k_wave;
        const auto divergence = [&](double t) {
          return -amplitude * omega * k_wave * std::sin(-omega * t);
        };
        double b = co.forcing * divergence(0.0) / co.rate_per_s;  // steady state of the first D
        const double r = co.rate_per_s, e = std::exp(-r * dt);
        const double phi2 = (r * dt - 1.0 + e) / (r * r * dt), phi1 = (1.0 - e) / r - phi2;
        // Fit b = a cos(psi) + c sin(psi) + d over t in [20, 40] s, psi = -Omega t (label 0).
        double sxx[3][3] = {}, sxy[3] = {};
        for (int step = 1; step * dt <= 40.0 + 1e-9; ++step) {
          const double t = step * dt;
          b = e * b + co.forcing * (divergence(t - dt) * phi1 + divergence(t) * phi2);
          if (t < 20.0) continue;
          const double basis[3] = {std::cos(-omega * t), std::sin(-omega * t), 1.0};
          for (int i = 0; i < 3; ++i) {
            sxy[i] += basis[i] * b;
            for (int j = 0; j < 3; ++j) sxx[i][j] += basis[i] * basis[j];
          }
        }
        // Solve the 3x3 normal equations (Cramer).
        const auto det3 = [](double m[3][3]) {
          return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
                 m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                 m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        };
        double coefficients[3];
        for (int k = 0; k < 3; ++k) {
          double m[3][3];
          for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) m[i][j] = j == k ? sxy[i] : sxx[i][j];
          coefficients[k] = det3(m) / det3(sxx);
        }
        const std::complex<double> measured(coefficients[0] / epsilon, -coefficients[1] / epsilon);
        const std::complex<double> closed = ref::relaxation_response(co, omega);
        const double bound = std::abs(closed) * (ref::square(omega * dt) / 6.0) + 1e-9;
        log.near_abs(name + " relaxation steady state, real part",
                     measured.real(),
                     closed.real(),
                     bound);
        log.near_abs(name + " relaxation steady state, imaginary part",
                     measured.imag(),
                     closed.imag(),
                     bound);
      }
    }
    return log.finish();
  }

  int doppler_model() {
    CheckLog log("doppler_model");
    // Pool capacity: P(K > c) <= 1e-9 < P(K > c - 1), by a direct lower-tail sum.
    for (const auto& [n, q] :
         {std::pair<std::int64_t, double>{512, 0.02}, {65536, 0.015}, {4096, 0.04}}) {
      const std::int64_t c = mref::binomial_capacity(n, q);
      long double cdf = 0.0L, at_c = 0.0L, below = 0.0L;
      for (std::int64_t k = 0; k <= c; ++k) {
        const long double term = std::exp(static_cast<long double>(
            std::lgamma(n + 1.0) - std::lgamma(k + 1.0) - std::lgamma(n - k + 1.0) +
            k * std::log(q) + (n - k) * std::log1p(-q)));
        cdf += term;
        if (k == c - 1) below = cdf;
      }
      at_c = cdf;
      log.at_most("n " + std::to_string(n) + " q " + std::to_string(q) +
                      ": P(K > c), c = " + std::to_string(c),
                  static_cast<double>(1.0L - at_c),
                  1.2e-9);
      log.at_least("P(K > c - 1)", static_cast<double>(1.0L - below), 0.8e-9);
    }
    // The doppler_spectrum cases (C VV, SS3, U10 7 m/s): the models' centroids beside CDOP, and the
    // Blackman-Tukey chain on the decided footprint model.
    for (const double incidence : {20.0, 30.0, 40.0}) {
      for (const double phi_h : {ref::kPi, 0.0}) {
        mref::DopplerCase dc;
        dc.bands = mref::bands_of(ref::SeaSpectrum(mref::kSeaState3), ref::kPi / dc.spacing_m);
        dc.theta = incidence * kDeg;
        dc.phi_h = phi_h;
        const mref::DopplerPair models = mref::doppler_models(dc);
        const double wavelength = curf::kSpeedOfLight / dc.frequency_hz;
        double cdop = 0.0;
        for (const auto& v : mref::kCdopVv7)
          if (v.incidence_deg == incidence) cdop = phi_h == 0.0 ? v.downwind_hz : v.upwind_hz;
        log.note("theta " + std::to_string(incidence) + (phi_h == 0.0 ? " downwind" : " upwind") +
                 ": CDOP " + std::to_string(mref::asar_hz_to_los(cdop)) +
                 " m/s, semi-analytic model " +
                 std::to_string(mref::model_centroid_mps(models.physics_footprint)) + ", decided " +
                 std::to_string(mref::model_centroid_mps(models.decided_footprint)) + "; tau_c " +
                 std::to_string(models.tau_c_s) + " s, sigma resolved/total/cell " +
                 std::to_string(models.resolved_sigma_mps) + "/" +
                 std::to_string(models.total_sigma_mps) + "/" +
                 std::to_string(models.cell_sigma_mps) + " m/s");
        const double dt = 1.0 / 400.0;
        std::vector<std::complex<double>> acf(64);
        for (int m = 0; m < 64; ++m)
          acf[m] = mref::model_acf(models.decided_footprint, wavelength, m * dt);
        const mref::SpectrumMeasures s = mref::measures(mref::blackman_tukey(acf, dt, 1024), dt);
        const double first_moment =
            2.0 * mref::model_centroid_mps(models.decided_footprint) / wavelength;
        const double bias =
            mref::circular_centroid_bias_bound_hz(models.decided_footprint, wavelength, dt);
        log.note("linear moment over the principal band " + std::to_string(s.linear_centroid_hz) +
                 " Hz (wrap-biased); first-order prediction f_c (1 - f_s S(f_s/2)) = " +
                 std::to_string(s.centroid_hz * (1.0 - s.edge_density)) + ", f_s S(f_s/2) " +
                 std::to_string(s.edge_density));
        // The circular centroid of an exact model ACF is arg R(dt)/(2 pi dt) (the lag window is
        // 1 at lag 0 and real at lag 1; 1024 bins hold 64 lags without aliasing). With the breaker
        // mixture the lines differ in width, so it departs from the first moment by the
        // reweighting term of `bias`; the Taylor bound is reported, the exact departure is checked.
        const double exact = std::arg(mref::model_acf(models.decided_footprint, wavelength, dt)) /
                             (2.0 * mref::kPi * dt);
        log.note("derived bias bound of the circular centroid (Hz, reported): " +
                 std::to_string(bias));
        log.at_most("exact circular-centroid departure from the first moment (Hz)",
                    std::abs(exact - first_moment),
                    0.05);
        log.near_abs(
            "Blackman-Tukey circular centroid of the decided model (Hz), against its exact arg "
            "R(dt)",
            s.centroid_hz,
            exact,
            1e-6);
        log.near_abs("Blackman-Tukey circular centroid of the decided model (Hz)",
                     s.centroid_hz,
                     first_moment,
                     0.05);
      }
    }
    const ref::ShortWaveSpectrum c7(ref::wind_from_speed(7.0));
    log.note("breaker speed u_b (1/4 Y19, C, 7 m/s): " +
             std::to_string(mref::breaker_speed(c7, ref::radar_wavenumber(5.405e9))) + " m/s");
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  if (check == "nested_mean") return nested_mean();
  if (check == "linear_theory") return linear_theory();
  if (check == "doppler_model") return doppler_model();
  std::cerr << "unknown check: " << check << '\n';
  return 2;
}
