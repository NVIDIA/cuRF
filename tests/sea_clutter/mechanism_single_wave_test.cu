// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief GPU checks of curf.sea_clutter.ocean on a one-wave Gerstner sea.
 *
 * Expected values come from closed-form theory, the FP64 references (sigma0_reference.hpp,
 * mechanism_reference.hpp) and published values; never from C++ output.
 *
 * - single_wave_kinematics: Lagrangian positions, velocities, carrier Doppler from the phase
 *   history, velocity transfer (bunching) on a one-wave Gerstner sea.
 * - single_wave_tilt: per-carrier power = the calibrated table at the local facet x
 *   Delta^2 max(J, J_floor); folding counters.
 * - single_wave_hydrodynamic: b(t) against the exact relaxation recursion with the reference
 *   r, S from the bounded start.
 */

#include "mechanism_checks.hpp"

namespace mechanism_checks {

  namespace {

    // Look-frame slopes (x along the horizontal look) of a scene-frame slope.
    void look_slopes(const Look& look,
                     double sx,
                     double sy,
                     double& zx,
                     double& zy,
                     double& phi_h) {
      const double h = std::hypot(look.l[0], look.l[1]);
      const double hx = look.l[0] / h, hy = look.l[1] / h;
      zx = sx * hx + sy * hy;
      zy = -sx * hy + sy * hx;
      phi_h = std::atan2(hy, hx);  // the wind blows toward +x
    }

  }  // namespace

  // ---- single_wave_kinematics ----
  int single_wave_kinematics() {
    CheckLog log("single_wave_kinematics");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    const WaveParams w = one_wave(1.0);
    const double eps = w.amplitude_m * w.wavenumber, A = w.amplitude_m, omega = w.omega();
    MechanismConfig mc;
    mc.origin_m[0] = mc.origin_m[1] = -32.0;
    mc.extent_m[0] = mc.extent_m[1] = 64.0;
    mc.spacing_m = 1.0;
    mc.speckle = mc.breaking = mc.modulation = false;
    const double k_r = radar_k(mc.frequency_hz), lambda = wavelength(mc.frequency_hz);
    for (const double look_azimuth : {kDownwind, kCrosswind}) {
      const std::string name = look_azimuth == kDownwind ? "downwind" : "crosswind";
      TestSea sea(w);
      Run run;
      if (!run.start(log, runtime, sea, mc, 128)) return log.finish();
      const std::array<double, 3> tx = tx_for(kTheta, look_azimuth, kSlant);
      std::vector<double> times;
      for (int k = 0; k < 64; ++k) {
        times.push_back(0.05 * k);
        times.push_back(0.05 * k + 0.001);
      }
      Carriers c;
      if (!run.run(log, rows_at(times, tx, mc.frequency_hz), 0, &c)) return log.finish();
      const std::int64_t patches = 64 * 64;
      double pos_err = 0, vel_err = 0, dop_err[3] = {0, 0, 0}, cons_err = 0;
      std::complex<double> harmonic = 0.0, transfer = 0.0;
      std::int64_t samples = 0;
      const double dop_tol = 2.0 / lambda * (eps * A * omega + 2e-3) + 0.05;
      for (std::int64_t p = 0; p < patches; ++p) {
        const auto g = grid_point(mc, 64, p);
        for (int k = 0; k < 64; ++k) {
          const double t0 = kEnvOffset + 0.05 * k, tm = t0 + 0.0005;
          const double psi0 = wave_phase(w, g[0], g[1], t0), psi = wave_phase(w, g[0], g[1], tm);
          const double x0[3] = {g[0] - A * std::sin(psi0), g[1], A * std::cos(psi0)};
          const double u0[3] = {A * omega * std::cos(psi0), 0.0, A * omega * std::sin(psi0)};
          const double* s = c.p(2 * k, carrier_of(p, 2));
          const float* v = c.v(2 * k, carrier_of(p, 2));
          for (int a = 0; a < 3; ++a) {
            pos_err = std::max(pos_err, std::abs(s[a] - x0[a]));
            vel_err = std::max(vel_err, std::abs(v[a] - u0[a]));
          }
          const double xm[3] = {g[0] - A * std::sin(psi), g[1], A * std::cos(psi)};
          const double um[3] = {A * omega * std::cos(psi), 0.0, A * omega * std::sin(psi)};
          const Look look = look_of(tx, xm);
          const double v_orb = -(look.l[0] * um[0] + look.l[1] * um[1] + look.l[2] * um[2]);
          const double slope = -A * w.wavenumber * std::sin(psi) / (1.0 - eps * std::cos(psi));
          double zx, zy, phi_h;
          look_slopes(look, slope, 0.0, zx, zy, phi_h);
          const double theta_l = mref::facet(look.theta, zx, zy).theta_l;
          const double c_b =
              mref::bragg_phase_speed(2.0 * k_r * std::sin(theta_l)) * std::sin(look.theta);
          for (int j = 0; j < 3; ++j) {
            const std::complex<double> a0 = phasor(c, 2 * k, carrier_of(p, j), 1, tx, k_r);
            const std::complex<double> a1 = phasor(c, 2 * k + 1, carrier_of(p, j), 1, tx, k_r);
            const double f = std::arg(a1 * std::conj(a0)) / (2.0 * mref::kPi * 0.001);
            const double expected = 2.0 / lambda * (v_orb + (j == 0 ? c_b : j == 1 ? -c_b : 0.0));
            dop_err[j] = std::max(dop_err[j], std::abs(f - expected));
            const float* vr = c.v(2 * k, carrier_of(p, j));
            const Look lr = look_of(tx, c.p(2 * k, carrier_of(p, j)));
            const double reported = -(lr.l[0] * vr[0] + lr.l[1] * vr[1] + lr.l[2] * vr[2]);
            cons_err = std::max(cons_err, std::abs(reported - lambda * f / 2.0));
            if (j == 2) {
              const double h = std::hypot(look.l[0], look.l[1]);
              const double v_lin = A * omega *
                                   (-std::sin(look.theta) * (look.l[0] / h) * std::cos(psi) +
                                    std::cos(look.theta) * std::sin(psi));
              const std::complex<double> e = std::exp(std::complex<double>(0.0, -psi));
              harmonic += (lambda * f / 2.0 - v_lin) * e;
              transfer += (lambda * f / 2.0) * e;
              ++samples;
            }
          }
        }
      }
      log.at_most(name + ": specular position - label-g particle (m)", pos_err, eps * A + 1e-4);
      log.at_most(name + ": specular velocity - label-g particle (m/s)",
                  vel_err,
                  eps * A * omega + 1e-5);
      const char* comp[] = {"Bragg toward", "Bragg away", "specular"};
      for (int j = 0; j < 3; ++j)
        log.at_most(name + ": " + comp[j] +
                        " Doppler from the phase history - 2 (v_orb +- c_B) / lambda (Hz)",
                    dop_err[j],
                    dop_tol);
      log.at_most(name + ": reported LOS velocity - phase-history velocity (m/s)",
                  cons_err,
                  eps * A * omega + 2e-3);
      const double residual = std::abs(harmonic) * 2.0 / samples;
      log.at_most(name + ": velocity transfer, first harmonic of the residual (m/s)",
                  residual,
                  3.0 * eps * eps * A * omega + 2e-3);
      const std::complex<double> t_v = transfer * 2.0 / static_cast<double>(samples) / A;
      const std::complex<double> t_lin =
          omega *
          std::complex<double>(-std::sin(kTheta) * std::cos(look_azimuth), -std::cos(kTheta));
      log.note(name + ": T_v measured (" + std::to_string(t_v.real()) + ", " +
               std::to_string(t_v.imag()) + ") linear (" + std::to_string(t_lin.real()) + ", " +
               std::to_string(t_lin.imag()) + ") 1/s");
    }
    return log.finish();
  }

  // ---- single_wave_tilt ----
  int single_wave_tilt() {
    CheckLog log("single_wave_tilt");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    MechanismConfig mc;
    mc.origin_m[0] = -32.0;
    mc.origin_m[1] = -4.0;
    mc.extent_m[0] = 64.0;
    mc.extent_m[1] = 8.0;
    mc.spacing_m = 1.0;
    mc.speckle = mc.breaking = mc.modulation = false;
    const std::int64_t nx = 64, patches = 64 * 8;
    for (const bool clamp : {false, true}) {
      for (const double look_azimuth : {kDownwind, kUpwind}) {
        const std::string name = std::string(look_azimuth == kDownwind ? "downwind" : "upwind") +
                                 (clamp ? " J clamp" : "");
        WaveParams w = one_wave(0.0);
        if (clamp) {
          w.jacobian_override = true;
          w.jacobian_mean = 0.0;
          w.jacobian_swing = 1.0;  // J = cos(psi): folded on half the phases
        }
        const double A = w.amplitude_m, eps = A * w.wavenumber;
        TestSea sea(w);
        const std::array<double, 6> m = sea.moments(0.0, mref::kJoinK);
        const ref::Calibration calibration(mc.frequency_hz,
                                           w.wind_mps,
                                           mref::kJoinK,
                                           ref::SeaMoments{m[0], m[1], m[2], m[3], m[4], m[5]});
        const ref::Sigma0Model model(mc.frequency_hz,
                                     w.wind_mps,
                                     mref::kJoinK,
                                     ref::SeaMoments{},
                                     calibration.breaking_scale());
        const mref::PatchTable table(model,
                                     kTheta - 0.08,
                                     kTheta + 0.08,
                                     0.01 * kDeg,
                                     look_azimuth,
                                     look_azimuth,
                                     1.0);
        const Factors f = factors(calibration, kTheta, look_azimuth);
        Run run;
        if (!run.start(log, runtime, sea, mc, 16)) return log.finish();
        const std::array<double, 3> tx = tx_for(kTheta, look_azimuth, kSlant);
        std::vector<double> times;
        for (int n = 0; n < 16; ++n) times.push_back(0.25 * n);
        Carriers c;
        if (!run.run(log, rows_at(times, tx, mc.frequency_hz), 0, &c)) return log.finish();
        double worst = 0.0;
        std::complex<double> mtf = 0.0;
        double mean_power = 0.0;
        std::int64_t folded = 0, clamped = 0, edge = 0;
        for (std::int64_t p = 0; p < patches; ++p) {
          const auto g = grid_point(mc, nx, p);
          for (int n = 0; n < 16; ++n) {
            const double psi = wave_phase(w, g[0], g[1], kEnvOffset + 0.25 * n);
            const double x[3] = {g[0], g[1], A * std::cos(psi)};
            const Look look = look_of(tx, x);
            double zx, zy, phi_h;
            look_slopes(look, -A * w.wavenumber * std::sin(psi), 0.0, zx, zy, phi_h);
            const Expected e = expect(table, f, look.theta, look_azimuth, zx, zy, 0.0);
            const double jac = clamp ? std::cos(psi) : 1.0;
            const double area = mc.spacing_m * mc.spacing_m * std::max(jac, mref::kJacobianFloor);
            if (clamp) {
              folded += jac <= 0.0;
              clamped += jac < mref::kJacobianFloor;
              edge += std::abs(jac) < 1e-6 || std::abs(jac - mref::kJacobianFloor) < 1e-6;
            }
            for (int pol = 0; pol < 2; ++pol)
              for (int j = 0; j < 3; ++j) {
                const double measured =
                    std::norm(std::complex<double>(c.s(n, carrier_of(p, j), pol)));
                const double expected = e.power[pol][j] * area;
                const double tolerance =
                    mref::kTableRelative * e.total[pol] * area + 1e-6 * expected + 1e-30;
                worst = std::max(worst, std::abs(measured - expected) / tolerance);
                if (pol == 1 && j == 0 && !clamp) {
                  mtf += measured * std::exp(std::complex<double>(0.0, -psi));
                  mean_power += measured;
                }
              }
          }
        }
        log.at_most(name + ": per-carrier power error / (table budget of the total + float)",
                    worst,
                    1.0);
        if (!clamp) {
          const double h = 1e-3;
          const double s0 = table.at(kTheta, look_azimuth).bragg[1][0];
          const double m1 = (std::log(table.at(kTheta + h, look_azimuth).bragg[1][0]) -
                             std::log(table.at(kTheta - h, look_azimuth).bragg[1][0])) /
                            (2 * h);
          const std::complex<double> measured = 2.0 * mtf / mean_power / eps;
          log.note(name + ": VV toward tilt MTF measured (" + std::to_string(measured.real()) +
                   ", " + std::to_string(measured.imag()) + "), linear (0, " +
                   std::to_string(-std::cos(look_azimuth) * m1) + "); sigma " + std::to_string(s0));
        } else {
          std::array<unsigned long long, 4> d{};
          if (run.diagnostics(log, d)) {
            log.equal(name + ": evaluations counter",
                      static_cast<std::int64_t>(d[3]),
                      patches * 16);
            log.at_most(name + ": |folded counter - J <= 0 count|",
                        std::abs(static_cast<double>(d[1]) - static_cast<double>(folded)),
                        static_cast<double>(edge));
            log.at_most(name + ": |clamped counter - J < J_floor count|",
                        std::abs(static_cast<double>(d[2]) - static_cast<double>(clamped)),
                        static_cast<double>(edge));
          }
        }
      }
    }
    return log.finish();
  }

  // ---- single_wave_hydrodynamic ----
  int single_wave_hydrodynamic() {
    CheckLog log("single_wave_hydrodynamic");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    MechanismConfig mc;
    mc.origin_m[0] = -32.0;
    mc.origin_m[1] = -4.0;
    mc.extent_m[0] = 64.0;
    mc.extent_m[1] = 8.0;
    mc.spacing_m = 1.0;
    mc.speckle = mc.breaking = false;
    const std::int64_t nx = 64, patches = 64 * 8;
    const WaveParams w = one_wave(0.0);
    const double A = w.amplitude_m, K = w.wavenumber, omega = w.omega(), eps = A * K;
    const ref::Sigma0Model model(mc.frequency_hz, w.wind_mps, mref::kJoinK, ref::SeaMoments{});
    const double dt = 0.05;
    // The bounded start: Omega^2 = g^2 (m_0 + m_1) / m_4 of the moments the mechanism receives over
    // [0, pi / spacing) (here the one wave's: Omega^2 = g K, its own frequency squared).
    const double frequency_sq =
        mref::resolved_frequency_sq(TestSea(w).moments(0.0, mref::kPi / mc.spacing_m));
    for (const double look_azimuth : {kDownwind, kUpwind}) {
      const std::string name = look_azimuth == kDownwind ? "downwind" : "upwind";
      const std::array<double, 3> tx = tx_for(kTheta, look_azimuth, kSlant);
      Carriers on[2], off[2];
      for (const bool modulation : {true, false}) {
        TestSea sea(w);
        MechanismConfig cfg = mc;
        cfg.modulation = modulation;
        Run run;
        if (!run.start(log, runtime, sea, cfg, 80)) return log.finish();
        for (int b = 0; b < 2; ++b) {
          std::vector<double> times;
          for (int n = 0; n < 80; ++n) times.push_back(dt * (80 * b + n));
          if (!run.run(log,
                       rows_at(times, tx, cfg.frequency_hz, 1 + 80 * b),
                       b,
                       modulation ? &on[b] : &off[b]))
            return log.finish();
        }
      }
      double worst = 0.0, pol_diff = 0.0;
      std::complex<double> fit[2] = {0.0, 0.0};
      int fitted = 0;
      for (std::int64_t p = 0; p < patches; ++p) {
        const auto g = grid_point(mc, nx, p);
        for (int d = 0; d < 2; ++d) {
          const ref::BraggDirection direction =
              d == 0 ? ref::BraggDirection::toward : ref::BraggDirection::away;
          double b_exp = 0.0, d_prev = 0.0, largest = 0.0;
          std::vector<double> expected(160), measured(160);
          for (int n = 0; n < 160; ++n) {
            const double t = kEnvOffset + dt * n;
            const double psi = wave_phase(w, g[0], g[1], t);
            const double x[3] = {g[0], g[1], A * std::cos(psi)};
            const Look look = look_of(tx, x);
            double zx, zy, phi_h;
            look_slopes(look, -A * K * std::sin(psi), 0.0, zx, zy, phi_h);
            const mref::Facet facet = mref::facet(look.theta, zx, zy);
            const ref::ModulationCoefficients co =
                model.modulation(facet.theta_l, look_azimuth + facet.delta, direction);
            const double div = -A * omega * K * std::sin(psi);
            if (!mref::modulated(co.rate_per_s, frequency_sq)) {
              b_exp = 0.0;  // r <= 0 or r < Omega / 10
            } else if (n == 0) {
              b_exp = mref::modulation_start(co.forcing, co.rate_per_s, frequency_sq) * div;
            } else {
              const double r = co.rate_per_s, e = std::exp(-r * dt);
              const double phi2 = (r * dt - 1.0 + e) / (r * r * dt), phi1 = (1.0 - e) / r - phi2;
              b_exp = e * b_exp + co.forcing * (d_prev * phi1 + div * phi2);
            }
            d_prev = div;
            // The Bragg power is multiplied by max(0, 1 + b), so P_on/P_off - 1 is
            // max(0, 1 + b) - 1; the tolerance keeps max|b|.
            expected[n] = std::max(0.0, 1.0 + b_exp) - 1.0;
            largest = std::max(largest, std::abs(b_exp));
            const Carriers& c_on = on[n / 80];
            const Carriers& c_off = off[n / 80];
            const int row = n % 80;
            double ratio[2];
            for (int pol = 0; pol < 2; ++pol)
              ratio[pol] =
                  std::norm(std::complex<double>(c_on.s(row, carrier_of(p, d), pol))) /
                      std::norm(std::complex<double>(c_off.s(row, carrier_of(p, d), pol))) -
                  1.0;
            measured[n] = ratio[1];
            pol_diff = std::max(pol_diff,
                                std::abs(ratio[0] - ratio[1]) / (1e-5 + 1e-5 * std::abs(ratio[1])));
            if (t - kEnvOffset >= 3.0) {
              fit[d] += ratio[1] * std::exp(std::complex<double>(0.0, -psi));
              if (d == 0) ++fitted;
            }
          }
          for (int n = 0; n < 160; ++n)
            worst = std::max(worst,
                             std::abs(measured[n] - expected[n]) /
                                 (mref::kCoefficientRelative * largest + 2e-6));
        }
      }
      log.at_most(name + ": |b - exact relaxation recursion| / (2% max|b| + float)", worst, 1.0);
      log.at_most(name + ": HH and VV modulation ratios differ (/1e-5)", pol_diff, 1.0);
      for (int d = 0; d < 2; ++d) {
        const ref::ModulationCoefficients co =
            model.modulation(kTheta,
                             look_azimuth,
                             d == 0 ? ref::BraggDirection::toward : ref::BraggDirection::away);
        const std::complex<double> m = 2.0 * fit[d] / static_cast<double>(fitted) / eps;
        const std::complex<double> closed = ref::relaxation_response(co, omega);
        log.note(name + (d == 0 ? " toward" : " away") + ": steady-state b/(KA) measured (" +
                 std::to_string(m.real()) + ", " + std::to_string(m.imag()) + "), closed form (" +
                 std::to_string(closed.real()) + ", " + std::to_string(closed.imag()) + ")");
      }
    }
    return log.finish();
  }

}  // namespace mechanism_checks
