// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief GPU checks of curf.sea_clutter.ocean on a calm resolved sea and its breakers.
 *
 * Expected values come from closed-form theory, the FP64 references (sigma0_reference.hpp,
 * mechanism_reference.hpp) and published values; never from C++ output.
 *
 * - calm_sea_power: calm resolved sea: per-component power, breakers (fraction q, power, share),
 *   speckle statistics, co-pol phase and coherence.
 * - speckle_decorrelation: exp(-dt/tau_c) and the Bragg lines on a calm sea.
 * - breaker_slots: forward-face placement, 1 s slots, independence, overflow.
 */

#include "mechanism_checks.hpp"

namespace mechanism_checks {

  int uniform_current_phase() {
    class CurrentSea final : public TestSea, public curf::ISeaCurrent {
     public:
      using TestSea::TestSea;
      void surface_current_mps(double* out) const noexcept override {
        out[0] = 1;
        out[1] = 0;
      }
    };

    CheckLog log("uniform_current_phase");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    CalmCase calm;
    MechanismConfig config = calm_config(9.5e9);
    config.speckle = false;
    const double cutoff = mref::kPi / config.spacing_m;
    TestSea still(calm.wave, kAllFields, &calm.spectrum, cutoff);
    CurrentSea moving(calm.wave, kAllFields, &calm.spectrum, cutoff);
    Run baseline, current;
    if (!baseline.start(log, runtime, still, config, 2) ||
        !current.start(log, runtime, moving, config, 2))
      return log.finish();
    const std::array<double, 3> tx = tx_for(kTheta, kDownwind, kSlant);
    double max_error = 0;
    int checked = 0;
    for (int block = 0; block < 2; ++block) {
      const std::vector<double> times{0.1 + block * 0.002, 0.101 + block * 0.002};
      const std::vector<Row> rows = rows_at(times, tx, config.frequency_hz, 1 + 2 * block);
      Carriers before, after;
      if (!baseline.run(log, rows, block, &before) || !current.run(log, rows, block, &after))
        return log.finish();
      for (int row = 0; row < 2; ++row)
        for (int component = 0; component < 3; ++component) {
          const double* position = before.p(row, carrier_of(0, component));
          const double x = position[0] - tx[0], y = position[1] - tx[1], z = position[2] - tx[2];
          const double delta = std::hypot(x + times[row], y, z) - std::hypot(x, y, z);
          const std::complex<double> initial = before.s(row, carrier_of(0, component), 0);
          if (std::abs(initial) == 0) continue;
          const std::complex<double> expected =
              std::polar(1.0, -2 * radar_k(config.frequency_hz) * delta);
          const std::complex<double> observed = after.s(row, carrier_of(0, component), 0);
          max_error = std::max(max_error, std::abs(observed / initial - expected));
          ++checked;
        }
    }
    log.near_abs("nonzero Bragg and specular carriers", checked, 12, 0);
    log.near_abs("maximum complex phase error", max_error, 0, 2e-6);
    return log.finish();
  }

  // ---- calm_sea_power ----
  int calm_sea_power() {
    CheckLog log("calm_sea_power");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    CalmCase calm;
    const MechanismConfig base = calm_config(5.405e9);
    const double k_cut = mref::kPi / base.spacing_m;
    const std::int64_t nx = 64, patches = 64 * 64;
    const ref::Calibration calibration(base.frequency_hz,
                                       9.0,
                                       mref::kJoinK,
                                       calm.spectrum.moments(k_cut, mref::kJoinK));
    const ref::Sigma0Model model(base.frequency_hz,
                                 9.0,
                                 mref::kJoinK,
                                 calm.spectrum.moments(k_cut, mref::kJoinK),
                                 calibration.breaking_scale());
    const double q = model.breaking().fraction;
    const mref::PatchTable
        table(model, kTheta - 0.005, kTheta + 0.005, 0.01 * kDeg, kUpwind, kUpwind, 1.0);
    const Factors f = factors(calibration, kTheta, kUpwind);
    const std::array<double, 3> tx = tx_for(kTheta, kUpwind, kSlant);
    const double area = base.spacing_m * base.spacing_m;
    const int rows = 64;
    for (const bool speckle : {false, true}) {
      const std::string name = speckle ? "speckle on" : "speckle off";
      TestSea sea(calm.wave, kAllFields, &calm.spectrum, k_cut);
      MechanismConfig mc = base;
      mc.speckle = speckle;
      Run run;
      if (!run.start(log, runtime, sea, mc, 16)) return log.finish();
      double worst = 0.0, breaker_worst = 0.0, cpd = 0.0;
      double sum_measured[2][4] = {}, sum_expected[2][4] = {};
      std::complex<double> cross = 0.0;
      double power_hh = 0.0, power_vv = 0.0, coherent = 0.0, power_eh = 0.0, power_ev = 0.0;
      std::int64_t active = 0;
      for (int b = 0; b < 4; ++b) {
        std::vector<double> times;
        for (int s = 16 * b; s < 16 * b + 16; ++s) times.push_back(s + 0.5);
        Carriers c;
        if (!run.run(log, rows_at(times, tx, mc.frequency_hz, 1 + 16 * b), b, &c))
          return log.finish();
        for (int row = 0; row < 16; ++row) {
          for (std::int64_t p = 0; p < patches; ++p) {
            const auto g = grid_point(mc, nx, p);
            const double x[3] = {g[0], g[1], 0.0};
            const Look look = look_of(tx, x);
            const Expected e = expect(table, f, look.theta, kUpwind, 0.0, 0.0, q);
            for (int j = 0; j < 3; ++j) {
              const std::complex<float> hh = c.s(row, carrier_of(p, j), 0),
                                        vv = c.s(row, carrier_of(p, j), 1);
              for (int pol = 0; pol < 2; ++pol) {
                const double measured = std::norm(std::complex<double>(pol == 0 ? hh : vv));
                const double expected = e.power[pol][j] * area;
                sum_measured[pol][j] += measured;
                sum_expected[pol][j] += expected;
                if (!speckle)
                  worst = std::max(
                      worst,
                      std::abs(measured - expected) /
                          (mref::kTableRelative * e.total[pol] * area + 1e-6 * expected + 1e-30));
              }
              if (std::abs(hh) > 0.0F && std::abs(vv) > 0.0F)
                cpd = std::max(cpd,
                               std::abs(std::arg(std::complex<double>(hh) *
                                                 std::conj(std::complex<double>(vv)))));
              cross += std::complex<double>(hh) * std::conj(std::complex<double>(vv));
              power_hh += std::norm(std::complex<double>(hh));
              power_vv += std::norm(std::complex<double>(vv));
              coherent += std::sqrt(e.power[0][j] * e.power[1][j]) * area;
              power_eh += e.power[0][j] * area;
              power_ev += e.power[1][j] * area;
            }
            sum_expected[0][3] += q * e.breaker[0] * area;
            sum_expected[1][3] += q * e.breaker[1] * area;
            coherent += q * std::sqrt(e.breaker[0] * e.breaker[1]) * area;
            power_eh += q * e.breaker[0] * area;
            power_ev += q * e.breaker[1] * area;
          }
          for (std::int64_t k = 3 * patches; k < c.count; ++k) {
            const std::complex<float> hh = c.s(row, k, 0), vv = c.s(row, k, 1);
            if (is_zero(hh, vv)) continue;
            ++active;
            const double* pos = c.p(row, k);
            const Look look = look_of(tx, pos);
            const Expected e = expect(table, f, look.theta, kUpwind, 0.0, 0.0, q);
            for (int pol = 0; pol < 2; ++pol) {
              const double measured = std::norm(std::complex<double>(pol == 0 ? hh : vv));
              sum_measured[pol][3] += measured;
              if (!speckle)
                breaker_worst = std::max(
                    breaker_worst,
                    std::abs(measured - e.breaker[pol] * area) /
                        ((mref::kTableRelative * e.total[pol] / q + 1e-3 * e.breaker[pol]) * area));
            }
            if (std::abs(hh) > 0.0F && std::abs(vv) > 0.0F)
              cpd = std::max(cpd,
                             std::abs(std::arg(std::complex<double>(hh) *
                                               std::conj(std::complex<double>(vv)))));
            cross += std::complex<double>(hh) * std::conj(std::complex<double>(vv));
            power_hh += std::norm(std::complex<double>(hh));
            power_vv += std::norm(std::complex<double>(vv));
          }
        }
      }
      const double trials = static_cast<double>(patches) * rows;
      const double fraction = active / trials;
      log.near_abs(name + ": breaking fraction",
                   fraction,
                   q,
                   4.0 * std::sqrt(q * (1.0 - q) / trials) + 1e-3 * q);
      log.at_most(name + ": co-pol phase |arg(S_hh S_vv*)| (rad)", cpd, 1e-5);
      if (!speckle) {
        log.at_most(name + ": per-carrier power error / (table budget of the total + float)",
                    worst,
                    1.0);
        log.at_most(name + ": breaker power error / (table budget of the total/q + q tolerance)",
                    breaker_worst,
                    1.0);
      }
      const char* comp[] = {"toward", "away", "specular", "breaking"};
      for (int pol = 0; pol < 2; ++pol)
        for (int j = 0; j < 4; ++j) {
          const double n = j < 3 ? trials : std::max(1.0, fraction * trials);
          const double stat = speckle ? 4.0 / std::sqrt(n) : 0.0;
          const double binomial = j == 3 ? 4.0 * std::sqrt((1.0 - q) / (q * trials)) : 0.0;
          log.near_rel(name + (pol == 0 ? " HH " : " VV ") + comp[j] + " mean power",
                       sum_measured[pol][j],
                       sum_expected[pol][j],
                       stat + binomial + mref::kTableRelative * 3.0 + 1e-6);
        }
      const double expected_coherence = coherent / std::sqrt(power_eh * power_ev);
      const double measured_coherence = std::abs(cross) / std::sqrt(power_hh * power_vv);
      log.near_abs(name + ": co-pol coherence",
                   measured_coherence,
                   expected_coherence,
                   4.0 * (1.0 - ref::square(expected_coherence)) / std::sqrt(3.0 * trials) +
                       2.0 * mref::kTableRelative);
      const double total =
          sum_expected[1][0] + sum_expected[1][1] + sum_expected[1][2] + sum_expected[1][3];
      log.note(name + ": breaking share of VV sigma0 " +
               std::to_string(sum_expected[1][3] / total) + ", q " + std::to_string(q));
    }
    return log.finish();
  }

  // ---- speckle_decorrelation ----
  int speckle_decorrelation() {
    CheckLog log("speckle_decorrelation");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    CalmCase calm;
    MechanismConfig mc = calm_config(9.65e9);
    mc.breaking = mc.modulation = false;
    const double k_cut = mref::kPi / mc.spacing_m, k_r = radar_k(mc.frequency_hz),
                 lambda = wavelength(mc.frequency_hz);
    const std::int64_t patches = 64 * 64;
    TestSea sea(calm.wave, kAllFields, &calm.spectrum, k_cut);
    Run run;
    if (!run.start(log, runtime, sea, mc, 64)) return log.finish();
    const std::array<double, 3> tx = tx_for(kTheta, kCrosswind, kSlant);
    const double dt = 0.002;
    const int n_rows = 256;
    std::vector<std::vector<std::complex<double>>> x(
        3,
        std::vector<std::complex<double>>(n_rows * patches));
    for (int b = 0; b < 4; ++b) {
      std::vector<double> times;
      for (int n = 64 * b; n < 64 * b + 64; ++n) times.push_back(dt * n);
      Carriers c;
      if (!run.run(log, rows_at(times, tx, mc.frequency_hz, 1 + 64 * b), b, &c))
        return log.finish();
      for (int row = 0; row < 64; ++row)
        for (std::int64_t p = 0; p < patches; ++p)
          for (int j = 0; j < 3; ++j)
            x[j][(64 * b + row) * patches + p] = phasor(c, row, carrier_of(p, j), 1, tx, k_r);
    }
    const double var = mref::unresolved_los_variance(&calm.spectrum,
                                                     short_waves(9.0),
                                                     k_cut,
                                                     k_r,
                                                     kTheta,
                                                     kCrosswind);
    const double tau = mref::coherence_time(lambda, var);
    const double rho = std::exp(-dt / tau);
    const int max_lag = std::min(200, static_cast<int>(std::ceil(3.0 * tau / dt)));
    const double f_b =
        2.0 * mref::bragg_phase_speed(2.0 * k_r * std::sin(kTheta)) * std::sin(kTheta) / lambda;
    log.note("tau_c " + std::to_string(tau) + " s (" + std::to_string(tau / dt) + " pulses), f_B " +
             std::to_string(f_b) + " Hz");
    const char* comp[] = {"toward", "away", "specular"};
    for (int j = 0; j < 3; ++j) {
      double power = 0.0, first = 0.0;
      for (int n = 0; n < n_rows; ++n)
        for (std::int64_t p = 0; p < patches; ++p) power += std::norm(x[j][n * patches + p]);
      for (std::int64_t p = 0; p < patches; ++p) first += std::norm(x[j][p]);
      power /= n_rows * static_cast<double>(patches);
      log.near_rel(std::string(comp[j]) + ": stationary first draw (mean power, row 0 / all)",
                   first / patches,
                   power,
                   4.0 / std::sqrt(static_cast<double>(patches)));
      double worst = 0.0, phase_worst = 0.0;
      for (int m = 1; m <= max_lag; ++m) {
        std::complex<double> sum = 0.0;
        for (int n = 0; n + m < n_rows; ++n)
          for (std::int64_t p = 0; p < patches; ++p)
            sum += x[j][(n + m) * patches + p] * std::conj(x[j][n * patches + p]);
        sum /= (n_rows - m) * static_cast<double>(patches) * power;
        const double expected = std::pow(rho, m);
        const double r2 = rho * rho, r2m = std::pow(rho, 2.0 * m);
        const double se = std::sqrt(((1 + r2) * (1 + r2m) / (1 - r2) - 2.0 * m * r2m) /
                                    (static_cast<double>(patches) * (n_rows - m)));
        const double tolerance = 4.0 * se + expected * (m * dt / tau) * 0.01;
        const double measured = j == 2 ? sum.real() : std::abs(sum);
        worst = std::max(worst, std::abs(measured - expected) / tolerance);
        if (j < 2 && m <= 10) {
          const double phase = (j == 0 ? 1.0 : -1.0) * 2.0 * mref::kPi * f_b * m * dt;
          const double error = std::abs(std::remainder(std::arg(sum) - phase, 2.0 * mref::kPi));
          phase_worst = std::max(
              phase_worst,
              error / (4.0 * se / expected + 2.0 * mref::kPi * 1e-3 * f_b * m * dt + 1e-4));
        }
      }
      log.at_most(std::string(comp[j]) + ": |autocorrelation - exp(-m dt/tau_c)| / (4 SE + 1% tau)",
                  worst,
                  1.0);
      if (j < 2)
        log.at_most(std::string(comp[j]) + ": Bragg line phase error / tolerance",
                    phase_worst,
                    1.0);
    }
    return log.finish();
  }

  // ---- breaker_slots ----
  int breaker_slots() {
    CheckLog log("breaker_slots");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    // Part 1: forward faces of a one-wave sea, constancy within a slot.
    {
      const WaveParams w = one_wave(0.0);
      MechanismConfig mc;
      mc.origin_m[0] = mc.origin_m[1] = -64.0;
      mc.extent_m[0] = mc.extent_m[1] = 128.0;
      mc.spacing_m = 4.0;
      mc.speckle = mc.modulation = false;
      const std::int64_t nx = 32, patches = 32 * 32;
      const double k_r = radar_k(mc.frequency_hz);
      const std::array<double, 6> full = TestSea(w).moments(0.0, mref::kJoinK);
      const ref::Sigma0Model model(
          mc.frequency_hz,
          w.wind_mps,
          mref::kJoinK,
          ref::SeaMoments{},
          ref::breaking_scale(
              mc.frequency_hz,
              w.wind_mps,
              mref::kJoinK,
              ref::SeaMoments{full[0], full[1], full[2], full[3], full[4], full[5]}));
      const double q = model.breaking().fraction;
      const double u_b = mref::breaker_speed(short_waves(w.wind_mps), k_r);
      log.at_most("u_b T_b below half the 4 m spacing (identification)",
                  u_b * mref::kBreakerSlot_s,
                  2.0);
      TestSea sea(w);
      Run run;
      if (!run.start(log, runtime, sea, mc, 48)) return log.finish();
      const std::array<double, 3> tx = tx_for(kTheta, kUpwind, kSlant);
      std::int64_t unmatched = 0, unstable = 0, back = 0;
      double observed[8] = {}, expected[8] = {}, variance[8] = {};
      for (int b = 0; b < 8; ++b) {
        std::vector<double> times;
        for (int s = 16 * b; s < 16 * b + 16; ++s)
          for (const double o : {0.1, 0.5, 0.9}) times.push_back(s + o);
        Carriers c;
        if (!run.run(log, rows_at(times, tx, mc.frequency_hz, 1 + 48 * b), b, &c))
          return log.finish();
        for (int s = 0; s < 16; ++s) {
          std::vector<std::int64_t> sets[3];
          for (int o = 0; o < 3; ++o) {
            sets[o] = breakers(c, 3 * s + o, patches, mc, nx, u_b * mref::kBreakerSlot_s + 0.01);
            unmatched += std::count(sets[o].begin(), sets[o].end(), -1);
            std::sort(sets[o].begin(), sets[o].end());
          }
          unstable += sets[0] != sets[1] || sets[1] != sets[2];
          const double t_slot = kEnvOffset + 16 * b + s;
          std::set<std::int64_t> present(sets[1].begin(), sets[1].end());
          for (std::int64_t p = 0; p < patches; ++p) {
            const auto g = grid_point(mc, nx, p);
            const double psi = wave_phase(w, g[0], g[1], t_slot);
            const double pp =
                std::min(1.0, 2.0 * std::sqrt(mref::kPi) * q * std::max(0.0, std::sin(psi)));
            const int bin =
                static_cast<int>(std::floor(
                    std::fmod(std::fmod(psi, 2 * mref::kPi) + 2 * mref::kPi, 2 * mref::kPi) /
                    (mref::kPi / 4))) %
                8;
            const bool on = present.count(p) > 0;
            observed[bin] += on;
            expected[bin] += pp;
            variance[bin] += pp * (1 - pp);
            back += on && std::sin(psi) < -1e-9;
          }
        }
      }
      log.equal("breakers not within u_b T_b of a patch", unmatched, 0);
      log.equal("slots whose breaker set changes within the slot", unstable, 0);
      log.equal("breakers on back faces (sin psi_s < 0)", back, 0);
      for (int bin = 0; bin < 8; ++bin)
        log.near_abs("phase bin " + std::to_string(bin) + " breaker count",
                     observed[bin],
                     expected[bin],
                     4.0 * std::sqrt(variance[bin]) + 1e-3 * expected[bin] + 0.5);
    }
    // Part 2: a calm sea, independence across slots and the slot boundary.
    CalmCase calm;
    const MechanismConfig mc = calm_config(5.405e9);
    const double k_cut = mref::kPi / mc.spacing_m;
    const std::int64_t nx = 64, patches = 64 * 64;
    const double u_b = mref::breaker_speed(short_waves(9.0), radar_k(mc.frequency_hz));
    const ref::Sigma0Model model(mc.frequency_hz,
                                 9.0,
                                 mref::kJoinK,
                                 calm.spectrum.moments(k_cut, mref::kJoinK),
                                 ref::breaking_scale(mc.frequency_hz,
                                                     9.0,
                                                     mref::kJoinK,
                                                     calm.spectrum.moments(k_cut, mref::kJoinK)));
    const double q = model.breaking().fraction;
    const std::array<double, 3> tx = tx_for(kTheta, kUpwind, kSlant);
    {
      TestSea sea(calm.wave, kAllFields, &calm.spectrum, k_cut);
      Run run;
      if (!run.start(log, runtime, sea, mc, 72)) return log.finish();
      std::vector<double> times;
      for (int s = 0; s < 64; ++s) {
        times.push_back(s + 0.5);
        if (s == 9) {
          times.insert(times.end() - 1, 9.2);
          times.push_back(9.999);
        }
        if (s == 10) {
          times.insert(times.end() - 1, 10.001);
          times.push_back(10.8);
        }
      }
      Carriers c;
      if (!run.run(log, rows_at(times, tx, mc.frequency_hz), 0, &c)) return log.finish();
      std::map<double, std::vector<std::int64_t>> sets;
      for (std::size_t r = 0; r < times.size(); ++r) {
        auto s = breakers(c,
                          static_cast<std::int64_t>(r),
                          patches,
                          mc,
                          nx,
                          u_b * mref::kBreakerSlot_s + 0.01);
        std::sort(s.begin(), s.end());
        sets[times[r]] = s;
      }
      log.is_true("slot 9: sets at 9.2, 9.5, 9.999 equal",
                  sets[9.2] == sets[9.5] && sets[9.5] == sets[9.999]);
      log.is_true("slot 10: sets at 10.001, 10.5, 10.8 equal",
                  sets[10.001] == sets[10.5] && sets[10.5] == sets[10.8]);
      log.is_true("the set changes at the GPS second", sets[9.999] != sets[10.001]);
      double both = 0.0, first = 0.0;
      for (int s = 0; s + 1 < 64; ++s) {
        const auto& a = sets[s + 0.5];
        const std::set<std::int64_t> next(sets[s + 1.5].begin(), sets[s + 1.5].end());
        first += a.size();
        for (const std::int64_t p : a) both += next.count(p);
      }
      log.near_abs("P(breaker in slot s+1 | in slot s) = q (independent draws)",
                   both / first,
                   q,
                   4.0 * std::sqrt(q * (1 - q) / std::max(first, 1.0)));
    }
    // Part 3: overflow keeps the lowest patch indices and counts the rest.
    {
      TestSea sea_d(calm.wave, kAllFields, &calm.spectrum, k_cut),
          sea_o(calm.wave, kAllFields, &calm.spectrum, k_cut);
      MechanismConfig overflow = mc;
      overflow.pool = 3;
      Run d, o;
      if (!d.start(log, runtime, sea_d, mc, 8) || !o.start(log, runtime, sea_o, overflow, 8))
        return log.finish();
      log.equal("overflow pool capacity", o.layout().pool, 3);
      std::vector<double> times;
      for (int s = 0; s < 8; ++s) times.push_back(s + 0.5);
      Carriers cd, co;
      if (!d.run(log, rows_at(times, tx, mc.frequency_hz), 0, &cd) ||
          !o.run(log, rows_at(times, tx, mc.frequency_hz), 0, &co))
        return log.finish();
      std::int64_t dropped = 0, mismatched = 0;
      for (int row = 0; row < 8; ++row) {
        std::int64_t n = 0;
        for (std::int64_t k = 3 * patches; k < cd.count; ++k)
          n += !is_zero(cd.s(row, k, 0), cd.s(row, k, 1));
        dropped += std::max<std::int64_t>(0, n - 3);
        for (std::int64_t k = 0; k < 3 * patches + 3; ++k) {
          const std::size_t a = static_cast<std::size_t>(row * cd.count + k),
                            b = static_cast<std::size_t>(row * co.count + k);
          mismatched +=
              std::memcmp(&cd.raw_position[3 * a], &co.raw_position[3 * b], 3 * sizeof(double)) !=
                  0 ||
              std::memcmp(&cd.velocity[3 * a], &co.velocity[3 * b], 3 * sizeof(float)) != 0 ||
              std::memcmp(&cd.raw_amplitude[2 * a],
                          &co.raw_amplitude[2 * b],
                          2 * sizeof(curf::c64)) != 0;
        }
      }
      log.equal("patch carriers and the first 3 pool entries bitwise equal to the full pool",
                mismatched,
                0);
      std::array<unsigned long long, 4> dd{}, od{};
      if (d.diagnostics(log, dd) && o.diagnostics(log, od)) {
        log.equal("overflow counter (full pool)", static_cast<std::int64_t>(dd[0]), 0);
        log.equal("overflow counter = sum max(0, n - 3)",
                  static_cast<std::int64_t>(od[0]),
                  dropped);
      }
    }
    return log.finish();
  }

}  // namespace mechanism_checks
