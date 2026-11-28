// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief GPU checks of curf.sea_clutter.ocean on the in-test modal sea.
 *
 * Expected values come from closed-form theory, the FP64 references (sigma0_reference.hpp,
 * mechanism_reference.hpp) and published values; never from C++ output.
 *
 * - mean_power: the modal sea: the patches' mean against the nested quadrature.
 * - doppler_centroid_cdop: C VV centroid against the decided model at 20 and 40 deg up- and
 *   downwind and 40 deg crosswind; CDOP (Mouche et al. 2012) reported only.
 * - doppler_spectrum: footprint width and L1, cell coherence time, against the decided model;
 *   the semi-analytic model reported only.
 */

#include "mechanism_checks.hpp"

namespace mechanism_checks {

  namespace {

    double mean_of(const std::vector<double>& v) {
      double s = 0.0;
      for (const double x : v) s += x;
      return s / v.size();
    }
    double se_of(const std::vector<double>& v) {
      const double m = mean_of(v);
      double s = 0.0;
      for (const double x : v) s += ref::square(x - m);
      return std::sqrt(s / (v.size() - 1) / v.size());
    }

  }  // namespace

  // ---- mean_power ----
  int mean_power() {
    CheckLog log("mean_power");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    MechanismConfig mc = wide_config(256.0);
    mc.modulation = false;
    const std::int64_t patches = 256 * 256;
    const double area = mc.spacing_m * mc.spacing_m;
    const auto probe = modal_sea(log, runtime, 1, 0.0);
    if (!probe) return log.finish();
    for (const double look_azimuth : {kUpwind, kCrosswind}) {
      const std::string name = look_azimuth == kUpwind ? "upwind" : "crosswind";
      mref::NestedCase nc;
      nc.frequency_hz = mc.frequency_hz;
      nc.wind_mps = 6.5;
      nc.bands = probe->bands();
      nc.spacing_m = mc.spacing_m;
      nc.theta = kTheta;
      nc.phi_h = look_azimuth;
      const mref::NestedResult nested = mref::nested_mean(nc);
      std::vector<double> ratio[2][5];
      std::complex<double> cross = 0.0;
      double phh = 0.0, pvv = 0.0;
      const std::array<double, 3> tx = tx_for(kTheta, look_azimuth, kSlant);
      for (std::uint64_t seed = 1; seed <= 4; ++seed) {
        const auto sea = modal_sea(log, runtime, seed, 0.0);
        if (!sea) return log.finish();
        mc.seed = 100 + seed;
        Run run;
        if (!run.start(log, runtime, *sea, mc, 4)) return log.finish();
        Carriers c;
        if (!run.run(log, rows_at({0.0, 10.0, 20.0, 30.0}, tx, mc.frequency_hz), 0, &c))
          return log.finish();
        for (int row = 0; row < 4; ++row) {
          double sums[2][4] = {};
          for (std::int64_t k = 0; k < c.count; ++k) {
            const int j = k < 3 * patches ? static_cast<int>(k % 3) : 3;
            for (int pol = 0; pol < 2; ++pol)
              sums[pol][j] += std::norm(std::complex<double>(c.s(row, k, pol)));
            cross += std::complex<double>(c.s(row, k, 0)) *
                     std::conj(std::complex<double>(c.s(row, k, 1)));
            phh += std::norm(std::complex<double>(c.s(row, k, 0)));
            pvv += std::norm(std::complex<double>(c.s(row, k, 1)));
          }
          for (int pol = 0; pol < 2; ++pol) {
            const double scale = patches * area * nested.calibrated[pol];
            double total = 0.0;
            for (int j = 0; j < 4; ++j) {
              ratio[pol][j].push_back(sums[pol][j] / scale);
              total += sums[pol][j];
            }
            ratio[pol][4].push_back(total / scale);
          }
        }
      }
      for (int pol = 0; pol < 2; ++pol) {
        const std::string p = pol == 0 ? " HH" : " VV";
        const double expected = nested.nested[pol] / nested.calibrated[pol];
        const double se = se_of(ratio[pol][4]);
        log.near_abs(name + p + " mean power / T",
                     mean_of(ratio[pol][4]),
                     expected,
                     4.0 * se + mref::kTableRelative);
        log.at_most(name + p + " power: SE of the mean / T", se, 0.01);
        const char* comp[] = {"toward", "away", "specular", "breaking"};
        for (int j = 0; j < 4; ++j)
          log.near_abs(name + p + " " + comp[j] + " / T",
                       mean_of(ratio[pol][j]),
                       nested.component[pol][j] / nested.calibrated[pol],
                       4.0 * se_of(ratio[pol][j]) + mref::kTableRelative);
      }
      log.note(name + ": co-pol coherence " +
               std::to_string(std::abs(cross) / std::sqrt(phh * pvv)) + ", phase " +
               std::to_string(std::arg(cross)) + " rad (reported)");
    }
    return log.finish();
  }

  namespace {

    // A comparison kept for the report only: it prints the same fields as a check and
    // never fails.
    void report_abs(const CheckLog& log,
                    const std::string& what,
                    double measured,
                    double expected,
                    double tolerance) {
      const double error = std::abs(measured - expected);
      log.note(what + " [report only]: measured " + std::to_string(measured) + " expected " +
               std::to_string(expected) + " error " + std::to_string(error) + " tolerance " +
               std::to_string(tolerance) + (error <= tolerance ? " (within)" : " (outside)"));
    }
    void report_rel(const CheckLog& log,
                    const std::string& what,
                    double measured,
                    double expected,
                    double tolerance) {
      const double error = std::abs(measured - expected) / std::abs(expected);
      log.note(what + " [report only]: measured " + std::to_string(measured) + " expected " +
               std::to_string(expected) + " error " + std::to_string(error) + " tolerance " +
               std::to_string(tolerance) + (error <= tolerance ? " (within)" : " (outside)"));
    }
    void report_at_most(const CheckLog& log,
                        const std::string& what,
                        double measured,
                        double limit) {
      log.note(what + " [report only]: measured " + std::to_string(measured) + " limit " +
               std::to_string(limit) + (measured <= limit ? " (within)" : " (outside)"));
    }

  }  // namespace

  // ---- doppler_centroid_cdop ----
  // 20 deg and 40 deg up- and downwind, 40 deg crosswind (the CDOP readings the docs quote).
  // 8 seeds x 32 pulse pairs = 256 realizations. The centroid against the decided model
  // (with the hydrodynamic term over this schedule) is the hard check, with the frozen
  // T_fc; CDOP is reported only.
  // Preparing the mechanism (its sigma0 tables) takes about 3 s a seed and the 64 rows well
  // under 2 s, so the realizations come from pulse pairs, not seeds. Pairs 10 s apart on one
  // sea are close to independent: over 64 seeds, a sea's mean over 32 pairs scatters within
  // about 20 % of the independent value at every geometry.
  int doppler_centroid_cdop() {
    CheckLog log("doppler_centroid_cdop");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    MechanismConfig mc = wide_config(256.0);
    const double k_r = radar_k(mc.frequency_hz), lambda = wavelength(mc.frequency_hz);
    constexpr std::uint64_t kSeeds = 8;
    constexpr int kPairs = 32;
    struct Case {
      double incidence_deg, look;
    };
    const Case cases[] = {{20, kUpwind},
                          {20, kDownwind},
                          {40, kUpwind},
                          {40, kDownwind},
                          {40, kCrosswind}};
    std::vector<double> times;
    for (int k = 0; k < kPairs; ++k) {
      times.push_back(10.0 * k);
      times.push_back(10.0 * k + 0.001);
    }
    for (const Case& cs : cases) {
      double cdop_hz = mref::kCdopCrosswind40Hz, reading = mref::kCdopCrosswindReadingHz;
      if (cs.look != kCrosswind) {
        for (const auto& v : mref::kCdopVv7)
          if (v.incidence_deg == cs.incidence_deg)
            cdop_hz = cs.look == kUpwind ? v.upwind_hz : v.downwind_hz;
        reading = mref::kCdopReadingHz;
      }
      const double cdop = mref::asar_hz_to_los(cdop_hz);
      const double tolerance = mref::asar_hz_to_los(mref::kCdopMeanDifferenceHz + reading);
      const std::array<double, 3> tx = tx_for(cs.incidence_deg * kDeg, cs.look, kSlant);
      std::vector<double> velocity;
      mref::SeaBands bands;
      for (std::uint64_t seed = 1; seed <= kSeeds; ++seed) {
        const auto sea = modal_sea(log, runtime, seed, 1.0, 7.0);
        if (!sea) return log.finish();
        bands = sea->bands();
        mc.seed = 200 + seed;
        Run run;
        if (!run.start(log, runtime, *sea, mc, 2 * kPairs)) return log.finish();
        Carriers c;
        if (!run.run(log, rows_at(times, tx, mc.frequency_hz), 0, &c)) return log.finish();
        for (int k = 0; k < kPairs; ++k) {
          std::complex<double> r1 = 0.0;
          for (std::int64_t j = 0; j < c.count; ++j)
            r1 += phasor(c, 2 * k + 1, j, 1, tx, k_r) * std::conj(phasor(c, 2 * k, j, 1, tx, k_r));
          velocity.push_back(std::arg(r1) / (2.0 * mref::kPi * 0.001) * lambda / 2.0);
        }
      }
      const std::string name = std::to_string(static_cast<int>(cs.incidence_deg)) + " deg " +
                               (cs.look == kUpwind     ? "upwind"
                                : cs.look == kDownwind ? "downwind"
                                                       : "crosswind");
      mref::DopplerCase dc;
      dc.bands = bands;
      dc.theta = cs.incidence_deg * kDeg;
      dc.phi_h = cs.look;
      dc.times_s = times;
      const mref::DopplerPair models = mref::doppler_models(dc);
      const double decided = mref::model_centroid_mps(models.decided_footprint);
      const double measured = mean_of(velocity);
      log.near_abs(name + ": VV centroid against the decided model (LOS m/s)",
                   measured,
                   decided,
                   tolerance);
      log.at_most(name + ": power: SE (m/s)", se_of(velocity), tolerance / 12.0);
      report_abs(log, name + ": VV centroid against CDOP (LOS m/s)", measured, cdop, tolerance);
      log.note(name + ": decided " + std::to_string(decided) +
               " m/s (without the hydrodynamic term " +
               std::to_string(models.decided_static_centroid_mps) + "; <b v> toward " +
               std::to_string(models.hydro_velocity_mps[0]) + ", away " +
               std::to_string(models.hydro_velocity_mps[1]) + "; weight change toward " +
               std::to_string(models.hydro_weight[0]) + ", away " +
               std::to_string(models.hydro_weight[1]) + "), semi-analytic model " +
               std::to_string(mref::model_centroid_mps(models.physics_footprint)) + ", CDOP " +
               std::to_string(cdop) + " m/s; " + std::to_string(velocity.size()) + " realizations");
    }
    return log.finish();
  }

  // ---- doppler_spectrum ----
  // 8 seeds x 4 CPIs of 512 pulses per case. At 12 seeds the power checks measured SE(W)/W
  // 6.6e-4 and SE(tau)/tau 4.1e-4 (bound 0.10 / 12 = 8.3e-3) and split-half L1 4.0e-3 (bound
  // 0.023); 8 seeds and a 4 + 4 split raise them by about sqrt(1.5), far inside the same bounds.
  int doppler_spectrum() {
    CheckLog log("doppler_spectrum");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    constexpr std::uint64_t kSeeds = 8;
    const double dt = 1.0 / 400.0;
    const int n_rows = 512, block_rows = 64, foot_lags = 64, cell_lags = 256, bins = 1024;
    for (const double look_azimuth : {kUpwind, kCrosswind}) {
      for (const bool cell_case : {false, true}) {
        const std::string name = std::string(look_azimuth == kUpwind ? "upwind" : "crosswind") +
                                 (cell_case ? " cell" : " footprint");
        MechanismConfig mc = wide_config(128.0);
        mc.breaking = !cell_case;
        const std::int64_t patches = 128 * 128;
        const double k_r = radar_k(mc.frequency_hz), lambda = wavelength(mc.frequency_hz);
        const std::array<double, 3> tx = tx_for(kTheta, look_azimuth, kSlant);
        std::vector<std::complex<double>> mean_acf(cell_case ? cell_lags : foot_lags, 0.0);
        std::vector<std::complex<double>> half[2] = {mean_acf, mean_acf};
        std::vector<double> widths, taus;
        mref::SeaBands bands;
        int cpis = 0;
        for (std::uint64_t seed = 1; seed <= kSeeds; ++seed) {
          const auto sea = modal_sea(log, runtime, seed, 1.0);
          if (!sea) return log.finish();
          bands = sea->bands();
          mc.seed = 300 + seed;
          Run run;
          if (!run.start(log, runtime, *sea, mc, block_rows)) return log.finish();
          const std::int64_t count = run.capacity().carriers;
          DeviceBuffer<float2> x;
          if (!x.allocate(log, static_cast<std::size_t>(n_rows) * (cell_case ? patches : count)))
            return log.finish();
          for (int cpi = 0; cpi < 4; ++cpi) {
            for (int b = 0; b < n_rows / block_rows; ++b) {
              std::vector<double> times;
              for (int n = 0; n < block_rows; ++n)
                times.push_back(10.0 * cpi + dt * (block_rows * b + n));
              Block block;
              if (!run.run(log,
                           rows_at(times, tx, mc.frequency_hz, 1 + n_rows * cpi + block_rows * b),
                           cpi * 8 + b,
                           nullptr,
                           &block))
                return log.finish();
              const std::int64_t items = block_rows * (cell_case ? patches : count);
              if (cell_case)
                cell_kernel<<<static_cast<unsigned>((items + 255) / 256),
                              256,
                              0,
                              runtime.stream()>>>(run.sink().anchor(),
                                                  run.sink().position(),
                                                  run.sink().amplitude(),
                                                  block.device_tx(),
                                                  block_rows,
                                                  count,
                                                  patches,
                                                  1,
                                                  k_r,
                                                  block_rows * b,
                                                  x.data());
              else
                phasor_kernel<<<static_cast<unsigned>((items + 255) / 256),
                                256,
                                0,
                                runtime.stream()>>>(run.sink().anchor(),
                                                    run.sink().position(),
                                                    run.sink().amplitude(),
                                                    block.device_tx(),
                                                    block_rows,
                                                    count,
                                                    1,
                                                    k_r,
                                                    block_rows * b,
                                                    0,
                                                    x.data());
              if (!cuda_ok(log, "phasors", cudaGetLastError()) ||
                  !cuda_ok(log, "sync", cudaStreamSynchronize(runtime.stream())))
                return log.finish();
            }
            std::vector<std::complex<double>> acf;
            const int lag_count = cell_case ? cell_lags : foot_lags;
            if (!lags(log,
                      x,
                      n_rows,
                      cell_case ? patches : count,
                      lag_count,
                      runtime.stream(),
                      acf))
              return log.finish();
            // Footprint: biased (divided by N); cell: unbiased (divided by N - m). Both normalized
            // at 0.
            for (int m = 0; m < lag_count; ++m)
              acf[m] /= cell_case ? static_cast<double>(n_rows - m) : n_rows;
            const std::complex<double> zero = acf[0];
            for (auto& v : acf) v /= zero;
            for (int m = 0; m < lag_count; ++m) {
              mean_acf[m] += acf[m];
              half[seed <= kSeeds / 2 ? 0 : 1][m] += acf[m];
            }
            if (cell_case) {
              std::vector<double> magnitude(lag_count);
              for (int m = 0; m < lag_count; ++m) magnitude[m] = std::abs(acf[m]);
              taus.push_back(mref::first_crossing(magnitude, dt));
            } else {
              widths.push_back(mref::measures(mref::blackman_tukey(acf, dt, bins), dt).width_hz);
            }
            ++cpis;
          }
        }
        for (auto& v : mean_acf) v /= static_cast<double>(cpis);
        mref::DopplerCase dc;
        dc.wind_mps = 6.5;
        dc.bands = bands;
        dc.theta = kTheta;
        dc.phi_h = look_azimuth;
        dc.breaking = !cell_case;
        // The hydrodynamic term over this run's schedule (4 CPIs of 512 pulses, 10 s apart).
        for (int cpi = 0; cpi < 4; ++cpi)
          for (int n = 0; n < n_rows; ++n) dc.times_s.push_back(10.0 * cpi + dt * n);
        const mref::DopplerPair models = mref::doppler_models(dc);
        if (cell_case) {
          std::vector<double> magnitude(cell_lags), physics(cell_lags), decided(cell_lags);
          for (int m = 0; m < cell_lags; ++m) {
            magnitude[m] = std::abs(mean_acf[m]);
            physics[m] = std::abs(mref::model_acf(models.physics_cell, lambda, m * dt));
            decided[m] = std::abs(mref::model_acf(models.decided_cell, lambda, m * dt));
          }
          const double tau = mref::first_crossing(magnitude, dt);
          const double tau_physics = mref::first_crossing(physics, dt),
                       tau_decided = mref::first_crossing(decided, dt);
          report_rel(log,
                     name + ": coherence time against the semi-analytic model (s)",
                     tau,
                     tau_physics,
                     0.10);
          log.near_rel(name + ": coherence time against the decided model (s)",
                       tau,
                       tau_decided,
                       0.10);
          log.at_most(name + ": power: SE(tau)/tau", se_of(taus) / tau, 0.10 / 12.0);
        } else {
          std::vector<std::complex<double>> physics(foot_lags), decided(foot_lags);
          for (int m = 0; m < foot_lags; ++m) {
            const double bias = 1.0 - static_cast<double>(m) / n_rows;
            physics[m] = bias * mref::model_acf(models.physics_footprint, lambda, m * dt);
            decided[m] = bias * mref::model_acf(models.decided_footprint, lambda, m * dt);
          }
          const std::vector<double> s = mref::blackman_tukey(mean_acf, dt, bins);
          const std::vector<double> sp = mref::blackman_tukey(physics, dt, bins);
          const std::vector<double> sd = mref::blackman_tukey(decided, dt, bins);
          const double w = mref::measures(s, dt).width_hz;
          const double wp = mref::measures(sp, dt).width_hz, wd = mref::measures(sd, dt).width_hz;
          report_rel(log, name + ": RMS width against the semi-analytic model (Hz)", w, wp, 0.10);
          log.near_rel(name + ": RMS width against the decided model (Hz)", w, wd, 0.10);
          report_at_most(log,
                         name + ": L1 against the semi-analytic model",
                         mref::l1_distance(s, sp),
                         0.092);
          log.at_most(name + ": L1 against the decided model", mref::l1_distance(s, sd), 0.092);
          log.at_most(name + ": power: SE(W)/W", se_of(widths) / w, 0.10 / 12.0);
          for (auto& v : half[0]) v /= static_cast<double>(cpis / 2);
          for (auto& v : half[1]) v /= static_cast<double>(cpis / 2);
          log.at_most(name + ": power: split-half L1",
                      mref::l1_distance(mref::blackman_tukey(half[0], dt, bins),
                                        mref::blackman_tukey(half[1], dt, bins)),
                      0.092 / 4.0);
          log.note(name + ": centroid " + std::to_string(mref::measures(s, dt).centroid_hz) +
                   " Hz, semi-analytic " + std::to_string(mref::measures(sp, dt).centroid_hz) +
                   ", decided " + std::to_string(mref::measures(sd, dt).centroid_hz) +
                   " (first moment without the hydrodynamic term " +
                   std::to_string(2.0 * models.decided_static_centroid_mps / lambda) +
                   " Hz; <b v> toward " + std::to_string(models.hydro_velocity_mps[0]) + ", away " +
                   std::to_string(models.hydro_velocity_mps[1]) + " m/s; weight change toward " +
                   std::to_string(models.hydro_weight[0]) + ", away " +
                   std::to_string(models.hydro_weight[1]) + ")");
        }
      }
    }
    return log.finish();
  }

}  // namespace mechanism_checks
