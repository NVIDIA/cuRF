// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// wake.kelvin checks of the steady Kelvin field (docs/explanation/simulation/physics/wake.md): the
// Kelvin geometry, the cusp angle of a point-like hull, the upstream field, the wave resistance and
// the discretization, the band-limit diagnostic f_drop, and the steady cuts against the generated
// reference data with the unsteady field converging to the steady one.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "kelvin_checks.hpp"

namespace wake_kelvin_checks {

  // ======================= Kelvin geometry =======================

  int geometry() {
    CheckLog log("wake.kelvin.geometry");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    const Wigley hull = Wigley::parabolic(100.0);
    const double U = speed_of(0.3, 100.0), k0 = k0_of(U), lambda0 = 2.0 * kPi / k0;
    const double k_cap = kPi / 8.0, t = 2.0;
    Ship ship = wigley_ship(kW100, hull, straight_path(U, 0.0, {0.0, 0.0}));
    CalmSea sea;
    FakeTimeline timeline(kPulses);
    const std::array<double, 2> origin = ship.path->position(t);

    // The arc r = 10 L, alpha in [13, 21] deg (port side).
    std::vector<double> alpha;
    std::vector<std::array<double, 2>> arc;
    const double r = 10.0 * hull.L;
    for (int i = 0; i <= 800; ++i) {
      alpha.push_back(13.0 + 0.01 * i);
      const double a = alpha.back() * kPi / 180.0;
      arc.push_back(to_scene(origin, 0.0, -r * std::cos(a), r * std::sin(a)));
    }
    // The track y = 0, X in [-5 L - 10 lambda0, -5 L] at lambda0 / 64.
    std::vector<double> track_X;
    std::vector<std::array<double, 2>> track;
    for (double X = -5.0 * hull.L - 10.0 * lambda0; X <= -5.0 * hull.L; X += lambda0 / 64.0) {
      track_X.push_back(X);
      track.push_back(to_scene(origin, 0.0, X, 0.0));
    }
    std::vector<std::array<double, 2>> all = arc;
    all.insert(all.end(), track.begin(), track.end());
    KelvinParams params;
    params.kelvin_k_max_rad_m = k_cap;
    params.kelvin_history_s = 480.0;
    WakeRun run;
    if (!run.ready(log,
                   scenario,
                   params,
                   &sea,
                   {ship.mesh.get()},
                   &timeline,
                   bounding_region(all, 50.0),
                   static_cast<std::int64_t>(all.size()),
                   1))
      return log.finish();
    std::vector<KelvinFields> on_arc, on_track;
    if (!kelvin_at(log,
                   scenario,
                   *run.wake.environment,
                   arc,
                   t,
                   kInfinity,
                   {0, 0},
                   on_arc,
                   curf::kEnvElevation | curf::kEnvSlope) ||
        !kelvin_at(log,
                   scenario,
                   *run.wake.environment,
                   track,
                   t,
                   kInfinity,
                   {0, 0},
                   on_track,
                   curf::kEnvElevation))
      return log.finish();

    const FarField far(hull, U, k_cap, r + hull.L);
    const double Kc = 1.5 * k0;  // the cusp wavenumber k0 sec^2(theta_c)
    std::vector<double> e_gpu, e_ref;
    for (std::size_t i = 0; i < arc.size(); ++i) {
      const double a = alpha[i] * kPi / 180.0;
      const auto ref = far.at(-r * std::cos(a), r * std::sin(a));
      e_gpu.push_back(on_arc[i].eta * on_arc[i].eta +
                      (on_arc[i].sx * on_arc[i].sx + on_arc[i].sy * on_arc[i].sy) / (Kc * Kc));
      e_ref.push_back(ref[0] * ref[0] + (ref[1] * ref[1] + ref[2] * ref[2]) / (Kc * Kc));
    }
    const double a_gpu = refined_peak(alpha, e_gpu), a_ref = refined_peak(alpha, e_ref);
    log.near_abs("cusp: envelope-maximum angle at r = 10 L, GPU against the FP64 far field (deg)",
                 a_gpu,
                 a_ref,
                 kAngleTolerance_deg);
    log.note("report: far-field reference angle " + support::format(a_ref, 6) +
             " deg; closed form " + support::format(kCuspDeg, 7) +
             " deg (the 10 L arc carries the Airy and apex offsets)");

    // Zero crossings of eta on the track.
    std::vector<double> crossings;
    for (std::size_t i = 1; i < on_track.size(); ++i) {
      const double a = on_track[i - 1].eta, b = on_track[i].eta;
      if ((a < 0.0) != (b < 0.0))
        crossings.push_back(track_X[i - 1] + a / (a - b) * (track_X[i] - track_X[i - 1]));
    }
    if (log.at_least("zero crossings over 10 wavelengths",
                     static_cast<double>(crossings.size()),
                     19.0)) {
      const double measured =
          2.0 * (crossings.back() - crossings.front()) / static_cast<double>(crossings.size() - 1);
      log.near_rel("transverse wavelength against 2 pi U^2 / g", measured, lambda0, 0.002);
    }
    return log.finish();
  }

  // ======================= the cusp angle of a point-like hull =======================

  int cusp_point() {
    CheckLog log("wake.kelvin.cusp_point");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    const Wigley hull = Wigley::parabolic(1.0);
    const double U = 5.0, k0 = k0_of(U), t = 2.0;
    Ship ship = wigley_ship(kPoint, hull, straight_path(U, 0.0, {0.0, 0.0}), 64, 16);
    CalmSea sea;
    FakeTimeline timeline(kPulses);
    const std::array<double, 2> origin = ship.path->position(t);
    const std::vector<double> k0r{100.0, 200.0, 400.0, 800.0};
    std::vector<double> alpha;
    for (int i = 0; i <= 3000; ++i) alpha.push_back(15.0 + 0.002 * i);
    std::vector<std::array<double, 2>> points;
    for (const double kr : k0r)
      for (const double a_deg : alpha) {
        const double a = a_deg * kPi / 180.0, r = kr / k0;
        points.push_back(to_scene(origin, 0.0, -r * std::cos(a), r * std::sin(a)));
      }
    KelvinParams params;
    params.kelvin_k_max_rad_m = kPi / 4.0;
    params.kelvin_history_s = 1600.0;
    WakeRun run;
    if (!run.ready(log,
                   scenario,
                   params,
                   &sea,
                   {ship.mesh.get()},
                   &timeline,
                   bounding_region(points, 20.0),
                   static_cast<std::int64_t>(points.size()),
                   1))
      return log.finish();
    std::vector<KelvinFields> f;
    if (!kelvin_at(log,
                   scenario,
                   *run.wake.environment,
                   points,
                   t,
                   kInfinity,
                   {0, 0},
                   f,
                   curf::kEnvElevation | curf::kEnvSlope))
      return log.finish();
    // The band-limited caustic at pi/4 = 2 k0 is compared with the same estimator applied
    // to the FP64 far field at the same band (independent numerics); the unbanded 19.47 deg is
    // the closed form, reported here.
    const double Kc = 1.5 * k0;
    std::vector<double> peaks, reference_peaks;
    for (std::size_t a = 0; a < k0r.size(); ++a) {
      const double r = k0r[a] / k0;
      const FarField far(hull, U, kPi / 4.0, r + hull.L);
      std::vector<double> e, e_ref;
      for (std::size_t i = 0; i < alpha.size(); ++i) {
        const KelvinFields& v = f[a * alpha.size() + i];
        e.push_back(v.eta * v.eta + (v.sx * v.sx + v.sy * v.sy) / (Kc * Kc));
        const double al = alpha[i] * kPi / 180.0;
        const auto ref = far.at(-r * std::cos(al), r * std::sin(al));
        e_ref.push_back(ref[0] * ref[0] + (ref[1] * ref[1] + ref[2] * ref[2]) / (Kc * Kc));
      }
      peaks.push_back(refined_peak(alpha, e));
      reference_peaks.push_back(refined_peak(alpha, e_ref));
      log.note("arc k0 r = " + support::format(k0r[a], 4) + ": envelope maximum " +
               support::format(peaks.back(), 6) + " deg, FP64 far field " +
               support::format(reference_peaks.back(), 6) + " deg");
    }
    std::vector<std::vector<double>> rows2, rows3;
    for (std::size_t a = 0; a < k0r.size(); ++a) {
      rows2.push_back({1.0, -std::pow(k0r[a], -2.0 / 3.0)});
      rows3.push_back({1.0, -std::pow(k0r[a], -2.0 / 3.0), -1.0 / k0r[a]});
    }
    const auto fit2 = least_squares(rows2, peaks), fit_ref = least_squares(rows2, reference_peaks);
    const auto fit3 = least_squares(rows3, peaks);
    log.near_abs(
        "cusp half-angle fit alpha_c - c (k0 r)^(-2/3) at band 2 k0 against the FP64 far field's "
        "(deg)",
        fit2[0],
        fit_ref[0],
        kAngleTolerance_deg);
    log.note("report: closed form " + support::format(kCuspDeg, 7) +
             " deg (unbanded); band-limited FP64 fit " + support::format(fit_ref[0], 6) +
             " deg; three-term fit " + support::format(fit3[0], 6) + " deg");
    return log.finish();
  }

  // ======================= the upstream field =======================

  namespace {

    // The upstream filter. One line of samples eta_n at X_n = 1L + n h, h = L/100, up to 23L; a
    // Hann-tapered (Tukey) window: w = 1 on [3L, 20L], sin^2 ramps over [1L, 3L] and [20L, 23L],
    // so the division below never amplifies inside the fit range; FFT of w eta zero-padded to
    // M >= 4N (a power of two); the high-pass gain G(k) = 0 for |k| <= k0/4,
    // (1 - cos(pi(|k| - k0/4)/(k0/4)))/2 for k0/4 < |k| < k0/2, 1 above; inverse FFT. The
    // high-passed field is r_n / w_n; the low-k part is the inverse transform with 1 - G; its rms
    // is taken over X in [3L, 20L].
    struct LineSplit {
      std::vector<double> high;  // eta_hp at each X_n (r_n / w_n)
      double low_rms = 0.0;      // rms of the low-k part over X in [3L, 20L] (w = 1)
    };

    // A Hann-tapered (Tukey) window: 0 outside (a, b), sin^2 ramps on [a, f0] and [f1, b], 1 on
    // [f0, f1].
    double tukey(double X, double a, double f0, double f1, double b) {
      if (X <= a || X >= b) return 0.0;
      if (X < f0) return std::pow(std::sin(0.5 * kPi * (X - a) / (f0 - a)), 2);
      if (X > f1) return std::pow(std::sin(0.5 * kPi * (b - X) / (b - f1)), 2);
      return 1.0;
    }

    LineSplit split_line(const std::vector<double>& eta,
                         const std::vector<double>& X,
                         double h,
                         double k0,
                         const std::function<double(double)>& taper) {
      const std::size_t N = eta.size();
      std::size_t M = 1;
      while (M < 4 * N) M <<= 1;
      std::vector<double> w(N);
      std::vector<cplx> spectrum(M, 0.0);
      for (std::size_t n = 0; n < N; ++n) {
        w[n] = taper(X[n]);
        spectrum[n] = w[n] * eta[n];
      }
      fft(spectrum);
      std::vector<cplx> high(M), low(M);
      const double kc = 0.25 * k0;
      for (std::size_t m = 0; m < M; ++m) {
        const double k =
            2.0 * kPi / (static_cast<double>(M) * h) *
            (m < M / 2 ? static_cast<double>(m) : static_cast<double>(m) - static_cast<double>(M));
        const double a = std::abs(k);
        const double gain = a <= kc         ? 0.0
                            : a >= 2.0 * kc ? 1.0
                                            : 0.5 * (1.0 - std::cos(kPi * (a - kc) / kc));
        high[m] = gain * spectrum[m];
        low[m] = (1.0 - gain) * spectrum[m];
      }
      fft(high, true);
      fft(low, true);
      LineSplit out;
      out.high.resize(N);
      double sum = 0.0;
      std::size_t count = 0;
      for (std::size_t n = 0; n < N; ++n) {
        out.high[n] = w[n] > 0.0 ? high[n].real() / static_cast<double>(M) / w[n] : 0.0;
        if (w[n] < 1.0) continue;  // the low-k rms over the flat part
        const double l = low[n].real() / static_cast<double>(M);
        sum += l * l;
        ++count;
      }
      out.low_rms = std::sqrt(sum / static_cast<double>(std::max<std::size_t>(count, 1)));
      return out;
    }

  }  // namespace

  int upstream() {
    CheckLog log("wake.kelvin.upstream");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    const Wigley hull = Wigley::parabolic(100.0);
    const double L = hull.L, t = 2.0, h = L / 100.0;
    const std::vector<std::pair<double, double>> cases{{0.2, 88.0}, {0.35, 293.0}, {0.5, 622.0}};
    for (const auto& [Fn, cut_over_k0] : cases) {
      const double U = speed_of(Fn, L), k0 = k0_of(U), lambda0 = 2.0 * kPi / k0;
      const std::string tag = "Fn " + support::format(Fn, 3) + ": ";
      std::vector<double> low_rms;
      for (const double runs : {40.0, 80.0}) {  // history in L/U; (a) and (b) on the longer run
        Ship ship = wigley_ship(kW100, hull, straight_path(U, 0.0, {0.0, 0.0}));
        CalmSea sea;
        FakeTimeline timeline(kPulses);
        const auto origin = ship.path->position(t);
        std::vector<double> Xl;
        for (double X = 1.0 * L; X <= 23.0 * L + 1e-9; X += h) Xl.push_back(X);
        std::vector<std::array<double, 2>> pl, pb, pm;
        for (const double y : {0.0, 0.5 * L, L})
          for (const double X : Xl) pl.push_back(to_scene(origin, 0.0, X, y));
        std::vector<double> Xb;
        for (double X = 5.0 * L; X <= 20.0 * L; X += lambda0 / 6.0) Xb.push_back(X);
        for (const double y : {0.0, 0.5 * L})
          for (const double X : Xb) pb.push_back(to_scene(origin, 0.0, X, y));
        for (double X = -1.5 * L; X <= 0.75 * L + 1e-9; X += 0.01 * L)
          for (double y = 0.0; y <= 0.5 * L + 1e-9; y += 0.01 * L)
            pm.push_back(to_scene(origin, 0.0, X, y));
        // Calibration line: the track behind the ship, X in [-13L, -3L] at the same h.
        std::vector<double> Xc;
        for (double X = -13.0 * L; X <= -3.0 * L + 1e-9; X += h) Xc.push_back(X);
        std::vector<std::array<double, 2>> pc;
        for (const double X : Xc) pc.push_back(to_scene(origin, 0.0, X, 0.0));
        std::vector<std::array<double, 2>> all = pl;
        all.insert(all.end(), pb.begin(), pb.end());
        all.insert(all.end(), pm.begin(), pm.end());
        all.insert(all.end(), pc.begin(), pc.end());
        KelvinParams params;
        params.kelvin_k_max_rad_m = cut_over_k0 * k0;
        params.kelvin_history_s = runs * L / U;
        WakeRun run;
        std::vector<KelvinFields> fl, fb, fm, fc;
        if (!run.ready(log,
                       scenario,
                       params,
                       &sea,
                       {ship.mesh.get()},
                       &timeline,
                       bounding_region(all, 10.0),
                       static_cast<std::int64_t>(all.size()),
                       1,
                       false) ||
            !kelvin_at(log,
                       scenario,
                       *run.wake.environment,
                       pl,
                       t,
                       kInfinity,
                       {0, 0},
                       fl,
                       curf::kEnvElevation) ||
            !kelvin_at(log,
                       scenario,
                       *run.wake.environment,
                       pb,
                       t,
                       kInfinity,
                       {0, 0},
                       fb,
                       curf::kEnvElevation) ||
            !kelvin_at(log,
                       scenario,
                       *run.wake.environment,
                       pm,
                       t,
                       kInfinity,
                       {0, 0},
                       fm,
                       curf::kEnvElevation) ||
            !kelvin_at(log,
                       scenario,
                       *run.wake.environment,
                       pc,
                       t,
                       kInfinity,
                       {0, 0},
                       fc,
                       curf::kEnvElevation))
          break;
        std::vector<LineSplit> lines;
        for (int j = 0; j < 3; ++j) {
          std::vector<double> eta;
          for (std::size_t n = 0; n < Xl.size(); ++n) eta.push_back(fl[j * Xl.size() + n].eta);
          lines.push_back(split_line(eta, Xl, h, k0, [L](double X) {
            return tukey(X, 1.0 * L, 3.0 * L, 20.0 * L, 23.0 * L);
          }));
        }
        low_rms.push_back(lines[0].low_rms);
        double peak = 0.0;
        for (const auto& v : fm) peak = std::max(peak, std::abs(v.eta));
        // (b) the Hann-windowed k0 component for X >= 5 L, on both runs.
        for (int line = 0; line < 2; ++line) {
          cplx sum = 0.0;
          double weights = 0.0;
          for (std::size_t n = 0; n < Xb.size(); ++n) {
            const double w = 0.5 - 0.5 * std::cos(2.0 * kPi * n / (Xb.size() - 1));
            sum += w * fb[line * Xb.size() + n].eta * std::exp(-kI * k0 * Xb[n]);
            weights += w;
          }
          log.at_most(tag + "run " + support::format(runs, 3) + " L/U: (b) k0 component on y = " +
                          support::format(0.5 * line, 2) + " L over max|eta|",
                      2.0 * std::abs(sum) / weights / peak,
                      1e-4);
        }
        if (runs < 80.0) continue;
        // (a) the high-passed residual at ten log-spaced X in [3L, 20L] (nearest line sample).
        std::vector<double> Xa, R;
        for (int n = 0; n < 10; ++n) {
          const double X = 3.0 * L * std::pow(20.0 / 3.0, n / 9.0);
          const std::size_t i = static_cast<std::size_t>(std::lround((X - 1.0 * L) / h));
          double m = 0.0;
          for (const LineSplit& line : lines) m = std::max(m, std::abs(line.high[i]));
          Xa.push_back(Xl[i]);
          R.push_back(m);
        }
        // The floor is 3x the GPU synthesis error of a known single
        // wave at the same grid, band and filter. On the track behind the ship the far field is
        // the transverse wave, exp(i k0 X) with a slowly varying amplitude; after the same
        // high-pass, a fit of (a0 + a1 xi) cos(k0 X) + (b0 + b1 xi) sin(k0 X) in windows of
        // 4 lambda0 over X in [-11L, -5L] leaves the synthesis error as its residual.
        double calibration = 0.0;
        {
          std::vector<double> eta;
          for (const auto& v : fc) eta.push_back(v.eta);
          const LineSplit line = split_line(eta, Xc, h, k0, [L](double X) {
            return tukey(X, -13.0 * L, -11.0 * L, -5.0 * L, -3.0 * L);
          });
          const double width = std::min(4.0 * lambda0, 6.0 * L);
          double sum = 0.0;
          std::size_t count = 0;
          for (double start = -11.0 * L; start + width <= -5.0 * L + 1e-9; start += width) {
            std::vector<std::vector<double>> rows;
            std::vector<double> rhs;
            for (std::size_t n = 0; n < Xc.size(); ++n) {
              if (Xc[n] < start || Xc[n] > start + width) continue;
              const double xi = (Xc[n] - start) / width - 0.5, c = std::cos(k0 * Xc[n]),
                           s = std::sin(k0 * Xc[n]);
              rows.push_back({c, s, xi * c, xi * s});
              rhs.push_back(line.high[n]);
            }
            if (rows.size() < 8) continue;
            sum += fit_residual(rows, rhs, least_squares(rows, rhs));
            count += rows.size();
          }
          calibration = count > 0 ? std::sqrt(sum / static_cast<double>(count)) / peak : kInfinity;
        }
        log.note(tag + "(a) plane-wave calibration: synthesis error / max|eta| " +
                 support::format(calibration, 3));
        // Points at or below the floor are not fitted; with fewer than three above it, the next
        // points enter at the floor value, an upper bound that can only lower the fitted exponent.
        if (3.0 * calibration > 1e-4)
          log.note(tag +
                   "(a) report: the calibrated floor exceeds (b)'s wave bound 1e-4; (b) remains "
                   "the wave check");
        const double floor = 3.0 * calibration * peak;
        std::vector<std::vector<double>> rows;
        std::vector<double> rhs;
        for (std::size_t n = 0; n < Xa.size(); ++n)
          if (R[n] > floor || rows.size() < 3)
            rows.push_back({1.0, std::log(Xa[n])}), rhs.push_back(std::log(std::max(R[n], floor)));
        const bool all_low = *std::max_element(R.begin(), R.end()) <= floor;
        if (all_low) {
          log.note(tag +
                   "(a) the high-passed residual is below the calibrated floor over [3L, 20L]: no "
                   "upstream wave");
        } else {
          const auto fit = least_squares(rows, rhs);
          log.at_least(tag + "(a) high-passed (k > k0/4) upstream decay exponent over 3-20 L",
                       -fit[1],
                       2.0);
        }
        std::string trace;
        for (std::size_t n = 0; n < Xa.size(); ++n) trace += " " + support::format(R[n] / peak, 3);
        log.note(tag + "(a) report: high-passed residual / max|eta| at the ten X:" + trace);
      }
      if (low_rms.size() == 2)
        log.at_least(tag + "low-k (k <= k0/4) start transient: line rms at 40 L/U over 80 L/U",
                     low_rms[0] / low_rms[1],
                     1.2);
    }
    return log.finish();
  }

  // ======================= wave resistance and the discretization =======================

  int wave_resistance() {
    CheckLog log("wake.kelvin.wave_resistance");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    const Wigley hull = Wigley::parabolic(100.0);
    const double k_cap = 4.0 * kPi;
    for (const auto& [Fn, cw_study] : kWigleyCw) {
      const double U = speed_of(Fn, hull.L);
      Ship ship = wigley_ship(kW100, hull, straight_path(U, 0.0, {0.0, 0.0}));
      CalmSea sea;
      FakeTimeline timeline(kPulses);
      KelvinParams params;
      params.kelvin_k_max_rad_m = k_cap;
      params.kelvin_history_s = 60.0;
      WakeRun run;
      if (!prepare_only(log, scenario, run, params, &sea, {ship.mesh.get()}, &timeline)) continue;
      std::vector<Json> keep;
      const Json* record = vessel_of(log, run, kW100, keep);
      if (record == nullptr) continue;
      const std::string tag = "Fn " + support::format(Fn, 3) + ": ";
      const double expected = michell_resistance(hull, U, k_cap, false);
      const double R = record->num("wave_resistance_n");
      log.near_rel(tag + "Michell R of the evaluated sources, band 4 pi (N)",
                   R,
                   expected,
                   kResistanceTolerance);
      const double S = kWigleyWettedArea, cw = R / (0.5 * kRho * U * U * S);
      log.note(tag + "C_w " + support::format(cw, 6) + "; wake study unbanded " +
               support::format(cw_study, 6));
      for (const auto& [fk, ck] : kKang1982)
        if (std::abs(fk - Fn) < 0.0011)
          log.note(tag + "Kang (1982) report only: " + support::format(ck, 4) + ", difference " +
                   support::format(cw - ck, 3) +
                   ", 2 sigma + 3 % = " + support::format(2 * 0.03e-3 + 0.03 * ck, 3));
      // The discretization rule.
      const RuleCounts rule = rule_counts(hull.waterline_length(), hull.T, U, k_cap);
      const Json* panels = record->get("panels");
      log.is_true(tag + "panels [N_x, N_z] by the discretization rule (" + std::to_string(rule.nx) +
                      ", " + std::to_string(rule.nz) + ")",
                  panels != nullptr && panels->items.size() == 2 &&
                      panels->items[0].number == rule.nx && panels->items[1].number == rule.nz);
      log.near_rel(tag + "time step by the discretization rule (s)",
                   record->num("time_step_s"),
                   rule.dt_s,
                   1e-12);
      log.near_rel(tag + "k_max_rad_m is the cap", record->num("k_max_rad_m"), k_cap, 1e-15);
    }
    // Refinement multiplies the counts and divides the step.
    {
      const double U = speed_of(0.3, hull.L);
      Ship ship = wigley_ship(kW100, hull, straight_path(U, 0.0, {0.0, 0.0}));
      CalmSea sea;
      FakeTimeline timeline(kPulses);
      KelvinParams params;
      params.kelvin_k_max_rad_m = kPi / 8.0;
      params.kelvin_history_s = 60.0;
      params.refinement = {1, 2, 3};
      WakeRun run;
      if (prepare_only(log, scenario, run, params, &sea, {ship.mesh.get()}, &timeline)) {
        std::vector<Json> keep;
        if (const Json* record = vessel_of(log, run, kW100, keep)) {
          const RuleCounts rule = rule_counts(hull.L, hull.T, U, kPi / 8.0);
          const Json* panels = record->get("panels");
          log.is_true("refinement {x 1, z 2, t 3}: panels 2 N_x, 4 N_z",
                      panels != nullptr && panels->items.size() == 2 &&
                          panels->items[0].number == 2 * rule.nx &&
                          panels->items[1].number == 4 * rule.nz);
          log.near_rel("refinement {x 1, z 2, t 3}: time step dt / 8",
                       record->num("time_step_s"),
                       rule.dt_s / 8.0,
                       1e-12);
        }
      }
    }
    return log.finish();
  }

  // ======================= band-limit diagnostic f_drop =======================

  int band_limit() {
    CheckLog log("wake.kelvin.band_limit");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    const Wigley hull = Wigley::parabolic(100.0);
    const double U = speed_of(0.3, hull.L), k_cap = 4.0 * kPi;
    Ship ship = wigley_ship(kW100, hull, straight_path(U, 0.0, {0.0, 0.0}));
    CalmSea sea;
    FakeTimeline timeline(kPulses);
    KelvinParams params;
    params.kelvin_k_max_rad_m = k_cap;
    params.kelvin_history_s = 60.0;
    WakeRun run;
    if (!prepare_only(log, scenario, run, params, &sea, {ship.mesh.get()}, &timeline))
      return log.finish();
    std::vector<Json> keep;
    const Json* record = vessel_of(log, run, kW100, keep);
    if (record == nullptr) return log.finish();
    const Json* ladder = record->get("f_drop");
    std::vector<double> expected_k;
    for (int n = 0; n <= 6; ++n)
      if (kPi * std::pow(2.0, 2 - n) <= k_cap * (1.0 + 1e-12))
        expected_k.push_back(kPi * std::pow(2.0, 2 - n));
    if (std::abs(expected_k.front() - k_cap) > 1e-12 * k_cap)
      expected_k.insert(expected_k.begin(), k_cap);
    if (!log.is_true(
            "f_drop ladder: one entry per frozen k (pi 2^(2-n), n = 0..6, k <= k_eff) and k_eff",
            ladder != nullptr && ladder->items.size() == expected_k.size()))
      return log.finish();
    for (const Json& entry : ladder->items) {
      if (entry.items.size() != 2) continue;
      const double k = entry.items[0].number, f = entry.items[1].number;
      const double expected = f_drop(hull, U, k);
      log.near_abs("f_drop at k " + support::format(k, 6) + " rad/m",
                   f,
                   expected,
                   0.01 * expected + 1e-3);
    }
    return log.finish();
  }

  // ======================= steady cuts and unsteady -> steady =======================

  namespace {

    struct SteadyData {
      std::vector<std::array<double, 2>> Xy;
      std::vector<double> eta, ex, ey;
      std::vector<std::string> cut;
    };

    bool read_reference(CheckLog& log,
                        const std::string& file,
                        const std::string& which,
                        SteadyData& out) {
      std::vector<std::string> header;
      std::vector<std::vector<std::string>> rows;
      const std::string path = data_dir + "/" + file;
      if (!log.is_true("reference data " + path + " (make_kelvin_reference.py)",
                       read_csv(path, header, rows)))
        return false;
      const int c = header_index(header, "case"), k = header_index(header, "cut"),
                x = header_index(header, "X"), y = header_index(header, "y"),
                e = header_index(header, "eta"), gx = header_index(header, "eta_X"),
                gy = header_index(header, "eta_y");
      for (const auto& row : rows) {
        if (row.size() < header.size() || row[c] != which) continue;
        out.cut.push_back(row[k]);
        out.Xy.push_back({std::stod(row[x]), std::stod(row[y])});
        out.eta.push_back(std::stod(row[e]));
        out.ex.push_back(std::stod(row[gx]));
        out.ey.push_back(std::stod(row[gy]));
      }
      return log.is_true("reference case " + which + " present", !out.Xy.empty());
    }

  }  // namespace

  int steady() {
    CheckLog log("wake.kelvin.steady");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    SteadyData data;
    if (!read_reference(log, "kelvin_cuts.csv", "steady_w100_fn030_pi8", data)) return log.finish();
    const Wigley hull = Wigley::parabolic(100.0);
    const double U = speed_of(0.3, hull.L), t = 2.0;
    std::map<double, double> error_of;
    for (const double history : {60.0, 240.0, 960.0}) {
      Ship ship = wigley_ship(kW100, hull, straight_path(U, 0.0, {0.0, 0.0}));
      CalmSea sea;
      FakeTimeline timeline(kPulses);
      const auto origin = ship.path->position(t);
      std::vector<std::array<double, 2>> points;
      for (const auto& p : data.Xy) points.push_back(to_scene(origin, 0.0, p[0], p[1]));
      KelvinParams params;
      params.kelvin_k_max_rad_m = kPi / 8.0;
      params.kelvin_history_s = history;
      WakeRun run;
      std::vector<KelvinFields> f;
      if (!run.ready(log,
                     scenario,
                     params,
                     &sea,
                     {ship.mesh.get()},
                     &timeline,
                     bounding_region(points, 50.0),
                     static_cast<std::int64_t>(points.size()),
                     1) ||
          !kelvin_at(log,
                     scenario,
                     *run.wake.environment,
                     points,
                     t,
                     kInfinity,
                     {0, 0},
                     f,
                     curf::kEnvElevation | curf::kEnvSlope))
        return log.finish();
      double worst = 0.0;
      for (const std::string& name : {std::string("y=0.5L"),
                                      std::string("y=1L"),
                                      std::string("X=-1L"),
                                      std::string("X=-2L")}) {
        std::vector<double> me, ee, ms, es;
        for (std::size_t i = 0; i < f.size(); ++i) {
          if (data.cut[i] != name) continue;
          const bool longitudinal = name[0] == 'y';
          me.push_back(f[i].eta);
          ee.push_back(data.eta[i]);
          ms.push_back(longitudinal ? f[i].sx : f[i].sy);
          es.push_back(longitudinal ? data.ex[i] : data.ey[i]);
        }
        const double e_eta = relative_l2(me, ee), e_slope = relative_l2(ms, es);
        worst = std::max({worst, e_eta, e_slope});
        if (history == 960.0) {
          log.at_most("cut " + name + ": eta against the steady Michell field, relative L2",
                      e_eta,
                      kCutFieldTolerance);
          log.at_most("cut " + name + ": along-cut slope against the steady field, relative L2",
                      e_slope,
                      kCutFieldTolerance);
        } else {
          log.note("history " + support::format(history, 4) + " s, cut " + name + ": eta " +
                   support::format(e_eta, 4) + ", slope " + support::format(e_slope, 4));
        }
      }
      error_of[history] = worst;
    }
    log.at_most("unsteady -> steady: worst cut error at 960 s",
                error_of[960.0],
                kTimeDependentTolerance);
    log.at_most("the error falls from 60 s to 960 s of straight run",
                error_of[960.0],
                error_of[60.0]);
    log.note("report: worst error 60 s " + support::format(error_of[60.0], 4) + ", 240 s " +
             support::format(error_of[240.0], 4) + ", 960 s " +
             support::format(error_of[960.0], 4));
    return log.finish();
  }

}  // namespace wake_kelvin_checks
