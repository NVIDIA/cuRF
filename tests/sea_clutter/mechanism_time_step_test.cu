// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief GPU checks of the time-decimated sea sampling of curf.sea_clutter.ocean.
 *
 * - sea_time_step: the default knot step, the interpolation against exact samples, carriers at
 *   the default against exact sampling, the knot cache.
 */

#include "mechanism_checks.hpp"

namespace mechanism_checks {

  namespace {

    // ---- Time-decimated sea sampling ----
    constexpr double kPrf = 1518.7756067485634;  // the pulse rate of these checks, Hz
    // The plug-in preset sea state 5: H_s 3.0 m, T_p 8 s, U10 12 m/s (gamma 3.3, s_max 10).
    const ref::SeaState kSeaState5{3.0, 8.0, 3.3, 10.0};

    // The default knot step (docs/explanation/simulation/physics/sea-clutter.md, "Sea sampling in
    // time"), evaluated here from the formula: the largest 2^a 5^b ns at most min((4 lambda / (225
    // g^2 k_c sigma_s))^(1/4), 50 ms).
    double step_bound_s(double lambda, double k_c, double slope_variance) {
      if (!(slope_variance > 0.0)) return std::numeric_limits<double>::infinity();
      return std::pow(4.0 * lambda /
                          (225.0 * curf::kStandardGravity * curf::kStandardGravity * k_c *
                           std::sqrt(slope_variance)),
                      0.25);
    }
    std::int64_t expected_step_ns(double lambda, double k_c, double slope_variance) {
      const double limit = std::min(step_bound_s(lambda, k_c, slope_variance) * 1e9, 5e7);
      std::int64_t best = 1;
      for (std::int64_t two = 1; two <= 512; two *= 2)
        for (std::int64_t value = two; value <= 1000000000; value *= 5)
          if (static_cast<double>(value) <= limit) best = std::max(best, value);
      return best;
    }
    // The a-priori LOS bound E_LOS = (9/16) g^2 k_c sigma_s dt^4.
    double los_bound(double k_c, double slope_variance, double dt) {
      return 9.0 / 16.0 * curf::kStandardGravity * curf::kStandardGravity * k_c *
             std::sqrt(slope_variance) * std::pow(dt, 4);
    }

    std::int64_t floor_div(std::int64_t a, std::int64_t b) { return a / b - (a % b < 0 ? 1 : 0); }

    // The knots one time needs: k on a knot, else k-1..k+2.
    void knots_of(std::int64_t time_ns, std::int64_t step_ns, std::set<std::int64_t>& out) {
      const std::int64_t k = floor_div(time_ns, step_ns);
      if (time_ns == k * step_ns) {
        out.insert(k);
        return;
      }
      for (std::int64_t j = k - 1; j <= k + 2; ++j) out.insert(j);
    }

    std::unique_ptr<ModalSea> modal_sea_at(CheckLog& log,
                                           Runtime& runtime,
                                           const ref::SeaState& state,
                                           double wind,
                                           double k_cut,
                                           std::uint64_t seed) {
      auto sea = std::make_unique<ModalSea>(state, wind, k_cut, seed, 1.0);
      return sea->upload(log, runtime.stream()) ? std::move(sea) : nullptr;
    }

    // The default step against the formula, and the explicit values.
    void time_step_default(CheckLog& log, Runtime& runtime) {
      struct Case {
        std::string name;
        double frequency, spacing;
        curf::IEnvironmentModel* sea;
        double slope_variance;
      };
      const double x_band = 9.65e9, c_band = 5.405e9;
      WaveParams steep = one_wave(0.0);
      steep.amplitude_m = 0.3 / steep.wavenumber;  // steepness 0.3: the bound falls below 50 ms
      CalmCase calm_case;  // no resolved waves, the SS4 spectrum above the cut
      TestSea one(one_wave(1.0)), steep_sea(steep),
          calm(calm_case.wave, kAllFields, &calm_case.spectrum, mref::kPi / 2.0);
      const auto ss5 = modal_sea_at(log, runtime, kSeaState5, 12.0, mref::kPi, 1);
      const auto ss3 = modal_sea_at(log, runtime, mref::kSeaState3, 6.5, mref::kPi, 1);
      if (!ss5 || !ss3) return;
      const auto variance = [](const std::array<double, 6>& m) { return m[0] + m[1]; };
      const std::vector<Case> cases = {
          {"one wave, X, 1 m", x_band, 1.0, &one, variance(one.moments(0.0, mref::kPi))},
          {"steep wave, X, 0.5 m",
           x_band,
           0.5,
           &steep_sea,
           variance(steep_sea.moments(0.0, 2.0 * mref::kPi))},
          {"calm, C, 2 m", c_band, 2.0, &calm, 0.0},
          {"modal SS5, X, 1 m",
           x_band,
           1.0,
           ss5.get(),
           ss5->bands().resolved[0] + ss5->bands().resolved[1]},
          {"modal SS3, C, 1 m",
           c_band,
           1.0,
           ss3.get(),
           ss3->bands().resolved[0] + ss3->bands().resolved[1]}};
      for (const Case& cs : cases) {
        MechanismConfig mc;
        mc.origin_m[0] = mc.origin_m[1] = -8.0;
        mc.extent_m[0] = mc.extent_m[1] = 16.0;
        mc.spacing_m = cs.spacing;
        mc.frequency_hz = cs.frequency;
        Run run;
        if (!run.start(log, runtime, *cs.sea, mc, 4)) return;
        const double k_c = mref::kPi / cs.spacing, lambda = wavelength(cs.frequency);
        const std::int64_t expected = expected_step_ns(lambda, k_c, cs.slope_variance);
        log.equal(cs.name + ": default sea_time_step (ns)",
                  run.mechanism().ocean().sea_time_step_ns(),
                  expected);
        log.note(cs.name + ": bound " +
                 std::to_string(step_bound_s(lambda, k_c, cs.slope_variance)) + " s, sigma_s " +
                 std::to_string(std::sqrt(cs.slope_variance)));
      }
      for (const auto& [value, expected] :
           std::vector<std::pair<double, std::int64_t>>{{0.0, 0}, {0.025, 25000000}}) {
        MechanismConfig mc = calm_config(c_band);
        mc.sea_time_step_s = value;
        Run run;
        if (!run.start(log, runtime, calm, mc, 4)) return;
        log.equal("sea_time_step_s " + std::to_string(value) + " (ns in use)",
                  run.mechanism().ocean().sea_time_step_ns(),
                  expected);
      }
      for (const double value : {-0.01, 0.03, 2.0, 1e-10}) {
        MechanismConfig mc = calm_config(c_band);
        mc.sea_time_step_s = value;
        Mechanism m;
        const curf::Status s = m.create(mc);
        log.is_true("sea_time_step_s " + real(value) + ": refused at parse or create",
                    !curf::is_ok(s) && s.code == curf::StatusCode::invalid_argument,
                    s.message ? s.message : "");
      }
    }

    // The mechanism's interpolation kernel on knots of the modal sea against the sea sampled at
    // every pulse time.
    void time_step_fields(CheckLog& log,
                          Runtime& runtime,
                          const std::string& name,
                          const ref::SeaState& state,
                          double wind) {
      const double frequency = 9.65e9, spacing = 1.0, k_c = mref::kPi / spacing,
                   lambda = wavelength(frequency);
      const auto sea = modal_sea_at(log, runtime, state, wind, k_c, 3);
      if (!sea) return;
      const double slope_variance = sea->bands().resolved[0] + sea->bands().resolved[1];
      const std::int64_t step_ns = expected_step_ns(lambda, k_c, slope_variance);
      const double dt = step_ns * 1e-9;
      const std::int64_t nx = 128, ny = 64, patches = nx * ny;
      const int pulses = 320;
      std::vector<std::int64_t> time_ns(pulses);
      for (int n = 0; n < pulses; ++n) time_ns[n] = std::llround((0.3 + n / kPrf) * 1e9);
      const std::int64_t first_knot = floor_div(time_ns.front(), step_ns) - 1;
      const std::int64_t knot_count = floor_div(time_ns.back(), step_ns) + 2 - first_knot + 1;
      // Points relative to the anchor (scene origin), as the mechanism places its grid.
      std::vector<float> grid(3 * patches);
      for (std::int64_t p = 0; p < patches; ++p) {
        grid[3 * p] = static_cast<float>(-64.0 + (p % nx + 0.5) * spacing);
        grid[3 * p + 1] = static_cast<float>(-32.0 + (p / nx + 0.5) * spacing);
        grid[3 * p + 2] = 0.0F;
      }
      const curf::ExecCtx ctx = runtime.context();
      const std::uint32_t fields = curf::sea_clutter::kSampleFields;
      const int columns = curf::sea_clutter::kColumnCount;
      // Sample `times` (s since the block epoch) at every grid point into out
      // [times][patches][columns].
      const auto sample = [&](const std::vector<double>& times, DeviceBuffer<float>& out) {
        const std::int64_t n = static_cast<std::int64_t>(times.size()) * patches;
        std::vector<float> points(3 * n);
        std::vector<std::uint32_t> index(n);
        std::vector<double> t(times.size());
        for (std::size_t i = 0; i < times.size(); ++i) {
          t[i] = times[i];
          for (std::int64_t p = 0; p < patches; ++p) {
            index[i * patches + p] = static_cast<std::uint32_t>(i);
            for (int a = 0; a < 3; ++a) points[3 * (i * patches + p) + a] = grid[3 * p + a];
          }
        }
        DeviceBuffer<float> d_points;
        DeviceBuffer<std::uint32_t> d_index;
        DeviceBuffer<double> d_times, d_anchor;
        const std::vector<double> anchor = {0.0, 0.0, 0.0};
        curf::EnvSampleCapacity capacity{n, static_cast<std::int32_t>(times.size()), fields};
        curf::EnvSampleOptions options{};
        options.k_max_rad_m = k_c;
        return d_points.upload(log, points, runtime.stream()) &&
               d_index.upload(log, index, runtime.stream()) &&
               d_times.upload(log, t, runtime.stream()) &&
               d_anchor.upload(log, anchor, runtime.stream()) &&
               out.allocate(log, static_cast<std::size_t>(n * columns)) &&
               log.status_ok("reserve the modal sea", sea->reserve_samples(capacity, ctx)) &&
               log.status_ok(
                   "sample the modal sea",
                   sea->sample(fields,
                               {kBlockEpochNs},
                               view(d_points.data(), curf::DType::f32, curf::Device::cuda, {n, 3}),
                               view(d_anchor.data(), curf::DType::f64, curf::Device::cuda, {3}),
                               view(d_times.data(),
                                    curf::DType::f64,
                                    curf::Device::cuda,
                                    {static_cast<std::int64_t>(times.size())}),
                               view(d_index.data(), curf::DType::u32, curf::Device::cuda, {n}),
                               options,
                               view(out.data(), curf::DType::f32, curf::Device::cuda, {n, columns}),
                               ctx)) &&
               cuda_ok(log, "sync", cudaStreamSynchronize(runtime.stream()));
      };
      std::vector<double> knot_times, pulse_times;
      for (std::int64_t k = 0; k < knot_count; ++k) knot_times.push_back((first_knot + k) * dt);
      for (const std::int64_t t : time_ns) pulse_times.push_back(t * 1e-9);
      DeviceBuffer<float> knots, exact, interpolated;
      if (!sample(knot_times, knots) || !sample(pulse_times, exact) ||
          !interpolated.allocate(log, static_cast<std::size_t>(pulses) * patches * columns))
        return;
      curf::sea_clutter::KnotEntries entries{};
      for (int n = 0; n < pulses; ++n) {
        const std::int64_t k = floor_div(time_ns[n], step_ns);
        const int at = entries.count++;
        entries.destination[at] = n;
        entries.fraction[at] =
            static_cast<double>(time_ns[n] - k * step_ns) / static_cast<double>(step_ns);
        for (int j = 0; j < 4; ++j)
          entries.slot[at][j] =
              static_cast<std::int32_t>((entries.fraction[at] == 0.0 ? k : k - 1 + j) - first_knot);
        if (entries.count == curf::sea_clutter::kKnotLaunchEntries || n + 1 == pulses) {
          if (!log.status_ok("interpolate",
                             curf::sea_clutter::launch_interpolate_knots(knots.data(),
                                                                         patches,
                                                                         entries,
                                                                         interpolated.data(),
                                                                         runtime.stream())))
            return;
          entries.count = 0;
        }
      }
      std::vector<float> e, i;
      if (!exact.download(log,
                          e,
                          static_cast<std::size_t>(pulses) * patches * columns,
                          runtime.stream()) ||
          !interpolated.download(log,
                                 i,
                                 static_cast<std::size_t>(pulses) * patches * columns,
                                 runtime.stream()))
        return;
      double sup[10] = {}, mean[10] = {}, err[10] = {}, los = 0.0;
      const double sin_t = std::sin(kTheta), cos_t = std::cos(kTheta);
      for (std::size_t r = 0; r < e.size() / columns; ++r) {
        for (int c = 0; c < columns; ++c) {
          mean[c] += e[r * columns + c];
          err[c] = std::max(err[c],
                            std::abs(static_cast<double>(i[r * columns + c]) - e[r * columns + c]));
        }
        // The worst line of sight at 35 deg: sin(theta) |horizontal| + cos(theta) |vertical|.
        const double dx = static_cast<double>(i[r * columns + 6]) - e[r * columns + 6];
        const double dy = static_cast<double>(i[r * columns + 7]) - e[r * columns + 7];
        const double dz = static_cast<double>(i[r * columns]) - e[r * columns];
        los = std::max(los, sin_t * std::hypot(dx, dy) + cos_t * std::abs(dz));
      }
      const double rows = static_cast<double>(e.size() / columns);
      for (int c = 0; c < columns; ++c) mean[c] /= rows;
      double range[10] = {};
      for (std::size_t r = 0; r < e.size() / columns; ++r)
        for (int c = 0; c < columns; ++c) {
          range[c] = std::max(range[c], std::abs(e[r * columns + c] - mean[c]));
          sup[c] = std::max(sup[c], static_cast<double>(std::abs(e[r * columns + c])));
        }
      const double bound = los_bound(k_c, slope_variance, dt);
      log.note(name + ": step " + std::to_string(dt) + " s, sigma_s " +
               std::to_string(std::sqrt(slope_variance)) + ", a-priori E_LOS " +
               std::to_string(bound) + " m, " + std::to_string(knot_count) + " knots");
      log.at_most(name + ": a-priori LOS bound E_LOS(dt) <= lambda/100 (m)", bound, lambda / 100.0);
      log.at_most(name + ": LOS position error (m) <= lambda/100", los, lambda / 100.0);
      const double omega_c = std::sqrt(curf::kStandardGravity * k_c);
      const double factor = 3.0 / 128.0 * std::pow(2.0 * omega_c * dt, 4);
      const char* names[] = {"elevation",
                             "slope x",
                             "slope y",
                             "velocity x",
                             "velocity y",
                             "velocity z",
                             "displacement x",
                             "displacement y",
                             "Jacobian",
                             "divergence"};
      for (int c = 0; c < columns; ++c) {
        const double tolerance = factor * range[c] + 1e-6 * sup[c];
        log.at_most(name + ": " + names[c] + " max |interpolated - exact| (bound " +
                        std::to_string(tolerance) + ")",
                    err[c],
                    tolerance);
        log.note(name + ": " + names[c] + " error / range " + std::to_string(err[c] / range[c]));
      }
    }

    // The mechanism at the default step against exact sampling, two blocks of 16 pulses.
    void time_step_carriers(CheckLog& log,
                            Runtime& runtime,
                            const std::string& name,
                            const ref::SeaState& state,
                            double wind) {
      const double frequency = 9.65e9, k_c = mref::kPi, lambda = wavelength(frequency),
                   k_r = radar_k(frequency);
      Carriers c[2][2];
      std::int64_t step_ns = 0;
      double slope_variance = 0.0;
      const std::array<double, 3> tx = tx_for(kTheta, kUpwind, kSlant);
      for (int mode = 0; mode < 2; ++mode) {
        const auto sea = modal_sea_at(log, runtime, state, wind, k_c, 4);
        if (!sea) return;
        slope_variance = sea->bands().resolved[0] + sea->bands().resolved[1];
        MechanismConfig mc;
        mc.origin_m[0] = -64.0;
        mc.origin_m[1] = -32.0;
        mc.extent_m[0] = 128.0;
        mc.extent_m[1] = 64.0;
        mc.spacing_m = 1.0;
        mc.frequency_hz = frequency;
        mc.seed = 21;
        if (mode == 1) mc.sea_time_step_s = 0.0;
        Run run;
        if (!run.start(log, runtime, *sea, mc, 16)) return;
        if (mode == 0) step_ns = run.mechanism().ocean().sea_time_step_ns();
        for (int b = 0; b < 2; ++b) {
          std::vector<double> times;
          for (int n = 0; n < 16; ++n) times.push_back(0.3 + (16 * b + n) / kPrf);
          if (!run.run(log, rows_at(times, tx, frequency, 1 + 16 * b), b, &c[mode][b])) return;
        }
      }
      const double phase_tolerance =
          2.0 * k_r * los_bound(k_c, slope_variance, step_ns * 1e-9) + 1e-3;
      double phase_worst = 0.0, amplitude_sq = 0.0, power[2][2] = {};
      std::int64_t compared = 0, set_mismatch = 0;
      const std::int64_t patches = 128 * 64;
      for (int b = 0; b < 2; ++b)
        for (int row = 0; row < 16; ++row)
          for (std::int64_t k = 0; k < c[0][b].count; ++k) {
            const bool zero_d = is_zero(c[0][b].s(row, k, 0), c[0][b].s(row, k, 1));
            const bool zero_e = is_zero(c[1][b].s(row, k, 0), c[1][b].s(row, k, 1));
            if (k >= 3 * patches) set_mismatch += zero_d != zero_e;
            for (int pol = 0; pol < 2; ++pol) {
              const std::complex<double> d = phasor(c[0][b], row, k, pol, tx, k_r),
                                         e = phasor(c[1][b], row, k, pol, tx, k_r);
              power[0][pol] += std::norm(d);
              power[1][pol] += std::norm(e);
              if (zero_d || zero_e || std::abs(e) == 0.0) continue;
              phase_worst = std::max(phase_worst, std::abs(std::arg(d * std::conj(e))));
              amplitude_sq += ref::square((std::abs(d) - std::abs(e)) / std::abs(e));
              ++compared;
            }
          }
      log.note(name + ": step " + std::to_string(step_ns * 1e-9) + " s, " +
               std::to_string(compared) + " carrier amplitudes");
      log.at_most(name + ": per-carrier phase difference (rad) <= 2 k_r E_LOS + 1e-3",
                  phase_worst,
                  phase_tolerance);
      log.at_most(name + ": RMS relative amplitude difference",
                  std::sqrt(amplitude_sq / std::max<std::int64_t>(compared, 1)),
                  1e-3);
      for (int pol = 0; pol < 2; ++pol)
        log.near_rel(name + (pol == 0 ? ": HH" : ": VV") + " block power, default / exact",
                     power[0][pol],
                     power[1][pol],
                     1e-4);
      log.equal(name + ": breaker pool entries differing (present vs absent)", set_mismatch, 0);
    }

    // Each knot is sampled once for dense pulses; sparse blocks pass through groups and match a
    // cache that holds them in one group.
    void time_step_cache(CheckLog& log, Runtime& runtime) {
      MechanismConfig mc;
      mc.origin_m[0] = mc.origin_m[1] = -32.0;
      mc.extent_m[0] = mc.extent_m[1] = 64.0;
      mc.spacing_m = 2.0;
      mc.frequency_hz = 9.65e9;
      const std::array<double, 3> tx = tx_for(kTheta, kUpwind, kSlant);
      std::vector<std::vector<double>> blocks;
      for (int b = 0; b < 64; ++b) {
        std::vector<double> times;
        for (int n = 0; n < 16; ++n) times.push_back(0.3 + (16 * b + n) / kPrf);
        blocks.push_back(times);
      }
      const std::size_t dense = blocks.size();
      for (const double start : {2.013, 4.013}) {
        std::vector<double> times;
        for (int n = 0; n < 8; ++n) times.push_back(start + 0.25 * n);
        blocks.push_back(times);
      }
      std::vector<Carriers> out[2];
      for (int variant = 0; variant < 2; ++variant) {
        TestSea sea(one_wave(1.0));
        MechanismConfig config = mc;
        config.max_block_rows = variant == 0 ? 16 : 64;
        Run run;
        if (!run.start(log, runtime, sea, config, 16)) return;
        const std::int64_t step_ns = run.mechanism().ocean().sea_time_step_ns();
        std::set<std::int64_t> needed;
        std::int64_t id = 1;
        const int before = sea.calls();
        for (std::size_t b = 0; b < blocks.size(); ++b) {
          if (b == dense && variant == 0)
            log.equal("dense blocks: sample calls = distinct knots needed (each once)",
                      sea.calls() - before,
                      static_cast<std::int64_t>(needed.size()));
          if (b < dense)
            for (const double t : blocks[b]) {
              const std::int64_t t_ns = kBlockEpochNs + std::llround(t * 1e9);
              knots_of(t_ns, step_ns, needed);
              knots_of(floor_div(t_ns, 1000000000) * 1000000000,
                       step_ns,
                       needed);  // the slot start
            }
          Carriers c;
          if (!run.run(log,
                       rows_at(blocks[b], tx, mc.frequency_hz, id),
                       static_cast<std::int64_t>(b),
                       &c))
            return;
          id += static_cast<std::int64_t>(blocks[b].size());
          out[variant].push_back(std::move(c));
        }
        if (variant == 0)
          log.note("sparse blocks: " + std::to_string(sea.calls() - before) +
                   " sample calls in all");
      }
      int differing = 0;
      for (std::size_t b = 0; b < blocks.size(); ++b) {
        const Carriers &a = out[0][b], &o = out[1][b];
        differing +=
            a.raw_position.size() != o.raw_position.size() ||
            a.raw_amplitude.size() != o.raw_amplitude.size() ||
            std::memcmp(a.raw_position.data(),
                        o.raw_position.data(),
                        a.raw_position.size() * sizeof(double)) != 0 ||
            std::memcmp(a.velocity.data(), o.velocity.data(), a.velocity.size() * sizeof(float)) !=
                0 ||
            std::memcmp(a.raw_amplitude.data(),
                        o.raw_amplitude.data(),
                        a.raw_amplitude.size() * sizeof(curf::c64)) != 0;
      }
      log.equal("blocks differing bitwise between a 21-knot and a 64-knot cache", differing, 0);
    }

  }  // namespace

  int sea_time_step() {
    CheckLog log("sea_time_step");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    time_step_default(log, runtime);
    time_step_fields(log, runtime, "SS5", kSeaState5, 12.0);
    time_step_fields(log, runtime, "SS3", mref::kSeaState3, 6.5);
    time_step_carriers(log, runtime, "SS5 carriers", kSeaState5, 12.0);
    time_step_carriers(log, runtime, "SS3 carriers", mref::kSeaState3, 6.5);
    time_step_cache(log, runtime);
    return log.finish();
  }

}  // namespace mechanism_checks
