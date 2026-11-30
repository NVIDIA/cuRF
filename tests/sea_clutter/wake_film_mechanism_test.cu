// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// sea_clutter.wake_film.mechanism.<check> (docs/explanation/simulation/physics/wake.md):
// curf.sea_clutter.ocean over a sea that also provides the wake fields
// (kEnvFilmElasticity, kEnvBubbleFraction, kEnvFoamCoverage). WakeSea wraps the TestSea and
// appends the wake columns (EnvField bit order: after the base columns), with values set per
// half-plane, so the expected values are closed forms or the table API at the patch's look.
//   requests       the wake bits are requested exactly when the sea provides them
//   zero_identity  a sea providing E = beta = f = 0 gives bitwise the carriers of the plain sea
//                  (knot and exact sampling)
//   patch_film     per-patch film and bubbles: each Bragg and specular carrier's power ratio to
//                  the clean run is the table API's sigma0(E, beta) / sigma0(0) at its look
//   foam_breakers  the flat, zero-resolved-variance fixture uses uniform ambient q;
//                  f = 1 fills every slot, and f = 0 and 0.5 give the binomial count
//                  at q_p = 1 - (1 - q)(1 - f); patch carriers scale by 1 - f
//   determinism    repeats are bitwise identical
//   graph_capture  evaluate with the wake fields captures with no host step
// One GPU (logical device 0), selected by the caller's CUDA_VISIBLE_DEVICES.

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "mechanism_support.hpp"
#include "wake_film_support.hpp"

namespace {

  using namespace sea_clutter_test::mechanism;
  using sea_clutter_test::CheckLog;
  namespace sc = curf::sea_clutter;
  namespace wake_film = sea_clutter_test::wake_film;

  constexpr std::uint32_t kWakeBits =
      curf::kEnvFilmElasticity | curf::kEnvBubbleFraction | curf::kEnvFoamCoverage;
  constexpr double kDeg = mref::kPi / 180.0;
  constexpr double kSlant = 50000.0;
  constexpr double kTheta = 30.0 * kDeg;
  constexpr double kUpwind = mref::kPi;

  // The wake values: `inside` where x >= 0 (film) / y >= 0 (bubbles, foam), `outside` elsewhere.
  struct WakeValues {
    float film_inside = 0.0f, film_outside = 0.0f;
    float bubbles_inside = 0.0f, bubbles_outside = 0.0f;
    float foam_inside = 0.0f, foam_outside = 0.0f;
  };

  __global__ void append_wake_kernel(const float* base,
                                     int base_columns,
                                     std::uint32_t wake_fields,
                                     WakeValues values,
                                     const float* points,
                                     const double* anchor,
                                     std::int64_t n,
                                     float* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int columns = base_columns;
    for (std::uint32_t bit = curf::kEnvFilmElasticity; bit <= curf::kEnvFoamCoverage; bit <<= 1)
      if (wake_fields & bit) ++columns;
    float* row = out + i * columns;
    for (int c = 0; c < base_columns; ++c) row[c] = base[i * base_columns + c];
    const double x = anchor[0] + points[3 * i];
    const double y = anchor[1] + points[3 * i + 1];
    int c = base_columns;
    if (wake_fields & curf::kEnvFilmElasticity)
      row[c++] = x >= 0.0 ? values.film_inside : values.film_outside;
    if (wake_fields & curf::kEnvBubbleFraction)
      row[c++] = y >= 0.0 ? values.bubbles_inside : values.bubbles_outside;
    if (wake_fields & curf::kEnvFoamCoverage)
      row[c++] = y >= 0.0 ? values.foam_inside : values.foam_outside;
  }

  // A TestSea plus the wake columns it is told to provide; records every field mask requested.
  class WakeSea final : public curf::IEnvironmentModel {
   public:
    WakeSea(TestSea& base, std::uint32_t wake_fields, const WakeValues& values)
        : base_(base), wake_fields_(wake_fields), values_(values) {}

    curf::ModelInfo info() const noexcept override {
      return {"test.sea_clutter.wake_sea",
              "IEnvironmentModel",
              1,
              0,
              0,
              curf::ReusePolicy::immutable_model};
    }
    curf::Status prepare(const curf::RunContext& run) noexcept override {
      return base_.prepare(run);
    }
    std::uint32_t fields() const noexcept override { return base_.fields() | wake_fields_; }
    curf::Status reserve_samples(const curf::EnvSampleCapacity& capacity,
                                 const curf::ExecCtx& ctx) noexcept override {
      requested_ |= capacity.fields;
      if (capacity.fields & ~fields())
        return curf::failure(curf::StatusCode::invalid_argument, "wake sea capacity");
      curf::EnvSampleCapacity inner = capacity;
      inner.fields &= ~kWakeBits;
      if (inner.fields == 0) inner.fields = curf::kEnvElevation;
      const curf::Status status = base_.reserve_samples(inner, ctx);
      if (!curf::is_ok(status)) return status;
      const std::size_t floats =
          static_cast<std::size_t>(std::max<std::int64_t>(capacity.max_points, 1)) * 16;
      if (floats > scratch_floats_) {
        if (scratch_ != nullptr) cudaFree(scratch_);
        scratch_ = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&scratch_), floats * sizeof(float)) != cudaSuccess)
          return curf::failure(curf::StatusCode::cuda_error, "wake sea scratch");
        scratch_floats_ = floats;
      }
      return curf::success();
    }
    curf::Status sample(std::uint32_t fields,
                        curf::Epoch epoch,
                        const curf::TensorView& points,
                        const curf::TensorView& anchor,
                        const curf::TensorView& times,
                        const curf::TensorView& time_index,
                        const curf::EnvSampleOptions& options,
                        curf::TensorView out,
                        const curf::ExecCtx& ctx) const noexcept override {
      requested_ |= fields;
      ++calls_;
      const std::uint32_t base_fields = fields & ~kWakeBits;
      const std::uint32_t wake_fields = fields & kWakeBits;
      const std::int64_t n = points.shape[0];
      if (wake_fields == 0)
        return base_.sample(fields, epoch, points, anchor, times, time_index, options, out, ctx);
      const int base_columns = field_columns(base_fields);
      if (n == 0) return curf::success();
      if (base_fields != 0) {
        const curf::Status status =
            base_.sample(base_fields,
                         epoch,
                         points,
                         anchor,
                         times,
                         time_index,
                         options,
                         view(scratch_, curf::DType::f32, curf::Device::cuda, {n, base_columns}),
                         ctx);
        if (!curf::is_ok(status)) return status;
      }
      append_wake_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, ctx.stream>>>(
          scratch_,
          base_columns,
          wake_fields,
          values_,
          static_cast<const float*>(points.data),
          static_cast<const double*>(anchor.data),
          n,
          static_cast<float*>(out.data));
      return cudaGetLastError() == cudaSuccess
                 ? curf::success()
                 : curf::failure(curf::StatusCode::cuda_error, "wake sea kernel");
    }
    curf::Status grid(curf::EnvField,
                      const curf::GridSpec&,
                      curf::Epoch,
                      double,
                      curf::TensorView,
                      const curf::ExecCtx&) const noexcept override {
      return curf::failure(curf::StatusCode::not_supported, "wake sea has no grid");
    }
    curf::Status spectral_moments(const curf::SpectralBand& band,
                                  curf::TensorView out,
                                  const curf::ExecCtx& ctx) const noexcept override {
      return base_.spectral_moments(band, out, ctx);
    }
    ~WakeSea() override {
      if (scratch_ != nullptr) cudaFree(scratch_);
    }
    std::uint32_t requested() const { return requested_; }

   private:
    TestSea& base_;
    std::uint32_t wake_fields_;
    WakeValues values_;
    float* scratch_ = nullptr;
    std::size_t scratch_floats_ = 0;
    mutable std::uint32_t requested_ = 0;
    mutable int calls_ = 0;
  };

  std::vector<Row> rows_at(const std::vector<double>& times,
                           const std::array<double, 3>& tx,
                           double carrier,
                           std::int64_t first_id = 1) {
    std::vector<Row> rows;
    for (std::size_t i = 0; i < times.size(); ++i)
      rows.push_back({times[i], tx, first_id + static_cast<std::int64_t>(i), carrier});
    return rows;
  }

  MechanismConfig config(double hz) {
    MechanismConfig c;
    c.seed = 41;
    c.frequency_hz = hz;
    return c;  // 128 m x 128 m at 2 m: 64 x 64 patches
  }

  std::vector<double> times(int count, double first = 0.5, double step = 0.01) {
    std::vector<double> t;
    for (int i = 0; i < count; ++i) t.push_back(first + step * i);
    return t;
  }

  // ---- requests ----
  int requests() {
    CheckLog log("sea_clutter.wake_film.mechanism.requests");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    const std::array<double, 3> tx = tx_for(kTheta, kUpwind, kSlant);
    for (const std::uint32_t provided :
         {0u,
          kWakeBits,
          static_cast<std::uint32_t>(curf::kEnvFoamCoverage),
          static_cast<std::uint32_t>(curf::kEnvFilmElasticity | curf::kEnvBubbleFraction)}) {
      WaveParams wave;
      wave.amplitude_m = 0.5;
      TestSea base(wave);
      WakeSea sea(base, provided, {});
      Run run;
      if (!run.start(log, runtime, sea, config(5.405e9), 4) ||
          !run.run(log, rows_at(times(4), tx, 5.405e9), 0, nullptr))
        continue;
      log.equal("wake bits requested = wake bits provided (" + std::to_string(provided) + ")",
                sea.requested() & kWakeBits,
                provided);
    }
    return log.finish();
  }

  // ---- zero_identity ----
  int zero_identity() {
    CheckLog log("sea_clutter.wake_film.mechanism.zero_identity");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    const std::array<double, 3> tx = tx_for(kTheta, kUpwind, kSlant);
    for (const bool exact : {false, true}) {
      MechanismConfig mc = config(9.65e9);
      if (exact) mc.sea_time_step_s = 0.0;
      WaveParams wave;
      wave.amplitude_m = 0.4;
      wave.choppiness = 1.0;
      std::vector<Carriers> plain(2), wake(2);
      {
        TestSea base(wave);
        Run run;
        if (!run.start(log, runtime, base, mc, 8)) return log.finish();
        for (int b = 0; b < 2; ++b)
          if (!run.run(log, rows_at(times(8, 0.5 + 0.08 * b), tx, 9.65e9, 1 + 8 * b), b, &plain[b]))
            return log.finish();
      }
      {
        TestSea base(wave);
        WakeSea sea(base, kWakeBits, {});
        Run run;
        if (!run.start(log, runtime, sea, mc, 8)) return log.finish();
        for (int b = 0; b < 2; ++b)
          if (!run.run(log, rows_at(times(8, 0.5 + 0.08 * b), tx, 9.65e9, 1 + 8 * b), b, &wake[b]))
            return log.finish();
      }
      bool identical = true;
      for (int b = 0; b < 2; ++b) {
        identical = identical && plain[b].raw_amplitude.size() == wake[b].raw_amplitude.size() &&
                    std::memcmp(plain[b].raw_amplitude.data(),
                                wake[b].raw_amplitude.data(),
                                plain[b].raw_amplitude.size() * sizeof(curf::c64)) == 0 &&
                    std::memcmp(plain[b].raw_position.data(),
                                wake[b].raw_position.data(),
                                plain[b].raw_position.size() * sizeof(double)) == 0 &&
                    std::memcmp(plain[b].velocity.data(),
                                wake[b].velocity.data(),
                                plain[b].velocity.size() * sizeof(float)) == 0;
      }
      log.is_true(std::string("E = beta = f = 0 gives the plain sea's carriers bitwise (") +
                      (exact ? "exact sampling" : "knot sampling") + ")",
                  identical);
    }
    return log.finish();
  }

  // The test's own tables for the mechanism's sea (the same inputs the mechanism builds from:
  // its frequency, the sea's U10, cut_k = pi / spacing, join_k = 2 pi, the sea's moments), with
  // explicit nodes {0, E_hi}: the adaptive axis holds E_hi exactly, so no interpolation enters.
  bool mechanism_tables(CheckLog& log,
                        const TestSea& sea,
                        double hz,
                        double spacing,
                        cudaStream_t stream,
                        wake_film::Build& out) {
    const double cut = mref::kPi / spacing;
    const std::array<double, 6> intermediate = sea.moments(cut, 2.0 * mref::kPi);
    const std::array<double, 6> resolved = sea.moments(0.0, cut);
    std::array<double, 12> host{};
    std::copy(intermediate.begin(), intermediate.end(), host.begin());
    std::copy(resolved.begin(), resolved.end(), host.begin() + 6);
    if (!wake_film::cuda_ok(log,
                            "allocate",
                            cudaMalloc(reinterpret_cast<void**>(&out.moments), sizeof(host))) ||
        !wake_film::cuda_ok(log,
                            "upload",
                            cudaMemcpyAsync(out.moments,
                                            host.data(),
                                            sizeof(host),
                                            cudaMemcpyHostToDevice,
                                            stream)))
      return false;
    const std::vector<double> nodes = {0.0, curf::sea_surface::film_modulus_cap_n_m()};
    sc::Sigma0Inputs inputs;
    inputs.frequency_hz = hz;
    inputs.wind_speed_mps = static_cast<float>(sea.wave().wind_mps);
    inputs.join_k_rad_m = 2.0 * mref::kPi;
    inputs.cut_k_rad_m = cut;
    inputs.intermediate_moments_device = out.moments;
    inputs.resolved_moments_device = out.moments + 6;
    inputs.elasticity_axis = sc::ElasticityAxis::explicit_nodes;
    inputs.elasticity_nodes_n_m = nodes.data();
    inputs.elasticity_node_count = 2;
    return log.status_ok("the test's tables", out.tables.create(inputs, stream)) &&
           wake_film::cuda_ok(log, "sync", cudaStreamSynchronize(stream));
  }

  // ---- patch_film ----
  int patch_film() {
    CheckLog log("sea_clutter.wake_film.mechanism.patch_film");
    const auto start = std::chrono::steady_clock::now();
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    const ref::SeaSpectrum spectrum(wake_film::sea_for_wind(10.0));
    const float e_hi = static_cast<float>(curf::sea_surface::film_modulus_cap_n_m());
    for (const double hz : {9.65e9, 5.405e9}) {
      MechanismConfig mc = config(hz);
      mc.speckle = false;
      mc.modulation = false;
      WaveParams calm;  // amplitude 0: flat patches, local look = nominal look
      calm.wind_mps = 10.0;
      const std::array<double, 3> tx = tx_for(kTheta, kUpwind, kSlant);
      Carriers clean, wake;
      {
        TestSea base(calm, kAllFields, &spectrum, 0.0);
        Run run;
        if (!run.start(log, runtime, base, mc, 1) ||
            !run.run(log, rows_at({0.5}, tx, hz), 0, &clean))
          return log.finish();
      }
      TestSea base(calm, kAllFields, &spectrum, 0.0);
      WakeValues values;
      values.film_inside = e_hi;     // x >= 0
      values.bubbles_inside = 0.1f;  // y >= 0
      WakeSea sea(base, curf::kEnvFilmElasticity | curf::kEnvBubbleFraction, values);
      Run run;
      if (!run.start(log, runtime, sea, mc, 1) || !run.run(log, rows_at({0.5}, tx, hz), 0, &wake))
        return log.finish();
      wake_film::Build tables;
      if (!mechanism_tables(log, base, hz, mc.spacing_m, runtime.stream(), tables))
        return log.finish();
      const curf::sea_clutter::OceanLayout layout = run.layout();
      std::vector<wake_film::Probe> probes;
      for (std::int64_t p = 0; p < layout.patches; ++p) {
        const std::array<double, 2> xy = grid_point(mc, layout.nx, p);
        const double point[3] = {xy[0], xy[1], 0.0};
        const Look look = look_of(tx, point);
        const double phi = std::atan2(look.l[1], look.l[0]);  // the wind blows toward +x
        probes.push_back({static_cast<float>(look.theta),
                          static_cast<float>(phi),
                          {xy[0] >= 0.0 ? e_hi : 0.0f, xy[1] >= 0.0 ? 0.1f : 0.0f, 0.0f}});
      }
      std::vector<wake_film::ProbeOut> expected;
      if (!wake_film::run_probes(log, tables, probes, runtime.stream(), expected))
        return log.finish();
      double worst = 0.0;
      int compared = 0;
      for (std::int64_t p = 0; p < layout.patches; ++p) {
        for (int component = 0; component < 3; ++component) {
          for (int pol = 0; pol < 2; ++pol) {
            const double before = std::norm(clean.s(0, carrier_of(p, component), pol));
            const double after = std::norm(wake.s(0, carrier_of(p, component), pol));
            const double clean_sigma = expected[p].clean[pol][component];
            if (!(before > 0.0) || !(clean_sigma > 0.0)) continue;
            const double ratio = expected[p].sigma[pol][component] / clean_sigma;
            worst = std::max(worst, std::abs(after / before - ratio) / std::max(ratio, 1e-30));
            ++compared;
          }
        }
      }
      log.at_least("carriers compared, " + wake_film::band_name(hz), compared, 1);
      log.at_most(
          "per-patch power ratio = sigma0(E, beta) / sigma0(0) of the table API at the patch's "
          "look (relative), " +
              wake_film::band_name(hz),
          worst,
          1e-4);
    }
    log.note("wall time " +
             std::to_string(
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()) +
             " s");
    return log.finish();
  }

  // ---- foam_breakers ----
  int foam_breakers() {
    CheckLog log("sea_clutter.wake_film.mechanism.foam_breakers");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    const ref::SeaSpectrum spectrum(wake_film::sea_for_wind(10.0));
    const double hz = 5.405e9;
    const std::array<double, 3> tx = tx_for(kTheta, kUpwind, kSlant);
    for (const float f : {0.0f, 1.0f, 0.5f}) {
      MechanismConfig mc = config(hz);
      mc.speckle = false;
      mc.modulation = false;
      mc.pool = 64 * 64;
      WaveParams calm;
      calm.wind_mps = 10.0;
      // The count oracle assumes uniform ambient probability q. Remove resolved-band
      // spectral energy as well as the wave amplitude; otherwise nonzero declared
      // variance enables slope weighting while this flat fixture has zero local slope.
      // Keep the unresolved spectrum so q remains positive and foam combines with it.
      const double cut_k = curf::kPi / mc.spacing_m;
      TestSea base(calm, kAllFields, &spectrum, cut_k);
      log.is_true("uniform-placement fixture has zero resolved slope variance",
                  base.moments(0.0, cut_k)[0] == 0.0);
      WakeValues values;
      values.foam_inside = f;
      values.foam_outside = f;
      WakeSea sea(base, curf::kEnvFoamCoverage, values);
      Run run;
      if (!run.start(log, runtime, sea, mc, 1)) return log.finish();
      const curf::sea_clutter::OceanLayout layout = run.layout();
      // One row per breaker slot (1 s apart): independent draws.
      std::int64_t present = 0, trials = 0;
      const int slots = 8;
      for (int slot = 0; slot < slots; ++slot) {
        Carriers c;
        if (!run.run(log, rows_at({0.5 + slot}, tx, hz, 1 + slot), slot, &c)) return log.finish();
        for (std::int64_t entry = 0; entry < layout.pool; ++entry) {
          const std::int64_t carrier = 3 * layout.patches + entry;
          if (std::norm(c.s(0, carrier, 0)) + std::norm(c.s(0, carrier, 1)) > 0.0) ++present;
        }
        trials += layout.patches;
      }
      std::array<unsigned long long, 4> diagnostics{};
      run.diagnostics(log, diagnostics);
      log.equal("no breaker dropped by the pool, f " + std::to_string(f),
                static_cast<std::int64_t>(diagnostics[0]),
                0);
      if (f == 1.0f) {
        log.equal("f = 1: a breaker on every patch in every slot", present, trials);
      } else {
        wake_film::Build tables;
        if (!mechanism_tables(log, base, hz, mc.spacing_m, runtime.stream(), tables))
          return log.finish();
        std::vector<wake_film::ProbeOut> out;
        if (!wake_film::run_probes(
                log,
                tables,
                {{static_cast<float>(kTheta), static_cast<float>(kUpwind), {0.0f, 0.0f, 0.0f}}},
                runtime.stream(),
                out))
          return log.finish();
        const double q = out[0].clean_breaking_fraction;
        log.is_true("ambient coverage stays positive without resolved waves",
                    std::isfinite(q) && q > 0.0 && q < 1.0);
        const double q_p = 1.0 - (1.0 - q) * (1.0 - f);
        const double mean = q_p * trials;
        const double sigma = std::sqrt(trials * q_p * (1.0 - q_p));
        log.near_abs("f = " + std::to_string(f) +
                         ": breakers present against q_p N (4 binomial standard errors; q " +
                         std::to_string(q) + ")",
                     static_cast<double>(present),
                     mean,
                     4.0 * sigma);
      }
    }
    // Patch carriers scale by (1 - q_p) / (1 - q) = 1 - f.
    {
      MechanismConfig mc = config(hz);
      mc.speckle = false;
      mc.modulation = false;
      WaveParams calm;
      calm.wind_mps = 10.0;
      Carriers clean, foamy;
      TestSea base(calm, kAllFields, &spectrum, 0.0);
      {
        Run run;
        if (!run.start(log, runtime, base, mc, 1) ||
            !run.run(log, rows_at({0.5}, tx, hz), 0, &clean))
          return log.finish();
      }
      WakeValues values;
      values.foam_inside = 0.3f;
      values.foam_outside = 0.3f;
      WakeSea sea(base, curf::kEnvFoamCoverage, values);
      Run run;
      if (!run.start(log, runtime, sea, mc, 1) || !run.run(log, rows_at({0.5}, tx, hz), 0, &foamy))
        return log.finish();
      double worst = 0.0;
      for (std::int64_t p = 0; p < run.layout().patches; ++p)
        for (int component = 0; component < 3; ++component)
          for (int pol = 0; pol < 2; ++pol) {
            const double before = std::norm(clean.s(0, carrier_of(p, component), pol));
            if (before > 0.0)
              worst =
                  std::max(worst,
                           std::abs(std::norm(foamy.s(0, carrier_of(p, component), pol)) / before -
                                    (1.0 - 0.3f)));
          }
      log.at_most("Bragg and specular power x (1 - f) (closed form)", worst, 1e-5);
    }
    return log.finish();
  }

  // ---- determinism ----
  int determinism() {
    CheckLog log("sea_clutter.wake_film.mechanism.determinism");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    const std::array<double, 3> tx = tx_for(kTheta, kUpwind, kSlant);
    WakeValues values;
    values.film_inside = 0.02f;
    values.bubbles_inside = 0.05f;
    values.foam_inside = 0.2f;
    std::vector<Carriers> runs(2);
    for (int r = 0; r < 2; ++r) {
      WaveParams wave;
      wave.amplitude_m = 0.3;
      TestSea base(wave);
      WakeSea sea(base, kWakeBits, values);
      Run run;
      if (!run.start(log, runtime, sea, config(9.65e9), 8) ||
          !run.run(log, rows_at(times(8), tx, 9.65e9), 0, &runs[r]))
        return log.finish();
    }
    log.is_true("two runs give bitwise identical carriers",
                runs[0].raw_amplitude.size() == runs[1].raw_amplitude.size() &&
                    std::memcmp(runs[0].raw_amplitude.data(),
                                runs[1].raw_amplitude.data(),
                                runs[0].raw_amplitude.size() * sizeof(curf::c64)) == 0);
    return log.finish();
  }

  // ---- graph_capture ----
  int graph_capture() {
    CheckLog log("sea_clutter.wake_film.mechanism.graph_capture");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    const std::array<double, 3> tx = tx_for(kTheta, kUpwind, kSlant);
    WaveParams wave;
    wave.amplitude_m = 0.3;
    TestSea base(wave);
    WakeValues values;
    values.film_inside = 0.02f;
    values.bubbles_inside = 0.05f;
    values.foam_inside = 0.2f;
    WakeSea sea(base, kWakeBits, values);
    Run run;
    if (!run.start(log, runtime, sea, config(9.65e9), 8) ||
        !run.run(log, rows_at(times(8), tx, 9.65e9), 0, nullptr))
      return log.finish();
    Block block;
    if (!block.build(log,
                     rows_at(times(8, 0.58), tx, 9.65e9, 9),
                     1,
                     kBlockEpochNs,
                     runtime.stream()))
      return log.finish();
    curf::CollectionLookahead lookahead{block.pulse().header.epoch,
                                        block.pulse().header.epoch,
                                        nullptr,
                                        1};
    const curf::ExecCtx ctx = runtime.context();
    if (!log.status_ok("prepare_collection",
                       run.mechanism().scatter().prepare_collection(run.scene(), lookahead, ctx)) ||
        !cuda_ok(log, "sync", cudaStreamSynchronize(runtime.stream())))
      return log.finish();
    cudaGraph_t graph = nullptr;
    if (!cuda_ok(log,
                 "begin capture",
                 cudaStreamBeginCapture(runtime.stream(), cudaStreamCaptureModeGlobal)))
      return log.finish();
    const curf::Status captured =
        run.mechanism().scatter().evaluate(block.pulse(), run.scene(), run.sink(), ctx);
    const cudaError_t ended = cudaStreamEndCapture(runtime.stream(), &graph);
    log.status_ok("evaluate under capture with the wake fields", captured);
    log.is_true("end capture", ended == cudaSuccess, cudaGetErrorString(ended));
    if (graph != nullptr) {
      GraphCensus census;
      take_census(graph, census);
      log.equal("host nodes", census.host_nodes, 0);
      log.equal("allocation or free nodes", census.allocation_nodes, 0);
      log.equal("copies touching host memory", census.host_copies, 0);
      cudaGraphDestroy(graph);
    }
    cudaGetLastError();
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: curf_sea_clutter_wake_film_mechanism_test <check>\n";
    return 2;
  }
  const std::string check = argv[1];
  if (check == "requests") return requests();
  if (check == "zero_identity") return zero_identity();
  if (check == "patch_film") return patch_film();
  if (check == "foam_breakers") return foam_breakers();
  if (check == "determinism") return determinism();
  if (check == "graph_capture") return graph_capture();
  std::cerr << "unknown check " << check << '\n';
  return 2;
}
