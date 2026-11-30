// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// sea_clutter.ambient_slope.mechanism.<check> (docs/explanation/simulation/physics/wake.md):
// curf.sea_clutter.ocean over a sea that provides kEnvAmbientSlope.
// AmbientSea wraps the TestSea and builds its slope and its ambient slope separately, so
// each check states which slope the breakers must follow; the expected values are closed forms of
// the breaker placement p = min(1, q f / (sigma_w / sqrt(2 pi))), f = max(0, -a . w_hat), and
// binomial statistics.
//   requests        kEnvAmbientSlope is requested exactly when the sea provides it
//   identity        a sea whose ambient slope is its slope gives bitwise the carriers of the
//                   plain sea, with and without the (zero) wake fields, knot and exact sampling
//   ambient_places  a steep foreign slope with a zero ambient slope places no breaker; a flat
//                   sea with a steep ambient slope places one on every patch in every slot;
//                   without the field the steep slope places one everywhere (unchanged rule)
//   mean_fraction   a Gaussian ambient slope of the declared resolved variance plus a strong
//                   foreign slope of either sign: the breaker count is q N within 4 binomial
//                   standard errors
//   graph_capture   evaluate with the ambient slope captures with no host step
// One GPU (logical device 0), selected by the caller's CUDA_VISIBLE_DEVICES.

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "ambient_slope_mechanism_support.hpp"

namespace {

  using namespace sea_clutter_test::ambient_slope;
  using sea_clutter_test::CheckLog;

  constexpr double kDeg = mref::kPi / 180.0;
  constexpr double kSlant = 50000.0;
  constexpr double kTheta = 30.0 * kDeg;
  constexpr double kUpwind = mref::kPi;  // radar on the +x (downwind) side, looking toward -x
  constexpr double kDownwind = 0.0;      // radar on the -x side, looking toward +x
  constexpr double kC = 5.405e9;
  constexpr double kX = 9.65e9;
  constexpr int kSlots = 8;
  // In ambient_places and mean_fraction the steep slope is kSteep times the slope at which p
  // reaches 1 for the total resolved slope std (an upper bound of the along-wind std the
  // placement normalizes by), so p = 1 for any reading of the normalization.
  constexpr double kSteep = 8.0;
  constexpr double kBinomialSigmas = 4.0;  // mean_fraction
  constexpr int kIdentityBlocks = 4;       // identity: one block of 8 rows in each of 4 slots

  std::vector<Row> rows_at(const std::vector<double>& times,
                           const std::array<double, 3>& tx,
                           double carrier,
                           std::int64_t first_id = 1) {
    std::vector<Row> rows;
    for (std::size_t i = 0; i < times.size(); ++i)
      rows.push_back({times[i], tx, first_id + static_cast<std::int64_t>(i), carrier});
    return rows;
  }

  std::vector<double> times(int count, double first = 0.5, double step = 0.01) {
    std::vector<double> t;
    for (int i = 0; i < count; ++i) t.push_back(first + step * i);
    return t;
  }

  MechanismConfig config(double hz) {
    MechanismConfig c;
    c.seed = 41;
    c.frequency_hz = hz;
    return c;  // 128 m x 128 m at 2 m: 64 x 64 patches
  }

  // The placement config of ambient_places and mean_fraction: no speckle or modulation, every patch
  // fits in the pool, exact sampling (the slot start is sampled, not interpolated).
  MechanismConfig placement_config() {
    MechanismConfig c = config(kC);
    c.speckle = false;
    c.modulation = false;
    c.pool = 64 * 64;
    c.sea_time_step_s = 0.0;
    return c;
  }

  bool same_carriers(const Carriers& a, const Carriers& b) {
    return a.raw_amplitude.size() == b.raw_amplitude.size() &&
           a.raw_position.size() == b.raw_position.size() &&
           a.velocity.size() == b.velocity.size() &&
           std::memcmp(a.raw_amplitude.data(),
                       b.raw_amplitude.data(),
                       a.raw_amplitude.size() * sizeof(curf::c64)) == 0 &&
           std::memcmp(a.raw_position.data(),
                       b.raw_position.data(),
                       a.raw_position.size() * sizeof(double)) == 0 &&
           std::memcmp(a.velocity.data(), b.velocity.data(), a.velocity.size() * sizeof(float)) ==
               0;
  }

  // One breaker slot per block (1 s apart: independent draws); breakers present over the slots
  // and the pool's dropped count.
  struct SlotCount {
    std::int64_t present = 0, trials = 0;
    unsigned long long dropped = 0;
    bool ok = false;
  };

  SlotCount count_slots(CheckLog& log,
                        Runtime& runtime,
                        curf::IEnvironmentModel& sea,
                        const MechanismConfig& mc,
                        const std::array<double, 3>& tx) {
    SlotCount out;
    Run run;
    if (!run.start(log, runtime, sea, mc, 1)) return out;
    const sc::OceanLayout layout = run.layout();
    for (int slot = 0; slot < kSlots; ++slot) {
      Carriers c;
      if (!run.run(log, rows_at({0.5 + slot}, tx, mc.frequency_hz, 1 + slot), slot, &c)) return out;
      out.present += present_count(breakers(c, layout));
      out.trials += layout.patches;
    }
    std::array<unsigned long long, 4> diagnostics{};
    if (!run.diagnostics(log, diagnostics)) return out;
    out.dropped = diagnostics[0];
    out.ok = true;
    return out;
  }

  // The calm C-band sea of ambient_places and mean_fraction (as wake_film_mechanism_test.cu
  // foam_breakers): U10 10 m/s, the sea state's moments in every band, flat patches (slope 0 from
  // the TestSea itself).
  struct PlacementSea {
    ref::SeaSpectrum spectrum{sea_clutter_test::wake_film::sea_for_wind(10.0)};
    WaveParams calm;
    PlacementSea() { calm.wind_mps = 10.0; }
  };

  // q, the resolved along-wind and total slope std, and the steep slope of ambient_places and
  // mean_fraction.
  struct Statistics {
    double q = 0.0, sigma_w = 0.0, sigma_total = 0.0, steep = 0.0;
  };

  bool statistics(CheckLog& log,
                  Runtime& runtime,
                  const TestSea& sea,
                  const MechanismConfig& mc,
                  Statistics& s) {
    if (!breaking_fraction(log,
                           sea,
                           mc.frequency_hz,
                           mc.spacing_m,
                           kTheta,
                           kUpwind,
                           runtime.stream(),
                           s.q))
      return false;
    const std::array<double, 6> resolved = sea.moments(0.0, mref::kPi / mc.spacing_m);
    s.sigma_w = std::sqrt(resolved[0]);
    s.sigma_total = std::sqrt(resolved[0] + resolved[1]);
    s.steep = kSteep * s.sigma_total / (std::sqrt(2.0 * mref::kPi) * s.q);
    log.note("q " + std::to_string(s.q) + ", sigma_w " + std::to_string(s.sigma_w) +
             ", sigma_total " + std::to_string(s.sigma_total) + ", steep slope " +
             std::to_string(s.steep));
    return log.at_least(
        "premise: resolved along-wind slope variance above the uniform-placement floor 1e-12",
        resolved[0],
        1e-10);
  }

  // ---- requests ----
  int requests() {
    CheckLog log("sea_clutter.ambient_slope.mechanism.requests");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    const std::array<double, 3> tx = tx_for(kTheta, kUpwind, kSlant);
    for (const std::uint32_t provided : {0u, kAmbientSlope, kWakeBits, kWakeBits | kAmbientSlope}) {
      WaveParams wave;
      wave.amplitude_m = 0.5;
      TestSea base(wave);
      AmbientSettings settings;
      settings.provide = provided;
      settings.ambient_copy = true;
      AmbientSea sea(base, settings);
      Run run;
      if (!run.start(log, runtime, sea, config(kC), 4) ||
          !run.run(log, rows_at(times(4), tx, kC), 0, nullptr))
        continue;
      log.equal(
          "kEnvAmbientSlope and wake bits requested = provided (" + std::to_string(provided) + ")",
          sea.requested() & (kWakeBits | kAmbientSlope),
          provided);
    }
    return log.finish();
  }

  // ---- identity ----
  int identity() {
    CheckLog log("sea_clutter.ambient_slope.mechanism.identity");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    const std::array<double, 3> tx = tx_for(kTheta, kUpwind, kSlant);
    for (const bool exact : {false, true}) {
      MechanismConfig mc = config(kX);
      if (exact) mc.sea_time_step_s = 0.0;
      WaveParams wave;
      wave.amplitude_m = 0.4;
      wave.choppiness = 1.0;
      const std::string sampling = exact ? "exact sampling" : "knot sampling";
      std::vector<Carriers> plain(kIdentityBlocks);
      {
        TestSea base(wave);
        Run run;
        if (!run.start(log, runtime, base, mc, 8)) return log.finish();
        for (int b = 0; b < kIdentityBlocks; ++b)
          if (!run.run(log, rows_at(times(8, 0.5 + b), tx, kX, 1 + 8 * b), b, &plain[b]))
            return log.finish();
        std::int64_t present = 0;
        for (int b = 0; b < kIdentityBlocks; ++b)
          present += present_count(breakers(plain[b], run.layout()));
        log.at_least(
            "premise: the plain sea places breakers by its slope (four slots, " + sampling + ")",
            static_cast<double>(present),
            10.0);
      }
      for (const std::uint32_t wake : {0u, kWakeBits}) {
        TestSea base(wave);
        AmbientSettings settings;
        settings.provide = kAmbientSlope | wake;
        settings.ambient_copy = true;
        AmbientSea sea(base, settings);
        std::vector<Carriers> ambient(kIdentityBlocks);
        Run run;
        if (!run.start(log, runtime, sea, mc, 8)) return log.finish();
        bool same = true;
        for (int b = 0; b < kIdentityBlocks; ++b) {
          if (!run.run(log, rows_at(times(8, 0.5 + b), tx, kX, 1 + 8 * b), b, &ambient[b]))
            return log.finish();
          same = same && same_carriers(plain[b], ambient[b]);
        }
        log.is_true(std::string("ambient slope = slope") + (wake ? " with E = beta = f = 0" : "") +
                        " gives the plain sea's carriers bitwise (" + sampling + ")",
                    same);
      }
    }
    return log.finish();
  }

  // ---- ambient_places ----
  int ambient_places() {
    CheckLog log("sea_clutter.ambient_slope.mechanism.ambient_places");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    const MechanismConfig mc = placement_config();
    PlacementSea setup;
    Statistics st;
    {
      TestSea probe(setup.calm, kAllFields, &setup.spectrum, 0.0);
      if (!statistics(log, runtime, probe, mc, st)) return log.finish();
    }
    const float steep = static_cast<float>(st.steep);
    const std::array<double, 3> upwind = tx_for(kTheta, kUpwind, kSlant);
    struct Case {
      std::string name;
      AmbientSettings settings;
      bool everywhere;  // true: a breaker on every patch in every slot; false: none
    };
    std::vector<Case> cases;
    {
      AmbientSettings s;  // no ambient field: the steep slope places the breakers (unchanged rule)
      s.total_foreign = true;
      s.foreign[0] = -steep;
      cases.push_back({"control: no ambient field, steep foreign slope", s, true});
    }
    for (const std::uint32_t wake : {0u, kWakeBits}) {
      const std::string tag = wake ? ", zero wake fields" : "";
      AmbientSettings a;  // the total slope is steep, the ambient slope zero
      a.provide = kAmbientSlope | wake;
      a.total_foreign = true;
      a.foreign[0] = -steep;
      a.ambient_constant = true;
      cases.push_back({"steep foreign slope, zero ambient slope" + tag, a, false});
      AmbientSettings b;  // the total slope is the flat TestSea's, the ambient slope steep
      b.provide = kAmbientSlope | wake;
      b.ambient_constant = true;
      b.constant[0] = -steep;
      cases.push_back({"flat sea, steep ambient slope" + tag, b, true});
    }
    for (const Case& c : cases) {
      TestSea base(setup.calm, kAllFields, &setup.spectrum, 0.0);
      AmbientSea sea(base, c.settings);
      const SlotCount n = count_slots(log, runtime, sea, mc, upwind);
      if (!log.is_true(c.name + ": ran", n.ok)) continue;
      log.equal(c.name + ": no breaker dropped by the pool",
                static_cast<std::int64_t>(n.dropped),
                0);
      log.equal(c.name + (c.everywhere ? ": a breaker on every patch in every slot"
                                       : ": no breaker in any slot"),
                n.present,
                c.everywhere ? n.trials : 0);
    }
    return log.finish();
  }

  // ---- mean_fraction ----
  int mean_fraction() {
    CheckLog log("sea_clutter.ambient_slope.mechanism.mean_fraction");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    const MechanismConfig mc = placement_config();
    PlacementSea setup;
    Statistics st;
    {
      TestSea probe(setup.calm, kAllFields, &setup.spectrum, 0.0);
      if (!statistics(log, runtime, probe, mc, st)) return log.finish();
    }
    // The ambient slope: a deterministic Gaussian quantile field of the declared resolved
    // variances, (sigma_w z1, sigma_c z2), z = Phi^-1((pi(p) + 1/2) / N) over two permutations
    // pi of the patches; the wind blows toward +x, so f = max(0, -sigma_w z1).
    const int nx = 64, ny = 64, patches = nx * ny;
    const std::array<double, 6> resolved = setup.spectrum.moments(0.0, mref::kPi / mc.spacing_m);
    const double sigma_c = std::sqrt(resolved[1]);
    PatchTable table;
    table.first_x = mc.origin_m[0] + 0.5 * mc.spacing_m;
    table.first_y = mc.origin_m[1] + 0.5 * mc.spacing_m;
    table.spacing = mc.spacing_m;
    table.nx = nx;
    table.ny = ny;
    table.values.resize(2 * static_cast<std::size_t>(patches));
    double expected_per_slot = 0.0, variance_per_slot = 0.0;
    for (int p = 0; p < patches; ++p) {
      const int a = static_cast<int>((1597LL * p + 11) % patches);
      const int b = static_cast<int>((2731LL * p + 7) % patches);
      const float gx = static_cast<float>(st.sigma_w * inverse_normal((a + 0.5) / patches));
      const float gy = static_cast<float>(sigma_c * inverse_normal((b + 0.5) / patches));
      table.values[2 * static_cast<std::size_t>(p)] = gx;
      table.values[2 * static_cast<std::size_t>(p) + 1] = gy;
      const double prob = std::min(
          1.0,
          st.q * std::sqrt(2.0 * mref::kPi) * std::max(0.0, -static_cast<double>(gx)) / st.sigma_w);
      expected_per_slot += prob;
      variance_per_slot += prob * (1.0 - prob);
    }
    const double trials = static_cast<double>(kSlots) * patches;
    const double mean = st.q * trials;
    const double se = std::sqrt(trials * st.q * (1.0 - st.q));
    const double conditional = kSlots * expected_per_slot;
    log.note("expected count given the field " + std::to_string(conditional) + " (conditional SE " +
             std::to_string(std::sqrt(kSlots * variance_per_slot)) + "), q N " +
             std::to_string(mean) + ", binomial SE " + std::to_string(se));
    log.at_most(
        "premise: |E[count | field] - q N| / binomial SE (quantile quadrature and the p <= 1 clip)",
        std::abs(conditional - mean) / se,
        0.25);
    struct Variant {
      std::string name;
      float foreign;
      double look;
    };
    const float steep = static_cast<float>(st.steep);
    for (const Variant& v :
         {Variant{"foreign slope 0", 0.0F, kUpwind},
          Variant{"foreign slope -" + std::to_string(st.steep) + " (toward the radar, upwind look)",
                  -steep,
                  kUpwind},
          Variant{
              "foreign slope +" + std::to_string(st.steep) + " (toward the radar, downwind look)",
              steep,
              kDownwind}}) {
      AmbientSettings s;
      s.provide = kAmbientSlope;
      s.total_table = true;
      s.total_foreign = v.foreign != 0.0F;
      s.foreign[0] = v.foreign;
      s.ambient_table = true;
      TestSea base(setup.calm, kAllFields, &setup.spectrum, 0.0);
      AmbientSea sea(base, s, table);
      if (!sea.upload(log, runtime.stream())) return log.finish();
      const SlotCount n = count_slots(log, runtime, sea, mc, tx_for(kTheta, v.look, kSlant));
      if (!log.is_true("mean fraction, " + v.name + ": ran", n.ok)) continue;
      log.equal("mean fraction, " + v.name + ": no breaker dropped by the pool",
                static_cast<std::int64_t>(n.dropped),
                0);
      log.equal("mean fraction, " + v.name + ": trials",
                n.trials,
                static_cast<std::int64_t>(trials));
      log.near_abs("mean fraction, " + v.name +
                       ": breakers present against q N (4 binomial standard errors)",
                   static_cast<double>(n.present),
                   mean,
                   kBinomialSigmas * se);
    }
    return log.finish();
  }

  // ---- graph_capture ----
  int graph_capture() {
    CheckLog log("sea_clutter.ambient_slope.mechanism.graph_capture");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    const std::array<double, 3> tx = tx_for(kTheta, kUpwind, kSlant);
    WaveParams wave;
    wave.amplitude_m = 0.3;
    TestSea base(wave);
    AmbientSettings settings;
    settings.provide = kWakeBits | kAmbientSlope;
    settings.film = 0.02f;
    settings.bubbles = 0.05f;
    settings.foam = 0.2f;
    settings.ambient_copy = true;
    settings.ambient_constant = true;
    settings.constant[0] = -0.01f;
    AmbientSea sea(base, settings);
    Run run;
    if (!run.start(log, runtime, sea, config(kX), 8) ||
        !run.run(log, rows_at(times(8), tx, kX), 0, nullptr))
      return log.finish();
    Block block;
    if (!block.build(log, rows_at(times(8, 0.58), tx, kX, 9), 1, kBlockEpochNs, runtime.stream()))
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
    log.status_ok("evaluate under capture with the ambient slope and the wake fields", captured);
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
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"requests", requests},
      {"identity", identity},
      {"ambient_places", ambient_places},
      {"mean_fraction", mean_fraction},
      {"graph_capture", graph_capture},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::cerr << "usage: curf_sea_clutter_ambient_slope_mechanism_test <check>\n";
    return 2;
  }
  // Report-only: the wall time against the check's budget.
  const auto start = std::chrono::steady_clock::now();
  const int code = found->second();
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  const char* budget = std::getenv("CURF_AMBIENT_SLOPE_BUDGET_S");
  std::cout << check << ": runtime " << seconds << " s (budget "
            << (budget != nullptr ? budget : "?") << " s)\n";
  return code;
}
