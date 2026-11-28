// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief GPU checks of the layout, determinism, graph capture and error paths of
 * curf.sea_clutter.ocean.
 *
 * - layout: capacity, header, carrier order, pool >= the 1e-9 binomial tail, the block anchor as
 *   the sub-batch anchor.
 * - determinism: bitwise across block splits and repeat instances.
 * - graph_capture: evaluate under global capture: no host node, allocation or copy.
 * - error_paths: invalid inputs refused; max_block_rows and no workspace; look-back rows
 *   refused.
 */

#include "mechanism_checks.hpp"

namespace mechanism_checks {

  // ---- layout ----
  int layout() {
    CheckLog log("layout");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    const ref::SeaSpectrum spectrum(mref::kSeaState4);
    MechanismConfig mc;
    mc.origin_m[0] = -32.0;
    mc.origin_m[1] = -16.0;
    mc.extent_m[0] = 64.0;
    mc.extent_m[1] = 32.0;
    mc.spacing_m = 2.0;
    mc.frequency_hz = 9.65e9;
    WaveParams calm;
    calm.wind_mps = 9.0;
    TestSea sea(calm, kAllFields, &spectrum, mref::kPi / mc.spacing_m);
    Run run;
    if (!run.start(log, runtime, sea, mc, 4)) return log.finish();
    const curf::MechanismCapacity& cap = run.capacity();
    const auto lay = run.layout();
    log.equal("sub-batches", cap.sub_batches, 1);
    log.equal("amp_forms (diagonal only)",
              cap.amp_forms,
              1u << static_cast<std::uint32_t>(curf::AmpForm::diagonal));
    log.equal("nx", lay.nx, 32);
    log.equal("ny", lay.ny, 16);
    log.equal("patches", lay.patches, 512);
    log.equal("carriers = 3 patches + pool", cap.carriers, 3 * 512 + lay.pool);
    log.equal("layout carriers", lay.carriers, cap.carriers);
    const double k_cut = mref::kPi / mc.spacing_m;
    const ref::Sigma0Model model(mc.frequency_hz,
                                 9.0,
                                 mref::kJoinK,
                                 spectrum.moments(k_cut, mref::kJoinK),
                                 ref::breaking_scale(mc.frequency_hz,
                                                     9.0,
                                                     mref::kJoinK,
                                                     spectrum.moments(k_cut, mref::kJoinK)));
    const double q = model.breaking().fraction;
    log.at_least("pool >= the 1e-9 binomial tail at q (rel 1e-3)",
                 lay.pool,
                 static_cast<double>(mref::binomial_capacity(512, q * (1.0 - 1e-3))));
    log.at_most("pool <= patches", lay.pool, 512);
    const std::array<double, 3> tx = tx_for(kTheta, kCrosswind, kSlant);
    Carriers c;
    if (!run.run(log, rows_at({0.5, 0.501}, tx, mc.frequency_hz), 0, &c)) return log.finish();
    log.near_rel("band limit of the sea sampling = pi / spacing", sea.last_k_max(), k_cut, 1e-12);
    const curf::CarrierBatchHeader& h = run.sink().submitted;
    log.equal("submits", run.sink().submits, 1);
    log.equal("cancels", run.sink().cancels, 0);
    log.is_true("header per_tx, FreqDep none, diagonal",
                h.layout == curf::CarrierLayout::per_tx && h.freq_dep == curf::FreqDep::none &&
                    h.amp_form == curf::AmpForm::diagonal);
    log.is_true(
        "header n_ch = n_pol = n_terms = 1, sub_batch 0, end_of_block",
        h.n_ch == 1 && h.n_pol == 1 && h.n_terms == 1 && h.sub_batch == 0 && h.end_of_block == 1);
    log.equal("header n_tx", h.n_tx, 2);
    log.equal("header n_carriers", h.n_carriers, cap.carriers);
    log.is_true("header has velocity", (h.presence & curf::kHasVelocity) != 0);
    const double k_r = radar_k(mc.frequency_hz);
    double position_error = 0.0, height_error = 0.0, specular_speed = 0.0, bragg_error = 0.0;
    for (std::int64_t p = 0; p < 512; ++p) {
      const auto g = grid_point(mc, 32, p);
      const double* s = c.p(0, carrier_of(p, 2));
      position_error = std::max(position_error, std::hypot(s[0] - g[0], s[1] - g[1]));
      height_error = std::max(height_error, std::abs(s[2]));
      const float* vs = c.v(0, carrier_of(p, 2));
      specular_speed = std::max(
          specular_speed,
          std::sqrt(double(vs[0]) * vs[0] + double(vs[1]) * vs[1] + double(vs[2]) * vs[2]));
      for (int j = 0; j < 2; ++j) {
        const Look look = look_of(tx, c.p(0, carrier_of(p, j)));
        const float* v = c.v(0, carrier_of(p, j));
        const double toward = -(look.l[0] * v[0] + look.l[1] * v[1] + look.l[2] * v[2]);
        const double expected = (j == 0 ? 1.0 : -1.0) *
                                mref::bragg_phase_speed(2.0 * k_r * std::sin(look.theta)) *
                                std::sin(look.theta);
        bragg_error =
            std::max(bragg_error, std::abs(toward - expected) / (1e-4 * std::abs(expected) + 1e-6));
      }
    }
    log.at_most("specular horizontal position - grid center (m)", position_error, 1e-4);
    log.at_most("specular height on a calm sea (m)", height_error, 1e-4);
    log.at_most("specular speed on a calm sea (m/s)", specular_speed, 1e-6);
    log.at_most("Bragg LOS velocity = +-c_B sin(theta) (error / tolerance)", bragg_error, 1.0);
    const double u_b = mref::breaker_speed(short_waves(9.0), k_r);
    std::int64_t active = 0, padded = 0, stray = 0;
    for (std::int64_t k = 3 * 512; k < cap.carriers; ++k) {
      if (is_zero(c.s(0, k, 0), c.s(0, k, 1))) {
        ++padded;
        continue;
      }
      ++active;
      const double* b = c.p(0, k);
      const double ix = std::floor((b[0] - mc.origin_m[0]) / mc.spacing_m),
                   iy = std::floor((b[1] - mc.origin_m[1]) / mc.spacing_m);
      const double dx = b[0] - (mc.origin_m[0] + (ix + 0.5) * mc.spacing_m),
                   dy = b[1] - (mc.origin_m[1] + (iy + 0.5) * mc.spacing_m);
      if (std::hypot(dx, dy) > u_b * mref::kBreakerSlot_s + 1e-3) ++stray;
    }
    log.note("breakers in row 0: " + std::to_string(active) + ", padded " + std::to_string(padded));
    log.equal("breakers farther than u_b T_b from their patch", stray, 0);

    // At a block anchor 2.7 km from the region the sub-batch anchor is the block
    // anchor, bitwise, and the absolute positions still sit on the grid.
    const std::array<double, 3> far_anchor = {1500.25, -2200.5, 35.0};
    Block far_block;
    Carriers far;
    if (far_block.build(log,
                        rows_at({0.502}, tx, mc.frequency_hz, 3),
                        1,
                        kBlockEpochNs,
                        runtime.stream(),
                        far_anchor) &&
        log.status_ok("evaluate at a far block anchor", run.evaluate(log, far_block)) &&
        download(log, run.sink(), 1, cap.carriers, runtime.stream(), far)) {
      std::array<double, 3> written{};
      if (cuda_ok(log,
                  "download the sub-batch anchor",
                  cudaMemcpy(written.data(),
                             run.sink().anchor(),
                             sizeof(written),
                             cudaMemcpyDeviceToHost))) {
        int differing = 0;
        for (int a = 0; a < 3; ++a) {
          const double expected = far_anchor[a];
          differing += std::memcmp(&written[a], &expected, sizeof(expected)) != 0;
        }
        log.equal("sub-batch anchor = block anchor (bitwise)", differing, 0);
      }
      double far_error = 0.0;
      for (std::int64_t p = 0; p < 512; ++p) {
        const auto g = grid_point(mc, 32, p);
        const double* s = far.p(0, carrier_of(p, 2));
        far_error = std::max({far_error, std::hypot(s[0] - g[0], s[1] - g[1]), std::abs(s[2])});
      }
      log.at_most("far block anchor: specular position - grid center (m)", far_error, 1e-4);
    }
    return log.finish();
  }

  namespace {

    // ---- The modal sea at choppiness 1: determinism and graph_capture ----
    MechanismConfig small_config() {
      MechanismConfig mc = wide_config(64.0);
      mc.seed = 77;
      return mc;
    }

    bool run_split(CheckLog& log,
                   Runtime& runtime,
                   const std::vector<int>& split,
                   std::vector<Carriers>& out,
                   std::array<unsigned long long, 4>& diagnostics) {
      const auto sea = modal_sea(log, runtime, 5, 1.0);
      if (!sea) return false;
      Run run;
      if (!run.start(log, runtime, *sea, small_config(), 64)) return false;
      const std::array<double, 3> tx = tx_for(kTheta, kUpwind, kSlant);
      int next = 0;
      for (std::size_t b = 0; b < split.size(); ++b) {
        std::vector<double> times;
        for (int n = 0; n < split[b]; ++n) times.push_back(0.7 + 0.01 * (next + n));
        Carriers c;
        if (!run.run(log, rows_at(times, tx, 5.405e9, 1 + next), static_cast<std::int64_t>(b), &c))
          return false;
        out.push_back(std::move(c));
        next += split[b];
      }
      return run.diagnostics(log, diagnostics);
    }

    // Row r of a split, as raw bytes of positions, velocity and amplitude.
    std::vector<unsigned char> row_bytes(const std::vector<Carriers>& blocks, int row) {
      for (const Carriers& c : blocks) {
        if (row < c.rows) {
          std::vector<unsigned char> bytes;
          const std::size_t n = static_cast<std::size_t>(c.count);
          const auto append = [&](const void* p, std::size_t size) {
            const unsigned char* b = static_cast<const unsigned char*>(p);
            bytes.insert(bytes.end(), b, b + size);
          };
          append(&c.raw_position[3 * row * n], 3 * n * sizeof(double));
          append(&c.velocity[3 * row * n], 3 * n * sizeof(float));
          append(&c.raw_amplitude[2 * row * n], 2 * n * sizeof(curf::c64));
          return bytes;
        }
        row -= static_cast<int>(c.rows);
      }
      return {};
    }

  }  // namespace

  int determinism() {
    CheckLog log("determinism");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    std::vector<Carriers> base;
    std::array<unsigned long long, 4> base_d{};
    if (!run_split(log, runtime, {64}, base, base_d)) return log.finish();
    std::vector<int> ones(64, 1);
    const std::vector<std::vector<int>> splits = {{16, 16, 16, 16}, ones, {7, 57}, {64}};
    const char* names[] = {"4 x 16", "64 x 1", "7 + 57", "repeat instance"};
    for (std::size_t s = 0; s < splits.size(); ++s) {
      std::vector<Carriers> other;
      std::array<unsigned long long, 4> d{};
      if (!run_split(log, runtime, splits[s], other, d)) return log.finish();
      int differing = 0;
      for (int row = 0; row < 64; ++row) differing += row_bytes(base, row) != row_bytes(other, row);
      log.equal(std::string(names[s]) + ": rows differing bitwise from one block of 64",
                differing,
                0);
      log.is_true(std::string(names[s]) + ": diagnostics equal", d == base_d);
    }
    return log.finish();
  }

  int graph_capture() {
    CheckLog log("graph_capture");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    std::vector<Carriers> direct;
    std::array<unsigned long long, 4> unused{};
    if (!run_split(log, runtime, {16, 16, 16}, direct, unused)) return log.finish();
    const auto sea = modal_sea(log, runtime, 5, 1.0);
    if (!sea) return log.finish();
    Run run;
    if (!run.start(log, runtime, *sea, small_config(), 64)) return log.finish();
    log.near_rel("band limit of the sea sampling = pi / spacing",
                 sea->last_k_max(),
                 mref::kPi / 2.0,
                 1e-12);
    const std::array<double, 3> tx = tx_for(kTheta, kUpwind, kSlant);
    const auto times = [](int first) {
      std::vector<double> t;
      for (int n = 0; n < 16; ++n) t.push_back(0.7 + 0.01 * (first + n));
      return t;
    };
    if (!run.run(log, rows_at(times(0), tx, 5.405e9, 1), 0, nullptr)) return log.finish();
    log.near_rel("band limit of the sea sampling = pi / spacing",
                 sea->last_k_max(),
                 mref::kPi / 2.0,
                 1e-12);
    const std::int64_t before = runtime.counter().allocations() + runtime.counter().deallocations();
    if (!run.run(log, rows_at(times(16), tx, 5.405e9, 17), 1, nullptr)) return log.finish();
    log.equal("allocations and frees in a direct evaluate after prepare",
              runtime.counter().allocations() + runtime.counter().deallocations() - before,
              0);
    Block block;
    if (!block.build(log, rows_at(times(32), tx, 5.405e9, 33), 2, kBlockEpochNs, runtime.stream()))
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
    const std::int64_t at_capture =
        runtime.counter().allocations() + runtime.counter().deallocations();
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (!cuda_ok(log,
                 "begin capture (global)",
                 cudaStreamBeginCapture(runtime.stream(), cudaStreamCaptureModeGlobal)))
      return log.finish();
    const curf::Status captured =
        run.mechanism().scatter().evaluate(block.pulse(), run.scene(), run.sink(), ctx);
    const cudaError_t ended = cudaStreamEndCapture(runtime.stream(), &graph);
    log.status_ok("evaluate under global capture", captured);
    log.is_true("end capture", ended == cudaSuccess, cudaGetErrorString(ended));
    log.equal("allocations and frees during capture",
              runtime.counter().allocations() + runtime.counter().deallocations() - at_capture,
              0);
    if (ended != cudaSuccess || !curf::is_ok(captured) || graph == nullptr) {
      cudaGetLastError();
      return log.finish();
    }
    GraphCensus census;
    take_census(graph, census);
    log.is_true("every node inspected", census.inspected);
    log.at_least("kernel nodes", static_cast<double>(census.kernels), 1.0);
    log.equal("host nodes", census.host_nodes, 0);
    log.equal("allocation or free nodes", census.allocation_nodes, 0);
    log.equal("copies touching host memory", census.host_copies, 0);
    Carriers replay;
    if (cuda_ok(log, "instantiate", cudaGraphInstantiate(&exec, graph, 0)) &&
        cuda_ok(log, "launch", cudaGraphLaunch(exec, runtime.stream())) &&
        cuda_ok(log, "sync", cudaStreamSynchronize(runtime.stream())) &&
        download(log, run.sink(), 16, run.capacity().carriers, runtime.stream(), replay)) {
      const std::vector<Carriers> replayed{replay};
      int differing = 0;
      for (int row = 0; row < 16; ++row)
        differing += row_bytes(replayed, row) != row_bytes(direct, 32 + row);
      log.equal("graph replay of block 3 differs bitwise from the direct run", differing, 0);
    }
    if (exec != nullptr) cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    return log.finish();
  }

  // ---- error_paths ----
  int error_paths() {
    CheckLog log("error_paths");
    Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    const auto refused_at_create = [&](const std::string& what, const MechanismConfig& mc) {
      Mechanism m;
      const curf::Status s = m.create(mc);
      log.is_true(what + ": refused at parse or create",
                  !curf::is_ok(s),
                  s.message ? s.message : "");
    };
    MechanismConfig base = calm_config(5.405e9);
    for (const double f : {13.5e9, 1.27e9, 3.9e9, 12.0e9}) {
      MechanismConfig mc = base;
      mc.frequency_hz = f;
      refused_at_create("frequency " + std::to_string(f), mc);
    }
    {
      MechanismConfig mc = base;
      mc.extent_m[0] = 0.0;
      refused_at_create("extent 0", mc);
      mc = base;
      mc.spacing_m = -1.0;
      refused_at_create("spacing -1", mc);
    }
    // Spacing below 0.5 m puts the cut above the 2 pi join: refused at create, bind or prepare.
    CalmCase calm;
    {
      MechanismConfig mc = base;
      mc.spacing_m = 0.4;
      mc.extent_m[0] = mc.extent_m[1] = 4.0;
      TestSea sea(calm.wave, kAllFields, &calm.spectrum, mref::kPi / 0.4);
      Mechanism m;
      curf::MechanismCapacity cap{};
      curf::SceneSnapshot scene = make_scene();
      const bool refused = !curf::is_ok(m.create(mc)) || !curf::is_ok(m.bind(&sea)) ||
                           !curf::is_ok(m.scatter().capacity(cap)) ||
                           !curf::is_ok(m.scatter().prepare(runtime.run_context(&scene)));
      log.is_true("spacing 0.4 m (k_cut > 2 pi): refused", refused);
    }
    // A sea without one of the required fields.
    const std::uint32_t required[] = {curf::kEnvVelocityDivergence,
                                      curf::kEnvJacobian,
                                      curf::kEnvDisplacement,
                                      curf::kEnvWindVelocity,
                                      curf::kEnvOrbitalVelocity,
                                      curf::kEnvSlope,
                                      curf::kEnvElevation};
    for (const std::uint32_t missing : required) {
      TestSea sea(calm.wave, kAllFields & ~missing, &calm.spectrum, mref::kPi / base.spacing_m);
      Mechanism m;
      curf::MechanismCapacity cap{};
      curf::SceneSnapshot scene = make_scene();
      const bool created = curf::is_ok(m.create(base));
      const bool refused = !created || !curf::is_ok(m.bind(&sea)) ||
                           !curf::is_ok(m.scatter().capacity(cap)) ||
                           !curf::is_ok(m.scatter().prepare(runtime.run_context(&scene)));
      log.is_true(
          "sea without field bit " + std::to_string(missing) + ": refused at bind or prepare",
          created && refused);
    }
    {
      Mechanism m, other;
      if (log.status_ok("create", m.create(base)) &&
          log.status_ok("create another", other.create(base))) {
        curf::MechanismCapacity cap{};
        log.is_true("capacity before bind refused", !curf::is_ok(m.scatter().capacity(cap)));
        log.is_true("a mechanism bound as the sea refused", !curf::is_ok(m.bind(other.model())));
        log.is_true("null sea refused", !curf::is_ok(other.bind(nullptr)));
      }
    }
    {
      TestSea sea(calm.wave, kAllFields, &calm.spectrum, mref::kPi / base.spacing_m);
      Run run;
      if (!run.start(log, runtime, sea, base, 4)) return log.finish();
      const std::array<double, 3> tx = tx_for(kTheta, kUpwind, kSlant);
      Block block;
      if (block.build(log,
                      rows_at({0.5}, tx, base.frequency_hz * 1.02),
                      0,
                      kBlockEpochNs,
                      runtime.stream()))
        log.status_code("radar carrier 2% off frequency_hz",
                        run.evaluate(log, block),
                        curf::StatusCode::invalid_argument);
      Block close;
      if (close.build(log,
                      rows_at({0.6}, tx, base.frequency_hz * 1.005, 2),
                      1,
                      kBlockEpochNs,
                      runtime.stream()))
        log.status_ok("radar carrier 0.5% off frequency_hz", run.evaluate(log, close));
    }
    // max_block_rows in [1, 2^20]; the mechanism declares no workspace, and a block of more
    // TX rows than max_block_rows is refused with work_limit naming the key (default 16).
    for (const std::int64_t rows :
         {std::int64_t{0}, std::int64_t{-1}, (std::int64_t{1} << 20) + 1}) {
      MechanismConfig mc = base;
      mc.max_block_rows = rows;
      refused_at_create("max_block_rows " + std::to_string(rows), mc);
    }
    {
      Mechanism m;
      if (log.status_ok("create without max_block_rows", m.create(base))) {
        const curf::WorkspaceRequirements w = m.scatter().workspace_requirements(64);
        log.is_true("no workspace declared",
                    w.minimum_bytes == 0 && w.preferred_bytes == 0 && w.persistent_bytes == 0);
      }
    }
    const auto many_rows = [&](int count, double first_s, std::int64_t first_id) {
      std::vector<double> times;
      for (int n = 0; n < count; ++n) times.push_back(first_s + 0.001 * n);
      return rows_at(times, tx_for(kTheta, kUpwind, kSlant), base.frequency_hz, first_id);
    };
    const auto refused_rows = [&](const std::string& what, const curf::Status& status) {
      log.status_code(what, status, curf::StatusCode::work_limit);
      const std::string message = status.message ? status.message : "";
      log.is_true(what + ": message names max_block_rows",
                  message.find("max_block_rows") != std::string::npos,
                  message);
    };
    {
      TestSea sea(calm.wave, kAllFields, &calm.spectrum, mref::kPi / base.spacing_m);
      Run run;
      MechanismConfig mc = base;
      mc.max_block_rows = 3;
      if (!run.start(log, runtime, sea, mc, 4)) return log.finish();
      Block over, at;
      if (over.build(log, many_rows(4, 0.5, 1), 0, kBlockEpochNs, runtime.stream()))
        refused_rows("4 rows above max_block_rows 3", run.evaluate(log, over));
      if (at.build(log, many_rows(3, 0.6, 5), 1, kBlockEpochNs, runtime.stream()))
        log.status_ok("3 rows at max_block_rows 3", run.evaluate(log, at));
    }
    {
      // The default, 16: Run::start would set max_block_rows, so this run is assembled by hand.
      TestSea sea(calm.wave, kAllFields, &calm.spectrum, mref::kPi / base.spacing_m);
      Mechanism m;
      curf::MechanismCapacity cap{};
      TestSink sink;
      curf::SceneSnapshot scene = make_scene();
      Block over, at;
      if (log.status_ok("create (default max_block_rows)", m.create(base)) &&
          log.status_ok("bind", m.bind(&sea)) &&
          log.status_ok("capacity", m.scatter().capacity(cap)) &&
          log.status_ok("prepare", m.scatter().prepare(runtime.run_context(&scene))) &&
          sink.size(log, 16, cap.carriers) &&
          over.build(log, many_rows(17, 0.5, 1), 0, kBlockEpochNs, runtime.stream()) &&
          at.build(log, many_rows(16, 0.6, 18), 1, kBlockEpochNs, runtime.stream())) {
        refused_rows("17 rows above the default max_block_rows",
                     m.scatter().evaluate(over.pulse(), scene, sink, runtime.context()));
        log.status_ok("16 rows at the default max_block_rows",
                      m.scatter().evaluate(at.pulse(), scene, sink, runtime.context()));
        cuda_ok(log, "synchronize", cudaStreamSynchronize(runtime.stream()));
      }
    }
    {
      // A block whose TX rows include look-back rows (rows that are no window's nominal
      // transmission) is refused with not_supported before any launch; the mechanism then runs
      // the next block.
      TestSea sea(calm.wave, kAllFields, &calm.spectrum, mref::kPi / base.spacing_m);
      Run run;
      if (!run.start(log, runtime, sea, base, 4)) return log.finish();
      Block lookback, next;
      if (lookback.build(log, many_rows(3, 0.5, 1), 0, kBlockEpochNs, runtime.stream())) {
        lookback.mark_lookback(1);
        const curf::Status status = run.evaluate(log, lookback);
        log.status_code("block with one look-back row", status, curf::StatusCode::not_supported);
        const std::string message = status.message ? status.message : "";
        log.is_true("look-back refusal names look-back",
                    message.find("look-back") != std::string::npos,
                    message);
      }
      if (next.build(log, many_rows(2, 0.6, 4), 1, kBlockEpochNs, runtime.stream()))
        log.status_ok("the next block without look-back", run.evaluate(log, next));
      cuda_ok(log, "synchronize", cudaStreamSynchronize(runtime.stream()));
    }
    {
      TestSea sea(calm.wave, kAllFields, &calm.spectrum, mref::kPi / base.spacing_m);
      Mechanism m;
      curf::MechanismCapacity cap{};
      TestSink sink;
      Block block;
      curf::SceneSnapshot scene = make_scene();
      if (log.status_ok("create", m.create(base)) && log.status_ok("bind", m.bind(&sea)) &&
          log.status_ok("capacity", m.scatter().capacity(cap)) && sink.size(log, 1, cap.carriers) &&
          block.build(log,
                      rows_at({0.5}, tx_for(kTheta, kUpwind, kSlant), base.frequency_hz),
                      0,
                      kBlockEpochNs,
                      runtime.stream()))
        log.status_code("evaluate before prepare",
                        m.scatter().evaluate(block.pulse(), scene, sink, runtime.context()),
                        curf::StatusCode::invalid_argument);
    }
    log.note("region outside the sea region: not checked (the contract has no query for it)");
    return log.finish();
  }

}  // namespace mechanism_checks
