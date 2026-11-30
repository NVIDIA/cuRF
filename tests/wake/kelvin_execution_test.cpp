// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// wake.kelvin checks of evaluation and configuration (docs/explanation/simulation/physics/wake.md):
// determinism, graph capture with the Kelvin field on, one sea on the wake's own vessels, the
// schema, region and diagnostics, and superposition with a real sea and ISeaCurrent.

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "kelvin_checks.hpp"

namespace wake_kelvin_checks {

  // ======================= determinism =======================

  namespace {

    bool bitwise(const std::vector<float>& a, const std::vector<float>& b) {
      return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    }

  }  // namespace

  int determinism() {
    CheckLog log("wake.kelvin.determinism");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    TwoShips ships;
    CalmSea sea;
    FakeTimeline timeline(kPulses);
    const auto points = crossing_grid();
    const int columns = mask_columns(kKelvinMask);
    KelvinParams params;
    params.kelvin_k_max_rad_m = kPi / 8.0;
    params.kelvin_history_s = 60.0;
    const Region region = bounding_region(points, 50.0);
    const auto ready = [&](WakeRun& run, const std::vector<Ship*>& list, const KelvinParams& p) {
      return run.ready(log,
                       scenario,
                       p,
                       &sea,
                       models(list),
                       &timeline,
                       region,
                       2 * static_cast<std::int64_t>(points.size()),
                       2,
                       false);
    };
    // One anchor for every call: positions are then bitwise identical across batches.
    const auto call = [&](WakeRun& run, SamplePlan plan, std::vector<float>& out) {
      plan.anchor = std::array<double, 2>{-130.0, -75.0};
      return log.status_ok("sample",
                           sample_plan(log,
                                       *run.wake.environment,
                                       scenario.runtime,
                                       kKelvinMask,
                                       plan,
                                       kInfinity,
                                       out));
    };
    WakeRun a, b, swapped;
    if (!ready(a, {&ships.a, &ships.b}, params) || !ready(b, {&ships.a, &ships.b}, params) ||
        !ready(swapped, {&ships.b, &ships.a}, params))
      return log.finish();
    std::vector<float> first, again, at3_a, at3_b;
    if (!call(a, at_time(points, 1.0), first) || !call(a, at_time(points, 1.0), again))
      return log.finish();
    log.is_true("a repeated call is bitwise identical", bitwise(first, again));
    // Batch size and order.
    for (const std::size_t size : {std::size_t{1}, std::size_t{7}, std::size_t{64}}) {
      bool same = true;
      for (std::size_t start = 0; start + size <= points.size() && start < 256; start += size) {
        std::vector<std::array<double, 2>> part(points.begin() + start,
                                                points.begin() + start + size);
        std::vector<float> out;
        if (!call(a, at_time(part, 1.0), out)) return log.finish();
        same = same && std::memcmp(out.data(),
                                   first.data() + start * columns,
                                   out.size() * sizeof(float)) == 0;
      }
      log.is_true("calls of " + std::to_string(size) + " points are bitwise identical per point",
                  same);
    }
    {
      std::vector<std::array<double, 2>> reversed(points.rbegin(), points.rend());
      std::vector<float> out;
      if (call(a, at_time(reversed, 1.0), out)) {
        bool same = true;
        for (std::size_t i = 0; i < points.size(); ++i)
          same = same && std::memcmp(out.data() + (points.size() - 1 - i) * columns,
                                     first.data() + i * columns,
                                     columns * sizeof(float)) == 0;
        log.is_true("reversed point order is bitwise identical per point", same);
      }
      SamplePlan both;
      both.points = points;
      both.points.insert(both.points.end(), points.begin(), points.end());
      both.table_s = {3.0, 1.0};
      both.index.assign(points.size(), 1u);
      both.index.insert(both.index.end(), points.size(), 0u);
      std::vector<float> mixed;
      if (call(a, both, mixed))
        log.is_true("a time inside a multi-time call is bitwise identical to a call of its own",
                    std::memcmp(mixed.data(), first.data(), first.size() * sizeof(float)) == 0);
    }
    // Call history.
    if (call(a, at_time(points, 3.0), at3_a) && call(b, at_time(points, 3.0), at3_b))
      log.is_true("t = 3 s after earlier calls equals a fresh model's first call (bitwise)",
                  bitwise(at3_a, at3_b));
    // Vessel bind order.
    std::vector<float> order;
    if (call(swapped, at_time(points, 1.0), order)) {
      for (int c = 0; c < columns; ++c) {
        double peak = 0.0, diff = 0.0;
        for (std::size_t i = 0; i < points.size(); ++i) {
          const double base = c == column_of(kKelvinMask, curf::kEnvJacobian) ? 1.0 : 0.0;
          peak = std::max(peak, std::abs(first[i * columns + c] - base));
          diff = std::max(
              diff,
              std::abs(static_cast<double>(first[i * columns + c]) - order[i * columns + c]));
        }
        log.at_most("bind order: column " + std::to_string(c) + " max difference over max |F|",
                    peak > 0.0 ? diff / peak : diff,
                    1e-6);
      }
    }
    // Frozen repeats.
    KelvinParams fz = params;
    fz.evaluation = "frozen";
    WakeRun f;
    std::vector<float> f1, f2;
    if (ready(f, {&ships.a, &ships.b}, fz) && call(f, at_time(points, 1.0), f1) &&
        call(f, at_time(points, 1.0), f2))
      log.is_true("frozen: a repeated call is bitwise identical", bitwise(f1, f2));
    return log.finish();
  }

  // ======================= capture (no host step with the Kelvin field on) =======================

  int capture() {
    CheckLog log("wake.kelvin.capture");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    TwoShips ships;
    CalmSea sea;
    FakeTimeline timeline(kPulses);
    const auto points = crossing_grid();
    for (const std::string evaluation : {"per_pulse", "frozen"}) {
      KelvinParams params;
      params.kelvin_k_max_rad_m = kPi / 8.0;
      params.kelvin_history_s = 60.0;
      params.evaluation = evaluation;
      WakeRun run;
      if (!run.ready(log,
                     scenario,
                     params,
                     &sea,
                     models({&ships.a, &ships.b}),
                     &timeline,
                     bounding_region(points, 50.0),
                     static_cast<std::int64_t>(points.size()),
                     4,
                     false))
        continue;
      const curf::IEnvironmentModel& model = *run.wake.environment;
      const cudaStream_t stream = scenario.runtime.stream();
      const std::uint32_t mask = kBaseSeaBits;
      const int columns = mask_columns(mask);
      const std::int64_t n = static_cast<std::int64_t>(points.size());
      const std::size_t values = static_cast<std::size_t>(n) * columns;
      const auto upload =
          [&](support::DeviceQuery& device, double shift, std::vector<double> times) {
            Query query;
            query.points.anchor = {0.0, 0.0, 0.0};
            for (const auto& p : points)
              query.points.points.push_back(
                  {static_cast<float>(p[0] + shift), static_cast<float>(p[1]), 0.0F});
            for (const double t : times) query.table.times_s.push_back(t);
            for (std::size_t i = 0; i < points.size(); ++i)
              query.table.index.push_back(static_cast<std::uint32_t>(i % times.size()));
            return device.upload_table(log, query.points, query.table, stream);
          };
      support::DeviceQuery device;
      DeviceArray<float> direct, replayed;
      if (!upload(device, 0.0, {0.5, 1.5, 2.5}) || !direct.allocate(log, values) ||
          !replayed.allocate(log, values))
        continue;
      CountingAllocator counter(scenario.runtime.context().alloc);
      curf::ExecCtx context = scenario.runtime.context();
      context.alloc = &counter;
      const auto call = [&](DeviceArray<float>& output) {
        return model.sample(mask,
                            curf::Epoch{kCollectionEpochNs},
                            device.points_view(),
                            device.anchor_view(),
                            device.times_view(),
                            device.index_view(),
                            curf::EnvSampleOptions{},
                            support::device_view(output.data(), curf::DType::f32, {n, columns}),
                            context);
      };
      const std::string tag = evaluation + ": ";
      std::vector<float> direct_first, graph_first;
      if (!log.status_ok(tag + "direct sample", call(direct)) ||
          !support::download(log, direct, values, stream, direct_first))
        continue;
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t executable = nullptr;
      if (!support::cuda_ok(log,
                            "begin capture",
                            cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal)))
        continue;
      const curf::Status captured = call(replayed);
      const cudaError_t ended = cudaStreamEndCapture(stream, &graph);
      log.status_ok(tag + "sample under global stream capture", captured);
      if (ended != cudaSuccess || !curf::is_ok(captured) || graph == nullptr) {
        cudaGetLastError();
        log.is_true(tag + "end capture", false, cudaGetErrorString(ended));
        if (graph != nullptr) cudaGraphDestroy(graph);
        continue;
      }
      GraphCensus census;
      take_census(graph, census);
      log.is_true(tag + "every graph node inspected", census.inspected);
      log.equal(tag + "host function nodes", census.host_nodes, 0);
      log.equal(tag + "allocation or free nodes", census.allocation_nodes, 0);
      log.equal(tag + "copies to or from host memory", census.host_copies, 0);
      log.equal(tag + "copies with unresolved endpoints", census.unknown_copies, 0);
      if (support::cuda_ok(log, "instantiate", cudaGraphInstantiate(&executable, graph, 0)) &&
          support::cuda_ok(log, "launch", cudaGraphLaunch(executable, stream)) &&
          support::download(log, replayed, values, stream, graph_first))
        support::same_floats(log,
                             tag + "graph replay against the direct call",
                             graph_first,
                             direct_first);
      std::vector<float> graph_moved, direct_moved;
      // New points and times written into the same device buffers (as in model_test.cpp's capture
      // check): the replay must read them on the device. A fresh upload would allocate new buffers
      // the graph never sees.
      const auto rewrite = [&](double shift, const std::vector<double>& times) {
        std::vector<float> flat;
        for (const auto& p : points)
          flat.insert(flat.end(),
                      {static_cast<float>(p[0] + shift), static_cast<float>(p[1]), 0.0F});
        std::vector<double> table;
        for (const double t : times) table.push_back(t);
        return support::cuda_ok(log,
                                "write the new points",
                                cudaMemcpyAsync(device.points.data(),
                                                flat.data(),
                                                flat.size() * sizeof(float),
                                                cudaMemcpyHostToDevice,
                                                stream)) &&
               support::cuda_ok(log,
                                "write the new times",
                                cudaMemcpyAsync(device.times_s.data(),
                                                table.data(),
                                                table.size() * sizeof(double),
                                                cudaMemcpyHostToDevice,
                                                stream)) &&
               support::cuda_ok(log, "synchronize the new data", cudaStreamSynchronize(stream));
      };
      if (executable != nullptr && rewrite(3.25, {0.75, 1.75, 3.0}) &&
          support::cuda_ok(log, "launch again", cudaGraphLaunch(executable, stream)) &&
          support::download(log, replayed, values, stream, graph_moved) &&
          log.status_ok(tag + "direct sample of the new data", call(direct)) &&
          support::download(log, direct, values, stream, direct_moved))
        support::same_floats(log,
                             tag + "replay on new points and times against a direct call",
                             graph_moved,
                             direct_moved);
      log.equal(tag + "allocator calls during sample", counter.allocations(), 0);
      if (executable != nullptr) cudaGraphExecDestroy(executable);
      cudaGraphDestroy(graph);
    }
    return log.finish();
  }

  // ======================= one sea on the wake's own vessels =======================

  int one_sea() {
    CheckLog log("wake.kelvin.one_sea");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    CalmSea sea_a, sea_b;
    FakeLayer layer_a(&sea_a);
    FakeTimeline timeline(kPulses);
    PathKinematics base(11, straight_path(5.0, 0.0, {0.0, 0.0}));
    struct Case {
      std::string what;
      curf::IModel* wake_sea;
      const curf::IEnvironmentModel* vessel_sea;
      bool kelvin;
      bool refused;
    };
    const std::vector<Case> cases{
        {"vessel on sea B, wake on sea A (Kelvin on)", &sea_a, &sea_b, true, true},
        {"vessel on sea B, wake on sea A (every component off)", &sea_a, &sea_b, false, true},
        {"vessel on sea A", &sea_a, &sea_a, true, false},
        {"vessel on a layer over sea A", &sea_a, &layer_a, true, false},
        {"wake on a layer over sea A, vessel on sea A", &layer_a, &sea_a, true, false},
        {"wake on a layer over sea A, vessel on sea B", &layer_a, &sea_b, true, true},
        {"vessel kinematics without a sea", &sea_a, nullptr, true, false}};
    for (const Case& c : cases) {
      SeaBoundKinematics kinematics(&base, c.vessel_sea);
      FakeMesh hull(4321, &kinematics);
      KelvinParams params;
      params.kelvin = c.kelvin;
      params.kelvin_k_max_rad_m = kPi / 8.0;
      params.max_age_s = 30.0;
      Wake wake;
      if (!wake.create_yaml(log, scenario.plugins, kelvin_yaml(params))) continue;
      support::StderrCapture capture;
      capture.begin();
      curf::Status status = wake.bind(scenario.plugins, c.wake_sea, {&hull}, &timeline);
      if (curf::is_ok(status))
        status = wake.environment->prepare(scenario.context.run(scenario.runtime));
      const std::string text = capture.end();
      if (c.refused) {
        log.status_code(c.what + ": refused at bind or prepare",
                        status,
                        curf::StatusCode::invalid_argument);
        log.is_true(c.what + ": message contains 'bind one sea to both'",
                    contains(message_of(status), "bind one sea to both"),
                    message_of(status));
        log.is_true(c.what + ": stderr names mesh id 4321", contains(text, "mesh id 4321"));
      } else {
        log.status_ok(c.what + ": accepted", status);
      }
    }
    return log.finish();
  }

  // ======================= schema, region and diagnostics =======================

  int schema() {
    CheckLog log("wake.kelvin.schema");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    const std::vector<std::pair<std::string, std::string>> accepted{
        {"kelvin_k_max_rad_m 0.5", "kelvin_k_max_rad_m: 0.5\n"},
        {"kelvin_history_s 120", "kelvin_history_s: 120.0\n"},
        {"kelvin_refinement every key", "kelvin_refinement: {x: 1, z: 2, t: 3}\n"},
        {"kelvin_refinement one key", "kelvin_refinement: {t: 1}\n"},
        {"every Kelvin key with frozen",
         "components: {kelvin: true}\nevaluation: frozen\nmax_age_s: 600.0\n"
         "kelvin_k_max_rad_m: 1.5\nkelvin_history_s: 300.0\n"
         "kelvin_refinement: {x: 0, z: 0, t: 0}\ndiagnostics: true\n"}};
    for (const auto& [what, yaml] : accepted) {
      support::CreatedModel model;
      log.status_ok("accepted: " + what, scenario.plugins.create(kWakeModel, yaml, model).status);
    }
    const std::vector<std::pair<std::string, std::string>> refused{
        {"kelvin_k_max_rad_m 0", "kelvin_k_max_rad_m: 0.0\n"},
        {"kelvin_k_max_rad_m negative", "kelvin_k_max_rad_m: -1.0\n"},
        {"kelvin_k_max_rad_m .inf", "kelvin_k_max_rad_m: .inf\n"},
        {"kelvin_k_max_rad_m text", "kelvin_k_max_rad_m: fine\n"},
        {"kelvin_history_s 0", "kelvin_history_s: 0.0\n"},
        {"kelvin_history_s negative", "kelvin_history_s: -10.0\n"},
        {"kelvin_refinement x 4", "kelvin_refinement: {x: 4}\n"},
        {"kelvin_refinement z -1", "kelvin_refinement: {z: -1}\n"},
        {"kelvin_refinement t 1.5", "kelvin_refinement: {t: 1.5}\n"},
        {"kelvin_refinement unknown key", "kelvin_refinement: {y: 1}\n"},
        {"kelvin_refinement not an object", "kelvin_refinement: 1\n"},
        {"a per-vessel kelvin key (refused as before)",
         "vessels: [{mesh_id: 1, kelvin: false}]\n"}};
    for (const auto& [what, yaml] : refused) {
      support::CreatedModel model;
      log.is_true("refused: " + what,
                  !curf::is_ok(scenario.plugins.create(kWakeModel, yaml, model).status));
    }
    const Wigley hull = Wigley::parabolic(100.0);
    Ship ship = wigley_ship(kW100, hull, straight_path(speed_of(0.15, 100.0), 0.0, {0.0, 0.0}));
    CalmSea sea;
    FakeTimeline timeline(kPulses);
    const Region box{-400.0, -200.0, 100.0, 200.0};
    // Kelvin on: prepare accepted; an unbounded region refused even with max_age_s.
    {
      KelvinParams params;
      params.kelvin_k_max_rad_m = kPi / 8.0;
      params.max_age_s = 120.0;
      Wake wake;
      if (wake.create_yaml(log, scenario.plugins, kelvin_yaml(params)) &&
          log.status_ok("Kelvin on: bind",
                        wake.bind(scenario.plugins, &sea, {ship.mesh.get()}, &timeline)) &&
          log.status_ok("Kelvin on: prepare (not refused)",
                        wake.environment->prepare(scenario.context.run(scenario.runtime))) &&
          scenario.runtime.lease_workspace(log, *wake.environment)) {
        const curf::Status status =
            wake.environment->reserve_samples(curf::EnvSampleCapacity{64, 1, kBaseSeaBits},
                                              scenario.runtime.context());
        log.status_code("Kelvin on: unbounded region refused with max_age_s",
                        status,
                        curf::StatusCode::invalid_argument);
        log.is_true("Kelvin on: the message names the region",
                    contains(message_of(status), "region"),
                    message_of(status));
      }
    }
    // Diagnostics on: the record keys; off: no record, warnings still logged.
    for (const bool diagnostics : {true, false}) {
      KelvinParams params;
      params.kelvin_k_max_rad_m = kPi / 8.0;
      params.kelvin_history_s = 60.0;
      params.diagnostics = diagnostics;
      WakeRun run;
      if (!run.ready(log, scenario, params, &sea, {ship.mesh.get()}, &timeline, box, 64, 1))
        continue;
      std::vector<float> table;
      support::StderrCapture capture;
      capture.begin();
      const curf::Status status = sample_plan(log,
                                              *run.wake.environment,
                                              scenario.runtime,
                                              kKelvinMask,
                                              at_time({{-100.0, 30.0}}, 2.0),
                                              kInfinity,
                                              table);
      const std::string text = run.log_text + capture.end();
      log.status_ok("sample", status);
      const std::string tag = std::string("diagnostics ") + (diagnostics ? "on: " : "off: ");
      if (!diagnostics) {
        log.is_true(tag + "no diagnostics line from create to sample",
                    !contains(text, kDiagnosticsLine));
      } else {
        std::vector<Json> keep;
        if (const Json* r = vessel_of(log, run, kW100, keep))
          for (const char* key : {"mesh_id",     "epoch_s",     "speed_mps",
                                  "current_mps", "length_m",    "beam_m",
                                  "draft_m",     "froude",      "length_beam",
                                  "beam_draft",  "rms_slope",   "max_slope",
                                  "bluff_share", "transom",     "panels",
                                  "time_step_s", "sheets",      "sheet_x_m",
                                  "closure_m",   "k_max_rad_m", "wave_resistance_n",
                                  "f_drop",      "sources",     "warnings"})
            log.is_true(tag + "kelvin_vessel key " + key, r->get(key) != nullptr);
        const auto reserve = diagnostics_records(text, "reserve_samples");
        if (log.is_true(tag + "reserve_samples record", !reserve.empty()))
          for (const char* key : {"max_age_s",
                                  "kelvin_reach_s",
                                  "kelvin_horizon_s",
                                  "kelvin_tail_fraction",
                                  "kelvin_tail_rms_m",
                                  "kelvin_horizon_capped",
                                  "history_span_s"})
            log.is_true(tag + "reserve_samples key " + key, reserve.back().get(key) != nullptr);
      }
      log.is_true(tag + "the Fn < 0.2 warning is logged with the mesh id",
                  contains(text, "Fn < 0.2") && contains(text, "mesh id 101"));
    }
    return log.finish();
  }

  // ======================= superposition with a real sea and ISeaCurrent =======================

  namespace {

    std::string ocean_sea_yaml() {  // the base sea of model_test.cpp
      return "epoch_gps_ns: 1300000000000000000\nseed: 7\nsea_state: 3\ndirection_deg: 30.0\n"
             "current_mps: [0.25, -0.125]\nchoppiness: 1.0\nmean_level_m: 0.0\n"
             "overrides: {wind_speed_mps: 8.0}\n"
             "region: {center_m: [0.0, 0.0], extent_m: [64.0, 64.0], spacing_m: 1.0}\n"
             "cascade: []\nsecond_order: {enabled: false, rank: 8}\n";
    }

  }  // namespace

  int with_sea() {
    CheckLog log("wake.kelvin.with_sea");
    Scenario scenario;
    if (!scenario.start(log, plugin_ocean, plugin_wake)) return log.finish();
    support::CreatedModel ocean;
    if (!create(log, scenario.plugins, kOceanSea, ocean_sea_yaml(), ocean)) return log.finish();
    curf::IEnvironmentModel* base = ocean.environment();
    const auto* current_of = dynamic_cast<const curf::ISeaCurrent*>(base);
    double c[2] = {0.0, 0.0};
    if (log.is_true("curf.ocean_surface.sea implements ISeaCurrent", current_of != nullptr))
      current_of->surface_current_mps(c);
    log.is_true("its current is current_mps (0.25, -0.125)", c[0] == 0.25 && c[1] == -0.125);
    if (!log.status_ok("prepare the sea", base->prepare(scenario.context.run(scenario.runtime))) ||
        !scenario.runtime.lease_workspace(log, *base))
      return log.finish();
    const Wigley hull = Wigley::parabolic(100.0);
    const double U = speed_of(0.3, 100.0), t = 2.0;
    Ship ship = wigley_ship(kW100, hull, straight_path(U, 0.0, {0.0, 0.0}, {0.25, -0.125}));
    CalmSea calm({0.25, -0.125});
    FakeTimeline timeline(kPulses);
    const auto points = cut_points(kelvin_cuts(hull.L, 10.0), ship.path->position(t), 0.0);
    const Region region = bounding_region(points, 60.0);
    KelvinParams params;
    params.kelvin_k_max_rad_m = kPi / 8.0;
    params.kelvin_history_s = 60.0;
    WakeRun on_sea, on_calm;
    if (!support::reserve_samples(
            log,
            *base,
            scenario.runtime,
            {static_cast<std::int64_t>(points.size()) + 2, 4, base->fields()}) ||
        !on_sea.ready(log,
                      scenario,
                      params,
                      base,
                      {ship.mesh.get()},
                      &timeline,
                      region,
                      static_cast<std::int64_t>(points.size()) + 2,
                      4) ||
        !on_calm.ready(log,
                       scenario,
                       params,
                       &calm,
                       {ship.mesh.get()},
                       &timeline,
                       region,
                       static_cast<std::int64_t>(points.size()) + 2,
                       4))
      return log.finish();
    const std::uint32_t mask = kBaseSeaBits;
    const int columns = mask_columns(mask);
    std::vector<float> a, s, k;
    if (!log.status_ok("wake on the sea",
                       sample_plan(log,
                                   *on_sea.wake.environment,
                                   scenario.runtime,
                                   mask,
                                   at_time(points, t),
                                   kInfinity,
                                   a)) ||
        !log.status_ok(
            "the sea",
            sample_plan(log, *base, scenario.runtime, mask, at_time(points, t), kInfinity, s)) ||
        !log.status_ok("wake on calm water",
                       sample_plan(log,
                                   *on_calm.wake.environment,
                                   scenario.runtime,
                                   mask,
                                   at_time(points, t),
                                   kInfinity,
                                   k)))
      return log.finish();
    const auto calm_row = calm.row_of(mask);
    const int jac = column_of(mask, curf::kEnvJacobian),
              wind = column_of(mask, curf::kEnvWindVelocity);
    double worst_add = 0.0, worst_jac = 0.0;
    bool wind_same = true;
    for (std::size_t i = 0; i < points.size(); ++i)
      for (int col = 0; col < columns; ++col) {
        const double sea_v = s[i * columns + col], wake_v = a[i * columns + col],
                     calm_v = k[i * columns + col];
        if (col == wind || col == wind + 1) {
          wind_same =
              wind_same && std::memcmp(&a[i * columns + col], &s[i * columns + col], 4) == 0;
        } else if (col == jac) {
          worst_jac =
              std::max(worst_jac, std::abs(wake_v - sea_v * calm_v) / std::abs(sea_v * calm_v));
        } else {
          // F_K = fl(c + K) - c carries up to half an ulp of the calm value: the bound scales
          // with |c| too (the run keeps the physical current, which tests ISeaCurrent).
          const double kelvin = calm_v - calm_row.values[col];
          const double scale =
              std::abs(sea_v) + std::abs(kelvin) + std::abs(calm_row.values[col]) + 1e-30;
          worst_add = std::max(worst_add, std::abs(wake_v - (sea_v + kelvin)) / scale);
        }
      }
    log.at_most("additive fields: |F - (F_sea + F_kelvin)| / (|F_sea| + |F_kelvin| + |c|)",
                worst_add,
                4.0 * 1.2e-7);
    log.at_most("Jacobian: |J - J_sea J_kelvin| / |J_sea J_kelvin|", worst_jac, 4.0 * 1.2e-7);
    log.is_true("wind passes through bitwise", wind_same);
    return log.finish();
  }

}  // namespace wake_kelvin_checks
