// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// curf.terrain.clutter execution: range-window culling, tiling, determinism across runs
// and CUDA graph capture of the carrier batches.

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "mechanism_checks.hpp"

namespace terrain_test::mechanism_checks {

  // ---- culling ----
  int culling() {
    CheckLog log("culling");
    Runtime runtime;
    PluginModels plugin;
    if (!begin(log, runtime, plugin, "culling")) return log.finish();
    CraftedScene scene(-128.0, -4.0, 0.5, 512, 16);
    scene.set_class(kForestBroadleaf, [](double x, double) { return x >= -20.0 && x < 20.0; });
    scene.set_canopy(kBroadleaf, 8.0F, 20.0F, [](double x, double) {
      return x >= -20.0 && x < 20.0;
    });
    std::uint64_t id = 1;
    for (const double x : {-60.0, 30.0, 70.0}) {
      scene.add_cylinder_crown(x, 0.0, 2.0, kBroadleaf, 6.0F, 14.0F);
      scene.add_tree(id++, x, 0.0, kBroadleaf, 14.0F, 6.0F, 0.25F, 2.0F);
    }
    const double theta = deg(45.0);
    std::vector<Row> rows;
    for (int r = 0; r < 4; ++r) {
      Row row;
      row.t_s = 0.001 * r;
      row.tx = tx_for(theta, 0.0, 3000.0 + 10.0 * r);
      row.id = kTransmissionBase + r;
      rows.push_back(row);
    }
    const double pulse = 1e-7, step = 1e-8;
    const std::int32_t samples = 20;
    const double axis0 = 2.0 * norm(Vec3{-30.0, 0.0, 0.0} - rows[0].tx) / kC + pulse;
    const double lower = axis0 - pulse, upper = axis0 + (samples - 1) * step;
    const double margin = 2.0 * step + 4.0 / kC;
    MechanismConfig config = whole_scene(scene);
    config.patch_spacing_m = 0.5;
    config.motion = false;
    Setup wide;
    wide.pulse_s = pulse;
    wide.bandwidth_hz = 1e7;
    Setup narrow = wide;
    narrow.timeline.axis0 = axis0;
    narrow.timeline.axis_step = step;
    narrow.timeline.sample_count = samples;
    Run run_all, run_window;
    Series all, window;
    if (!run_all.start(log, runtime, plugin, directory("culling", "all"), scene, config, wide) ||
        !run_all.run(log, rows, 0, 0, all) ||
        !run_window
             .start(log, runtime, plugin, directory("culling", "window"), scene, config, narrow))
      return finish(log, "culling");
    {
      Block block;
      if (!block.build(log, rows, 0, runtime.stream())) return finish(log, "culling");
      block.set_sampling(axis0, step);
      if (!run_window.sink().poison(log) ||
          !quiet_status_ok(log, "evaluate the window block", run_window.evaluate(block)) ||
          !cuda_ok(log, "synchronize", cudaStreamSynchronize(runtime.stream())) ||
          !download(log, run_window.sink(), 0, 4, runtime.stream(), window))
        return finish(log, "culling");
    }
    common_gates(log, window, "window");
    for (std::size_t r = 0; r < rows.size(); ++r) {
      std::int64_t inside = 0, inside_wrong = 0, outside = 0, outside_kept = 0;
      for (const Carrier& c : all.carriers) {
        const double delay = 2.0 * norm(c.position - rows[r].tx) / kC;
        const Carrier* w = window.find({c.label.class_id, c.label.instance_id});
        const bool zero =
            w == nullptr || !w->present[r] || (w->power(r, 0) == 0.0 && w->power(r, 1) == 0.0);
        if (delay >= lower && delay <= upper) {
          ++inside;
          inside_wrong += w == nullptr || !w->present[r] ||
                          std::memcmp(&w->amplitude[r], &c.amplitude[r], sizeof(Pair)) != 0 ||
                          std::abs(norm(w->position - c.position)) > 0.0;
        } else if (delay < lower - margin || delay > upper + margin) {
          ++outside;
          outside_kept += !zero;
        }
      }
      const std::string tag = "row " + std::to_string(r) + ": ";
      log.at_least(tag + "carriers inside the receive window", static_cast<double>(inside), 100.0);
      log.equal(tag + "in-window carriers dropped or changed by culling", inside_wrong, 0);
      log.at_least(tag + "carriers outside the window by more than the margin",
                   static_cast<double>(outside),
                   100.0);
      log.equal(tag + "out-of-window carriers kept with power", outside_kept, 0);
    }
    // Footprint: a 30 m disc around each window's scene reference point.
    MechanismConfig footprint = config;
    footprint.footprint_radius_m = 30.0;
    std::vector<Row> sar_rows = rows;
    for (std::size_t r = 0; r < sar_rows.size(); ++r)
      sar_rows[r].srp = Vec3{r < 2 ? 0.0 : 40.0, 0.0, 0.0};
    Run run_fp;
    Series fp;
    if (!run_fp.start(log,
                      runtime,
                      plugin,
                      directory("culling", "footprint"),
                      scene,
                      footprint,
                      wide) ||
        !run_fp.run(log, sar_rows, 0, 0, fp))
      return finish(log, "culling");
    const double slack = 0.5 / std::sqrt(2.0) + 1e-3;
    for (std::size_t r = 0; r < rows.size(); ++r) {
      std::int64_t inside = 0, inside_wrong = 0, outside = 0, outside_kept = 0;
      for (const Carrier& c : all.carriers) {
        const double d =
            std::hypot(c.position.x - sar_rows[r].srp->x, c.position.y - sar_rows[r].srp->y);
        const Carrier* f = fp.find({c.label.class_id, c.label.instance_id});
        const bool zero =
            f == nullptr || !f->present[r] || (f->power(r, 0) == 0.0 && f->power(r, 1) == 0.0);
        if (d < 30.0 - slack) {
          ++inside;
          inside_wrong += f == nullptr || !f->present[r] ||
                          std::memcmp(&f->amplitude[r], &c.amplitude[r], sizeof(Pair)) != 0;
        } else if (d > 30.0 + slack) {
          ++outside;
          outside_kept += !zero;
        }
      }
      const std::string tag = "footprint row " + std::to_string(r) + ": ";
      log.at_least(tag + "carriers inside", static_cast<double>(inside), 100.0);
      log.equal(tag + "carriers inside dropped or changed", inside_wrong, 0);
      log.equal(tag + "carriers outside kept with power", outside_kept, 0);
    }
    return finish(log, "culling");
  }

  namespace {

    // Bitwise equality of two series: labels, presence, amplitudes and (when kept) positions.
    bool same_series(CheckLog& log, const std::string& what, const Series& a, const Series& b) {
      std::int64_t missing = 0, differing = 0;
      for (const Carrier& c : a.carriers) {
        const Carrier* d = b.find({c.label.class_id, c.label.instance_id});
        if (d == nullptr) {
          missing += std::any_of(c.amplitude.begin(), c.amplitude.end(), [](const Pair& p) {
            return std::norm(p[0]) + std::norm(p[1]) > 0.0;
          });
          continue;
        }
        for (std::size_t r = 0; r < a.rows && r < b.rows; ++r) {
          const bool a_on =
              c.present[r] && std::norm(c.amplitude[r][0]) + std::norm(c.amplitude[r][1]) > 0.0;
          const bool b_on =
              d->present[r] && std::norm(d->amplitude[r][0]) + std::norm(d->amplitude[r][1]) > 0.0;
          if (a_on != b_on) {
            ++differing;
            continue;
          }
          if (!a_on) continue;
          differing += std::memcmp(&c.amplitude[r], &d->amplitude[r], sizeof(Pair)) != 0;
          if (a.keep_positions && b.keep_positions) {
            differing += std::memcmp(&c.raw[r], &d->raw[r], sizeof(c.raw[r])) != 0;
            differing += std::memcmp(&c.velocity[r], &d->velocity[r], sizeof(c.velocity[r])) != 0;
          }
        }
      }
      for (const Carrier& d : b.carriers)
        missing += a.find({d.label.class_id, d.label.instance_id}) == nullptr &&
                   std::any_of(d.amplitude.begin(), d.amplitude.end(), [](const Pair& p) {
                     return std::norm(p[0]) + std::norm(p[1]) > 0.0;
                   });
      return log.equal(what + ": carriers with power in one run only", missing, 0) &
             log.equal(what + ": carrier rows differing bitwise", differing, 0);
    }

    std::vector<Row> determinism_rows(int count) {
      const TestPlatform platform(tx_for(deg(40.0), 0.0, 3000.0), {0.0, 120.0, 0.0});
      std::vector<double> times;
      for (int n = 0; n < count; ++n) times.push_back(0.0001 + 0.005 * n);
      return track_rows(platform, times, kTransmissionBase);
    }

  }  // namespace

  // ---- tiles ----
  int tiles() {
    CheckLog log("tiles");
    Runtime runtime;
    PluginModels plugin;
    if (!begin(log, runtime, plugin, "tiles")) return log.finish();
    const CraftedScene scene = layout_scene();
    const std::vector<Row> rows = determinism_rows(3);
    MechanismConfig config = layout_config();
    config.visibility_interval_ns = 20000000;
    MechanismConfig small = config;
    small.max_tile_carriers = 1000;
    Run run_default, run_small;
    Series s_default, s_small;
    s_default.keep_positions = s_small.keep_positions = true;
    if (!run_default.start(log, runtime, plugin, directory("tiles", "default"), scene, config) ||
        !run_default.run(log, rows, 0, 0, s_default) ||
        !run_small.start(log, runtime, plugin, directory("tiles", "small"), scene, small) ||
        !run_small.run(log, rows, 0, 0, s_small))
      return finish(log, "tiles");
    const curf::MechanismCapacity& cap = run_small.capacity();
    log.at_most("capacity carriers with max_tile_carriers 1000",
                static_cast<double>(cap.carriers),
                1000.0);
    std::int64_t submitted = 0;
    bool within = true;
    for (const auto& h : s_small.headers) {
      submitted += h.n_carriers;
      within = within && h.n_carriers <= cap.carriers && h.sub_batch < cap.sub_batches;
    }
    log.is_true("every sub-batch within the tile and the sub-batch count", within);
    log.at_least("sub-batches used",
                 static_cast<double>(s_small.headers.size()),
                 std::ceil(static_cast<double>(submitted) / 1000.0));
    same_series(log, "tile 1000 against the default tile", s_small, s_default);
    for (const auto* run : {&run_default, &run_small}) {
      const double carriers =
          static_cast<double>(run->capacity().carriers) * run->capacity().sub_batches;
      const double limit =
          16.0 * carriers + 128.0 * run->capacity().carriers * 16.0 + 64.0 * 1048576.0;
      log.at_most(std::string(run == &run_default ? "default" : "tile 1000") +
                      ": bytes allocated at prepare",
                  static_cast<double>(run->prepare_bytes),
                  limit);
    }
    return finish(log, "tiles");
  }

  // ---- determinism ----
  int determinism() {
    CheckLog log("determinism");
    Runtime runtime;
    PluginModels plugin;
    if (!begin(log, runtime, plugin, "determinism")) return log.finish();
    const CraftedScene scene = layout_scene();
    const std::vector<Row> rows = determinism_rows(64);
    MechanismConfig config = layout_config();
    config.visibility_interval_ns = 20000000;
    Setup setup;
    setup.max_rows = 64;
    const auto split_run = [&](const std::string& name,
                               const MechanismConfig& c,
                               const std::vector<int>& sizes,
                               Series& s) {
      s.keep_positions = true;
      Run run;
      return run.start(log, runtime, plugin, directory("determinism", name), scene, c, setup) &&
             run.run_split(log, rows, sizes, s);
    };
    Series reference;
    if (!split_run("whole", config, {64}, reference)) return finish(log, "determinism");
    common_gates(log, reference, "64-row block");
    const std::vector<std::pair<std::string, std::vector<int>>> splits{
        {"4x16", {16, 16, 16, 16}},
        {"64x1", std::vector<int>(64, 1)},
        {"7+57", {7, 57}}};
    for (const auto& [name, sizes] : splits) {
      Series s;
      if (split_run(name, config, sizes, s))
        same_series(log, "blocks " + name + " against one block", s, reference);
    }
    MechanismConfig tiled = config;
    tiled.max_tile_carriers = 500;
    Series s_tiled;
    if (split_run("tile500", tiled, {16, 16, 16, 16}, s_tiled))
      same_series(log, "tile 500, blocks of 16", s_tiled, reference);
    Series repeat;
    if (split_run("repeat", config, {64}, repeat))
      same_series(log, "a repeat with new model instances", repeat, reference);
    MechanismConfig seeded = config;
    seeded.seed = 2;
    Series other;
    if (split_run("seed2", seeded, {64}, other)) {
      std::int64_t ground = 0, ground_same = 0, canopy = 0, canopy_same = 0;
      for (const Carrier& c : reference.carriers) {
        const Carrier* d = other.find({c.label.class_id, c.label.instance_id});
        if (d == nullptr) continue;
        if (c.label.component() == kGround) {
          ++ground;
          ground_same += std::memcmp(&c.amplitude[0], &d->amplitude[0], sizeof(Pair)) == 0;
        } else if (c.label.component() == kCanopy) {
          ++canopy;
          canopy_same += std::memcmp(&c.raw[0], &d->raw[0], sizeof(c.raw[0])) == 0;
        }
      }
      log.at_most("seed 2: ground amplitudes unchanged (fraction)",
                  static_cast<double>(ground_same) / std::max<std::int64_t>(ground, 1),
                  0.01);
      log.at_most("seed 2: canopy positions unchanged (fraction)",
                  static_cast<double>(canopy_same) / std::max<std::int64_t>(canopy, 1),
                  0.01);
    }
    return finish(log, "determinism");
  }

  // ---- graph_capture ----
  int graph_capture() {
    CheckLog log("graph_capture");
    Runtime runtime;
    PluginModels plugin;
    if (!begin(log, runtime, plugin, "graph_capture")) return log.finish();
    const CraftedScene scene = layout_scene();
    const std::vector<Row> rows = determinism_rows(48);
    MechanismConfig config = layout_config();
    config.visibility_interval_ns = 20000000;
    Run direct_run;
    Series direct;
    if (!direct_run
             .start(log, runtime, plugin, directory("graph_capture", "direct"), scene, config) ||
        !run_chunks(log, direct_run, rows, 16, direct))
      return finish(log, "graph_capture");
    Run run;
    Series first;
    if (!run.start(log, runtime, plugin, directory("graph_capture", "captured"), scene, config))
      return finish(log, "graph_capture");
    const auto part = chunks(rows, 16);
    if (!run.run(log, part[0], 0, 0, first)) return finish(log, "graph_capture");
    const std::int64_t before = runtime.counter().calls();
    if (!run.run(log, part[1], 1, 16, first)) return finish(log, "graph_capture");
    log.equal("allocations and frees in a direct evaluate after prepare",
              runtime.counter().calls() - before,
              0);
    Block block;
    if (!block.build(log, part[2], 2, runtime.stream()) || !run.sink().poison(log))
      return finish(log, "graph_capture");
    const curf::CollectionLookahead lookahead{block.pulse().header.epoch,
                                              block.pulse().header.epoch,
                                              nullptr,
                                              kCollectionId};
    const curf::ExecCtx ctx = runtime.context();
    if (!log.status_ok("prepare_collection",
                       run.scatter().prepare_collection(run.scene(), lookahead, ctx)) ||
        !cuda_ok(log, "synchronize", cudaStreamSynchronize(runtime.stream())))
      return finish(log, "graph_capture");
    const std::int64_t at_capture = runtime.counter().calls();
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (!cuda_ok(log,
                 "begin capture (global)",
                 cudaStreamBeginCapture(runtime.stream(), cudaStreamCaptureModeGlobal)))
      return finish(log, "graph_capture");
    const curf::Status captured =
        run.scatter().evaluate(block.pulse(), run.scene(), run.sink(), ctx);
    const cudaError_t ended = cudaStreamEndCapture(runtime.stream(), &graph);
    log.status_ok("evaluate under global capture", captured);
    log.is_true("end capture", ended == cudaSuccess, cudaGetErrorString(ended));
    log.equal("allocations and frees during capture", runtime.counter().calls() - at_capture, 0);
    if (ended != cudaSuccess || !curf::is_ok(captured) || graph == nullptr) {
      cudaGetLastError();
      return finish(log, "graph_capture");
    }
    GraphCensus census;
    take_census(graph, census);
    log.is_true("every node inspected", census.inspected);
    log.at_least("kernel nodes", static_cast<double>(census.kernels), 1.0);
    log.equal("host nodes", census.host_nodes, 0);
    log.equal("allocation or free nodes", census.allocation_nodes, 0);
    log.equal("copies touching host memory", census.host_copies + census.unknown_copies, 0);
    Series replay;
    if (cuda_ok(log, "instantiate", cudaGraphInstantiate(&exec, graph, 0)) &&
        cuda_ok(log, "launch", cudaGraphLaunch(exec, runtime.stream())) &&
        cuda_ok(log, "synchronize", cudaStreamSynchronize(runtime.stream())) &&
        download(log, run.sink(), 32, 16, runtime.stream(), replay)) {
      Series direct_block;
      direct_block.rows = 48;
      for (const Carrier& c : direct.carriers) {
        Carrier copy = c;
        for (std::size_t r = 0; r < 32; ++r) {
          copy.present[r] = 0;
          copy.amplitude[r] = Pair{};
        }
        direct_block.index.emplace(Key{c.label.class_id, c.label.instance_id},
                                   direct_block.carriers.size());
        direct_block.carriers.push_back(std::move(copy));
      }
      same_series(log, "graph replay of block 3 against the direct run", replay, direct_block);
    }
    if (exec != nullptr) cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    return finish(log, "graph_capture");
  }

}  // namespace terrain_test::mechanism_checks
