// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// wake.film checks of evaluation (docs/explanation/simulation/physics/wake.md):
// - determinism, capture: bitwise across calls, chunks, orders and repeats; no host step under
//   graph capture;
// - edges: zeros, switches, band limit, pass-through, run span, NaN rows, ranges, grid(),
//   diagnostics off.

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "film_checks.hpp"

namespace wake_film_checks {

  // ---- Determinism and capture ----

  namespace {

    // A wake over the serpentine with the film, bubble and foam fields on, and `count` points in
    // and around it at the times {10, 13, 16} (index i % 3), as a Query relative to the stern at
    // kT.
    struct SerpentineSetup {
      const ReferenceVessel& h = hobart8();
      Ship ship{kHull,
                hobart8().length_m,
                hobart8().beam_m,
                hobart8().draft_m,
                serpentine_track(8.0, 20.0 * kPi / 180.0, 120.0, kCurrent)};
      FakeTimeline timeline{kPulses};

      std::string yaml() const {
        FilmParams params;
        params.bubbles = true;
        params.foam = true;
        params.max_age_s = 600.0;
        params.fade_threshold_db = 0.0;
        VesselOverrides entry;
        entry.mesh_id = kHull;
        entry.bubble_source_m = 1e-3 * kSqrtTwoPi * rule_width(h.length_m, h.beam_m, 8.0).sigma0_m;
        params.vessels = {entry};
        return film_yaml(params);
      }

      wake_test::Query query(std::size_t count) const {
        wake_test::Query result;
        const std::array<double, 2> stern = ship.stern(kT);
        result.points.anchor = {stern[0], stern[1], 0.0};
        std::uint64_t state = 0x9E3779B97F4A7C15ull;
        const auto uniform = [&state]() {
          state = state * 6364136223846793005ull + 1442695040888963407ull;
          return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
        };
        const Width width = rule_width(h.length_m, h.beam_m, 8.0);
        for (std::size_t i = 0; i < count; ++i) {
          double x = 0.0, y = 0.0;
          if (i % 10 == 0) {
            x = stern[0] + (uniform() - 0.5) * 60.0;
            y = stern[1] + (uniform() - 0.5) * 60.0;
          } else {
            const double age = uniform() * 600.0;
            const std::array<double, 2> c = ship.center(kT - age, kT, kCurrent);
            x = c[0] + (uniform() - 0.5) * 6.0 * width(age);
            y = c[1] + (uniform() - 0.5) * 6.0 * width(age);
          }
          result.points.points.push_back(
              {static_cast<float>(x - stern[0]), static_cast<float>(y - stern[1]), 0.0F});
          result.table.index.push_back(static_cast<std::uint32_t>(i % 3));
        }
        result.table.times_s = {10.0, 13.0, 16.0};
        result.invalid.assign(count, false);
        return result;
      }
    };

    // Rows [first, first + count) of a query, with the same table.
    wake_test::Query rows_of(const wake_test::Query& query, std::size_t first, std::size_t count) {
      wake_test::Query part;
      part.points.anchor = query.points.anchor;
      part.table.times_s = query.table.times_s;
      for (std::size_t i = first; i < first + count; ++i) {
        part.points.points.push_back(query.points.points[i]);
        part.table.index.push_back(query.table.index[i]);
        part.invalid.push_back(false);
      }
      return part;
    }

  }  // namespace

  int determinism() {
    CheckLog log("wake.film.determinism");
    FilmFixture fixture;
    if (!fixture.start(log, plugin_ocean, plugin_wake)) return log.finish();
    BaseSea* sea = fixture.sea(log, {kCurrent, 8.0});
    if (sea == nullptr) return log.finish();
    SerpentineSetup setup;
    Wake wake;
    if (!fixture.ready(log, wake, *sea, setup.yaml(), {setup.ship.mesh.get()}, &setup.timeline))
      return log.finish();
    const std::size_t count = 4096;
    const wake_test::Query query = setup.query(count);
    const auto run = [&](const curf::IEnvironmentModel& model,
                         const wake_test::Query& q,
                         std::vector<float>& out) {
      return curf::is_ok(
          wake_test::sample_into(log, model, fixture.runtime, kFilmBits, q, kEpoch, {}, out));
    };
    std::vector<float> reference;
    if (!log.is_true("one call of 4096 points and 3 times",
                     run(*wake.environment, query, reference)))
      return log.finish();
    std::int64_t nonzero = 0;
    for (std::size_t i = 0; i < count; ++i) nonzero += reference[3 * i] > 0.0F ? 1 : 0;
    log.at_least("rows with film (the query is in the wake)", static_cast<double>(nonzero), 2048.0);
    const auto compare = [&](const std::string& what,
                             const std::vector<float>& rows,
                             const std::vector<std::size_t>& order) {
      std::int64_t differing = 0;
      for (std::size_t k = 0; k < order.size(); ++k)
        differing +=
            std::memcmp(&rows[3 * k], &reference[3 * order[k]], 3 * sizeof(float)) != 0 ? 1 : 0;
      log.equal(what + ": rows not bitwise equal to the one-call result", differing, 0);
    };
    std::vector<std::size_t> identity(count);
    for (std::size_t i = 0; i < count; ++i) identity[i] = i;

    {  // Chunks.
      std::vector<float> all;
      std::size_t first = 0;
      for (const std::size_t size : {1u, 7u, 100u, 1000u, 2988u}) {
        std::vector<float> part;
        if (!run(*wake.environment, rows_of(query, first, size), part)) return log.finish();
        all.insert(all.end(), part.begin(), part.end());
        first += size;
      }
      compare("chunks of 1, 7, 100, 1000 and 2988 points", all, identity);
    }
    {  // Permuted rows and a permuted table.
      std::vector<std::size_t> order = identity;
      std::uint64_t state = 12345;
      for (std::size_t i = count - 1; i > 0; --i) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        std::swap(order[i], order[(state >> 33) % (i + 1)]);
      }
      wake_test::Query permuted;
      permuted.points.anchor = query.points.anchor;
      permuted.table.times_s = {query.table.times_s[2],
                                query.table.times_s[0],
                                query.table.times_s[1]};
      const std::uint32_t remap[3] = {1, 2, 0};
      for (const std::size_t i : order) {
        permuted.points.points.push_back(query.points.points[i]);
        permuted.table.index.push_back(remap[query.table.index[i]]);
        permuted.invalid.push_back(false);
      }
      std::vector<float> out;
      if (!run(*wake.environment, permuted, out)) return log.finish();
      compare("permuted rows and table", out, order);
    }
    {  // A table with unused times.
      wake_test::Query extended = query;
      extended.table.times_s = {13.0, 99.0, 10.0, 16.0, 11.5};
      const std::uint32_t remap[3] = {2, 0, 3};
      for (std::uint32_t& index : extended.table.index) index = remap[index];
      std::vector<float> out;
      if (!run(*wake.environment, extended, out)) return log.finish();
      compare("a table with unused times", out, identity);
    }
    {  // One call per time.
      for (std::uint32_t time = 0; time < 3; ++time) {
        wake_test::Query single;
        single.points.anchor = query.points.anchor;
        single.table.times_s = {query.table.times_s[time]};
        std::vector<std::size_t> order;
        for (std::size_t i = 0; i < count; ++i)
          if (query.table.index[i] == time) {
            single.points.points.push_back(query.points.points[i]);
            single.table.index.push_back(0);
            single.invalid.push_back(false);
            order.push_back(i);
          }
        std::vector<float> out;
        if (!run(*wake.environment, single, out)) return log.finish();
        compare("one call for time " + std::to_string(time), out, order);
      }
    }
    for (int repeat = 0; repeat < 3; ++repeat) {  // Repeats.
      std::vector<float> out;
      if (!run(*wake.environment, query, out)) return log.finish();
      compare("repeat " + std::to_string(repeat + 1), out, identity);
    }
    {  // Another instance with a larger capacity.
      Wake other;
      Reserve reserve;
      reserve.max_points = 8192;
      reserve.max_times = 32;
      std::vector<float> out;
      if (!fixture.ready(log,
                         other,
                         *sea,
                         setup.yaml(),
                         {setup.ship.mesh.get()},
                         &setup.timeline,
                         reserve) ||
          !run(*other.environment, query, out))
        return log.finish();
      compare("a second instance reserved for 8192 points and 32 times", out, identity);
    }
    return log.finish();
  }

  int capture() {
    CheckLog log("wake.film.capture");
    FilmFixture fixture;
    if (!fixture.start(log, plugin_ocean, plugin_wake)) return log.finish();
    BaseSea* sea = fixture.sea(log, {kCurrent, 8.0});
    if (sea == nullptr) return log.finish();
    SerpentineSetup setup;
    Wake wake;
    if (!fixture.ready(log, wake, *sea, setup.yaml(), {setup.ship.mesh.get()}, &setup.timeline))
      return log.finish();
    const curf::IEnvironmentModel& model = *wake.environment;
    const cudaStream_t stream = fixture.runtime.stream();
    const int columns = 3;
    const wake_test::Query query = setup.query(1024);
    const std::int64_t points = static_cast<std::int64_t>(query.points.points.size());
    const std::size_t values = static_cast<std::size_t>(points) * columns;
    support::DeviceQuery device;
    support::DeviceArray<float> direct, replayed;
    if (!device.upload_table(log, query.points, query.table, stream) ||
        !direct.allocate(log, values) || !replayed.allocate(log, values))
      return log.finish();
    wake_test::CountingAllocator counter(fixture.runtime.context().alloc);
    curf::ExecCtx context = fixture.runtime.context();
    context.alloc = &counter;
    const auto call = [&](support::DeviceArray<float>& output) {
      return model.sample(kFilmBits,
                          kEpoch,
                          device.points_view(),
                          device.anchor_view(),
                          device.times_view(),
                          device.index_view(),
                          curf::EnvSampleOptions{},
                          support::device_view(output.data(), curf::DType::f32, {points, columns}),
                          context);
    };
    std::vector<float> direct_first;
    if (!log.status_ok("direct sample", call(direct)) ||
        !support::download(log, direct, values, stream, direct_first))
      return log.finish();
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    if (!support::cuda_ok(log,
                          "begin capture (global mode)",
                          cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal)))
      return log.finish();
    const curf::Status captured = call(replayed);
    const cudaError_t ended = cudaStreamEndCapture(stream, &graph);
    log.status_ok("sample under global stream capture", captured);
    log.is_true("end capture", ended == cudaSuccess, cudaGetErrorString(ended));
    if (ended != cudaSuccess || !curf::is_ok(captured) || graph == nullptr) {
      cudaGetLastError();
      if (graph != nullptr) cudaGraphDestroy(graph);
      return log.finish();
    }
    wake_test::GraphCensus census;
    wake_test::take_census(graph, census);
    log.is_true("every graph node inspected", census.inspected);
    log.equal("host function nodes", census.host_nodes, 0);
    log.equal("memory allocation or free nodes", census.allocation_nodes, 0);
    log.equal("copies to or from host memory", census.host_copies, 0);
    log.equal("copies with unresolved endpoints", census.unknown_copies, 0);
    log.note("graph: " + std::to_string(census.nodes) + " nodes, " +
             std::to_string(census.kernels) + " kernels");
    std::vector<float> graph_first;
    if (support::cuda_ok(log, "instantiate", cudaGraphInstantiate(&executable, graph, 0)) &&
        support::cuda_ok(log,
                         "clear the replay output",
                         cudaMemsetAsync(replayed.data(), 0xA5, values * sizeof(float), stream)) &&
        support::cuda_ok(log, "launch", cudaGraphLaunch(executable, stream)) &&
        support::download(log, replayed, values, stream, graph_first))
      support::same_floats(log, "graph replay vs the direct call", graph_first, direct_first);
    // New points and times in the same buffers: the replay reads them on the device.
    std::vector<float> flat;
    for (const auto& point : query.points.points)
      flat.insert(flat.end(), {point[0] + 3.75F, point[1], 0.0F});
    const std::vector<double> times{11.5, 14.5, 15.5};
    std::vector<float> graph_moved, direct_moved;
    if (executable != nullptr &&
        support::cuda_ok(log,
                         "write the new points",
                         cudaMemcpyAsync(device.points.data(),
                                         flat.data(),
                                         flat.size() * sizeof(float),
                                         cudaMemcpyHostToDevice,
                                         stream)) &&
        support::cuda_ok(log,
                         "write the new times",
                         cudaMemcpyAsync(device.times_s.data(),
                                         times.data(),
                                         times.size() * sizeof(double),
                                         cudaMemcpyHostToDevice,
                                         stream)) &&
        support::cuda_ok(log, "synchronize the new data", cudaStreamSynchronize(stream)) &&
        support::cuda_ok(log, "launch again", cudaGraphLaunch(executable, stream)) &&
        support::download(log, replayed, values, stream, graph_moved) &&
        log.status_ok("direct sample of the new data", call(direct)) &&
        support::download(log, direct, values, stream, direct_moved)) {
      support::same_floats(log,
                           "graph replay on new device data vs a direct call",
                           graph_moved,
                           direct_moved);
      std::int64_t changed = 0;
      for (std::size_t i = 0; i < values; ++i)
        changed += std::memcmp(&graph_moved[i], &graph_first[i], sizeof(float)) != 0 ? 1 : 0;
      log.at_least("values the new data changes (the replay is not a stale copy)",
                   static_cast<double>(changed),
                   1.0);
    }
    log.equal("allocator calls during sample (direct and captured)", counter.allocations(), 0);
    log.equal("deallocator calls during sample", counter.deallocations(), 0);
    if (executable != nullptr) cudaGraphExecDestroy(executable);
    cudaGraphDestroy(graph);
    return log.finish();
  }

  // ---- Edges ----

  int edges() {
    CheckLog log("wake.film.edges");
    FilmFixture fixture;
    if (!fixture.start(log, plugin_ocean, plugin_wake)) return log.finish();
    BaseSea* sea = fixture.sea(log, {kCurrent, 8.0});
    if (sea == nullptr) return log.finish();
    const ReferenceVessel& h = hobart8();
    Ship ship(kHull, h.length_m, h.beam_m, h.draft_m, straight_track(8.0, 0.0, kCurrent, 0.0, 0.0));
    FakeTimeline timeline(kPulses);
    const std::array<double, 2> stern = ship.stern(kT);
    // A lattice from 40 m ahead of the stern to 1200 m behind it, +-150 m across.
    ScenePoints lattice;
    lattice.anchor_x = std::round(stern[0]);
    lattice.anchor_y = std::round(stern[1]);
    for (int j = 0; j <= 15; ++j)
      for (int i = 0; i <= 31; ++i)
        lattice.offsets.push_back(
            {static_cast<float>(40.0 - 40.0 * i), static_cast<float>(-150.0 + 20.0 * j)});
    FilmParams all;
    all.bubbles = true;
    all.foam = true;
    all.max_age_s = 300.0;
    all.fade_threshold_db = 0.0;
    VesselOverrides entry;
    entry.mesh_id = kHull;
    entry.bubble_source_m = 1e-3 * kSqrtTwoPi * rule_width(h.length_m, h.beam_m, 8.0).sigma0_m;
    all.vessels = {entry};

    {  // No vessel.
      FilmParams none = all;
      none.vessels.clear();
      Wake wake;
      std::vector<float> out;
      if (!fixture.ready(log, wake, *sea, film_yaml(none), {}, &timeline) ||
          !sample_at(log, *wake.environment, fixture.runtime, kFilmBits, lattice, kT, out))
        return log.finish();
      std::int64_t bad = 0;
      for (const float value : out) bad += wake_test::positive_zero(value) ? 0 : 1;
      log.equal("no vessel: film, bubble and foam values that are not +0.0f", bad, 0);
    }
    {  // Bubbles off.
      FilmParams some = all;
      some.bubbles = false;
      some.vessels.clear();
      Wake wake;
      std::vector<float> out;
      if (!fixture.ready(log, wake, *sea, film_yaml(some), {ship.mesh.get()}, &timeline) ||
          !sample_at(log, *wake.environment, fixture.runtime, kFilmBits, lattice, kT, out))
        return log.finish();
      std::int64_t bad = 0, film = 0, foam_points = 0;
      for (std::size_t i = 0; i < lattice.size(); ++i) {
        bad += wake_test::positive_zero(out[3 * i + 1]) ? 0 : 1;
        film += out[3 * i] > 0.0F ? 1 : 0;
        foam_points += out[3 * i + 2] > 0.0F ? 1 : 0;
      }
      log.equal("bubbles off: bubble values that are not +0.0f", bad, 0);
      log.at_least("film values > 0", static_cast<double>(film), 1.0);
      log.at_least("foam values > 0", static_cast<double>(foam_points), 1.0);
    }

    Wake wake;
    Reserve reserve;
    reserve.max_points = 8192;  // the grid() check samples the 161 x 31 grid's points in one call
    // The consumer samples up to 2 s on either side of the run span.
    reserve.time_before_s = 2.0;
    reserve.time_after_s = 2.0;
    if (!fixture.ready(log, wake, *sea, film_yaml(all), {ship.mesh.get()}, &timeline, reserve))
      return log.finish();
    const curf::IEnvironmentModel& model = *wake.environment;
    std::vector<float> plain;
    if (!sample_at(log, model, fixture.runtime, kFilmBits, lattice, kT, plain)) return log.finish();
    {  // The band limit does not reach the film fields.
      curf::EnvSampleOptions limited;
      limited.k_max_rad_m = 0.35;
      std::vector<float> out;
      if (!sample_at(log, model, fixture.runtime, kFilmBits, lattice, kT, out, limited))
        return log.finish();
      support::same_floats(log,
                           "film, bubble and foam fields at k_max 0.35 vs unlimited",
                           out,
                           plain);
    }
    const std::uint32_t base_fields = sea->environment->fields();
    const int base_columns = wake_test::mask_columns(base_fields);
    const int all_columns = wake_test::mask_columns(base_fields | kFilmBits);
    const auto base_and_wake = [&](double t, const std::string& what, bool expect_nan) {
      std::vector<float> both, base;
      if (!sample_at(log, model, fixture.runtime, base_fields | kFilmBits, lattice, t, both) ||
          !sample_at(log, *sea->environment, fixture.runtime, base_fields, lattice, t, base))
        return;
      std::int64_t differing = 0, bad = 0;
      for (std::size_t i = 0; i < lattice.size(); ++i) {
        differing += std::memcmp(&both[i * all_columns],
                                 &base[i * base_columns],
                                 static_cast<std::size_t>(base_columns) * sizeof(float)) != 0
                         ? 1
                         : 0;
        for (int c = base_columns; c < all_columns; ++c) {
          const float value = both[i * all_columns + c];
          bad += (expect_nan ? std::isnan(value) : std::isfinite(value)) ? 0 : 1;
        }
      }
      log.equal(what + ": rows whose base columns differ from the base sea (bytes)", differing, 0);
      log.equal(what + (expect_nan ? ": film, bubble and foam values that are not NaN"
                                   : ": film, bubble and foam values not finite"),
                bad,
                0);
    };
    base_and_wake(kT, "base fields with the film, bubble and foam fields", false);
    // The fields answer in the run span [10, 16 + receive span] s widened by the declared 2 s
    // reach where the track covers it (this track covers all time), and NaN beyond.
    base_and_wake(8.5, "t = 8.5 s, 1.5 s before the run span", false);
    base_and_wake(17.5, "t = 17.5 s, 1.5 s after the run span", false);
    base_and_wake(21.5, "t = 21.5 s, beyond the margin after the run span", true);
    base_and_wake(4.5, "t = 4.5 s, beyond the margin before the run span", true);
    {  // No declared reach: the run span alone; a later reservation that declares one widens
       // the window to the same fields as a wake reserved with it from the start.
      Wake narrow;
      Reserve span_only = reserve;
      span_only.time_before_s = 0.0;
      span_only.time_after_s = 0.0;
      if (!fixture
               .ready(log, narrow, *sea, film_yaml(all), {ship.mesh.get()}, &timeline, span_only))
        return log.finish();
      // Before the later reservation the window's tables differ from the wide wake's (their
      // section layout follows the window), so only after it are the values compared.
      const auto compare = [&](double t, const std::string& what, bool expect_nan, bool same) {
        std::vector<float> narrow_out, wide_out;
        if (!sample_at(log,
                       *narrow.environment,
                       fixture.runtime,
                       kFilmBits,
                       lattice,
                       t,
                       narrow_out) ||
            !sample_at(log, model, fixture.runtime, kFilmBits, lattice, t, wide_out))
          return;
        std::int64_t bad = 0, differing = 0;
        for (std::size_t i = 0; i < narrow_out.size() && i < wide_out.size(); ++i) {
          bad += (expect_nan ? std::isnan(narrow_out[i]) : std::isfinite(narrow_out[i])) ? 0 : 1;
          if (!expect_nan && narrow_out[i] != wide_out[i]) ++differing;
        }
        log.equal(what + (expect_nan ? ": values that are not NaN" : ": values not finite"),
                  bad,
                  0);
        if (same)
          log.equal(what + ": values that differ from the wake reserved with the reach",
                    differing,
                    0);
      };
      compare(kT, "no reach, inside the run span", false, false);
      compare(9.5, "no reach, t = 9.5 s before the run span", true, false);
      compare(16.75, "no reach, t = 16.75 s after the run span", true, false);
      log.status_ok(
          "a later reservation declares the 2 s reach",
          narrow.environment->reserve_samples(reserve.capacity(narrow.environment->fields()),
                                              fixture.runtime.context()));
      compare(kT, "grown reach, inside the run span", false, true);
      compare(8.5, "grown reach, t = 8.5 s", false, true);
      compare(17.5, "grown reach, t = 17.5 s", false, true);
      compare(4.5, "grown reach, t = 4.5 s beyond it", true, false);
    }
    {  // A track that ends inside the margin cuts it: [-291, 17] s with a 300 s history.
      const TrackFunction whole = straight_track(8.0, 0.0, kCurrent, 0.0, 0.0);
      Ship bounded(kHull, h.length_m, h.beam_m, h.draft_m, [whole](double t) {
        if (t >= -291.0 && t <= 17.0) return whole(t);
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return TrackState{nan, nan, nan, nan, nan, nan};
      });
      Wake cut;
      if (!fixture.ready(log, cut, *sea, film_yaml(all), {bounded.mesh.get()}, &timeline, reserve))
        return log.finish();
      const auto finite_at = [&](double t, const std::string& what, bool expect_nan) {
        std::vector<float> out;
        if (!sample_at(log, *cut.environment, fixture.runtime, kFilmBits, lattice, t, out)) return;
        std::int64_t bad = 0;
        for (const float value : out)
          bad += (expect_nan ? std::isnan(value) : std::isfinite(value)) ? 0 : 1;
        log.equal("a track over [-291, 17] s, " + what +
                      (expect_nan ? ": values that are not NaN" : ": values not finite"),
                  bad,
                  0);
      };
      // The table reaches two 0.125 s nodes past each end of the window. After the span the
      // window ends two nodes before the track's last, 16.75 s; before it, its history
      // (300 s) starts two nodes after the track's first, -291 s: the window is
      // [9.25, 16.75] s.
      finite_at(kT, "inside the run span", false);
      finite_at(9.5, "t = 9.5 s, inside the cut margin", false);
      finite_at(9.25, "t = 9.25 s, the cut margin's start", false);
      finite_at(9.1, "t = 9.1 s, before the cut margin", true);
      finite_at(16.4, "t = 16.4 s, inside the cut margin", false);
      finite_at(16.75, "t = 16.75 s, the cut margin's end", false);
      finite_at(16.9, "t = 16.9 s, after the cut margin", true);

      // A reach the track covers (0.75 s: the window starts at 9.25 s, uncut) and then one it
      // cuts (2 s): the larger reach keeps the sample at 9.25 s.
      {
        Reserve covered_reach = reserve;
        covered_reach.time_before_s = 0.75;
        covered_reach.time_after_s = 0.0;
        Wake growing;
        if (!fixture.ready(log,
                           growing,
                           *sea,
                           film_yaml(all),
                           {bounded.mesh.get()},
                           &timeline,
                           covered_reach))
          return log.finish();
        const auto at_start = [&](const std::string& what) {
          std::vector<float> out;
          if (!sample_at(log, *growing.environment, fixture.runtime, kFilmBits, lattice, 9.25, out))
            return;
          std::int64_t bad = 0;
          for (const float value : out) bad += std::isfinite(value) ? 0 : 1;
          log.equal("a track over [-291, 17] s, t = 9.25 s, " + what + ": values not finite",
                    bad,
                    0);
        };
        at_start("a 0.75 s reach");
        log.status_ok(
            "the reach grows to 2 s",
            growing.environment->reserve_samples(reserve.capacity(growing.environment->fields()),
                                                 fixture.runtime.context()));
        at_start("grown to a 2 s reach");
      }

      // The cut is the bounded vessel's alone: a second vessel, 100 m to the side on a track
      // over all time, keeps its 2 s margin, and outside the bounded vessel's window the
      // fields are that second vessel's alone, bit for bit.
      Ship free(kHull + 1,
                h.length_m,
                h.beam_m,
                h.draft_m,
                straight_track(8.0, 0.0, kCurrent, 0.0, 100.0));
      FilmParams free_only = all;
      free_only.vessels.clear();
      Wake both, single;
      if (!fixture.ready(log,
                         both,
                         *sea,
                         film_yaml(all),
                         {bounded.mesh.get(), free.mesh.get()},
                         &timeline,
                         reserve) ||
          !fixture.ready(log,
                         single,
                         *sea,
                         film_yaml(free_only),
                         {free.mesh.get()},
                         &timeline,
                         reserve))
        return log.finish();
      const auto same_as_single = [&](double t, const std::string& what) {
        std::vector<float> with_both, alone;
        if (!sample_at(log, *both.environment, fixture.runtime, kFilmBits, lattice, t, with_both) ||
            !sample_at(log, *single.environment, fixture.runtime, kFilmBits, lattice, t, alone))
          return;
        std::int64_t differing = 0, finite = 0;
        for (std::size_t i = 0; i < alone.size() && i < with_both.size(); ++i) {
          const bool equal =
              with_both[i] == alone[i] || (std::isnan(with_both[i]) && std::isnan(alone[i]));
          differing += equal ? 0 : 1;
          finite += std::isfinite(with_both[i]) ? 1 : 0;
        }
        log.equal("two vessels, " + what + ": values that differ from the second vessel's alone",
                  differing,
                  0);
        log.equal("two vessels, " + what + ": finite values (all of them)",
                  finite,
                  static_cast<std::int64_t>(with_both.size()));
      };
      same_as_single(16.9, "t = 16.9 s, after the bounded vessel's cut margin");
      same_as_single(17.5, "t = 17.5 s, inside the second vessel's margin");
      same_as_single(9.1, "t = 9.1 s, before the bounded vessel's cut margin");
    }
    // A track over all time except [16.8, 17.1] s, and its NaN pose there.
    const TrackFunction straight = straight_track(8.0, 0.0, kCurrent, 0.0, 0.0);
    const auto bounded_track =
        [&](double first_s, double last_s, double gap_first_s, double gap_last_s) -> TrackFunction {
      return [=](double t) {
        if (t >= first_s && t <= last_s && !(t >= gap_first_s && t <= gap_last_s))
          return straight(t);
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return TrackState{nan, nan, nan, nan, nan, nan};
      };
    };
    const auto values_at = [&](const curf::IEnvironmentModel& on,
                               double t,
                               const std::string& what,
                               bool expect_nan) {
      std::vector<float> out;
      if (!sample_at(log, on, fixture.runtime, kFilmBits, lattice, t, out)) return;
      std::int64_t bad = 0;
      for (const float value : out)
        bad += (expect_nan ? std::isnan(value) : std::isfinite(value)) ? 0 : 1;
      log.equal(what + (expect_nan ? ": values that are not NaN" : ": values not finite"), bad, 0);
    };
    {  // A fractional history: a run from 0.5 s with a 0.1 s history and a track from 0 s. A
       // 0.125 s reach starts the window at 0.375 s, uncut; a 0.25 s reach is cut, and its start
       // two nodes past the track's first, 0.35 s, rounds a node early (0.35 - 0.1 is just below
       // 0.25), so it moves up by representable times, not a full node: 0.375 s stays inside.
      FakeTimeline early({0.5, 1.0, 1.5});
      Ship from_zero(kHull,
                     h.length_m,
                     h.beam_m,
                     h.draft_m,
                     bounded_track(0.0, 1.0e6, 1.0e9, 1.0e9));
      FilmParams short_history = all;
      short_history.max_age_s = 0.1;
      Reserve small = reserve;
      small.time_before_s = 0.125;
      small.time_after_s = 0.0;
      Wake fractional;
      if (!fixture.ready(log,
                         fractional,
                         *sea,
                         film_yaml(short_history),
                         {from_zero.mesh.get()},
                         &early,
                         small))
        return log.finish();
      values_at(*fractional.environment,
                0.375,
                "a 0.1 s history, 0.125 s reach, t = 0.375 s",
                false);
      Reserve larger = small;
      larger.time_before_s = 0.25;
      log.status_ok(
          "a 0.1 s history: the reach grows to 0.25 s",
          fractional.environment->reserve_samples(larger.capacity(fractional.environment->fields()),
                                                  fixture.runtime.context()));
      values_at(*fractional.environment,
                0.375,
                "a 0.1 s history, 0.25 s reach, t = 0.375 s",
                false);
      values_at(*fractional.environment, 0.3, "a 0.1 s history, 0.25 s reach, t = 0.3 s", true);
    }
    {  // A gap in the margin ends it there: the run is accepted, the window stops before the gap.
      Ship gapped(kHull, h.length_m, h.beam_m, h.draft_m, bounded_track(-1.0e6, 1.0e6, 16.8, 17.1));
      Wake gap;
      if (!fixture.ready(log, gap, *sea, film_yaml(all), {gapped.mesh.get()}, &timeline, reserve))
        return log.finish();
      values_at(*gap.environment, kT, "a gap at [16.8, 17.1] s, inside the run span", false);
      values_at(*gap.environment, 18.0, "a gap at [16.8, 17.1] s, t = 18 s past it", true);
    }
    {  // Frozen at 20 s, past the run span: the history reaches the frozen epoch, so a track
       // that ends at 20.25 s still serves the 2 s after the span.
      Ship ending(kHull,
                  h.length_m,
                  h.beam_m,
                  h.draft_m,
                  bounded_track(-1.0e6, 20.25, 1.0e9, 1.0e9));
      FilmParams frozen = all;
      frozen.evaluation = "evaluation: frozen\nfrozen_epoch_gps_ns: " +
                          std::to_string(kCollectionEpochNs + 20000000000LL) + "\n";
      Wake late;
      if (!fixture
               .ready(log, late, *sea, film_yaml(frozen), {ending.mesh.get()}, &timeline, reserve))
        return log.finish();
      values_at(*late.environment, 17.0, "frozen at 20 s, t = 17 s inside the reach", false);
      values_at(*late.environment, 19.0, "frozen at 20 s, t = 19 s beyond the reach", true);
    }
    {  // Frozen just past the run span, at 16.0625 s, with a track that ends where the run's own
       // table does (16.375 s, two nodes past the frozen epoch): a 0.0625 s reach needs no node
       // beyond that table, so the window reaches the frozen epoch.
      Ship ending(kHull,
                  h.length_m,
                  h.beam_m,
                  h.draft_m,
                  bounded_track(-1.0e6, 16.375, 1.0e9, 1.0e9));
      FilmParams frozen = all;
      frozen.evaluation = "evaluation: frozen\nfrozen_epoch_gps_ns: " +
                          std::to_string(kCollectionEpochNs + 16062500000LL) + "\n";
      Reserve short_reach = reserve;
      short_reach.time_before_s = 0.0;
      short_reach.time_after_s = 0.0625;
      Wake late;
      if (!fixture.ready(log,
                         late,
                         *sea,
                         film_yaml(frozen),
                         {ending.mesh.get()},
                         &timeline,
                         short_reach))
        return log.finish();
      values_at(*late.environment, 16.0625, "frozen at 16.0625 s, t = 16.0625 s", false);
      values_at(*late.environment,
                16.125,
                "frozen at 16.0625 s, t = 16.125 s beyond the reach",
                true);
    }
    {  // A reservation refused after the film built its table for a 2 s reach (the Kelvin grids
       // of a huge region do not fit) leaves nothing behind: the retry of the earlier reservation,
       // with no reach, still answers NaN outside the run span.
      FilmParams with_kelvin = all;
      with_kelvin.kelvin = true;
      with_kelvin.evaluation = "kelvin_k_max_rad_m: " + support::yaml_real(kPi / 8.0) + "\n";
      Reserve near;
      near.box[0] = lattice.anchor_x - 1300.0;
      near.box[1] = lattice.anchor_y - 200.0;
      near.box[2] = lattice.anchor_x + 100.0;
      near.box[3] = lattice.anchor_y + 200.0;
      Wake retried;
      if (!fixture.ready(log,
                         retried,
                         *sea,
                         film_yaml(with_kelvin),
                         {ship.mesh.get()},
                         &timeline,
                         near))
        return log.finish();
      Reserve huge = near;
      huge.box[0] = -1.0e7;
      huge.box[1] = -1.0e7;
      huge.box[2] = 1.0e7;
      huge.box[3] = 1.0e7;
      huge.time_before_s = 2.0;
      huge.time_after_s = 2.0;
      log.status_code(
          "a huge region with a 2 s reach is refused",
          retried.environment->reserve_samples(huge.capacity(retried.environment->fields()),
                                               fixture.runtime.context()),
          curf::StatusCode::invalid_argument);
      log.status_ok(
          "the retry of the first reservation",
          retried.environment->reserve_samples(near.capacity(retried.environment->fields()),
                                               fixture.runtime.context()));
      values_at(*retried.environment,
                kT,
                "after a refused reservation, inside the run span",
                false);
      values_at(*retried.environment, 9.5, "after a refused reservation, t = 9.5 s", true);
      values_at(*retried.environment, 16.75, "after a refused reservation, t = 16.75 s", true);
    }
    {  // Contract NaN rows.
      wake_test::Query query;
      query.points.anchor = {lattice.anchor_x, lattice.anchor_y, 0.0};
      for (int i = 0; i < 4; ++i)
        query.points.points.push_back({-50.0F * static_cast<float>(i), 0.0F, 0.0F});
      query.table.times_s = {kT, std::numeric_limits<double>::quiet_NaN()};
      query.table.index = {0, 1, 7, 0};
      query.invalid = {false, true, true, false};
      std::vector<float> out;
      if (log.status_ok("sample with NaN rows",
                        wake_test::sample_into(log,
                                               model,
                                               fixture.runtime,
                                               kFilmBits,
                                               query,
                                               kEpoch,
                                               {},
                                               out))) {
        std::int64_t bad = 0;
        for (std::size_t i = 0; i < 4; ++i)
          for (int c = 0; c < 3; ++c) {
            const float value = out[3 * i + static_cast<std::size_t>(c)];
            bad += (query.invalid[i] ? std::isnan(value) : std::isfinite(value)) ? 0 : 1;
          }
        log.equal("film, bubble and foam values not NaN on contract NaN rows (finite elsewhere)",
                  bad,
                  0);
      }
    }
    {  // Ranges.
      const float cap = static_cast<float>(cap_modulus());
      std::int64_t bad = 0;
      for (std::size_t i = 0; i < lattice.size(); ++i) {
        const float e = plain[3 * i], b = plain[3 * i + 1], f = plain[3 * i + 2];
        bad += (e >= 0.0F && e <= cap && b >= 0.0F && b <= static_cast<float>(kBetaMax) &&
                f >= 0.0F && f <= 1.0F)
                   ? 0
                   : 1;
      }
      log.equal("rows outside 0 <= E <= E(0.99), 0 <= beta <= 0.64, 0 <= f <= 1", bad, 0);
    }
    {  // grid() against sample() at the same points.
      curf::GridSpec grid{};
      grid.origin[0] = lattice.anchor_x - 1200.0;
      grid.origin[1] = lattice.anchor_y - 60.0;
      grid.spacing[0] = 8.0;
      grid.spacing[1] = 4.0;
      grid.nx = 161;
      grid.ny = 31;
      ScenePoints points;
      points.anchor_x = grid.origin[0];
      points.anchor_y = grid.origin[1];
      for (int j = 0; j < grid.ny; ++j)
        for (int i = 0; i < grid.nx; ++i)
          points.offsets.push_back({static_cast<float>(8.0 * i), static_cast<float>(4.0 * j)});
      std::vector<float> sampled;
      if (!sample_at(log, model, fixture.runtime, kFilmBits, points, kT, sampled))
        return log.finish();
      const std::array<std::pair<std::uint32_t, const char*>, 3> fields{
          {{kFilm, "film elasticity"}, {kBubbles, "bubble fraction"}, {kFoam, "foam coverage"}}};
      for (std::size_t f = 0; f < fields.size(); ++f) {
        const support::EnvironmentField field{static_cast<curf::EnvField>(fields[f].first),
                                              fields[f].second,
                                              1,
                                              {}};
        std::vector<float> gridded;
        if (!support::model_grid(log, model, fixture.runtime, field, grid, kEpoch, kT, gridded))
          continue;
        double top = 0.0, worst = 0.0;
        for (std::size_t i = 0; i < points.size(); ++i)
          top = std::max(top, std::abs(static_cast<double>(sampled[3 * i + f])));
        for (std::size_t i = 0; i < points.size(); ++i)
          worst = support::worst_of(
              worst,
              std::abs(static_cast<double>(gridded[i]) - static_cast<double>(sampled[3 * i + f])));
        log.at_most(std::string("grid() vs sample(), ") + fields[f].second + ", of the maximum",
                    top > 0.0 ? worst / top : worst,
                    1e-5);
      }
    }
    {  // Diagnostics off.
      support::StderrCapture capture;
      capture.begin();
      bool sampled = false;
      {
        CheckLog quiet("wake.film.edges (quiet)");
        Wake other;
        std::vector<float> out;
        sampled =
            fixture.ready(quiet, other, *sea, film_yaml(all), {ship.mesh.get()}, &timeline) &&
            sample_at(quiet, *other.environment, fixture.runtime, kFilmBits, lattice, kT, out);
      }
      const std::string text = capture.end();
      log.is_true("the wake was made, bound, prepared, reserved and sampled", sampled);
      log.is_true("diagnostics off write no diagnostics record",
                  !wake_test::contains(text, "curf.wake.vessels diagnostics"));
    }
    return log.finish();
  }

}  // namespace wake_film_checks
