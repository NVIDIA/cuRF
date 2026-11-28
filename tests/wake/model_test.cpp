// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Model checks of curf.wake.vessels through the built plug-ins' registered factories:
// - pass_through_fields: identity, slots, fields(), the layer's base, no IWaveComponents, a wake
//   over a wake;
// - pass_through_plain, pass_through_band_limited, pass_through_multi_time: sample() with every
//   component off is byte-identical to the base curf.ocean_surface.sea in every base column;
//   the wake columns are +0.0f (NaN on the rows the contract makes NaN);
// - pass_through_grid_moments: grid() and spectral_moments() byte-identical;
// - span: a vessel track that does not cover [first pulse - max_age_s, last pulse] is refused at
//   prepare;
// - bindings: the slots' refusals;
// - region, region_capped, diagnostics_off: the queried-region union over reserve_samples calls
//   through the diagnostics record, and the refusals;
// - base_track: each vessel's track is base_kinematics() when its mesh's kinematics implement
//   IBaseKinematics with a non-null base, else mesh_kinematics();
// - capture: sample() under global stream capture has no host step;
// - schema, vessel_overrides: parameters and their refusals.
// Expected values never come from the wake plug-in; the base sea's own outputs are the
// reference of the pass-through. Usage:
//   curf_wake_model_test <check> <ocean_surface plug-in> <wake plug-in>

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <curf/simulation/interfaces.hpp>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "wake_support.hpp"

namespace {

  using namespace wake_test;

  std::string plugin_ocean, plugin_wake;

  constexpr std::int64_t kCallEpochNs = kCollectionEpochNs + 250000000;  // calls 0.25 s later
  const std::vector<double> kPulses_s{10.0, 12.0, 14.0, 16.0};           // first 10 s, last 16 s
  constexpr double kMaxAge_s = 30.0;  // the span is [-20 s, 16 s]
  constexpr std::int64_t kHull = 4321;
  constexpr std::int64_t kSecondHull = 4322;
  constexpr std::int64_t kMaxPoints = 64;
  constexpr std::int32_t kMaxTimes = 8;

  // The span and base_track checks: covering tracks reach 1 s beyond the span on both sides;
  // short ones miss it by 2 s at one end. The model may widen the span by at most 0.5 s on each
  // side.
  const Track kCovering{-21.0, 17.0};
  const Track kLateStart{-18.0, 17.0};
  const Track kEarlyEnd{-21.0, 14.0};
  const Track kPulsesOnly{5.0, 17.0};

  // The base sea: the smallest curf.ocean_surface.sea that has every field (choppy, so the
  // displacement, Jacobian and divergence are not trivial; a wind override; one automatic
  // cascade over a 64 m region; no second order).
  std::string sea_yaml() {
    return "epoch_gps_ns: 1300000000000000000\n"
           "seed: 7\n"
           "sea_state: 3\n"
           "direction_deg: 30.0\n"
           "current_mps: [0.25, -0.125]\n"
           "choppiness: 1.0\n"
           "mean_level_m: 0.0\n"
           "overrides: {wind_speed_mps: 8.0}\n"
           "region: {center_m: [0.0, 0.0], extent_m: [64.0, 64.0], spacing_m: 1.0}\n"
           "cascade: []\n"
           "second_order: {enabled: false, rank: 8}\n";
  }

  struct Fixture {
    Plugins plugins;
    support::ModelRuntime runtime;
    CompleteContext context;
    support::CreatedModel sea;
    curf::IEnvironmentModel* base = nullptr;
    FakeTimeline timeline{kPulses_s};
    FakeKinematics all_time{11, Track{}};
    FakeMesh hull{kHull, &all_time};

    bool start(CheckLog& log) {
      if (!plugins.load(log, plugin_ocean) || !plugins.load(log, plugin_wake) ||
          !runtime.create(log) || !create(log, plugins, kOceanSea, sea_yaml(), sea))
        return false;
      base = sea.environment();
      return log.is_true("the base sea is an IEnvironmentModel", base != nullptr) &&
             log.status_ok("prepare the base sea", base->prepare(context.run(runtime))) &&
             runtime.lease_workspace(log, *base) &&
             support::reserve_samples(log, *base, runtime, {kMaxPoints, kMaxTimes, base->fields()});
    }

    curf::Status prepare(Wake& wake) { return wake.environment->prepare(context.run(runtime)); }

    // Create, bind (sea = the base unless given), prepare, lease, reserve the sample capacity.
    bool ready(CheckLog& log,
               Wake& wake,
               const WakeParams& params,
               const std::vector<curf::IModel*>& vessels,
               curf::IModel* over = nullptr) {
      curf::IModel* sea_model = over != nullptr ? over : sea.handle.object;
      return wake.create(log, plugins, params) &&
             log.status_ok("bind the wake", wake.bind(plugins, sea_model, vessels, &timeline)) &&
             log.status_ok("prepare the wake", prepare(wake)) &&
             runtime.lease_workspace(log, *wake.environment) &&
             support::reserve_samples(log,
                                      *wake.environment,
                                      runtime,
                                      {kMaxPoints, kMaxTimes, wake.environment->fields()});
    }
  };

  // ---- Queries ----

  // 24 points on a 6 x 4 lattice about an f64 anchor, at the given table times.
  Query lattice(const std::vector<double>& table_s) {
    Query query;
    query.points.anchor = {100.5, -50.25, 0.0};
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 4; ++j)
        query.points.points.push_back({-30.0F + 12.5F * i, -20.0F + 13.25F * j, 0.0F});
    for (const double t : table_s) query.table.times_s.push_back(t);
    const std::uint32_t m = static_cast<std::uint32_t>(table_s.size());
    for (std::size_t p = 0; p < query.points.points.size(); ++p)
      query.table.index.push_back(static_cast<std::uint32_t>(p) % m);
    query.invalid.assign(query.points.points.size(), false);
    return query;
  }

  Query plain_query() { return lattice({0.375}); }

  // M = 4 with a NaN table time; two more points: one at the NaN time, one with index 9 >= M.
  Query multi_time_query() {
    Query query = lattice({0.0, 1.5, 20.25});
    query.table.times_s.push_back(std::numeric_limits<double>::quiet_NaN());
    query.points.points.push_back({3.5F, -7.25F, 0.0F});
    query.table.index.push_back(3);
    query.invalid.push_back(true);
    query.points.points.push_back({-12.0F, 9.5F, 0.0F});
    query.table.index.push_back(9);
    query.invalid.push_back(true);
    return query;
  }

  // Every row NaN: a nonfinite anchor.
  Query nan_anchor_query() {
    Query query = lattice({0.0, 1.5, 20.25});
    query.points.anchor[0] = std::numeric_limits<double>::quiet_NaN();
    query.invalid.assign(query.points.points.size(), true);
    return query;
  }

  // ---- sample() against the base ----

  // The masks of the sample() checks: each base field, every base field, every field, each wake
  // field, the three wake fields.
  std::vector<std::uint32_t> pass_through_masks(std::uint32_t base_fields) {
    std::vector<std::uint32_t> masks = mask_bits(base_fields);
    masks.push_back(base_fields);
    masks.push_back(base_fields | kWakeBits);
    for (const std::uint32_t bit : mask_bits(kWakeBits)) masks.push_back(bit);
    masks.push_back(kWakeBits);
    return masks;
  }

  void compare_sample(CheckLog& log,
                      Fixture& fixture,
                      const curf::IEnvironmentModel& wake,
                      std::uint32_t mask,
                      const Query& query,
                      const curf::EnvSampleOptions& options,
                      const std::string& label) {
    const curf::Epoch epoch{kCallEpochNs};
    const std::uint32_t base_mask = mask & fixture.base->fields();
    const std::string what = label + " fields " + std::to_string(mask);
    std::vector<float> from_wake, from_base;
    if (!log.status_ok(
            what + ": wake sample",
            sample_into(log, wake, fixture.runtime, mask, query, epoch, options, from_wake)))
      return;
    if (base_mask != 0 && !log.status_ok(what + ": base sample",
                                         sample_into(log,
                                                     *fixture.base,
                                                     fixture.runtime,
                                                     base_mask,
                                                     query,
                                                     epoch,
                                                     options,
                                                     from_base)))
      return;
    const std::size_t columns = static_cast<std::size_t>(mask_columns(mask));
    const std::size_t base_columns = static_cast<std::size_t>(mask_columns(base_mask));
    std::int64_t differing = 0, bad_values = 0;
    for (std::size_t row = 0; row < query.points.points.size(); ++row) {
      if (base_columns > 0 && std::memcmp(&from_wake[row * columns],
                                          &from_base[row * base_columns],
                                          base_columns * sizeof(float)) != 0)
        ++differing;
      for (std::size_t column = base_columns; column < columns; ++column) {
        const float value = from_wake[row * columns + column];
        const bool ok = query.invalid[row] ? std::isnan(value) : positive_zero(value);
        bad_values += ok ? 0 : 1;
      }
    }
    log.equal(what + ": rows whose base columns differ from the base sea (bytes)", differing, 0);
    log.equal(what + ": wake values not +0.0f (valid rows) or NaN (contract NaN rows)",
              bad_values,
              0);
  }

  // Runs `body` on a wake with every component off over the base: with no vessel, and with
  // one hull on an all-time track.
  void each_wake(
      CheckLog& log,
      Fixture& fixture,
      const std::function<void(const curf::IEnvironmentModel&, const std::string&)>& body) {
    {
      Wake wake;
      if (fixture.ready(log, wake, WakeParams{}, {})) body(*wake.environment, "no vessel");
    }
    {
      Wake wake;
      if (fixture.ready(log, wake, WakeParams{}, {&fixture.hull}))
        body(*wake.environment, "one hull");
    }
  }

  int pass_through_sample(const char* name,
                          const std::function<Query()>& make,
                          double k_max,
                          bool nan_anchor) {
    CheckLog log(name);
    Fixture fixture;
    if (!fixture.start(log)) return log.finish();
    curf::EnvSampleOptions options;
    options.k_max_rad_m = k_max;
    each_wake(log, fixture, [&](const curf::IEnvironmentModel& wake, const std::string& label) {
      const Query query = make();
      for (const std::uint32_t mask : pass_through_masks(fixture.base->fields()))
        compare_sample(log, fixture, wake, mask, query, options, label);
      if (nan_anchor)
        for (const std::uint32_t mask : {fixture.base->fields() | kWakeBits, kWakeBits})
          compare_sample(log,
                         fixture,
                         wake,
                         mask,
                         nan_anchor_query(),
                         options,
                         label + ", nonfinite anchor");
    });
    return log.finish();
  }

  // ---- pass_through_fields ----

  int pass_through_fields() {
    CheckLog log("wake.model.pass_through_fields");
    Fixture fixture;
    if (!fixture.start(log)) return log.finish();
    const curf::ModelRegistration* registration = fixture.plugins.registration(kWakeModel);
    if (!log.is_true("curf.wake.vessels is a registered model", registration != nullptr))
      return log.finish();
    log.is_true("registered type name", std::string(registration->info.type_name) == kWakeModel);
    log.is_true("interface IEnvironmentModel 1.0",
                std::string(registration->info.interface_id) == "IEnvironmentModel" &&
                    registration->info.interface_major == 1 &&
                    registration->info.interface_minor == 0);
    log.equal("registered capabilities", registration->info.capabilities, kWakeCapabilities);
    const char* names[3] = {"sea", "vessels", "timeline"};
    const char* interfaces[3] = {"IEnvironmentModel", "IComplexSceneMesh", "ITimeline"};
    const bool repeated[3] = {false, true, false};
    if (log.equal("slot count", registration->model_count, 3)) {
      for (int slot = 0; slot < 3; ++slot) {
        const curf::ModelSlotInfo& info = registration->models[slot];
        log.is_true(std::string("slot ") + std::to_string(slot) + " is " + names[slot] + " (" +
                        interfaces[slot] + " 1.0, repeated " + flag(repeated[slot]) + ")",
                    std::string(info.name) == names[slot] &&
                        std::string(info.interface_id) == interfaces[slot] &&
                        info.interface_major == 1 && info.interface_minor == 0 &&
                        info.required_capabilities == 0 && info.repeated == repeated[slot] &&
                        info.optional == repeated[slot]);
      }
    }

    Wake wake;
    if (!wake.create(log, fixture.plugins, WakeParams{})) return log.finish();
    log.equal("fields() before bind", wake.environment->fields(), 0);
    log.is_true("base_environment() before bind is null",
                wake.layer->base_environment() == nullptr);
    log.is_true("info() is the registration's",
                std::string(wake.environment->info().type_name) == kWakeModel &&
                    wake.environment->info().capabilities == kWakeCapabilities);
    log.is_true("not an IWaveComponents",
                dynamic_cast<curf::IWaveComponents*>(wake.model.handle.object) == nullptr);
    if (!log.status_ok("bind",
                       wake.bind(fixture.plugins,
                                 fixture.sea.handle.object,
                                 {&fixture.hull},
                                 &fixture.timeline)))
      return log.finish();
    // kEnvAmbientSlope whenever the base has a slope.
    log.equal("fields() is the base's | the wake field bits | kEnvAmbientSlope",
              wake.environment->fields(),
              fixture.base->fields() | kWakeBits | curf::kEnvAmbientSlope);
    log.is_true("base_environment() is the bound sea",
                wake.layer->base_environment() == fixture.base);

    // A wake over a wake: its base is the inner wake, its root the sea.
    Wake outer;
    if (outer.create(log, fixture.plugins, WakeParams{}) &&
        log.status_ok(
            "bind a wake over the wake",
            outer.bind(fixture.plugins, wake.model.handle.object, {}, &fixture.timeline))) {
      log.is_true("outer base_environment() is the inner wake",
                  outer.layer->base_environment() == wake.environment);
      log.is_true("root_environment(outer) is the sea",
                  curf::root_environment(outer.environment) == fixture.base);
      log.equal("outer fields()",
                outer.environment->fields(),
                fixture.base->fields() | kWakeBits | curf::kEnvAmbientSlope);
    }
    return log.finish();
  }

  // ---- pass_through_grid_moments ----

  int pass_through_grid_moments() {
    CheckLog log("wake.model.pass_through_grid_moments");
    Fixture fixture;
    if (!fixture.start(log)) return log.finish();
    const curf::Epoch epoch{kCallEpochNs};
    const curf::GridSpec spec{{-10.5, 20.25}, {1.5, 2.0}, 7, 5};
    const double t_s = 3.25;
    const std::size_t cells = 7 * 5;
    const auto grid_of =
        [&](const curf::IEnvironmentModel& model, std::uint32_t bit, std::vector<float>& host) {
          const int k = field_components(bit);
          DeviceArray<float> out;
          if (!out.allocate(log, cells * k)) return curf::failure(curf::StatusCode::internal, "");
          const curf::Status status =
              model.grid(static_cast<curf::EnvField>(bit),
                         spec,
                         epoch,
                         t_s,
                         support::device_view(out.data(), curf::DType::f32, {spec.ny, spec.nx, k}),
                         fixture.runtime.context());
          if (curf::is_ok(status) &&
              !support::download(log, out, cells * k, fixture.runtime.stream(), host))
            return curf::failure(curf::StatusCode::internal, "download");
          return status;
        };
    const auto moments_of = [&](const curf::IEnvironmentModel& model,
                                const curf::SpectralBand& band,
                                std::vector<double>& host) {
      DeviceArray<double> out;
      if (!out.allocate(log, 6)) return curf::failure(curf::StatusCode::internal, "");
      const curf::Status status =
          model.spectral_moments(band,
                                 support::device_view(out.data(), curf::DType::f64, {6}),
                                 fixture.runtime.context());
      host.assign(6, 0.0);
      // Stream-ordered after spectral_moments (the runtime's stream is non-blocking, so a
      // legacy-stream cudaMemcpy would not wait for it), then synchronized.
      const cudaStream_t stream = fixture.runtime.stream();
      if (curf::is_ok(status) &&
          !(support::cuda_ok(
                log,
                "download moments",
                cudaMemcpyAsync(host.data(), out.data(), 48, cudaMemcpyDeviceToHost, stream)) &&
            support::cuda_ok(log, "synchronize the moments", cudaStreamSynchronize(stream))))
        return curf::failure(curf::StatusCode::internal, "download");
      return status;
    };
    each_wake(log, fixture, [&](const curf::IEnvironmentModel& wake, const std::string& label) {
      for (const std::uint32_t bit : mask_bits(fixture.base->fields())) {
        std::vector<float> from_wake, from_base;
        const std::string what = label + ": grid(" + std::to_string(bit) + ")";
        if (log.status_ok(what + " wake", grid_of(wake, bit, from_wake)) &&
            log.status_ok(what + " base", grid_of(*fixture.base, bit, from_base)))
          support::same_floats(log, what, from_wake, from_base);
      }
      for (const std::uint32_t bit : mask_bits(kWakeBits)) {
        std::vector<float> values;
        const std::string what = label + ": grid(" + std::to_string(bit) + ")";
        if (log.status_ok(what, grid_of(wake, bit, values))) {
          std::int64_t nonzero = 0;
          for (const float value : values) nonzero += positive_zero(value) ? 0 : 1;
          log.equal(what + ": values that are not +0.0f", nonzero, 0);
        }
      }
      std::vector<float> unused;
      log.status_code(label + ": grid(wetness), a field neither provides",
                      grid_of(wake, curf::kEnvWetness, unused),
                      curf::StatusCode::invalid_argument);
      for (const curf::SpectralBand band :
           {curf::SpectralBand{0.05, 1.0}, curf::SpectralBand{0.2, 3.0}}) {
        std::vector<double> from_wake, from_base;
        const std::string what = label + ": spectral_moments [" + support::format(band.k_lo_rad_m) +
                                 ", " + support::format(band.k_hi_rad_m) + ")";
        if (log.status_ok(what + " wake", moments_of(wake, band, from_wake)) &&
            log.status_ok(what + " base", moments_of(*fixture.base, band, from_base)))
          log.is_true(what + ": bitwise equal",
                      std::memcmp(from_wake.data(), from_base.data(), 48) == 0);
      }
      std::vector<double> unused_moments;
      const curf::SpectralBand open{0.1, kInfinity};
      log.status_code(label + ": spectral_moments of an unbounded band, as the base",
                      moments_of(wake, open, unused_moments),
                      moments_of(*fixture.base, open, unused_moments).code);
    });
    return log.finish();
  }

  // ---- The span check at prepare ----

  // Create (max_age_s 30), bind the hulls, prepare with stderr captured.
  struct Prepared {
    curf::Status bind{curf::StatusCode::internal, "not run"};
    curf::Status prepare{curf::StatusCode::internal, "not run"};
    std::string stderr_text;
  };

  Prepared prepare_with(CheckLog& log,
                        Fixture& fixture,
                        Wake& wake,
                        const WakeParams& params,
                        const std::vector<curf::IModel*>& vessels) {
    Prepared result;
    if (!wake.create(log, fixture.plugins, params)) return result;
    result.bind = wake.bind(fixture.plugins, fixture.sea.handle.object, vessels, &fixture.timeline);
    if (!curf::is_ok(result.bind)) return result;
    support::StderrCapture capture;
    capture.begin();
    result.prepare = fixture.prepare(wake);
    result.stderr_text = capture.end();
    return result;
  }

  void expect_refused(CheckLog& log,
                      const std::string& what,
                      const Prepared& run,
                      std::int64_t hull) {
    log.status_ok(what + ": bind", run.bind);
    log.status_code(what + ": prepare refused", run.prepare, curf::StatusCode::invalid_argument);
    log.is_true(what + ": the status says the track does not cover the span",
                contains(message_of(run.prepare), "does not cover"),
                message_of(run.prepare));
    log.is_true(what + ": stderr names the vessel (mesh id " + std::to_string(hull) + ")",
                contains(run.stderr_text, "mesh id " + std::to_string(hull)));
  }

  int span() {
    CheckLog log("wake.model.span");
    Fixture fixture;
    if (!fixture.start(log)) return log.finish();
    {
      FakeKinematics track(21, kCovering);
      FakeMesh mesh(kHull, &track);
      Wake wake;
      const Prepared run = prepare_with(log, fixture, wake, WakeParams{}, {&mesh});
      log.status_ok("[-21, 17] covers [-20, 16]: bind", run.bind);
      log.status_ok("[-21, 17] covers [-20, 16]: prepare", run.prepare);
      log.note("pose calls " + std::to_string(track.calls()) + ", earliest " +
               support::format(track.earliest_s()) + " s, latest " +
               support::format(track.latest_s()) + " s (report only)");
    }
    {
      FakeKinematics track(22, kLateStart);
      FakeMesh mesh(kHull, &track);
      Wake wake;
      expect_refused(log,
                     "track from -18 s (history short by 2 s)",
                     prepare_with(log, fixture, wake, WakeParams{}, {&mesh}),
                     kHull);
    }
    {
      FakeKinematics track(23, kEarlyEnd);
      FakeMesh mesh(kHull, &track);
      Wake wake;
      expect_refused(log,
                     "track to 14 s (last pulse missed by 2 s)",
                     prepare_with(log, fixture, wake, WakeParams{}, {&mesh}),
                     kHull);
    }
    {
      FakeKinematics first(24, kCovering), second(25, kLateStart);
      FakeMesh covered(kHull, &first), short_history(kSecondHull, &second);
      Wake wake;
      expect_refused(log,
                     "two vessels, the second short",
                     prepare_with(log, fixture, wake, WakeParams{}, {&covered, &short_history}),
                     kSecondHull);
    }
    return log.finish();
  }

  // ---- Bindings ----

  int bindings() {
    CheckLog log("wake.model.bindings");
    Fixture fixture;
    if (!fixture.start(log)) return log.finish();
    curf::IModel* sea = fixture.sea.handle.object;
    const auto bind_status =
        [&](curf::IModel* sea_model, std::vector<curf::IModel*> vessels, curf::IModel* timeline) {
          Wake wake;
          if (!wake.create(log, fixture.plugins, WakeParams{}))
            return curf::Status{curf::StatusCode::internal, "create"};
          return wake.bind(fixture.plugins, sea_model, vessels, timeline);
        };
    FakeTimeline open_ended(kPulses_s, true);
    log.status_code("an open-ended timeline is refused at bind",
                    bind_status(sea, {&fixture.hull}, &open_ended),
                    curf::StatusCode::invalid_argument);
    log.status_code("no timeline",
                    bind_status(sea, {&fixture.hull}, nullptr),
                    curf::StatusCode::invalid_argument);
    log.status_code("no sea",
                    bind_status(nullptr, {&fixture.hull}, &fixture.timeline),
                    curf::StatusCode::invalid_argument);
    log.status_code("a sea that is not an IEnvironmentModel",
                    bind_status(&fixture.timeline, {&fixture.hull}, &fixture.timeline),
                    curf::StatusCode::invalid_argument);
    log.status_code("a vessel that is not an IRigidMesh",
                    bind_status(sea, {&fixture.all_time}, &fixture.timeline),
                    curf::StatusCode::invalid_argument);
    {
      FakeMesh no_kinematics(kHull, nullptr);
      Wake wake;
      const Prepared run = prepare_with(log, fixture, wake, WakeParams{}, {&no_kinematics});
      log.is_true("a vessel mesh without kinematics is refused at bind or prepare",
                  !curf::is_ok(run.bind) || !curf::is_ok(run.prepare));
    }
    {
      Wake wake;
      if (wake.create(log, fixture.plugins, WakeParams{})) {
        log.status_code("prepare before bind",
                        fixture.prepare(wake),
                        curf::StatusCode::invalid_argument);
        log.status_ok("control: bind",
                      wake.bind(fixture.plugins, sea, {&fixture.hull}, &fixture.timeline));
        log.status_code("a second bind",
                        wake.bind(fixture.plugins, sea, {&fixture.hull}, &fixture.timeline),
                        curf::StatusCode::invalid_argument);
        log.status_ok("control: prepare", fixture.prepare(wake));
      }
    }
    log.status_ok("control: no vessels binds", bind_status(sea, {}, &fixture.timeline));
    return log.finish();
  }

  // ---- Which track ----

  int base_track() {
    CheckLog log("wake.model.base_track");
    Fixture fixture;
    if (!fixture.start(log)) return log.finish();
    {
      FakeKinematics base(31, kCovering);
      FakeSeakeeping outer(32, kPulsesOnly, &base);
      FakeMesh mesh(kHull, &outer);
      Wake wake;
      const Prepared run = prepare_with(log, fixture, wake, WakeParams{}, {&mesh});
      log.status_ok("outer covers only the pulses, its base the span: prepare", run.prepare);
      log.note("pose calls: base " + std::to_string(base.calls()) + ", outer " +
               std::to_string(outer.calls()) + " (report only)");
    }
    {
      FakeKinematics base(33, kPulsesOnly);
      FakeSeakeeping outer(34, kCovering, &base);
      FakeMesh mesh(kHull, &outer);
      Wake wake;
      expect_refused(log,
                     "outer covers the span, its base only the pulses",
                     prepare_with(log, fixture, wake, WakeParams{}, {&mesh}),
                     kHull);
    }
    {
      FakeKinematics plain(35, kPulsesOnly);
      FakeMesh mesh(kHull, &plain);
      Wake wake;
      expect_refused(log,
                     "plain kinematics that cover only the pulses",
                     prepare_with(log, fixture, wake, WakeParams{}, {&mesh}),
                     kHull);
    }
    {
      FakeSeakeeping outer(36, kCovering, nullptr);
      FakeMesh mesh(kHull, &outer);
      Wake wake;
      log.status_ok("IBaseKinematics with a null base falls back to the mesh's kinematics",
                    prepare_with(log, fixture, wake, WakeParams{}, {&mesh}).prepare);
    }
    return log.finish();
  }

  // ---- The queried regions ----

  struct Reserved {
    curf::Status status{curf::StatusCode::internal, "not run"};
    ReserveRecord record;
    std::string stderr_text;
  };

  Reserved reserve(Fixture& fixture, Wake& wake, const curf::EnvSampleCapacity& capacity) {
    Reserved result;
    support::StderrCapture capture;
    capture.begin();
    result.status = wake.environment->reserve_samples(capacity, fixture.runtime.context());
    cudaStreamSynchronize(fixture.runtime.stream());
    result.stderr_text = capture.end();
    result.record = last_reserve_record(result.stderr_text);
    return result;
  }

  void expect_union(CheckLog& log,
                    const std::string& what,
                    const Reserved& run,
                    const double (&low)[2],
                    const double (&high)[2]) {
    log.status_ok(what, run.status);
    log.is_true(what + ": a reserve_samples record", run.record.found);
    log.is_true(what + ": the union is bounded", run.record.bounded);
    for (int axis = 0; axis < 2; ++axis) {
      log.same(what + ": union min[" + std::to_string(axis) + "]",
               run.record.region_min_m[axis],
               low[axis]);
      log.same(what + ": union max[" + std::to_string(axis) + "]",
               run.record.region_max_m[axis],
               high[axis]);
    }
    log.is_true(what + ": max_age_s finite and >= 0",
                std::isfinite(run.record.max_age_s) && run.record.max_age_s >= 0.0,
                support::format(run.record.max_age_s));
  }

  int region() {
    CheckLog log("wake.model.region");
    Fixture fixture;
    if (!fixture.start(log)) return log.finish();
    WakeParams params;
    params.max_age_s.reset();
    params.diagnostics = true;
    Wake wake;
    if (!wake.create(log, fixture.plugins, params) ||
        !log.status_ok("bind",
                       wake.bind(fixture.plugins,
                                 fixture.sea.handle.object,
                                 {&fixture.hull},
                                 &fixture.timeline)) ||
        !log.status_ok("prepare without max_age_s (region not yet known)", fixture.prepare(wake)) ||
        !fixture.runtime.lease_workspace(log, *wake.environment))
      return log.finish();
    const std::uint32_t fields = fixture.base->fields();
    const Reserved unknown = reserve(fixture, wake, {kMaxPoints, kMaxTimes, fields});
    log.status_code("an unknown region without max_age_s is refused",
                    unknown.status,
                    curf::StatusCode::invalid_argument);
    log.is_true("the status names max_age_s",
                contains(message_of(unknown.status), "max_age_s"),
                message_of(unknown.status));

    expect_union(log,
                 "box A",
                 reserve(fixture,
                         wake,
                         capacity_box(kMaxPoints, kMaxTimes, fields, -100.5, -50.25, 20.0, 30.5)),
                 {-100.5, -50.25},
                 {20.0, 30.5});
    expect_union(log,
                 "box B: the union of A and B",
                 reserve(fixture,
                         wake,
                         capacity_box(kMaxPoints, kMaxTimes, fields, -10.0, 40.0, 150.25, 60.0)),
                 {-100.5, -50.25},
                 {150.25, 60.0});
    log.status_code(
        "a half-unbounded box without max_age_s is refused",
        reserve(fixture,
                wake,
                capacity_box(kMaxPoints, kMaxTimes, fields, -kInfinity, 0.0, 10.0, 10.0))
            .status,
        curf::StatusCode::invalid_argument);
    log.status_code("a NaN edge is refused",
                    reserve(fixture,
                            wake,
                            capacity_box(kMaxPoints,
                                         kMaxTimes,
                                         fields,
                                         std::numeric_limits<double>::quiet_NaN(),
                                         0.0,
                                         10.0,
                                         10.0))
                        .status,
                    curf::StatusCode::invalid_argument);
    log.status_code(
        "min > max is refused",
        reserve(fixture, wake, capacity_box(kMaxPoints, kMaxTimes, fields, 5.0, 0.0, 4.0, 10.0))
            .status,
        curf::StatusCode::invalid_argument);
    for (const auto& [what, before_s, after_s] :
         {std::tuple<std::string, double, double>{"a negative time_before_s", -1.0, 0.0},
          {"a NaN time_after_s", 0.0, std::numeric_limits<double>::quiet_NaN()},
          {"an infinite time_before_s", kInfinity, 0.0}}) {
      curf::EnvSampleCapacity capacity =
          capacity_box(kMaxPoints, kMaxTimes, fields, 0.0, 0.0, 10.0, 10.0);
      capacity.time_before_s = before_s;
      capacity.time_after_s = after_s;
      log.status_code(what + " is refused",
                      reserve(fixture, wake, capacity).status,
                      curf::StatusCode::invalid_argument);
    }
    expect_union(
        log,
        "box C inside the union: refused calls changed nothing",
        reserve(fixture, wake, capacity_box(kMaxPoints, kMaxTimes, fields, 0.0, 0.0, 10.0, 10.0)),
        {-100.5, -50.25},
        {150.25, 60.0});
    return log.finish();
  }

  int region_capped() {
    CheckLog log("wake.model.region_capped");
    Fixture fixture;
    if (!fixture.start(log)) return log.finish();
    WakeParams params;
    params.diagnostics = true;
    Wake wake;
    if (!wake.create(log, fixture.plugins, params) ||
        !log.status_ok("bind",
                       wake.bind(fixture.plugins,
                                 fixture.sea.handle.object,
                                 {&fixture.hull},
                                 &fixture.timeline)) ||
        !log.status_ok("prepare", fixture.prepare(wake)) ||
        !fixture.runtime.lease_workspace(log, *wake.environment))
      return log.finish();
    const std::uint32_t fields = fixture.base->fields();
    for (const auto& [what, capacity] :
         {std::pair<std::string, curf::EnvSampleCapacity>{"an unknown region with max_age_s 30",
                                                          {kMaxPoints, kMaxTimes, fields}},
          {"then box A: the union stays unbounded",
           capacity_box(kMaxPoints, kMaxTimes, fields, -100.5, -50.25, 20.0, 30.5)}}) {
      const Reserved run = reserve(fixture, wake, capacity);
      log.status_ok(what, run.status);
      log.is_true(what + ": a reserve_samples record", run.record.found);
      log.is_true(what + ": the union is unbounded (null)",
                  run.record.found && !run.record.bounded);
      log.same(what + ": max_age_s is the cap", run.record.max_age_s, kMaxAge_s);
    }
    log.status_code("a NaN edge is refused with max_age_s too",
                    reserve(fixture,
                            wake,
                            capacity_box(kMaxPoints,
                                         kMaxTimes,
                                         fields,
                                         0.0,
                                         std::numeric_limits<double>::quiet_NaN(),
                                         10.0,
                                         10.0))
                        .status,
                    curf::StatusCode::invalid_argument);
    return log.finish();
  }

  int diagnostics_off() {
    CheckLog log("wake.model.diagnostics_off");
    Fixture fixture;
    if (!fixture.start(log)) return log.finish();
    support::StderrCapture capture;
    capture.begin();
    std::vector<float> host;
    curf::Status sampled{curf::StatusCode::internal, "not run"};
    {
      CheckLog quiet("wake.model.diagnostics_off (captured)");
      Wake wake;
      if (fixture.ready(quiet, wake, WakeParams{}, {&fixture.hull})) {
        sampled = wake.environment->reserve_samples(
            capacity_box(kMaxPoints, kMaxTimes, fixture.base->fields(), -10.0, -10.0, 10.0, 10.0),
            fixture.runtime.context());
        if (curf::is_ok(sampled))
          sampled = sample_into(quiet,
                                *wake.environment,
                                fixture.runtime,
                                fixture.base->fields() | kWakeBits,
                                plain_query(),
                                curf::Epoch{kCallEpochNs},
                                {},
                                host);
      }
    }
    const std::string text = capture.end();
    log.status_ok("the wake was made, bound, prepared, reserved and sampled", sampled);
    log.is_true("diagnostics off write no diagnostics record",
                !contains(text, "curf.wake.vessels diagnostics"));
    return log.finish();
  }

  // ---- Graph capture ----

  int capture() {
    CheckLog log("wake.model.capture");
    Fixture fixture;
    Wake wake;
    if (!fixture.start(log) || !fixture.ready(log, wake, WakeParams{}, {&fixture.hull}))
      return log.finish();
    const curf::IEnvironmentModel& model = *wake.environment;
    const cudaStream_t stream = fixture.runtime.stream();
    const std::uint32_t mask = fixture.base->fields() | kWakeBits;
    const int columns = mask_columns(mask);
    const curf::Epoch epoch{kCallEpochNs};
    const Query query = lattice({0.0, 1.5, 20.25});
    const std::int64_t points = static_cast<std::int64_t>(query.points.points.size());
    const std::size_t values = static_cast<std::size_t>(points) * columns;
    support::DeviceQuery device;
    DeviceArray<float> direct, replayed;
    if (!device.upload_table(log, query.points, query.table, stream) ||
        !direct.allocate(log, values) || !replayed.allocate(log, values))
      return log.finish();
    CountingAllocator counter(fixture.runtime.context().alloc);
    curf::ExecCtx context = fixture.runtime.context();
    context.alloc = &counter;
    const auto call = [&](DeviceArray<float>& output) {
      return model.sample(mask,
                          epoch,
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
    GraphCensus census;
    take_census(graph, census);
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

    // New points and times in the same device buffers: the replay reads them on the device.
    Query moved = lattice({7.0, 8.5, 31.25});
    for (auto& point : moved.points.points) point[0] += 3.75F;
    std::vector<float> flat;
    for (const auto& point : moved.points.points)
      flat.insert(flat.end(), point.begin(), point.end());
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
                                         moved.table.times_s.data(),
                                         moved.table.times_s.size() * sizeof(double),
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

  // ---- Parameters ----

  constexpr char kComponentsOff[] =
      "components: {kelvin: false, film: false, bubbles: false, foam: false}\n";

  std::string every_override(std::int64_t mesh_id) {
    return "{mesh_id: " + std::to_string(mesh_id) +
           ", initial_width_m: 2.0, diffusivity_m2_s: 0.05, entrainment_m_s: 0.01, "
           "film_source_mol_m: 0.000001, film_yield_mol_m2: 0.0005, film_lifetime_s: 1800.0, "
           "bubble_source_m: 0.001, bubble_lifetime_s: 150.0, foam_coverage: 1.0, "
           "foam_width_m: 4.0, foam_lifetime_s: 5.0}";
  }

  int schema() {
    CheckLog log("wake.model.schema");
    Plugins plugins;
    if (!plugins.load(log, plugin_ocean) || !plugins.load(log, plugin_wake)) return log.finish();
    const std::vector<std::pair<std::string, std::string>> accepted{
        {"every default ({})", "{}\n"},
        {"every key",
         "components: {kelvin: true, film: true, bubbles: true, foam: true}\n"
         "max_age_s: 120.0\nevaluation: frozen\nfrozen_epoch_gps_ns: 1300000000000000000\n"
         "vessels: [" +
             every_override(4321) + "]\ndiagnostics: true\n"},
        {"per_pulse, components off, no vessels",
         std::string(kComponentsOff) + "evaluation: per_pulse\nvessels: []\n"},
        {"frozen without an epoch (the run center)", "evaluation: frozen\n"},
        {"a subset of components", "components: {kelvin: false}\n"},
        {"two vessels", "vessels: [{mesh_id: 1}, {mesh_id: 2, foam_coverage: 0.0}]\n"},
    };
    for (const auto& [what, yaml] : accepted) {
      support::CreatedModel model;
      const support::CreateOutcome outcome = plugins.create(kWakeModel, yaml, model);
      log.status_ok(what, outcome.status);
      if (!curf::is_ok(outcome.status)) log.note(outcome.detail());
    }
    const std::vector<std::pair<std::string, std::string>> refused{
        {"seed (the wake has none)", "seed: 7\n"},
        {"an unknown key", "bogus: 1\n"},
        {"an unknown component", "components: {kelvin: true, narrow_v: true}\n"},
        {"a component that is not a boolean", "components: {kelvin: 1}\n"},
        {"components that are not an object", "components: true\n"},
        {"max_age_s 0", "max_age_s: 0.0\n"},
        {"max_age_s negative", "max_age_s: -5.0\n"},
        {"max_age_s .inf (a string)", "max_age_s: .inf\n"},
        {"max_age_s text", "max_age_s: long\n"},
        {"an unknown evaluation", "evaluation: snapshot\n"},
        {"frozen_epoch_gps_ns with per_pulse",
         "evaluation: per_pulse\nfrozen_epoch_gps_ns: 1300000000000000000\n"},
        {"frozen_epoch_gps_ns by default (per_pulse)",
         "frozen_epoch_gps_ns: 1300000000000000000\n"},
        {"frozen_epoch_gps_ns not an integer", "evaluation: frozen\nfrozen_epoch_gps_ns: 1.5\n"},
        {"vessels not a list", "vessels: {mesh_id: 1}\n"},
        {"a vessel without mesh_id", "vessels: [{initial_width_m: 2.0}]\n"},
        {"two vessels with one mesh_id", "vessels: [{mesh_id: 1}, {mesh_id: 1}]\n"},
        {"an unknown vessel key", "vessels: [{mesh_id: 1, kelvin: false}]\n"},
        {"initial_width_m 0", "vessels: [{mesh_id: 1, initial_width_m: 0.0}]\n"},
        {"diffusivity_m2_s negative", "vessels: [{mesh_id: 1, diffusivity_m2_s: -0.01}]\n"},
        {"entrainment_m_s negative", "vessels: [{mesh_id: 1, entrainment_m_s: -0.01}]\n"},
        {"film_source_mol_m negative", "vessels: [{mesh_id: 1, film_source_mol_m: -1.0}]\n"},
        {"film_yield_mol_m2 negative", "vessels: [{mesh_id: 1, film_yield_mol_m2: -1.0}]\n"},
        {"film_lifetime_s 0", "vessels: [{mesh_id: 1, film_lifetime_s: 0.0}]\n"},
        {"bubble_source_m negative", "vessels: [{mesh_id: 1, bubble_source_m: -0.001}]\n"},
        {"bubble_lifetime_s 0", "vessels: [{mesh_id: 1, bubble_lifetime_s: 0.0}]\n"},
        {"foam_coverage above 1", "vessels: [{mesh_id: 1, foam_coverage: 1.5}]\n"},
        {"foam_coverage negative", "vessels: [{mesh_id: 1, foam_coverage: -0.1}]\n"},
        {"foam_width_m 0", "vessels: [{mesh_id: 1, foam_width_m: 0.0}]\n"},
        {"foam_lifetime_s negative", "vessels: [{mesh_id: 1, foam_lifetime_s: -1.0}]\n"},
        {"foam_void_fraction is no vessel key",
         "vessels: [{mesh_id: 1, foam_void_fraction: 0.3}]\n"},
        {"sigma0_m is no vessel key (initial_width_m)", "vessels: [{mesh_id: 1, sigma0_m: 2.0}]\n"},
        {"diagnostics not a boolean", "diagnostics: 1\n"},
    };
    for (const auto& [what, yaml] : refused) {
      support::CreatedModel model;
      const support::CreateOutcome outcome = plugins.create(kWakeModel, yaml, model);
      log.is_true(what + " is refused (schema or factory)",
                  !curf::is_ok(outcome.status),
                  outcome.detail());
    }
    return log.finish();
  }

  int vessel_overrides() {
    CheckLog log("wake.model.vessel_overrides");
    Fixture fixture;
    if (!fixture.start(log)) return log.finish();
    const std::string head = std::string(kComponentsOff) + "max_age_s: 30.0\n";
    {
      Wake wake;
      if (wake.create_yaml(log,
                           fixture.plugins,
                           head + "vessels: [" + every_override(kHull) + "]\n")) {
        log.status_ok("overrides for the bound mesh id: bind",
                      wake.bind(fixture.plugins,
                                fixture.sea.handle.object,
                                {&fixture.hull},
                                &fixture.timeline));
        log.status_ok("overrides for the bound mesh id: prepare", fixture.prepare(wake));
      }
    }
    {
      Wake wake;
      if (wake.create_yaml(log, fixture.plugins, head + "vessels: [{mesh_id: 999}]\n"))
        log.status_code("overrides for a mesh id no bound vessel has",
                        wake.bind(fixture.plugins,
                                  fixture.sea.handle.object,
                                  {&fixture.hull},
                                  &fixture.timeline),
                        curf::StatusCode::invalid_argument);
    }
    {
      FakeMesh twin(kHull, &fixture.all_time);
      Wake wake;
      if (wake.create_yaml(log, fixture.plugins, head + "vessels: [{mesh_id: 4321}]\n"))
        log.status_code("overrides for a mesh id two bound vessels share",
                        wake.bind(fixture.plugins,
                                  fixture.sea.handle.object,
                                  {&fixture.hull, &twin},
                                  &fixture.timeline),
                        curf::StatusCode::invalid_argument);
    }
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  plugin_ocean = argc > 2 ? argv[2] : "";
  plugin_wake = argc > 3 ? argv[3] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"pass_through_fields", pass_through_fields},
      {"pass_through_plain",
       [] {
         return pass_through_sample("wake.model.pass_through_plain", plain_query, kInfinity, false);
       }},
      {"pass_through_band_limited",
       [] {
         return pass_through_sample("wake.model.pass_through_band_limited",
                                    multi_time_query,
                                    0.35,
                                    false);
       }},
      {"pass_through_multi_time",
       [] {
         return pass_through_sample("wake.model.pass_through_multi_time",
                                    multi_time_query,
                                    kInfinity,
                                    true);
       }},
      {"pass_through_grid_moments", pass_through_grid_moments},
      {"span", span},
      {"bindings", bindings},
      {"base_track", base_track},
      {"region", region},
      {"region_capped", region_capped},
      {"diagnostics_off", diagnostics_off},
      {"capture", capture},
      {"schema", schema},
      {"vessel_overrides", vessel_overrides},
  };
  const auto found = checks.find(check);
  if (found == checks.end() || plugin_ocean.empty() || plugin_ocean[0] != '/' ||
      plugin_wake.empty() || plugin_wake[0] != '/') {
    std::cerr << "usage: curf_wake_model_test <check> <absolute ocean_surface plug-in> "
                 "<absolute wake plug-in>\n";
    return 2;
  }
  return found->second();
}
