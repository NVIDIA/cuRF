// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Checks of the ambient-slope field of curf.wake.vessels through the built plug-ins:
// - contract: kEnvAmbientSlope is bit 16, above every other EnvField bit (host only);
// - fields: fields() and the registered capabilities carry the bit exactly when the base has a
//   slope; its two columns (k = 2), and a wrong column count is refused;
// - copy: with Kelvin on, the ambient columns are bitwise the base sea's slope of the same call
//   while the slope columns carry the Kelvin waves; with Kelvin off, ambient slope = slope = the
//   base's; a capacity of the ambient slope alone reserves the base's slope;
// - stacked: over a layer that provides its own ambient slope, the wake copies that and not the
//   layer's slope; a wake over a Kelvin wake copies the inner wake's ambient slope;
// - grid: grid(kEnvAmbientSlope) is the base's slope grid (or the stacked base's ambient grid),
//   while grid(kEnvSlope) carries the Kelvin waves;
// - capture: sample() with the ambient slope under stream capture has no host step and replays
//   bitwise.
// The base sea is curf.ocean_surface.sea (as in model_test.cpp), so the base slope is nonzero
// everywhere. Expected values are the base model's own output for the same call (bitwise copies);
// never the wake plug-in's. Usage:
//   curf_wake_ambient_slope_test <check> <ocean_surface plug-in> <wake plug-in>
// Exit codes: 0 pass, 1 fail, 2 usage.

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "ambient_slope_support.hpp"

namespace {

  using namespace wake_ambient_slope;

  std::string plugin_ocean, plugin_wake;

  constexpr std::uint32_t kAmbient = curf::kEnvAmbientSlope;
  constexpr std::uint32_t kSlope = curf::kEnvSlope;
  constexpr std::uint32_t kAll = kBaseSeaBits | kWakeBits | kAmbient;  // a Kelvin wake's fields()
  // Kelvin-on premise: the Kelvin waves change the slope on at least this share of the valid rows.
  constexpr double kKelvinShare = 0.9;
  constexpr double kKelvinSlope = 1e-4;  // and by at least this much somewhere

  const std::vector<std::uint32_t> kMasks{
      kAll,
      kAmbient,
      kSlope | kAmbient,
      static_cast<std::uint32_t>(curf::kEnvElevation) | kAmbient};

  // The base mask a wake samples for `mask` when its base lacks the ambient slope.
  std::uint32_t base_mask_of(std::uint32_t mask, std::uint32_t base_fields) {
    std::uint32_t base = mask & base_fields;
    if ((mask & kAmbient) != 0 && (base_fields & kAmbient) == 0) base |= kSlope;
    return base;
  }

  std::string hex(std::uint32_t mask) {
    char text[16];
    std::snprintf(text, sizeof(text), "0x%05x", mask);
    return text;
  }

  // Ambient columns of `wake` for `mask` against the slope columns of `base` for its base mask.
  void expect_copy(CheckLog& log,
                   const std::string& what,
                   const SamplePlan& plan,
                   const std::vector<float>& wake,
                   std::uint32_t mask,
                   const std::vector<float>& base,
                   std::uint32_t base_mask,
                   std::uint32_t base_bit) {
    const ColumnMatch m = match_columns(plan,
                                        wake,
                                        columns_of(mask),
                                        first_column(mask, kAmbient),
                                        base,
                                        columns_of(base_mask),
                                        first_column(base_mask, base_bit),
                                        2);
    log.at_least(what + ": valid rows compared", static_cast<double>(m.valid_rows), 100.0);
    log.equal(what + ": valid rows whose ambient columns differ in bytes from the base's",
              m.differing_rows,
              0);
    log.equal(what + ": contract-NaN rows whose ambient columns are not NaN", m.non_nan_rows, 0);
  }

  // Kelvin-on premise: the Kelvin waves are in the wake's slope (it differs from the reference
  // slope).
  void expect_kelvin(CheckLog& log,
                     const std::string& what,
                     const SamplePlan& plan,
                     const std::vector<float>& wake,
                     std::uint32_t mask,
                     const std::vector<float>& base,
                     std::uint32_t base_mask) {
    const Separation s = separation(plan,
                                    wake,
                                    columns_of(mask),
                                    first_column(mask, kSlope),
                                    base,
                                    columns_of(base_mask),
                                    first_column(base_mask, kSlope),
                                    2);
    log.at_least(
        what +
            ": premise, share of valid rows whose slope differs from the base's (Kelvin present)",
        static_cast<double>(s.differing_rows) /
            std::max<double>(1.0, static_cast<double>(s.valid_rows)),
        kKelvinShare);
    log.at_least(what + ": premise, max |slope - base slope|", s.max_abs, kKelvinSlope);
  }

  // ======================= The contract bit =======================

  static_assert(curf::kEnvAmbientSlope == (1u << 16));

  int contract() {
    CheckLog log("wake.ambient_slope.contract");
    constexpr std::uint32_t below =
        curf::kEnvElevation | curf::kEnvSlope | curf::kEnvOrbitalVelocity | curf::kEnvWetness |
        curf::kEnvWindVelocity | curf::kEnvRainRate | curf::kEnvDisplacement | curf::kEnvJacobian |
        curf::kEnvVelocityDivergence | curf::kEnvLandCover | curf::kEnvCanopy |
        curf::kEnvSoilRoughness | curf::kEnvRowDirection | curf::kEnvFilmElasticity |
        curf::kEnvBubbleFraction | curf::kEnvFoamCoverage;
    log.equal("kEnvAmbientSlope is 1 << 16", curf::kEnvAmbientSlope, 1u << 16);
    log.equal("the other bits are 0 to 15", below, (1u << 16) - 1u);
    log.equal("kEnvAmbientSlope overlaps no other bit", below & curf::kEnvAmbientSlope, 0);
    log.equal("it is the highest bit: its columns come last in a sample (ascending bit order)",
              static_cast<std::int64_t>(curf::kEnvAmbientSlope > below),
              1);
    return log.finish();
  }

  // ======================= fields() and the width =======================

  int fields() {
    CheckLog log("wake.ambient_slope.fields");
    Ship ship = wigley_ship();
    const SamplePlan plan = kelvin_plan(ship);
    const auto n = static_cast<std::int64_t>(plan.points.size());
    Fixture f;
    if (!f.start(log, plugin_ocean, plugin_wake, n)) return log.finish();
    FakeTimeline timeline(kPulses);

    // The registered capabilities.
    const curf::ModelRegistration* registration = f.scenario.plugins.registration(kWakeModel);
    if (log.is_true("curf.wake.vessels is registered", registration != nullptr))
      log.equal("registered capabilities: the wake field capabilities and kEnvAmbientSlope",
                registration->info.capabilities,
                kWakeCapabilities | kAmbient);

    // Over the ocean sea, which has a slope.
    Wake wake;
    if (!wake.create_yaml(log, f.scenario.plugins, kelvin_yaml(kelvin_params(), {ship.mesh.get()})))
      return log.finish();
    log.equal("fields() before bind", wake.environment->fields(), 0);
    if (!log.status_ok(
            "bind over the ocean sea",
            wake.bind(f.scenario.plugins, f.ocean.handle.object, {ship.mesh.get()}, &timeline)))
      return log.finish();
    log.equal("premise: the ocean sea has a slope and no ambient slope (a plain sea)",
              f.sea->fields() & (kSlope | kAmbient),
              kSlope);
    log.equal("fields() over the ocean sea: the base's, the wake's and kEnvAmbientSlope",
              wake.environment->fields(),
              f.sea->fields() | kWakeBits | kAmbient);

    // Over a base without a slope (FakeSea: elevation only), every component off.
    {
      FakeSea flat;
      Wake plain;
      if (plain.create(log, f.scenario.plugins, WakeParams{}) &&
          log.status_ok("bind over a sea without a slope",
                        plain.bind(f.scenario.plugins, &flat, {}, &timeline)))
        log.equal("fields() over a sea without a slope: no kEnvAmbientSlope",
                  plain.environment->fields(),
                  static_cast<std::uint32_t>(curf::kEnvElevation) | kWakeBits);
    }

    // The ambient slope has two columns; a wrong column count is refused.
    const Region region = bounding_region(plan.points, 60.0);
    if (!log.status_ok("prepare",
                       wake.environment->prepare(f.scenario.context.run(f.scenario.runtime))) ||
        !f.scenario.runtime.lease_workspace(log, *wake.environment))
      return log.finish();
    const auto capacity = capacity_box(n + 8,
                                       4,
                                       wake.environment->fields(),
                                       region.min_x,
                                       region.min_y,
                                       region.max_x,
                                       region.max_y);
    if (!log.status_ok("reserve",
                       wake.environment->reserve_samples(capacity, f.scenario.runtime.context())))
      return log.finish();
    std::vector<float> host;
    log.status_ok("sample(kEnvAmbientSlope) into [N, 2]",
                  sample_with_columns(log,
                                      *wake.environment,
                                      f.scenario.runtime,
                                      kAmbient,
                                      plan,
                                      kInfinity,
                                      host,
                                      2));
    for (const int wrong : {1, 3})
      log.status_code("sample(kEnvAmbientSlope) into [N, " + std::to_string(wrong) + "] is refused",
                      sample_with_columns(log,
                                          *wake.environment,
                                          f.scenario.runtime,
                                          kAmbient,
                                          plan,
                                          kInfinity,
                                          host,
                                          wrong),
                      curf::StatusCode::invalid_argument);
    log.status_code(
        "sample(every field) into one column too few (the ambient slope counted as k = 1)",
        sample_with_columns(log,
                            *wake.environment,
                            f.scenario.runtime,
                            kAll,
                            plan,
                            kInfinity,
                            host,
                            columns_of(kAll) - 1),
        curf::StatusCode::invalid_argument);
    log.status_ok("sample(every field) into columns_of = " + std::to_string(columns_of(kAll)),
                  sample_with_columns(log,
                                      *wake.environment,
                                      f.scenario.runtime,
                                      kAll,
                                      plan,
                                      kInfinity,
                                      host));
    return log.finish();
  }

  // ======================= The copy =======================

  int copy() {
    CheckLog log("wake.ambient_slope.copy");
    Ship ship = wigley_ship();
    const SamplePlan plan = kelvin_plan(ship);
    const auto n = static_cast<std::int64_t>(plan.points.size());
    Fixture f;
    if (!f.start(log, plugin_ocean, plugin_wake, n)) return log.finish();
    FakeTimeline timeline(kPulses);
    const Region region = bounding_region(plan.points, 60.0);
    const std::uint32_t sea_fields = f.sea->fields();

    // Kelvin on.
    {
      Wake wake;
      if (!ready_wake(log,
                      f,
                      wake,
                      kelvin_params(),
                      f.ocean.handle.object,
                      {ship.mesh.get()},
                      &timeline,
                      region,
                      n,
                      sea_fields | kWakeBits | kAmbient,
                      "Kelvin on"))
        return log.finish();
      for (const double k_max : {kInfinity, 0.35}) {
        const std::string band = k_max == kInfinity ? "k_max inf" : "k_max 0.35";
        for (const std::uint32_t mask : kMasks) {
          const std::string what = "Kelvin on, " + band + ", mask " + hex(mask);
          const std::uint32_t base_mask = base_mask_of(mask, sea_fields);
          std::vector<float> w, b;
          if (!log.status_ok(what + ": wake sample",
                             sample_with_columns(log,
                                                 *wake.environment,
                                                 f.scenario.runtime,
                                                 mask,
                                                 plan,
                                                 k_max,
                                                 w)) ||
              !log.status_ok(
                  what + ": base sample",
                  sample_with_columns(log, *f.sea, f.scenario.runtime, base_mask, plan, k_max, b)))
            continue;
          expect_copy(log, what, plan, w, mask, b, base_mask, kSlope);
          if ((mask & kSlope) != 0) expect_kelvin(log, what, plan, w, mask, b, base_mask);
        }
      }
      // Report: is the base's slope the same in every mask (so the copy is mask-independent)?
      std::vector<float> all, alone;
      if (curf::is_ok(sample_with_columns(log,
                                          *f.sea,
                                          f.scenario.runtime,
                                          kBaseSeaBits,
                                          plan,
                                          kInfinity,
                                          all)) &&
          curf::is_ok(sample_with_columns(log,
                                          *f.sea,
                                          f.scenario.runtime,
                                          kSlope,
                                          plan,
                                          kInfinity,
                                          alone))) {
        const ColumnMatch m = match_columns(plan,
                                            all,
                                            columns_of(kBaseSeaBits),
                                            first_column(kBaseSeaBits, kSlope),
                                            alone,
                                            2,
                                            0,
                                            2);
        log.note("report: the base's slope in its full mask and alone differ on " +
                 std::to_string(m.differing_rows) + " of " + std::to_string(m.valid_rows) +
                 " valid rows");
      }
    }

    // Kelvin off (every component off): ambient slope = slope = the base's slope.
    {
      Wake wake;
      if (ready_wake(log,
                     f,
                     wake,
                     kelvin_params(false),
                     f.ocean.handle.object,
                     {ship.mesh.get()},
                     &timeline,
                     region,
                     n,
                     sea_fields | kWakeBits | kAmbient,
                     "Kelvin off")) {
        std::vector<float> w, b;
        if (log.status_ok("Kelvin off: wake sample",
                          sample_with_columns(log,
                                              *wake.environment,
                                              f.scenario.runtime,
                                              kAll,
                                              plan,
                                              kInfinity,
                                              w)) &&
            log.status_ok("Kelvin off: base sample",
                          sample_with_columns(log,
                                              *f.sea,
                                              f.scenario.runtime,
                                              kBaseSeaBits,
                                              plan,
                                              kInfinity,
                                              b))) {
          expect_copy(log,
                      "Kelvin off, ambient slope against the base's slope",
                      plan,
                      w,
                      kAll,
                      b,
                      kBaseSeaBits,
                      kSlope);
          const ColumnMatch same = match_columns(plan,
                                                 w,
                                                 columns_of(kAll),
                                                 first_column(kAll, kAmbient),
                                                 w,
                                                 columns_of(kAll),
                                                 first_column(kAll, kSlope),
                                                 2);
          log.equal("Kelvin off: valid rows whose ambient slope differs in bytes from the slope",
                    same.differing_rows,
                    0);
        }
      }
    }

    // A capacity of the ambient slope alone; the base refuses any field it was not reserved for.
    {
      StrictSea strict(f.sea);
      Wake wake;
      if (ready_wake(log,
                     f,
                     wake,
                     kelvin_params(),
                     &strict,
                     {ship.mesh.get()},
                     &timeline,
                     region,
                     n,
                     kAmbient,
                     "ambient slope alone")) {
        log.equal("the base was reserved for its slope", strict.reserved() & kSlope, kSlope);
        log.equal("the base was never asked for an ambient slope", strict.reserved() & kAmbient, 0);
        std::vector<float> w, b;
        if (log.status_ok("sample(kEnvAmbientSlope) after reserving it alone",
                          sample_with_columns(log,
                                              *wake.environment,
                                              f.scenario.runtime,
                                              kAmbient,
                                              plan,
                                              kInfinity,
                                              w)) &&
            log.status_ok(
                "ambient slope alone: base sample",
                sample_with_columns(log, *f.sea, f.scenario.runtime, kSlope, plan, kInfinity, b)))
          expect_copy(log, "ambient slope alone", plan, w, kAmbient, b, kSlope, kSlope);
        log.note("report: fields the base was reserved for " + hex(strict.reserved()) +
                 ", sampled " + hex(strict.sampled()));
      }
    }
    return log.finish();
  }

  // ======================= Stacked bases =======================

  int stacked() {
    CheckLog log("wake.ambient_slope.stacked");
    Ship ship = wigley_ship();
    const SamplePlan plan = kelvin_plan(ship);
    const auto n = static_cast<std::int64_t>(plan.points.size());
    Fixture f;
    if (!f.start(log, plugin_ocean, plugin_wake, n)) return log.finish();
    FakeTimeline timeline(kPulses);
    const Region region = bounding_region(plan.points, 60.0);
    const std::uint32_t sea_fields = f.sea->fields();

    // A layer whose ambient slope (half the sea's slope) is not its slope (the sea's + offset).
    {
      AmbientLayer layer(f.sea);
      const std::uint32_t layer_fields = layer.fields();
      log.equal("premise: the layer provides the sea's fields and kEnvAmbientSlope",
                layer_fields,
                sea_fields | kAmbient);
      if (!support::reserve_samples(log, layer, f.scenario.runtime, {n + 8, 4, layer_fields}))
        return log.finish();
      Wake wake;
      if (ready_wake(log,
                     f,
                     wake,
                     kelvin_params(),
                     &layer,
                     {ship.mesh.get()},
                     &timeline,
                     region,
                     n,
                     layer_fields | kWakeBits,
                     "over the layer")) {
        log.equal("fields() over the layer: the layer's and the wake's",
                  wake.environment->fields(),
                  layer_fields | kWakeBits);
        for (const std::uint32_t mask : kMasks) {
          const std::string what = "over the layer, mask " + hex(mask);
          const std::uint32_t layer_mask = mask & layer_fields;
          std::vector<float> w, l;
          if (!log.status_ok(what + ": wake sample",
                             sample_with_columns(log,
                                                 *wake.environment,
                                                 f.scenario.runtime,
                                                 mask,
                                                 plan,
                                                 kInfinity,
                                                 w)) ||
              !log.status_ok(what + ": layer sample",
                             sample_with_columns(log,
                                                 layer,
                                                 f.scenario.runtime,
                                                 layer_mask,
                                                 plan,
                                                 kInfinity,
                                                 l)))
            continue;
          expect_copy(log,
                      what + " (the layer's ambient slope)",
                      plan,
                      w,
                      mask,
                      l,
                      layer_mask,
                      kAmbient);
          if ((layer_mask & kSlope) != 0) {
            const Separation s = separation(plan,
                                            w,
                                            columns_of(mask),
                                            first_column(mask, kAmbient),
                                            l,
                                            columns_of(layer_mask),
                                            first_column(layer_mask, kSlope),
                                            2);
            log.equal(what +
                          ": valid rows where the ambient slope is not the layer's slope in both "
                          "components",
                      s.separated_rows,
                      s.valid_rows);
            expect_kelvin(log, what, plan, w, mask, l, layer_mask);
          }
        }
      }
    }

    // A wake (every component off, no vessel) over a Kelvin wake over the sea.
    {
      Wake inner;
      if (!ready_wake(log,
                      f,
                      inner,
                      kelvin_params(),
                      f.ocean.handle.object,
                      {ship.mesh.get()},
                      &timeline,
                      region,
                      n,
                      sea_fields | kWakeBits | kAmbient,
                      "inner Kelvin wake"))
        return log.finish();
      Wake outer;
      if (!outer.create(log, f.scenario.plugins, WakeParams{}) ||
          !log.status_ok(
              "bind the outer wake",
              outer.bind(f.scenario.plugins, inner.model.handle.object, {}, &timeline)) ||
          !log.status_ok("prepare the outer wake",
                         outer.environment->prepare(f.scenario.context.run(f.scenario.runtime))) ||
          !f.scenario.runtime.lease_workspace(log, *outer.environment))
        return log.finish();
      log.equal("outer fields(): the inner wake's",
                outer.environment->fields(),
                sea_fields | kWakeBits | kAmbient);
      const auto capacity = capacity_box(n + 8,
                                         4,
                                         outer.environment->fields(),
                                         region.min_x,
                                         region.min_y,
                                         region.max_x,
                                         region.max_y);
      if (!log.status_ok(
              "reserve the outer wake",
              outer.environment->reserve_samples(capacity, f.scenario.runtime.context())))
        return log.finish();
      std::vector<float> o, i, b;
      if (!log.status_ok("outer sample",
                         sample_with_columns(log,
                                             *outer.environment,
                                             f.scenario.runtime,
                                             kAll,
                                             plan,
                                             kInfinity,
                                             o)) ||
          !log.status_ok("inner sample",
                         sample_with_columns(log,
                                             *inner.environment,
                                             f.scenario.runtime,
                                             kAll,
                                             plan,
                                             kInfinity,
                                             i)) ||
          !log.status_ok("sea sample",
                         sample_with_columns(log,
                                             *f.sea,
                                             f.scenario.runtime,
                                             kBaseSeaBits,
                                             plan,
                                             kInfinity,
                                             b)))
        return log.finish();
      expect_copy(log,
                  "outer ambient slope against the inner wake's ambient slope",
                  plan,
                  o,
                  kAll,
                  i,
                  kAll,
                  kAmbient);
      expect_copy(log,
                  "outer ambient slope against the sea's slope",
                  plan,
                  o,
                  kAll,
                  b,
                  kBaseSeaBits,
                  kSlope);
      const ColumnMatch slope = match_columns(plan,
                                              o,
                                              columns_of(kAll),
                                              first_column(kAll, kSlope),
                                              i,
                                              columns_of(kAll),
                                              first_column(kAll, kSlope),
                                              2);
      log.equal("outer slope = inner slope in bytes (pass-through)", slope.differing_rows, 0);
      expect_kelvin(log, "outer", plan, o, kAll, b, kBaseSeaBits);
    }
    return log.finish();
  }

  // ======================= grid() =======================

  int grid() {
    CheckLog log("wake.ambient_slope.grid");
    Ship ship = wigley_ship();
    const SamplePlan plan = kelvin_plan(ship);
    const auto n = static_cast<std::int64_t>(plan.points.size());
    Fixture f;
    if (!f.start(log, plugin_ocean, plugin_wake, n)) return log.finish();
    FakeTimeline timeline(kPulses);
    const Region region = bounding_region(plan.points, 60.0);
    const std::uint32_t sea_fields = f.sea->fields();
    // 40 x 30 nodes at 4 m behind and to port of the ship at kSampleTime, inside the region.
    const auto origin = ship.path->position(kSampleTime);
    const curf::GridSpec spec{{origin[0] - 200.0, origin[1] + 20.0}, {4.0, 4.0}, 40, 30};
    const std::size_t nodes = static_cast<std::size_t>(spec.nx) * spec.ny;

    {
      Wake wake;
      if (!ready_wake(log,
                      f,
                      wake,
                      kelvin_params(),
                      f.ocean.handle.object,
                      {ship.mesh.get()},
                      &timeline,
                      region,
                      n,
                      sea_fields | kWakeBits | kAmbient,
                      "Kelvin on"))
        return log.finish();
      std::vector<float> ambient, slope, sea_slope;
      if (grid_of(log,
                  *wake.environment,
                  f.scenario.runtime,
                  curf::kEnvAmbientSlope,
                  spec,
                  kSampleTime,
                  ambient) &&
          grid_of(log, *f.sea, f.scenario.runtime, curf::kEnvSlope, spec, kSampleTime, sea_slope))
        support::same_floats(
            log,
            "grid(kEnvAmbientSlope) of the wake against grid(kEnvSlope) of the sea",
            ambient,
            sea_slope);
      if (grid_of(log,
                  *wake.environment,
                  f.scenario.runtime,
                  curf::kEnvSlope,
                  spec,
                  kSampleTime,
                  slope) &&
          slope.size() == sea_slope.size()) {
        std::size_t differing = 0;
        for (std::size_t node = 0; node < nodes; ++node)
          differing += (slope[2 * node] != sea_slope[2 * node] ||
                        slope[2 * node + 1] != sea_slope[2 * node + 1])
                           ? 1
                           : 0;
        log.at_least(
            "premise: share of nodes where grid(kEnvSlope) of the wake differs from the sea's "
            "(Kelvin)",
            static_cast<double>(differing) / static_cast<double>(nodes),
            0.5);
      }
    }
    {
      AmbientLayer layer(f.sea);
      if (!support::reserve_samples(log, layer, f.scenario.runtime, {n + 8, 4, layer.fields()}))
        return log.finish();
      Wake wake;
      if (!ready_wake(log,
                      f,
                      wake,
                      kelvin_params(),
                      &layer,
                      {ship.mesh.get()},
                      &timeline,
                      region,
                      n,
                      layer.fields() | kWakeBits,
                      "over the layer"))
        return log.finish();
      std::vector<float> ambient, layer_ambient, layer_slope;
      if (grid_of(log,
                  *wake.environment,
                  f.scenario.runtime,
                  curf::kEnvAmbientSlope,
                  spec,
                  kSampleTime,
                  ambient) &&
          grid_of(log,
                  layer,
                  f.scenario.runtime,
                  curf::kEnvAmbientSlope,
                  spec,
                  kSampleTime,
                  layer_ambient) &&
          grid_of(log,
                  layer,
                  f.scenario.runtime,
                  curf::kEnvSlope,
                  spec,
                  kSampleTime,
                  layer_slope)) {
        support::same_floats(log,
                             "over the layer: grid(kEnvAmbientSlope) against the layer's",
                             ambient,
                             layer_ambient);
        std::size_t separated = 0;
        for (std::size_t node = 0; node < nodes && ambient.size() == 2 * nodes; ++node)
          separated += (ambient[2 * node] != layer_slope[2 * node] &&
                        ambient[2 * node + 1] != layer_slope[2 * node + 1])
                           ? 1
                           : 0;
        log.equal(
            "over the layer: nodes where the ambient grid is not the layer's slope grid in both "
            "components",
            static_cast<std::int64_t>(separated),
            static_cast<std::int64_t>(nodes));
      }
    }
    return log.finish();
  }

  // ======================= Graph capture =======================

  int capture() {
    CheckLog log("wake.ambient_slope.capture");
    Ship ship = wigley_ship();
    const SamplePlan plan = kelvin_plan(ship);
    const auto n = static_cast<std::int64_t>(plan.points.size());
    Fixture f;
    if (!f.start(log, plugin_ocean, plugin_wake, n)) return log.finish();
    FakeTimeline timeline(kPulses);
    const Region region = bounding_region(plan.points, 60.0);
    Wake wake;
    if (!ready_wake(log,
                    f,
                    wake,
                    kelvin_params(),
                    f.ocean.handle.object,
                    {ship.mesh.get()},
                    &timeline,
                    region,
                    n,
                    f.sea->fields() | kWakeBits | kAmbient,
                    "Kelvin on"))
      return log.finish();
    const cudaStream_t stream = f.scenario.runtime.stream();
    Query query;
    const auto& anchor = *plan.anchor;
    query.points.anchor = {anchor[0], anchor[1], 0.0};
    for (const auto& p : plan.points)
      query.points.points.push_back(
          {static_cast<float>(p[0] - anchor[0]), static_cast<float>(p[1] - anchor[1]), 0.0F});
    for (const double t : plan.table_s) query.table.times_s.push_back(t);
    query.table.index = plan.index;
    support::DeviceQuery device;
    if (!device.upload_table(log, query.points, query.table, stream)) return log.finish();
    for (const std::uint32_t mask : {kAll, kAmbient}) {
      const std::string what = "mask " + hex(mask);
      const int columns = columns_of(mask);
      const std::size_t values = static_cast<std::size_t>(n) * columns;
      support::DeviceArray<float> direct, replayed;
      if (!direct.allocate(log, values) || !replayed.allocate(log, values)) return log.finish();
      CountingAllocator counter(f.scenario.runtime.context().alloc);
      curf::ExecCtx context = f.scenario.runtime.context();
      context.alloc = &counter;
      const auto call = [&](support::DeviceArray<float>& output) {
        return wake.environment->sample(
            mask,
            curf::Epoch{kCollectionEpochNs},
            device.points_view(),
            device.anchor_view(),
            device.times_view(),
            device.index_view(),
            curf::EnvSampleOptions{},
            support::device_view(output.data(), curf::DType::f32, {n, columns}),
            context);
      };
      std::vector<float> first, second;
      if (!log.status_ok(what + ": direct sample", call(direct)) ||
          !support::download(log, direct, values, stream, first))
        return log.finish();
      cudaGraph_t graph = nullptr;
      if (!support::cuda_ok(log,
                            what + ": begin capture (global mode)",
                            cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal)))
        return log.finish();
      const std::int64_t allocations = counter.allocations();
      const curf::Status captured = call(replayed);
      const cudaError_t ended = cudaStreamEndCapture(stream, &graph);
      log.status_ok(what + ": sample under global stream capture", captured);
      log.is_true(what + ": end capture", ended == cudaSuccess, cudaGetErrorString(ended));
      if (ended != cudaSuccess || !curf::is_ok(captured) || graph == nullptr) {
        cudaGetLastError();
        if (graph != nullptr) cudaGraphDestroy(graph);
        return log.finish();
      }
      GraphCensus census;
      take_census(graph, census);
      log.is_true(what + ": every graph node inspected", census.inspected);
      log.equal(what + ": host function nodes", census.host_nodes, 0);
      log.equal(what + ": memory allocation or free nodes", census.allocation_nodes, 0);
      log.equal(what + ": copies to or from host memory", census.host_copies, 0);
      log.equal(what + ": allocator calls during capture", counter.allocations() - allocations, 0);
      cudaGraphExec_t executable = nullptr;
      if (support::cuda_ok(log,
                           what + ": instantiate",
                           cudaGraphInstantiate(&executable, graph, 0)) &&
          support::cuda_ok(log,
                           what + ": poison",
                           cudaMemsetAsync(replayed.data(), 0xA5, values * 4, stream)) &&
          support::cuda_ok(log, what + ": launch", cudaGraphLaunch(executable, stream)) &&
          support::download(log, replayed, values, stream, second))
        support::same_floats(log, what + ": replay against the direct call", second, first);
      if (executable != nullptr) cudaGraphExecDestroy(executable);
      cudaGraphDestroy(graph);
    }
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  plugin_ocean = argc > 2 ? argv[2] : "";
  plugin_wake = argc > 3 ? argv[3] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"contract", contract},
      {"fields", fields},
      {"copy", copy},
      {"stacked", stacked},
      {"grid", grid},
      {"capture", capture},
  };
  const auto found = checks.find(check);
  const bool host_only = check == "contract";
  if (found == checks.end() || (!host_only && (plugin_ocean.empty() || plugin_ocean[0] != '/' ||
                                               plugin_wake.empty() || plugin_wake[0] != '/'))) {
    std::cerr << "usage: curf_wake_ambient_slope_test <check> <absolute ocean_surface plug-in> "
                 "<absolute wake plug-in>\n";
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
