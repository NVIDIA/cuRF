// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Unit checks of the wave-components sea and seakeeping through the plug-ins' registered factories:
// - curf.ocean_surface.components (ocean_surface plug-in): sample() and grid() of every field
// against
//   the closed-form linear deep-water sum written here in FP64, the band limit, an empty list as
//   an exactly flat sea, spectral_moments against the discrete sums, and the field mask;
// - curf.simulation.platform.seakeeping (simulation plug-in), inside a Composition: its timeline
// slot
//   binds a built-in test timeline that forwards every call to a real curf.simulation.timeline
//   and, with open_ended: true, reports total_windows() = -1 and an unbounded description;
//   configure (bind) or prepare is refused. The same pipeline with open_ended: false configures
//   and prepares (the control).
// Expected values never come from the plug-ins; they are only measured. Usage:
//   curf_ship_sea_seakeeping_models_test <check> <ocean_surface plug-in> <simulation plug-in>

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <curf/contracts/validation.hpp>
#include <curf/core/constants.hpp>
#include <curf/simulation/conventions.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/composer.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/plugin.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <curf/simulator/runtime/run_context.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <curf/simulator/stage.hpp>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "model_support.hpp"
#include "test_support.hpp"

namespace {

  namespace support = ocean_surface_test;
  using support::CheckLog;
  using support::DeviceArray;

  constexpr char kComponentsModel[] = "curf.ocean_surface.components";
  constexpr char kSeakeepingModel[] = "curf.simulation.platform.seakeeping";
  constexpr char kTimelineModel[] = "curf.simulation.timeline";
  constexpr char kTrackModel[] = "curf.simulation.platform.track";
  constexpr double kNoBand = std::numeric_limits<double>::infinity();

  // The fields the components model provides, and no other.
  constexpr std::uint32_t kComponentsFields = curf::kEnvElevation | curf::kEnvSlope |
                                              curf::kEnvOrbitalVelocity | curf::kEnvDisplacement |
                                              curf::kEnvJacobian | curf::kEnvVelocityDivergence;

  // Field tolerance: |v - v_ref| <= 2^-24 |v_ref| + 1e-6 S, S the
  // field's absolute modal sum (sum of |coefficient| over the contributing components).
  constexpr double kF32Half = 0x1p-24;
  constexpr double kModalRelative = 1e-6;
  // Spectral moments, FP64 sums: |m - m_ref| <= 1e-12 * sum |terms|.
  constexpr double kMomentRelative = 1e-12;

  std::string plugin_ocean, plugin_simulation;

  // ---- The closed form of the components model ----

  struct Component {
    double amplitude_m, direction_deg, omega_rad_s, phase_rad;
    double k() const { return omega_rad_s * omega_rad_s / curf::kStandardGravity; }
    double ux() const { return std::cos(direction_deg * curf::kPi / 180.0); }
    double uy() const { return std::sin(direction_deg * curf::kPi / 180.0); }
  };

  struct Sea {
    std::int64_t epoch_gps_ns = 1400000000000000000;
    double mean_level_m = 0.0;
    std::vector<Component> components;
  };

  std::string yaml_of(const Sea& sea) {
    std::string yaml = "epoch_gps_ns: " + std::to_string(sea.epoch_gps_ns) + "\n";
    yaml += "mean_level_m: " + support::yaml_real(sea.mean_level_m) + "\n";
    yaml += "components: [";
    for (std::size_t i = 0; i < sea.components.size(); ++i) {
      const Component& c = sea.components[i];
      yaml += std::string(i ? ", " : "") + "{amplitude_m: " + support::yaml_real(c.amplitude_m) +
              ", direction_deg: " + support::yaml_real(c.direction_deg) +
              ", angular_frequency_rad_s: " + support::yaml_real(c.omega_rad_s) +
              ", phase_rad: " + support::yaml_real(c.phase_rad) + "}";
    }
    return yaml + "]\n";
  }

  // The fields at absolute point (x, y) and model time t, each with its absolute modal sum.
  struct Fields {
    double value[10]{};  // elevation, slope x/y, u, v, w, displacement x/y, jacobian, divergence
    double scale[10]{};
  };

  Fields closed_form(const Sea& sea, double x, double y, double t, double k_max) {
    Fields out;
    out.value[0] = sea.mean_level_m;
    out.value[8] = 1.0;
    for (const Component& c : sea.components) {
      const double k = c.k();
      if (!(k < k_max)) continue;
      const double kx = k * c.ux(), ky = k * c.uy();
      const double chi = kx * x + ky * y - c.omega_rad_s * t + c.phase_rad;
      const double cs = std::cos(chi), sn = std::sin(chi);
      const double a = c.amplitude_m, aw = a * c.omega_rad_s;
      const double terms[10] = {a * cs,
                                -a * kx * sn,
                                -a * ky * sn,
                                aw * c.ux() * cs,
                                aw * c.uy() * cs,
                                aw * sn,
                                0.0,
                                0.0,
                                0.0,
                                -aw * k * sn};
      const double scales[10] = {a,
                                 a * std::abs(kx),
                                 a * std::abs(ky),
                                 aw * std::abs(c.ux()),
                                 aw * std::abs(c.uy()),
                                 aw,
                                 0.0,
                                 0.0,
                                 0.0,
                                 aw * k};
      for (int i = 0; i < 10; ++i) {
        out.value[i] += terms[i];
        out.scale[i] += scales[i];
      }
    }
    return out;
  }

  // Column ranges of the fields of `mask`, in ascending bit order (interfaces.hpp).
  struct FieldColumns {
    std::uint32_t bit;
    const char* name;
    int first;  // index into Fields::value
    int count;
  };
  constexpr FieldColumns kColumns[] = {
      {curf::kEnvElevation, "elevation", 0, 1},
      {curf::kEnvSlope, "slope", 1, 2},
      {curf::kEnvOrbitalVelocity, "orbital velocity", 3, 3},
      {curf::kEnvDisplacement, "displacement", 6, 2},
      {curf::kEnvJacobian, "jacobian", 8, 1},
      {curf::kEnvVelocityDivergence, "velocity divergence", 9, 1},
  };

  // ---- Plug-ins and created models ----

  class Plugins {
   public:
    Plugins() : loader_(registry_) {}

    bool load(CheckLog& log, const std::string& path) {
      curf::PluginError error{};
      const curf::Status loaded = loader_.load({path.c_str()}, error);
      return log.is_true("load the plug-in " + path, curf::is_ok(loaded), error.message);
    }

    bool find(CheckLog& log, const char* name, curf::RegisteredType& out) const {
      return support::quiet_status_ok(log,
                                      std::string("find ") + name,
                                      registry_.find(name, out)) &&
             log.is_true(std::string(name) + " is a registered model",
                         out.kind == curf::RegisteredKind::model && out.model != nullptr &&
                             out.schema != nullptr);
    }

    // parse_yaml against the registered schema (the composer's normalization), then the factory.
    curf::Status create(const char* name,
                        const std::string& yaml,
                        support::CreatedModel& model,
                        std::string& detail) const {
      model.reset();
      curf::RegisteredType registered{};
      curf::Status status = registry_.find(name, registered);
      if (!curf::is_ok(status)) return status;
      curf::config::Error error{};
      status = curf::config::parse_yaml(*registered.schema,
                                        {yaml.data(), yaml.size()},
                                        model.document,
                                        error);
      if (!curf::is_ok(status)) {
        model.document = nullptr;
        detail = std::string(error.path) + " " + error.message;
        return status;
      }
      return registry_.create_model(name, curf::config::params(*model.document), model.handle);
    }

   private:
    curf::Registry registry_;
    curf::PluginLoader loader_;
  };

  bool create(CheckLog& log,
              const Plugins& plugins,
              const char* name,
              const std::string& yaml,
              support::CreatedModel& model) {
    std::string detail;
    const curf::Status status = plugins.create(name, yaml, model, detail);
    if (!detail.empty()) log.note(std::string(name) + " parameters: " + detail);
    return log.status_ok(std::string("create ") + name, status);
  }

  // A run context with a scene and one clock and phase reference (ID 1 at the epoch), as the
  // pipeline gives every model; the simulation models check for both.
  constexpr std::int64_t kEpochNs = 1300000000000000000;

  struct CompleteContext {
    curf::SceneSnapshot scene{};
    curf::ClockReference clock{1, 0, curf::Epoch{kEpochNs}};
    curf::PhaseReference phase{1, 1, curf::Epoch{kEpochNs}, 0.0};
    curf::PhaseReferenceStore phases{&clock, 1, &phase, 1};

    // A valid empty scene (no instances, no clouds): the descriptors land_clutter's tests use.
    CompleteContext() {
      using curf::Device;
      using curf::DType;
      scene.contract = curf::kSceneSnapshotId;
      scene.scenario_id = 991;
      scene.version = 17;
      scene.instances.instance_id = {nullptr, DType::i64, Device::host, 1, 0, -1, {0}};
      scene.instances.class_id = {nullptr, DType::u16, Device::host, 1, 0, -1, {0}};
      scene.instances.kinematics_entity = {nullptr, DType::u64, Device::host, 1, 0, -1, {0}};
      scene.instances.pose = {nullptr, DType::f64, Device::host, 3, 0, -1, {0, 4, 4}};
      scene.clouds = {nullptr,
                      DType::u8,
                      Device::host,
                      2,
                      0,
                      -1,
                      {0, static_cast<std::int64_t>(sizeof(curf::ScattererCloud))}};
    }
    CompleteContext(const CompleteContext&) = delete;
    CompleteContext& operator=(const CompleteContext&) = delete;

    curf::RunContext run(support::ModelRuntime& runtime) const {
      curf::RunContext context = runtime.run_context();
      context.scene = &scene;
      context.phases = &phases;
      return context;
    }
  };

  // ---- curf.ocean_surface.components ----

  struct OceanFixture {
    Plugins plugins;
    support::ModelRuntime runtime;
    support::CreatedModel model;
    CompleteContext context;
    curf::IEnvironmentModel* sea = nullptr;

    bool start(CheckLog& log, const Sea& definition, std::int64_t max_points = 4096) {
      if (!plugins.load(log, plugin_ocean) || !runtime.create(log) ||
          !create(log, plugins, kComponentsModel, yaml_of(definition), model))
        return false;
      sea = model.environment();
      if (!log.is_true("the model is an IEnvironmentModel", sea != nullptr)) return false;
      return log.status_ok("prepare", sea->prepare(context.run(runtime))) &&
             runtime.lease_workspace(log, *sea) &&
             support::reserve_samples(log, *sea, runtime, {max_points, 8, kComponentsFields});
    }
  };

  Sea one_wave() { return {1400000000000000000, 0.3, {{0.75, 37.0, 0.9, 0.4}}}; }

  Sea three_waves() {
    return {1400000000000000000,
            -0.2,
            {{1.2, 200.0, 0.55, 2.1}, {0.4, -15.0, 1.3, -0.7}, {0.05, 95.0, 2.9, 5.5}}};
  }

  // Points (f32, exact) about an f64 anchor, at three f64 times since the call epoch; the call
  // epoch is 0.25 s after the model epoch. Coordinates up to 5 km and times up to an hour put
  // the phases at 1e3-1e4 rad, so a phase formed in FP32 fails the field bound.
  support::PointQuery query_points(double anchor_x, double anchor_y) {
    support::PointQuery query;
    query.anchor = {anchor_x, anchor_y, 0.0};
    const double times[3] = {0.0, 0.125, 3600.5};
    const float offsets[6][2] = {{0.0F, 0.0F},
                                 {0.5F, -3.25F},
                                 {-17.75F, 4.125F},
                                 {123.5F, -88.0F},
                                 {-1024.0F, 2048.25F},
                                 {7.0F, 7.0F}};
    for (const double t : times) {
      for (const auto& offset : offsets) {
        query.points.push_back({offset[0], offset[1], 0.0F});
        query.times_s.push_back(t);
      }
    }
    return query;
  }

  constexpr std::int64_t kCallLeadNs = 250000000;  // call epoch = model epoch + 0.25 s

  // sample() of every field against the closed form; returns false on any failure.
  bool check_sample(CheckLog& log,
                    OceanFixture& fixture,
                    const Sea& sea,
                    const support::PointQuery& query,
                    double k_max,
                    const std::string& label) {
    std::vector<float> host;
    curf::EnvSampleOptions options;
    options.k_max_rad_m = k_max;
    const curf::Epoch epoch{sea.epoch_gps_ns + kCallLeadNs};
    if (!support::model_sample_mask(log,
                                    *fixture.sea,
                                    fixture.runtime,
                                    kComponentsFields,
                                    query,
                                    epoch,
                                    options,
                                    host))
      return false;
    const int columns = 10;
    double worst_ratio = 0.0;
    bool exact_ok = true;
    for (std::size_t p = 0; p < query.points.size(); ++p) {
      const double x = query.anchor[0] + double(query.points[p][0]);
      const double y = query.anchor[1] + double(query.points[p][1]);
      const double t = double(kCallLeadNs) * 1e-9 + query.times_s[p];
      const Fields ref = closed_form(sea, x, y, t, k_max);
      for (int c = 0; c < columns; ++c) {
        const double measured = host[p * columns + c];
        if (c >= 6 && c <= 8) {  // displacement 0 and Jacobian 1, exactly (no choppiness)
          exact_ok = exact_ok && measured == ref.value[c];
          continue;
        }
        const double bound = kF32Half * std::abs(ref.value[c]) + kModalRelative * ref.scale[c];
        const double error = std::abs(measured - ref.value[c]);
        worst_ratio =
            support::worst_of(worst_ratio, bound > 0 ? error / bound : (error > 0 ? 1e300 : 0));
      }
    }
    const bool exact =
        log.is_true(label + ": displacement exactly 0 and Jacobian exactly 1", exact_ok);
    return log.at_most(label + ": worst |error| / field bound over every field and point",
                       worst_ratio,
                       1.0) &&
           exact;
  }

  int components_fields() {
    CheckLog log("components_fields");
    OceanFixture fixture;
    if (fixture.start(log, one_wave())) {
      log.equal("fields() is elevation|slope|orbital velocity|displacement|jacobian|divergence",
                fixture.sea->fields(),
                kComponentsFields);
      log.equal("info().capabilities carries the same bits",
                fixture.sea->info().capabilities,
                kComponentsFields);
      std::vector<float> host;
      support::PointQuery query = query_points(0.0, 0.0);
      const curf::Status wind = [&] {
        support::DeviceQuery device;
        DeviceArray<float> out;
        if (!device.upload_query(log, query, fixture.runtime.stream()) ||
            !out.allocate(log, 2 * query.points.size()))
          return curf::Status{curf::StatusCode::internal, "setup"};
        return fixture.sea->sample(
            curf::kEnvWindVelocity,
            curf::Epoch{1400000000000000000},
            device.points_view(),
            device.anchor_view(),
            device.times_view(),
            device.index_view(),
            {},
            support::device_view(out.data(), curf::DType::f32, {device.point_count, 2}),
            fixture.runtime.context());
      }();
      log.status_code("sample(wind) is not provided", wind, curf::StatusCode::invalid_argument);
    }
    return log.finish();
  }

  int components_one_wave() {
    CheckLog log("components_one_wave");
    OceanFixture fixture;
    const Sea sea = one_wave();
    if (fixture.start(log, sea)) {
      check_sample(log, fixture, sea, query_points(1234.5, -987.25), kNoBand, "near");
      check_sample(log, fixture, sea, query_points(5000.0, -3000.0), kNoBand, "far");
    }
    return log.finish();
  }

  int components_three_waves() {
    CheckLog log("components_three_waves");
    OceanFixture fixture;
    const Sea sea = three_waves();
    if (fixture.start(log, sea)) {
      check_sample(log, fixture, sea, query_points(1234.5, -987.25), kNoBand, "near");
      check_sample(log, fixture, sea, query_points(5000.0, -3000.0), kNoBand, "far");
    }
    return log.finish();
  }

  int components_band_limit() {
    CheckLog log("components_band_limit");
    OceanFixture fixture;
    const Sea sea = three_waves();
    if (fixture.start(log, sea)) {
      // k = 0.0308, 0.1723, 0.8576 rad/m: 0.5 keeps the first two, 0.1 the first, 0.01 none.
      for (const double k_max : {0.5, 0.1, 0.01}) {
        check_sample(log,
                     fixture,
                     sea,
                     query_points(1234.5, -987.25),
                     k_max,
                     "k_max " + support::format(k_max, 3));
      }
      // A component exactly at k_max is excluded (|k| < k_max contributes).
      check_sample(log,
                   fixture,
                   sea,
                   query_points(1234.5, -987.25),
                   sea.components[1].k(),
                   "k_max at the second component");
    }
    return log.finish();
  }

  int components_flat() {
    CheckLog log("components_flat");
    OceanFixture fixture;
    Sea sea;
    sea.mean_level_m = 0.3;  // not a binary fraction: the f32 rounding is checked
    if (fixture.start(log, sea)) {
      const support::PointQuery query = query_points(5000.0, -3000.0);
      std::vector<float> host;
      if (support::model_sample_mask(log,
                                     *fixture.sea,
                                     fixture.runtime,
                                     kComponentsFields,
                                     query,
                                     curf::Epoch{sea.epoch_gps_ns + kCallLeadNs},
                                     {},
                                     host)) {
        bool ok = true;
        for (std::size_t p = 0; p < query.points.size(); ++p) {
          const float* row = &host[p * 10];
          const float level = static_cast<float>(sea.mean_level_m);
          ok = ok && std::memcmp(&row[0], &level, sizeof(float)) == 0;
          for (int c = 1; c < 10; ++c) ok = ok && row[c] == (c == 8 ? 1.0F : 0.0F);
        }
        log.is_true(
            "empty list: elevation bitwise f32(mean level), every slope, velocity, "
            "displacement and divergence == 0, Jacobian == 1",
            ok);
      }
      DeviceArray<double> moments;
      std::array<double, 6> host_moments{};
      if (moments.allocate(log, 6)) {
        const curf::SpectralBand band{0.0, 1.0e6};
        if (log.status_ok("spectral_moments of the empty list",
                          fixture.sea->spectral_moments(
                              band,
                              support::device_view(moments.data(), curf::DType::f64, {6}),
                              fixture.runtime.context())) &&
            support::cuda_ok(log,
                             "wait for the moments",
                             cudaStreamSynchronize(fixture.runtime.stream())) &&
            support::cuda_ok(log,
                             "copy the moments",
                             cudaMemcpy(host_moments.data(),
                                        moments.data(),
                                        6 * sizeof(double),
                                        cudaMemcpyDeviceToHost))) {
          log.is_true("empty list: every moment is exactly 0",
                      std::all_of(host_moments.begin(), host_moments.end(), [](double v) {
                        return v == 0.0;
                      }));
        }
      }
    }
    return log.finish();
  }

  int components_grid() {
    CheckLog log("components_grid");
    OceanFixture fixture;
    const Sea sea = three_waves();
    if (fixture.start(log, sea)) {
      const curf::GridSpec grid{{-310.5, 1200.25}, {3.5, 2.75}, 17, 9};
      const double t_s = 61.375;
      const curf::Epoch epoch{sea.epoch_gps_ns + kCallLeadNs};
      double worst_ratio = 0.0;
      for (const FieldColumns& field : kColumns) {
        const support::EnvironmentField env{static_cast<curf::EnvField>(field.bit),
                                            field.name,
                                            field.count,
                                            {}};
        std::vector<float> host;
        if (!support::model_grid(log, *fixture.sea, fixture.runtime, env, grid, epoch, t_s, host))
          continue;
        for (int iy = 0; iy < grid.ny; ++iy) {
          for (int ix = 0; ix < grid.nx; ++ix) {
            const double x = grid.origin[0] + ix * grid.spacing[0];
            const double y = grid.origin[1] + iy * grid.spacing[1];
            const Fields ref = closed_form(sea, x, y, double(kCallLeadNs) * 1e-9 + t_s, kNoBand);
            for (int c = 0; c < field.count; ++c) {
              const int i = field.first + c;
              const double measured = host[(iy * grid.nx + ix) * field.count + c];
              const double bound =
                  kF32Half * std::abs(ref.value[i]) + kModalRelative * ref.scale[i];
              const double error = std::abs(measured - ref.value[i]);
              if (bound == 0) {
                worst_ratio = support::worst_of(worst_ratio, error == 0 ? 0.0 : 1e300);
              } else {
                worst_ratio = support::worst_of(worst_ratio, error / bound);
              }
            }
          }
        }
      }
      log.at_most("grid(): worst |error| / field bound over every field and node",
                  worst_ratio,
                  1.0);
    }
    return log.finish();
  }

  // Discrete moments about the direction of the largest component (first on ties).
  std::array<double, 7> moments_of(const Sea& sea, double k_lo, double k_hi) {
    std::array<double, 7> out{};  // 6 moments, then sum |terms|
    if (sea.components.empty()) return out;
    std::size_t largest = 0;
    for (std::size_t i = 1; i < sea.components.size(); ++i)
      if (sea.components[i].amplitude_m > sea.components[largest].amplitude_m) largest = i;
    const double reference = sea.components[largest].direction_deg * curf::kPi / 180.0;
    for (const Component& c : sea.components) {
      const double k = c.k();
      if (!(k >= k_lo && k < k_hi)) continue;
      const double variance = 0.5 * c.amplitude_m * c.amplitude_m;
      const double angle = c.direction_deg * curf::kPi / 180.0 - reference;
      const double c2 = std::cos(angle) * std::cos(angle), s2 = std::sin(angle) * std::sin(angle);
      const double w2 = c.omega_rad_s * c.omega_rad_s;
      const double terms[6] = {variance * k * k * c2,
                               variance * k * k * s2,
                               variance * w2 * c2,
                               variance * w2 * s2,
                               variance * w2,
                               variance};
      for (int i = 0; i < 6; ++i) {
        out[i] += terms[i];
        out[6] += std::abs(terms[i]);
      }
    }
    return out;
  }

  int components_moments() {
    CheckLog log("components_moments");
    OceanFixture fixture;
    const Sea sea = three_waves();
    if (fixture.start(log, sea)) {
      DeviceArray<double> device;
      if (device.allocate(log, 6)) {
        const double bands[4][2] = {{0.0, 1e6}, {0.1, 1.0}, {0.0, 0.1}, {0.5, 0.5}};
        for (const auto& band : bands) {
          std::array<double, 6> host{};
          const std::string label =
              "band [" + support::format(band[0], 3) + ", " + support::format(band[1], 3) + ")";
          if (!log.status_ok("spectral_moments " + label,
                             fixture.sea->spectral_moments(
                                 {band[0], band[1]},
                                 support::device_view(device.data(), curf::DType::f64, {6}),
                                 fixture.runtime.context())) ||
              !support::cuda_ok(log,
                                "wait for the moments",
                                cudaStreamSynchronize(fixture.runtime.stream())) ||
              !support::cuda_ok(log,
                                "copy the moments",
                                cudaMemcpy(host.data(),
                                           device.data(),
                                           6 * sizeof(double),
                                           cudaMemcpyDeviceToHost)))
            continue;
          const std::array<double, 7> ref = moments_of(sea, band[0], band[1]);
          for (int i = 0; i < 6; ++i) {
            if (ref[6] == 0) {
              log.is_true(label + " moment " + std::to_string(i) + " is exactly 0", host[i] == 0.0);
            } else {
              log.near_abs(label + " moment " + std::to_string(i),
                           host[i],
                           ref[i],
                           kMomentRelative * ref[6]);
            }
          }
        }
      }
    }
    return log.finish();
  }

  // ---- An open-ended timeline is refused ----
  //
  // The seakeeping model runs inside a Composition (the executor curf-run uses), since the
  // simulation models prepare only with the executor's setup allocator. The test registers one
  // built-in model, kForwardingTimeline: an ITimeline that binds a real curf.simulation.timeline
  // through its slot `inner` and forwards every call to it; with open_ended: true it reports
  // total_windows() = -1 and describe() planned_windows = -1, bounded = false. The two
  // pipelines differ only in that flag. The plug-ins come from the installed SDK (absolute
  // RUNPATH), like physics.pipeline.*.

  constexpr char kForwardingTimeline[] = "ship_sea.seakeeping.test.forwarding_timeline";

  class ForwardingTimeline final : public curf::ITimeline, public curf::IModelBinder {
   public:
    explicit ForwardingTimeline(bool open_ended) : open_ended_(open_ended) {}
    curf::ModelInfo info() const noexcept override {
      return {kForwardingTimeline, "ITimeline", 1, 0, 0, curf::ReusePolicy::immutable_model};
    }
    curf::Status bind(const curf::ModelBindings& bindings) noexcept override {
      inner_ = dynamic_cast<curf::ITimeline*>(bindings.at(0));
      return inner_ ? curf::success()
                    : curf::failure(curf::StatusCode::invalid_argument,
                                    "forwarding timeline needs an inner ITimeline");
    }
    curf::Status prepare(const curf::RunContext&) noexcept override {
      return curf::success();  // the composition prepares the inner timeline
    }
    curf::Status describe(curf::TimelineDescription& out) const noexcept override {
      const curf::Status status = inner_->describe(out);
      if (open_ended_ && curf::is_ok(status)) {
        out.planned_windows = -1;
        out.bounded = false;
      }
      return status;
    }
    std::int64_t total_windows() const noexcept override {
      return open_ended_ ? -1 : inner_->total_windows();
    }
    curf::Status transmit_history(std::int64_t first,
                                  std::int32_t count,
                                  curf::Epoch epoch,
                                  curf::TransmitSlice& out) const noexcept override {
      return inner_->transmit_history(first, count, epoch, out);
    }
    curf::Status units(std::int64_t from_window,
                       std::int32_t max_units,
                       curf::TimelineUnit* out,
                       std::int32_t* unit_count) const noexcept override {
      return inner_->units(from_window, max_units, out, unit_count);
    }
    curf::Status windows(std::int64_t first,
                         std::int32_t count,
                         curf::Epoch epoch,
                         curf::Windows& windows,
                         curf::WindowSar& sar) const noexcept override {
      return inner_->windows(first, count, epoch, windows, sar);
    }
    curf::Status transmissions(curf::Epoch t0,
                               curf::Epoch t1,
                               curf::Epoch epoch,
                               curf::TransmitSlice& out) const noexcept override {
      return inner_->transmissions(t0, t1, epoch, out);
    }

   private:
    curf::ITimeline* inner_ = nullptr;
    bool open_ended_;
  };

  curf::Status create_forwarding(void*, const curf::Params& params, curf::IModel*& out) noexcept {
    return curf::guarded_setup([&] {
      const curf::Params* flag = curf::find(params, "open_ended");
      out = new ForwardingTimeline(flag != nullptr && flag->value.boolean);
    });
  }

  constexpr curf::ParamSchema kFlagSchema{.type = curf::ParamType::boolean};
  constexpr curf::ParamField kForwardingFields[] = {
      {.name = {"open_ended", 10}, .schema = &kFlagSchema, .required = true}};
  constexpr curf::ParamSchema kForwardingSchema{.type = curf::ParamType::object,
                                                .fields = kForwardingFields,
                                                .field_count = 1};
  constexpr curf::ModelSlotInfo kForwardingSlots[] = {{"inner", "ITimeline", 1, 0, 0}};

  int register_test_types(curf_registry* registry, const curf_host_info*) {
    const curf::ModelRegistration registration{
        {kForwardingTimeline, "ITimeline", 1, 0, 0, curf::ReusePolicy::immutable_model},
        &kForwardingSchema,
        {nullptr, create_forwarding, curf::delete_model},
        {},
        kForwardingSlots,
        1};
    return registry && curf::is_ok(registry->add_model(registration)) ? 0 : 1;
  }

  constexpr char kRunContext[] =
      R"({"curf_run_context": {"schema": 1}, "run_id": 997016001, "device": 0,
 "scenario_id": 991, "scene_version": 17,
 "frame": {"crs": "", "reference_anchor": [0, 0, 0], "recenter_origin": [0, 0, 0]},
 "clocks": [{"id": 1, "origin_gps_ns": 1300000000000000000}],
 "phases": [{"id": 1, "clock_id": 1, "origin_gps_ns": 1300000000000000000, "phase_cycles": 0}]})";

  // pd-polarized.yaml with 4 pulses in 2 blocks, a static radar, and one point target riding a
  // seakeeping ship (Wigley full scale) on one regular wave; the ship's timeline slot binds the
  // forwarding timeline, which binds the real one.
  std::string pipeline_yaml(bool open_ended) {
    return std::string(R"(curf: {schema: 1}
plugins: []
models:
  timing:
    type: curf.simulation.timeline
    params:
      domain: fast_time
      collection_id: 97037152
      first_window: 0
      epoch_gps_ns: 1300000000000000000
      pulse_times_s: [0.0137, 1.0137, 2.0137, 3.0137]
      transmission_ids: [7000000001, 7000000012, 7000000023, 7000000034]
      carrier_hz: 10000000000
      peak_power_w: 1
      tx_loss: 1
      sample_count: 129
      axis0: 5.794569575195918e-06
      axis_step: 1.4901161193847656e-08
      receiver_id: 7
      transmitter_id: 7
      tx_phase_ref_id: 1
      rx_phase_ref_id: 1
      nominal_rx_jones: [[-0.7071067811865476, 0], [0, -0.7071067811865476]]
  forwarding:
    type: ship_sea.seakeeping.test.forwarding_timeline
    models: {inner: timing}
    params: {open_ended: )") +
           (open_ended ? "true" : "false") + R"(}
  platform:
    type: curf.simulation.platform.linear
    params: {entity_id: 7, position_m: [0.0, 0.0, 0.0]}
  ship_base:
    type: curf.simulation.platform.track
    params: {entity_id: 11, reference_epoch_gps_ns: 1300000000000000000, kind: constant_velocity,
             position_m: [0.0, 1000.0, -1.75], heading_rad: 0.5235987755982988, speed_m_s: 4.851}
  ship_sea:
    type: curf.ocean_surface.components
    params:
      epoch_gps_ns: 1300000000000000000
      mean_level_m: 0.0
      components: [{amplitude_m: 0.5, direction_deg: 210.0, angular_frequency_rad_s: 0.7853981633974483,
                    phase_rad: 0.7}]
  ship:
    type: curf.simulation.platform.seakeeping
    models: {base: ship_base, sea: ship_sea, timeline: forwarding}
    params:
      entity_id: 101
      method: wave_follower
      hull: {length_m: 60.0, beam_m: 6.0, draft_m: 3.75, center_of_gravity_m: [0.0, 0.0, -1.75],
             natural_periods_s: {heave: 4.941464644078367, roll: 4.608249093511113, pitch: 5.401168103922401},
             damping_ratio: {heave: 0.25, roll: 0.08, pitch: 0.25},
             waterplane: {shape: rectangle, points: [64, 16]}}
  waveform:
    type: curf.simulation.waveform.pulsed
    params: {family: barker13, chip_duration: 5.960464477539063e-08, support_origin: 0, phase_policy: reset}
  tx_pattern:
    type: curf.simulation.antenna.polarized
    params: {family: sinc, power_gain: 4, pattern_to_body: [0.7581022795354196, 0, 0, 0.6521356712856615],
             az_null_rad: 0.1, el_null_rad: 0.15, polarization: {kind: RHC}}
  rx_pattern:
    type: curf.simulation.antenna.polarized
    params: {family: gaussian, power_gain: 9, pattern_to_body: [0.7071067811865476, 0, 0, 0.7071067811865475],
             az_beamwidth_rad: 0.6, el_beamwidth_rad: 0.8, polarization: {kind: LHC}}
  propagation:
    type: curf.simulation.propagation.vacuum
    params: {}
  noise:
    type: curf.simulation.receiver.thermal_noise
    params: {noise: {mode: 'off'}}
  scene:
    type: curf.simulation.scene.points
    models: {kinematics: [ship]}
    params:
      epoch_gps_ns: 1300000000000000000
      target_capacity: 1
      targets:
      - {id: 1, position_m: [0.0, 0.0, 0.0], velocity_m_s: [0.0, 0.0, 0.0], rcs_sqm: 1,
         coefficient: [1, 0], kinematics_entity: 101}
  rcs:
    type: curf.simulation.rcs.swerling
    params: {seed: 1}
  points:
    type: curf.simulation.scattering.points
    models: {scene: scene, rcs: rcs}
stages:
  schedule:
    type: curf.simulation.stage.schedule
    models: {timeline: timing, platform: platform}
  scatter:
    type: curf.simulation.stage.scatter
    models: {mechanism: [points], tx_antenna: tx_pattern, rx_antenna: rx_pattern,
             propagation: propagation, timeline: timing}
  synthesize:
    type: curf.simulation.stage.synthesize
    models: {waveform: waveform, timeline: timing}
  receive:
    type: curf.simulation.stage.receive
    models: {effects: [noise]}
flows:
- [schedule.pulse, scatter.pulse]
- [schedule.pulse, synthesize.pulse]
- [scatter.carrier, synthesize.carrier]
- [schedule.pulse, receive.pulse]
- [synthesize.signal, receive.signal]
execution:
  run_id: 997016001
  devices: [0]
  stream_capacity: 1
  device_budget_bytes: 2147483648
  pinned_budget_bytes: 8388608
  host_budget_bytes: 8388608
  work_limits: {max_carriers: 4, max_paths: 4, max_bytes: 33554432}
  rng: ['0x557d12044302afce', '0x804845110839346b']
  outputs: [schedule.pulse, receive.signal]
  blocks:
  - {block_index: 0, window_begin: 0, window_count: 2, epoch_gps_ns: 1300000000000000000,
     scenario_id: 991, receiver_id: 7, presence: 0, scene_version: 17, provenance_hash: 9007199254740993}
  - {block_index: 1, window_begin: 2, window_count: 2, epoch_gps_ns: 1300000000000000000,
     scenario_id: 991, receiver_id: 7, presence: 0, scene_version: 17, provenance_hash: 9007199254740993}
  truth_enabled: false
  blocks_in_flight: 1
  memory_plan: {pulses_per_block: 2, maximum_windows: 2}
)";
  }

  struct ComposeOutcome {
    bool plugins = false;
    curf::Status configure{curf::StatusCode::ok, "ok"};
    curf::Status prepare{curf::StatusCode::ok, "not run"};
    std::string detail;
  };

  ComposeOutcome compose_and_prepare(CheckLog& log, bool open_ended) {
    ComposeOutcome outcome;
    curf::config::Error error{};
    curf::RunContextOwner context;
    if (!log.status_ok("parse the run context",
                       curf::RunContextOwner::from_yaml({kRunContext, sizeof(kRunContext) - 1},
                                                        context,
                                                        error)))
      return outcome;
    curf::ComposerOptions options;
    options.builtins = register_test_types;
    {
      curf::Composition composition(options);
      for (const std::string& path : {plugin_simulation, plugin_ocean}) {
        if (!log.status_ok("load the plug-in " + path,
                           composition.load_plugin({path.c_str()}, error))) {
          log.note(std::string(error.path) + " " + error.message);
          return outcome;
        }
      }
      outcome.plugins = true;
      const std::string yaml = pipeline_yaml(open_ended);
      outcome.configure = composition.configure_yaml({yaml.data(), yaml.size()}, nullptr, 0, error);
      if (curf::is_ok(outcome.configure)) {
        curf::RunContext run{};
        if (!log.status_ok("run context", context.context(run))) return outcome;
        outcome.prepare = composition.prepare(run, context.owner(), error);
        if (curf::is_ok(outcome.prepare))
          log.status_ok("drain the composition", composition.drain());
      }
      outcome.detail = std::string(error.path) + " " + error.message;
    }
    log.status_ok("drain the run context", context.drain());
    return outcome;
  }

  int seakeeping_open_ended() {
    CheckLog log("seakeeping_open_ended");
    const ComposeOutcome closed = compose_and_prepare(log, false);
    if (closed.plugins) {
      log.status_ok("control: the bounded pipeline configures (binds)", closed.configure);
      log.status_ok("control: the bounded pipeline prepares", closed.prepare);
      if (!curf::is_ok(closed.configure) || !curf::is_ok(closed.prepare)) log.note(closed.detail);
    }
    const ComposeOutcome open = compose_and_prepare(log, true);
    if (open.plugins) {
      const bool refused = !curf::is_ok(open.configure) || !curf::is_ok(open.prepare);
      log.is_true("an open-ended timeline is refused at bind (configure) or prepare",
                  refused,
                  open.detail);
    } else {
      log.is_true("setup of the open-ended case", false);
    }
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  plugin_ocean = argc > 2 ? argv[2] : "";
  plugin_simulation = argc > 3 ? argv[3] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"components_fields", components_fields},
      {"components_one_wave", components_one_wave},
      {"components_three_waves", components_three_waves},
      {"components_band_limit", components_band_limit},
      {"components_flat", components_flat},
      {"components_grid", components_grid},
      {"components_moments", components_moments},
      {"seakeeping_open_ended", seakeeping_open_ended},
  };
  const auto found = checks.find(check);
  if (found == checks.end() || plugin_ocean.empty() || plugin_ocean[0] != '/' ||
      plugin_simulation.empty() || plugin_simulation[0] != '/') {
    std::cerr << "usage: curf_ship_sea_seakeeping_models_test <check> <absolute ocean_surface "
                 "plug-in> "
                 "<absolute simulation plug-in>\n";
    return 2;
  }
  return found->second();
}
