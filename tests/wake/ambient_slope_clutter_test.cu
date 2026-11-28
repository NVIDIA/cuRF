// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// wake.ambient_slope.clutter_twin: the sea-clutter mechanism curf.sea_clutter.ocean over
// curf.wake.vessels with Kelvin on and the film, bubbles and foam off places its breakers
// exactly as over the bare sea twin: the wake's ambient slope is the base sea's slope, bit for
// bit, and the breakers follow it alone. The base sea is the sea-clutter tests' TestSea (one
// long wave plus a low sea state's band moments, so the Kelvin slopes are large against the
// resolved slope std); the mechanism comes from its library (as the sea-clutter tests), the
// wake from its built plug-in. Premises show that a placement by the total slope would differ.
// Usage:
//   curf_wake_ambient_slope_clutter_test <wake plug-in>
// Exit codes: 0 pass, 1 fail, 2 usage. One GPU (logical device 0), selected by the caller's
// CUDA_VISIBLE_DEVICES.

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <curf/simulation/conventions.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/plugin.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <curf/simulator/stage.hpp>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ambient_slope_mechanism_support.hpp"
#include "fakes.hpp"
#include "kelvin_support_host.hpp"

namespace {

  namespace sm = sea_clutter_test::mechanism;
  namespace ambient_slope = sea_clutter_test::ambient_slope;
  namespace wt = wake_test;
  namespace ref = sea_clutter_test::reference;
  using sea_clutter_test::CheckLog;
  using sc_layout = curf::sea_clutter::OceanLayout;

  std::string plugin_wake;

  constexpr char kWakeModel[] = "curf.wake.vessels";
  constexpr double kPi = sm::mref::kPi;
  constexpr double kHz = 5.405e9;
  constexpr double kTheta = 30.0 * kPi / 180.0;
  constexpr double kUpwind = kPi;
  constexpr double kSlant = 50000.0;
  constexpr int kSlots = 6;
  // Blocks start at the wake's collection epoch, a whole GPS second (a breaker-slot boundary), so
  // the wake's times stay small.
  constexpr std::int64_t kEpochNs = wt::kCollectionEpochNs;
  constexpr std::int64_t kHullLabel = 121;
  constexpr double kHullLength = 100.0;
  constexpr double kFroude = 0.3;
  // Premises: breakers to compare, and the expected number of patch-slots where a
  // placement by the total slope would differ (P(no difference) <= exp(-10)).
  constexpr double kMinimumBreakers = 50.0;
  constexpr double kMinimumDifference = 10.0;

  // ---- The base sea: the TestSea with a current (0, 0) ----

  class CurrentSea final : public curf::IEnvironmentModel, public curf::ISeaCurrent {
   public:
    explicit CurrentSea(sm::TestSea& sea) : sea_(sea) {}
    curf::ModelInfo info() const noexcept override { return sea_.info(); }
    curf::Status prepare(const curf::RunContext& run) noexcept override {
      return sea_.prepare(run);
    }
    void surface_current_mps(double* out_mps) const noexcept override {
      out_mps[0] = out_mps[1] = 0.0;
    }
    std::uint32_t fields() const noexcept override { return sea_.fields(); }
    curf::Status reserve_samples(const curf::EnvSampleCapacity& capacity,
                                 const curf::ExecCtx& ctx) noexcept override {
      return sea_.reserve_samples(capacity, ctx);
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
      return sea_.sample(fields, epoch, points, anchor, times, time_index, options, out, ctx);
    }
    curf::Status grid(curf::EnvField field,
                      const curf::GridSpec& spec,
                      curf::Epoch epoch,
                      double t_s,
                      curf::TensorView out,
                      const curf::ExecCtx& ctx) const noexcept override {
      return sea_.grid(field, spec, epoch, t_s, out, ctx);
    }
    curf::Status spectral_moments(const curf::SpectralBand& band,
                                  curf::TensorView out,
                                  const curf::ExecCtx& ctx) const noexcept override {
      return sea_.spectral_moments(band, out, ctx);
    }

   private:
    sm::TestSea& sea_;
  };

  // ---- The hull: an IRigidMesh over a Wigley mesh on a straight track ----

  class RigidHull final : public curf::IModel, public curf::IRigidMesh {
   public:
    RigidHull(std::int64_t label, const curf::IKinematics* kinematics, wake_kelvin::MeshData data)
        : label_(label),
          kinematics_(kinematics),
          data_(std::move(data)),
          open_(data_.open_edges()) {}

    curf::ModelInfo info() const noexcept override {
      return {"wake_ambient_slope.hull",
              "IComplexSceneMesh",
              1,
              0,
              0,
              curf::ReusePolicy::immutable_model};
    }
    curf::Status prepare(const curf::RunContext&) noexcept override { return curf::success(); }
    std::int64_t mesh_vertex_count() const noexcept override {
      return static_cast<std::int64_t>(data_.vertices.size() / 3);
    }
    const double* mesh_vertices_m() const noexcept override { return data_.vertices.data(); }
    std::int64_t mesh_triangle_count() const noexcept override {
      return static_cast<std::int64_t>(data_.triangles.size() / 3);
    }
    const std::uint32_t* mesh_triangles() const noexcept override { return data_.triangles.data(); }
    std::int64_t mesh_open_edge_count() const noexcept override { return open_; }
    std::int64_t mesh_label() const noexcept override { return label_; }
    const curf::IKinematics* mesh_kinematics() const noexcept override { return kinematics_; }

    curf::Status mesh_poses(curf::Epoch epoch,
                            const double* times_s,
                            std::int64_t count,
                            curf::RigidPose* out) const noexcept override {
      if (count <= 0) return curf::success();
      try {
        const std::size_t n = static_cast<std::size_t>(count);
        std::vector<double> t(times_s, times_s + n), p(3 * n), v(3 * n), q(4 * n);
        const curf::Status status =
            kinematics_->pose(epoch,
                              sm::view(t.data(), curf::DType::f64, curf::Device::host, {count}),
                              sm::view(p.data(), curf::DType::f64, curf::Device::host, {count, 3}),
                              sm::view(v.data(), curf::DType::f64, curf::Device::host, {count, 3}),
                              sm::view(q.data(), curf::DType::f64, curf::Device::host, {count, 4}),
                              curf::TensorView{});
        if (!curf::is_ok(status)) return status;
        for (std::size_t i = 0; i < n; ++i) {
          const double w = q[4 * i], a = q[4 * i + 1], b = q[4 * i + 2], c = q[4 * i + 3];
          const double r[3][3] = {
              {1 - 2 * (b * b + c * c), 2 * (a * b - c * w), 2 * (a * c + b * w)},
              {2 * (a * b + c * w), 1 - 2 * (a * a + c * c), 2 * (b * c - a * w)},
              {2 * (a * c - b * w), 2 * (b * c + a * w), 1 - 2 * (a * a + b * b)}};
          for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column)
              out[i].rotation[row][column] = r[row][column];
            out[i].origin_m[row] = p[3 * i + row];
          }
        }
        return curf::success();
      } catch (...) {
        return curf::failure(curf::StatusCode::internal, "hull: exception");
      }
    }

   private:
    std::int64_t label_;
    const curf::IKinematics* kinematics_;
    wake_kelvin::MeshData data_;
    std::int64_t open_;
  };

  // ---- The run context the simulation models expect (wake_support.hpp CompleteContext) ----

  struct WakeContext {
    curf::SceneSnapshot scene{};
    curf::ClockReference clock{1, 0, curf::Epoch{kEpochNs}};
    curf::PhaseReference phase{1, 1, curf::Epoch{kEpochNs}, 0.0};
    curf::PhaseReferenceStore phases{&clock, 1, &phase, 1};

    WakeContext() {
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
    WakeContext(const WakeContext&) = delete;
    WakeContext& operator=(const WakeContext&) = delete;
  };

  // ---- The wake plug-in and one created wake ----

  class WakePlugin {
   public:
    WakePlugin() : loader_(registry_) {}
    WakePlugin(const WakePlugin&) = delete;
    WakePlugin& operator=(const WakePlugin&) = delete;
    ~WakePlugin() { reset(); }

    bool load(CheckLog& log, const std::string& path) {
      curf::PluginError error{};
      const curf::Status loaded = loader_.load({path.c_str()}, error);
      return log.is_true("load the plug-in " + path, curf::is_ok(loaded), error.message);
    }

    // parse_yaml against the registered schema, then the factory; bind by slot name.
    bool create(CheckLog& log,
                const std::string& yaml,
                curf::IModel* sea,
                curf::IModel* vessel,
                curf::IModel* timeline) {
      curf::RegisteredType registered{};
      if (!log.status_ok("find curf.wake.vessels", registry_.find(kWakeModel, registered)) ||
          !log.is_true("a model registration", registered.kind == curf::RegisteredKind::model))
        return false;
      curf::config::Error error{};
      if (!log.status_ok("parse the wake parameters",
                         curf::config::parse_yaml(*registered.schema,
                                                  {yaml.data(), yaml.size()},
                                                  document_,
                                                  error)) ||
          !log.status_ok(
              "create the wake",
              registry_.create_model(kWakeModel, curf::config::params(*document_), handle_)))
        return false;
      environment = dynamic_cast<curf::IEnvironmentModel*>(handle_.object);
      auto* binder = dynamic_cast<curf::IModelBinder*>(handle_.object);
      if (!log.is_true("the wake is an IEnvironmentModel and IModelBinder",
                       environment != nullptr && binder != nullptr))
        return false;
      const curf::ModelRegistration& registration = *registered.model;
      const auto slot = [&](const char* name) -> std::uint32_t {
        for (std::int32_t s = 0; s < registration.model_count; ++s)
          if (std::strcmp(registration.models[s].name, name) == 0)
            return static_cast<std::uint32_t>(s);
        return 0xffffffffu;
      };
      bindings_.add(slot("sea"), sea);
      bindings_.add(slot("vessels"), vessel);
      bindings_.add(slot("timeline"), timeline);
      return log.status_ok("bind the wake", binder->bind(bindings_.view()));
    }

    curf::IEnvironmentModel* environment = nullptr;

   private:
    void reset() {
      if (handle_.object != nullptr) curf::destroy_model(handle_);
      handle_ = curf::ModelObject{};
      if (document_ != nullptr) curf::config::destroy_document(document_);
      document_ = nullptr;
    }

    curf::Registry registry_;
    curf::PluginLoader loader_;
    curf::config::Document* document_ = nullptr;
    curf::ModelObject handle_{};
    wt::Bindings bindings_;
  };

  // ---- The mechanism over one sea, one slot per block ----

  struct Placement {
    std::vector<std::vector<std::uint8_t>> present;  // [slot][pool entry]
    std::vector<std::vector<curf::c64>> amplitude;   // [slot][pool entry][hh, vv], report only
    unsigned long long dropped = 0;
    bool ok = false;
  };

  Placement place(CheckLog& log,
                  sm::Runtime& runtime,
                  curf::IEnvironmentModel& sea,
                  const sm::MechanismConfig& mc,
                  const std::string& what) {
    Placement out;
    sm::Run run;
    if (!run.start(log, runtime, sea, mc, 1)) return out;
    const std::array<double, 3> tx = sm::tx_for(kTheta, kUpwind, kSlant);
    for (int slot = 0; slot < kSlots; ++slot) {
      sm::Block block;
      sm::Carriers carriers;
      if (!block.build(log, {{0.5 + slot, tx, 1 + slot, kHz}}, slot, kEpochNs, runtime.stream()) ||
          !log.status_ok(what + ": evaluate slot " + std::to_string(slot),
                         run.evaluate(log, block)) ||
          !sm::cuda_ok(log, "synchronize", cudaStreamSynchronize(runtime.stream())) ||
          !sm::download(log, run.sink(), 1, run.capacity().carriers, runtime.stream(), carriers))
        return out;
      const sc_layout layout = run.layout();
      out.present.push_back(ambient_slope::breakers(carriers, layout));
      std::vector<curf::c64> amplitude;
      for (std::int64_t e = 0; e < layout.pool; ++e)
        for (int pol = 0; pol < 2; ++pol)
          amplitude.push_back(
              carriers.raw_amplitude[static_cast<std::size_t>(2 * (3 * layout.patches + e) + pol)]);
      out.amplitude.push_back(std::move(amplitude));
    }
    std::array<unsigned long long, 4> diagnostics{};
    if (!run.diagnostics(log, diagnostics)) return out;
    out.dropped = diagnostics[0];
    out.ok = true;
    return out;
  }

  // sample(fields) of a model at the patch centers at one time (s since kEpochNs), [patches][k].
  bool sample_patches(CheckLog& log,
                      sm::Runtime& runtime,
                      const curf::IEnvironmentModel& model,
                      std::uint32_t fields,
                      int columns,
                      const sm::MechanismConfig& mc,
                      double t_s,
                      std::vector<float>& host) {
    const int nx = static_cast<int>(mc.extent_m[0] / mc.spacing_m),
              ny = static_cast<int>(mc.extent_m[1] / mc.spacing_m);
    const std::int64_t n = static_cast<std::int64_t>(nx) * ny;
    std::vector<float> points(3 * static_cast<std::size_t>(n), 0.0F);
    for (std::int64_t p = 0; p < n; ++p) {
      const std::array<double, 2> xy = sm::grid_point(mc, nx, p);
      points[3 * p] = static_cast<float>(xy[0]);
      points[3 * p + 1] = static_cast<float>(xy[1]);
    }
    const std::vector<double> anchor = {0.0, 0.0, 0.0};
    const std::vector<double> times = {t_s};
    const std::vector<std::uint32_t> index(static_cast<std::size_t>(n), 0u);
    sm::DeviceBuffer<float> d_points, d_out;
    sm::DeviceBuffer<double> d_anchor, d_times;
    sm::DeviceBuffer<std::uint32_t> d_index;
    const cudaStream_t stream = runtime.stream();
    if (!d_points.upload(log, points, stream) || !d_anchor.upload(log, anchor, stream) ||
        !d_times.upload(log, times, stream) || !d_index.upload(log, index, stream) ||
        !d_out.allocate(log, static_cast<std::size_t>(n) * columns))
      return false;
    curf::EnvSampleOptions options;
    const curf::Status status =
        model.sample(fields,
                     curf::Epoch{kEpochNs},
                     sm::view(d_points.data(), curf::DType::f32, curf::Device::cuda, {n, 3}),
                     sm::view(d_anchor.data(), curf::DType::f64, curf::Device::cuda, {3}),
                     sm::view(d_times.data(), curf::DType::f64, curf::Device::cuda, {1}),
                     sm::view(d_index.data(), curf::DType::u32, curf::Device::cuda, {n}),
                     options,
                     sm::view(d_out.data(), curf::DType::f32, curf::Device::cuda, {n, columns}),
                     runtime.context());
    return log.status_ok("sample the patch centers at t " + std::to_string(t_s), status) &&
           d_out.download(log, host, static_cast<std::size_t>(n) * columns, stream);
  }

  // ======================= clutter_twin =======================

  int clutter_twin() {
    CheckLog log("wake.ambient_slope.clutter_twin");
    sm::Runtime runtime;
    if (!runtime.create(log)) return log.finish();
    WakePlugin plugin;
    if (!plugin.load(log, plugin_wake)) return log.finish();

    // The sea: one 32 m wave along the wind (amplitude 0.1 m) and a low sea state's band moments,
    // U10 10 m/s toward +x.
    const ref::SeaSpectrum spectrum({0.1, 3.0, 3.3, 10.0});
    sm::WaveParams wave;
    wave.amplitude_m = 0.1;
    wave.wind_mps = 10.0;
    sm::TestSea twin_sea(wave, sm::kAllFields, &spectrum, 0.0);
    sm::TestSea base_sea(wave, sm::kAllFields, &spectrum, 0.0);
    CurrentSea base(base_sea);

    sm::MechanismConfig mc;
    mc.seed = 41;
    mc.frequency_hz = kHz;
    mc.pool =
        64 *
        64;  // every patch fits: nothing is dropped, so the pool order cannot hide a difference

    // The ship: the parabolic Wigley (thin-ship scale 1, right for a mathematical hull) at
    // Fn 0.3 heading +x, its stern 10 m beyond the patches' +x edge at t = 0, so the Kelvin wedge
    // trails across the patches.
    const wake_kelvin::Wigley hull = wake_kelvin::Wigley::parabolic(kHullLength);
    const double speed = kFroude * std::sqrt(wake_kelvin::kG * kHullLength);
    wt::Track track;
    track.position_m = {mc.origin_m[0] + mc.extent_m[0] + 10.0 + 0.5 * kHullLength, 0.0, 0.0};
    track.velocity_m_s = {speed, 0.0, 0.0};
    wt::FakeKinematics kinematics(static_cast<std::uint64_t>(kHullLabel), track);
    RigidHull vessel(kHullLabel, &kinematics, wake_kelvin::wigley_mesh(hull, 128, 16, 5.0));
    std::vector<double> receive;
    for (double t = -1.0; t <= kSlots + 1.0; t += 0.5) receive.push_back(t);
    wt::FakeTimeline timeline(receive);
    const std::string yaml =
        "components: {kelvin: true, film: false, bubbles: false, foam: false}\n"
        "evaluation: per_pulse\n"
        "kelvin_k_max_rad_m: " +
        sm::real(kPi / 8.0) +
        "\n"
        "kelvin_history_s: 60.0\n"
        "vessels: [{mesh_id: " +
        std::to_string(kHullLabel) +
        ", kelvin_amplitude_scale: 1.0}]\n"
        "diagnostics: false\n";
    if (!plugin.create(log, yaml, &base, &vessel, &timeline)) return log.finish();
    WakeContext context;
    curf::RunContext run_context = runtime.run_context(&context.scene);
    run_context.phases = &context.phases;
    if (!log.status_ok("prepare the wake", plugin.environment->prepare(run_context)))
      return log.finish();
    log.equal("premise: the wake provides kEnvAmbientSlope",
              plugin.environment->fields() & curf::kEnvAmbientSlope,
              curf::kEnvAmbientSlope);

    const Placement twin = place(log, runtime, twin_sea, mc, "twin");
    const Placement wake = place(log, runtime, *plugin.environment, mc, "wake");
    if (!log.is_true("both placements ran", twin.ok && wake.ok)) return log.finish();

    // The same breakers in every slot.
    std::int64_t twin_count = 0, wake_count = 0, differing_slots = 0;
    for (int slot = 0; slot < kSlots; ++slot) {
      twin_count += ambient_slope::present_count(twin.present[slot]);
      wake_count += ambient_slope::present_count(wake.present[slot]);
      differing_slots += twin.present[slot] == wake.present[slot] ? 0 : 1;
    }
    log.equal("no breaker dropped by the pool (twin)", static_cast<std::int64_t>(twin.dropped), 0);
    log.equal("no breaker dropped by the pool (wake)", static_cast<std::int64_t>(wake.dropped), 0);
    log.equal("breakers over the wake = over the twin (count)", wake_count, twin_count);
    log.equal("slots whose breaker pattern over the wake differs from the twin's",
              differing_slots,
              0);
    log.at_least("premise: breakers compared", static_cast<double>(twin_count), kMinimumBreakers);
    // Report: breakers present in both whose amplitude differs (the breaker strength keeps the
    // total fields and is assumed not to see the Kelvin tilt).
    std::int64_t amplitude_differs = 0;
    for (int slot = 0; slot < kSlots; ++slot)
      for (std::size_t e = 0; e < twin.present[slot].size(); ++e)
        if (twin.present[slot][e] && wake.present[slot][e] &&
            std::memcmp(&twin.amplitude[slot][2 * e],
                        &wake.amplitude[slot][2 * e],
                        2 * sizeof(curf::c64)) != 0)
          ++amplitude_differs;
    log.note("report: breakers present in both whose amplitude bytes differ: " +
             std::to_string(amplitude_differs) + " of " + std::to_string(twin_count));

    // Premise: a placement by the total slope would differ. With one uniform per patch and slot,
    // the two placements differ there with probability |p_total - p_ambient|; the expected number
    // of differences is their sum.
    double q = 0.0;
    if (!ambient_slope::breaking_fraction(log,
                                          base_sea,
                                          kHz,
                                          mc.spacing_m,
                                          kTheta,
                                          kUpwind,
                                          runtime.stream(),
                                          q))
      return log.finish();
    const double sigma_w = std::sqrt(base_sea.moments(0.0, kPi / mc.spacing_m)[0]);
    const double scale = q * std::sqrt(2.0 * kPi) / sigma_w;
    const std::uint32_t mask = curf::kEnvSlope | curf::kEnvAmbientSlope;
    double difference = 0.0, max_kelvin = 0.0;
    std::int64_t not_copied = 0;
    for (int slot = 0; slot < kSlots; ++slot) {
      std::vector<float> w, b;
      if (!sample_patches(log,
                          runtime,
                          *plugin.environment,
                          mask,
                          4,
                          mc,
                          static_cast<double>(slot),
                          w) ||
          !sample_patches(log,
                          runtime,
                          base_sea,
                          curf::kEnvSlope,
                          2,
                          mc,
                          static_cast<double>(slot),
                          b))
        return log.finish();
      for (std::size_t p = 0; p < b.size() / 2; ++p) {
        const double total = w[4 * p], ambient = w[4 * p + 2];  // along the wind (+x)
        difference += std::abs(std::min(1.0, scale * std::max(0.0, -total)) -
                               std::min(1.0, scale * std::max(0.0, -ambient)));
        max_kelvin = std::max(max_kelvin, std::abs(total - ambient));
        not_copied += std::memcmp(&w[4 * p + 2], &b[2 * p], 2 * sizeof(float)) != 0 ? 1 : 0;
      }
    }
    log.note("q " + std::to_string(q) + ", resolved along-wind slope std " +
             std::to_string(sigma_w) + ", max |Kelvin along-wind slope| " +
             std::to_string(max_kelvin));
    log.equal("premise: patch-slots whose ambient slope is not the base sea's slope in bytes",
              not_copied,
              0);
    log.at_least("premise: expected patch-slots where a placement by the total slope would differ",
                 difference,
                 kMinimumDifference);
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  plugin_wake = argc > 1 ? argv[1] : "";
  if (plugin_wake.empty() || plugin_wake[0] != '/') {
    std::cerr << "usage: curf_wake_ambient_slope_clutter_test <absolute wake plug-in>\n";
    return 2;
  }
  const auto start = std::chrono::steady_clock::now();
  const int code = clutter_twin();
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  const char* budget = std::getenv("CURF_AMBIENT_SLOPE_BUDGET_S");
  std::cout << "clutter_twin: runtime " << seconds << " s (budget "
            << (budget != nullptr ? budget : "?") << " s)\n";
  return code;
}
