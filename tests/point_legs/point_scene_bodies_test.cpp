// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Body-bound targets of curf.simulation.scene.points, through the registered models
 *        prepared by an executor.
 *
 * - batching: IPointScene::evaluate takes each bound body's poses with one pose() call over
 *   all of a call's times. For rows on a constant-turn track, an oscillation on a serpentine
 *   track and a sampled body with attitudes (and a scene-frame row), evaluating 300 times at
 *   once equals, bit for bit, evaluating each time alone (one one-row pose() call per body,
 *   as before batching) and the host snapshot at each time. The same holds when the call
 *   fails: a body outside its knots gives the refusal of the first failing time.
 *
 * - trajectory: trajectory targets (scene parameter `trajectory`). Device states equal the host
 *   snapshot bit for bit (every knot, first and last included, and between knots; authored and
 *   derived velocities), and the exact knot rows; they equal the same knots as one sampled body
 *   per target byte for byte on x86-64 (elsewhere, or when built with
 *   CURF_TEST_TOLERANCE_COMPARISON, to 1e-12 max(1, |value|)), and
 *   constant-velocity knots agree with a constant-velocity target to 1e-12 max(1, |value|)
 *   (the differences are printed); a time outside the knots is refused
 *   (not_supported, "point scene trajectory query is outside coverage"). ITrajectoryScene
 *   replacement (target and knot counts up, down, to zero and back) equals a scene configured
 *   with the new knots; refused replacements and configurations name their rule and change
 *   nothing.
 *
 * - trajectory_limits: a knot_capacity of 2^31 - 1 configures without allocating for it and is
 *   refused at prepare with work_limit, for a trajectory scene and for a sampled body; the
 *   interpolation bound refuses knots whose Hermite could overflow (at configuration and in
 *   check_trajectories, with the same message) and accepts knots just inside it, whose states
 *   are all finite; knot_capacity equal to the knot count; a single-knot replacement; and
 *   target_capacity 0 with a trajectory.
 *
 * - trajectory_tolerance: the comparison of `trajectory` with one sampled body per target, under
 *   the tolerance comparison (1e-12 max(1, |value|)), which the executable uses off x86-64 or
 *   when built with CURF_TEST_TOLERANCE_COMPARISON (and fails otherwise), after the device
 *   states are checked against the host snapshot bit for bit. A route state moved by 1e-10
 *   max(1, |value|) must be reported as a mismatch, and one moved by 2.5e-13 max(1, |value|)
 *   must match. The comparison used is printed in every mode.
 *
 * - shared_ids: targets that share an ID (which then share their RCS fluctuation draws) are
 *   accepted with one warning per configuration naming the first repeat and its earlier target:
 *   two explicit IDs, an explicit ID equal to an omitted ID's list index, and trajectory
 *   targets each warn once at configuration; distinct IDs do not warn. A scene configured with
 *   distinct IDs warns at its first replacement (plain or trajectory) that shares one, whether
 *   it changes one ID of the same count or the count itself, and not at the replacements after
 *   it; a scene that warned at configuration does not warn again.
 *
 * Usage: curf_point_scene_bodies_test
 *        batching|trajectory|trajectory_limits|trajectory_tolerance|shared_ids
 */
#include <cuda_runtime.h>
#include <sys/resource.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <curf/simulation/model_bindings.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/executor.hpp>
#include <curf/simulator/runtime/run_context.hpp>
#include <curf/simulator/scene/models.hpp>
#include <curf/simulator/stage.hpp>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
  using namespace curf;

  constexpr std::int64_t kEpoch = 1400000000000000000;
  constexpr char kScene[] = "curf.simulation.scene.points";
  constexpr char kRunContext[] =
      "curf_run_context: {schema: 1}\nrun_id: 7\ndevice: 0\nscenario_id: 1\nscene_version: 1\n"
      "frame: {crs: '', reference_anchor: [0, 0, 0], recenter_origin: [0, 0, 0]}\n"
      "clocks: [{id: 1, origin_gps_ns: 1400000000000000000}]\n"
      "phases: [{id: 1, clock_id: 1, origin_gps_ns: 1400000000000000000, phase_cycles: 0}]\n";

  void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
  }
  void ok(Status status, const std::string& what) {
    require(is_ok(status), what + ": " + (status.message ? status.message : ""));
  }
  void cuda(cudaError_t error, const char* what) {
    require(error == cudaSuccess, std::string(what) + ": " + cudaGetErrorString(error));
  }

  // A stage that binds one point scene and any number of kinematics models, so an executor
  // prepares them all.
  class BindingStage final : public IStage {
   public:
    StageInfo info() const noexcept override {
      static constexpr ModelSlotInfo slots[] = {{"scene", "IPointScene", 1, 1, 0},
                                                {"bodies", "IKinematics", 1, 0, 0, true, true}};
      return {"test.scene_binding", nullptr, 0, nullptr, 0, slots, 2, 0, {}};
    }
    Status configure(const Params&, const ModelBindings&) noexcept override { return success(); }
    Status prepare(const RunContext&) noexcept override { return success(); }
    Status execute(BlockContext&, const Inputs&, Outputs&) noexcept override { return success(); }
    Status finish(const RunContext&) noexcept override { return success(); }
  };

  // One registry with the simulation types; parses, normalizes and creates models.
  class Models {
   public:
    Models() { ok(scene::register_types(registry_), "register simulation types"); }
    ~Models() {
      for (config::Document* document : documents_) config::destroy_document(document);
    }
    Status create(const char* type,
                  const std::string& yaml,
                  ModelObject& out,
                  std::string& message) {
      RegisteredType registered{};
      ok(registry_.find(type, registered), type);
      config::Document* tree = nullptr;
      config::Error error{};
      Status status = config::parse_yaml_tree(param_string(yaml), tree, error);
      if (!is_ok(status)) {
        message = error.message;
        return status;
      }
      documents_.push_back(tree);
      config::Document* normalized = nullptr;
      status =
          config::normalize_params(*registered.schema, config::params(*tree), normalized, error);
      if (!is_ok(status)) {
        message = std::string(error.path) + ": " + error.message;
        return status;
      }
      documents_.push_back(normalized);
      status = registry_.create_model(type, config::params(*normalized), out);
      if (!is_ok(status)) message = status.message ? status.message : "";
      return status;
    }
    ModelObject make(const char* type, const std::string& yaml) {
      ModelObject handle{};
      std::string message;
      ok(create(type, yaml, handle, message), std::string(type) + ": " + message);
      return handle;
    }

   private:
    Registry registry_;
    std::vector<config::Document*> documents_;
  };

  // A kinematics model of the scene's slot (bound) or only prepared beside it (a base).
  struct Body {
    const char* type;
    std::string yaml;
    bool bound = true;
    int base = -1;  // index of the body it oscillates about
  };

  // A point scene bound to its bodies, prepared by an executor that owns every model.
  struct Fixture {
    RunContextOwner context;
    Pipeline pipeline;
    OneSlotExecutor executor;
    IPointScene* scene = nullptr;
    Status bound = success();
    Status prepared = success();  // the executor's prepare, when must_prepare is false

    Fixture(Models& models,
            const std::string& scene_yaml,
            const std::vector<Body>& bodies,
            bool must_prepare = true) {
      config::Error error{};
      ok(RunContextOwner::from_yaml(param_string(kRunContext), context, error), "run context");
      std::vector<ModelObject> handles;
      for (const Body& body : bodies) handles.push_back(models.make(body.type, body.yaml));
      ModelObject scene_handle = models.make(kScene, scene_yaml);
      for (std::size_t i = 0; i < bodies.size(); ++i)
        if (bodies[i].base >= 0) {
          const ModelBinding binding{0, handles[std::size_t(bodies[i].base)].object};
          const ModelBindings view{&binding, 1};
          ok(dynamic_cast<IModelBinder&>(*handles[i].object).bind(view), "bind oscillation");
        }
      std::vector<ModelBinding> slot;
      for (std::size_t i = 0; i < bodies.size(); ++i)
        if (bodies[i].bound) slot.push_back({0, handles[i].object});
      const ModelBindings view{slot.data(), slot.size()};
      bound = dynamic_cast<IModelBinder&>(*scene_handle.object).bind(view);
      scene = dynamic_cast<IPointScene*>(scene_handle.object);

      std::vector<ModelAttachment> attachments{{0, &scene_handle, nullptr}};
      for (ModelObject& handle : handles) attachments.push_back({1, &handle, nullptr});
      StageObject stage{new BindingStage,
                        {nullptr, nullptr, [](void*, IStage* p) noexcept { delete p; }},
                        {}};
      static constexpr Params params{ParamKind::null, {}};
      std::size_t index = 0;
      const Status added =
          pipeline.add({&stage, &params, attachments.data(), attachments.size()}, index);
      if (!is_ok(added)) {
        destroy_stage(stage);
        destroy_model(scene_handle);
        for (ModelObject& handle : handles) destroy_model(handle);
        ok(added, "pipeline add");
      }
      if (!is_ok(bound)) return;
      ok(pipeline.seal(), "seal");
      RunContext run{};
      ok(context.context(run), "run context view");
      ExecutorOptions options;
      options.device_budget_bytes = std::size_t{64} << 20;
      options.pinned_budget_bytes = std::size_t{1} << 20;
      options.host_budget_bytes = std::size_t{64} << 20;
      prepared = executor.prepare(pipeline, run, options, context.owner());
      if (must_prepare) ok(prepared, "executor prepare");
    }
    ~Fixture() { (void)executor.drain(); }
  };

  // Device evaluation of the first `count` targets at `times` (seconds after kEpoch): the
  // status code, then the f64 states [time, row, 6] when it succeeds.
  std::vector<std::byte> evaluate(const IPointScene& scene,
                                  const std::vector<double>& times,
                                  std::size_t count) {
    const std::size_t values = times.size() * count * 6;
    const std::size_t bytes = scene.evaluate_workspace_bytes(times.size(), count);
    void *workspace = nullptr, *state = nullptr;
    cudaStream_t stream = nullptr;
    cuda(cudaStreamCreate(&stream), "stream");
    cuda(cudaMalloc(&workspace, bytes ? bytes : 1), "workspace");
    cuda(cudaMalloc(&state, values ? values * sizeof(double) : 8), "state");
    std::vector<double> host(values, -9.0);
    cuda(cudaMemcpy(state, host.data(), values * sizeof(double), cudaMemcpyHostToDevice), "fill");
    ExecCtx ctx{};
    ctx.stream = stream;
    ctx.device = 0;
    ctx.workspace = {workspace, DType::u8, Device::cuda, 1, 0, 0, {std::int64_t(bytes)}};
    TensorView view{state,
                    DType::f64,
                    Device::cuda,
                    3,
                    0,
                    0,
                    {std::int64_t(times.size()), std::int64_t(count), 6}};
    const Status status = scene.evaluate({kEpoch}, times, count, view, ctx);
    cuda(cudaStreamSynchronize(stream), "synchronize");
    cuda(cudaMemcpy(host.data(), state, values * sizeof(double), cudaMemcpyDeviceToHost), "read");
    cudaFree(workspace);
    cudaFree(state);
    cudaStreamDestroy(stream);
    std::vector<std::byte> out(sizeof(StatusCode));
    std::memcpy(out.data(), &status.code, sizeof(StatusCode));
    if (is_ok(status)) {
      const auto* raw = reinterpret_cast<const std::byte*>(host.data());
      out.insert(out.end(), raw, raw + values * sizeof(double));
    } else {
      const std::string message = status.message ? status.message : "";
      out.insert(out.end(),
                 reinterpret_cast<const std::byte*>(message.data()),
                 reinterpret_cast<const std::byte*>(message.data()) + message.size());
    }
    return out;
  }

  // evaluate() one time at a time, concatenated as one call over all times would give them.
  std::vector<std::byte> evaluate_singly(const IPointScene& scene,
                                         const std::vector<double>& times,
                                         std::size_t count) {
    std::vector<std::byte> out(sizeof(StatusCode));
    StatusCode first = StatusCode::ok;
    for (const double t : times) {
      const std::vector<std::byte> one = evaluate(scene, {t}, count);
      std::memcpy(&first, one.data(), sizeof(StatusCode));
      if (first != StatusCode::ok) return one;
      out.insert(out.end(), one.begin() + sizeof(StatusCode), one.end());
    }
    std::memcpy(out.data(), &first, sizeof(StatusCode));
    return out;
  }

  // The host snapshot at each time, as evaluate() lays out its states.
  std::vector<std::byte> snapshots(const IPointScene& scene,
                                   const std::vector<double>& times,
                                   std::size_t count) {
    std::vector<PointTarget> rows(static_cast<std::size_t>(scene.target_capacity()));
    // Laid out as evaluate's [time, row, (position, velocity)].
    std::vector<double> laid;
    for (const double t : times) {
      std::size_t actual = 0;
      ok(scene.snapshot({kEpoch}, t, rows, actual), "snapshot");
      for (std::size_t i = 0; i < count; ++i) {
        for (int d = 0; d < 3; ++d) laid.push_back(rows[i].state.position_m[d]);
        for (int d = 0; d < 3; ++d) laid.push_back(rows[i].state.velocity_m_per_s[d]);
      }
    }
    std::vector<std::byte> out(sizeof(StatusCode));
    const StatusCode code = StatusCode::ok;
    std::memcpy(out.data(), &code, sizeof(StatusCode));
    const auto* raw = reinterpret_cast<const std::byte*>(laid.data());
    out.insert(out.end(), raw, raw + laid.size() * sizeof(double));
    return out;
  }

  StatusCode code_of(const std::vector<std::byte>& result) {
    StatusCode code{};
    std::memcpy(&code, result.data(), sizeof(StatusCode));
    return code;
  }

  std::string text_of(const std::vector<std::byte>& result) {
    return {reinterpret_cast<const char*>(result.data()) + sizeof(StatusCode),
            result.size() - sizeof(StatusCode)};
  }

  std::string number(double value) {
    char text[40];
    std::snprintf(text, sizeof(text), "%.17g", value);
    return text;
  }

  // A sampled body: `count` knots on a curve from t0 to t1, with attitudes.
  std::string sampled(int entity, double t0, double t1, int count, double offset) {
    std::string times = "[", positions = "[", attitudes = "[";
    for (int i = 0; i < count; ++i) {
      const double t = t0 + (t1 - t0) * i / (count - 1);
      const double yaw = 0.2 * t + 0.1 * offset, roll = 0.03 * std::sin(2 * t);
      const double w = std::cos(yaw / 2) * std::cos(roll / 2),
                   x = std::cos(yaw / 2) * std::sin(roll / 2),
                   y = std::sin(yaw / 2) * std::sin(roll / 2),
                   z = std::sin(yaw / 2) * std::cos(roll / 2);
      const char* comma = i ? ", " : "";
      times += comma + number(t);
      positions +=
          comma + ("[" + number(800 + 40 * offset + 30 * t + 2 * t * t) + ", " +
                   number(-50 + 10 * offset + 8 * std::sin(t)) + ", " + number(5 + offset) + "]");
      attitudes +=
          comma + ("[" + number(w) + ", " + number(x) + ", " + number(y) + ", " + number(z) + "]");
    }
    return "entity_id: " + std::to_string(entity) + "\nepoch_gps_ns: " + std::to_string(kEpoch) +
           "\ntimes_s: " + times + "]\npositions_m: " + positions + "]\nattitudes: " + attitudes +
           "]\n";
  }

  std::string target(int id, double x, double y, int entity = 0) {
    std::string row = "{id: " + std::to_string(id) + ", position_m: [" + number(x) + ", " +
                      number(y) + ", 1.5], velocity_m_s: [0.5, -0.25, 0.125], rcs_sqm: 3.0";
    if (entity) row += ", kinematics_entity: " + std::to_string(entity);
    return row + "}";
  }

  std::vector<double> query_times(std::size_t count, double t0, double t1) {
    std::vector<double> times;
    for (std::size_t i = 0; i < count; ++i)
      times.push_back(t0 + (t1 - t0) * (static_cast<double>(i) + 0.37 * std::sin(1.0 * i)) /
                               static_cast<double>(count));
    return times;
  }

  void batching() {
    Models models;
    const std::vector<Body> bodies = {
        {"curf.simulation.platform.track",
         "entity_id: 2\nkind: constant_turn_rate\nposition_m: [600, 40, 3]\nheading_rad: 0.4\n"
         "speed_m_s: 12\nturn_rate_rad_s: 0.07\nreference_epoch_gps_ns: " +
             std::to_string(kEpoch - 250000000) + "\n"},
        {"curf.simulation.platform.oscillation",
         "entity_id: 3\nsurge: [{amplitude_m: 0.4, period_s: 7}]\nheave: [{amplitude_m: 0.8, "
         "period_s: 5.5, phase_rad: 0.3}]\nroll: [{amplitude_rad: 0.06, period_s: 6}]\n"
         "pitch: [{amplitude_rad: 0.02, period_s: 4.5}]\nyaw: [{amplitude_rad: 0.01, period_s: "
         "9}]\n",
         true,
         2},
        {"curf.simulation.platform.track",
         "entity_id: 4\nkind: serpentine\nposition_m: [900, -80, 0]\nspeed_m_s: 9\n"
         "lateral_amplitude_m: 15\nwavelength_m: 400\n",
         false},
        {"curf.simulation.platform.sampled", sampled(5, -1.0, 2.0, 13, 1.0)}};
    const std::string scene_yaml = "epoch_gps_ns: " + std::to_string(kEpoch - 100000000) +
                                   "\ntargets: [" + target(1, 1000, 20) + ", " +
                                   target(2, 4, -1, 2) + ", " + target(3, -6, 2, 3) + ", " +
                                   target(4, 3, 0.5, 5) + ", " + target(5, -2, 1, 2) + "]\n";
    Fixture fixture(models, scene_yaml, bodies);
    ok(fixture.bound, "bind");
    const IPointScene& scene = *fixture.scene;
    const std::vector<double> times = query_times(300, -0.5, 1.75);

    const std::vector<std::byte> all = evaluate(scene, times, 5);
    ok({code_of(all), "batched evaluate"}, "batched evaluate");
    require(all == evaluate_singly(scene, times, 5),
            "300 times at once differ from one time at a time");
    require(all == snapshots(scene, times, 5), "the device states differ from the host snapshot");
    // Negative control: a scene whose sampled body differs by a millimeter somewhere differs.
    {
      std::vector<Body> moved = bodies;
      moved[3].yaml = sampled(5, -1.0, 2.0, 13, 1.0 + 1e-4);
      Fixture other(models, scene_yaml, moved);
      require(evaluate(*other.scene, times, 5) != all, "the comparison misses a moved body");
    }
    std::printf(
        "batching: 300 times x 5 rows (track, oscillation, sampled, scene frame) == one "
        "time at a time == host snapshots\n");

    // A query outside the sampled body's knots: the batched call fails as the one-time calls
    // do, with the refusal of the first failing time.
    std::vector<double> outside = query_times(40, 1.5, 2.5);
    const std::vector<std::byte> refused = evaluate(scene, outside, 5);
    require(code_of(refused) == StatusCode::not_supported &&
                text_of(refused).find("outside coverage") != std::string::npos,
            "a time outside the knots was not refused: " + text_of(refused));
    require(refused == evaluate_singly(scene, outside, 5),
            "the batched refusal differs from the one-time refusal");
    outside[3] = std::nan("");
    const std::vector<std::byte> nan_first = evaluate(scene, outside, 5);
    require(code_of(nan_first) == StatusCode::invalid_argument,
            "a NaN time before the uncovered ones was not reported first: " + text_of(nan_first));
    std::printf("batching: refusals as before (%s; %s)\n",
                text_of(refused).c_str(),
                text_of(nan_first).c_str());
  }

  // ---------------------------------------------------------------------------------------
  // Trajectory targets
  // ---------------------------------------------------------------------------------------

  // The shared knot grid: kKnots knots at kKnotEpoch + times_s, dyadic so that a query time
  // t = times_s[k] - 1 s after kEpoch is exactly knot k.
  constexpr std::int64_t kKnotEpoch = kEpoch - 1000000000;
  constexpr int kKnots = 16;

  std::vector<double> knot_times() {
    std::vector<double> times;
    for (int k = 0; k < kKnots; ++k) times.push_back(0.5 + k / 8.0 + (k % 3) / 1024.0);
    return times;
  }

  // Target i's knot position and velocity at knot time t (seconds after kKnotEpoch).
  std::array<double, 3> knot_position(int i, double t) {
    const double s = t - 1;
    return {1000 + 300 * i + 40 * s + 3 * s * s,
            -50 + 8 * std::sin(2 * s + i),
            5 + i + 0.5 * s * s * s};
  }
  std::array<double, 3> knot_velocity(int i, double t) {
    const double s = t - 1;
    return {40 + 6 * s, 16 * std::cos(2 * s + i), 1.5 * s * s};
  }

  std::string row3(const std::array<double, 3>& v) {
    return "[" + number(v[0]) + ", " + number(v[1]) + ", " + number(v[2]) + "]";
  }
  std::string rows3(int i,
                    const std::vector<double>& times,
                    std::array<double, 3> (*value)(int, double)) {
    std::string text = "[";
    for (std::size_t k = 0; k < times.size(); ++k)
      text += (k ? ", " : "") + row3(value(i, times[k]));
    return text + "]";
  }
  std::string list(const std::vector<double>& values) {
    std::string text = "[";
    for (std::size_t k = 0; k < values.size(); ++k) text += (k ? ", " : "") + number(values[k]);
    return text + "]";
  }

  // Targets with even i author their velocities; odd ones derive them.
  bool authored(int i) { return i % 2 == 0; }

  // A trajectory scene of `count` targets on the shared grid.
  std::string trajectory_scene(int count, const std::string& extra = "") {
    const std::vector<double> times = knot_times();
    std::string rows = "[";
    for (int i = 0; i < count; ++i) {
      rows += std::string(i ? ", " : "") + "{id: " + std::to_string(10 + i) +
              ", rcs_sqm: 2.5, positions_m: " + rows3(i, times, knot_position);
      if (authored(i)) rows += ", velocities_m_s: " + rows3(i, times, knot_velocity);
      rows += "}";
    }
    return extra + "trajectory: {epoch_gps_ns: " + std::to_string(kKnotEpoch) +
           ", times_s: " + list(times) + ", knot_capacity: 20, targets: " + rows + "]}\n";
  }

  // The same knots as one sampled body per target, each target at its body's origin.
  std::vector<Body> sampled_bodies(int count) {
    const std::vector<double> times = knot_times();
    std::vector<Body> bodies;
    for (int i = 0; i < count; ++i) {
      std::string yaml =
          "entity_id: " + std::to_string(i + 1) + "\nepoch_gps_ns: " + std::to_string(kKnotEpoch) +
          "\ntimes_s: " + list(times) + "\npositions_m: " + rows3(i, times, knot_position) + "\n";
      if (authored(i)) yaml += "velocities_m_s: " + rows3(i, times, knot_velocity) + "\n";
      bodies.push_back({"curf.simulation.platform.sampled", yaml});
    }
    return bodies;
  }
  std::string body_scene(int count) {
    std::string rows = "[";
    for (int i = 0; i < count; ++i)
      rows += std::string(i ? ", " : "") + "{id: " + std::to_string(10 + i) +
              ", rcs_sqm: 2.5, position_m: [0, 0, 0], kinematics_entity: " + std::to_string(i + 1) +
              "}";
    return "targets: " + rows + "]\n";
  }

  // Query times (s after kEpoch) inside the knots: every knot exactly, then points between.
  std::vector<double> trajectory_times() {
    std::vector<double> times;
    for (const double t : knot_times()) times.push_back(t - 1);
    for (const double t : query_times(250, -0.4999, 1.37)) times.push_back(t);
    return times;
  }

  std::vector<double> states_of(const std::vector<std::byte>& result) {
    std::vector<double> values((result.size() - sizeof(StatusCode)) / sizeof(double));
    std::memcpy(values.data(), result.data() + sizeof(StatusCode), values.size() * sizeof(double));
    return values;
  }

  // Largest absolute and relative difference of two state lists, printed; returns the
  // largest |a - b| / max(1, |b|).
  double report(const char* label, const std::vector<double>& a, const std::vector<double>& b) {
    require(a.size() == b.size(), std::string(label) + ": sizes differ");
    double max_abs = 0, max_rel = 0, scaled = 0;
    std::size_t differing = 0;
    for (std::size_t j = 0; j < a.size(); ++j) {
      const double diff = std::fabs(a[j] - b[j]);
      differing += diff != 0;
      max_abs = std::max(max_abs, diff);
      if (b[j] != 0) max_rel = std::max(max_rel, diff / std::fabs(b[j]));
      scaled = std::max(scaled, diff / std::max(1.0, std::fabs(b[j])));
    }
    std::printf("%s: %zu values, %zu differ, max |diff| %.3g, max relative %.3g%s\n",
                label,
                a.size(),
                differing,
                max_abs,
                max_rel,
                differing ? "" : " (bit-identical)");
    return scaled;
  }

  ITrajectoryScene& knots_of(IPointScene& scene) {
    auto* knots = dynamic_cast<ITrajectoryScene*>(&scene);
    require(knots != nullptr, "the point scene does not implement ITrajectoryScene");
    return *knots;
  }

  // Flat knot arrays of `count` targets on `times` (knot_position / knot_velocity), for
  // ITrajectoryScene; `velocities` empty when not wanted.
  struct Flat {
    std::vector<PointTarget> targets;
    std::vector<double> times, positions, velocities;
    TrajectoryKnots knots() const { return {{kKnotEpoch}, times, positions, velocities}; }
  };
  Flat flat(int count, const std::vector<double>& times, bool with_velocities, int first = 0) {
    Flat out;
    out.times = times;
    for (int i = first; i < first + count; ++i) {
      PointTarget target{};
      target.target_id = 10 + static_cast<std::uint64_t>(i);
      target.state.effective_rcs_sqm = 2.5;
      out.targets.push_back(target);
      for (const double t : times) {
        for (const double v : knot_position(i, t)) out.positions.push_back(v);
        if (with_velocities)
          for (const double v : knot_velocity(i, t)) out.velocities.push_back(v);
      }
    }
    return out;
  }

  // A trajectory scene configured from `flat`'s knots (authored velocities when present).
  std::string flat_scene(const Flat& f, const std::string& extra) {
    std::string rows = "[";
    const std::size_t count = f.times.size();
    for (std::size_t i = 0; i < f.targets.size(); ++i) {
      std::string positions = "[", velocities = "[";
      for (std::size_t k = 0; k < count; ++k) {
        const double* p = &f.positions[3 * (i * count + k)];
        positions += (k ? ", " : "") + row3({p[0], p[1], p[2]});
        if (!f.velocities.empty()) {
          const double* v = &f.velocities[3 * (i * count + k)];
          velocities += (k ? ", " : "") + row3({v[0], v[1], v[2]});
        }
      }
      rows += std::string(i ? ", " : "") + "{id: " + std::to_string(f.targets[i].target_id) +
              ", rcs_sqm: 2.5, positions_m: " + positions + "]";
      if (!f.velocities.empty()) rows += ", velocities_m_s: " + velocities + "]";
      rows += "}";
    }
    return extra + "trajectory: {epoch_gps_ns: " + std::to_string(kKnotEpoch) +
           ", times_s: " + list(f.times) + ", knot_capacity: 20, targets: " + rows + "]}\n";
  }

  // A configuration that must be refused with `text` in its message.
  void refused_config(Models& models, const std::string& yaml, const std::string& text) {
    ModelObject handle{};
    std::string message;
    const Status status = models.create(kScene, yaml, handle, message);
    if (is_ok(status)) destroy_model(handle);
    require(!is_ok(status) && message.find(text) != std::string::npos,
            "configuration was not refused with '" + text + "': " + message);
    std::printf("refused configuration: %s\n", message.c_str());
  }

  // A trajectory replacement that must be refused with `code` and `text`, changing nothing.
  void refused_update(IPointScene& scene,
                      const Flat& update,
                      StatusCode code,
                      const std::string& text,
                      const std::vector<double>& times,
                      std::size_t count = 6) {
    const std::vector<std::byte> before = evaluate(scene, times, count);
    const std::vector<std::byte> snap = snapshots(scene, times, count);
    ITrajectoryScene& knots = knots_of(scene);
    const Status checked = knots.check_trajectories(update.targets, update.knots());
    const Status replaced = knots.replace_trajectories(update.targets, update.knots());
    const std::string message = replaced.message ? replaced.message : "";
    require(
        checked.code == code && replaced.code == code && message.find(text) != std::string::npos,
        "replacement was not refused with '" + text + "': " + message);
    require(evaluate(scene, times, count) == before && snapshots(scene, times, count) == snap,
            "a refused replacement changed the scene");
    std::printf("refused replacement: %s\n", message.c_str());
  }

  // The comparison of trajectory states with the same knots as one sampled body per target:
  // the same locate_knot and hermite_knot arithmetic on both routes. On x86-64 (no FMA
  // contraction on the host or in the trajectory kernel) the states are byte-identical, and
  // compared byte for byte; elsewhere, or with CURF_TEST_TOLERANCE_COMPARISON defined,
  // |diff| <= 1e-12 max(1, |value|).
#if defined(__x86_64__) && !defined(CURF_TEST_TOLERANCE_COMPARISON)
  constexpr bool kByteComparison = true;
#else
  constexpr bool kByteComparison = false;
#endif
  constexpr double kRouteTolerance = 1e-12;

  // Whether the sampled-body route's result `route` matches the trajectory scene's `all` under
  // the selected comparison; the differences are printed under `label`.
  bool route_matches(const char* label,
                     const std::vector<std::byte>& all,
                     const std::vector<std::byte>& route) {
    const double scaled = report(label, states_of(all), states_of(route));
    if constexpr (kByteComparison)
      return route == all;
    else
      return scaled <= kRouteTolerance;
  }

  // `result` with state value `index` moved by `delta` max(1, |value|).
  std::vector<std::byte> perturbed(std::vector<std::byte> result, std::size_t index, double delta) {
    const std::size_t offset = sizeof(StatusCode) + index * sizeof(double);
    double value = 0;
    std::memcpy(&value, result.data() + offset, sizeof(value));
    value += delta * std::max(1.0, std::fabs(value));
    std::memcpy(result.data() + offset, &value, sizeof(value));
    return result;
  }

  // The trajectory states `all` of `targets` targets at `times` against the same knots as one
  // sampled body per target, each target at its body's origin, under the selected comparison
  // (printed). With `controls`, one state of the route moved by 1e-10 max(1, |value|) must be
  // reported as a mismatch, and one moved by 2.5e-13 max(1, |value|) must still match.
  void sampled_route(Models& models,
                     const std::vector<double>& times,
                     const std::vector<std::byte>& all,
                     int targets,
                     bool controls) {
    Fixture bodies(models, body_scene(targets), sampled_bodies(targets));
    ok(bodies.bound, "bind bodies");
    const std::vector<std::byte> route = evaluate(*bodies.scene, times, targets);
    ok({code_of(route), text_of(route).c_str()}, "sampled-body evaluate");
    std::printf("comparison of the sampled-body route: %s\n",
                kByteComparison ? "byte equality" : "tolerance 1e-12 max(1, |value|)");
    require(route_matches("trajectory vs sampled bodies (states)", all, route),
            kByteComparison ? "trajectory states are not byte-identical to the sampled-body route"
                            : "trajectory states differ from the sampled-body route");
    if (!controls) return;
    const std::size_t index = states_of(route).size() / 2;
    require(!route_matches("negative control: one route state moved by 1e-10 max(1, |value|)",
                           all,
                           perturbed(route, index, 100 * kRouteTolerance)),
            "the comparison accepted a state moved beyond its tolerance");
    const std::vector<std::byte> within = perturbed(route, index, 0.25 * kRouteTolerance);
    require(
        within != route &&
            route_matches("control: one route state moved by 2.5e-13 max(1, |value|)", all, within),
        "the comparison refused a state moved within its tolerance");
  }

  void trajectory() {
    Models models;
    const std::vector<double> times = trajectory_times();
    constexpr int kTargets = 5;

    // Host mirror == device, bit for bit, and one call == one time at a time.
    Fixture fixture(models, trajectory_scene(kTargets, "target_capacity: 8\n"), {});
    ok(fixture.bound, "bind");
    IPointScene& scene = *fixture.scene;
    const std::vector<std::byte> all = evaluate(scene, times, kTargets);
    ok({code_of(all), text_of(all).c_str()}, "trajectory evaluate");
    require(all == snapshots(scene, times, kTargets),
            "the device trajectory states differ from the host snapshot");
    require(all == evaluate_singly(scene, times, kTargets),
            "all times at once differ from one time at a time");
    // The knot row exactly at every knot, authored or derived.
    const std::vector<double> states = states_of(all);
    for (int k = 0; k < kKnots; ++k)
      for (int i = 0; i < kTargets; ++i) {
        const double* row = &states[6 * (std::size_t(k) * kTargets + std::size_t(i))];
        const std::array<double, 3> p = knot_position(i, knot_times()[std::size_t(k)]);
        require(std::memcmp(row, p.data(), sizeof(p)) == 0,
                "an exact knot does not return the knot position");
        if (authored(i)) {
          const std::array<double, 3> v = knot_velocity(i, knot_times()[std::size_t(k)]);
          require(std::memcmp(row + 3, v.data(), sizeof(v)) == 0,
                  "an exact knot does not return the knot velocity");
        }
      }
    std::printf(
        "trajectory: %zu times (every knot, first and last included, and between knots) x %d "
        "targets (authored and derived velocities): device == host snapshot == one time at a "
        "time, bit for bit\n",
        times.size(),
        kTargets);

    // Against one sampled body per target, each target at its body's origin.
    sampled_route(models, times, all, kTargets, false);

    // Constant-velocity knots against a constant-velocity scene-frame target, with authored
    // velocities and with derived ones (centered differences of a line, exact to rounding).
    {
      const std::array<double, 3> p0{1234.5, -321.25, 17.0}, u{-55.5, 12.25, 0.75};
      const std::string cv = "epoch_gps_ns: " + std::to_string(kKnotEpoch) +
                             "\ntargets: [{id: 10, rcs_sqm: 2.5, position_m: " + row3(p0) +
                             ", velocity_m_s: " + row3(u) + "}]\n";
      Fixture linear(models, cv, {});
      ok(linear.bound, "bind");
      const std::vector<double> expected = states_of(evaluate(*linear.scene, times, 1));
      for (const bool with_velocities : {true, false}) {
        Flat line;
        line.times = knot_times();
        line.targets.resize(1);
        line.targets[0].target_id = 10;
        line.targets[0].state.effective_rcs_sqm = 2.5;
        for (const double t : line.times)
          for (std::size_t d = 0; d < 3; ++d) {
            line.positions.push_back(p0[d] + u[d] * t);
            if (with_velocities) line.velocities.push_back(u[d]);
          }
        Fixture knots(models, flat_scene(line, ""), {});
        ok(knots.bound, "bind");
        const double scaled =
            report(with_velocities ? "constant-velocity knots (authored velocities) vs a "
                                     "constant-velocity target"
                                   : "constant-velocity knots (derived velocities) vs a "
                                     "constant-velocity target",
                   states_of(evaluate(*knots.scene, times, 1)),
                   expected);
        require(scaled <= 1e-12, "constant-velocity knots differ from a constant velocity");
      }
    }

    // Coverage: a time outside the knots fails with the scene's refusal, the first failing
    // time in order; a NaN before it is reported first.
    {
      std::vector<double> outside = query_times(40, 1.0, 1.9);
      const std::vector<std::byte> refused = evaluate(scene, outside, kTargets);
      require(code_of(refused) == StatusCode::not_supported &&
                  text_of(refused) == "point scene trajectory query is outside coverage",
              "a time after the last knot was not refused: " + text_of(refused));
      require(refused == evaluate_singly(scene, outside, kTargets),
              "the refusal differs from one time at a time");
      std::vector<PointTarget> rows(8);
      std::size_t count = 0;
      Status status = scene.snapshot({kEpoch}, -0.5000001, rows, count);
      require(status.code == StatusCode::not_supported, "a snapshot before the first knot ran");
      outside[2] = std::nan("");
      const std::vector<std::byte> nan_first = evaluate(scene, outside, kTargets);
      require(code_of(nan_first) == StatusCode::invalid_argument,
              "a NaN time before the uncovered ones was not reported first");
      std::printf("coverage: %s (code %d); before the first knot too; NaN first: %s\n",
                  text_of(refused).c_str(),
                  static_cast<int>(StatusCode::not_supported),
                  text_of(nan_first).c_str());
    }

    // Replacement: equals a scene configured with the new knots; counts up and down.
    {
      const std::vector<double> grid = knot_times();
      std::vector<double> fewer(grid.begin() + 2, grid.begin() + 9);
      std::vector<double> more = grid;
      for (int k = 0; k < 4; ++k) more.push_back(more.back() + 0.0625);
      std::vector<double> fewer_times, more_times;
      for (const double t : times)
        if (t + 1 >= fewer.front() && t + 1 <= fewer.back()) fewer_times.push_back(t);
      for (const double t : more) more_times.push_back(t - 1 - 0.01);
      more_times.front() = more.front() - 1;
      const struct {
        Flat update;
        const std::vector<double>* times;
      } cases[] = {{flat(3, fewer, true, 4), &fewer_times},
                   {flat(8, more, false, 1), &more_times},
                   {flat(0, fewer, false), &fewer_times},
                   {flat(6, grid, true), &times}};
      for (const auto& c : cases) {
        ITrajectoryScene& knots = knots_of(scene);
        ok(knots.check_trajectories(c.update.targets, c.update.knots()), "check");
        ok(knots.replace_trajectories(c.update.targets, c.update.knots()), "replace");
        const std::size_t n = c.update.targets.size();
        Fixture fresh(models, flat_scene(c.update, "target_capacity: 8\n"), {});
        ok(fresh.bound, "bind fresh");
        const std::vector<std::byte> replaced = evaluate(scene, *c.times, n);
        require(replaced == evaluate(*fresh.scene, *c.times, n),
                "a replaced trajectory differs from a fresh scene with its knots");
        require(replaced == snapshots(scene, *c.times, n),
                "a replaced trajectory differs from its host snapshot");
        std::vector<PointTarget> rows(8);
        std::size_t count = 99;
        ok(scene.snapshot({kEpoch}, (*c.times)[0], rows, count), "snapshot");
        require(count == n && (!n || rows[n - 1].target_id == c.update.targets[n - 1].target_id),
                "the replaced snapshot has other targets");
        std::printf("replacement: %zu targets x %zu knots == a fresh scene, bit for bit\n",
                    n,
                    c.update.times.size());
      }

      // Refusals change nothing (the scene holds 6 targets on the full grid now).
      Flat valid = flat(2, grid, true);
      refused_update(scene, flat(9, grid, true), StatusCode::work_limit, "capacity", times);
      std::vector<double> long_grid = more;
      for (int k = 0; k < 4; ++k) long_grid.push_back(long_grid.back() + 0.25);
      refused_update(scene,
                     flat(2, long_grid, true),
                     StatusCode::work_limit,
                     "knot_capacity",
                     times);
      Flat bad = valid;
      std::swap(bad.times[3], bad.times[4]);
      refused_update(scene, bad, StatusCode::invalid_argument, "increase strictly", times);
      bad = valid;
      bad.times[5] = bad.times[4];
      refused_update(scene, bad, StatusCode::invalid_argument, "increase strictly", times);
      bad = valid;
      bad.positions[7] = std::numeric_limits<double>::infinity();
      refused_update(scene, bad, StatusCode::invalid_argument, "finite", times);
      bad = valid;
      bad.velocities[4] = std::nan("");
      refused_update(scene, bad, StatusCode::invalid_argument, "finite", times);
      bad = valid;
      bad.times[0] = std::nan("");
      refused_update(scene, bad, StatusCode::invalid_argument, "finite", times);
      bad = valid;
      bad.positions.pop_back();
      refused_update(scene, bad, StatusCode::invalid_argument, "three values per", times);
      bad = valid;
      bad.velocities.push_back(0);
      refused_update(scene, bad, StatusCode::invalid_argument, "three values per", times);
      bad = valid;
      bad.times.clear();
      bad.positions.clear();
      bad.velocities.clear();
      refused_update(scene, bad, StatusCode::invalid_argument, "at least one knot", times);
      bad = valid;
      bad.targets[1].state.effective_rcs_sqm = -1;
      refused_update(scene, bad, StatusCode::invalid_argument, "target is invalid", times);
      bad = valid;
      bad.positions[0] = 1e308;  // knot 0's derived velocity overflows
      bad.positions[3] = -1e308;
      bad.velocities.clear();
      refused_update(scene, bad, StatusCode::invalid_argument, "overflows", times);
      bad = valid;
      bad.times[1] = 1e12;  // beyond the representable 2^35 s
      for (std::size_t k = 2; k < bad.times.size(); ++k) bad.times[k] = 1e12 + double(k);
      refused_update(scene, bad, StatusCode::invalid_argument, "representable", times);
      {
        const TrajectoryKnots null{{kKnotEpoch}, {static_cast<const double*>(nullptr), 3}, {}, {}};
        const Status status = knots_of(scene).check_trajectories({}, null);
        require(status.code == StatusCode::invalid_argument &&
                    std::string(status.message).find("arrays are invalid") != std::string::npos,
                "a null knot array was not refused");
      }
      // A plain replacement on a trajectory scene is refused.
      const Status plain = scene.check_targets({kEpoch}, valid.targets);
      require(plain.code == StatusCode::invalid_argument &&
                  std::string(plain.message).find("trajectory") != std::string::npos,
              "a plain replacement on a trajectory scene was not refused");
      require(scene.replace_targets({kEpoch}, valid.targets).code == StatusCode::invalid_argument,
              "a plain replacement on a trajectory scene ran");
      std::printf("refused plain replacement: %s\n", plain.message);
      // A valid replacement after the refusals works.
      ok(knots_of(scene).replace_trajectories(valid.targets, valid.knots()), "replace");
      require(evaluate(scene, times, 2) == snapshots(scene, times, 2),
              "the replacement after the refusals differs from its snapshot");
    }

    // A trajectory update on a plain scene is refused.
    {
      Fixture plain(models, "targets: [" + target(1, 1000, 20) + "]\n", {});
      ok(plain.bound, "bind");
      const Flat update = flat(1, knot_times(), true);
      const Status status =
          knots_of(*plain.scene).check_trajectories(update.targets, update.knots());
      require(status.code == StatusCode::invalid_argument &&
                  std::string(status.message).find("no trajectory") != std::string::npos,
              "a trajectory update on a plain scene was not refused");
      std::printf("refused trajectory update on a plain scene: %s\n", status.message);
    }

    // Zero targets with spare capacity: empty at any time, then filled and emptied.
    {
      Fixture empty(models,
                    "target_capacity: 3\ntrajectory: {epoch_gps_ns: " + std::to_string(kKnotEpoch) +
                        ", times_s: [1.0], knot_capacity: 20}\n",
                    {});
      ok(empty.bound, "bind");
      std::vector<PointTarget> rows(3);
      std::size_t count = 9;
      ok(empty.scene->snapshot({kEpoch}, 123.0, rows, count), "empty snapshot outside the knots");
      require(count == 0 && empty.scene->target_capacity() == 3, "the empty scene is not empty");
      ok({code_of(evaluate(*empty.scene, times, 0)), "empty evaluate"}, "empty evaluate");
      const Flat update = flat(3, knot_times(), false);
      ok(knots_of(*empty.scene).replace_trajectories(update.targets, update.knots()), "fill");
      require(evaluate(*empty.scene, times, 3) == snapshots(*empty.scene, times, 3),
              "the filled scene differs from its snapshot");
      Fixture fresh(models, flat_scene(update, "target_capacity: 3\n"), {});
      require(evaluate(*empty.scene, times, 3) == evaluate(*fresh.scene, times, 3),
              "the filled scene differs from a fresh one");
      const Flat none = flat(0, {2.0}, false);
      ok(knots_of(*empty.scene).replace_trajectories(none.targets, none.knots()), "empty");
      ok(empty.scene->snapshot({kEpoch}, -50.0, rows, count), "emptied snapshot");
      require(count == 0, "the emptied scene is not empty");
      std::printf("zero targets with capacity 3: empty, filled to 3, emptied again\n");
    }

    // Configuration refusals.
    const std::string grid = "epoch_gps_ns: " + std::to_string(kKnotEpoch) + ", times_s: [1, 2]";
    const std::string row = "rcs_sqm: 1, positions_m: [[0, 0, 0], [1, 0, 0]]";
    refused_config(models,
                   "trajectory: {" + grid + ", targets: [{" + row + ", kinematics_entity: 1}]}\n",
                   "kinematics_entity");
    refused_config(models,
                   "trajectory: {" + grid + ", targets: [{" + row + ", position_m: [0, 0, 0]}]}\n",
                   "position_m");
    refused_config(models,
                   "targets: [" + target(1, 0, 0) + "]\ntrajectory: {" + grid + "}\n",
                   "targets and trajectory are exclusive");
    refused_config(models,
                   "epoch_gps_ns: 5\ntrajectory: {" + grid + "}\n",
                   "epoch_gps_ns does not apply");
    refused_config(models,
                   "trajectory: {epoch_gps_ns: 0, times_s: [2, 1], targets: [{" + row + "}]}\n",
                   "increase strictly");
    refused_config(
        models,
        "trajectory: {" + grid + ", targets: [{rcs_sqm: 1, positions_m: [[0, 0, 0]]}]}\n",
        "one row per knot");
    refused_config(
        models,
        "trajectory: {" + grid + ", targets: [{" + row + ", velocities_m_s: [[0, 0, 0]]}]}\n",
        "one row per knot");
    refused_config(models, "trajectory: {" + grid + ", knot_capacity: 1}\n", "knot_capacity");
    refused_config(models,
                   "target_capacity: 0\ntrajectory: {" + grid + ", targets: [{" + row + "}]}\n",
                   "target_capacity");
    refused_config(models,
                   "trajectory: {" + grid + ", targets: [{positions_m: [[0, 0, 0], [1, 0, 0]]}]}\n",
                   "rcs_sqm");
    refused_config(models, "trajectory: {times_s: [1]}\n", "epoch_gps_ns");
    {
      Fixture bound(models,
                    "trajectory: {" + grid + ", targets: [{" + row + "}]}\n",
                    {{"curf.simulation.platform.linear", "entity_id: 1\nposition_m: [0, 0, 0]\n"}});
      require(!is_ok(bound.bound) &&
                  std::string(bound.bound.message).find("kinematics") != std::string::npos,
              "a trajectory scene bound a kinematics model");
      std::printf("refused binding: %s\n", bound.bound.message);
    }
  }

  // Peak resident set size of this process in bytes.
  std::size_t peak_rss() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    return static_cast<std::size_t>(usage.ru_maxrss) * 1024;
  }

  // `yaml` with every "knot_capacity: 20" replaced by `replacement` (empty: removed).
  std::string with_capacity(std::string yaml, const std::string& replacement) {
    const std::string from = ", knot_capacity: 20";
    for (std::size_t at = yaml.find(from); at != std::string::npos; at = yaml.find(from))
      yaml.replace(at, from.size(), replacement.empty() ? "" : ", knot_capacity: " + replacement);
    return yaml;
  }

  // Storage limits, the interpolation bound and edge cases of trajectory scenes.
  void trajectory_limits() {
    Models models;
    const std::string epoch = "epoch_gps_ns: " + std::to_string(kKnotEpoch);

    // A knot_capacity of 2^31 - 1 with three authored knots: configuration keeps only the
    // authored knots, and prepare refuses the reservation (its host table alone would be
    // 48 x 2^31 bytes) against the 64 MiB host budget. The same for a sampled body.
    {
      // A small scene first, so the CUDA context and the executor's own memory are in place
      // before the peak RSS is read.
      { Fixture warm(models, trajectory_scene(1, "target_capacity: 1\n"), {}); }
      const std::size_t rss = peak_rss();
      const auto begin = std::chrono::steady_clock::now();
      Fixture huge(models,
                   "trajectory: {" + epoch +
                       ", times_s: [1, 2, 3], knot_capacity: 2147483647, targets: [{rcs_sqm: 1, "
                       "positions_m: [[0, 0, 0], [1, 0, 0], [2, 0, 0]]}]}\n",
                   {},
                   false);
      const double seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
      const std::size_t grown = peak_rss() - rss;
      ok(huge.bound, "bind");
      require(huge.prepared.code == StatusCode::work_limit,
              std::string("a huge knot_capacity was not refused at prepare with work_limit: ") +
                  (huge.prepared.message ? huge.prepared.message : ""));
      require(seconds < 2 && grown < (std::size_t{64} << 20),
              "configuring a huge knot_capacity took " + std::to_string(seconds) + " s and " +
                  std::to_string(grown) + " bytes");
      std::printf(
          "trajectory knot_capacity 2^31-1: configured in %.3f s (peak RSS +%zu bytes), prepare "
          "refused with work_limit (%s)\n",
          seconds,
          grown,
          huge.prepared.message);

      const auto start = std::chrono::steady_clock::now();
      Fixture body(models,
                   body_scene(1),
                   {{"curf.simulation.platform.sampled",
                     sampled_bodies(1).front().yaml + "knot_capacity: 2147483647\n"}},
                   false);
      const double body_seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      const std::string message = body.prepared.message ? body.prepared.message : "";
      // The executor reports its own message; the model's ("sampled motion knot_capacity
      // exceeds the host memory budget") goes to the log.
      require(body.prepared.code == StatusCode::work_limit,
              "a sampled body's huge knot_capacity was not refused at prepare: " + message);
      require(body_seconds < 2, "configuring a sampled body's huge knot_capacity was slow");
      std::printf("sampled knot_capacity 2^31-1: configured in %.3f s, prepare refused (%s)\n",
                  body_seconds,
                  message.c_str());
    }

    // The interpolation bound: P, P/h, V and hV at most DBL_MAX/8 on every interval.
    {
      const std::string grid = epoch + ", times_s: [1, 2]";
      refused_config(models,
                     "trajectory: {" + grid +
                         ", targets: [{rcs_sqm: 1, positions_m: [[0, 0, 0], [1, 0, 0]], "
                         "velocities_m_s: [[1e308, 0, 0], [0, 0, 0]]}]}\n",
                     "knots can overflow the interpolation");
      refused_config(models,
                     "trajectory: {" + epoch +
                         ", times_s: [1, 1.0000000001], targets: [{rcs_sqm: 1, positions_m: "
                         "[[1e300, 0, 0], [1e300, 0, 0]], velocities_m_s: [[0, 0, 0], [0, 0, "
                         "0]]}]}\n",
                     "knots can overflow the interpolation");
      refused_config(models,
                     "trajectory: {" + grid +
                         ", targets: [{rcs_sqm: 1, positions_m: [[1.7e308, 0, 0], [1.7e308, 0, "
                         "0]]}]}\n",
                     "knots can overflow the interpolation");

      // Accepted just inside the bound: every interpolated state is finite, on the device and
      // the host alike.
      const double big = 2.0e307;
      const std::string accepted =
          "target_capacity: 2\ntrajectory: {" + grid +
          ", targets: [{rcs_sqm: 1, positions_m: [[2e307, -1e300, 5], [-2e307, 1e300, 5]], "
          "velocities_m_s: [[2e307, 0, 0], [-2e307, 0, 0]]}]}\n";
      Fixture large(models, accepted, {});
      ok(large.bound, "bind");
      // Knots 1 s and 2 s after kKnotEpoch are 0 s and 1 s after kEpoch.
      std::vector<double> inside;
      for (int i = 0; i <= 64; ++i) inside.push_back(i / 64.0);
      const std::vector<std::byte> states = evaluate(*large.scene, inside, 1);
      ok({code_of(states), text_of(states).c_str()}, "evaluate inside the bound");
      for (const double value : states_of(states))
        require(std::isfinite(value), "an accepted trajectory gave a nonfinite state");
      require(states == snapshots(*large.scene, inside, 1),
              "the bounded trajectory's device states differ from the host");
      std::printf(
          "interpolation bound: |p|, |v| = %g on a 1 s interval accepted, all %zu "
          "states finite; 1e308 m/s, 1e300 m over 1e-10 s and 1.7e308 m refused\n",
          big,
          states_of(states).size());

      // check_trajectories refuses the same knots, changing nothing.
      Flat over = flat(1, {1.0, 2.0}, true);
      over.velocities[0] = 1e308;
      refused_update(*large.scene,
                     over,
                     StatusCode::invalid_argument,
                     "knots can overflow the interpolation",
                     inside,
                     1);
      Flat close = flat(1, {1.0, 1.0000000001}, true);
      close.positions[0] = close.positions[3] = 1e300;
      refused_update(*large.scene,
                     close,
                     StatusCode::invalid_argument,
                     "knots can overflow the interpolation",
                     inside,
                     1);
    }

    // knot_capacity equal to the knot count: the same states as no knot_capacity, and a
    // replacement may use exactly that many knots, not one more.
    {
      const Flat authored = flat(3, knot_times(), true);
      Fixture exact(models, with_capacity(flat_scene(authored, "target_capacity: 3\n"), "16"), {});
      Fixture implicit(models, with_capacity(flat_scene(authored, "target_capacity: 3\n"), ""), {});
      const std::vector<double> times = trajectory_times();
      require(evaluate(*exact.scene, times, 3) == evaluate(*implicit.scene, times, 3),
              "knot_capacity equal to the knot count changes the states");
      const Flat same_count = flat(2, knot_times(), false, 1);
      ok(knots_of(*exact.scene).replace_trajectories(same_count.targets, same_count.knots()),
         "replace with knot_capacity knots");
      Fixture fresh(models, flat_scene(same_count, "target_capacity: 3\n"), {});
      require(evaluate(*exact.scene, times, 2) == evaluate(*fresh.scene, times, 2),
              "a replacement at the knot capacity differs from a fresh scene");
      std::vector<double> more = knot_times();
      more.push_back(more.back() + 0.25);
      refused_update(*exact.scene,
                     flat(2, more, true),
                     StatusCode::work_limit,
                     "knot_capacity",
                     times,
                     2);
      std::printf(
          "knot_capacity == knot count: equals the default; 16 knots replace, 17 refused\n");
    }

    // A single-knot trajectory at re-arm: exact at its knot, outside coverage elsewhere, and
    // a later replacement with many knots works again.
    {
      Fixture scene(models, trajectory_scene(2, "target_capacity: 4\n"), {});
      const double knot = 1.25;
      const std::vector<double> at{knot - 1};
      for (const bool with_velocities : {true, false}) {
        const Flat one = flat(2, {knot}, with_velocities);
        ok(knots_of(*scene.scene).replace_trajectories(one.targets, one.knots()), "one knot");
        Fixture fresh(models, flat_scene(one, "target_capacity: 4\n"), {});
        const std::vector<std::byte> here = evaluate(*scene.scene, at, 2);
        ok({code_of(here), text_of(here).c_str()}, "evaluate at the knot");
        require(here == evaluate(*fresh.scene, at, 2) && here == snapshots(*scene.scene, at, 2),
                "a single-knot replacement differs from a fresh scene");
        const std::vector<double> state = states_of(here);
        require(state[3] == (with_velocities ? knot_velocity(0, knot)[0] : 0.0),
                "a single knot's velocity is not the given or zero one");
        require(code_of(evaluate(*scene.scene, {knot - 1 + 1e-6}, 2)) == StatusCode::not_supported,
                "a time beside the single knot was not refused");
      }
      const Flat many = flat(2, knot_times(), true);
      ok(knots_of(*scene.scene).replace_trajectories(many.targets, many.knots()), "many knots");
      require(evaluate(*scene.scene, trajectory_times(), 2) ==
                  snapshots(*scene.scene, trajectory_times(), 2),
              "the replacement after a single knot differs from its snapshot");
      std::printf("single-knot replacement: equals a fresh scene at its knot, refuses beside it\n");
    }

    // target_capacity 0 with a trajectory: prepared without tables, always empty; one target is
    // refused (work_limit), new knots with no target are accepted.
    {
      Fixture empty(
          models,
          "target_capacity: 0\ntrajectory: {" + epoch + ", times_s: [1, 2], knot_capacity: 4}\n",
          {});
      ok(empty.bound, "bind");
      std::vector<PointTarget> rows(1);
      std::size_t count = 9;
      ok(empty.scene->snapshot({kEpoch}, 50.0, rows, count), "empty snapshot");
      require(count == 0 && empty.scene->target_capacity() == 0, "the scene is not empty");
      ok({code_of(evaluate(*empty.scene, {0.5}, 0)), "empty evaluate"}, "empty evaluate");
      const Flat one = flat(1, {1.0, 2.0}, true);
      const Status refused = knots_of(*empty.scene).check_trajectories(one.targets, one.knots());
      require(refused.code == StatusCode::work_limit, "a target beyond capacity 0 was accepted");
      const Flat none = flat(0, {1.0, 3.0, 4.0}, false);
      ok(knots_of(*empty.scene).replace_trajectories(none.targets, none.knots()), "no target");
      std::printf("target_capacity 0: empty, one target refused (%s), new knots accepted\n",
                  refused.message);
    }
  }

  // The trajectory part of `trajectory` that compares with the sampled-body route, under the
  // tolerance comparison, with its controls. Fails when the executable compares byte for
  // byte.
  void trajectory_tolerance() {
    require(!kByteComparison,
            "the tolerance comparison was selected, but this executable compares the "
            "sampled-body route byte for byte (CURF_TEST_TOLERANCE_COMPARISON is not defined)");
    Models models;
    const std::vector<double> times = trajectory_times();
    constexpr int kTargets = 5;
    Fixture fixture(models, trajectory_scene(kTargets, "target_capacity: 8\n"), {});
    ok(fixture.bound, "bind");
    const std::vector<std::byte> all = evaluate(*fixture.scene, times, kTargets);
    ok({code_of(all), text_of(all).c_str()}, "trajectory evaluate");
    // The states were written (evaluate() pre-fills its buffer with a sentinel): they equal
    // the host snapshot, so the route comparison below compares evaluated states.
    require(all == snapshots(*fixture.scene, times, kTargets),
            "the device trajectory states differ from the host snapshot");
    sampled_route(models, times, all, kTargets, true);
  }

  // What the process writes to stderr, where the SDK logs, between construction and text();
  // text() repeats it on the real stderr.
  class StderrCapture {
    std::FILE* file_ = std::tmpfile();
    int saved_ = -1;

   public:
    StderrCapture() {
      require(file_ != nullptr, "stderr capture file");
      std::fflush(stderr);
      saved_ = dup(2);
      require(saved_ >= 0 && dup2(fileno(file_), 2) >= 0, "stderr capture redirection");
    }
    StderrCapture(const StderrCapture&) = delete;
    StderrCapture& operator=(const StderrCapture&) = delete;
    ~StderrCapture() {
      (void)text();
      std::fclose(file_);
    }
    std::string text() {
      if (saved_ < 0) return {};
      std::fflush(stderr);
      dup2(saved_, 2);
      close(saved_);
      saved_ = -1;
      std::string out;
      std::rewind(file_);
      char buffer[512];
      for (std::size_t n; (n = std::fread(buffer, 1, sizeof(buffer), file_)) > 0;)
        out.append(buffer, n);
      std::fputs(out.c_str(), stderr);
      return out;
    }
  };

  std::size_t occurrences(const std::string& text, const std::string& part) {
    std::size_t count = 0;
    for (std::size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1))
      ++count;
    return count;
  }

  // `text` holds exactly one shared-ID warning, and it contains `expected`.
  void warned_once(const std::string& text, const std::string& expected, const std::string& what) {
    require(occurrences(text, "share their RCS fluctuation draws") == 1,
            what + ": expected one shared-ID warning, got: " + text);
    require(text.find(expected) != std::string::npos,
            what + ": the warning does not contain '" + expected + "': " + text);
  }
  void not_warned(const std::string& text, const std::string& what) {
    require(occurrences(text, "share their RCS fluctuation draws") == 0,
            what + ": unexpected shared-ID warning: " + text);
  }

  void shared_ids() {
    Models models;
    // Explicit repeats: targets[2] and targets[3] repeat targets[0]'s ID; one warning names the
    // first repeat in list order.
    {
      StderrCapture capture;
      Fixture fixture(models,
                      "targets: [" + target(4, 1000, 20) + ", " + target(5, 1100, 20) + ", " +
                          target(4, 1200, 20) + ", " + target(4, 1300, 20) + "]\n",
                      {});
      ok(fixture.bound, "bind");
      warned_once(capture.text(),
                  "curf.simulation.scene.points: targets[2] has the id 4 of targets[0] (2 "
                  "targets repeat an earlier target's id)",
                  "explicit repeats");
    }
    // An omitted ID is the target's list index: targets[1] (index 1) repeats targets[0]'s 1.
    {
      StderrCapture capture;
      Fixture fixture(
          models,
          "targets: [" + target(1, 1000, 20) + ", {position_m: [1100, 20, 1.5], rcs_sqm: 3.0}]\n",
          {});
      ok(fixture.bound, "bind");
      warned_once(capture.text(),
                  "targets[1] has the id 1 of targets[0] (1 target repeats",
                  "an omitted ID equal to an explicit one");
    }
    // Trajectory targets.
    {
      Flat repeated = flat(3, knot_times(), false);
      repeated.targets[1].target_id = repeated.targets[0].target_id;
      StderrCapture capture;
      Fixture fixture(models, flat_scene(repeated, ""), {});
      ok(fixture.bound, "bind");
      warned_once(capture.text(),
                  "trajectory.targets[1] has the id 10 of trajectory.targets[0]",
                  "trajectory repeats");
    }
    // Distinct IDs: no warning; the first replacement that shares an ID warns, later ones do
    // not.
    {
      StderrCapture capture;
      Fixture fixture(models,
                      "target_capacity: 3\ntargets: [" + target(1, 1000, 20) + ", " +
                          target(2, 1100, 20) + "]\n",
                      {});
      ok(fixture.bound, "bind");
      const std::string configured = capture.text();
      not_warned(configured, "distinct IDs");
      std::vector<PointTarget> rows(3);
      for (std::size_t i = 0; i < rows.size(); ++i) {
        rows[i].target_id = 7 + i;
        rows[i].state.effective_rcs_sqm = 1.0;
      }
      {
        StderrCapture distinct;
        ok(fixture.scene->replace_targets({kEpoch}, rows), "distinct replacement");
        not_warned(distinct.text(), "a distinct replacement");
      }
      rows[2].target_id = 8;
      {
        StderrCapture first;
        ok(fixture.scene->replace_targets({kEpoch}, rows), "first shared replacement");
        warned_once(first.text(),
                    "replacement targets[2] has the id 8 of replacement targets[1]",
                    "the first shared replacement");
      }
      {
        StderrCapture second;
        ok(fixture.scene->replace_targets({kEpoch}, rows), "second shared replacement");
        not_warned(second.text(), "the second shared replacement");
      }
    }
    // A replacement with another count: fewer targets, two of them sharing an ID.
    {
      Fixture fixture(models,
                      "target_capacity: 3\ntargets: [" + target(1, 1000, 20) + ", " +
                          target(2, 1100, 20) + ", " + target(3, 1200, 20) + "]\n",
                      {});
      ok(fixture.bound, "bind");
      std::vector<PointTarget> rows(2);
      for (PointTarget& row : rows) {
        row.target_id = 2;
        row.state.effective_rcs_sqm = 1.0;
      }
      StderrCapture capture;
      ok(fixture.scene->replace_targets({kEpoch}, rows), "a shorter shared replacement");
      warned_once(capture.text(),
                  "replacement targets[1] has the id 2 of replacement targets[0]",
                  "a shorter shared replacement");
    }
    // Trajectory replacement: warns at the first shared replacement only; a scene that warned
    // at configuration does not warn at a replacement.
    {
      const Flat distinct = flat(3, knot_times(), false);
      Flat repeated = distinct;
      repeated.targets[2].target_id = repeated.targets[0].target_id;
      StderrCapture capture;
      Fixture fixture(models, flat_scene(distinct, ""), {});
      ok(fixture.bound, "bind");
      not_warned(capture.text(), "distinct trajectory IDs");
      {
        StderrCapture first;
        ok(knots_of(*fixture.scene).replace_trajectories(repeated.targets, repeated.knots()),
           "first shared trajectory replacement");
        warned_once(first.text(),
                    "replacement trajectory targets[2] has the id 10 of replacement trajectory "
                    "targets[0]",
                    "the first shared trajectory replacement");
      }
      {
        StderrCapture second;
        ok(knots_of(*fixture.scene).replace_trajectories(repeated.targets, repeated.knots()),
           "second shared trajectory replacement");
        not_warned(second.text(), "the second shared trajectory replacement");
      }
      StderrCapture again;
      Fixture warned(models, flat_scene(repeated, ""), {});
      ok(warned.bound, "bind");
      ok(knots_of(*warned.scene).replace_trajectories(repeated.targets, repeated.knots()),
         "replacement after a configuration warning");
      warned_once(again.text(),
                  "trajectory.targets[2] has the id 10",
                  "configuration warning, then a replacement");
    }
    std::printf(
        "shared IDs: warned once per configuration at configuration or first replacement\n");
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc == 2 ? argv[1] : "";
  try {
    if (mode == "batching")
      batching();
    else if (mode == "trajectory")
      trajectory();
    else if (mode == "trajectory_limits")
      trajectory_limits();
    else if (mode == "trajectory_tolerance")
      trajectory_tolerance();
    else if (mode == "shared_ids")
      shared_ids();
    else {
      std::fprintf(stderr,
                   "usage: %s batching|trajectory|trajectory_limits|trajectory_tolerance|"
                   "shared_ids\n",
                   argv[0]);
      return 2;
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
  std::printf("point scene bodies %s passed\n", mode.c_str());
  return 0;
}
