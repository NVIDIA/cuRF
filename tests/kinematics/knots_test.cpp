// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Knot replacement of curf.simulation.platform.sampled (IKnotMotion).
 *
 * - replace: a model whose knots were replaced poses, bit for bit, as a model constructed from
 *   the new knots: with and without velocities and attitudes, a single knot, a new epoch, a
 *   later replacement with fewer knots, and an attitude within 1e-3 of unit norm (rescaled
 *   the same way); at every knot, between knots and outside them (the same refusal).
 * - refusals: every refusal of check_knots and replace_knots with its code and message, each
 *   leaving the poses unchanged; the default capacity is the authored knot count;
 *   knot_capacity below the knot count is refused at construction; the linear, track and
 *   oscillation models do not implement IKnotMotion.
 *
 * Usage: curf_kinematics_knots_test replace|refusals
 */
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/executor.hpp>
#include <curf/simulator/runtime/run_context.hpp>
#include <curf/simulator/scene/models.hpp>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
  using namespace curf;

  constexpr std::int64_t kEpoch = 1400000000000000000;
  constexpr char kSampled[] = "curf.simulation.platform.sampled";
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

  // A stage that only binds one kinematics model, so an executor prepares it.
  class BindingStage final : public IStage {
   public:
    StageInfo info() const noexcept override {
      static constexpr ModelSlotInfo slot{"motion", "IKinematics", 1, 0, 0};
      return {"test.kinematics_binding", nullptr, 0, nullptr, 0, &slot, 1, 0, {}};
    }
    Status configure(const Params&, const ModelBindings&) noexcept override { return success(); }
    Status prepare(const RunContext&) noexcept override { return success(); }
    Status execute(BlockContext&, const Inputs&, Outputs&) noexcept override { return success(); }
    Status finish(const RunContext&) noexcept override { return success(); }
  };

  // One model prepared by its own executor, which owns it.
  struct Prepared {
    RunContextOwner context;
    Pipeline pipeline;
    OneSlotExecutor executor;

    explicit Prepared(ModelObject handle) {
      config::Error error{};
      ok(RunContextOwner::from_yaml(param_string(kRunContext), context, error), "run context");
      StageObject stage{new BindingStage,
                        {nullptr, nullptr, [](void*, IStage* p) noexcept { delete p; }},
                        {}};
      static constexpr Params params{ParamKind::null, {}};
      ModelAttachment binding{0, &handle, nullptr};
      std::size_t index = 0;
      const Status added = pipeline.add({&stage, &params, &binding, 1}, index);
      if (!is_ok(added)) {
        destroy_stage(stage);
        destroy_model(handle);
        ok(added, "pipeline add");
      }
      ok(pipeline.seal(), "seal");
      RunContext run{};
      ok(context.context(run), "run context view");
      ExecutorOptions options;
      options.device_budget_bytes = std::size_t{16} << 20;
      options.pinned_budget_bytes = std::size_t{1} << 20;
      options.host_budget_bytes = std::size_t{16} << 20;
      ok(executor.prepare(pipeline, run, options, context.owner()), "executor prepare");
    }
    ~Prepared() { (void)executor.drain(); }
  };

  // One registry with the simulation types; creates models, and prepares them.
  class Models {
   public:
    Models() { ok(scene::register_types(registry_), "register simulation types"); }
    ~Models() {
      prepared_.clear();
      for (ModelObject& model : models_) destroy_model(model);
      for (config::Document* document : documents_) config::destroy_document(document);
    }

    // Parse, normalize and create; on failure `message` holds the error text.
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

    // Create a model that must be accepted, kept unprepared.
    IModel* keep(const char* type, const std::string& yaml) {
      ModelObject handle{};
      std::string message;
      ok(create(type, yaml, handle, message), std::string(type) + ": " + message);
      models_.push_back(handle);
      return handle.object;
    }

    // Create and prepare a model that must be accepted.
    IModel* make(const char* type, const std::string& yaml) {
      ModelObject handle{};
      std::string message;
      ok(create(type, yaml, handle, message), std::string(type) + ": " + message);
      IModel* model = handle.object;
      prepared_.push_back(std::make_unique<Prepared>(handle));
      return model;
    }

   private:
    Registry registry_;
    std::vector<config::Document*> documents_;
    std::vector<ModelObject> models_;
    std::vector<std::unique_ptr<Prepared>> prepared_;
  };

  // Knots as MotionKnots takes them; empty vectors are absent fields.
  struct Knots {
    std::int64_t epoch = kEpoch;
    std::vector<double> times, positions, velocities, attitudes;

    MotionKnots view() const { return {{epoch}, times, positions, velocities, attitudes}; }
  };

  std::string number(double value) {
    char text[40];
    std::snprintf(text, sizeof(text), "%.17g", value);
    return text;
  }

  // "[[a, b, c], ...]" of `values` in rows of `width`.
  std::string rows(const std::vector<double>& values, std::size_t width) {
    std::string out = "[";
    for (std::size_t i = 0; i < values.size(); i += width) {
      out += i ? ", [" : "[";
      for (std::size_t j = 0; j < width; ++j) out += (j ? ", " : "") + number(values[i + j]);
      out += "]";
    }
    return out + "]";
  }

  // The sampled-model parameters of `knots`, at round-trip precision.
  std::string yaml(const Knots& knots, const std::string& extra = "") {
    std::string out = "entity_id: 3\nepoch_gps_ns: " + std::to_string(knots.epoch) + "\ntimes_s: [";
    for (std::size_t i = 0; i < knots.times.size(); ++i)
      out += (i ? ", " : "") + number(knots.times[i]);
    out += "]\npositions_m: " + rows(knots.positions, 3) + "\n";
    if (!knots.velocities.empty()) out += "velocities_m_s: " + rows(knots.velocities, 3) + "\n";
    if (!knots.attitudes.empty()) out += "attitudes: " + rows(knots.attitudes, 4) + "\n";
    return out + extra;
  }

  // Unit quaternion of yaw `a` then roll `b` (radians), [w, x, y, z].
  std::array<double, 4> turn(double a, double b) {
    const double ca = std::cos(a / 2), sa = std::sin(a / 2), cb = std::cos(b / 2),
                 sb = std::sin(b / 2);
    return {ca * cb, ca * sb, sa * sb, sa * cb};
  }

  // `count` knots of a curving track, starting at t0, `step` apart.
  Knots track(std::size_t count, double t0, double step, bool velocities, bool attitudes) {
    Knots knots;
    for (std::size_t i = 0; i < count; ++i) {
      const double t = t0 + step * static_cast<double>(i);
      knots.times.push_back(t);
      for (const double value :
           {1200.0 + 35.0 * t + 4.0 * t * t, -300.0 + 12.5 * t, 25.0 * std::sin(t)})
        knots.positions.push_back(value);
      if (velocities)
        for (const double value : {35.0 + 8.0 * t, 12.5, 25.0 * std::cos(t)})
          knots.velocities.push_back(value);
      if (attitudes)
        for (const double value : turn(0.3 * t, 0.05 * std::sin(3 * t)))
          knots.attitudes.push_back(value);
    }
    return knots;
  }

  // Every pose output, with the status code, at `times` (seconds from `epoch`).
  std::vector<std::byte> poses(const IModel* model,
                               std::int64_t epoch,
                               const std::vector<double>& times) {
    const auto* kinematics = dynamic_cast<const IKinematics*>(model);
    require(kinematics != nullptr, "not an IKinematics");
    const auto n = static_cast<std::int64_t>(times.size());
    std::vector<double> out(13 * times.size(), -7.0);
    const auto view = [n](const double* data, std::uint8_t rank, std::int64_t width) {
      TensorView value{const_cast<double*>(data), DType::f64, Device::host, rank, 0, -1, {n}};
      if (rank == 2) value.shape[1] = width;
      return value;
    };
    const Status status = kinematics->pose({epoch},
                                           view(times.data(), 1, 1),
                                           view(out.data(), 2, 3),
                                           view(out.data() + 3 * n, 2, 3),
                                           view(out.data() + 6 * n, 2, 4),
                                           view(out.data() + 10 * n, 2, 3));
    std::vector<std::byte> bytes(sizeof(StatusCode) + out.size() * sizeof(double));
    std::memcpy(bytes.data(), &status.code, sizeof(StatusCode));
    std::memcpy(bytes.data() + sizeof(StatusCode), out.data(), out.size() * sizeof(double));
    return bytes;
  }

  // Query times: every knot, three points inside each interval, and one before and after.
  std::vector<double> queries(const Knots& knots) {
    std::vector<double> out;
    for (std::size_t i = 0; i < knots.times.size(); ++i) {
      out.push_back(knots.times[i]);
      if (i + 1 < knots.times.size())
        for (const double share : {0.125, 1.0 / 3.0, 0.75})
          out.push_back(knots.times[i] + share * (knots.times[i + 1] - knots.times[i]));
    }
    return out;
  }

  // `replaced` must pose as a fresh model of `knots`: inside (all at once and one by one) and
  // outside the knots.
  void same_as_fresh(Models& models,
                     const IModel* replaced,
                     const Knots& knots,
                     const std::string& label) {
    const IModel* fresh = models.make(kSampled, yaml(knots));
    const std::vector<double> inside = queries(knots);
    require(poses(replaced, knots.epoch, inside) == poses(fresh, knots.epoch, inside),
            label + ": poses differ from a fresh model");
    for (const double t : inside)
      require(poses(replaced, knots.epoch, {t}) == poses(fresh, knots.epoch, {t}),
              label + ": a single pose differs");
    // A whole-second epoch shift keeps the instants exact.
    require(poses(replaced, knots.epoch - 1000000000, {inside.back() + 1.0}) ==
                poses(fresh, knots.epoch - 1000000000, {inside.back() + 1.0}),
            label + ": a rebased pose differs");
    // Negative control: one position moved by a nanometer poses differently.
    Knots moved = knots;
    moved.positions[1] += 1e-9;
    require(poses(models.make(kSampled, yaml(moved)), knots.epoch, inside) !=
                poses(replaced, knots.epoch, inside),
            label + ": the comparison misses a moved knot");
    for (const double outside : {knots.times.front() - 1e-3, knots.times.back() + 1e-3}) {
      const std::vector<std::byte> a = poses(replaced, knots.epoch, {outside}),
                                   b = poses(fresh, knots.epoch, {outside});
      require(a == b, label + ": the refusal outside the knots differs");
      StatusCode code{};
      std::memcpy(&code, a.data(), sizeof(code));
      require(code == StatusCode::not_supported, label + ": a query outside the knots succeeded");
    }
    std::printf("%s: replaced == fresh at %zu times\n", label.c_str(), inside.size());
  }

  IKnotMotion& knots_of(IModel* model) {
    auto* motion = dynamic_cast<IKnotMotion*>(model);
    require(motion != nullptr, "the sampled model does not implement IKnotMotion");
    return *motion;
  }

  void replace() {
    Models models;
    struct Case {
      const char* name;
      bool velocities, attitudes;
    };
    for (const Case& c : {Case{"positions only", false, false},
                          Case{"with velocities", true, false},
                          Case{"with attitudes", false, true},
                          Case{"with velocities and attitudes", true, true}}) {
      // Authored with 3 knots (the other fields' presence flipped), reserved for 9.
      const Knots authored = track(3, -0.5, 0.5, !c.velocities, !c.attitudes);
      IModel* model = models.make(kSampled, yaml(authored, "knot_capacity: 9\n"));
      IKnotMotion& motion = knots_of(model);
      Knots next = track(9, -0.02, 0.0125, c.velocities, c.attitudes);
      next.epoch = kEpoch + 123456789;
      ok(motion.check_knots(next.view()), std::string(c.name) + ": check");
      ok(motion.replace_knots(next.view()), std::string(c.name) + ": replace");
      same_as_fresh(models, model, next, std::string(c.name) + ", 9 knots");
      // Fewer knots later, and the old epoch back.
      const Knots fewer = track(4, 0.25, 0.2, c.velocities, c.attitudes);
      ok(motion.replace_knots(fewer.view()), std::string(c.name) + ": second replace");
      same_as_fresh(models, model, fewer, std::string(c.name) + ", then 4 knots");
    }

    // A single knot (no velocities: zero; no attitudes: identity), then two.
    {
      IModel* model =
          models.make(kSampled, yaml(track(2, 0, 1, false, true), "knot_capacity: 2\n"));
      IKnotMotion& motion = knots_of(model);
      const Knots one = track(1, 0.5, 1, false, false);
      ok(motion.replace_knots(one.view()), "single knot");
      same_as_fresh(models, model, one, "single knot");
      const Knots two = track(2, 0.5, 0.75, false, true);
      ok(motion.replace_knots(two.view()), "two knots");
      same_as_fresh(models, model, two, "single knot, then two");
    }

    // An attitude 5e-4 off unit norm is rescaled as the constructor rescales it.
    {
      Knots skewed = track(3, 0, 0.1, false, true);
      for (std::size_t j = 0; j < 4; ++j) skewed.attitudes[4 + j] *= 1 + 5e-4;
      IModel* model = models.make(kSampled, yaml(track(3, 0, 1, true, false)));
      ok(knots_of(model).replace_knots(skewed.view()), "rescaled attitude");
      same_as_fresh(models, model, skewed, "attitude within 1e-3 of unit norm");
    }
  }

  // check_knots and replace_knots both refuse with `code` and `text`, and the poses stay.
  void refused(IModel* model,
               const Knots& knots,
               const Knots& current,
               StatusCode code,
               const char* text,
               const std::string& label) {
    IKnotMotion& motion = knots_of(model);
    const std::vector<double> times = queries(current);
    const std::vector<std::byte> before = poses(model, current.epoch, times);
    for (const Status status :
         {motion.check_knots(knots.view()), motion.replace_knots(knots.view())}) {
      const std::string message = status.message ? status.message : "";
      require(status.code == code && message.find(text) != std::string::npos,
              label + ": got code " + std::to_string(static_cast<int>(status.code)) + " \"" +
                  message + "\", want \"" + text + "\"");
    }
    require(poses(model, current.epoch, times) == before, label + ": a refusal changed the poses");
    std::printf("%s: refused (%s)\n", label.c_str(), text);
  }

  void refusals() {
    Models models;
    const Knots current = track(4, 0, 0.25, false, true);
    IModel* model = models.make(kSampled, yaml(current, "knot_capacity: 6\n"));
    constexpr StatusCode invalid_code = StatusCode::invalid_argument;
    const auto changed = [&](auto edit) {
      Knots knots = track(5, 0, 0.2, true, true);
      edit(knots);
      return knots;
    };

    refused(model,
            changed([](Knots& k) { k.times.clear(); }),
            current,
            invalid_code,
            "at least one knot",
            "no knots");
    refused(model,
            track(7, 0, 0.1, false, false),
            current,
            StatusCode::work_limit,
            "exceeds its knot_capacity",
            "more knots than knot_capacity");
    refused(model,
            changed([](Knots& k) { k.positions.pop_back(); }),
            current,
            invalid_code,
            "positions need three values per knot",
            "short positions");
    refused(model,
            changed([](Knots& k) { k.velocities.push_back(0); }),
            current,
            invalid_code,
            "velocities need three values per knot",
            "long velocities");
    refused(model,
            changed([](Knots& k) { k.attitudes.resize(12); }),
            current,
            invalid_code,
            "attitudes need four values per knot",
            "short attitudes");
    {
      const Knots knots = track(5, 0, 0.2, true, false);
      MotionKnots view = knots.view();
      view.positions_m = {static_cast<const double*>(nullptr), 15};
      IKnotMotion& motion = knots_of(model);
      for (const Status status : {motion.check_knots(view), motion.replace_knots(view)})
        require(status.code == invalid_code && std::strstr(status.message, "arrays are invalid"),
                "null positions accepted");
      std::printf("null positions with a size: refused\n");
    }
    refused(model,
            changed([](Knots& k) { k.positions[4] = std::numeric_limits<double>::quiet_NaN(); }),
            current,
            invalid_code,
            "must be finite",
            "NaN position");
    refused(model,
            changed([](Knots& k) { k.velocities[0] = std::numeric_limits<double>::infinity(); }),
            current,
            invalid_code,
            "must be finite",
            "infinite velocity");
    refused(model,
            changed([](Knots& k) { k.times[2] = std::numeric_limits<double>::quiet_NaN(); }),
            current,
            invalid_code,
            "must be finite",
            "NaN time");
    refused(model,
            changed([](Knots& k) { k.times[3] = k.times[2]; }),
            current,
            invalid_code,
            "times must increase strictly",
            "repeated time");
    refused(model,
            changed([](Knots& k) { std::swap(k.times[0], k.times[1]); }),
            current,
            invalid_code,
            "times must increase strictly",
            "decreasing times");
    refused(model,
            changed([](Knots& k) { k.times[4] = 4.0e10; }),
            current,
            invalid_code,
            "physical time is not representable",
            "time beyond the representable range");
    refused(model,
            changed([](Knots& k) {
              k.velocities.clear();
              k.positions[3] = 1.7e308;
              k.positions[6] = -1.7e308;
              k.times = {0, 1e-3, 2e-3, 3e-3, 4e-3};
            }),
            current,
            invalid_code,
            "derived velocity overflows",
            "derived velocity overflow");
    refused(model,
            changed([](Knots& k) { k.attitudes[8] *= 1.002; }),
            current,
            invalid_code,
            "norm must be within 1e-3 of 1",
            "attitude norm off by 2e-3");
    refused(model,
            changed([](Knots& k) {
              for (int j = 0; j < 4; ++j) k.attitudes[j] = 0;
            }),
            current,
            invalid_code,
            "norm must be within 1e-3 of 1",
            "zero attitude");

    // The default capacity is the authored count.
    {
      const Knots three = track(3, 0, 0.5, true, false);
      IModel* fixed = models.make(kSampled, yaml(three));
      ok(knots_of(fixed).check_knots(track(3, 1, 0.5, false, true).view()), "same count");
      refused(fixed,
              track(4, 0, 0.5, false, false),
              three,
              StatusCode::work_limit,
              "exceeds its knot_capacity",
              "default capacity: one knot more");
    }

    // Construction refuses a capacity below the knot count with its own message.
    {
      ModelObject model_out{};
      std::string message;
      const Status status =
          models.create(kSampled, yaml(current, "knot_capacity: 3\n"), model_out, message);
      if (is_ok(status)) destroy_model(model_out);
      require(!is_ok(status) &&
                  message.find("knot_capacity is less than its knot count") != std::string::npos,
              "knot_capacity below the knot count: " + message);
      std::printf("knot_capacity below the knot count: refused (%s)\n", message.c_str());
    }

    // The other motion laws keep no replaceable knots.
    const IModel* linear =
        models.make("curf.simulation.platform.linear", "position_m: [1, 2, 3]\n");
    const IModel* base =
        models.make("curf.simulation.platform.track",
                    "kind: constant_velocity\nposition_m: [0, 0, 0]\nspeed_m_s: 5\n");
    require(!dynamic_cast<const IKnotMotion*>(linear), "the linear model implements IKnotMotion");
    require(!dynamic_cast<const IKnotMotion*>(base), "the track model implements IKnotMotion");
    const IModel* oscillation = models.keep("curf.simulation.platform.oscillation",
                                            "heave: [{amplitude_m: 1, period_s: 4}]\n");
    require(!dynamic_cast<const IKnotMotion*>(oscillation),
            "the oscillation model implements IKnotMotion");
    std::printf("linear, track and oscillation do not implement IKnotMotion\n");
  }
}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc == 2 ? argv[1] : "";
  try {
    if (mode == "replace")
      replace();
    else if (mode == "refusals")
      refusals();
    else {
      std::fprintf(stderr, "usage: %s replace|refusals\n", argv[0]);
      return 2;
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
  std::printf("kinematics knots %s passed\n", mode.c_str());
  return 0;
}
