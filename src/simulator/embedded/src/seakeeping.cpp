// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Ship motion in the typed configuration: the seakeeping models' check and owned RAO
 * files, their scenario entries (`kinematics.m<i>` with `type: seakeeping`), the typed field of
 * a model refusal, the response table's span around a dwell, and the rules a sea without its
 * clutter adds.
 *
 * The value rules are the model's own: the check writes the params the pipeline gets and runs
 * the registered factory of curf.simulation.platform.seakeeping on the host (its schema, its
 * hull reading and its RAO file reader), as the composer does when it configures the pipeline.
 * Only what the params cannot carry (a number that is not finite, an enumerator out of range)
 * is checked before (check.cpp, check_motion). The factory touches no GPU.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <curf/simulator/runtime/registry.hpp>
#include <curf/simulator/scene/models.hpp>
#include <new>
#include <string>
#include <string_view>

#include "internal.hpp"

namespace curf::simulator_detail {
  namespace {
    // The model's defaults (seakeeping.cpp): the table step, and the spin-up of the wave follower
    // max(5, 1.1 / least damping) times the longest period, two steps of padding at each end and
    // one second after the last receive time.
    constexpr double kDefaultStep_s = 0.05;
    constexpr double kSpinupPeriods = 5.0, kSpinupDecay = 1.1, kPadding_s = 1.0;
    constexpr double kGravity = 9.80665;
    constexpr double kTwoPi = 6.283185307179586;
    // How far a mesh's rotation center may lie from the hull's center of gravity, per axis
    // (the mesh model's rule at bind).
    constexpr double kCenterTolerance_m = 1e-9;
    constexpr const char* kType = "curf.simulation.platform.seakeeping";

    void refuse(config::Error& error, const std::string& path, const std::string& message) {
      std::snprintf(error.path, sizeof(error.path), "%s", path.c_str());
      std::snprintf(error.message, sizeof(error.message), "%s", message.c_str());
    }

    std::string motion_path(std::size_t index) { return "motions[" + std::to_string(index) + "]"; }

    ParamTree vec3(const std::array<double, 3>& v) { return ParamTree::list({v[0], v[1], v[2]}); }

    ParamTree modes(const HullModes& m) {
      ParamTree tree = ParamTree::object();
      tree.set("heave", m.heave);
      tree.set("roll", m.roll);
      tree.set("pitch", m.pitch);
      return tree;
    }

    // The model params of `motion` without entity_id and diagnostics, in the scenario's order.
    ParamTree model_keys(const MotionData& motion) {
      const Seakeeping& k = motion.value.seakeeping;
      ParamTree tree = ParamTree::object();
      if (k.method)
        tree.set("method",
                 std::string(*k.method == SeakeepingMethod::rao ? "rao" : "wave_follower"));
      const SeakeepingHull& h = k.hull;
      ParamTree hull = ParamTree::object();
      hull.set("length_m", h.length_m);
      hull.set("beam_m", h.beam_m);
      hull.set("draft_m", h.draft_m);
      hull.set("center_of_gravity_m", vec3(h.center_of_gravity_m));
      if (h.natural_periods_s) hull.set("natural_periods_s", modes(*h.natural_periods_s));
      if (h.gm_t_m) hull.set("gm_t_m", *h.gm_t_m);
      if (h.gm_l_m) hull.set("gm_l_m", *h.gm_l_m);
      hull.set("damping_ratio", modes(h.damping_ratio));
      ParamTree waterplane = ParamTree::object();
      if (h.waterplane.shape)
        waterplane.set(
            "shape",
            std::string(*h.waterplane.shape == WaterplaneShape::ellipse ? "ellipse" : "rectangle"));
      if (h.waterplane.points)
        waterplane.set("points",
                       ParamTree::list({static_cast<std::int64_t>((*h.waterplane.points)[0]),
                                        static_cast<std::int64_t>((*h.waterplane.points)[1])}));
      if (waterplane.size()) hull.set("waterplane", std::move(waterplane));
      tree.set("hull", std::move(hull));
      if (motion.rao_file) tree.set("rao_path", motion.rao_file->path);
      if (k.step_s) tree.set("step_s", *k.step_s);
      return tree;
    }

    // The registered factory's reading of `params`: the message of its refusal, or empty.
    std::string model_refusal(const Registry& registry, const ParamTree& params) {
      ModelObject object;
      const Status status = registry.create_model(kType, params.view(), object);
      if (is_ok(status)) {
        destroy_model(object);
        return {};
      }
      if (status.code == StatusCode::out_of_memory) throw std::bad_alloc();
      return status.message != nullptr && status.message[0] != '\0'
                 ? std::string(status.message)
                 : std::string("the seakeeping model refuses its params");
    }

    // The undamped periods [heave, roll, pitch] as the model takes them: given, or derived from
    // the metacentric heights (box-hull heave, roll gyradius 0.35 B, pitch gyradius 0.25 L).
    std::array<double, 3> periods(const SeakeepingHull& h) {
      if (h.natural_periods_s)
        return {h.natural_periods_s->heave, h.natural_periods_s->roll, h.natural_periods_s->pitch};
      const double gm_t = h.gm_t_m.value_or(0), gm_l = h.gm_l_m.value_or(0);
      return {kTwoPi * std::sqrt(2 * h.draft_m / kGravity),
              kTwoPi * 0.35 * h.beam_m / std::sqrt(kGravity * gm_t),
              kTwoPi * 0.25 * h.length_m * std::sqrt(2 / (kGravity * gm_l))};
    }
  }  // namespace

  std::string seakeeping_field(std::string_view message) {
    constexpr std::string_view kPrefix = "seakeeping ";
    if (!message.starts_with(kPrefix)) return {};
    std::string_view rest = message.substr(kPrefix.size());
    if (rest.starts_with("RAO") || rest.starts_with("rao_path")) return ".rao_path";
    if (rest.starts_with("method")) {
      return rest.find("rao_path") != std::string_view::npos ? ".rao_path" : ".method";
    }
    if (rest.starts_with("step_s") || rest.starts_with("response table")) return ".step_s";
    if (rest.starts_with("hull needs exactly one")) return ".hull.natural_periods_s";
    if (rest.starts_with("hull.")) {
      const std::string_view key = rest.substr(0, rest.find(' '));
      return "." + std::string(key);
    }
    if (rest.starts_with("hull")) return ".hull";
    return {};
  }

  ParamTree seakeeping_entry(const MotionData& motion) {
    ParamTree entry = ParamTree::object();
    entry.set("type", std::string("seakeeping"));
    if (motion.value.base) entry.set("base", "m" + std::to_string(*motion.value.base));
    const ParamTree keys = model_keys(motion);
    for (const auto& [key, value] : keys.entries()) entry.set(key, value);
    return entry;
  }

  double receive_span(const ConfigData& config) noexcept {
    const Timing& timing = config.timing.value;
    if (frequency_domain(config) || !(timing.sample_rate_hz > 0)) return 0.0;
    return std::max(
        0.0,
        timing.sample_delay_s + static_cast<double>(timing.samples) / timing.sample_rate_hz);
  }

  void seakeeping_margins(const ConfigData& config,
                          const MotionData& motion,
                          double& before_s,
                          double& after_s) noexcept {
    const Seakeeping& k = motion.value.seakeeping;
    const double step_s = k.step_s.value_or(kDefaultStep_s);
    double spinup_s = 0;
    if (k.method.value_or(SeakeepingMethod::wave_follower) == SeakeepingMethod::wave_follower) {
      const std::array<double, 3> t = periods(k.hull);
      const HullModes& z = k.hull.damping_ratio;
      const double least = std::min({z.heave, z.roll, z.pitch});
      spinup_s = std::max(kSpinupPeriods, kSpinupDecay / least) * std::max({t[0], t[1], t[2]});
    }
    // The receive span is counted twice to stay above the timeline's latest receive time, and
    // the table's last row lies up to one step past the model's last instant (its rows are
    // ceil(span / step) + 1 from its first).
    const double span_s = receive_span(config);
    before_s = spinup_s + 2 * step_s + std::max(0.0, -config.timing.value.sample_delay_s);
    after_s = 2 * span_s + kPadding_s + 3 * step_s;
  }

  Status own_seakeeping(const SimulatorConfig& in,
                        ConfigData& config,
                        config::Error& error) noexcept {
    try {
      // A sea without clutter needs a reader; its hulls hide clutter patches, and a wake over it
      // needs the clutter or a mesh scene tracing it.
      if (config.sea && !config.sea->value.clutter) {
        const bool traced = config.mesh_scene && config.mesh_scene->surface == MeshSurface::sea;
        const bool ridden =
            std::any_of(config.motions.begin(), config.motions.end(), [](const MotionData& m) {
              return m.value.kind == MotionKind::seakeeping;
            });
        if (!config.sea->hulls.empty()) {
          refuse(error, "sea.hulls", "hulls hide the sea clutter's patches: they need its clutter");
          return invalid("a Simulator input is outside its range");
        }
        if (config.wakes && !traced) {
          refuse(error,
                 "wakes",
                 "nothing reads the wake: it needs the sea's clutter or a mesh scene with "
                 "MeshSurface::sea (a seakeeping model rides the sea itself)");
          return invalid("a Simulator input is outside its range");
        }
        if (!traced && !ridden) {
          refuse(error,
                 "sea.clutter",
                 "a sea without clutter needs a reader: a seakeeping motion model or a mesh "
                 "scene with MeshSurface::sea");
          return invalid("a Simulator input is outside its range");
        }
      }
      bool any = false;
      for (std::size_t i = 0; i < config.motions.size(); ++i) {
        if (config.motions[i].value.kind != MotionKind::seakeeping) continue;
        any = true;
        if (!config.sea) {
          refuse(error,
                 motion_path(i),
                 "a seakeeping model needs SimulatorConfig::sea: the hull rides its waves");
          return invalid("a Simulator input is outside its range");
        }
        const std::string_view rao = in.motions[i].seakeeping.rao_path;
        if (rao.empty()) continue;
        MeshFile file;
        file.field = motion_path(i) + ".seakeeping.rao_path";
        file.path = absolute_path(rao);
        if (!file_stamp(file.path, file.size, file.modified_ns, file.inode)) {
          refuse(error, file.field, "is not a readable regular file: " + file.path);
          return invalid("a Simulator input is outside its range");
        }
        config.motions[i].rao_file = std::move(file);
      }
      if (!any) return success();
      // The model's own reading, model by model.
      Registry registry;
      if (!is_ok(scene::register_types(registry))) {
        refuse(error, "", "the seakeeping model could not be registered");
        return failure(StatusCode::internal, "unexpected Simulator failure");
      }
      for (std::size_t i = 0; i < config.motions.size(); ++i) {
        const MotionData& motion = config.motions[i];
        if (motion.value.kind != MotionKind::seakeeping) continue;
        ParamTree params = ParamTree::object();
        params.set("entity_id", std::int64_t{1});
        const ParamTree keys = model_keys(motion);
        for (const auto& [key, value] : keys.entries()) params.set(key, value);
        const std::string message = model_refusal(registry, params);
        if (message.empty()) continue;
        refuse(error, motion_path(i) + ".seakeeping" + seakeeping_field(message), message);
        return invalid("a Simulator input is outside its range");
      }
      // A mesh on a seakeeping model rotates about the hull's center of gravity.
      for (std::size_t j = 0; j < config.meshes.size(); ++j) {
        const Mesh& mesh = config.meshes[j].value;
        if (!mesh.kinematics || !mesh.body || *mesh.kinematics >= config.motions.size()) continue;
        const MotionModel& model = config.motions[*mesh.kinematics].value;
        if (model.kind != MotionKind::seakeeping) continue;
        const std::array<double, 3>& cg = model.seakeeping.hull.center_of_gravity_m;
        const std::array<double, 3>& center = mesh.body.value().rotation_center_m;
        for (std::size_t axis = 0; axis < 3; ++axis)
          if (!(std::abs(center[axis] - cg[axis]) <= kCenterTolerance_m)) {
            refuse(error,
                   "meshes[" + std::to_string(j) + "].body.rotation_center_m",
                   "a mesh on a seakeeping model rotates about its hull's center_of_gravity_m: "
                   "leave the body out or give that value");
            return invalid("a Simulator input is outside its range");
          }
      }
      return success();
    } catch (const std::bad_alloc&) {
      refuse(error, "", "out of memory");
      return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
    } catch (...) {
      refuse(error, "", "unexpected failure");
      return failure(StatusCode::internal, "unexpected Simulator failure");
    }
  }

  Status check_seakeeping(const ConfigData& config, config::Error& error) noexcept {
    try {
      for (const MotionData& motion : config.motions) {
        if (!motion.rao_file) continue;
        const MeshFile& file = *motion.rao_file;
        std::uintmax_t size = 0, inode = 0;
        std::int64_t modified_ns = 0;
        if (!file_stamp(file.path, size, modified_ns, inode) || size != file.size ||
            modified_ns != file.modified_ns || inode != file.inode) {
          refuse(error,
                 file.field,
                 "changed since setup() (" + file.path +
                     "): a seakeeping model's RAO file must stay as setup() read it while the "
                     "Simulator builds pipelines from it");
          return invalid("a Simulator input is outside its range");
        }
      }
      return success();
    } catch (const std::bad_alloc&) {
      refuse(error, "", "out of memory");
      return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
    } catch (...) {
      refuse(error, "", "unexpected failure");
      return failure(StatusCode::internal, "unexpected Simulator failure");
    }
  }
}  // namespace curf::simulator_detail
