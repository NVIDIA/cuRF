// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Checks of curf.simulation.platform.seakeeping with a vessel wake, with the plug-ins of the
// installed SDK (the simulation plug-in's build-tree RUNPATH is not absolute, see
// seakeeping_models_test.cpp) and the test models of tests/wake/fakes.hpp:
// - base_kinematics: seakeeping implements IBaseKinematics; base_kinematics() is null
//   before bind and exactly the bound `base` model after;
// - refuses_wake: a seakeeping model whose `sea` is curf.wake.vessels is refused at
//   bind; the status says to bind the base sea and the log names the base's type;
// - refuses_layer: the same for any IEnvironmentLayer, even one that lists its base's
//   waves (IWaveComponents): seakeeping binds the base sea, never a layer over it.
// Nothing is prepared; no CUDA work is queued. Usage:
//   curf_wake_seakeeping_test <check> <ocean_surface plug-in> <simulation plug-in>
//     <wake plug-in>

#include <curf/simulation/interfaces.hpp>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "wake_support.hpp"

namespace {

  using namespace wake_test;

  std::string plugin_ocean, plugin_simulation, plugin_wake;

  // curf.ocean_surface.components with one regular wave (the ship sea of test_seakeeping.py).
  constexpr char kComponentsYaml[] =
      "epoch_gps_ns: 1300000000000000000\n"
      "mean_level_m: 0.0\n"
      "components: [{amplitude_m: 0.5, direction_deg: 210.0, "
      "angular_frequency_rad_s: 0.7853981633974483, phase_rad: 0.7}]\n";

  // The seakeeping parameters of test_seakeeping.py (Wigley full scale, wave follower).
  constexpr char kSeakeepingYaml[] =
      "entity_id: 101\n"
      "method: wave_follower\n"
      "hull: {length_m: 60.0, beam_m: 6.0, draft_m: 3.75, center_of_gravity_m: [0.0, 0.0, -1.75],\n"
      "       natural_periods_s: {heave: 4.941464644078367, roll: 4.608249093511113,\n"
      "                           pitch: 5.401168103922401},\n"
      "       damping_ratio: {heave: 0.25, roll: 0.08, pitch: 0.25},\n"
      "       waterplane: {shape: rectangle, points: [64, 16]}}\n";

  struct Fixture {
    Plugins plugins;
    support::CreatedModel sea;
    FakeTimeline timeline{{10.0, 12.0, 14.0, 16.0}};
    FakeKinematics base{11, Track{}};

    bool start(CheckLog& log) {
      return plugins.load(log, plugin_ocean) && plugins.load(log, plugin_simulation) &&
             plugins.load(log, plugin_wake) &&
             create(log, plugins, kComponentsSea, kComponentsYaml, sea);
    }

    // Binds a new seakeeping model (base, sea, timeline found by slot name).
    curf::Status bind(support::CreatedModel& seakeeping, curf::IModel* sea_model) {
      const curf::ModelRegistration* registration = plugins.registration(kSeakeepingModel);
      auto* binder = dynamic_cast<curf::IModelBinder*>(seakeeping.handle.object);
      if (registration == nullptr || binder == nullptr)
        return curf::failure(curf::StatusCode::internal, "no seakeeping binder");
      Bindings bindings;
      bindings.add(static_cast<std::uint32_t>(slot_index(*registration, "base")), &base);
      bindings.add(static_cast<std::uint32_t>(slot_index(*registration, "sea")), sea_model);
      bindings.add(static_cast<std::uint32_t>(slot_index(*registration, "timeline")), &timeline);
      return binder->bind(bindings.view());
    }
  };

  // Binds seakeeping to `sea_model` with stderr captured; checks the refusal.
  void expect_refused(CheckLog& log,
                      Fixture& fixture,
                      curf::IModel* sea_model,
                      const std::string& what) {
    support::CreatedModel seakeeping;
    if (!create(log, fixture.plugins, kSeakeepingModel, kSeakeepingYaml, seakeeping)) return;
    support::StderrCapture capture;
    capture.begin();
    const curf::Status status = fixture.bind(seakeeping, sea_model);
    const std::string text = capture.end();
    log.status_code(what + ": bind is refused", status, curf::StatusCode::invalid_argument);
    log.is_true(what + ": the status says to bind the base sea",
                contains(message_of(status), "base sea"),
                message_of(status));
    log.is_true(what + ": stderr names the base sea's type (curf.ocean_surface.components)",
                contains(text, kComponentsSea),
                text);
  }

  int base_kinematics() {
    CheckLog log("wake.seakeeping.base_kinematics");
    Fixture fixture;
    support::CreatedModel seakeeping;
    if (!fixture.start(log) ||
        !create(log, fixture.plugins, kSeakeepingModel, kSeakeepingYaml, seakeeping))
      return log.finish();
    const auto* kinematics = dynamic_cast<const curf::IKinematics*>(seakeeping.handle.object);
    const auto* outer = dynamic_cast<const curf::IBaseKinematics*>(kinematics);
    if (!log.is_true("seakeeping implements IBaseKinematics", outer != nullptr))
      return log.finish();
    log.is_true("base_kinematics() is null before bind", outer->base_kinematics() == nullptr);
    if (!log.status_ok("bind (base, components sea, timeline)",
                       fixture.bind(seakeeping, fixture.sea.handle.object)))
      return log.finish();
    log.is_true("base_kinematics() is exactly the bound base",
                outer->base_kinematics() == &fixture.base);
    const auto* source = dynamic_cast<const curf::IEnvironmentSource*>(kinematics);
    log.is_true("environment() is still the bound sea (unchanged)",
                source != nullptr && source->environment() == fixture.sea.environment());
    return log.finish();
  }

  int refuses_wake() {
    CheckLog log("wake.seakeeping.refuses_wake");
    Fixture fixture;
    if (!fixture.start(log)) return log.finish();
    Wake wake;
    if (!wake.create(log, fixture.plugins, WakeParams{}) ||
        !log.status_ok(
            "bind the wake over the components sea",
            wake.bind(fixture.plugins, fixture.sea.handle.object, {}, &fixture.timeline)))
      return log.finish();
    expect_refused(log, fixture, wake.model.handle.object, "seakeeping on a wake");
    support::CreatedModel control;
    if (create(log, fixture.plugins, kSeakeepingModel, kSeakeepingYaml, control))
      log.status_ok("control: seakeeping on the wake's base sea binds",
                    fixture.bind(control, fixture.sea.handle.object));
    return log.finish();
  }

  int refuses_layer() {
    CheckLog log("wake.seakeeping.refuses_layer");
    Fixture fixture;
    if (!fixture.start(log)) return log.finish();
    FakeLayer layer(fixture.sea.environment());
    const curf::IModel* as_model = &layer;
    log.is_true(
        "premise: the layer lists its base's waves",
        dynamic_cast<const curf::IWaveComponents*>(as_model) != nullptr &&
            dynamic_cast<const curf::IWaveComponents*>(fixture.sea.handle.object) != nullptr);
    expect_refused(log, fixture, &layer, "seakeeping on a layer that lists waves");
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  plugin_ocean = argc > 2 ? argv[2] : "";
  plugin_simulation = argc > 3 ? argv[3] : "";
  plugin_wake = argc > 4 ? argv[4] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"base_kinematics", base_kinematics},
      {"refuses_wake", refuses_wake},
      {"refuses_layer", refuses_layer},
  };
  const auto found = checks.find(check);
  const auto absolute = [](const std::string& path) { return !path.empty() && path[0] == '/'; };
  if (found == checks.end() || !absolute(plugin_ocean) || !absolute(plugin_simulation) ||
      !absolute(plugin_wake)) {
    std::cerr << "usage: curf_wake_seakeeping_test <check> <absolute ocean_surface plug-in> "
                 "<absolute simulation plug-in> <absolute wake plug-in>\n";
    return 2;
  }
  return found->second();
}
