// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Checks of curf.terrain.placement: the model made by the built plug-in's registered
// factory, bound to curf.terrain.surface through its `terrain` slot, posed on crafted
// analytic terrains (planes, a step, a pit, a bowl) and on a generated terrain against the FP64
// references of placement_reference.hpp. One GPU, through the caller's CUDA_VISIBLE_DEVICES.
//
// Usage: curf_terrain_placement_test <check> <plug-in path>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "check_log.hpp"
#include "device_support.hpp"
#include "host_numerics.hpp"
#include "placement_reference.hpp"
#include "placement_support.hpp"

namespace {

  using namespace terrain_test;
  namespace pl = terrain_test::placement;

  constexpr std::int64_t kEpoch_ns = 1400000000000000000;
  constexpr double kQuaternionRounding = 1e-12;  // FP64 composition of the closed-form quaternion
  constexpr double kHeadingRounding = 1e-9;      // rad: heading kept through FP64 arithmetic

  struct Setup {
    ModelRuntime runtime;
    pl::Models models;
  };

  bool start(CheckLog& log, Setup& setup) {
    return setup.runtime.create(log) && setup.models.load(log, plugin_path);
  }

  // create, bind to `surface`, prepare; the first refusal is returned and `stage` names it.
  curf::Status place(Setup& setup,
                     curf::IModel* surface,
                     const pl::PlacementSpec& spec,
                     pl::Placement& out,
                     std::string& stage) {
    const CreateOutcome made = out.create(setup.models, pl::placement_yaml(spec));
    if (!made.created()) {
      stage = made.normalized ? "factory" : "schema";
      return made.normalized
                 ? made.status
                 : curf::failure(curf::StatusCode::invalid_argument, "schema normalization");
    }
    if (out.kinematics() == nullptr || out.binder() == nullptr) {
      stage = "interfaces";
      return curf::failure(curf::StatusCode::internal, "not an IKinematics and IModelBinder");
    }
    curf::Status status = out.bind({surface});
    if (!curf::is_ok(status)) {
      stage = "bind";
      return status;
    }
    status = out.model()->prepare(setup.runtime.run_context());
    if (!curf::is_ok(status)) {
      stage = "prepare";
      return status;
    }
    cudaStreamSynchronize(setup.runtime.stream());
    stage = "ok";
    return status;
  }

  bool place_ok(CheckLog& log,
                Setup& setup,
                curf::IModel* surface,
                const pl::PlacementSpec& spec,
                pl::Placement& out) {
    std::string stage;
    const curf::Status status = place(setup, surface, spec, out, stage);
    return log.is_true("place " + pl::placement_yaml(spec),
                       curf::is_ok(status),
                       stage + (status.message ? std::string(": ") + status.message : ""));
  }

  std::string describe(const pl::PlacementSpec& s) {
    return std::string(s.conform() ? "conform" : "upright") + " " + format(s.length) + "x" +
           format(s.width) + " at (" + format(s.x) + ", " + format(s.y) + ") heading " +
           format(s.heading_deg.value_or(0.0));
  }

  // One pose against the expected one: x, y bitwise; z, attitude within the bounds; rates 0.
  void check_pose(CheckLog& log,
                  const pl::Placement& placement,
                  const pl::PlacementSpec& spec,
                  const pl::ExpectedPose& expected,
                  double z_reference,
                  double z_tolerance,
                  bool analytic_angles,
                  double pitch_reference = 0.0,
                  double roll_reference = 0.0) {
    pl::PoseRows rows({0.0});
    const std::string name = describe(spec);
    if (!log.status_ok(name + ": pose",
                       pl::query_pose(*placement.kinematics(), {kEpoch_ns}, rows))) {
      return;
    }
    const pl::Vec3 p = rows.p(0);
    const pl::Quat q = rows.q(0);
    log.is_true(name + ": x, y equal position_m bitwise",
                p[0] == spec.x && p[1] == spec.y,
                format(p[0], 17) + ", " + format(p[1], 17));
    log.near_abs(name + ": z (m)", p[2], z_reference, z_tolerance);
    log.near_abs(name + ": |q| - 1", pl::norm(q) - 1.0, 0.0, kQuaternionRounding);
    const pl::Angles a = pl::angles_of(q);
    log.near_abs(name + ": heading of body x (rad)",
                 pl::angle_difference(a.heading, spec.footprint().heading_rad),
                 0.0,
                 kHeadingRounding);
    if (spec.conform()) {
      const double pitch = analytic_angles ? pitch_reference : expected.pose.pitch;
      const double roll = analytic_angles ? roll_reference : expected.pose.roll;
      log.near_abs(name + ": pitch (rad, + bow down)",
                   a.pitch,
                   pitch,
                   expected.bounds.pitch + kQuaternionRounding);
      log.near_abs(name + ": roll (rad, + port up)",
                   a.roll,
                   roll,
                   expected.bounds.roll + kQuaternionRounding);
      const pl::Quat want = pl::yaw_pitch_roll(spec.footprint().heading_rad, pitch, roll);
      log.at_most(name + ": quaternion vs q_z q_y q_x (up to sign)",
                  pl::rotation_distance(q, want),
                  0.5 * (expected.bounds.pitch + expected.bounds.roll) + kQuaternionRounding);
    } else {
      log.at_most(name + ": quaternion vs q_z(heading) (up to sign)",
                  pl::rotation_distance(q, pl::about_axis(2, spec.footprint().heading_rad)),
                  kQuaternionRounding);
    }
    bool zero_rates = true;
    for (int j = 0; j < 3; ++j) {
      zero_rates = zero_rates && rows.velocity[j] == 0.0 && rows.angular_velocity[j] == 0.0;
    }
    log.is_true(name + ": velocity and angular velocity exactly 0", zero_rates);
  }

  // ---- Crafted terrains ----

  constexpr double kPlaneA = 0.2, kPlaneB = -0.1, kPlaneC = 2.0;    // plane1
  constexpr double kSteepA = -0.45, kSteepB = 0.3, kSteepC = -1.0;  // plane2
  constexpr double kStepHigh = 3.0;
  constexpr double kPitFloor = 1.0, kPitDepth = -2.5;
  constexpr double kBowlCurvature = 0.02, kBowlOffset = -1.0;

  double plane1(double x, double y) { return kPlaneA * x + kPlaneB * y + kPlaneC; }
  double plane2(double x, double y) { return kSteepA * x + kSteepB * y + kSteepC; }

  // Storage error of a crafted analytic surface: 2 FP32 ulps of |z| + 1.
  double storage(double z_max) { return 2.0 * float_ulp(z_max + 1.0); }

  // The pit node: cell (64, 70), center (0.25, 3.25); the bowl center: node (64, 64), (0.25, 0.25).
  constexpr int kPitI = 64, kPitJ = 70;
  constexpr double kPitX = 0.25, kPitY = 3.25;
  constexpr double kBowlX = 0.25, kBowlY = 0.25;

  pl::PlacementSpec spec(double x,
                         double y,
                         double heading,
                         const char* mode,
                         double length,
                         double width,
                         double height,
                         std::optional<double> offset = std::nullopt) {
    pl::PlacementSpec s;
    s.x = x;
    s.y = y;
    s.heading_deg = heading;
    s.mode = std::string(mode);
    s.length = length;
    s.width = width;
    s.height = height;
    s.base_offset_m = offset;
    return s;
  }

  // ======================================================================================
  // factory: registration, interface, slot, defaults and entity id
  // ======================================================================================

  int factory() {
    CheckLog log("terrain.placement.factory");
    Setup setup;
    if (!start(log, setup)) return log.finish();
    const curf::ModelRegistration* registration = setup.models.registration(pl::kPlacementName);
    log.is_true("info type name",
                std::string(registration->info.type_name) == pl::kPlacementName,
                registration->info.type_name);
    log.is_true("interface IKinematics 1.x",
                std::string(registration->info.interface_id) == "IKinematics" &&
                    registration->info.interface_major == 1,
                registration->info.interface_id);
    log.equal("model slots", registration->model_count, 1);
    if (registration->model_count == 1) {
      const curf::ModelSlotInfo& slot = registration->models[0];
      log.is_true("slot name terrain", std::string(slot.name) == pl::kTerrainSlotName, slot.name);
      log.is_true("slot interface IEnvironmentModel",
                  std::string(slot.interface_id) == "IEnvironmentModel",
                  slot.interface_id);
      log.is_true("slot required and single", !slot.optional && !slot.repeated);
    }
    pl::PlacementSpec all = spec(1.0, 2.0, 30.0, "conform", 4.5, 1.8, 1.5, -0.25);
    all.entity_id = 23;
    pl::Placement full;
    const CreateOutcome made = full.create(setup.models, pl::placement_yaml(all));
    log.is_true("every key creates", made.created(), made.detail());
    if (made.created()) {
      log.is_true("an IKinematics and an IModelBinder",
                  full.kinematics() != nullptr && full.binder() != nullptr);
      log.is_true("entity_id() is the parameter",
                  full.kinematics() && full.kinematics()->entity_id() == 23);
      const curf::ModelInfo info = full.model()->info();
      log.is_true("instance info matches the registration",
                  std::string(info.type_name) == pl::kPlacementName &&
                      std::string(info.interface_id) == "IKinematics");
    }
    pl::PlacementSpec minimal;
    minimal.x = 0.0;
    minimal.y = 0.0;
    pl::Placement plain;
    const CreateOutcome defaults = plain.create(setup.models, pl::placement_yaml(minimal));
    log.is_true("position, footprint and height alone create",
                defaults.created(),
                defaults.detail());
    if (defaults.created() && plain.kinematics()) {
      log.is_true("default entity_id 1", plain.kinematics()->entity_id() == 1);
    }
    return log.finish();
  }

  // ======================================================================================
  // schema_refusals: refused at normalization or by the factory; accepted edge values
  // ======================================================================================

  int schema_refusals() {
    CheckLog log("terrain.placement.schema_refusals");
    Setup setup;
    if (!start(log, setup)) return log.finish();
    const std::string footprint = "footprint_m: [4.0, 2.0]\n";
    const std::string height = "height_m: 1.5\n";
    const std::string position = "position_m: [1.0, 2.0]\n";
    const std::vector<std::pair<std::string, std::string>> refused{
        {"no position_m", footprint + height},
        {"no footprint_m", position + height},
        {"no height_m", position + footprint},
        {"position_m with three values", "position_m: [1.0, 2.0, 0.0]\n" + footprint + height},
        {"position_m with one value", "position_m: [1.0]\n" + footprint + height},
        {"footprint length 0", position + "footprint_m: [0.0, 2.0]\n" + height},
        {"footprint width -1", position + "footprint_m: [4.0, -1.0]\n" + height},
        {"footprint with one value", position + "footprint_m: [4.0]\n" + height},
        {"footprint with three values", position + "footprint_m: [4.0, 2.0, 1.0]\n" + height},
        {"height 0", position + footprint + "height_m: 0.0\n"},
        {"height -1", position + footprint + "height_m: -1.0\n"},
        {"unknown mode", position + footprint + height + "mode: floating\n"},
        {"entity_id 0", position + footprint + height + "entity_id: 0\n"},
        {"entity_id -3", position + footprint + height + "entity_id: -3\n"},
        {"heading as text", position + footprint + height + "heading_deg: north\n"},
        {"heading .nan (text)", position + footprint + height + "heading_deg: .nan\n"},
        {"unknown key", position + footprint + height + "rotation_deg: 3.0\n"},
    };
    for (const auto& [name, yaml] : refused) {
      pl::Placement p;
      const CreateOutcome outcome = p.create(setup.models, yaml);
      log.is_true("refused: " + name,
                  !outcome.created(),
                  outcome.normalized ? "at the factory" : "at normalization");
    }
    const std::vector<std::pair<std::string, std::string>> accepted{
        {"minimal", position + footprint + height},
        {"heading 400 deg (any finite heading)",
         position + footprint + height + "heading_deg: 400.0\n"},
        {"heading -720 deg", position + footprint + height + "heading_deg: -720.0\n"},
        {"negative base offset", position + footprint + height + "base_offset_m: -2.5\n"},
        {"mode upright", position + footprint + height + "mode: upright\n"},
        {"mode conform", position + footprint + height + "mode: conform\n"},
        {"tiny footprint", position + "footprint_m: [0.01, 0.01]\n" + height},
    };
    for (const auto& [name, yaml] : accepted) {
      pl::Placement p;
      const CreateOutcome outcome = p.create(setup.models, yaml);
      log.is_true("accepted: " + name, outcome.created(), outcome.detail());
    }
    return log.finish();
  }

  // ======================================================================================
  // bind_refusals: the terrain slot takes exactly one curf.terrain.surface; pose
  // before prepare is refused and writes nothing
  // ======================================================================================

  int bind_refusals() {
    CheckLog log("terrain.placement.bind_refusals");
    Setup setup;
    pl::Terrain terrain;
    if (!start(log, setup) || !pl::crafted_terrain(log,
                                                   setup.runtime,
                                                   setup.models,
                                                   "bind_plane",
                                                   pl::crafted_grid(),
                                                   plane1,
                                                   terrain)) {
      return log.finish();
    }
    const pl::PlacementSpec car = spec(3.0, -2.0, 30.0, "conform", 4.5, 1.8, 1.5);
    const auto fresh = [&](pl::Placement& p) {
      const CreateOutcome made = p.create(setup.models, pl::placement_yaml(car));
      return log.is_true("create", made.created() && p.binder() != nullptr, made.detail());
    };
    {
      pl::Placement p;
      if (fresh(p)) {
        log.status_refused("prepare without a binding",
                           p.model()->prepare(setup.runtime.run_context()));
        pl::PoseRows rows;
        log.status_refused("pose before prepare",
                           pl::query_pose(*p.kinematics(), {kEpoch_ns}, rows));
        log.is_true("a refused pose writes nothing", rows.untouched());
      }
    }
    {
      pl::Placement p;
      if (fresh(p)) log.status_refused("bind with no terrain", p.bind({}));
    }
    {
      pl::Placement p;
      pl::OtherEnvironment other;
      if (fresh(p))
        log.status_refused("bind an IEnvironmentModel that is not the terrain surface",
                           p.bind({&other}));
    }
    {
      pl::Placement p, q;
      if (fresh(p) && fresh(q))
        log.status_refused("bind a model that is no environment", p.bind({q.model()}));
    }
    {
      pl::Placement p;
      if (fresh(p))
        log.status_refused("bind two terrains",
                           p.bind({terrain.surface.handle.object, terrain.surface.handle.object}));
    }
    {
      pl::Placement p;
      if (fresh(p) && log.status_ok("bind the surface", p.bind({terrain.surface.handle.object}))) {
        log.status_refused("a second bind", p.bind({terrain.surface.handle.object}));
        pl::PoseRows rows;
        log.status_refused("pose after bind, before prepare",
                           pl::query_pose(*p.kinematics(), {kEpoch_ns}, rows));
        log.is_true("a refused pose writes nothing", rows.untouched());
        log.status_ok("prepare", p.model()->prepare(setup.runtime.run_context()));
        log.status_ok("pose after prepare", pl::query_pose(*p.kinematics(), {kEpoch_ns}, rows));
      }
    }
    pl::remove_terrain_if_passed(log, terrain);
    return log.finish();
  }

  // ======================================================================================
  // upright_plane: base z = the lowest corner of the analytic plane; vertical; heading kept
  // ======================================================================================

  void upright_cases(CheckLog& log,
                     Setup& setup,
                     const pl::Terrain& terrain,
                     const std::function<double(double, double)>& z,
                     double gx,
                     double gy,
                     const std::vector<pl::PlacementSpec>& cases) {
    double z_max = 0.0;
    for (const float v : terrain.elevation())
      z_max = std::max(z_max, std::abs(static_cast<double>(v)));
    for (const pl::PlacementSpec& s : cases) {
      pl::Placement placement;
      if (!place_ok(log, setup, terrain.surface.handle.object, s, placement)) continue;
      const pl::Footprint f = s.footprint();
      double lowest = 1e300, highest = -1e300;
      for (const auto& c : f.corners()) {
        lowest = std::min(lowest, z(c[0], c[1]));
        highest = std::max(highest, z(c[0], c[1]));
      }
      const pl::ExpectedPose expected = pl::expected_pose(terrain, s, storage(z_max));
      log.near_abs(describe(s) +
                       ": FP64 exact minimum of the stored nodes vs the analytic lowest corner (m)",
                   expected.base_z,
                   lowest,
                   storage(z_max));
      const auto slopes = pl::body_slopes(f, gx, gy);
      log.near_abs(describe(s) + ": sink depth of the highest corner vs |b| l + |c| w (m)",
                   highest - lowest,
                   std::abs(slopes[0]) * s.length + std::abs(slopes[1]) * s.width,
                   1e-9);
      check_pose(log,
                 placement,
                 s,
                 expected,
                 lowest + s.base_offset_m.value_or(0.0),
                 expected.z_tolerance,
                 true);
    }
  }

  int upright_plane() {
    CheckLog log("terrain.placement.upright_plane");
    Setup setup;
    pl::Terrain terrain;
    if (!start(log, setup) || !pl::crafted_terrain(log,
                                                   setup.runtime,
                                                   setup.models,
                                                   "upright_plane",
                                                   pl::crafted_grid(),
                                                   plane1,
                                                   terrain)) {
      return log.finish();
    }
    pl::PlacementSpec defaults;  // heading 0 and mode upright by default
    defaults.x = -6.0;
    defaults.y = 9.0;
    defaults.length = 12.0;
    defaults.width = 8.0;
    defaults.height = 6.0;
    upright_cases(log,
                  setup,
                  terrain,
                  plane1,
                  kPlaneA,
                  kPlaneB,
                  {defaults,
                   spec(0.0, 0.0, 0.0, "upright", 16.0, 10.0, 8.0),
                   spec(-10.0, -12.0, 30.0, "upright", 16.0, 10.0, 8.0),
                   spec(12.0, 8.0, 135.0, "upright", 16.0, 10.0, 8.0, -0.75),
                   spec(9.0, -14.0, -100.0, "upright", 16.0, 10.0, 8.0),
                   spec(-17.0, 15.0, 75.0, "upright", 4.5, 1.8, 1.5),
                   spec(20.0, 20.0, 200.0, "upright", 4.5, 1.8, 1.5, 0.3)});
    pl::remove_terrain_if_passed(log, terrain);
    return log.finish();
  }

  // ======================================================================================
  // conform_plane: tilt = the plane's slope angles along and across the heading
  // ======================================================================================

  void conform_cases(CheckLog& log,
                     Setup& setup,
                     const pl::Terrain& terrain,
                     const std::function<double(double, double)>& z,
                     double gx,
                     double gy,
                     const std::vector<pl::PlacementSpec>& cases) {
    double z_max = 0.0;
    for (const float v : terrain.elevation())
      z_max = std::max(z_max, std::abs(static_cast<double>(v)));
    for (const pl::PlacementSpec& s : cases) {
      pl::Placement placement;
      if (!place_ok(log, setup, terrain.surface.handle.object, s, placement)) continue;
      const pl::Footprint f = s.footprint();
      const auto slopes = pl::body_slopes(f, gx, gy);
      const double pitch = -std::atan(slopes[0]);
      const double roll = std::atan(slopes[1] / std::sqrt(1.0 + slopes[0] * slopes[0]));
      const pl::ExpectedPose expected = pl::expected_pose(terrain, s, storage(z_max));
      log.near_abs(describe(s) + ": FP64 lattice fit of the stored nodes, b vs the analytic slope",
                   expected.fit.b,
                   slopes[0],
                   expected.bounds.pitch);
      log.near_abs(describe(s) + ": FP64 lattice fit of the stored nodes, c vs the analytic slope",
                   expected.fit.c,
                   slopes[1],
                   expected.bounds.roll);
      log.note(describe(s) + ": pitch " + format(pitch * 180.0 / pl::kPi) + " deg, roll " +
               format(roll * 180.0 / pl::kPi) + " deg");
      check_pose(log,
                 placement,
                 s,
                 expected,
                 z(s.x, s.y) + s.base_offset_m.value_or(0.0),
                 expected.z_tolerance,
                 true,
                 pitch,
                 roll);
    }
  }

  int conform_plane() {
    CheckLog log("terrain.placement.conform_plane");
    Setup setup;
    if (!start(log, setup)) return log.finish();
    const std::vector<pl::PlacementSpec> cases{
        spec(0.0, 0.0, 0.0, "conform", 4.5, 1.8, 1.5),
        spec(-8.0, 5.0, 30.0, "conform", 4.5, 1.8, 1.5),
        spec(10.0, -9.0, 135.0, "conform", 4.5, 1.8, 1.5, 0.2),
        spec(-14.0, -15.0, -100.0, "conform", 4.5, 1.8, 1.5),
        spec(17.0, 13.0, -45.0, "conform", 4.5, 1.8, 1.5),
        spec(-3.0, 18.0, 63.0, "conform", 16.0, 10.0, 8.0),
    };
    {
      pl::Terrain terrain;
      if (pl::crafted_terrain(log,
                              setup.runtime,
                              setup.models,
                              "conform_plane1",
                              pl::crafted_grid(),
                              plane1,
                              terrain)) {
        conform_cases(log, setup, terrain, plane1, kPlaneA, kPlaneB, cases);
      }
      pl::remove_terrain_if_passed(log, terrain);
    }
    {
      pl::Terrain terrain;
      if (pl::crafted_terrain(log,
                              setup.runtime,
                              setup.models,
                              "conform_plane2",
                              pl::crafted_grid(),
                              plane2,
                              terrain)) {
        conform_cases(log, setup, terrain, plane2, kSteepA, kSteepB, cases);
      }
      pl::remove_terrain_if_passed(log, terrain);
    }
    return log.finish();
  }

  // ======================================================================================
  // upright_step: a 3 m step along x = 0 (low nodes x < 0, high nodes x > 0)
  // ======================================================================================

  int upright_step() {
    CheckLog log("terrain.placement.upright_step");
    Setup setup;
    pl::Terrain terrain;
    const auto step = [](double x, double) { return x < 0.0 ? 0.0 : kStepHigh; };
    if (!start(log, setup) || !pl::crafted_terrain(log,
                                                   setup.runtime,
                                                   setup.models,
                                                   "upright_step",
                                                   pl::crafted_grid(),
                                                   step,
                                                   terrain)) {
      return log.finish();
    }
    struct Case {
      pl::PlacementSpec spec;
      double base;
      const char* what;
    };
    // The last low node is x = -0.25, the first high node x = 0.25; between them the bilinear
    // surface ramps. A footprint wholly at x >= 0.75 sees only the plateau.
    const std::vector<Case> cases{
        {spec(0.1, 5.0, 20.0, "upright", 6.0, 4.0, 3.0), 0.0, "straddling the step: the low side"},
        {spec(-0.4, -6.0, -60.0, "upright", 16.0, 10.0, 8.0), 0.0, "a building over the step"},
        {spec(4.0, 2.0, 0.0, "upright", 6.0, 4.0, 3.0),
         kStepHigh,
         "wholly on the plateau (x >= 1)"},
        {spec(5.0, -8.0, 45.0, "upright", 4.5, 1.8, 1.5),
         kStepHigh,
         "rotated, wholly on the plateau"},
        {spec(-6.0, 9.0, 10.0, "upright", 6.0, 4.0, 3.0), 0.0, "wholly on the low side"},
    };
    for (const Case& c : cases) {
      pl::Placement placement;
      if (!place_ok(log, setup, terrain.surface.handle.object, c.spec, placement)) continue;
      const pl::ExpectedPose expected = pl::expected_pose(terrain, c.spec);
      log.near_abs(std::string(c.what) + ": FP64 exact minimum vs the node value (m)",
                   expected.base_z,
                   c.base,
                   0.0);
      for (const auto& corner : c.spec.footprint().corners()) {
        if (c.base == kStepHigh) {
          log.is_true(std::string(c.what) + ": corner on the plateau", corner[0] >= 0.75);
        }
      }
      check_pose(log, placement, c.spec, expected, c.base, expected.z_tolerance, true);
    }
    pl::remove_terrain_if_passed(log, terrain);
    return log.finish();
  }

  // ======================================================================================
  // upright_pit: one low node; inside the footprint it sets the base, two cells outside it
  // does not, half a cell outside it acts through the bilinear surface on the boundary
  // ======================================================================================

  int upright_pit() {
    CheckLog log("terrain.placement.upright_pit");
    Setup setup;
    pl::Terrain terrain;
    const LayerGrid grid = pl::crafted_grid();
    const double pit_x = grid.x0 + (kPitI + 0.5) * grid.spacing;
    const double pit_y = grid.y0 + (kPitJ + 0.5) * grid.spacing;
    log.is_true("the pit node center", pit_x == kPitX && pit_y == kPitY);
    const auto pit = [&](double x, double y) {
      return (std::abs(x - kPitX) < 1e-9 && std::abs(y - kPitY) < 1e-9) ? kPitDepth : kPitFloor;
    };
    if (!start(log, setup) ||
        !pl::crafted_terrain(log, setup.runtime, setup.models, "upright_pit", grid, pit, terrain)) {
      return log.finish();
    }
    struct Case {
      pl::PlacementSpec spec;
      std::optional<double> base;  // empty: the FP64 exact minimum (boundary piece)
      const char* what;
    };
    // Heading 0, 4 x 2 m footprints. Inside: center (0.4, 3.0). Two cells away: the near edge
    // at y = 3.25 - 1.25 = 2.0 (the pit's bilinear support ends at 2.75). Half a cell away:
    // near edge y = 3.0, where the pit weighs (1 - 0.25 / 0.5) = 0.5: 1 + 0.5 (-3.5) = -0.75.
    const std::vector<Case> cases{
        {spec(0.4, 3.0, 0.0, "upright", 4.0, 2.0, 2.0), kPitDepth, "pit node inside"},
        {spec(0.4, 1.0, 0.0, "upright", 4.0, 2.0, 2.0), kPitFloor, "pit two cells outside"},
        {spec(0.25, 2.0, 0.0, "upright", 4.0, 2.0, 2.0), std::nullopt, "pit half a cell outside"},
        {spec(0.9, 3.6, 37.0, "upright", 4.0, 2.0, 2.0), kPitDepth, "pit inside, rotated"},
    };
    for (const Case& c : cases) {
      pl::Placement placement;
      if (!place_ok(log, setup, terrain.surface.handle.object, c.spec, placement)) continue;
      const pl::ExpectedPose expected = pl::expected_pose(terrain, c.spec);
      if (c.base) {
        log.near_abs(std::string(c.what) + ": FP64 exact minimum vs the closed form (m)",
                     expected.base_z,
                     *c.base,
                     0.0);
      } else {
        log.near_abs(std::string(c.what) + ": FP64 exact minimum vs 1 + 0.5 (-3.5) (m)",
                     expected.base_z,
                     -0.75,
                     1e-12);
      }
      check_pose(log, placement, c.spec, expected, expected.base_z, expected.z_tolerance, true);
    }
    pl::remove_terrain_if_passed(log, terrain);
    return log.finish();
  }

  // ======================================================================================
  // conform_bowl: a bowl symmetric about a node; a footprint centered there is level by
  // symmetry (any heading), and upright sits on the bottom node
  // ======================================================================================

  int conform_bowl() {
    CheckLog log("terrain.placement.conform_bowl");
    Setup setup;
    pl::Terrain terrain;
    const auto bowl = [](double x, double y) {
      return kBowlCurvature * ((x - kBowlX) * (x - kBowlX) + (y - kBowlY) * (y - kBowlY)) +
             kBowlOffset;
    };
    if (!start(log, setup) || !pl::crafted_terrain(log,
                                                   setup.runtime,
                                                   setup.models,
                                                   "conform_bowl",
                                                   pl::crafted_grid(),
                                                   bowl,
                                                   terrain)) {
      return log.finish();
    }
    for (const double heading : {0.0, 30.0, 77.0, -135.0}) {
      for (const bool building : {false, true}) {
        const pl::PlacementSpec s = building
                                        ? spec(kBowlX, kBowlY, heading, "conform", 16.0, 10.0, 8.0)
                                        : spec(kBowlX, kBowlY, heading, "conform", 4.5, 1.8, 1.5);
        pl::Placement placement;
        if (!place_ok(log, setup, terrain.surface.handle.object, s, placement)) continue;
        const pl::ExpectedPose expected = pl::expected_pose(terrain, s);
        // The lattice is point-symmetric about the center and the bowl's nodes are symmetric about
        // the center node, so b = c = 0 up to FP64 rounding of the sums.
        log.near_abs(describe(s) + ": FP64 fit b", expected.fit.b, 0.0, 1e-12);
        log.near_abs(describe(s) + ": FP64 fit c", expected.fit.c, 0.0, 1e-12);
        check_pose(log,
                   placement,
                   s,
                   expected,
                   expected.fit.c0,
                   expected.z_tolerance,
                   true,
                   0.0,
                   0.0);
      }
      const pl::PlacementSpec up = spec(kBowlX, kBowlY, heading, "upright", 16.0, 10.0, 8.0);
      pl::Placement placement;
      if (!place_ok(log, setup, terrain.surface.handle.object, up, placement)) continue;
      const pl::ExpectedPose expected = pl::expected_pose(terrain, up);
      log.near_abs(describe(up) + ": FP64 exact minimum vs the bottom node (m)",
                   expected.base_z,
                   static_cast<double>(static_cast<float>(kBowlOffset)),
                   0.0);
      check_pose(log, placement, up, expected, expected.base_z, expected.z_tolerance, true);
    }
    pl::remove_terrain_if_passed(log, terrain);
    return log.finish();
  }

  // ======================================================================================
  // generated_terrain: a generated rolling terrain; both modes against the FP64 references
  // of the frozen definitions (exact minimum, lattice fit)
  // ======================================================================================

  int generated_terrain() {
    CheckLog log("terrain.placement.generated_terrain");
    Setup setup;
    if (!start(log, setup)) return log.finish();
    pl::Terrain terrain;
    terrain.export_path = fresh_directory("generated_export");
    TerrainScene scene;
    scene.seed = 402;
    scene.origin_m = {-64.0, -64.0};
    scene.extent_m = {128.0, 128.0};
    scene.spacing_m = 0.5;
    scene.style = "rolling";
    scene.elevation_range_m = 12.0;
    scene.fractions = ClassFractions{0.10, 0.40, 0.25, 0.05, 0.15, 0.05, 0.0, 0.0};
    scene.river = false;
    scene.layers_export = terrain.export_path.string();
    if (!pl::prepare_surface(log, setup.runtime, setup.models, scene, terrain)) return log.finish();
    SplitMix64 numbers(4004);
    int placed = 0;
    while (placed < 12) {
      const bool building = placed % 3 == 0;
      const bool conform = placed % 2 == 1;
      pl::PlacementSpec s =
          building ? spec(0.0, 0.0, 0.0, conform ? "conform" : "upright", 16.0, 10.0, 8.0)
                   : spec(0.0, 0.0, 0.0, conform ? "conform" : "upright", 4.5, 1.8, 1.5);
      s.x = -55.0 + 110.0 * numbers.uniform();
      s.y = -55.0 + 110.0 * numbers.uniform();
      s.heading_deg = -180.0 + 360.0 * numbers.uniform();
      if (!pl::inside_terrain(terrain.grid(), s.footprint())) continue;
      ++placed;
      pl::Placement placement;
      if (!place_ok(log, setup, terrain.surface.handle.object, s, placement)) continue;
      const pl::ExpectedPose expected = pl::expected_pose(terrain, s);
      if (!conform) {
        log.at_most(
            describe(s) + ": FP64 exact minimum <= a dense sampled minimum (m)",
            expected.base_z,
            pl::sampled_min(terrain.grid(), terrain.elevation(), s.footprint(), 160) + 1e-12);
      }
      check_pose(log,
                 placement,
                 s,
                 expected,
                 expected.pose.position[2],
                 expected.z_tolerance,
                 false);
    }
    pl::remove_terrain_if_passed(log, terrain);
    return log.finish();
  }

  // ======================================================================================
  // static_in_time: every time and epoch gives the same pose, bitwise; rates exactly 0
  // ======================================================================================

  int static_in_time() {
    CheckLog log("terrain.placement.static_in_time");
    Setup setup;
    pl::Terrain terrain;
    if (!start(log, setup) || !pl::crafted_terrain(log,
                                                   setup.runtime,
                                                   setup.models,
                                                   "static_plane",
                                                   pl::crafted_grid(),
                                                   plane1,
                                                   terrain)) {
      return log.finish();
    }
    for (const char* mode : {"upright", "conform"}) {
      const pl::PlacementSpec s = spec(-4.0, 6.0, 33.0, mode, 4.5, 1.8, 1.5);
      pl::Placement placement;
      if (!place_ok(log, setup, terrain.surface.handle.object, s, placement)) continue;
      const std::vector<double> times{0.0, -3600.5, 7.25, 1.0e6, 1.0e-9};
      pl::PoseRows first(times), second(times), no_rates(times);
      const std::string name = std::string(mode) + ": ";
      if (!log.status_ok(name + "pose at epoch E",
                         pl::query_pose(*placement.kinematics(), {kEpoch_ns}, first)) ||
          !log.status_ok(
              name + "pose at epoch E + 123456789 ns",
              pl::query_pose(*placement.kinematics(), {kEpoch_ns + 123456789}, second)) ||
          !log.status_ok(name + "pose without angular velocity",
                         pl::query_pose(*placement.kinematics(), {kEpoch_ns}, no_rates, false))) {
        continue;
      }
      std::int64_t differing = 0;
      for (std::size_t r = 0; r < times.size(); ++r) {
        for (int j = 0; j < 3; ++j) {
          differing +=
              std::memcmp(&first.position[3 * r + j], &first.position[j], sizeof(double)) != 0;
          differing +=
              std::memcmp(&second.position[3 * r + j], &first.position[j], sizeof(double)) != 0;
          differing +=
              std::memcmp(&no_rates.position[3 * r + j], &first.position[j], sizeof(double)) != 0;
          differing += first.velocity[3 * r + j] != 0.0 || second.velocity[3 * r + j] != 0.0;
          differing +=
              first.angular_velocity[3 * r + j] != 0.0 || second.angular_velocity[3 * r + j] != 0.0;
        }
        for (int j = 0; j < 4; ++j) {
          differing +=
              std::memcmp(&first.attitude[4 * r + j], &first.attitude[j], sizeof(double)) != 0;
          differing +=
              std::memcmp(&second.attitude[4 * r + j], &first.attitude[j], sizeof(double)) != 0;
          differing +=
              std::memcmp(&no_rates.attitude[4 * r + j], &first.attitude[j], sizeof(double)) != 0;
        }
      }
      log.equal(name + "values differing from row 0 at epoch E, or nonzero rates", differing, 0);
      bool untouched = true;
      for (const double w : no_rates.angular_velocity) untouched = untouched && w == pl::kSentinel;
      log.is_true(name + "an empty angular-velocity view is not written", untouched);
    }
    pl::remove_terrain_if_passed(log, terrain);
    return log.finish();
  }

  // ======================================================================================
  // pose_views: host f64 views of the stated shapes only; a refusal writes nothing
  // ======================================================================================

  int pose_views() {
    CheckLog log("terrain.placement.pose_views");
    Setup setup;
    pl::Terrain terrain;
    if (!start(log, setup) || !pl::crafted_terrain(log,
                                                   setup.runtime,
                                                   setup.models,
                                                   "views_plane",
                                                   pl::crafted_grid(),
                                                   plane1,
                                                   terrain)) {
      return log.finish();
    }
    pl::Placement placement;
    if (!place_ok(log,
                  setup,
                  terrain.surface.handle.object,
                  spec(1.0, 1.0, 10.0, "conform", 4.5, 1.8, 1.5),
                  placement)) {
      return log.finish();
    }
    const curf::IKinematics& k = *placement.kinematics();
    const curf::Epoch epoch{kEpoch_ns};
    {
      pl::PoseRows rows({0.0, 1.0});
      DeviceArray<double> device;
      if (device.allocate(log, 6)) {
        curf::TensorView pos = pl::host_tensor(device.data(), 2, 3);
        pos.device = curf::Device::cuda;
        pos.device_id = 0;
        log.status_refused("position on the device",
                           k.pose(epoch,
                                  pl::host_tensor(rows.times.data(), 2, 0),
                                  pos,
                                  pl::host_tensor(rows.velocity.data(), 2, 3),
                                  pl::host_tensor(rows.attitude.data(), 2, 4),
                                  pl::host_tensor(rows.angular_velocity.data(), 2, 3)));
        log.is_true("nothing written", rows.untouched());
      }
    }
    {
      pl::PoseRows rows({0.0, 1.0});
      std::vector<double> wide(8, pl::kSentinel);
      log.status_refused("position width 4",
                         k.pose(epoch,
                                pl::host_tensor(rows.times.data(), 2, 0),
                                pl::host_tensor(wide.data(), 2, 4),
                                pl::host_tensor(rows.velocity.data(), 2, 3),
                                pl::host_tensor(rows.attitude.data(), 2, 4),
                                pl::host_tensor(rows.angular_velocity.data(), 2, 3)));
      log.is_true("nothing written", rows.untouched());
    }
    {
      pl::PoseRows rows({0.0, 1.0});
      log.status_refused("attitude width 3",
                         k.pose(epoch,
                                pl::host_tensor(rows.times.data(), 2, 0),
                                pl::host_tensor(rows.position.data(), 2, 3),
                                pl::host_tensor(rows.velocity.data(), 2, 3),
                                pl::host_tensor(rows.attitude.data(), 2, 3),
                                pl::host_tensor(rows.angular_velocity.data(), 2, 3)));
      log.is_true("nothing written", rows.untouched());
    }
    {
      pl::PoseRows rows({0.0, 1.0});
      curf::TensorView time = pl::host_tensor(rows.times.data(), 2, 1);  // rank 2
      log.status_refused("time of rank 2",
                         k.pose(epoch,
                                time,
                                pl::host_tensor(rows.position.data(), 2, 3),
                                pl::host_tensor(rows.velocity.data(), 2, 3),
                                pl::host_tensor(rows.attitude.data(), 2, 4),
                                pl::host_tensor(rows.angular_velocity.data(), 2, 3)));
      log.is_true("nothing written", rows.untouched());
    }
    {
      pl::PoseRows rows({0.0, std::numeric_limits<double>::quiet_NaN(), 2.0});
      log.status_refused("a NaN time", pl::query_pose(k, epoch, rows));
      log.is_true("nothing written (rows before the NaN included)", rows.untouched());
    }
    {
      pl::PoseRows rows({0.0, std::numeric_limits<double>::infinity()});
      log.status_refused("an infinite time", pl::query_pose(k, epoch, rows));
      log.is_true("nothing written", rows.untouched());
    }
    {
      std::vector<double> none(1, 0.0);
      log.status_ok("N = 0",
                    k.pose(epoch,
                           pl::host_tensor(none.data(), 0, 0),
                           pl::host_tensor(none.data(), 0, 3),
                           pl::host_tensor(none.data(), 0, 3),
                           pl::host_tensor(none.data(), 0, 4),
                           curf::TensorView{}));
    }
    pl::remove_terrain_if_passed(log, terrain);
    return log.finish();
  }

  // ======================================================================================
  // footprint_outside: every corner must lie inside the closed layer rectangle
  // ======================================================================================

  int footprint_outside() {
    CheckLog log("terrain.placement.footprint_outside");
    Setup setup;
    pl::Terrain terrain;
    if (!start(log, setup) || !pl::crafted_terrain(log,
                                                   setup.runtime,
                                                   setup.models,
                                                   "outside_plane",
                                                   pl::crafted_grid(),
                                                   plane1,
                                                   terrain)) {
      return log.finish();
    }
    // The rectangle is [-32, 32]^2.
    struct Case {
      pl::PlacementSpec spec;
      bool accepted;
      const char* what;
    };
    const std::vector<Case> cases{
        {spec(29.75, 0.0, 0.0, "upright", 4.5, 1.8, 1.5),
         true,
         "a corner exactly on x = 32 (closed)"},
        {spec(29.76, 0.0, 0.0, "upright", 4.5, 1.8, 1.5), false, "a corner 0.01 m beyond x = 32"},
        {spec(0.0, -31.09, 0.0, "conform", 4.5, 1.8, 1.5), true, "conform, inside by 0.01 m"},
        {spec(0.0, -31.11, 0.0, "conform", 4.5, 1.8, 1.5),
         false,
         "conform, a corner 0.01 m beyond y = -32"},
        {spec(-24.5, 24.5, 0.0, "upright", 14.0, 14.0, 8.0), true, "inside at heading 0"},
        {spec(-24.5, 24.5, 45.0, "upright", 14.0, 14.0, 8.0),
         false,
         "the same footprint at 45 deg"},
        {spec(40.0, 0.0, 0.0, "upright", 4.5, 1.8, 1.5), false, "wholly outside"},
    };
    for (const Case& c : cases) {
      log.is_true(std::string(c.what) + ": the FP64 corner test agrees",
                  pl::inside_terrain(terrain.grid(), c.spec.footprint()) == c.accepted);
      pl::Placement placement;
      std::string stage;
      const curf::Status status =
          place(setup, terrain.surface.handle.object, c.spec, placement, stage);
      if (c.accepted) {
        log.status_ok(std::string(c.what) + ": accepted", status);
      } else {
        log.is_true(std::string(c.what) + ": refused at bind or prepare",
                    !curf::is_ok(status) && (stage == "bind" || stage == "prepare"),
                    stage);
        if (placement.kinematics() != nullptr) {
          pl::PoseRows rows;
          log.status_refused(std::string(c.what) + ": pose refused",
                             pl::query_pose(*placement.kinematics(), {kEpoch_ns}, rows));
        }
      }
    }
    pl::remove_terrain_if_passed(log, terrain);
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::array<NamedCheck, 12> checks{{
      {"factory", factory},
      {"schema_refusals", schema_refusals},
      {"bind_refusals", bind_refusals},
      {"upright_plane", upright_plane},
      {"conform_plane", conform_plane},
      {"upright_step", upright_step},
      {"upright_pit", upright_pit},
      {"conform_bowl", conform_bowl},
      {"generated_terrain", generated_terrain},
      {"static_in_time", static_in_time},
      {"pose_views", pose_views},
      {"footprint_outside", footprint_outside},
  }};
  return dispatch(argc, argv, checks, true);
}
