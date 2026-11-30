// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Checks of the motion laws (src/simulation/radio/motion_laws.hpp) against their closed
 *        forms, finite differences and the body-axis sign conventions. The laws are
 *        described in docs/explanation/simulation/physics/ship-motion-and-ship-sea.md.
 *
 * Usage: curf_kinematics_motion_laws_test <check>
 */
#include "radio/motion_laws.hpp"

#include <cstdio>
#include <cstring>
#include <functional>
#include <numbers>
#include <string>

namespace {
  using namespace curf::scene::detail;
  using rigid::Quat;
  using rigid::Vec3;

  constexpr double kPi = std::numbers::pi;
  constexpr double kStep = 1e-4;         // central-difference step, s
  constexpr double kDifference = 1e-6;   // finite-difference agreement, relative
  constexpr double kQuaternion = 1e-12;  // componentwise, up to sign
  int failures = 0;

  void check(bool ok, const std::string& what) {
    if (!ok) {
      std::fprintf(stderr, "FAIL: %s\n", what.c_str());
      ++failures;
    }
  }

  double scale_of(const Vec3& v) { return std::max(1.0, std::sqrt(rigid::dot(v, v))); }

  void near(const Vec3& got, const Vec3& want, double tolerance, const std::string& what) {
    const double bound = tolerance * scale_of(want);
    for (int j = 0; j < 3; ++j)
      if (!(std::abs(got[j] - want[j]) <= bound)) {
        check(false,
              what + " [" + std::to_string(j) + "] got " + std::to_string(got[j]) + " want " +
                  std::to_string(want[j]));
        return;
      }
  }

  void same_rotation(const Quat& got, const Quat& want, const std::string& what) {
    double plus = 0, minus = 0;
    for (int j = 0; j < 4; ++j) {
      plus = std::max(plus, std::abs(got[j] - want[j]));
      minus = std::max(minus, std::abs(got[j] + want[j]));
    }
    check(std::min(plus, minus) <= kQuaternion, what + " quaternion");
  }

  // Central differences of position and attitude: velocity, and the
  // scene-frame angular velocity from q' q* = 0.5 (0, w).
  void differences_match(const std::function<RigidPose(double)>& law,
                         double t,
                         const std::string& what) {
    const RigidPose at = law(t), before = law(t - kStep), after = law(t + kStep);
    Vec3 velocity{}, quaternion_rate_vector{};
    Quat rate{};
    for (int j = 0; j < 3; ++j)
      velocity[j] = (after.position[j] - before.position[j]) / (2 * kStep);
    // Keep both neighbors on the same hemisphere as `at`.
    Quat b = before.attitude, a = after.attitude;
    double db = 0, da = 0;
    for (int j = 0; j < 4; ++j) {
      db += b[j] * at.attitude[j];
      da += a[j] * at.attitude[j];
    }
    for (int j = 0; j < 4; ++j) {
      if (db < 0) b[j] = -b[j];
      if (da < 0) a[j] = -a[j];
      rate[j] = (a[j] - b[j]) / (2 * kStep);
    }
    const Quat product = rigid::multiply(rate, rigid::conjugate(at.attitude));
    quaternion_rate_vector = {2 * product[1], 2 * product[2], 2 * product[3]};
    near(at.velocity, velocity, kDifference, what + " velocity vs finite difference");
    near(at.angular_velocity,
         quaternion_rate_vector,
         kDifference,
         what + " angular velocity vs finite difference");
  }

  TrackLaw track(TrackLaw::Kind kind) {
    TrackLaw law;
    law.kind = kind;
    law.position = {120.0, -40.0, 3.5};
    law.heading = 0.7;
    law.speed = 6.0;
    law.turn_rate = 0.05;
    law.amplitude = 15.0;
    law.wavenumber = 2 * kPi / 400.0;
    law.phase = 0.4;
    return law;
  }

  const double kTimes[] = {-7.0, 0.0, 2.5, 600.0};

  void track_stationary() {
    const TrackLaw law = track(TrackLaw::Kind::stationary);
    for (const double t : kTimes) {
      const RigidPose pose = law.evaluate(t);
      check(pose.position == law.position, "stationary position");
      check(pose.velocity == Vec3{0, 0, 0} && pose.angular_velocity == Vec3{0, 0, 0},
            "stationary rates");
      same_rotation(pose.attitude, rigid::about_axis(2, law.heading), "stationary");
    }
  }

  void track_constant_velocity() {
    const TrackLaw law = track(TrackLaw::Kind::constant_velocity);
    const Vec3 heading{std::cos(law.heading), std::sin(law.heading), 0};
    for (const double t : kTimes) {
      const RigidPose pose = law.evaluate(t);
      near(pose.position,
           rigid::add(law.position, rigid::scale(heading, law.speed * t)),
           1e-9,
           "constant velocity position");
      near(pose.velocity, rigid::scale(heading, law.speed), 1e-12, "constant velocity");
      check(pose.angular_velocity == Vec3{0, 0, 0}, "constant velocity angular velocity");
      same_rotation(pose.attitude, rigid::about_axis(2, law.heading), "constant velocity");
      differences_match([&](double s) { return law.evaluate(s); }, t, "constant velocity");
    }
  }

  void track_turn() {
    const TrackLaw law = track(TrackLaw::Kind::constant_turn_rate);
    const double radius = law.speed / law.turn_rate;
    // Center of the circle: to port of the heading at t = 0.
    const Vec3 center =
        rigid::add(law.position,
                   rigid::scale({-std::sin(law.heading), std::cos(law.heading), 0}, radius));
    for (const double t : kTimes) {
      const RigidPose pose = law.evaluate(t);
      const double yaw = law.heading + law.turn_rate * t;
      const Vec3 want =
          rigid::add(center, rigid::scale({std::sin(yaw), -std::cos(yaw), 0}, radius));
      near(pose.position, want, 1e-9, "turn position");
      near(pose.velocity,
           {law.speed * std::cos(yaw), law.speed * std::sin(yaw), 0},
           1e-12,
           "turn velocity");
      near(pose.angular_velocity, {0, 0, law.turn_rate}, 1e-15, "turn angular velocity");
      same_rotation(pose.attitude, rigid::about_axis(2, yaw), "turn");
      differences_match([&](double s) { return law.evaluate(s); }, t, "turn");
    }
    near(law.evaluate(2 * kPi / law.turn_rate).position, law.position, 1e-9, "full turn closes");
  }

  void track_turn_limit() {
    TrackLaw turn = track(TrackLaw::Kind::constant_turn_rate);
    turn.turn_rate = 1e-12;
    const TrackLaw straight = track(TrackLaw::Kind::constant_velocity);
    for (const double t : kTimes)
      near(turn.evaluate(t).position, straight.evaluate(t).position, 1e-9, "turn-rate limit");
  }

  void track_serpentine() {
    const TrackLaw law = track(TrackLaw::Kind::serpentine);
    check(law.evaluate(0).position == law.position, "serpentine starts at the reference");
    for (const double t : kTimes) {
      const RigidPose pose = law.evaluate(t);
      const double argument = law.wavenumber * law.speed * t + law.phase;
      const double lateral_speed = law.amplitude * law.wavenumber * law.speed * std::cos(argument);
      // Closed form: along the course plus the lateral offset to port (+n).
      const Vec3 course{std::cos(law.heading), std::sin(law.heading), 0};
      const Vec3 port{-std::sin(law.heading), std::cos(law.heading), 0};
      const double lateral = law.amplitude * (std::sin(argument) - std::sin(law.phase));
      near(pose.position,
           rigid::add(law.position,
                      rigid::add(rigid::scale(course, law.speed * t), rigid::scale(port, lateral))),
           1e-9,
           "serpentine position");
      near(pose.velocity,
           rigid::add(rigid::scale(course, law.speed), rigid::scale(port, lateral_speed)),
           1e-12,
           "serpentine velocity");
      same_rotation(pose.attitude,
                    rigid::about_axis(2, law.heading + std::atan2(lateral_speed, law.speed)),
                    "serpentine");
      differences_match([&](double s) { return law.evaluate(s); }, t, "serpentine");
    }
  }

  OscillationLaw::Term term(double amplitude, double period_s, double phase) {
    return {amplitude, 2 * kPi / period_s, phase};
  }

  void oscillation_identity() {
    const TrackLaw base = track(TrackLaw::Kind::constant_turn_rate);
    const OscillationLaw none;
    for (const double t : kTimes) {
      const RigidPose a = base.evaluate(t), b = none.apply(t, a);
      check(std::memcmp(&a, &b, sizeof(RigidPose)) == 0, "zero oscillation is bitwise the base");
    }
  }

  void oscillation_roll_sign() {
    const TrackLaw base = track(TrackLaw::Kind::stationary);
    OscillationLaw roll;
    roll.terms[OscillationLaw::roll].push_back(term(0.1, 8.0, 0.0));
    const double t = 2.0;  // a quarter period: roll = +0.1 rad
    const RigidPose pose = roll.apply(t, base.evaluate(t));
    const Vec3 port = rigid::rotate(pose.attitude, {0, 1, 0});
    check(port[2] > 0, "positive roll raises port");
    same_rotation(pose.attitude,
                  rigid::multiply(rigid::about_axis(2, base.heading), rigid::about_axis(0, 0.1)),
                  "roll");
    const double rate = 0.1 * 2 * kPi / 8.0 * std::cos(2 * kPi * t / 8.0);
    near(pose.angular_velocity,
         rigid::rotate(rigid::about_axis(2, base.heading), {rate, 0, 0}),
         1e-15,
         "roll angular velocity");
    differences_match([&](double s) { return roll.apply(s, base.evaluate(s)); }, 1.3, "roll");
  }

  void oscillation_pitch_sign() {
    const TrackLaw base = track(TrackLaw::Kind::stationary);
    OscillationLaw pitch;
    pitch.terms[OscillationLaw::pitch].push_back(term(0.05, 6.0, 0.0));
    const RigidPose pose = pitch.apply(1.5, base.evaluate(1.5));  // pitch = +0.05 rad
    check(rigid::rotate(pose.attitude, {1, 0, 0})[2] < 0, "positive pitch puts the bow down");
  }

  void oscillation_heave() {
    const TrackLaw base = track(TrackLaw::Kind::constant_velocity);
    OscillationLaw heave;
    heave.terms[OscillationLaw::heave].push_back(term(1.2, 9.0, 0.3));
    for (const double t : kTimes) {
      const RigidPose a = base.evaluate(t), b = heave.apply(t, a);
      const double argument = 2 * kPi * t / 9.0 + 0.3;
      check(std::abs(b.position[2] - (a.position[2] + 1.2 * std::sin(argument))) <= 1e-12,
            "heave position");
      check(std::abs(b.velocity[2] - 1.2 * 2 * kPi / 9.0 * std::cos(argument)) <= 1e-12,
            "heave velocity");
    }
  }

  void oscillation_combined() {
    const TrackLaw base = track(TrackLaw::Kind::constant_turn_rate);
    OscillationLaw all;
    all.terms[OscillationLaw::surge].push_back(term(0.4, 11.0, 0.1));
    all.terms[OscillationLaw::sway].push_back(term(0.6, 13.0, 0.2));
    all.terms[OscillationLaw::heave].push_back(term(1.0, 9.0, 0.3));
    all.terms[OscillationLaw::heave].push_back(term(0.3, 4.0, 1.1));
    all.terms[OscillationLaw::roll].push_back(term(0.09, 10.0, 0.4));
    all.terms[OscillationLaw::pitch].push_back(term(0.035, 8.0, 0.5));
    all.terms[OscillationLaw::yaw].push_back(term(0.02, 15.0, 0.6));
    for (const double t : {-3.0, 0.0, 1.7, 44.4})
      differences_match([&](double s) { return all.apply(s, base.evaluate(s)); }, t, "combined");
  }

  void sampled_omega() {
    // 0.5 rad about a tilted axis over 2 s: 0.25 rad/s in the start's body frame.
    Vec3 axis{0.3, -0.5, 0.8};
    const double length = std::sqrt(rigid::dot(axis, axis));
    axis = rigid::scale(axis, 1 / length);
    const Quat start = rigid::yaw_pitch_roll(0.4, -0.2, 0.1);
    Quat turn{std::cos(0.25), 0, 0, 0};
    for (int j = 0; j < 3; ++j) turn[1 + j] = std::sin(0.25) * axis[j];
    const Quat end = rigid::multiply(start, turn);
    near(slerp_rate(start, end, 2.0),
         rigid::rotate(start, rigid::scale(axis, 0.25)),
         1e-14,
         "slerp angular velocity");
    // The opposite sign of the end quaternion is the same rotation.
    const Quat flipped{-end[0], -end[1], -end[2], -end[3]};
    near(slerp_rate(start, flipped, 2.0), slerp_rate(start, end, 2.0), 1e-14, "slerp short arc");
    near(slerp_rate(start, start, 2.0), {0, 0, 0}, 1e-15, "no turn, no rate");
  }
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const struct {
    const char* name;
    void (*run)();
  } checks[] = {{"track_stationary", track_stationary},
                {"track_constant_velocity", track_constant_velocity},
                {"track_turn", track_turn},
                {"track_turn_limit", track_turn_limit},
                {"track_serpentine", track_serpentine},
                {"oscillation_identity", oscillation_identity},
                {"oscillation_roll_sign", oscillation_roll_sign},
                {"oscillation_pitch_sign", oscillation_pitch_sign},
                {"oscillation_heave", oscillation_heave},
                {"oscillation_combined", oscillation_combined},
                {"sampled_omega", sampled_omega}};
  for (const auto& entry : checks)
    if (!std::strcmp(argv[1], entry.name)) {
      entry.run();
      if (failures) std::fprintf(stderr, "%s: %d failure(s)\n", entry.name, failures);
      return failures ? 1 : 0;
    }
  std::fprintf(stderr, "unknown check %s\n", argv[1]);
  return 2;
}
