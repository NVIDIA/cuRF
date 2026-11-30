// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Pure motion laws behind the kinematics models: analytic tracks, the
 *        six-degree-of-freedom oscillation added to a base pose, and the slerp
 *        angular velocity of a pose table. Header-only and free of model state, so
 *        each law can be evaluated and checked on its own.
 *
 * The laws are described in docs/explanation/simulation/physics/ship-motion-and-ship-sea.md.
 */
#pragma once

#include <array>
#include <cmath>
#include <vector>

#include "radio/rigid_motion.hpp"

namespace curf::scene::detail {
  // One rigid pose: scene position (m), velocity (m/s), body-to-scene
  // attitude and scene-frame angular velocity (rad/s).
  struct RigidPose {
    rigid::Vec3 position{}, velocity{};
    rigid::Quat attitude{1, 0, 0, 0};
    rigid::Vec3 angular_velocity{};
  };

  // sin(x) / x, exact to rounding near zero.
  inline double sinc(double x) noexcept {
    return std::abs(x) < 1e-4 ? 1 - x * x / 6 * (1 - x * x / 20) : std::sin(x) / x;
  }

  // Horizontal track from position p0 and heading psi0 at t = 0; z is constant
  // and the body yaw follows the heading.
  struct TrackLaw {
    enum class Kind { stationary, constant_velocity, constant_turn_rate, serpentine };
    Kind kind = Kind::stationary;
    rigid::Vec3 position{};
    double heading = 0, speed = 0, turn_rate = 0, amplitude = 0, wavenumber = 0, phase = 0;

    RigidPose evaluate(double t) const noexcept {
      const double cos_heading = std::cos(heading), sin_heading = std::sin(heading);
      RigidPose out;
      out.position = position;
      double yaw = heading, yaw_rate = 0;
      switch (kind) {
        case Kind::stationary:
          break;
        case Kind::constant_velocity:
          out.position[0] += speed * t * cos_heading;
          out.position[1] += speed * t * sin_heading;
          out.velocity = {speed * cos_heading, speed * sin_heading, 0};
          break;
        case Kind::constant_turn_rate: {
          // The chord of the arc: length s t sinc(a/2) along the mean heading.
          const double turned = turn_rate * t;
          const double chord = speed * t * sinc(0.5 * turned);
          const double mean = heading + 0.5 * turned;
          out.position[0] += chord * std::cos(mean);
          out.position[1] += chord * std::sin(mean);
          yaw = heading + turned;
          yaw_rate = turn_rate;
          out.velocity = {speed * std::cos(yaw), speed * std::sin(yaw), 0};
          break;
        }
        case Kind::serpentine: {
          // The lateral offset is referenced to its value at t = 0, so the track
          // starts at the reference position for any phase.
          const double along = speed * t;
          const double argument = wavenumber * along + phase;
          const double lateral = amplitude * (std::sin(argument) - std::sin(phase));
          const double lateral_speed = amplitude * wavenumber * speed * std::cos(argument);
          out.position[0] += along * cos_heading - lateral * sin_heading;
          out.position[1] += along * sin_heading + lateral * cos_heading;
          out.velocity = {speed * cos_heading - lateral_speed * sin_heading,
                          speed * sin_heading + lateral_speed * cos_heading,
                          0};
          yaw = heading + std::atan2(lateral_speed, speed);
          // d/dt atan2(l', s) with l'' = -A k^2 s^2 sin(argument).
          yaw_rate = -amplitude * wavenumber * wavenumber * speed * speed * speed *
                     std::sin(argument) / (speed * speed + lateral_speed * lateral_speed);
          break;
        }
      }
      out.attitude = rigid::about_axis(2, yaw);
      out.angular_velocity = {0, 0, yaw_rate};
      return out;
    }
  };

  // Sums of sinusoids a sin(w t + phi) on surge, sway, heave (m) and roll,
  // pitch, yaw (rad), added to a base pose: the translation along the base
  // body axes, the rotation after the base attitude (yaw, pitch, roll).
  struct OscillationLaw {
    struct Term {
      double amplitude = 0, angular_frequency = 0, phase = 0;
    };
    enum Component { surge, sway, heave, roll, pitch, yaw };
    std::array<std::vector<Term>, 6> terms;

    RigidPose apply(double t, const RigidPose& base) const noexcept {
      std::array<double, 6> value{}, rate{};
      for (int component = 0; component < 6; ++component)
        for (const Term& term : terms[component]) {
          const double argument = term.angular_frequency * t + term.phase;
          value[component] += term.amplitude * std::sin(argument);
          rate[component] += term.amplitude * term.angular_frequency * std::cos(argument);
        }
      return compose(value, rate, base);
    }

    // The base pose plus the six motions `value` and their rates, in Component order:
    // p = p_b + R_b d, v = v_b + w_b x R_b d + R_b d', q = q_b q_z(yaw) q_y(pitch) q_x(roll)
    // and w = w_b + R_b (Euler rates of yaw, pitch, roll).
    static RigidPose compose(const std::array<double, 6>& value,
                             const std::array<double, 6>& rate,
                             const RigidPose& base) noexcept {
      const rigid::Vec3 offset =
          rigid::rotate(base.attitude, {value[surge], value[sway], value[heave]});
      const rigid::Vec3 offset_rate =
          rigid::rotate(base.attitude, {rate[surge], rate[sway], rate[heave]});
      RigidPose out;
      out.position = rigid::add(base.position, offset);
      out.velocity =
          rigid::add(base.velocity,
                     rigid::add(rigid::cross(base.angular_velocity, offset), offset_rate));
      out.attitude = rigid::multiply(base.attitude,
                                     rigid::yaw_pitch_roll(value[yaw], value[pitch], value[roll]));
      out.angular_velocity = rigid::add(
          base.angular_velocity,
          rigid::rotate(
              base.attitude,
              rigid::euler_rate(value[yaw], value[pitch], rate[yaw], rate[pitch], rate[roll])));
      return out;
    }
  };

  // Scene-frame angular velocity of shortest-arc slerp from start to end over
  // interval_s: with delta = start* end on the short arc, the body-frame rate
  // is axis * angle / interval_s and R(start) carries it to the scene frame.
  // Both quaternions must be unit length.
  inline rigid::Vec3 slerp_rate(const rigid::Quat& start,
                                const rigid::Quat& end,
                                double interval_s) noexcept;

  // The short-arc turn of slerp_rate: delta = start* end with a nonnegative scalar part,
  // the sine of half its angle, and the scale angle / (sine * interval_s) that turns the
  // vector part of delta into the body-frame rate. No turn (sine not above 0) has scale 0.
  struct SlerpTurn {
    rigid::Quat delta{1, 0, 0, 0};
    double sine = 0, scale = 0;
  };
  inline SlerpTurn slerp_turn(const rigid::Quat& start,
                              const rigid::Quat& end,
                              double interval_s) noexcept {
    SlerpTurn turn;
    turn.delta = rigid::multiply(rigid::conjugate(start), end);
    if (turn.delta[0] < 0)
      for (double& component : turn.delta) component = -component;
    const rigid::Quat& delta = turn.delta;
    turn.sine = std::sqrt(delta[1] * delta[1] + delta[2] * delta[2] + delta[3] * delta[3]);
    if (!(turn.sine > 0)) return turn;
    const double angle = 2 * std::atan2(turn.sine, delta[0]);
    turn.scale = angle / (turn.sine * interval_s);
    return turn;
  }

  inline rigid::Vec3 slerp_rate(const rigid::Quat& start,
                                const rigid::Quat& end,
                                double interval_s) noexcept {
    const SlerpTurn turn = slerp_turn(start, end, interval_s);
    if (!(turn.sine > 0)) return {0, 0, 0};
    return rigid::rotate(start,
                         rigid::scale({turn.delta[1], turn.delta[2], turn.delta[3]}, turn.scale));
  }
}  // namespace curf::scene::detail
