// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The motion models of a configuration: which scene form carries the targets, which
 * models a dwell evaluates, their reference epochs, and the host check that each pose a dwell
 * queries is finite.
 *
 * The poses are computed with the models' own laws (radio/motion_laws.hpp for the track and
 * the oscillation, the linear law, and the cubic Hermite of radio/knot_hermite.hpp for sampled
 * knots), at the dwell's first and last queried instants, with the time since each model's
 * reference taken as the models take it (the epoch difference in long double, then the offset).
 * A seakeeping model's response needs the sea, which only its pipeline computes: on the host it
 * takes its base's pose and bounds (the wave response, meters and degrees, left out), and a
 * response that is not finite is refused by the model when the pipeline is prepared.
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <string>
#include <vector>

#include "internal.hpp"
#include "radio/knot_hermite.hpp"
#include "radio/knot_rules.hpp"
#include "radio/motion_laws.hpp"

namespace curf::simulator_detail {
  namespace {
    namespace rigid = scene::detail::rigid;
    using scene::detail::RigidPose;

    // Seconds from `origin` to `epoch` plus `offset`, as the models compute them.
    double seconds(Epoch epoch, Epoch origin, double offset) noexcept {
      return static_cast<double>(
          (static_cast<long double>(epoch.gps_ns) - static_cast<long double>(origin.gps_ns)) *
              1e-9L +
          offset);
    }

    bool finite(const RigidPose& pose) noexcept {
      const auto all = [](const auto& values) {
        return std::ranges::all_of(values, [](double value) { return std::isfinite(value); });
      };
      return all(pose.position) && all(pose.velocity) && all(pose.attitude) &&
             all(pose.angular_velocity);
    }

    // The pose of a sampled model on the knot interval that holds `t_s` (seconds after its
    // reference, which is `offset_s` after `epoch`; the ends clamp, since coverage is
    // check_coverage's): the Hermite position and velocity, the slerped attitude (the
    // interval's first outside the knots) and the interval's slerp rate.
    RigidPose sampled_pose(const TrajectoryData& path, double t_s, Epoch epoch, double offset_s) {
      const std::vector<double>& times = path.times_s;
      std::vector<Vec3> derived;
      const std::vector<Vec3>* velocities = &path.velocity_m_s;
      if (velocities->empty()) {
        (void)derive_velocities(times, path.position_m, derived);
        velocities = &derived;
      }
      std::size_t k = 0;
      while (k + 2 < times.size() && t_s >= times[k + 1]) ++k;
      std::array<double, 4> start{1, 0, 0, 0}, end{1, 0, 0, 0};
      if (!path.attitude.empty()) {
        (void)scene::detail::knot_attitude(path.attitude[k].data(), start);
        end = start;
        if (k + 1 < times.size())
          (void)scene::detail::knot_attitude(path.attitude[k + 1].data(), end);
      }
      RigidPose pose;
      pose.attitude = start;
      Quat turned{};
      if (knot_attitude_at(path, epoch, offset_s, turned)) pose.attitude = turned;
      if (times.size() == 1) {
        pose.position = path.position_m[0];
        pose.velocity = (*velocities)[0];
        return pose;
      }
      const double h = times[k + 1] - times[k];
      const double u = std::min(std::max((t_s - times[k]) / h, 0.0), 1.0);
      scene::detail::hermite_knot(path.position_m[k].data(),
                                  (*velocities)[k].data(),
                                  path.position_m[k + 1].data(),
                                  (*velocities)[k + 1].data(),
                                  u,
                                  h,
                                  pose.position.data(),
                                  pose.velocity.data());
      pose.angular_velocity = scene::detail::slerp_rate(start, end, h);
      return pose;
    }

    // The pose of motions[index] at `offset_s` after `epoch`; `depth` bounds a base chain
    // (check_motions refuses cycles).
    RigidPose pose_of(const ConfigData& config,
                      const DwellIdentity& identity,
                      std::size_t index,
                      double offset_s,
                      std::size_t depth = 0) {
      const MotionData& motion = config.motions[index];
      const MotionModel& model = motion.value;
      if (model.kind == MotionKind::sampled)
        return sampled_pose(motion.trajectory,
                            seconds(identity.epoch, motion.trajectory.reference, offset_s),
                            identity.epoch,
                            offset_s);
      if (model.kind == MotionKind::seakeeping)
        return depth > config.motions.size() || !model.base
                   ? RigidPose{}
                   : pose_of(config, identity, *model.base, offset_s, depth + 1);
      const double elapsed_s =
          seconds(identity.epoch, motion_reference(motion, identity), offset_s);
      RigidPose pose;
      switch (model.kind) {
        case MotionKind::linear:
          for (std::size_t j = 0; j < 3; ++j) {
            pose.position[j] = model.position_m[j] + model.velocity_m_s[j] * elapsed_s;
            pose.velocity[j] = model.velocity_m_s[j];
          }
          (void)scene::detail::knot_attitude(model.attitude.data(), pose.attitude);
          return pose;
        case MotionKind::track: {
          scene::detail::TrackLaw law;
          law.position = model.position_m;
          law.heading = model.heading_rad;
          law.speed = model.speed_m_s;
          law.turn_rate = model.turn_rate_rad_s;
          law.amplitude = model.lateral_amplitude_m;
          law.phase = model.phase_rad;
          switch (model.track) {
            case TrackKind::stationary:
              law.kind = scene::detail::TrackLaw::Kind::stationary;
              break;
            case TrackKind::constant_velocity:
              law.kind = scene::detail::TrackLaw::Kind::constant_velocity;
              break;
            case TrackKind::constant_turn_rate:
              law.kind = scene::detail::TrackLaw::Kind::constant_turn_rate;
              break;
            case TrackKind::serpentine:
              law.kind = scene::detail::TrackLaw::Kind::serpentine;
              law.wavenumber = 2 * std::numbers::pi / model.wavelength_m;
              break;
          }
          return law.evaluate(elapsed_s);
        }
        case MotionKind::oscillation: {
          if (depth > config.motions.size() || !model.base) return pose;
          const RigidPose base = pose_of(config, identity, *model.base, offset_s, depth + 1);
          scene::detail::OscillationLaw law;
          for (std::size_t component = 0; component < 6; ++component)
            for (const Sinusoid& term : motion.terms[component])
              law.terms[component].push_back(
                  {term.amplitude, 2 * std::numbers::pi / term.period_s, term.phase_rad});
          return law.apply(elapsed_s, base);
        }
        case MotionKind::sampled:
        case MotionKind::seakeeping:
          break;
      }
      return pose;
    }

    double norm(const rigid::Vec3& v) noexcept { return std::hypot(v[0], v[1], v[2]); }

    // Bounds of one motion model over the dwell's queried interval: its position (norm), its
    // speed and its angular rate. They come from the model's parameters and the elapsed time
    // at the interval's two ends, not from samples: the position of a linear model or a track
    // moves from its reference position by at most speed x |elapsed|, and |elapsed| is largest
    // at an end of the interval; a track's or an oscillation's speed and rate do not grow with
    // time, and an oscillation's terms peak anywhere within the dwell, so they are bounded by
    // their amplitudes (a sinusoid a sin(w t + phi) moves by at most |a| at a rate of at most
    // |a| w, and the Euler-rate angular velocity by at most the sum of the three rates). A
    // sampled model's speed is that of its knots (their velocities and each interval's mean
    // velocity: the bound applies to the knots, not to the interpolant between them), and its
    // position the knots' plus the longest interval times 3.5 times that speed, which bounds
    // the cubic Hermite's excursion.
    struct Bound {
      double position = 0, speed = 0, rate = 0;
    };
    Bound bound_of(const ConfigData& config,
                   const DwellIdentity& identity,
                   std::size_t index,
                   const DwellTiming& timing,
                   std::size_t depth = 0) {
      const MotionData& motion = config.motions[index];
      const MotionModel& model = motion.value;
      Bound bound;
      if (model.kind == MotionKind::sampled) {
        const TrajectoryData& path = motion.trajectory;
        std::vector<Vec3> derived;
        const std::vector<Vec3>* velocities = &path.velocity_m_s;
        if (velocities->empty()) {
          (void)derive_velocities(path.times_s, path.position_m, derived);
          velocities = &derived;
        }
        double longest = 0;
        for (std::size_t k = 0; k < path.times_s.size(); ++k) {
          bound.position = std::max(bound.position, norm(path.position_m[k]));
          bound.speed = std::max(bound.speed, norm((*velocities)[k]));
          if (k == 0) continue;
          const double h = path.times_s[k] - path.times_s[k - 1];
          longest = std::max(longest, h);
          rigid::Vec3 mean{};
          for (std::size_t j = 0; j < 3; ++j)
            mean[j] = (path.position_m[k][j] - path.position_m[k - 1][j]) / h;
          bound.speed = std::max(bound.speed, norm(mean));
          if (path.attitude.size() == path.times_s.size()) {
            std::array<double, 4> start{}, end{};
            (void)scene::detail::knot_attitude(path.attitude[k - 1].data(), start);
            (void)scene::detail::knot_attitude(path.attitude[k].data(), end);
            bound.rate = std::max(bound.rate, norm(scene::detail::slerp_rate(start, end, h)));
          }
        }
        bound.position += longest * 3.5 * bound.speed;
        return bound;
      }
      if (model.kind == MotionKind::seakeeping)
        return depth > config.motions.size() || !model.base
                   ? bound
                   : bound_of(config, identity, *model.base, timing, depth + 1);
      const Epoch reference = motion_reference(motion, identity);
      const double elapsed_s =
          std::max(std::abs(seconds(identity.epoch, reference, timing.first_query_s)),
                   std::abs(seconds(identity.epoch, reference, timing.last_query_s)));
      const auto amplitude_sum = [&](std::size_t first, bool rate) {
        double sum = 0;
        for (std::size_t component = first; component < first + 3; ++component)
          for (const Sinusoid& term : motion.terms[component])
            sum += std::abs(term.amplitude) * (rate ? 2 * std::numbers::pi / term.period_s : 1);
        return sum;
      };
      switch (model.kind) {
        case MotionKind::linear:
          bound.speed = norm(model.velocity_m_s);
          bound.position = norm(model.position_m) + bound.speed * elapsed_s;
          break;
        case MotionKind::track: {
          const double k = model.track == TrackKind::serpentine
                               ? 2 * std::numbers::pi / model.wavelength_m
                               : 0.0;
          bound.speed = model.track == TrackKind::stationary
                            ? 0.0
                            : model.speed_m_s * std::hypot(1.0, model.lateral_amplitude_m * k);
          if (model.track == TrackKind::constant_turn_rate)
            bound.rate = std::abs(model.turn_rate_rad_s);
          if (model.track == TrackKind::serpentine)
            bound.rate = std::abs(model.lateral_amplitude_m) * k * k * model.speed_m_s;
          bound.position = norm(model.position_m) + bound.speed * elapsed_s;
          break;
        }
        case MotionKind::oscillation: {
          if (depth > config.motions.size() || !model.base) return bound;
          const Bound base = bound_of(config, identity, *model.base, timing, depth + 1);
          const double offset = amplitude_sum(0, false);
          bound.position = base.position + offset;
          bound.speed = base.speed + base.rate * offset + amplitude_sum(0, true);
          bound.rate = base.rate + amplitude_sum(3, true);
          break;
        }
        case MotionKind::sampled:
        case MotionKind::seakeeping:
          break;
      }
      return bound;
    }

    // Whether model `index` lies on the base chain (oscillations' and seakeeping models' bases)
    // of the motion `start` (start included).
    bool on_chain(const ConfigData& config, std::optional<std::size_t> start, std::size_t index) {
      for (std::size_t step = 0; start && step <= config.motions.size(); ++step) {
        if (*start == index) return true;
        const MotionModel& model = config.motions[*start].value;
        if (model.kind != MotionKind::oscillation && model.kind != MotionKind::seakeeping)
          return false;
        start = model.base;
      }
      return false;
    }
  }  // namespace

  void motion_pose(const ConfigData& config,
                   const DwellIdentity& identity,
                   std::size_t index,
                   double offset_s,
                   Vec3& position,
                   Quat& attitude) {
    const RigidPose pose = pose_of(config, identity, index, offset_s);
    position = pose.position;
    attitude = pose.attitude;
    if (!rigid::normalize(attitude)) attitude = {NAN, NAN, NAN, NAN};
  }

  bool plain_scene(const ConfigData& config) noexcept { return !config.targets.plain.empty(); }

  Epoch motion_reference(const MotionData& motion, const DwellIdentity& identity) noexcept {
    if (motion.value.reference) return *motion.value.reference;
    return identity.motion_origin.value_or(identity.epoch);
  }

  bool motion_queried(const ConfigData& config, std::size_t index) {
    if (plain_scene(config)) return true;
    // The meshes a model poses (a wake vessel is one of them) query it in every dwell.
    const bool posed =
        std::any_of(config.meshes.begin(), config.meshes.end(), [&](const MeshData& m) {
          return m.value.kinematics && on_chain(config, m.value.kinematics, index);
        });
    return posed || on_chain(config, config.platform.motion, index) ||
           (config.receiver_platform && on_chain(config, config.receiver_platform->motion, index));
  }

  Status check_motion_poses(const ConfigData& config,
                            const DwellIdentity& identity,
                            const DwellTiming& timing,
                            config::Error& error) noexcept {
    try {
      const double instants[] = {timing.first_query_s, timing.last_query_s};
      const auto refuse = [&](const std::string& path, const char* message) {
        std::snprintf(error.path, sizeof(error.path), "%s", path.c_str());
        std::snprintf(error.message, sizeof(error.message), "%s", message);
        return invalid("a pose leaves the Simulator's bounds in this dwell");
      };
      for (std::size_t i = 0; i < config.motions.size(); ++i) {
        if (!motion_queried(config, i)) continue;
        // The typed bounds (internal.hpp) over the whole dwell; a sampled model's knots were
        // bounded when they were set.
        const Bound bound = bound_of(config, identity, i, timing);
        const std::string path = "motions[" + std::to_string(i) + "]";
        if (!(bound.position <= kPositionBound))
          return refuse(path,
                        "the motion model's position can exceed half the largest "
                        "single-precision value in this dwell");
        if (config.motions[i].value.kind == MotionKind::oscillation &&
            !(bound.speed <= kSpeedBound))
          return refuse(path,
                        "the oscillation's speed bound (base speed, rotation of its offsets and "
                        "its terms' rates) exceeds the speed of light");
        for (const double offset_s : instants) {
          if (finite(pose_of(config, identity, i, offset_s))) continue;
          const std::string path = "motions[" + std::to_string(i) + "]";
          std::snprintf(error.path, sizeof(error.path), "%s", path.c_str());
          std::snprintf(error.message,
                        sizeof(error.message),
                        "the motion model's pose is not finite at the dwell's %s queried instant",
                        offset_s == timing.first_query_s ? "first" : "last");
          return invalid("a motion model leaves the finite range in this dwell");
        }
      }
      // A plain target at x = x0 + u (t - anchor) in its frame, on its body's pose.
      const Epoch anchor = identity.motion_origin.value_or(identity.epoch);
      for (std::size_t i = 0; i < config.targets.plain.size(); ++i) {
        const PlainTarget& target = config.targets.plain[i];
        for (const double offset_s : instants) {
          const double elapsed_s = seconds(identity.epoch, anchor, offset_s);
          rigid::Vec3 x{};
          for (std::size_t j = 0; j < 3; ++j)
            x[j] = target.position_m[j] + elapsed_s * target.velocity_m_s[j];
          bool finite_position = true;
          rigid::Vec3 lever{}, spin{}, carried{};
          RigidPose body_pose{};
          if (target.body) {
            body_pose = pose_of(config, identity, *target.body, offset_s);
            rigid::Quat turn = body_pose.attitude;
            lever = rigid::normalize(turn) ? rigid::rotate(turn, x) : rigid::Vec3{NAN, NAN, NAN};
            spin = rigid::cross(body_pose.angular_velocity, lever);
            carried = rigid::rotate(turn, target.velocity_m_s);
            for (std::size_t j = 0; j < 3; ++j)
              finite_position = finite_position &&
                                std::isfinite(body_pose.position[j] + lever[j]) &&
                                std::isfinite(body_pose.velocity[j] + spin[j] + carried[j]);
          } else {
            for (const double value : x) finite_position = finite_position && std::isfinite(value);
          }
          const std::string bound_path = "targets.plain[" + std::to_string(i) + "]";
          // The typed bounds, each a bound on every component. Without a body: the position's
          // components (its velocity's were checked when the target was set). On a body: the
          // composed bounds (body position plus lever; body speed plus rate times lever plus
          // its own speed), which bound every component of the position and velocity; a bound
          // that is not finite is refused as well.
          if (finite_position && !target.body &&
              !(std::max({std::abs(x[0]), std::abs(x[1]), std::abs(x[2])}) <= kPositionBound))
            return refuse(bound_path,
                          "a component of the target's position can exceed half the largest "
                          "single-precision value in this dwell");
          if (finite_position && target.body) {
            const double lever_bound = std::hypot(x[0], x[1], x[2]);
            const Bound body = bound_of(config, identity, *target.body, timing);
            const double position_bound = lever_bound + body.position;
            const double speed_bound =
                norm(target.velocity_m_s) + body.speed + body.rate * lever_bound;
            if (!(position_bound <= kPositionBound))
              return refuse(bound_path,
                            "the target's position on its body (body position plus its offset) "
                            "can exceed half the largest single-precision value in this dwell");
            if (!(speed_bound <= kSpeedBound))
              return refuse(bound_path,
                            "the target's velocity on its body (body speed, rotation of the "
                            "target's offset, its own velocity) can exceed the speed of light");
          }
          if (finite_position) continue;
          const std::string path = "targets.plain[" + std::to_string(i) + "]";
          std::snprintf(error.path, sizeof(error.path), "%s", path.c_str());
          std::snprintf(error.message,
                        sizeof(error.message),
                        "the target's position is not finite at the dwell's %s queried instant",
                        offset_s == timing.first_query_s ? "first" : "last");
          return invalid("a plain target leaves the finite range in this dwell");
        }
      }
      return success();
    } catch (const std::bad_alloc&) {
      std::snprintf(error.path, sizeof(error.path), "%s", "");
      std::snprintf(error.message, sizeof(error.message), "%s", "out of memory");
      return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
    }
  }
}  // namespace curf::simulator_detail
