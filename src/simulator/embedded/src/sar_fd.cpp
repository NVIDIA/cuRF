// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SAR in the frequency domain: the platform's pose at each pulse, the per-pulse SRP
 * Doppler the stepped-frequency timeline declares, the delay support, and the host run of the
 * pipeline's certification of both before a dwell.
 *
 * The pipeline certifies each pulse's declared Doppler (sar_afdop) against the transmit and
 * receive rows the platform model produced, and each target's differential delay against the
 * declared support, with the outward-rounded interval arithmetic of
 * include/curf/simulation/sar/fd_sar_support.hpp; a value it does not certify fails the
 * dwell at run time. The scenario computes sar_afdop from its linear platform keys at the
 * generated pulse times. For a platform on knots (or explicit pulse times, or a linear model
 * whose motion reference is not the dwell's epoch) the Simulator computes the poses with the
 * platform model's own functions (radio/knot_rules.hpp, radio/knot_hermite.hpp and the linear
 * law) and the value with the scenario's own formula (scenario_detail::srp_doppler_value), so
 * the value is certified by construction. The same poses and the same header run the
 * certification on the host before the dwell, so a geometry the pipeline would refuse is a
 * refusal instead of a failed dwell.
 */
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <curf/simulation/sar/fd_sar_support.hpp>
#include <new>
#include <string>
#include <vector>

#include "internal.hpp"
#include "radio/knot_hermite.hpp"
#include "radio/knot_rules.hpp"
#include "radio/rigid_motion.hpp"
#include "spec.hpp"

namespace curf::simulator_detail {
  namespace {
    namespace rigid = scene::detail::rigid;

    // Seconds from `origin` to `epoch` plus `offset`, as the models compute them (the epoch
    // difference in long double, then the offset).
    double seconds(Epoch epoch, Epoch origin, double offset) noexcept {
      return static_cast<double>(
          (static_cast<long double>(epoch.gps_ns) - static_cast<long double>(origin.gps_ns)) *
              1e-9L +
          offset);
    }

    // The knots' velocities as the sampled motion and the point scene hold them: given, or
    // derived from the positions (zero for one knot). False when a derived one is not finite.
    bool knot_velocities(const std::vector<double>& times,
                         const std::vector<Vec3>& positions,
                         const std::vector<Vec3>& given,
                         std::vector<Vec3>& out) {
      if (!given.empty()) {
        out = given;
        return true;
      }
      return derive_velocities(times, positions, out);
    }

    // The position and velocity on knots (at `times` after `knot_epoch`) at `offset_s` after
    // `query_epoch`, as SampledMotion and
    // the point scene's trajectory rows evaluate them: the knot's row exactly at a knot,
    // otherwise the cubic Hermite at the located fraction. False outside the knots.
    bool on_knots(Epoch knot_epoch,
                  const std::vector<double>& times,
                  const std::vector<Vec3>& positions,
                  const std::vector<Vec3>& velocities,
                  Epoch query_epoch,
                  double offset_s,
                  Vec3& position,
                  Vec3& velocity) noexcept {
      scene::detail::KnotLocation at{};
      if (times.empty() || !is_ok(scene::detail::locate_knot(knot_epoch,
                                                             times.data(),
                                                             times.size(),
                                                             query_epoch,
                                                             offset_s,
                                                             at)))
        return false;
      if (at.exact) {
        position = positions[at.left];
        velocity = velocities[at.left];
        return true;
      }
      scene::detail::hermite_knot(positions[at.left].data(),
                                  velocities[at.left].data(),
                                  positions[at.left + 1].data(),
                                  velocities[at.left + 1].data(),
                                  at.fraction,
                                  at.interval_s,
                                  position.data(),
                                  velocity.data());
      return true;
    }

    // One fd_sar row of a monostatic phase center: transmitter and receiver at the same pose.
    fd_sar::Row row_of(const FdPose& pose, const Vec3& srp) noexcept {
      return {pose.position_m, pose.position_m, srp, pose.velocity_m_s, pose.velocity_m_s};
    }

    void describe(config::Error& error, const std::string& path, const std::string& message) {
      std::snprintf(error.path, sizeof(error.path), "%s", path.c_str());
      std::snprintf(error.message, sizeof(error.message), "%s", message.c_str());
    }
  }  // namespace

  std::vector<double> fd_pulse_times(const ConfigData& config) {
    if (!config.timing.pulse_times_s.empty()) return config.timing.pulse_times_s;
    // The timeline's fixed_times: start_time_s (0.0) + i * (1 / prf_hz).
    const double pri_s = 1 / config.timing.value.prf_hz;
    std::vector<double> times(
        static_cast<std::size_t>(std::max<std::int64_t>(config.timing.value.pulses, 0)));
    for (std::size_t i = 0; i < times.size(); ++i) times[i] = 0.0 + static_cast<double>(i) * pri_s;
    return times;
  }

  Status fd_platform_poses(const ConfigData& config,
                           const DwellIdentity& identity,
                           std::vector<FdPose>& out,
                           std::size_t& pulse) {
    const std::vector<double> times = fd_pulse_times(config);
    const PlatformData& platform = config.platform;
    const TrajectoryData& path = platform.trajectory;
    std::vector<FdPose> poses(times.size());
    if (!path.times_s.empty()) {
      std::vector<Vec3> velocities;
      if (!knot_velocities(path.times_s, path.position_m, path.velocity_m_s, velocities))
        return invalid("a derived platform velocity is not finite");
      for (std::size_t p = 0; p < times.size(); ++p)
        if (!on_knots(path.reference,
                      path.times_s,
                      path.position_m,
                      velocities,
                      identity.epoch,
                      times[p],
                      poses[p].position_m,
                      poses[p].velocity_m_s)) {
          pulse = p;
          return invalid("a pulse lies outside the platform's knots");
        }
    } else if (platform.motion) {
      const MotionData& motion = config.motions[*platform.motion];
      if (motion.value.kind != MotionKind::linear)
        return unsupported("the frequency domain takes a platform on knots or a linear model");
      // The linear law: position + velocity x (seconds from its reference).
      const Epoch reference = motion_reference(motion, identity);
      for (std::size_t p = 0; p < times.size(); ++p) {
        const double elapsed_s = seconds(identity.epoch, reference, times[p]);
        for (std::size_t j = 0; j < 3; ++j) {
          poses[p].position_m[j] =
              motion.value.position_m[j] + motion.value.velocity_m_s[j] * elapsed_s;
          poses[p].velocity_m_s[j] = motion.value.velocity_m_s[j];
        }
      }
    }
    out = std::move(poses);
    return success();
  }

  bool fd_doppler_written(const ConfigData& config, const DwellIdentity& identity) noexcept {
    if (!config.platform.trajectory.times_s.empty() || !config.timing.pulse_times_s.empty())
      return true;
    if (!config.platform.motion) return false;
    const MotionData& motion = config.motions[*config.platform.motion];
    return motion.value.kind == MotionKind::linear &&
           motion_reference(motion, identity).gps_ns != identity.epoch.gps_ns;
  }

  std::vector<double> fd_doppler(const ConfigData& config, const DwellIdentity& identity) {
    std::vector<FdPose> poses;
    std::size_t outside = 0;
    std::vector<double> values(fd_pulse_times(config).size(), 0.0);
    if (!is_ok(fd_platform_poses(config, identity, poses, outside))) return values;
    for (std::size_t p = 0; p < poses.size(); ++p) {
      double value = 0;
      if (scenario_detail::srp_doppler_value(poses[p].position_m,
                                             poses[p].velocity_m_s,
                                             config.sar.scene_reference_m,
                                             value))
        values[p] = value;
    }
    return values;
  }

  std::array<double, 2> fd_delay_support(const ConfigData& config) noexcept {
    if (config.targets.targets.empty() && config.targets.plain.empty() && points_bound(config))
      return {0.0, 0.0};
    return config.sar.delay_support_s;
  }

  Status check_fd_geometry(const ConfigData& config,
                           const DwellIdentity& identity,
                           config::Error& error) noexcept {
    try {
      if (!is_ok(fd_sar::environment())) {
        describe(error, "", "the host arithmetic is not strict IEEE binary64");
        return failure(StatusCode::internal, "the frequency-domain geometry cannot be certified");
      }
      const std::vector<double> times = fd_pulse_times(config);
      std::vector<FdPose> poses;
      std::size_t outside = 0;
      Status status = fd_platform_poses(config, identity, poses, outside);
      if (!is_ok(status)) {
        describe(error, "platforms[0]", status.message);
        return status;
      }
      const std::vector<double> doppler = fd_doppler(config, identity);
      const std::array<double, 2> support = fd_delay_support(config);
      const Vec3& srp = config.sar.scene_reference_m;

      // The targets as the point scene holds them: trajectory targets on the shared knots
      // (velocities given or derived), plain targets at x0 + elapsed u from the scene's anchor,
      // on their body's pose when they ride one. They are evaluated here at the dwell's epoch,
      // the point scene at each block's epoch with its times rebased to it, so for every kind of
      // target a position can differ from the pipeline's in the last bits.
      const TargetsData& targets = config.targets;
      std::vector<std::vector<Vec3>> velocities(targets.targets.size());
      for (std::size_t i = 0; i < targets.targets.size(); ++i)
        if (!knot_velocities(targets.times_s,
                             targets.targets[i].position_m,
                             targets.targets[i].velocity_m_s,
                             velocities[i]))
          velocities[i].assign(targets.targets[i].position_m.size(), Vec3{});
      const Epoch anchor = identity.motion_origin.value_or(identity.epoch);
      // The point scene's elapsed time: the epoch difference as a double, then the offset.
      const double base_s = static_cast<double>(identity.epoch.gps_ns - anchor.gps_ns) * 1e-9;

      for (std::size_t p = 0; p < times.size(); ++p) {
        const fd_sar::Row row = row_of(poses[p], srp);
        std::array<fd_sar::Interval, 2> norms{};
        if (!is_ok(fd_sar::srp_norms(row, norms))) {
          describe(error,
                   "sar.scene_reference_m",
                   "the platform's phase center at pulse " + std::to_string(p) +
                       " is on the scene reference point (or too close to certify its "
                       "distance)");
          return invalid("a pulse's phase center is on the scene reference point");
        }
        status = fd_sar::validate_row(row, doppler[p], support[0], support[1], 0, 0, 0);
        if (!is_ok(status)) {
          describe(error,
                   "",
                   "the declared SRP Doppler of pulse " + std::to_string(p) +
                       " is not certified: " + status.message);
          return failure(StatusCode::internal, "the declared SRP Doppler is not certified");
        }
        if (targets.targets.empty() && targets.plain.empty()) {
          // Without the point mechanism (a terrain scene) nothing certifies the support.
          if (!points_bound(config)) continue;
          status = fd_sar::validate_empty(support[0], support[1]);
          if (!is_ok(status)) {
            describe(error, "sar.delay_support_s", status.message);
            return invalid("a target-free dwell declares a nonzero support");
          }
          continue;
        }
        const auto validate = [&](const Vec3& position, const std::string& path) {
          const Status checked = fd_sar::validate_point(row,
                                                        fd_sar::singletons(position),
                                                        support[0],
                                                        support[1],
                                                        true);
          if (is_ok(checked)) return true;
          describe(error,
                   path,
                   std::string(std::strcmp(checked.message, fd_sar::kSupportMessage) == 0
                                   ? "the target's differential delay leaves "
                                     "sar.delay_support_s"
                                   : "the target's delay cannot be certified (it is on the "
                                     "platform's phase center)") +
                       " at pulse " + std::to_string(p));
          return false;
        };
        for (std::size_t i = 0; i < targets.targets.size(); ++i) {
          Vec3 position{}, velocity{};
          if (!on_knots(targets.reference,
                        targets.times_s,
                        targets.targets[i].position_m,
                        velocities[i],
                        identity.epoch,
                        times[p],
                        position,
                        velocity))
            continue;  // Coverage is check_coverage's.
          if (!validate(position, "targets.targets[" + std::to_string(i) + "]"))
            return invalid("a target's delay leaves the declared support");
        }
        const double elapsed_s = base_s + times[p];
        for (std::size_t i = 0; i < targets.plain.size(); ++i) {
          const PlainTarget& target = targets.plain[i];
          Vec3 position = target.position_m;
          for (std::size_t j = 0; j < 3; ++j) position[j] += elapsed_s * target.velocity_m_s[j];
          if (target.body) {
            Vec3 body{};
            Quat attitude{1, 0, 0, 0};
            motion_pose(config, identity, *target.body, times[p], body, attitude);
            const rigid::Vec3 lever = rigid::rotate(attitude, position);
            for (std::size_t j = 0; j < 3; ++j) position[j] = body[j] + lever[j];
          }
          if (!validate(position, "targets.plain[" + std::to_string(i) + "]"))
            return invalid("a target's delay leaves the declared support");
        }
      }
      return success();
    } catch (const std::bad_alloc&) {
      describe(error, "", "out of memory");
      return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
    }
  }
}  // namespace curf::simulator_detail
