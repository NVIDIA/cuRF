// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Positional aggregate initialization of the re-arm types, compiled with
 * -Werror=missing-field-initializers: an initializer that omits an optional member
 * (DwellTargets::trajectory, DwellUpdate::motions and DwellUpdate::params, the velocities of
 * TrajectoryKnots and the velocities and attitudes of MotionKnots) must compile without a
 * warning. Members without a default member initializer (the scene, model and waveform names,
 * the target, chip and knot spans that every caller gives) are named in full here. The program
 * checks that the omitted members are empty.
 */
#include <cstdio>
#include <curf/simulator/runtime/session.hpp>

int main() {
  using namespace curf;
  const PointTarget point{};
  const double times[] = {0.0, 1.0};
  const double positions[] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
  const c128 chip{1.0, 0.0};

  // Re-arm entries that omit the optional trajectory and motion members.
  const DwellTargets targets{{"scene", 5}, Epoch{1}, {&point, 1}};
  const DwellChips chips{{"waveform", 8}, {&chip, 1}};
  const DwellUpdate update{Epoch{2}, {&targets, 1}, {&chips, 1}};
  // Knots with only the required fields.
  const TrajectoryKnots trajectory{Epoch{3}, times, positions};
  const MotionKnots knots{Epoch{4}, times, positions};
  const DwellMotion motion{{"platform", 8}, knots};
  // An update with motions that omits the parameter entries.
  const DwellUpdate moved{Epoch{5}, {}, {}, {&motion, 1}};

  const bool empty = !targets.trajectory && update.motions.empty() && update.params.empty() &&
                     moved.params.empty() && moved.motions.size() == 1 &&
                     trajectory.velocities_m_s.empty() && knots.velocities_m_s.empty() &&
                     knots.attitudes.empty() && motion.knots.positions_m.size() == 6;
  std::puts(empty ? "session.aggregates: PASS" : "session.aggregates: FAIL");
  return empty ? 0 : 1;
}
