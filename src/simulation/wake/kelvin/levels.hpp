// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Host planning of a vessel's Kelvin grids: the track sampled on a fixed lattice, and
 * the band levels. The band [0, k_cap) is split into half-octave-blended octaves where that
 * is cheaper: waves of wavenumber above k travel at most at the group velocity
 * 1/2 sqrt(g / k), so a high band needs only the history whose waves can reach the queried
 * region, and a periodic box that holds the region, those sources and their spread. The
 * lowest band keeps the whole history on a coarse grid.
 */
#pragma once

#include <cstdint>
#include <curf/simulation/interfaces.hpp>
#include <vector>

#include "kelvin/spectral.hpp"

namespace curf::wake::kelvin {

  // An axis-aligned box, m.
  struct Box {
    double min_m[2] = {0.0, 0.0};
    double max_m[2] = {0.0, 0.0};
  };

  double distance_to_box(const Box& box, double x_m, double y_m);

  // The track's pose at times first_s + j spacing_s, j in [0, count), after the time origin
  // (time_origin_s after epoch), with the speed through water against current_mps. The
  // heading is unwrapped and its rate taken by central differences. invalid_argument when
  // the track gives no finite pose at one of them.
  Status sample_track(const IKinematics& track,
                      Epoch epoch,
                      double time_origin_s,
                      double first_s,
                      double spacing_s,
                      std::int64_t count,
                      const double (&current_mps)[2],
                      std::vector<PoseNode>& out) noexcept;

  // What the planner needs of one vessel and one configuration.
  struct PlanInputs {
    double k_cap_rad_m = 0.0;
    double step_s = 0.0;            // the rule's history step at the cap (refined)
    double unrefined_step_s = 0.0;  // the same before kelvin_refinement t
    double reference_speed_mps = 0.0;
    double max_speed_mps = 0.0;
    WakeClock clock{};
    double accumulate_until_s = 0.0;  // steps ending before this are accumulated once
    Box region{};                     // water frame, every run time
    double body_x_min_m = 0.0;        // the source's body x range, closures included
    double body_x_max_m = 0.0;
    // The track on the lattice clock.emission_start_s + j step_s / 2, from j = 0.
    const std::vector<PoseNode>* lattice = nullptr;
  };

  // One band level on the host: its window, box, grids and history.
  struct LevelPlan {
    double support_low = 0.0;
    double support_high = 0.0;
    double lower_split = 0.0;
    double upper_split = 0.0;
    double origin_m[2] = {0.0, 0.0};
    double period_m[2] = {0.0, 0.0};
    std::int32_t modes[2] = {0, 0};
    std::int32_t fine[2] = {0, 0};
    double step_s = 0.0;
    std::int32_t lattice_stride = 1;  // lattice nodes per half step of this level
    std::int32_t first_step = 0;      // level steps from t_s; records start here
    std::int32_t step_count = 0;
    std::int32_t accumulated_steps = 0;
  };

  std::vector<LevelPlan> plan_levels(const PlanInputs& inputs);

  // The history steps of a level from the lattice, positions relative to its box.
  std::vector<HistoryStep> level_steps(const PlanInputs& inputs, const LevelPlan& plan);

  // The smallest FFT-friendly size (2^a 3^b 5^c 7^d) not below `size`.
  std::int32_t fft_size(std::int64_t size);

}  // namespace curf::wake::kelvin
