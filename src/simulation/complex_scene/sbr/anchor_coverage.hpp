// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SBR discovery anchors chosen by coverage of look directions, on the GPU
 *        (docs/explanation/simulation/physics/complex-scene-scattering.md).
 */
#pragma once

#include <array>
#include <cstdint>
#include <curf/core/status.hpp>
#include <vector>

namespace curf::complex_scene {

  // 0.75 degree: the coverage radius three evenly spaced anchors give a 2.9 degree pass.
  inline constexpr double kDefaultAnchorCoverageRad = 0.013089969389957471;

  /**
   * Farthest-point anchors over the look directions unit(points_m[i] - center_m), formed
   * and compared on the GPU. Starts with the first and the last point, then repeatedly
   * adds the point whose angle atan2(|a x b|, a . b) to its nearest chosen anchor is
   * largest (ties: the lowest index). Stops when that largest angle is at most
   * coverage_rad, or, with max_count > 0, when max_count anchors are chosen (every point
   * when there are fewer), or when every remaining direction repeats a chosen one (so a
   * count may give fewer anchors than asked). picked holds the chosen indices in ascending order
   * and radius_rad the final largest angle from any point to its nearest anchor (0 when every point
   * is chosen). Waits for the work; invalid_argument for no points, a point at the center or a
   * nonpositive coverage without a count; CUDA errors are passed on.
   */
  Status cover_look_directions(const std::vector<std::array<double, 3>>& points_m,
                               const std::array<double, 3>& center_m,
                               std::int64_t max_count,
                               double coverage_rad,
                               std::vector<std::int64_t>& picked,
                               double& radius_rad) noexcept;

  // The same points seen in one frame: points_m[i] (the i-th look) and the center its
  // directions start from.
  struct LookFrame {
    std::vector<std::array<double, 3>> points_m;
    std::array<double, 3> center_m;
  };

  /**
   * cover_look_directions over several frames that see the same looks (every frame has
   * the same point count): the angle between two looks is the largest of their angles in
   * the frames, so a look is covered when it lies within coverage_rad of one anchor in
   * every frame. With one frame it is the single-frame selection, bit for bit.
   */
  Status cover_look_directions(const std::vector<LookFrame>& frames,
                               std::int64_t max_count,
                               double coverage_rad,
                               std::vector<std::int64_t>& picked,
                               double& radius_rad) noexcept;

}  // namespace curf::complex_scene
