// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief One vessel's history for the film, bubble and foam fields, set up on the host at
 * reservation: the track table (the kinematics are host interfaces), the parameters of each
 * table interval at its emission speed, the fixed section ages and groups, and the foam
 * search chunks (film_device.hpp describes how the GPU uses them).
 */
#pragma once

#include <cstdint>
#include <curf/simulation/interfaces.hpp>
#include <vector>

#include "film/film_device.hpp"
#include "film/film_physics.hpp"

namespace curf::wake::film {

  // The table step: a power of two in seconds, so that round times are nodes.
  inline constexpr double kTrackStep_s = 0.125;

  // The base track sampled at kTrackStep_s, in host memory (film_device.hpp TrackView).
  struct TrackTable {
    double first_time_s = 0.0;
    std::vector<double> stern_m;
    std::vector<double> stern_rate_mps;
    std::vector<double> origin_m;
    std::vector<double> origin_rate_mps;
    std::vector<double> heading_rad;
    std::vector<double> heading_rate_rad_s;
    std::vector<double> arc_m;
    std::vector<double> radius_m;

    std::size_t node_count() const { return arc_m.size(); }
    double time_s(std::size_t node) const;
    // The interval holding t (clamped to the table) and t's fraction of it.
    std::size_t interval_of(double time_s, double& fraction) const;
    // The water-relative arc length of the reference point at t, linear in each interval.
    double arc_at(double time_s) const;
  };

  // Samples the track over at least [first_s, last_s] (seconds after epoch): the hull's
  // reference point, its heading and the stern point x_stern on the body x axis, with the
  // water frame moving at current_mps. invalid_argument, with an error-level log line naming
  // the mesh id, when the track gives no finite pose there.
  Status tabulate_track(const IKinematics& track,
                        std::int64_t mesh_id,
                        Epoch epoch,
                        double first_s,
                        double last_s,
                        double stern_x_m,
                        const double (&current_mps)[2],
                        TrackTable& table) noexcept;

  // Track nodes probed at most this many at a time.
  inline constexpr std::int64_t kProbeBatch = 256;

  // How many of the `count` table nodes first_node, first_node + direction, ... (node n at
  // n kTrackStep_s seconds after epoch) the track gives a finite pose at before the first it
  // does not, in `covered`: pose() calls of kProbeBatch nodes at most, stopping at the batch
  // with the first gap, and one call per node in a batch the model refuses with
  // invalid_argument (a time it does not cover). Any other refusal of pose() is returned as it
  // is, and out_of_memory when the probe's buffers cannot be allocated. Writes no log line.
  Status covered_nodes(const IKinematics& track,
                       Epoch epoch,
                       std::int64_t first_node,
                       int direction,
                       std::int64_t count,
                       std::int64_t& covered) noexcept;

  // The water-relative speed of the reference point averaged over [first_s, last_s] (its
  // speed at first_s when the span is a single time), from a table that covers the span.
  double mean_speed_mps(const TrackTable& table, double first_s, double last_s);

  // The parameters of each table interval's elements at its emission speed (arc / step).
  std::vector<IntervalParameters> interval_parameters(const VesselRules& rules,
                                                      const TrackTable& table);

  // The sections and groups of one vessel; indices are the vessel's own.
  struct SectionLayout {
    std::vector<double> ages_s;  // section boundaries, 0 to the horizon
    std::vector<GroupLayout> groups;
    std::int64_t node_count = 0;
  };

  // The most sections, and grid nodes, one vessel's history may hold: 2^22 sections (about
  // 150 MB of section state) and 2^27 nodes (1 GB of node values). Histories that need more
  // (a very small initial_width_m over a long max_age_s) are refused.
  inline constexpr std::int64_t kMaxSections = std::int64_t{1} << 22;
  inline constexpr std::int64_t kMaxNodes = std::int64_t{1} << 27;

  // Ages [0, horizon_s] cut into sections at most sigma / 2 long at the largest stern speed,
  // with a boundary at split_s when it lies inside (the end of a shorter field's history),
  // grouped for the wake-frame grids of every time in [first_s, last_s]. invalid_argument when
  // the history needs more than kMaxSections sections or kMaxNodes grid nodes.
  Status lay_out_sections(const TrackTable& table,
                          const std::vector<IntervalParameters>& intervals,
                          double sigma0_m,
                          double horizon_s,
                          double split_s,
                          double first_s,
                          double last_s,
                          SectionLayout& layout) noexcept;

  // The share of the emission times in [time_s - horizon_s, time_s] whose sections are summed
  // per point at time_s because 5 sigma reaches the stern path's radius of curvature.
  double fallback_share(const TrackTable& table,
                        const std::vector<IntervalParameters>& intervals,
                        const SectionLayout& layout,
                        double sigma0_m,
                        double time_s,
                        double horizon_s);

  // The share of the emission times in [time_s - horizon_s, time_s] whose group's path leaves
  // its grid's bounds at time_s, so that its sections are summed per point too.
  double grid_fallback_share(const TrackTable& table,
                             const SectionLayout& layout,
                             double time_s,
                             double horizon_s);

  // The foam search chunks of the table.
  std::vector<FoamChunk> foam_chunks(const TrackTable& table);

}  // namespace curf::wake::film
