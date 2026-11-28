// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The device data of the film, bubble and foam fields and their kernels' launchers.
 *
 * Each vessel's history is a table of its stern track in the water frame at a fixed step, with
 * the water-relative arc length the hull's reference point has traveled and the parameters of
 * the elements emitted in each step. The field at time t sums path sections between fixed ages
 * (sections at most sigma / 2 long). Consecutive sections form a group; at each evaluation
 * time a group's field is built on its own wake-frame grid (method G: along the group's chord
 * by across it, read by Catmull-Rom interpolation). Sections whose 5 sigma reaches the stern
 * path's radius of curvature are summed per point instead (method P). Times are seconds after
 * the run span's epoch; positions are meters in the scene frame or, minus u_c t, the water frame.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/core/types.hpp>
#include <curf/simulation/interfaces.hpp>

namespace curf::wake::film {

  // The most sections in one group: they share the build block's shared memory.
  inline constexpr int kGroupSections = 64;
  // Table intervals per foam search chunk.
  inline constexpr int kFoamChunkIntervals = 32;

  // The parameters of the elements emitted in one table interval, at its emission speed.
  struct IntervalParameters {
    double diffusivity_m2_s = 0.0;
    double entrainment_m_s = 0.0;
    double film_source_mol_m = 0.0;    // M_f0
    double film_exchange_mol_m = 0.0;  // Y_s M_b0
    double foam_lifetime_s = 0.0;
  };

  // The water-frame box of a chunk's stern path, padded for the curve between nodes.
  struct FoamChunk {
    double min_m[2] = {0.0, 0.0};
    double max_m[2] = {0.0, 0.0};
  };

  // A group of consecutive sections and its grid, fixed for the run. The grid has nodes_along
  // by nodes_across nodes spacing_m apart, centered on the chord's midpoint; it covers every
  // section endpoint within half_length_m along and half_width_m across the chord, plus the
  // sections' reach.
  struct GroupLayout {
    std::int32_t vessel = 0;
    std::int32_t first_section = 0;  // into the section states
    std::int32_t first_age = 0;      // into the ages: the group's youngest boundary
    std::int32_t section_count = 0;
    std::int32_t nodes_along = 0;
    std::int32_t nodes_across = 0;
    std::int64_t node_offset = 0;  // into the node values
    float spacing_m = 0.0F;
    float half_length_m = 0.0F;
    float half_width_m = 0.0F;
  };

  // One vessel's track table: node j is at first_time_s + j step_s.
  struct TrackView {
    const double* stern_m = nullptr;          // [n, 2] water frame
    const double* stern_rate_mps = nullptr;   // [n, 2]
    const double* origin_m = nullptr;         // [n, 2] scene frame, the hull's reference point
    const double* origin_rate_mps = nullptr;  // [n, 2]
    const double* heading_rad = nullptr;      // [n], unwrapped
    const double* heading_rate_rad_s = nullptr;
    const double* arc_m = nullptr;     // [n], water-relative arc length of the reference point
    const double* radius_m = nullptr;  // [n], the stern path's radius of curvature, or +inf
    const IntervalParameters* intervals = nullptr;  // [n - 1]
    double first_time_s = 0.0;
    double step_s = 0.0;
    std::int32_t node_count = 0;
  };

  struct VesselView {
    TrackView track;
    double sigma0_m = 0.0;
    double film_lifetime_s = 0.0;
    double bubble_lifetime_s = 0.0;
    double bubble_source_m = 0.0;  // M_b0, 0 when absent
    double foam_coverage = 0.0;
    double foam_width_m = 0.0;
    double film_horizon_s = 0.0;    // H_D: the film keeps the elements of age <= it
    double bubble_horizon_s = 0.0;  // the bubbles' own history
    double foam_window_s = 0.0;     // the foam's search age; foam beyond it is below the floor
    double foam_reach_m = 0.0;      // beyond it from the stern path the foam is below the floor
    std::int32_t group_begin = 0;
    std::int32_t group_count = 0;
    const FoamChunk* foam_chunks = nullptr;
    std::int32_t foam_chunk_count = 0;
    // The window this vessel's wake answers in: the run span widened by the margin its own
    // track covers (film_field.cpp). Outside it the vessel adds no wake.
    double window_first_s = 0.0;
    double window_last_s = 0.0;
  };

  // A group at the latest build time: its chord frame, whether its grid holds its method-G
  // sections, and how many of its sections are summed per point.
  struct TileState {
    double origin_m[2] = {0.0, 0.0};  // water frame
    float axis[2] = {1.0F, 0.0F};
    std::int32_t valid = 0;
    std::int32_t fallback_count = 0;
  };

  // A section at the latest build time, in its group's chord frame.
  struct SectionState {
    float start_m[2] = {0.0F, 0.0F};
    float direction[2] = {1.0F, 0.0F};
    float length_m = 0.0F;
    float sigma_m = 1.0F;
    float film_mol = 0.0F;   // film content, mol
    float bubble_m2 = 0.0F;  // bubble content: void fraction times area, m^2
    std::int32_t fallback = 0;
  };

  struct FieldView {
    const VesselView* vessels = nullptr;
    std::int32_t vessel_count = 0;
    const GroupLayout* groups = nullptr;
    std::int32_t group_count = 0;
    const double* ages_s = nullptr;
    TileState* tiles = nullptr;
    SectionState* sections = nullptr;
    float* nodes = nullptr;  // film and bubbles per node
    double current_mps[2] = {0.0, 0.0};
    // The window the fields answer in, NaN outside it: the union of the vessels' windows.
    double run_first_s = 0.0;
    double run_last_s = 0.0;
    bool frozen = false;
    double frozen_time_s = 0.0;
    bool grids = false;  // film or bubbles on
    bool foam = false;
  };

  // The output columns of the three fields in a row of `stride` floats; -1 is not written.
  struct OutputColumns {
    std::int32_t film = -1;
    std::int32_t bubbles = -1;
    std::int32_t foam = -1;
    std::int32_t stride = 0;
  };

  // One sample() call's device inputs; times are seconds after the call epoch, which is
  // time_offset_s after the run span's epoch.
  struct SampleInput {
    const float* points_m = nullptr;            // [N, 3], relative to the anchor
    const double* anchor_m = nullptr;           // [3]
    const double* times_s = nullptr;            // [M]
    const std::uint32_t* time_index = nullptr;  // [N]
    std::int64_t point_count = 0;
    std::int32_t time_count = 0;
    double time_offset_s = 0.0;
  };

  // Builds every group at one time: times_s[time] + time_offset_s when times_s is set, else
  // time_s. A time outside the view's window leaves the groups unused.
  Status launch_build(const FieldView& view,
                      const double* times_s,
                      std::int32_t time,
                      double time_offset_s,
                      double time_s,
                      cudaStream_t stream);

  // Writes the rows whose time index is `time` (after a build at that time, or the frozen
  // build): NaN outside the view's window, else the fields. Contract-NaN rows are left as they are.
  Status launch_sample(const FieldView& view,
                       const SampleInput& input,
                       std::int32_t time,
                       const OutputColumns& columns,
                       float* out,
                       cudaStream_t stream);

  // Writes one field (0 film modulus, 1 bubble fraction, 2 foam coverage) on a scene grid at
  // time_s into out [ny, nx].
  Status launch_grid(const FieldView& view,
                     const GridSpec& grid,
                     double time_s,
                     std::int32_t field,
                     float* out,
                     cudaStream_t stream);

}  // namespace curf::wake::film
