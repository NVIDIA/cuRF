// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The film, bubble and foam kernels (film_device.hpp): the per-time group build, and
 * the per-point read of every vessel's groups (method G), fallback sections (method P) and
 * stern foam, combined over vessels.
 */
#include <math_constants.h>

#include <algorithm>
#include <curf/simulation/environment/sea_surface/film_equation_of_state.hpp>

#include "film/film_device.hpp"
#include "film/film_math.hpp"
#include "film/film_physics.hpp"

namespace curf::wake::film {
  namespace {

    constexpr int kBuildThreads = 128;
    constexpr int kSampleThreads = 128;
    constexpr std::int64_t kMaxBlocks = 65535;
    constexpr float kReachSigmas = 6.5F;
    constexpr float kInverseSqrtTwo = 0.707106781186547524F;
    constexpr float kInverseSqrtTwoPi = 0.398942280401432678F;
    // A section shorter than this many sigma is a point source at its middle.
    constexpr float kPointSectionSigmas = 1e-3F;
    constexpr int kRootBisections = 40;

    using Point = PlanePoint;

    __device__ int interval_of(const TrackView& track, double time, double& fraction) {
      return table_interval(track.first_time_s, track.step_s, track.node_count, time, fraction);
    }

    __device__ Point stern_at(const TrackView& track, double time) {
      double fraction = 0.0;
      const int interval = interval_of(track, time, fraction);
      return hermite_point(track.stern_m, track.stern_rate_mps, interval, fraction, track.step_s);
    }

    __device__ double arc_at(const TrackView& track, double time) {
      double fraction = 0.0;
      const int interval = interval_of(track, time, fraction);
      return track.arc_m[interval] + fraction * (track.arc_m[interval + 1] - track.arc_m[interval]);
    }

    __device__ bool emits(const TrackView& track, int interval) {
      return track.arc_m[interval + 1] > track.arc_m[interval];
    }

    // The field per unit content of a straight section with linear age at (x, y) in its frame:
    // a Gaussian of width sigma across, and its closed-form integral along the section.
    __device__ float section_weight(const SectionState& section, float x, float y) {
      const float dx = x - section.start_m[0];
      const float dy = y - section.start_m[1];
      const float along = dx * section.direction[0] + dy * section.direction[1];
      const float across = -dx * section.direction[1] + dy * section.direction[0];
      const float sigma = section.sigma_m;
      const float reach = kReachSigmas * sigma;
      const float length = section.length_m;
      if (fabsf(across) > reach || along < -reach || along > length + reach) return 0.0F;
      const float inverse_sigma = 1.0F / sigma;
      const float across_scaled = across * inverse_sigma;
      const float cross =
          expf(-0.5F * across_scaled * across_scaled) * kInverseSqrtTwoPi * inverse_sigma;
      if (length <= kPointSectionSigmas * sigma) {
        const float middle = (along - 0.5F * length) * inverse_sigma;
        return cross * expf(-0.5F * middle * middle) * kInverseSqrtTwoPi * inverse_sigma;
      }
      // 0.5 [erf(u0) - erf(u1)], u0 >= u1, through erfc on the side where both are large.
      const float u0 = along * kInverseSqrtTwo * inverse_sigma;
      const float u1 = (along - length) * kInverseSqrtTwo * inverse_sigma;
      float difference = 0.0F;
      if (u1 >= 0.0F)
        difference = erfcf(u1) - erfcf(u0);
      else if (u0 <= 0.0F)
        difference = erfcf(-u0) - erfcf(-u1);
      else
        difference = erff(u0) - erff(u1);
      return cross * 0.5F * difference / length;
    }

    __device__ void catmull_rom(float t, float (&weights)[4]) {
      const float t2 = t * t;
      const float t3 = t2 * t;
      weights[0] = 0.5F * (-t3 + 2.0F * t2 - t);
      weights[1] = 0.5F * (3.0F * t3 - 5.0F * t2 + 2.0F);
      weights[2] = 0.5F * (-3.0F * t3 + 4.0F * t2 + t);
      weights[3] = 0.5F * (t3 - t2);
    }

    // ---- The group build ----

    __device__ double build_time(const double* times_s,
                                 std::int32_t time,
                                 double time_offset_s,
                                 double time_s) {
      if (times_s == nullptr) return time_s;
      const double stamp = times_s[time];
      return stamp + time_offset_s;
    }

    // One block per group: the sections at `time` in the group's chord frame, the group's
    // validity (every endpoint inside the grid's bounds), then its grid of method-G sections.
    __global__ void build_kernel(FieldView view,
                                 const double* times_s,
                                 std::int32_t time,
                                 double time_offset_s,
                                 double time_s,
                                 bool require_span) {
      __shared__ SectionState sections[kGroupSections];
      __shared__ unsigned int along_bits;
      __shared__ unsigned int across_bits;
      __shared__ int fallbacks;

      const int index = static_cast<int>(blockIdx.x);
      const GroupLayout group = view.groups[index];
      const VesselView& vessel = view.vessels[group.vessel];
      const TrackView& track = vessel.track;
      const double now = build_time(times_s, time, time_offset_s, time_s);
      const bool usable =
          isfinite(now) &&
          (!require_span || (now >= vessel.window_first_s && now <= vessel.window_last_s));
      if (!usable) {
        if (threadIdx.x == 0) {
          view.tiles[index].valid = 0;
          view.tiles[index].fallback_count = 0;
        }
        return;
      }

      const double* ages = view.ages_s + group.first_age;
      const Point young_end = stern_at(track, now - ages[0]);
      const Point old_end = stern_at(track, now - ages[group.section_count]);
      const Point origin{0.5 * (young_end.x + old_end.x), 0.5 * (young_end.y + old_end.y)};
      const double chord_x = young_end.x - old_end.x;
      const double chord_y = young_end.y - old_end.y;
      const double chord = hypot(chord_x, chord_y);
      const float axis_x = chord > 0.0 ? static_cast<float>(chord_x / chord) : 1.0F;
      const float axis_y = chord > 0.0 ? static_cast<float>(chord_y / chord) : 0.0F;
      if (threadIdx.x == 0) {
        along_bits = 0u;
        across_bits = 0u;
        fallbacks = 0;
      }
      __syncthreads();

      for (int s = static_cast<int>(threadIdx.x); s < group.section_count; s += blockDim.x) {
        const double young_age = ages[s];
        const double old_age = ages[s + 1];
        const Point start = stern_at(track, now - old_age);
        const Point end = stern_at(track, now - young_age);
        const double emitted =
            fmax(arc_at(track, now - young_age) - arc_at(track, now - old_age), 0.0);
        const double age = 0.5 * (young_age + old_age);
        double fraction = 0.0;
        const int interval = interval_of(track, now - age, fraction);
        const IntervalParameters parameters = track.intervals[interval];
        const double sigma = element_width_m(vessel.sigma0_m,
                                             parameters.diffusivity_m2_s,
                                             parameters.entrainment_m_s,
                                             age);
        // Each field keeps exactly the elements of its own history; the layout has a section
        // boundary at the shorter one.
        const double film =
            old_age <= vessel.film_horizon_s
                ? parameters.film_source_mol_m * exp(-age / vessel.film_lifetime_s) +
                      parameters.film_exchange_mol_m *
                          exchange_shape(age, vessel.film_lifetime_s, vessel.bubble_lifetime_s)
                : 0.0;
        const double bubbles = old_age <= vessel.bubble_horizon_s
                                   ? vessel.bubble_source_m * exp(-age / vessel.bubble_lifetime_s)
                                   : 0.0;
        const double radius = fmin(track.radius_m[interval], track.radius_m[interval + 1]);

        const float start_x = static_cast<float>(start.x - origin.x);
        const float start_y = static_cast<float>(start.y - origin.y);
        const float end_x = static_cast<float>(end.x - origin.x);
        const float end_y = static_cast<float>(end.y - origin.y);
        SectionState state;
        state.start_m[0] = start_x * axis_x + start_y * axis_y;
        state.start_m[1] = -start_x * axis_y + start_y * axis_x;
        const float local_end_x = end_x * axis_x + end_y * axis_y;
        const float local_end_y = -end_x * axis_y + end_y * axis_x;
        const float run_x = local_end_x - state.start_m[0];
        const float run_y = local_end_y - state.start_m[1];
        const float length = hypotf(run_x, run_y);
        state.direction[0] = length > 0.0F ? run_x / length : 1.0F;
        state.direction[1] = length > 0.0F ? run_y / length : 0.0F;
        state.length_m = length;
        state.sigma_m = static_cast<float>(sigma);
        state.film_mol = static_cast<float>(film * emitted);
        state.bubble_m2 = static_cast<float>(bubbles * emitted);
        state.fallback = 5.0 * sigma >= radius ? 1 : 0;
        sections[s] = state;
        atomicMax(&along_bits, __float_as_uint(fmaxf(fabsf(state.start_m[0]), fabsf(local_end_x))));
        atomicMax(&across_bits,
                  __float_as_uint(fmaxf(fabsf(state.start_m[1]), fabsf(local_end_y))));
      }
      __syncthreads();

      // A group whose path left the grid's bounds is summed per point.
      const bool valid = __uint_as_float(along_bits) <= group.half_length_m &&
                         __uint_as_float(across_bits) <= group.half_width_m;
      for (int s = static_cast<int>(threadIdx.x); s < group.section_count; s += blockDim.x) {
        if (!valid) sections[s].fallback = 1;
        if (sections[s].fallback != 0) atomicAdd(&fallbacks, 1);
        view.sections[group.first_section + s] = sections[s];
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        TileState tile;
        tile.origin_m[0] = origin.x;
        tile.origin_m[1] = origin.y;
        tile.axis[0] = axis_x;
        tile.axis[1] = axis_y;
        tile.valid = valid ? 1 : 0;
        tile.fallback_count = fallbacks;
        view.tiles[index] = tile;
      }
      if (!valid) return;

      const std::int64_t node_count =
          static_cast<std::int64_t>(group.nodes_along) * group.nodes_across;
      const float center_along = 0.5F * static_cast<float>(group.nodes_along - 1);
      const float center_across = 0.5F * static_cast<float>(group.nodes_across - 1);
      float2* nodes = reinterpret_cast<float2*>(view.nodes) + group.node_offset;
      for (std::int64_t node = threadIdx.x; node < node_count; node += blockDim.x) {
        const int column = static_cast<int>(node % group.nodes_along);
        const int row = static_cast<int>(node / group.nodes_along);
        const float x = (static_cast<float>(column) - center_along) * group.spacing_m;
        const float y = (static_cast<float>(row) - center_across) * group.spacing_m;
        float film = 0.0F;
        float bubbles = 0.0F;
        for (int s = 0; s < group.section_count; ++s) {
          if (sections[s].fallback != 0) continue;
          const float weight = section_weight(sections[s], x, y);
          film += weight * sections[s].film_mol;
          bubbles += weight * sections[s].bubble_m2;
        }
        nodes[node] = make_float2(film, bubbles);
      }
    }

    // ---- The per-point read ----

    struct PointFields {
      double film_mol_m2 = 0.0;
      double bubble_fraction = 0.0;
      double foam_clear = 1.0;  // the product of (1 - f_i)
    };

    // One vessel's groups at a water-frame point.
    __device__ void add_groups(const FieldView& view,
                               const VesselView& vessel,
                               Point point,
                               PointFields& fields) {
      for (int index = vessel.group_begin; index < vessel.group_begin + vessel.group_count;
           ++index) {
        const TileState tile = view.tiles[index];
        if (tile.valid == 0 && tile.fallback_count == 0) continue;
        const GroupLayout group = view.groups[index];
        const float relative_x = static_cast<float>(point.x - tile.origin_m[0]);
        const float relative_y = static_cast<float>(point.y - tile.origin_m[1]);
        const float x = relative_x * tile.axis[0] + relative_y * tile.axis[1];
        const float y = -relative_x * tile.axis[1] + relative_y * tile.axis[0];
        const float column = x / group.spacing_m + 0.5F * static_cast<float>(group.nodes_along - 1);
        const float row = y / group.spacing_m + 0.5F * static_cast<float>(group.nodes_across - 1);
        // The grid's interior covers the reach of every section of a valid group.
        const bool inside = column >= 1.0F && row >= 1.0F &&
                            column < static_cast<float>(group.nodes_along - 2) &&
                            row < static_cast<float>(group.nodes_across - 2);
        if (!inside && tile.valid != 0) continue;

        if (inside && tile.valid != 0) {
          const int first_column = static_cast<int>(floorf(column));
          const int first_row = static_cast<int>(floorf(row));
          float along_weights[4];
          float across_weights[4];
          catmull_rom(column - static_cast<float>(first_column), along_weights);
          catmull_rom(row - static_cast<float>(first_row), across_weights);
          const float2* nodes = reinterpret_cast<const float2*>(view.nodes) + group.node_offset;
          float film = 0.0F;
          float bubbles = 0.0F;
#pragma unroll
          for (int row_tap = 0; row_tap < 4; ++row_tap) {
            const float2* line =
                nodes + static_cast<std::int64_t>(first_row - 1 + row_tap) * group.nodes_along +
                (first_column - 1);
            float line_film = 0.0F;
            float line_bubbles = 0.0F;
#pragma unroll
            for (int column_tap = 0; column_tap < 4; ++column_tap) {
              const float2 value = line[column_tap];
              line_film += along_weights[column_tap] * value.x;
              line_bubbles += along_weights[column_tap] * value.y;
            }
            film += across_weights[row_tap] * line_film;
            bubbles += across_weights[row_tap] * line_bubbles;
          }
          fields.film_mol_m2 += film;
          fields.bubble_fraction += bubbles;
        }

        if (tile.fallback_count > 0) {
          for (int s = 0; s < group.section_count; ++s) {
            const SectionState section = view.sections[group.first_section + s];
            if (section.fallback == 0) continue;
            const float weight = section_weight(section, x, y);
            fields.film_mol_m2 += weight * section.film_mol;
            fields.bubble_fraction += weight * section.bubble_m2;
          }
        }
      }
    }

    // d/dt of half the squared distance from the point to the stern path at `time` in
    // `interval`: negative while the path approaches the point.
    __device__ double approach_rate(const TrackView& track,
                                    int interval,
                                    double time,
                                    Point point) {
      const double fraction =
          (time - (track.first_time_s + interval * track.step_s)) / track.step_s;
      const Point position =
          hermite_point(track.stern_m, track.stern_rate_mps, interval, fraction, track.step_s);
      const Point rate =
          hermite_rate(track.stern_m, track.stern_rate_mps, interval, fraction, track.step_s);
      return (position.x - point.x) * rate.x + (position.y - point.y) * rate.y;
    }

    __device__ double foam_at(const VesselView& vessel,
                              int interval,
                              double emitted,
                              double now,
                              Point point) {
      const TrackView& track = vessel.track;
      const double fraction =
          (emitted - (track.first_time_s + interval * track.step_s)) / track.step_s;
      const Point position =
          hermite_point(track.stern_m, track.stern_rate_mps, interval, fraction, track.step_s);
      const double dx = position.x - point.x;
      const double dy = position.y - point.y;
      const double width = vessel.foam_width_m;
      return vessel.foam_coverage *
             exp(-(now - emitted) / track.intervals[interval].foam_lifetime_s) *
             exp(-(dx * dx + dy * dy) / (2.0 * width * width));
    }

    // The stern foam of one vessel at a water-frame point: the largest coverage over the local
    // minima, in emission time, of the distance to the emitting stern path in [now - window,
    // now] (the window's and the emitting stretches' ends included).
    __device__ double foam_value(const VesselView& vessel, Point point, double now) {
      const TrackView& track = vessel.track;
      if (!(vessel.foam_window_s > 0.0)) return 0.0;
      const double oldest = now - vessel.foam_window_s;
      double fraction = 0.0;
      const int first = interval_of(track, oldest, fraction);
      const double last_position = ceil((now - track.first_time_s) / track.step_s) - 1.0;
      const int last = static_cast<int>(
          fmin(fmax(last_position, 0.0), static_cast<double>(track.node_count - 2)));
      const double reach2 = vessel.foam_reach_m * vessel.foam_reach_m;
      double best = 0.0;
      for (int chunk = first / kFoamChunkIntervals; chunk <= last / kFoamChunkIntervals; ++chunk) {
        const FoamChunk box = vessel.foam_chunks[chunk];
        const double gap_x = fmax(fmax(box.min_m[0] - point.x, point.x - box.max_m[0]), 0.0);
        const double gap_y = fmax(fmax(box.min_m[1] - point.y, point.y - box.max_m[1]), 0.0);
        if (gap_x * gap_x + gap_y * gap_y > reach2) continue;
        const int begin = max(chunk * kFoamChunkIntervals, first);
        const int end = min(chunk * kFoamChunkIntervals + kFoamChunkIntervals - 1, last);
        for (int interval = begin; interval <= end; ++interval) {
          if (!emits(track, interval)) continue;
          const double node_time = track.first_time_s + interval * track.step_s;
          const double start = fmax(node_time, oldest);
          const double stop = fmin(node_time + track.step_s, now);
          if (stop < start) continue;
          const bool start_is_end =
              oldest >= node_time || interval == 0 || !emits(track, interval - 1);
          const bool stop_is_end = now <= node_time + track.step_s ||
                                   interval + 2 >= track.node_count || !emits(track, interval + 1);
          const double start_rate = approach_rate(track, interval, start, point);
          const double stop_rate = approach_rate(track, interval, stop, point);
          if (start_is_end && start_rate >= 0.0)
            best = fmax(best, foam_at(vessel, interval, start, now, point));
          if (stop_is_end && stop_rate <= 0.0)
            best = fmax(best, foam_at(vessel, interval, stop, now, point));
          if (start_rate < 0.0 && stop_rate >= 0.0) {
            double low = start;
            double high = stop;
            for (int step = 0; step < kRootBisections; ++step) {
              const double middle = 0.5 * (low + high);
              if (approach_rate(track, interval, middle, point) < 0.0)
                low = middle;
              else
                high = middle;
            }
            best = fmax(best, foam_at(vessel, interval, 0.5 * (low + high), now, point));
          }
        }
      }
      return best;
    }

    // The frozen field's point for one vessel: the scene point at `now` carried rigidly with the
    // vessel's base pose to the frozen time, in the water frame there.
    __device__ Point
    frozen_point(const FieldView& view, const TrackView& track, double x, double y, double now) {
      double fraction = 0.0;
      int interval = interval_of(track, now, fraction);
      const Point here =
          hermite_point(track.origin_m, track.origin_rate_mps, interval, fraction, track.step_s);
      const double heading_here = hermite_scalar(track.heading_rad,
                                                 track.heading_rate_rad_s,
                                                 interval,
                                                 fraction,
                                                 track.step_s);
      interval = interval_of(track, view.frozen_time_s, fraction);
      const Point there =
          hermite_point(track.origin_m, track.origin_rate_mps, interval, fraction, track.step_s);
      const double heading_there = hermite_scalar(track.heading_rad,
                                                  track.heading_rate_rad_s,
                                                  interval,
                                                  fraction,
                                                  track.step_s);
      // sincospi reduces its argument exactly, without the local memory of sin and cos.
      double sine = 0.0;
      double cosine = 1.0;
      sincospi((heading_there - heading_here) / kPi, &sine, &cosine);
      const double dx = x - here.x;
      const double dy = y - here.y;
      return {there.x + cosine * dx - sine * dy - view.current_mps[0] * view.frozen_time_s,
              there.y + sine * dx + cosine * dy - view.current_mps[1] * view.frozen_time_s};
    }

    // The three fields at a scene point and time inside the view's window.
    __device__ void evaluate_point(const FieldView& view,
                                   double x,
                                   double y,
                                   double now,
                                   float (&values)[3]) {
      PointFields fields;
      for (int index = 0; index < view.vessel_count; ++index) {
        const VesselView& vessel = view.vessels[index];
        // A vessel adds no wake outside its own window (its track ends inside the margin).
        if (!(now >= vessel.window_first_s && now <= vessel.window_last_s)) continue;
        Point point{x - view.current_mps[0] * now, y - view.current_mps[1] * now};
        double evaluation_time = now;
        if (view.frozen) {
          point = frozen_point(view, vessel.track, x, y, now);
          evaluation_time = view.frozen_time_s;
        }
        if (view.grids) add_groups(view, vessel, point, fields);
        if (view.foam) fields.foam_clear *= 1.0 - foam_value(vessel, point, evaluation_time);
      }
      values[0] = static_cast<float>(sea_surface::film_modulus_n_m(fields.film_mol_m2));
      // A NaN content stays NaN rather than clamping to a bound.
      const double bubbles = fields.bubble_fraction;
      values[1] = static_cast<float>(isnan(bubbles) ? bubbles
                                                    : fmin(fmax(bubbles, 0.0), kBubbleFractionCap));
      values[2] = static_cast<float>(1.0 - fields.foam_clear);
    }

    // A row the environment contract makes all-NaN (sampling/pass_through.cu).
    __device__ bool contract_nan_row(const SampleInput& input, std::int64_t row) {
      bool anchor_finite = true;
      for (int axis = 0; axis < 3; ++axis)
        anchor_finite = anchor_finite && isfinite(input.anchor_m[axis]);
      const float x = input.points_m[3 * row];
      const float y = input.points_m[3 * row + 1];
      const std::uint32_t index = input.time_index[row];
      if (!anchor_finite || !isfinite(x) || !isfinite(y) ||
          index >= static_cast<std::uint32_t>(input.time_count))
        return true;
      const double stamp = input.times_s[index];
      return !isfinite(stamp);
    }

    __device__ void write_columns(const OutputColumns& columns,
                                  const float (&values)[3],
                                  float* row) {
      if (columns.film >= 0) row[columns.film] = values[0];
      if (columns.bubbles >= 0) row[columns.bubbles] = values[1];
      if (columns.foam >= 0) row[columns.foam] = values[2];
    }

    __global__ void sample_kernel(FieldView view,
                                  SampleInput input,
                                  std::int32_t time,
                                  OutputColumns columns,
                                  float* out) {
      const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      for (std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           row < input.point_count;
           row += stride) {
        if (input.time_index[row] != static_cast<std::uint32_t>(time) ||
            contract_nan_row(input, row))
          continue;
        const double stamp = input.times_s[time];
        const double now = stamp + input.time_offset_s;
        float values[3] = {CUDART_NAN_F, CUDART_NAN_F, CUDART_NAN_F};
        if (now >= view.run_first_s && now <= view.run_last_s) {
          const double x = input.anchor_m[0] + static_cast<double>(input.points_m[3 * row]);
          const double y = input.anchor_m[1] + static_cast<double>(input.points_m[3 * row + 1]);
          evaluate_point(view, x, y, now, values);
        }
        write_columns(columns, values, out + row * columns.stride);
      }
    }

    __global__ void grid_kernel(FieldView view,
                                GridSpec grid,
                                double now,
                                std::int32_t field,
                                float* out) {
      const std::int64_t cells = static_cast<std::int64_t>(grid.nx) * grid.ny;
      const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      for (std::int64_t cell = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           cell < cells;
           cell += stride) {
        float values[3] = {CUDART_NAN_F, CUDART_NAN_F, CUDART_NAN_F};
        if (now >= view.run_first_s && now <= view.run_last_s) {
          const double x = grid.origin[0] + static_cast<double>(cell % grid.nx) * grid.spacing[0];
          const double y = grid.origin[1] + static_cast<double>(cell / grid.nx) * grid.spacing[1];
          evaluate_point(view, x, y, now, values);
        }
        out[cell] = field == 0 ? values[0] : (field == 1 ? values[1] : values[2]);
      }
    }

    unsigned int block_count(std::int64_t items, int threads) {
      return static_cast<unsigned int>(std::min((items + threads - 1) / threads, kMaxBlocks));
    }

  }  // namespace

  Status launch_build(const FieldView& view,
                      const double* times_s,
                      std::int32_t time,
                      double time_offset_s,
                      double time_s,
                      cudaStream_t stream) {
    if (view.group_count <= 0) return success();
    build_kernel<<<static_cast<unsigned int>(view.group_count), kBuildThreads, 0, stream>>>(
        view,
        times_s,
        time,
        time_offset_s,
        time_s,
        times_s != nullptr);
    return cuda_status(cudaGetLastError());
  }

  Status launch_sample(const FieldView& view,
                       const SampleInput& input,
                       std::int32_t time,
                       const OutputColumns& columns,
                       float* out,
                       cudaStream_t stream) {
    if (input.point_count <= 0) return success();
    sample_kernel<<<block_count(input.point_count, kSampleThreads), kSampleThreads, 0, stream>>>(
        view,
        input,
        time,
        columns,
        out);
    return cuda_status(cudaGetLastError());
  }

  Status launch_grid(const FieldView& view,
                     const GridSpec& grid,
                     double time_s,
                     std::int32_t field,
                     float* out,
                     cudaStream_t stream) {
    const std::int64_t cells = static_cast<std::int64_t>(grid.nx) * grid.ny;
    if (cells <= 0) return success();
    grid_kernel<<<block_count(cells, kSampleThreads), kSampleThreads, 0, stream>>>(view,
                                                                                   grid,
                                                                                   time_s,
                                                                                   field,
                                                                                   out);
    return cuda_status(cudaGetLastError());
  }

}  // namespace curf::wake::film
