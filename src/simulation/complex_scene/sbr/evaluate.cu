// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Device evaluation of SBR candidates (see evaluate.hpp), instantiated for one mesh
 *        in its own frame and for a scene posed per row.
 *
 * For one block of rows, entry e = row * K + k is candidate k seen from that row:
 *  1. count: its exit phase-cell level, its reference length (path through the exit
 *     centroid), and its kept cells: none when the whole exit triangle clips to nothing
 *     (then no cell of it can be lit, up to slivers within the clip tolerance), else
 *     those not wholly outside one clip half-space (the others clip to nothing), walked
 *     by the entry's whole warp;
 *  2. an inclusive scan of the counts gives every kept cell a global index;
 *  3. per pass of kept cells: the entries list their cells (kSelectPasses passes at a
 *     time, walked by each entry's whole warp), then each cell's clip, lit test and leg
 *     rays, one OptiX occlusion call, the clipped Gordon integral of the cells left
 *     unblocked, and per entry the sum over its unblocked lit cells and the largest one
 *     (a long run of an entry's cells by its whole warp). With blockage refinement, a lit
 *     cell whose legs at its probe points disagree with its centroid's (partly blocked) is
 *     replaced, before the sum, by the sum over its four children, themselves refined the
 *     same way down to blockage_levels levels in fixed groups of mixed cells (one host
 *     synchronization per pass and one per group at each level below it, for the mixed
 *     counts);
 *  4. finalize: per entry the amplitude, equivalent point and row summary.
 * The arithmetic of each cell is sbr/sequence_math.hpp. The kernels that hold a sequence's
 * geometry are instantiated for the run's largest candidate order (for_max_order), so each
 * thread's arrays are no larger than the run needs.
 */
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <curf/core/constants.hpp>
#include <type_traits>
#include <vector>

#include "sbr/evaluate.hpp"
#include "sbr/walk.cuh"
#include "trace/launch_params.hpp"

namespace curf::complex_scene::sbr_detail {
  namespace {

    using sbr_math::FaceSequence;
    using sbr_math::PathHits;
    using sbr_math::SequenceGeometry;
    using sbr_math::V3;
    using trace_detail::RayRecord;

    constexpr unsigned kThreadsPerBlock = 128;

    unsigned block_count(std::size_t count) {
      return static_cast<unsigned>((count + kThreadsPerBlock - 1) / kThreadsPerBlock);
    }

    // Calls launch(std::integral_constant<int, MaxOrder>) for the largest candidate order
    // (legs_per_cell - 1): MaxOrder is that order when it is 2 or 3 (the default
    // max_bounces), so legs_per_cell is MaxOrder + 1, else kMaxBounces. The arrays sized by
    // MaxOrder hold only the legs of a sequence, so the arithmetic is the same in every
    // instantiation.
    template <class Launch>
    void for_max_order(int legs_per_cell, Launch&& launch) {
      if (legs_per_cell == 3)
        launch(std::integral_constant<int, 2>{});
      else if (legs_per_cell == 4)
        launch(std::integral_constant<int, 3>{});
      else
        launch(std::integral_constant<int, kMaxBounces>{});
    }

    // legs_per_cell in a kernel instantiated for MaxOrder (for_max_order): a constant below
    // kMaxBounces.
    template <int MaxOrder>
    __device__ int cell_legs(const EvaluationInputs& inputs) {
      if constexpr (MaxOrder < kMaxBounces)
        return MaxOrder + 1;
      else
        return inputs.legs_per_cell;
    }

    // Sums of one (row, candidate) over its visible cells so far.
    struct Accumulator {
      c128 weighted_sum;
      double best_area_m2;
      double best_length_m;
      V3 best_exit_m;
      std::int32_t visible;
    };

    // A cell's result. lit is 1 for a lit cell, 2 for one whose antenna axes are
    // undefined (an error only if its legs are clear), 0 otherwise. probed: its probes'
    // legs follow its centroid's. A refined cell holds its children's sum, with the area,
    // length and exit of the largest summed child.
    struct CellOutput {
      c128 weighted;
      double area_m2;
      double length_m;
      V3 exit_m;
      std::int32_t lit;
      std::int32_t probed;
    };

    // A cell after its occlusion call: not summed, summed, or partly blocked (refined).
    enum CellState : std::uint8_t { kNotSummed = 0, kSummed = 1, kMixed = 2 };

    struct IsMixed {
      __host__ __device__ bool operator()(std::uint8_t state) const { return state == kMixed; }
    };

    struct ErrorFlags {
      std::int32_t work_limit;
      std::int32_t axis_parallel;
      std::int32_t non_finite;
    };

    // Per row, as integers for atomics: positive doubles order like their bit patterns.
    struct DeviceSummary {
      unsigned long long paths;
      unsigned long long shortest_bits;
      unsigned long long longest_bits;
    };

    struct Counters {
      ErrorFlags flags;
      std::int32_t padding;
      // The summed cells that classify_kernel listed for weigh_kernel.
      unsigned long long listed_cells;
    };

    __device__ double wave_number(double frequency_hz) {
      return 2.0 * curf::kPi * frequency_hz / curf::kSpeedOfLight;
    }

    // The face order in which candidate `sequence` is evaluated. A monostatic path and its
    // reverse carry the same co-polarized field (reciprocity; HH and VV only), so the path
    // may be evaluated in either order. The solver treats every face but the exit as a
    // geometric-optics mirror and integrates PO over the exit face only. A surface facet
    // (of the sea) is electrically small (0.5 m) and tilts as the sea evolves: as a mirror,
    // its reflected footprint sweeps across the next face at twice the facet's tilt rate
    // times the distance, and the exit integral's phase follows the footprint, a path-length
    // rate of meters per second against the sea's centimeters per second (a white
    // slow-time floor). As the exit face, the facet is integrated
    // by PO, and the phase follows its material points. So a sequence is reversed when the
    // reverse has fewer surface faces before its exit face; scenes without a surface are
    // never reversed.
    template <class Frame>
    __device__ FaceSequence evaluated_sequence(const Frame& frame, const FaceSequence& sequence) {
      const int order = sbr_math::sequence_order(sequence);
      int mirrors = 0, reversed_mirrors = 0;
      for (int face = 0; face + 1 < order; ++face)
        mirrors += frame.is_surface(sequence.faces[face]);
      for (int face = 1; face < order; ++face)
        reversed_mirrors += frame.is_surface(sequence.faces[face]);
      if (reversed_mirrors >= mirrors) return sequence;
      FaceSequence reversed = sequence;
      for (int face = 0; face < order; ++face)
        reversed.faces[face] = sequence.faces[order - 1 - face];
      return reversed;
    }

    // The sequence of candidate k seen from its row, its face surfaces and, when foams is not
    // null, its faces' foam.
    template <class Frame, int MaxOrder>
    __device__ bool entry_geometry(const EvaluationInputs& inputs,
                                   const Frame& frame,
                                   std::size_t entry,
                                   SequenceGeometry<MaxOrder>& geometry,
                                   PoSurface (&surfaces)[MaxOrder],
                                   FaceFoam* foams,
                                   SbrRow& row) {
      const std::size_t candidate = entry % inputs.candidate_count;
      const std::size_t row_index = entry / inputs.candidate_count;
      row = inputs.rows[row_index];
      const FaceSequence sequence = evaluated_sequence(frame, inputs.candidates[candidate]);
      if (!sbr_math::make_sequence_geometry(frame.faces(row_index),
                                            sequence,
                                            row.radar_m,
                                            geometry))
        return false;
      for (int face = 0; face < geometry.order; ++face) {
        FaceFoam foam{};
        surfaces[face] = frame.surface(inputs.surfaces, sequence.faces[face], row_index, foam);
        if (foams != nullptr) foams[face] = foam;
      }
      return true;
    }

    // Outside one clip half-space by this much, a cell clips to nothing (outside_one).
    __device__ double cull_margin_m(const EvaluationInputs& inputs) {
      return 2.0 * inputs.tolerances.clip_m;
    }

    // Per entry: the accumulator and outputs of an entry without cells, then, when the
    // entry can have kept cells, its level, reference length, exit triangle and clip
    // half-spaces (true).
    template <class Frame, int MaxOrder>
    __device__ bool count_setup(
        const EvaluationInputs& inputs,
        const Frame& frame,
        std::size_t entry,
        std::int32_t* entry_levels,
        double* entry_reference,
        Accumulator* accumulators,
        Counters* counters,
        int& level,
        double& reference_m,
        V3 (&exit_m)[3],
        sbr_math::HalfSpace (&half_spaces)[sbr_math::kMaxHalfSpaces<MaxOrder>],
        int& half_space_count) {
      accumulators[entry] = Accumulator{c128{0.0, 0.0}, 0.0, 0.0, V3{0.0, 0.0, 0.0}, 0};
      entry_levels[entry] = -1;
      entry_reference[entry] = 0.0;
      SequenceGeometry<MaxOrder> geometry;
      PoSurface surfaces[MaxOrder];
      SbrRow row;
      if (!entry_geometry(inputs, frame, entry, geometry, surfaces, nullptr, row)) return false;
      if (!sbr_math::phase_cell_level(geometry,
                                      row.radar_m,
                                      wave_number(row.frequency_hz),
                                      level)) {
        atomicOr(&counters->flags.work_limit, 1);
        return false;
      }
      if (level < 0) return false;
      for (int corner = 0; corner < 3; ++corner)
        exit_m[corner] = geometry.triangles_m[geometry.order - 1][corner];
      // An empty tube, an exit triangle wholly outside one half-space (no kept cell) or
      // one that clips to nothing has no cells. The clip by the stored half-spaces is
      // clip_to_sequence's.
      if (!sbr_math::sequence_half_spaces(geometry,
                                          inputs.tolerances.clip_m,
                                          half_spaces,
                                          half_space_count))
        return false;
      if (sbr_math::outside_one(exit_m, half_spaces, half_space_count, cull_margin_m(inputs)))
        return false;
      sbr_math::Polygon<MaxOrder> whole;
      whole.count = 3;
      whole.points_m[0] = exit_m[0];
      whole.points_m[1] = exit_m[1];
      whole.points_m[2] = exit_m[2];
      sbr_math::clip_to_half_spaces(whole, half_spaces, half_space_count, inputs.tolerances.clip_m);
      if (whole.count == 0) return false;
      const V3 centroid_m =
          sbr_math::scale(sbr_math::add(sbr_math::add(exit_m[0], exit_m[1]), exit_m[2]), 1.0 / 3.0);
      reference_m = sbr_math::path_length_m(geometry, row.radar_m, centroid_m);
      return true;
    }

    // Per entry its kept cells (sbr/walk.cuh), level and reference length; an entry above
    // level 0 is counted by its warp (walk_entries).
    template <class Frame, int MaxOrder>
    __global__ void count_kernel(EvaluationInputs inputs,
                                 Frame frame,
                                 std::size_t entries,
                                 std::uint64_t* entry_cells,
                                 std::int32_t* entry_levels,
                                 double* entry_reference,
                                 Accumulator* accumulators,
                                 Counters* counters) {
      using Stage = WalkStage<MaxOrder, kThreadsPerBlock>;
      __shared__ Stage stage;
      constexpr unsigned kAllLanes = 0xffffffffu;
      const std::size_t entry = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      const unsigned lane = threadIdx.x % 32;
      const unsigned warp = threadIdx.x / 32;
      if (entry - lane >= entries) return;
      int level = -1;
      double reference_m = 0.0;
      V3 exit_m[3];
      sbr_math::HalfSpace half_spaces[sbr_math::kMaxHalfSpaces<MaxOrder>];
      int half_space_count = 0;
      const bool walked = entry < entries && count_setup<Frame, MaxOrder>(inputs,
                                                                          frame,
                                                                          entry,
                                                                          entry_levels,
                                                                          entry_reference,
                                                                          accumulators,
                                                                          counters,
                                                                          level,
                                                                          reference_m,
                                                                          exit_m,
                                                                          half_spaces,
                                                                          half_space_count);
      // An admitted entry at level 0 has one cell, its exit triangle (count_setup keeps
      // none wholly outside one half-space).
      std::uint64_t kept = walked && level == 0 ? 1 : 0;
      const double margin_m = cull_margin_m(inputs);
      for (unsigned pending = __ballot_sync(kAllLanes, walked && level > 0); pending != 0;) {
        const unsigned batch = lowest_bits(pending, Stage::kSlots);
        pending &= ~batch;
        stage_entries(stage, batch, exit_m, half_spaces, half_space_count, level, 0u, 0, 0, 0);
        walk_entries(stage, margin_m, 0, nullptr, nullptr);
        if ((batch >> lane) & 1u) kept = stage.walked[warp][__popc(batch & ((1u << lane) - 1u))];
        __syncwarp();
      }
      if (entry < entries) entry_cells[entry] = kept;
      if (walked) {
        entry_levels[entry] = level;
        entry_reference[entry] = reference_m;
      }
    }

    // Passes whose cells one select_kernel launch lists at most. The entries of one pass
    // are too few to fill the device with the walks of their cells, which take mostly
    // latency; 64 passes of the default 2^18 cells list 16 Mi cells per launch.
    constexpr std::uint64_t kSelectPasses = 64;

    // Lists the cells first_cell .. first_cell + count (those of kSelectPasses passes):
    // per cell its entry and phase-cell index, by position from first_cell. Thread i
    // takes the i-th entry with cells from the first one that reaches first_cell
    // (active_entries), so the threads of a warp all have work; `count` cells have at
    // most `count` entries. An entry above level 0 is listed by its warp (walk_entries), so
    // the launch does not wait on one thread walking a large entry.
    template <class Frame, int MaxOrder>
    __global__ void select_kernel(EvaluationInputs inputs,
                                  Frame frame,
                                  const std::uint64_t* entry_ends,
                                  const std::int32_t* entry_levels,
                                  const std::uint32_t* active_entries,
                                  const std::int32_t* active_count,
                                  std::uint64_t first_cell,
                                  std::size_t count,
                                  std::uint32_t* cell_entries,
                                  std::uint32_t* cell_indices) {
      using Stage = WalkStage<MaxOrder, kThreadsPerBlock>;
      __shared__ Stage stage;
      __shared__ std::size_t first_active;
      constexpr unsigned kAllLanes = 0xffffffffu;
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      const unsigned lane = threadIdx.x % 32;
      const unsigned warp = threadIdx.x / 32;
      // The first warp of each block finds the first entry with cells whose cells end
      // after first_cell: per round its lanes probe 32 evenly spaced entries of the range
      // left, which narrows it to the span between two probes.
      const std::size_t active = static_cast<std::size_t>(*active_count);
      if (warp == 0) {
        std::size_t low = 0, high = active;
        while (low < high) {
          const std::size_t step = (high - low + 31) / 32;
          const std::size_t probe = low + lane * step;
          const unsigned probed = __ballot_sync(kAllLanes, probe < high);
          const unsigned past =
              __ballot_sync(kAllLanes,
                            probe < high && entry_ends[active_entries[probe]] > first_cell);
          if (past != 0) {
            const std::size_t first = std::size_t(__ffs(int(past)) - 1);
            high = low + first * step;
            if (first > 0) low += (first - 1) * step + 1;
          } else {
            low += std::size_t(31 - __clz(int(probed))) * step + 1;
          }
        }
        if (lane == 0) first_active = low;
      }
      __syncthreads();
      const std::size_t low = first_active;
      if (index - lane >= count || low + (index - lane) >= active) return;
      const std::uint64_t pass_end = first_cell + count;
      bool listed = index < count && low + index < active;
      std::uint32_t entry = 0;
      std::uint64_t entry_begin = 0, begin = 0, end = 0;
      int level = 0;
      if (listed) {
        entry = active_entries[low + index];
        entry_begin = entry > 0 ? entry_ends[entry - 1] : std::uint64_t{0};
        listed = entry_begin < pass_end;
        begin = entry_begin > first_cell ? entry_begin : first_cell;
        end = entry_ends[entry] < pass_end ? entry_ends[entry] : pass_end;
        level = entry_levels[entry];
      }
      // An entry at level 0 has one cell, its exit triangle, with index 0 (count_kernel).
      if (listed && level == 0 && entry_begin >= begin) {
        cell_entries[std::size_t(entry_begin - first_cell)] = entry;
        cell_indices[std::size_t(entry_begin - first_cell)] = 0;
      }
      // The count kernel admitted this entry, so its geometry and half-spaces are valid.
      // stage_entries reads the exit triangle and half-spaces of the walked lanes only.
      const bool walked = listed && level > 0;
      V3 exit_m[3];
      sbr_math::HalfSpace half_spaces[sbr_math::kMaxHalfSpaces<MaxOrder>];
      int half_space_count = 0;
      if (walked) {
        SequenceGeometry<MaxOrder> geometry;
        PoSurface surfaces[MaxOrder];
        SbrRow row;
        entry_geometry(inputs, frame, entry, geometry, surfaces, nullptr, row);
        for (int corner = 0; corner < 3; ++corner)
          exit_m[corner] = geometry.triangles_m[geometry.order - 1][corner];
        sbr_math::sequence_half_spaces(geometry,
                                       inputs.tolerances.clip_m,
                                       half_spaces,
                                       half_space_count);
      }
      const double margin_m = cull_margin_m(inputs);
      for (unsigned pending = __ballot_sync(kAllLanes, walked); pending != 0;) {
        const unsigned batch = lowest_bits(pending, Stage::kSlots);
        pending &= ~batch;
        stage_entries(stage,
                      batch,
                      exit_m,
                      half_spaces,
                      half_space_count,
                      level,
                      entry,
                      entry_begin,
                      begin,
                      end);
        walk_entries(stage, margin_m, first_cell, cell_entries, cell_indices);
        __syncwarp();
      }
    }

    __device__ void store_ray(RayRecord& ray, V3 origin_m, V3 direction, double max_distance_m) {
      ray.origin_m[0] = origin_m.x;
      ray.origin_m[1] = origin_m.y;
      ray.origin_m[2] = origin_m.z;
      ray.direction[0] = direction.x;
      ray.direction[1] = direction.y;
      ray.direction[2] = direction.z;
      ray.max_distance_m = max_distance_m;
    }

    __device__ void store_segment(RayRecord& ray, V3 origin_m, V3 end_m) {
      const V3 span_m = curf::subtract(end_m, origin_m);
      const double length_m = sbr_math::length(span_m);
      store_ray(ray, origin_m, sbr_math::scale(span_m, 1.0 / length_m), length_m);
    }

    // The N + 1 legs of a path as occlusion rays. Each hit is lifted off its face by
    // offset_m toward the side the path runs on, so no leg touches its own faces. The
    // radar legs keep only their last reach_m next to the mesh.
    template <int MaxOrder>
    __device__ void store_leg_rays(const SequenceGeometry<MaxOrder>& geometry,
                                   V3 radar_m,
                                   const PathHits<MaxOrder>& hits,
                                   double offset_m,
                                   double reach_m,
                                   RayRecord* rays) {
      V3 lifted_m[MaxOrder];
      for (int face = 0; face < geometry.order; ++face) {
        const V3 previous_m = face == 0 ? radar_m : hits.points_m[face - 1];
        V3 normal = geometry.planes[face].normal;
        if (curf::dot(curf::subtract(previous_m, hits.points_m[face]), normal) < 0.0)
          normal = sbr_math::scale(normal, -1.0);
        lifted_m[face] = sbr_math::add(hits.points_m[face], sbr_math::scale(normal, offset_m));
      }
      const V3 incoming_span_m = curf::subtract(lifted_m[0], radar_m);
      const double incoming_length_m = sbr_math::length(incoming_span_m);
      const V3 incoming = sbr_math::scale(incoming_span_m, 1.0 / incoming_length_m);
      const double incoming_reach_m = fmin(incoming_length_m, reach_m);
      store_ray(rays[0],
                curf::subtract(lifted_m[0], sbr_math::scale(incoming, incoming_reach_m)),
                incoming,
                incoming_reach_m);
      for (int face = 1; face < geometry.order; ++face)
        store_segment(rays[face], lifted_m[face - 1], lifted_m[face]);
      store_segment(rays[geometry.order], lifted_m[geometry.order - 1], radar_m);
      rays[geometry.order].max_distance_m = fmin(rays[geometry.order].max_distance_m, reach_m);
    }

    // A leg that cannot be blocked: no length, so no hit lies in (0, max_distance_m]. The set
    // mode of both tracers skips it; the per-ray mode of the single-mesh tracer traces it to
    // the same 0.
    __device__ void store_unused_ray(RayRecord& ray, V3 radar_m) {
      store_ray(ray, radar_m, V3{0.0, 0.0, 1.0}, 0.0);
    }

    // One set of legs_per_cell rays: the path's legs, then unused rays; all unused when
    // hits is null.
    template <int MaxOrder>
    __device__ void store_leg_set(const EvaluationInputs& inputs,
                                  const SequenceGeometry<MaxOrder>& geometry,
                                  V3 radar_m,
                                  const PathHits<MaxOrder>* hits,
                                  double reach_m,
                                  RayRecord* rays) {
      int first_unused = 0;
      if (hits != nullptr) {
        store_leg_rays(geometry, radar_m, *hits, inputs.leg_offset_m, reach_m, rays);
        first_unused = geometry.order + 1;
      }
      for (int leg = first_unused; leg < cell_legs<MaxOrder>(inputs); ++leg)
        store_unused_ray(rays[leg], radar_m);
    }

    // One set of legs per lane of a warp, in shared memory: a lane writing its own records
    // to global memory touches a sector per double, so cell_kernel builds each set here and
    // the warp copies every lane's set out as whole sectors. Lanes take turns in rounds of
    // kLanes so the stage stays within 32 KiB per block.
    template <int MaxOrder>
    struct LegStage {
      static_assert(sizeof(RayRecord) % sizeof(double) == 0);
      static constexpr int kWarps = int(kThreadsPerBlock / 32);
      static constexpr int kSetDoubles = (MaxOrder + 1) * int(sizeof(RayRecord) / sizeof(double));
      static constexpr int kLanes =
          kWarps * 32 * kSetDoubles * int(sizeof(double)) <= 32768 ? 32 : 16;
      static_assert(kWarps * kLanes * kSetDoubles * int(sizeof(double)) <= 32768);
      alignas(16) double sets[kWarps][kLanes][kSetDoubles];
    };

    // Copies the staged sets of lanes first_lane .. first_lane + kLanes (those below
    // warp_cells) to set `set` of their cells' rays; cell_rays rays per cell from the
    // warp's first cell `rays`. With MaxOrder below kMaxBounces the set size is a constant,
    // so the copy runs in 16-byte units when they fit.
    template <int MaxOrder>
    __device__ void copy_leg_sets(
        const EvaluationInputs& inputs,
        const double (&staged)[LegStage<MaxOrder>::kLanes][LegStage<MaxOrder>::kSetDoubles],
        int first_lane,
        int warp_cells,
        int set,
        int cell_rays,
        RayRecord* rays) {
      constexpr int kLanes = LegStage<MaxOrder>::kLanes;
      constexpr int kRayDoubles = int(sizeof(RayRecord) / sizeof(double));
      const unsigned lane = threadIdx.x % 32;
      const int cells = warp_cells - first_lane < kLanes ? warp_cells - first_lane : kLanes;
      if constexpr (MaxOrder < kMaxBounces) {
        constexpr int kSetBytes = (MaxOrder + 1) * int(sizeof(RayRecord));
        using Unit = std::conditional_t<kSetBytes % 16 == 0, double2, double>;
        constexpr int kUnits = kSetBytes / int(sizeof(Unit));
        for (int unit = int(lane); unit < cells * kUnits; unit += 32) {
          const int cell = unit / kUnits;
          const int part = unit - cell * kUnits;
          Unit* out = reinterpret_cast<Unit*>(
              rays + std::size_t(first_lane + cell) * std::size_t(cell_rays) +
              std::size_t(set) * (MaxOrder + 1));
          out[part] = reinterpret_cast<const Unit*>(staged[cell])[part];
        }
      } else {
        const int set_doubles = inputs.legs_per_cell * kRayDoubles;
        for (int cell = 0; cell < cells; ++cell) {
          double* out = reinterpret_cast<double*>(
              rays + std::size_t(first_lane + cell) * std::size_t(cell_rays) +
              std::size_t(set) * inputs.legs_per_cell);
          for (int value = int(lane); value < set_doubles; value += 32)
            out[value] = staged[cell][value];
        }
      }
    }

    // Cells of one launch at `depth` levels below their entry's level: their arithmetic
    // and leg rays; with probes (depth below blockage_levels), the legs at each probe point
    // after the centroid's, else the centroid's alone (rays_per_cell at depth). Every lane
    // of a warp takes part in its stores, so the lanes past count only stage nothing. The
    // kernel waits mostly on its thread-local arrays, so it is held to 128 registers for
    // four blocks per multiprocessor. With DeferField, a lit cell's state, area, length,
    // exit and legs are decided here and its weighted sum is left to weigh_kernel, which
    // computes it only for the cells that its legs leave summed: weighted is read only for
    // summed cells (accumulate_kernel, combine_kernel), and the other outputs do not depend
    // on it.
    template <class Frame, int MaxOrder, bool DeferField>
    __global__ void __launch_bounds__(kThreadsPerBlock, 4)
        cell_kernel(EvaluationInputs inputs,
                    Frame frame,
                    const std::int32_t* entry_levels,
                    const double* entry_reference,
                    int depth,
                    std::size_t count,
                    const std::uint32_t* cell_entries,
                    const std::uint32_t* cell_indices,
                    CellOutput* cells,
                    RayRecord* rays,
                    std::uint32_t* ray_frames) {
      using Stage = LegStage<MaxOrder>;
      __shared__ Stage stage;
      constexpr unsigned kAllLanes = 0xffffffffu;
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      const unsigned lane = threadIdx.x % 32;
      const std::size_t warp_first = index - lane;
      if (warp_first >= count) return;
      const bool active = index < count;
      const int warp_cells = int(count - warp_first < 32 ? count - warp_first : 32);
      const int legs = cell_legs<MaxOrder>(inputs);
      const bool probes = depth < inputs.blockage_levels;
      const int cell_sets = probes ? 1 + sbr_math::kBlockageProbes : 1;
      const int cell_rays = legs * cell_sets;
      const std::size_t entry = active ? cell_entries[index] : 0;
      const std::size_t row_index = entry / inputs.candidate_count;
      const double leg_reach_m = frame.leg_reach(row_index);
      // The warp's cells are consecutive, so their ray frames are one contiguous run.
      if constexpr (Frame::kPosed) {
        const std::uint32_t ray_frame = inputs.frame_offset + static_cast<std::uint32_t>(row_index);
        const int frames = warp_cells * cell_rays;
        for (int first = 0; first < frames; first += 32) {
          const int ray = first + int(lane);
          const int owner = ray >= frames ? 0
                            : probes      ? ray / (legs * (1 + sbr_math::kBlockageProbes))
                                          : ray / legs;
          const std::uint32_t value = __shfl_sync(kAllLanes, ray_frame, owner);
          if (ray < frames) ray_frames[warp_first * std::size_t(cell_rays) + ray] = value;
        }
      }

      SequenceGeometry<MaxOrder> geometry;
      PoSurface surfaces[MaxOrder];
      FaceFoam foams[MaxOrder];
      SbrRow row;
      sbr_math::CellResult<MaxOrder> result{};
      result.lit = false;
      bool has_legs = false;
      bool probed = false;
      if (active) {
        CellOutput& output = cells[index];
        output.lit = 0;
        output.probed = 0;
        // The count kernel admitted this entry, so its geometry is valid.
        const bool geometry_ok = entry_geometry(inputs,
                                                frame,
                                                entry,
                                                geometry,
                                                surfaces,
                                                frame.foam() ? foams : nullptr,
                                                row);
        if constexpr (DeferField) {
          sbr_math::Polygon<MaxOrder> polygon;
          double area_m2 = 0.0;
          V3 centroid_m{};
          has_legs = geometry_ok && sbr_math::lit_cell_path(geometry,
                                                            row.radar_m,
                                                            entry_levels[entry] + depth,
                                                            cell_indices[index],
                                                            inputs.tolerances,
                                                            polygon,
                                                            area_m2,
                                                            centroid_m,
                                                            result.hits);
          if (has_legs && !sbr_math::path_axes_defined(geometry,
                                                       row.radar_m,
                                                       row.up_direction,
                                                       result.hits,
                                                       inputs.polarization)) {
            output.lit = 2;
          } else if (has_legs) {
            if (probes) sbr_math::cell_probes(polygon, centroid_m, result.probes_m);
            probed = probes;
            output.lit = 1;
            output.area_m2 = area_m2;
            output.length_m = sbr_math::path_length_m(geometry,
                                                      row.radar_m,
                                                      result.hits.points_m[geometry.order - 1]);
            output.exit_m = result.hits.points_m[geometry.order - 1];
            output.probed = probed;
          }
        } else {
          bool ok = false;
          if (geometry_ok)
            ok = sbr_math::evaluate_cell(geometry,
                                         surfaces,
                                         frame.foam() ? foams : nullptr,
                                         row.radar_m,
                                         row.up_direction,
                                         inputs.polarization,
                                         entry_levels[entry] + depth,
                                         cell_indices[index],
                                         inputs.tolerances,
                                         entry_reference[entry],
                                         wave_number(row.frequency_hz),
                                         result);
          has_legs = (geometry_ok && !ok) || (ok && result.lit);
          if (geometry_ok && !ok) {
            output.lit = 2;
          } else if (ok && result.lit) {
            probed = probes;
            output.lit = 1;
            output.weighted = result.weighted;
            output.area_m2 = result.area_m2;
            output.length_m = result.path_length_m;
            output.exit_m = result.hits.points_m[geometry.order - 1];
            output.probed = probed;
          }
        }
      }

      // Set 0 holds the centroid's legs, set 1 + p probe p's.
      auto& lane_sets = stage.sets[threadIdx.x / 32];
      RayRecord* warp_rays = rays + warp_first * std::size_t(cell_rays);
      for (int set = 0; set < cell_sets; ++set) {
        for (int first_lane = 0; first_lane < 32; first_lane += Stage::kLanes) {
          if (active && int(lane) - first_lane >= 0 && int(lane) - first_lane < Stage::kLanes) {
            RayRecord* staged = reinterpret_cast<RayRecord*>(lane_sets[int(lane) - first_lane]);
            if (set == 0) {
              store_leg_set(inputs,
                            geometry,
                            row.radar_m,
                            has_legs ? &result.hits : nullptr,
                            leg_reach_m,
                            staged);
            } else if (probed) {
              const PathHits<MaxOrder> hits =
                  sbr_math::image_source_hits(geometry, result.probes_m[set - 1]);
              store_leg_set(inputs, geometry, row.radar_m, &hits, leg_reach_m, staged);
            } else {
              store_leg_set<MaxOrder>(inputs, geometry, row.radar_m, nullptr, leg_reach_m, staged);
            }
          }
          __syncwarp();
          copy_leg_sets<MaxOrder>(inputs,
                                  lane_sets,
                                  first_lane,
                                  warp_cells,
                                  set,
                                  cell_rays,
                                  warp_rays);
          __syncwarp();
        }
      }
    }

    __device__ bool legs_clear(const std::uint8_t* blocked, int legs_per_cell) {
      bool clear = true;
      for (int leg = 0; leg < legs_per_cell; ++leg) clear = clear && blocked[leg] == 0;
      return clear;
    }

    // A cell's CellState from its centroid's legs, or kMixed when a probe's legs disagree.
    // A cell whose antenna axes are undefined is an error only when its legs are clear.
    // Only whether each set of legs is clear, up to the first probe that disagrees, decides
    // the state, so the legs that occluded_sets_in_frames leaves untraced change nothing.
    __device__ std::uint8_t cell_state(int legs_per_cell,
                                       const CellOutput& cell,
                                       const std::uint8_t* legs,
                                       Counters* counters) {
      std::uint8_t state = kNotSummed;
      if (cell.lit) {
        const bool clear = legs_clear(legs, legs_per_cell);
        if (clear && cell.lit == 2) atomicOr(&counters->flags.axis_parallel, 1);
        if (cell.lit == 1) {
          state = clear ? kSummed : kNotSummed;
          for (int probe = 1; cell.probed && probe <= sbr_math::kBlockageProbes; ++probe)
            if (legs_clear(legs + std::size_t(probe) * legs_per_cell, legs_per_cell) != clear)
              state = kMixed;
        }
      }
      return state;
    }

    // Per cell of one launch, its cell_state. With `listed`, the summed cells' indices also
    // go to listed[0 .. counters->listed_cells), each warp's in index order, for
    // weigh_kernel.
    __global__ void classify_kernel(int legs_per_cell,
                                    int cell_rays,
                                    std::size_t count,
                                    const CellOutput* cells,
                                    const std::uint8_t* blocked,
                                    std::uint8_t* states,
                                    Counters* counters,
                                    std::uint32_t* listed) {
      constexpr unsigned kAllLanes = 0xffffffffu;
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      const unsigned lane = threadIdx.x % 32;
      if (index - lane >= count) return;
      std::uint8_t state = kNotSummed;
      if (index < count) {
        state = cell_state(legs_per_cell,
                           cells[index],
                           blocked + index * std::size_t(cell_rays),
                           counters);
        states[index] = state;
      }
      if (listed == nullptr) return;
      const unsigned summed = __ballot_sync(kAllLanes, state == kSummed);
      if (summed == 0) return;
      unsigned long long first = 0;
      if (lane == 0)
        first = atomicAdd(&counters->listed_cells, static_cast<unsigned long long>(__popc(summed)));
      first = __shfl_sync(kAllLanes, first, 0);
      if (state == kSummed)
        listed[first + __popc(summed & ((1u << lane) - 1u))] = static_cast<std::uint32_t>(index);
    }

    // The weighted sum of each listed cell (listed[0 .. counters->listed_cells), cells of a
    // launch of cell_kernel<..., true> at depth), from the same lit_cell_path and
    // lit_cell_weighted as evaluate_cell, so it equals the one cell_kernel<..., false>
    // computes. The listed cells are lit with defined antenna axes.
    template <class Frame, int MaxOrder>
    __global__ void __launch_bounds__(kThreadsPerBlock, 4)
        weigh_kernel(EvaluationInputs inputs,
                     Frame frame,
                     const std::int32_t* entry_levels,
                     const double* entry_reference,
                     int depth,
                     const Counters* counters,
                     const std::uint32_t* listed,
                     const std::uint32_t* cell_entries,
                     const std::uint32_t* cell_indices,
                     CellOutput* cells) {
      const std::size_t slot = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (slot >= counters->listed_cells) return;
      const std::uint32_t index = listed[slot];
      const std::size_t entry = cell_entries[index];
      SequenceGeometry<MaxOrder> geometry;
      PoSurface surfaces[MaxOrder];
      FaceFoam foams[MaxOrder];
      SbrRow row;
      entry_geometry(inputs, frame, entry, geometry, surfaces, frame.foam() ? foams : nullptr, row);
      sbr_math::Polygon<MaxOrder> polygon;
      double area_m2 = 0.0;
      V3 centroid_m{};
      PathHits<MaxOrder> hits{};
      sbr_math::lit_cell_path(geometry,
                              row.radar_m,
                              entry_levels[entry] + depth,
                              cell_indices[index],
                              inputs.tolerances,
                              polygon,
                              area_m2,
                              centroid_m,
                              hits);
      c128 weighted{};
      sbr_math::lit_cell_weighted(geometry,
                                  surfaces,
                                  frame.foam() ? foams : nullptr,
                                  row.radar_m,
                                  row.up_direction,
                                  inputs.polarization,
                                  polygon,
                                  hits,
                                  entry_reference[entry],
                                  wave_number(row.frequency_hz),
                                  weighted);
      cells[index].weighted = weighted;
    }

    // One bit per cell of the pass (32 cells per word): summed.
    __global__ void summed_kernel(std::size_t count,
                                  const std::uint8_t* states,
                                  std::uint32_t* summed) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      const bool sum = index < count && states[index] == kSummed;
      const std::uint32_t word = __ballot_sync(0xffffffffu, sum);
      if (index % 32 == 0 && index < count) summed[index / 32] = word;
    }

    // The four children of each mixed cell of the previous level, in order.
    __global__ void expand_kernel(std::size_t count,
                                  const std::uint32_t* parents,
                                  const std::uint32_t* parent_entries,
                                  const std::uint32_t* parent_indices,
                                  std::uint32_t* entries,
                                  std::uint32_t* indices) {
      const std::size_t child = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (child >= count) return;
      const std::uint32_t parent = parents[child / 4];
      entries[child] = parent_entries[parent];
      indices[child] = (parent_indices[parent] << 2) | std::uint32_t(child % 4);
    }

    // Each mixed parent takes its children's sum in child order and the largest summed
    // child (the first on a tie); it is summed when one of them is.
    __global__ void combine_kernel(std::size_t count,
                                   const std::uint32_t* parents,
                                   const CellOutput* children,
                                   const std::uint8_t* child_states,
                                   CellOutput* parent_cells,
                                   std::uint8_t* parent_states) {
      const std::size_t mixed = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (mixed >= count) return;
      CellOutput& parent = parent_cells[parents[mixed]];
      parent.weighted = c128{0.0, 0.0};
      parent.area_m2 = 0.0;
      bool summed = false;
      for (std::size_t child = 4 * mixed; child < 4 * mixed + 4; ++child) {
        if (child_states[child] != kSummed) continue;
        const CellOutput& output = children[child];
        parent.weighted += output.weighted;
        if (output.area_m2 > parent.area_m2) {
          parent.area_m2 = output.area_m2;
          parent.length_m = output.length_m;
          parent.exit_m = output.exit_m;
        }
        summed = true;
      }
      parent_states[parents[mixed]] = summed ? kSummed : kNotSummed;
    }

    // The summed bits of the pass's cells [begin, end) in the word from word_begin.
    __device__ std::uint32_t summed_bits(const std::uint32_t* summed,
                                         std::size_t word_begin,
                                         std::size_t begin,
                                         std::size_t end) {
      std::uint32_t bits = summed[word_begin / 32];
      if (word_begin < begin) bits &= ~0u << (begin - word_begin);
      if (end - word_begin < 32) bits &= (1u << (end - word_begin)) - 1u;
      return bits;
    }

    // A run of an entry's cells in one pass at least this long is summed by its whole warp.
    constexpr std::size_t kWarpSummedCells = 64;
    // Words of summed bits whose cells a warp loads at once.
    constexpr int kWarpSummedWords = 8;

    // One warp's summed cells of kWarpSummedWords words, packed in index order.
    struct SummedStage {
      static constexpr int kWarps = int(kThreadsPerBlock / 32);
      static constexpr int kCells = 32 * kWarpSummedWords;
      double real[kWarps][kCells];
      double imag[kWarps][kCells];
      double area_m2[kWarps][kCells];
      std::uint32_t cell[kWarps][kCells];
    };

    // Adds the summed cells [begin, end) of the pass to `total` in index order, with every
    // lane of the warp: per kWarpSummedWords words the lanes pack the summed cells' sums,
    // areas and indices in index order into the warp's stage, and every lane then makes
    // the same sequence of additions and comparisons over them that one thread makes over
    // the cells. The largest cell's length and exit are read once at the end. Every lane
    // returns the same total.
    __device__ Accumulator sum_run_by_warp(Accumulator total,
                                           std::size_t begin,
                                           std::size_t end,
                                           const CellOutput* cells,
                                           const std::uint32_t* summed,
                                           SummedStage& stage) {
      const unsigned lane = threadIdx.x % 32;
      const unsigned warp = threadIdx.x / 32;
      const std::uint32_t below = (1u << lane) - 1u;
      std::size_t best = end;
      for (std::size_t first_word = begin / 32 * 32; first_word < end;
           first_word += 32 * kWarpSummedWords) {
        int packed = 0;
#pragma unroll
        for (int word = 0; word < kWarpSummedWords; ++word) {
          const std::size_t word_begin = first_word + 32 * std::size_t(word);
          const std::uint32_t bits =
              word_begin < end ? summed_bits(summed, word_begin, begin, end) : 0u;
          if ((bits >> lane) & 1u) {
            const int slot = packed + __popc(bits & below);
            const CellOutput& output = cells[word_begin + lane];
            stage.real[warp][slot] = output.weighted.real();
            stage.imag[warp][slot] = output.weighted.imag();
            stage.area_m2[warp][slot] = output.area_m2;
            stage.cell[warp][slot] = std::uint32_t(word_begin + lane - first_word);
          }
          packed += __popc(bits);
        }
        __syncwarp();
        for (int slot = 0; slot < packed; ++slot) {
          total.weighted_sum += c128{stage.real[warp][slot], stage.imag[warp][slot]};
          if (stage.area_m2[warp][slot] > total.best_area_m2) {
            total.best_area_m2 = stage.area_m2[warp][slot];
            best = first_word + stage.cell[warp][slot];
          }
        }
        if (packed > 0) total.visible = 1;
        __syncwarp();
      }
      if (best != end) {
        total.best_length_m = cells[best].length_m;
        total.best_exit_m = cells[best].exit_m;
      }
      return total;
    }

    // Per entry, its summed cells of this pass in index order: their sum and the largest
    // of them (the first on a tie, as the host solver's max_element; congruent phase cells
    // tie exactly only because the plugin compiles without contraction, --fmad=false). One
    // thread per cell of the pass; the thread on an entry's first cell in the pass sums
    // that entry, so a pass costs its cells, not every entry of the block. A run of
    // kWarpSummedCells or more is summed by the thread's whole warp (sum_run_by_warp), in
    // the same order, so the launch does not wait on one thread loading a long run's cells
    // one at a time.
    __global__ void accumulate_kernel(const std::uint64_t* entry_ends,
                                      std::uint64_t first_cell,
                                      std::size_t count,
                                      const std::uint32_t* cell_entries,
                                      const CellOutput* cells,
                                      const std::uint32_t* summed,
                                      Accumulator* accumulators) {
      constexpr unsigned kAllLanes = 0xffffffffu;
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      const unsigned lane = threadIdx.x % 32;
      if (index - lane >= count) return;
      std::size_t entry = 0;
      std::size_t local_end = 0;
      bool first = false;
      if (index < count) {
        entry = cell_entries[index];
        first = index == 0 || cell_entries[index - 1] != entry;
      }
      if (first) {
        const std::uint64_t pass_end = first_cell + count;
        const std::uint64_t end = entry_ends[entry] < pass_end ? entry_ends[entry] : pass_end;
        local_end = std::size_t(end - first_cell);
      }
      const bool warp_summed = first && local_end - index >= kWarpSummedCells;
      if (first && !warp_summed) {
        Accumulator total = accumulators[entry];
        for (std::size_t word_begin = index / 32 * 32; word_begin < local_end; word_begin += 32) {
          for (std::uint32_t bits = summed_bits(summed, word_begin, index, local_end); bits != 0;
               bits &= bits - 1) {
            const CellOutput& output = cells[word_begin + std::size_t(__ffs(int(bits)) - 1)];
            total.weighted_sum += output.weighted;
            if (output.area_m2 > total.best_area_m2) {
              total.best_area_m2 = output.area_m2;
              total.best_length_m = output.length_m;
              total.best_exit_m = output.exit_m;
            }
            total.visible = 1;
          }
        }
        accumulators[entry] = total;
      }
      __shared__ SummedStage stage;
      for (unsigned pending = __ballot_sync(kAllLanes, warp_summed); pending != 0;
           pending &= pending - 1) {
        const int owner = __ffs(int(pending)) - 1;
        const std::size_t run_entry = __shfl_sync(kAllLanes, entry, owner);
        const Accumulator total = sum_run_by_warp(accumulators[run_entry],
                                                  __shfl_sync(kAllLanes, index, owner),
                                                  __shfl_sync(kAllLanes, local_end, owner),
                                                  cells,
                                                  summed,
                                                  stage);
        if (int(lane) == owner) accumulators[run_entry] = total;
      }
    }

    __device__ bool finite_vector(V3 value) {
      return isfinite(value.x) && isfinite(value.y) && isfinite(value.z);
    }

    // The path's velocity: the path length L = sum of |x_k - x_(k-1)| over the legs
    // radar -> x_1 .. x_N -> radar changes at dL/dt = sum_k v_k . (u_in,k - u_out,k), u the
    // unit leg directions and v_k the velocity of the material point under hit k, with the
    // radar held fixed (synthesis applies its motion). The carrier moves along the line of
    // sight to its exit point at dL/dt / 2.
    template <int MaxOrder>
    __device__ V3 path_velocity(const PosedFaces& faces,
                                const FaceSequence& sequence,
                                const PathHits<MaxOrder>& hits,
                                int order,
                                V3 radar_m) {
      double rate_m_s = 0.0;
      V3 previous_m = radar_m;
      for (int face = 0; face < order; ++face) {
        const V3 hit_m = hits.points_m[face];
        const V3 next_m = face + 1 < order ? hits.points_m[face + 1] : radar_m;
        const V3 incoming = sbr_math::unit(curf::subtract(hit_m, previous_m));
        const V3 outgoing = sbr_math::unit(curf::subtract(next_m, hit_m));
        rate_m_s += curf::dot(faces.velocity(sequence.faces[face], hit_m),
                              curf::subtract(incoming, outgoing));
        previous_m = hit_m;
      }
      const V3 line_of_sight = sbr_math::unit(curf::subtract(hits.points_m[order - 1], radar_m));
      return sbr_math::scale(line_of_sight, 0.5 * rate_m_s);
    }

    template <class Frame, int MaxOrder>
    __global__ void finalize_kernel(EvaluationInputs inputs,
                                    Frame frame,
                                    std::size_t entries,
                                    const double* entry_reference,
                                    const Accumulator* accumulators,
                                    DeviceSummary* summaries,
                                    Counters* counters) {
      const std::size_t entry = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (entry >= entries) return;
      const Accumulator total = accumulators[entry];
      const std::size_t row_index = entry / inputs.candidate_count;
      const std::size_t candidate = entry % inputs.candidate_count;
      const std::size_t slot =
          row_index * inputs.slot_stride +
          (inputs.candidate_slots ? inputs.candidate_slots[candidate] : candidate);
      SbrPathCarrier carrier{frame.unused_point(row_index), c128{0.0, 0.0}};
      [[maybe_unused]] V3 velocity_m_s{0.0, 0.0, 0.0};
      if (inputs.records) inputs.records[slot].found = 0;
      if (total.visible) {
        const SbrRow row = inputs.rows[row_index];
        const double length_m = total.best_length_m;
        const double k = wave_number(row.frequency_hz);
        // S = k / sqrt(4 pi) (L0^2 / 4) exp(-j k (L_ref - L0)) sum weighted.
        const c128 amplitude = k / sqrt(4.0 * curf::kPi) * (0.25 * length_m * length_m) *
                               po_detail::unit_phasor(-k * (entry_reference[entry] - length_m)) *
                               total.weighted_sum;
        const V3 equivalent_m = sbr_math::add(
            row.radar_m,
            sbr_math::scale(sbr_math::unit(curf::subtract(total.best_exit_m, row.radar_m)),
                            0.5 * length_m));
        if (!isfinite(amplitude.real()) || !isfinite(amplitude.imag()) || !isfinite(length_m) ||
            !finite_vector(total.best_exit_m) || !finite_vector(equivalent_m)) {
          atomicOr(&counters->flags.non_finite, 1);
        } else {
          carrier = {equivalent_m, amplitude};
          DeviceSummary& summary = summaries[row_index];
          atomicAdd(&summary.paths, 1ull);
          const unsigned long long bits =
              static_cast<unsigned long long>(__double_as_longlong(length_m));
          atomicMin(&summary.shortest_bits, bits);
          atomicMax(&summary.longest_bits, bits);
          if (inputs.records || Frame::kPosed) {
            SequenceGeometry<MaxOrder> geometry;
            PoSurface surfaces[MaxOrder];
            SbrRow unused_row;
            entry_geometry(inputs, frame, entry, geometry, surfaces, nullptr, unused_row);
            const PathHits<MaxOrder> hits =
                sbr_math::image_source_hits(geometry, total.best_exit_m);
            if constexpr (Frame::kPosed) {
              const FaceSequence sequence =
                  evaluated_sequence(frame, inputs.candidates[entry % inputs.candidate_count]);
              velocity_m_s = path_velocity(frame.faces(row_index),
                                           sequence,
                                           hits,
                                           geometry.order,
                                           row.radar_m);
              if (!finite_vector(velocity_m_s)) atomicOr(&counters->flags.non_finite, 1);
            }
            if (inputs.records) {
              SbrPathRecord& record = inputs.records[slot];
              record.found = 1;
              for (int face = 0; face < kMaxBounces; ++face)
                record.hit_points_m[face] =
                    face < geometry.order ? hits.points_m[face] : V3{0.0, 0.0, 0.0};
              record.path_length_m = length_m;
              record.exit_m = total.best_exit_m;
              record.equivalent_m = equivalent_m;
              record.amplitude = amplitude;
            }
          }
        }
      }
      inputs.slots[slot] = carrier;
      if constexpr (Frame::kPosed) inputs.velocities[slot] = velocity_m_s;
    }

    // With candidate_slots: every slot of every row unused before the candidates fill theirs.
    template <class Frame>
    __global__ void unused_slots_kernel(EvaluationInputs inputs, Frame frame) {
      const std::size_t slots = std::size_t(inputs.row_count) * inputs.slot_stride;
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= slots) return;
      const std::size_t row = index / inputs.slot_stride;
      inputs.slots[index] = {frame.unused_point(row), c128{0.0, 0.0}};
      if (inputs.records) inputs.records[index].found = 0;
      if constexpr (Frame::kPosed) inputs.velocities[index] = V3{0.0, 0.0, 0.0};
    }

    __global__ void reset_summaries_kernel(DeviceSummary* summaries, int rows) {
      const int row = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
      if (row < rows) summaries[row] = {0ull, ~0ull, 0ull};
    }

    // Grows a buffer to at least bytes.
    Status ensure(internal::DeviceBuffer& buffer, std::size_t bytes) {
      return buffer.reserve(std::max<std::size_t>(bytes, 1));
    }

    std::size_t scan_temporary_bytes(std::size_t entries) {
      std::size_t bytes = 0;
      cub::DeviceScan::InclusiveSum(nullptr,
                                    bytes,
                                    static_cast<const std::uint64_t*>(nullptr),
                                    static_cast<std::uint64_t*>(nullptr),
                                    static_cast<int>(std::max<std::size_t>(entries, 1)));
      return bytes;
    }

    std::size_t select_temporary_bytes(std::size_t entries) {
      std::size_t bytes = 0;
      cub::DeviceSelect::Flagged(nullptr,
                                 bytes,
                                 thrust::counting_iterator<std::uint32_t>(0),
                                 static_cast<const std::uint64_t*>(nullptr),
                                 static_cast<std::uint32_t*>(nullptr),
                                 static_cast<std::int32_t*>(nullptr),
                                 static_cast<int>(std::max<std::size_t>(entries, 1)));
      return bytes;
    }

    std::size_t mixed_select_temporary_bytes(std::size_t cells) {
      std::size_t bytes = 0;
      cub::DeviceSelect::Flagged(
          nullptr,
          bytes,
          thrust::counting_iterator<std::uint32_t>(0),
          thrust::make_transform_iterator(static_cast<const std::uint8_t*>(nullptr), IsMixed{}),
          static_cast<std::uint32_t*>(nullptr),
          static_cast<std::int32_t*>(nullptr),
          static_cast<int>(std::max<std::size_t>(cells, 1)));
      return bytes;
    }

    // The cells of one blockage level: the pass's own cells (level 0) or the children of
    // the previous level's mixed cells.
    struct LevelView {
      CellOutput* cells;
      std::uint32_t* entries;
      std::uint32_t* indices;
      std::uint8_t* states;
      std::size_t count;
    };

    // Cells of one launch at depth: their arithmetic, occlusion call and states, in
    // launches of at most cells_per_pass cells (the ray scratch). A pass's own cells
    // (depth 0) take their weighted sums after the occlusion call, for the summed cells
    // only (cell_kernel's DeferField, weigh_kernel), listed in the ray scratch, which the
    // occlusion call has read; refined cells take them in cell_kernel, since a
    // refinement group is too small to pay for the listing.
    template <class Frame>
    Status evaluate_cells(const EvaluationInputs& inputs,
                          const Frame& frame,
                          RayQueries& queries,
                          EvaluationScratch& scratch,
                          int depth,
                          const LevelView& level,
                          cudaStream_t stream) {
      const auto* entry_levels = static_cast<const std::int32_t*>(scratch.entry_levels.data());
      const auto* entry_reference = static_cast<const double*>(scratch.entry_reference.data());
      auto* rays = static_cast<RayRecord*>(scratch.rays.data());
      std::uint32_t* ray_frames =
          Frame::kPosed ? static_cast<std::uint32_t*>(scratch.ray_frames.data()) : nullptr;
      auto* blocked = static_cast<std::uint8_t*>(scratch.blocked.data());
      auto* counters = static_cast<Counters*>(scratch.counters.data());
      const int cell_rays = rays_per_cell(inputs.legs_per_cell, inputs.blockage_levels, depth);
      Status status = success();
      for (std::size_t first = 0; is_ok(status) && first < level.count;
           first += inputs.cells_per_pass) {
        const std::size_t count = std::min(inputs.cells_per_pass, level.count - first);
        const bool defer_field = depth == 0;
        for_max_order(inputs.legs_per_cell, [&](auto max_order) {
          constexpr int kMaxOrder = decltype(max_order)::value;
          const auto launch = [&](auto kernel) {
            kernel<<<block_count(count), kThreadsPerBlock, 0, stream>>>(inputs,
                                                                        frame,
                                                                        entry_levels,
                                                                        entry_reference,
                                                                        depth,
                                                                        count,
                                                                        level.entries + first,
                                                                        level.indices + first,
                                                                        level.cells + first,
                                                                        rays,
                                                                        ray_frames);
          };
          if (defer_field)
            launch(cell_kernel<Frame, kMaxOrder, true>);
          else
            launch(cell_kernel<Frame, kMaxOrder, false>);
        });
        status = launch_status();
        // Each cell's sets of legs (its centroid's, then each probe's) are traced in order
        // and stopped once classify_kernel's state of the cell is decided.
        if (is_ok(status))
          status = queries.occluded_sets_in_frames(
              reinterpret_cast<const Ray*>(rays),
              ray_frames,
              count,
              static_cast<unsigned>(inputs.legs_per_cell),
              static_cast<unsigned>(cell_rays / inputs.legs_per_cell),
              blocked,
              stream);
        auto* listed = defer_field ? reinterpret_cast<std::uint32_t*>(rays) : nullptr;
        if (is_ok(status) && defer_field)
          status = cuda_status(
              cudaMemsetAsync(&counters->listed_cells, 0, sizeof(counters->listed_cells), stream));
        if (is_ok(status)) {
          classify_kernel<<<block_count(count), kThreadsPerBlock, 0, stream>>>(inputs.legs_per_cell,
                                                                               cell_rays,
                                                                               count,
                                                                               level.cells + first,
                                                                               blocked,
                                                                               level.states + first,
                                                                               counters,
                                                                               listed);
          status = launch_status();
        }
        if (is_ok(status) && defer_field) {
          for_max_order(inputs.legs_per_cell, [&](auto max_order) {
            weigh_kernel<Frame, decltype(max_order)::value>
                <<<block_count(count), kThreadsPerBlock, 0, stream>>>(inputs,
                                                                      frame,
                                                                      entry_levels,
                                                                      entry_reference,
                                                                      depth,
                                                                      counters,
                                                                      listed,
                                                                      level.entries + first,
                                                                      level.indices + first,
                                                                      level.cells + first);
          });
          status = launch_status();
        }
      }
      return status;
    }

    // The mixed cells of a level, in order, into out; their number comes back to the host.
    Status compact_mixed(EvaluationScratch& scratch,
                         const LevelView& level,
                         std::uint32_t* out,
                         std::size_t& count,
                         cudaStream_t stream) {
      auto* mixed_count = static_cast<std::int32_t*>(scratch.mixed_count.data());
      std::size_t temporary_bytes = mixed_select_temporary_bytes(level.count);
      Status status = cuda_status(
          cub::DeviceSelect::Flagged(scratch.select_temporary.data(),
                                     temporary_bytes,
                                     thrust::counting_iterator<std::uint32_t>(0),
                                     thrust::make_transform_iterator(level.states, IsMixed{}),
                                     out,
                                     mixed_count,
                                     static_cast<int>(level.count),
                                     stream));
      std::int32_t host_count = 0;
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(&host_count,
                                             mixed_count,
                                             sizeof(host_count),
                                             cudaMemcpyDeviceToHost,
                                             stream));
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      count = static_cast<std::size_t>(host_count);
      return status;
    }

    // Replaces each of parents' mixed cells (mixed[0 .. mixed_count), indices into parents)
    // by the sum over its children at depth, themselves refined first. The mixed cells go
    // in groups of kRefinedCellsPerLevel / 4, each group's subtree to the end before the
    // next, so the level's scratch holds one group.
    template <class Frame>
    Status refine_level(const EvaluationInputs& inputs,
                        const Frame& frame,
                        RayQueries& queries,
                        EvaluationScratch& scratch,
                        const LevelView& parents,
                        const std::uint32_t* mixed,
                        std::size_t mixed_count,
                        int depth,
                        cudaStream_t stream) {
      EvaluationScratch::Level& level = scratch.levels[std::size_t(depth - 1)];
      constexpr std::size_t kGroup = kRefinedCellsPerLevel / 4;
      Status status = success();
      for (std::size_t first = 0; is_ok(status) && first < mixed_count; first += kGroup) {
        const std::size_t group = std::min(kGroup, mixed_count - first);
        const LevelView children{static_cast<CellOutput*>(level.cells.data()),
                                 static_cast<std::uint32_t*>(level.entries.data()),
                                 static_cast<std::uint32_t*>(level.indices.data()),
                                 static_cast<std::uint8_t*>(level.states.data()),
                                 4 * group};
        expand_kernel<<<block_count(children.count), kThreadsPerBlock, 0, stream>>>(
            children.count,
            mixed + first,
            parents.entries,
            parents.indices,
            children.entries,
            children.indices);
        status = launch_status();
        if (is_ok(status))
          status = evaluate_cells(inputs, frame, queries, scratch, depth, children, stream);
        // Cells at the last level carry no probes, so none of them is mixed.
        if (is_ok(status) && depth < inputs.blockage_levels) {
          auto* child_mixed = static_cast<std::uint32_t*>(level.mixed.data());
          std::size_t child_mixed_count = 0;
          status = compact_mixed(scratch, children, child_mixed, child_mixed_count, stream);
          if (is_ok(status) && child_mixed_count > 0)
            status = refine_level(inputs,
                                  frame,
                                  queries,
                                  scratch,
                                  children,
                                  child_mixed,
                                  child_mixed_count,
                                  depth + 1,
                                  stream);
        }
        if (is_ok(status)) {
          combine_kernel<<<block_count(group), kThreadsPerBlock, 0, stream>>>(group,
                                                                              mixed + first,
                                                                              children.cells,
                                                                              children.states,
                                                                              parents.cells,
                                                                              parents.states);
          status = launch_status();
        }
      }
      return status;
    }

    // Blockage refinement of one pass's cells: its mixed cells, refined level by level.
    template <class Frame>
    Status refine_blockage(const EvaluationInputs& inputs,
                           const Frame& frame,
                           RayQueries& queries,
                           EvaluationScratch& scratch,
                           const LevelView& pass,
                           cudaStream_t stream) {
      auto* mixed = static_cast<std::uint32_t*>(scratch.pass_mixed.data());
      std::size_t mixed_count = 0;
      Status status = compact_mixed(scratch, pass, mixed, mixed_count, stream);
      if (is_ok(status) && mixed_count > 0)
        status = refine_level(inputs, frame, queries, scratch, pass, mixed, mixed_count, 1, stream);
      return status;
    }

  }  // namespace

  std::size_t evaluation_scratch_bytes(std::size_t entries,
                                       std::size_t cells_per_pass,
                                       int legs_per_cell,
                                       int blockage_levels,
                                       bool posed) noexcept {
    const std::size_t entry_bytes = sizeof(std::uint64_t) + sizeof(std::uint64_t) +
                                    sizeof(std::int32_t) + sizeof(double) + sizeof(Accumulator) +
                                    sizeof(std::uint32_t);
    const std::size_t ray_bytes = sizeof(RayRecord) + 1 + (posed ? sizeof(std::uint32_t) : 0);
    const std::size_t cell_rays = std::size_t(rays_per_cell(legs_per_cell, blockage_levels, 0));
    // Per pass cell: its output, rays, summed bit, state, entry and index.
    std::size_t cell_bytes =
        sizeof(CellOutput) + cell_rays * ray_bytes + 2 + 2 * sizeof(std::uint32_t);
    std::size_t refinement_bytes = 0;
    if (blockage_levels > 0) {
      // Per pass cell a mixed-list entry; per level one group of children with their
      // entries, indices, states and mixed list; the compaction scratch over a pass or a group.
      cell_bytes += sizeof(std::uint32_t);
      refinement_bytes =
          std::size_t(blockage_levels) * kRefinedCellsPerLevel *
              (sizeof(CellOutput) + 3 * sizeof(std::uint32_t) + 1) +
          mixed_select_temporary_bytes(std::max(cells_per_pass, kRefinedCellsPerLevel)) +
          sizeof(std::int32_t);
    }
    // The scan and compaction scratch are a few bytes per entry; two more
    // entry bytes are ample.
    return entries * (entry_bytes + 2) + cells_per_pass * cell_bytes + refinement_bytes +
           sizeof(Counters) + (std::size_t{1} << 20);
  }

  template <class Frame>
  Status evaluate_candidates(const EvaluationInputs& inputs,
                             const Frame& frame,
                             RayQueries& queries,
                             EvaluationScratch& scratch,
                             cudaStream_t stream) {
    const std::size_t entries = std::size_t(inputs.row_count) * inputs.candidate_count;
    if (inputs.row_count <= 0) return success();
    if (entries > std::size_t(INT32_MAX))
      return failure(StatusCode::work_limit, "SBR: rows x candidates exceeds 2^31 - 1");
    const std::size_t legs =
        std::size_t(rays_per_cell(inputs.legs_per_cell, inputs.blockage_levels, 0));
    Status status = ensure(scratch.entry_cells, entries * sizeof(std::uint64_t));
    if (is_ok(status)) status = ensure(scratch.entry_ends, entries * sizeof(std::uint64_t));
    if (is_ok(status)) status = ensure(scratch.entry_levels, entries * sizeof(std::int32_t));
    if (is_ok(status)) status = ensure(scratch.entry_reference, entries * sizeof(double));
    if (is_ok(status)) status = ensure(scratch.accumulators, entries * sizeof(Accumulator));
    if (is_ok(status)) status = ensure(scratch.scan_temporary, scan_temporary_bytes(entries));
    if (is_ok(status)) status = ensure(scratch.active_entries, entries * sizeof(std::uint32_t));
    if (is_ok(status)) status = ensure(scratch.active_count, sizeof(std::int32_t));
    if (is_ok(status)) status = ensure(scratch.select_temporary, select_temporary_bytes(entries));
    if (is_ok(status)) status = ensure(scratch.cells, inputs.cells_per_pass * sizeof(CellOutput));
    if (is_ok(status))
      status = ensure(scratch.rays, inputs.cells_per_pass * legs * sizeof(RayRecord));
    if (is_ok(status) && Frame::kPosed)
      status = ensure(scratch.ray_frames, inputs.cells_per_pass * legs * sizeof(std::uint32_t));
    if (is_ok(status)) status = ensure(scratch.blocked, inputs.cells_per_pass * legs);
    if (is_ok(status)) status = ensure(scratch.states, inputs.cells_per_pass);
    if (is_ok(status) && inputs.blockage_levels > 0) {
      // The fixed refinement scratch (evaluation_scratch_bytes).
      status = ensure(scratch.select_temporary,
                      std::max(select_temporary_bytes(entries),
                               mixed_select_temporary_bytes(
                                   std::max(inputs.cells_per_pass, kRefinedCellsPerLevel))));
      if (is_ok(status)) status = ensure(scratch.mixed_count, sizeof(std::int32_t));
      if (is_ok(status))
        status = ensure(scratch.pass_mixed, inputs.cells_per_pass * sizeof(std::uint32_t));
      try {
        if (scratch.levels.size() < std::size_t(inputs.blockage_levels))
          scratch.levels.resize(std::size_t(inputs.blockage_levels));
      } catch (const std::bad_alloc&) {
        return failure(StatusCode::out_of_memory, "SBR: refinement scratch allocation failed");
      }
      for (int depth = 0; is_ok(status) && depth < inputs.blockage_levels; ++depth) {
        EvaluationScratch::Level& level = scratch.levels[std::size_t(depth)];
        status = ensure(level.cells, kRefinedCellsPerLevel * sizeof(CellOutput));
        if (is_ok(status))
          status = ensure(level.entries, kRefinedCellsPerLevel * sizeof(std::uint32_t));
        if (is_ok(status))
          status = ensure(level.indices, kRefinedCellsPerLevel * sizeof(std::uint32_t));
        if (is_ok(status)) status = ensure(level.states, kRefinedCellsPerLevel);
        if (is_ok(status))
          status = ensure(level.mixed, kRefinedCellsPerLevel * sizeof(std::uint32_t));
      }
    }
    if (is_ok(status))
      status = ensure(scratch.summed, (inputs.cells_per_pass + 31) / 32 * sizeof(std::uint32_t));
    if (is_ok(status))
      status = ensure(scratch.cell_entries, inputs.cells_per_pass * sizeof(std::uint32_t));
    if (is_ok(status))
      status = ensure(scratch.cell_indices, inputs.cells_per_pass * sizeof(std::uint32_t));
    if (is_ok(status))
      status = ensure(scratch.counters,
                      sizeof(Counters) + std::size_t(inputs.row_count) * sizeof(DeviceSummary));
    if (!is_ok(status)) return status;

    auto* counters = static_cast<Counters*>(scratch.counters.data());
    auto* summaries = reinterpret_cast<DeviceSummary*>(counters + 1);
    auto* entry_cells = static_cast<std::uint64_t*>(scratch.entry_cells.data());
    auto* entry_ends = static_cast<std::uint64_t*>(scratch.entry_ends.data());
    auto* entry_levels = static_cast<std::int32_t*>(scratch.entry_levels.data());
    auto* entry_reference = static_cast<double*>(scratch.entry_reference.data());
    auto* accumulators = static_cast<Accumulator*>(scratch.accumulators.data());
    status = cuda_status(cudaMemsetAsync(counters, 0, sizeof(Counters), stream));
    if (!is_ok(status)) return status;
    reset_summaries_kernel<<<block_count(std::size_t(inputs.row_count)),
                             kThreadsPerBlock,
                             0,
                             stream>>>(summaries, inputs.row_count);
    status = launch_status();
    if (is_ok(status) && inputs.candidate_slots != nullptr) {
      unused_slots_kernel<<<block_count(std::size_t(inputs.row_count) * inputs.slot_stride),
                            kThreadsPerBlock,
                            0,
                            stream>>>(inputs, frame);
      status = launch_status();
    }

    // 1-2: cell counts and their inclusive sum; the total comes back to size the passes.
    std::uint64_t cell_total = 0;
    if (is_ok(status) && entries > 0) {
      for_max_order(inputs.legs_per_cell, [&](auto max_order) {
        count_kernel<Frame, decltype(max_order)::value>
            <<<block_count(entries), kThreadsPerBlock, 0, stream>>>(inputs,
                                                                    frame,
                                                                    entries,
                                                                    entry_cells,
                                                                    entry_levels,
                                                                    entry_reference,
                                                                    accumulators,
                                                                    counters);
      });
      status = launch_status();
      std::size_t temporary_bytes = scan_temporary_bytes(entries);
      if (is_ok(status))
        status = cuda_status(cub::DeviceScan::InclusiveSum(scratch.scan_temporary.data(),
                                                           temporary_bytes,
                                                           entry_cells,
                                                           entry_ends,
                                                           static_cast<int>(entries),
                                                           stream));
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(&cell_total,
                                             entry_ends + (entries - 1),
                                             sizeof(cell_total),
                                             cudaMemcpyDeviceToHost,
                                             stream));
      // The entries with cells, in order, for the passes' selection.
      if (is_ok(status)) {
        temporary_bytes = select_temporary_bytes(entries);
        status = cuda_status(
            cub::DeviceSelect::Flagged(scratch.select_temporary.data(),
                                       temporary_bytes,
                                       thrust::counting_iterator<std::uint32_t>(0),
                                       entry_cells,
                                       static_cast<std::uint32_t*>(scratch.active_entries.data()),
                                       static_cast<std::int32_t*>(scratch.active_count.data()),
                                       static_cast<int>(entries),
                                       stream));
      }
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
    }

    // 3: cell passes, each with one occlusion call (and those of its refinement). The
    // cells of up to kSelectPasses passes are listed together, and each pass reads its
    // part. Their lists take entry_cells, which the scan and the compaction have read, when
    // it holds at least one pass (8 bytes per entry and per listed cell); else one pass's
    // lists take cell_entries and cell_indices.
    auto* cells = static_cast<CellOutput*>(scratch.cells.data());
    auto* states = static_cast<std::uint8_t*>(scratch.states.data());
    auto* summed = static_cast<std::uint32_t*>(scratch.summed.data());
    const std::uint64_t list_passes =
        std::clamp<std::uint64_t>(entries / inputs.cells_per_pass, 1, kSelectPasses);
    const std::uint64_t listed_cells = list_passes * inputs.cells_per_pass;
    const bool lists_in_entries = entries >= inputs.cells_per_pass;
    auto* list_entries = lists_in_entries
                             ? reinterpret_cast<std::uint32_t*>(entry_cells)
                             : static_cast<std::uint32_t*>(scratch.cell_entries.data());
    auto* list_indices = lists_in_entries
                             ? list_entries + listed_cells
                             : static_cast<std::uint32_t*>(scratch.cell_indices.data());
    for (std::uint64_t first = 0; is_ok(status) && first < cell_total;
         first += inputs.cells_per_pass) {
      const std::size_t count = static_cast<std::size_t>(
          std::min<std::uint64_t>(inputs.cells_per_pass, cell_total - first));
      const std::size_t listed_offset = static_cast<std::size_t>(first % listed_cells);
      if (listed_offset == 0) {
        const std::size_t listed_count =
            static_cast<std::size_t>(std::min(listed_cells, cell_total - first));
        for_max_order(inputs.legs_per_cell, [&](auto max_order) {
          select_kernel<Frame, decltype(max_order)::value>
              <<<block_count(listed_count), kThreadsPerBlock, 0, stream>>>(
                  inputs,
                  frame,
                  entry_ends,
                  entry_levels,
                  static_cast<const std::uint32_t*>(scratch.active_entries.data()),
                  static_cast<const std::int32_t*>(scratch.active_count.data()),
                  first,
                  listed_count,
                  list_entries,
                  list_indices);
        });
        status = launch_status();
      }
      std::uint32_t* cell_entries = list_entries + listed_offset;
      std::uint32_t* cell_indices = list_indices + listed_offset;
      const LevelView pass{cells, cell_entries, cell_indices, states, count};
      if (is_ok(status)) status = evaluate_cells(inputs, frame, queries, scratch, 0, pass, stream);
      if (is_ok(status) && inputs.blockage_levels > 0)
        status = refine_blockage(inputs, frame, queries, scratch, pass, stream);
      if (is_ok(status)) {
        summed_kernel<<<block_count(count), kThreadsPerBlock, 0, stream>>>(count, states, summed);
        status = launch_status();
      }
      if (is_ok(status)) {
        accumulate_kernel<<<block_count(count), kThreadsPerBlock, 0, stream>>>(entry_ends,
                                                                               first,
                                                                               count,
                                                                               cell_entries,
                                                                               cells,
                                                                               summed,
                                                                               accumulators);
        status = launch_status();
      }
    }

    // 4: carriers and summaries, then the flags.
    if (is_ok(status) && entries > 0) {
      for_max_order(inputs.legs_per_cell, [&](auto max_order) {
        finalize_kernel<Frame, decltype(max_order)::value>
            <<<block_count(entries), kThreadsPerBlock, 0, stream>>>(inputs,
                                                                    frame,
                                                                    entries,
                                                                    entry_reference,
                                                                    accumulators,
                                                                    summaries,
                                                                    counters);
      });
      status = launch_status();
    }
    Counters host_counters{};
    std::vector<DeviceSummary> host_summaries(static_cast<std::size_t>(inputs.row_count));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(&host_counters,
                                           counters,
                                           sizeof(Counters),
                                           cudaMemcpyDeviceToHost,
                                           stream));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(host_summaries.data(),
                                           summaries,
                                           host_summaries.size() * sizeof(DeviceSummary),
                                           cudaMemcpyDeviceToHost,
                                           stream));
    const Status synchronized = cuda_status(cudaStreamSynchronize(stream));
    if (!is_ok(status)) return status;
    if (!is_ok(synchronized)) return synchronized;
    if (host_counters.flags.work_limit)
      return failure(StatusCode::work_limit,
                     "SBR: an exit triangle needs more than 4^8 phase cells at this range; split "
                     "the mesh into smaller triangles");
    if (host_counters.flags.axis_parallel)
      return failure(
          StatusCode::invalid_argument,
          "SBR: a path's transmit or receive direction is parallel to up_direction (|u x d| <= "
          "1e-12), so the H/V antenna axes are undefined; the solver refuses such looks");
    if (host_counters.flags.non_finite)
      return failure(StatusCode::internal,
                     "SBR: a path evaluated to a non-finite amplitude or position");
    for (int row = 0; row < inputs.row_count; ++row) {
      const DeviceSummary& summary = host_summaries[std::size_t(row)];
      SbrRowSummary& out = inputs.summaries[row];
      out.paths = summary.paths;
      out.shortest_path_m = 0.0;
      out.longest_path_m = 0.0;
      if (summary.paths > 0) {
        std::memcpy(&out.shortest_path_m, &summary.shortest_bits, sizeof(double));
        std::memcpy(&out.longest_path_m, &summary.longest_bits, sizeof(double));
      }
    }
    return success();
  }

  template Status evaluate_candidates<MeshRowFrame>(const EvaluationInputs&,
                                                    const MeshRowFrame&,
                                                    RayQueries&,
                                                    EvaluationScratch&,
                                                    cudaStream_t);
  template Status evaluate_candidates<PosedRowFrame>(const EvaluationInputs&,
                                                     const PosedRowFrame&,
                                                     RayQueries&,
                                                     EvaluationScratch&,
                                                     cudaStream_t);

}  // namespace curf::complex_scene::sbr_detail
