// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The choppy sea surface over the cascade of periodic tiles, evaluated at Eulerian
 * query points on the GPU, and the exact FP64 modal sum that serves as its reference.
 *
 * A surface label a sits at (a + c D(a), z(a)), c the choppiness, with
 * z = mean_level_m + eta1(a) and, with second_order enabled, + eta_c(a) + o: the low-rank
 * second-order correction and its constant mean offset
 * (second_order/low_rank.hpp). D and eta1 sum every tile. Every field is periodic cubic
 * B-spline coefficients (sampling/periodic_spline.hpp), read with 4x4 taps on its tile's grid.
 * Point queries take their times on the device and may be band-limited.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/simulation/interfaces.hpp>
#include <limits>
#include <memory>
#include <vector>

#include "cascade/cascade_plan.hpp"
#include "evolution/tile_fields.hpp"
#include "second_order/low_rank.hpp"
#include "spectrum/sea_inputs.hpp"

namespace curf::ocean_surface {

  enum class SurfaceField : int {
    elevation,  // z of the surface at the query point (m), mean_level_m included
    slope_x,    // dz/dx of the displaced (Eulerian) surface at the query point
    slope_y,
    normal_x,  // unit upward normal of the displaced surface
    normal_y,
    normal_z,
    displacement_x,  // choppiness * D at the label a* that lands on the query point (m)
    displacement_y,
    velocity_u,  // orbital velocity at a* (m/s), current included once
    velocity_v,
    velocity_w,
    jacobian,  // det(I + choppiness * dD/da) at a*; <= 0 means the surface folds there
    // du/da_x + dv/da_y at a* (1/s): the label-space divergence of the orbital velocity, the
    // spectral field i k.u^ read like the others and not divided by the Jacobian; equal to
    // the Eulerian du/dx + dv/dy to first order in steepness.
    velocity_divergence,
  };
  inline constexpr int kSurfaceFieldCount = 13;

  struct SurfaceStatistics {
    std::uint64_t point_count;
    std::uint64_t folded_count;       // jacobian <= 0
    double max_inversion_residual_m;  // max |a* + choppiness * D(a*) - x|
  };

  // The second order of a surface; all zero when disabled.
  struct SecondOrderReport {
    bool enabled;
    int rank;              // terms per kernel
    int node_count;        // spectral nodes of the expansion
    double mean_offset_m;  // LowRankCorrection::mean_offset_m
  };

  // Calls on one SeaSurface must be serialized on one stream: the tile fields, the grouping,
  // label and correction buffers and the statistics buffer are shared by every call.
  class SeaSurface {
   public:
    SeaSurface();
    ~SeaSurface();
    SeaSurface(const SeaSurface&) = delete;
    SeaSurface& operator=(const SeaSurface&) = delete;

    // Plans the cascade (plan_cascade), builds h0 for each tile (tile_index = position in
    // the plan, coarsest 0) and one TileEvaluator per tile on the spline-prefiltered h0, and
    // allocates the tile fields the surface reads, on the current device; with
    // second_order enabled also the LowRankCorrection on every tile's unfiltered h0. Waits
    // on stream. work_limit when the tile evaluators and fields exceed device_budget_bytes,
    // or the correction's planned create peak exceeds what remains of it (checked before the
    // correction allocates); internal when the correction's eigen-solver fails.
    // Replaces any earlier state; on failure the surface is not created.
    Status create(const SeaParameters& parameters,
                  cudaStream_t stream,
                  std::size_t device_budget_bytes = std::numeric_limits<std::size_t>::max());
    const CascadePlan& plan() const noexcept;
    SecondOrderReport second_order_report() const noexcept;

    // Eulerian fields on a grid window at absolute time t_s (seconds since epoch_gps_ns).
    // Query point (iy, ix) is (grid.origin[0] + ix*grid.spacing[0],
    // grid.origin[1] + iy*grid.spacing[1]) in the scene frame, formed in FP64. Each field
    // whose bit (1u << int(SurfaceField)) is set in field_mask goes to
    // device_outputs[int(field)], ny*nx floats, [iy][ix]. The label a* solves
    // a + choppiness*D(a) = x by kInversionIterations undamped Newton steps from a0 = x; a
    // step where |J| < 1e-12 is skipped, and the residual shows it. A point's result
    // depends only on its FP64 position and the time, never on the window or the term
    // batch. The first request for a velocity or divergence field allocates those tile
    // fields, and with second_order a window larger than any before grows the per-point
    // label and correction buffers (cudaMalloc, which synchronizes the device).
    // statistics may be null; when set, the call waits on stream to fill it. Otherwise it
    // is asynchronous. invalid_argument for nx or ny <= 0, a nonfinite origin or spacing,
    // unknown mask bits, a null requested output, a nonfinite t_s, or before create.
    Status evaluate_grid(const GridSpec& grid,
                         double t_s,
                         std::uint32_t field_mask,
                         float* const* device_outputs,
                         SurfaceStatistics* statistics,
                         cudaStream_t stream);

    // Sizes evaluate_points for up to max_points points, max_times distinct times and the
    // fields of field_mask: the tile fields they read, the time grouping and, with
    // second_order, the per-point label and correction buffers. It may allocate and
    // synchronize, and a later call may grow the buffers. invalid_argument for a negative
    // count, unknown mask bits or before create.
    Status reserve_points(std::int64_t max_points,
                          std::int32_t max_times,
                          std::uint32_t field_mask,
                          cudaStream_t stream);

    // The same fields at N arbitrary points.
    // Contract:
    //  - device_points_xy holds 2*N doubles (x0, y0, x1, ...) in the scene frame,
    //    device_times_s M absolute times (seconds since epoch_gps_ns) and
    //    device_time_index N indices into them, all on the device.
    //  - Only modes with |k| < k_max_rad_m contribute (first order, displacement and the
    //    second-order correction with its mean offset), so the result is the surface of the
    //    band-limited spectrum; kUnlimitedBand_rad_m keeps every mode.
    //  - Points are grouped by time index on the device; each time evaluates the tiles once,
    //    and the grouping never changes a result.
    //  - A time index >= M, a nonfinite time or a nonfinite x or y gives NaN in every
    //    requested output of that point, which adds nothing to the statistics.
    //  - No allocation, copy or synchronization, so the call can be captured in a CUDA
    //    graph; statistics, when not null, still waits on stream.
    // Errors: invalid_argument for N or M < 0, M = 0 with N > 0, null inputs, k_max NaN or
    // <= 0, unknown mask bits, a null requested output, a field not reserved, or before
    // create; work_limit for N or M above reserve_points.
    Status evaluate_points(const double* device_points_xy,
                           std::int64_t point_count,
                           const double* device_times_s,
                           std::int32_t time_count,
                           const std::uint32_t* device_time_index,
                           double k_max_rad_m,
                           std::uint32_t field_mask,
                           float* const* device_outputs,
                           SurfaceStatistics* statistics,
                           cudaStream_t stream);
    // The same with field f of point p at device_outputs[f][p * output_stride], so the
    // fields can go straight to the columns of one [N, K] array. output_stride >= 1.
    Status evaluate_points(const double* device_points_xy,
                           std::int64_t point_count,
                           const double* device_times_s,
                           std::int32_t time_count,
                           const std::uint32_t* device_time_index,
                           double k_max_rad_m,
                           std::uint32_t field_mask,
                           float* const* device_outputs,
                           std::int64_t output_stride,
                           SurfaceStatistics* statistics,
                           cudaStream_t stream);

    // Device memory held: the tile evaluators, the tile fields, the low-rank correction with
    // its term batch, and the query buffers (the per-point label and correction buffers at
    // kCorrectionBytesPerPoint, the grouping at kGroupingBytesPerPoint per point and
    // kGroupingBytesPerTime per time).
    std::size_t device_bytes() const noexcept;

    // Device memory that evaluate_grid of point_count points (time_count 0), or
    // reserve_points(point_count, time_count, ...), would add to device_bytes() for
    // field_mask; saturates at SIZE_MAX. 0 before create.
    std::size_t growth_bytes(std::int64_t point_count,
                             std::int32_t time_count,
                             std::uint32_t field_mask,
                             bool grouped) const noexcept;

    // The low-rank expansion's checks; null when second_order is disabled.
    const LowRankDiagnostics* low_rank_diagnostics() const noexcept;

    // Device memory held while the second-order correction was created, its scratch (the
    // n^2 FP64 matrix) included: the bytes held before it plus its create peak. 0 when
    // second_order is disabled.
    std::size_t second_order_create_peak_bytes() const noexcept;

    // Per point with second_order: 2 label and 3 correction doubles.
    static constexpr std::size_t kCorrectionBytesPerPoint = 5 * sizeof(double);
    // Per point of evaluate_points: its position in the time grouping.
    static constexpr std::size_t kGroupingBytesPerPoint = sizeof(std::int64_t);
    // Per time of evaluate_points: the group bounds and fill cursor.
    static constexpr std::size_t kGroupingBytesPerTime = 2 * sizeof(unsigned long long);

    static constexpr int kInversionIterations =
        6;  // Includes the steep sea-state-9 convergence case

    // One tile's field buffers; fields[f] is null while TileField f is not stored, and
    // divergence while the velocity divergence is not.
    struct TileFieldStorage {
      float* stored = nullptr;      // every stored field but the velocities, N*N each
      float* velocities = nullptr;  // u, v, w, allocated on the first velocity request
      float* divergence = nullptr;  // allocated on the first divergence request
      float* fields[kTileFieldCount] = {};
    };

   private:
    void release() noexcept;
    // Allocates the tile fields that tile_field_mask (and divergence) need and lack.
    Status allocate_tile_fields(std::uint32_t tile_field_mask, bool divergence);
    // Evaluates every tile field in tile_field_mask at time on the tiles with k_lo < k_max.
    Status evaluate_tile_fields(const EvaluationTime& time,
                                double k_max_rad_m,
                                std::uint32_t tile_field_mask,
                                bool divergence,
                                cudaStream_t stream);
    Status reserve_grouping(std::int64_t point_count, std::int32_t time_count);
    Status reserve_corrections(std::int64_t point_count);
    // The tile fields that a request reads at the label.
    std::uint32_t tile_fields_for(std::uint32_t field_mask) const noexcept;
    // Whether field_mask reads z or grad z, which carry the second-order correction.
    bool needs_correction(std::uint32_t field_mask) const noexcept;

    bool created_ = false;
    SeaParameters parameters_{};
    CascadePlan plan_{};
    std::vector<std::unique_ptr<TileEvaluator>> evaluators_;
    std::vector<TileFieldStorage> tile_storage_;
    std::size_t tile_field_bytes_ = 0;
    std::unique_ptr<LowRankCorrection> low_rank_;  // null when second_order is disabled
    // Per point: its label, then the correction height and gradient.
    double* device_labels_ = nullptr;       // 2 doubles per point
    double* device_corrections_ = nullptr;  // height, d/dax, d/day per point
    std::int64_t correction_capacity_ = 0;
    std::size_t second_order_create_peak_bytes_ = 0;

    unsigned long long* device_statistics_ = nullptr;  // folded count, max residual bits
    // evaluate_points' time grouping: the input index of each point, grouped by time; per
    // time m the group's bounds (bounds[m], bounds[m + 1]) and a fill cursor.
    std::int64_t* device_grouped_points_ = nullptr;
    unsigned long long* device_group_bounds_ = nullptr;  // M + 1 bounds, then M cursors
    std::int64_t grouping_point_capacity_ = 0;
    std::int32_t grouping_time_capacity_ = 0;
    int launch_block_cap_ = 1;  // blocks that fill the device, for range launches
  };

}  // namespace curf::ocean_surface
