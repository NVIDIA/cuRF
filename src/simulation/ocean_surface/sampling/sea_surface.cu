// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SeaSurface: per time, every tile's fields once (cuFFT) as cubic B-spline
 * coefficients; then one thread per query point inverts a + c D(a) = x by Newton steps and
 * evaluates the fields, the normal and the Jacobian at the label a*. With second order, a
 * label pass first writes each point's a*, the low-rank correction is evaluated there, and
 * the query adds it to z and grad z. Point queries group their points by time index on the
 * device, so the host never reads a time, an index or a group size.
 *
 * Each point is computed alone in FP64 from its own position and the tile fields, so a
 * result never depends on the window, the batch or the time grouping. Statistics use an
 * exact integer count and a maximum, both independent of the order of the atomics.
 */
#include <math_constants.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "cascade/initial_spectrum.hpp"
#include "choppy/surface_geometry.hpp"
#include "sampling/periodic_spline.hpp"
#include "sampling/sea_surface.hpp"

namespace curf::ocean_surface {
  namespace {

    constexpr int kThreadsPerBlock = 256;
    constexpr int kWarpSize = 32;
    constexpr int kMaxCascadeTiles = 4;             // plan_cascade allows 1 to 4 tiles
    constexpr int kResidentBlocksPerProcessor = 8;  // of kThreadsPerBlock, for range launches
    constexpr std::uint32_t kAllTileFieldsMask = (1u << kTileFieldCount) - 1u;
    // The label reads the TileFields and, in one more slot, the velocity divergence.
    constexpr int kDivergenceSlot = kTileFieldCount;
    constexpr int kLabelFieldCount = kTileFieldCount + 1;

    constexpr double kSingularJacobian = 1e-12;

    constexpr std::uint32_t kAllSurfaceFieldsMask = (1u << kSurfaceFieldCount) - 1u;

    constexpr std::uint32_t tile_bit(TileField field) { return 1u << static_cast<int>(field); }

    constexpr std::uint32_t surface_bit(SurfaceField field) {
      return 1u << static_cast<int>(field);
    }

    constexpr std::uint32_t kDisplacementBits =
        tile_bit(TileField::displacement_x) | tile_bit(TileField::displacement_y);
    constexpr std::uint32_t kDisplacementGradientBits = tile_bit(TileField::displacement_xx) |
                                                        tile_bit(TileField::displacement_yy) |
                                                        tile_bit(TileField::displacement_xy);
    constexpr std::uint32_t kVelocityBits = tile_bit(TileField::velocity_u) |
                                            tile_bit(TileField::velocity_v) |
                                            tile_bit(TileField::velocity_w);
    constexpr std::uint32_t kHessianBits = tile_bit(TileField::elevation_xx) |
                                           tile_bit(TileField::elevation_yy) |
                                           tile_bit(TileField::elevation_xy);
    constexpr std::uint32_t kDivergenceLabelBit = 1u << kDivergenceSlot;
    constexpr std::uint32_t kOrientationOutputBits =
        surface_bit(SurfaceField::slope_x) | surface_bit(SurfaceField::slope_y) |
        surface_bit(SurfaceField::normal_x) | surface_bit(SurfaceField::normal_y) |
        surface_bit(SurfaceField::normal_z) | surface_bit(SurfaceField::jacobian);
    // The outputs that read z or grad z, and so the second-order correction.
    constexpr std::uint32_t kCorrectedOutputBits =
        surface_bit(SurfaceField::elevation) | kOrientationOutputBits;

    enum StatisticsSlot : int { kFoldedCount = 0, kResidualBits = 1, kStatisticsSlotCount = 2 };

    struct TileView {
      const float* fields[kLabelFieldCount];  // n*n coefficients each, [jy][ix]
      std::uint32_t field_mask;               // the label fields read on this tile
      int n;
      double nodes_per_m;  // N / L
    };

    struct QueryArguments {
      // The tiles with a mode below the band limit, in plan order.
      TileView tiles[kMaxCascadeTiles];
      int tile_count;
      double choppiness;
      double mean_level_m;
      double current_mps[2];
      // Second order: labels and corrections (height, gradient) per position, set for a query
      // that reads z or grad z, and the corrections' constant offset on the device.
      const double* labels;
      const double* corrections;
      const double* correction_offset_m;

      // Positions first .. first + count - 1: first = 0 and count = point_count, or, when
      // group_bounds is set, group_bounds[0] and group_bounds[1] - group_bounds[0].
      std::int64_t point_count;
      const unsigned long long* group_bounds;
      // Points mode when points_xy is set: position g is point q = grouped_points[g], at
      // points_xy[2 q], and writes output row q.
      const double* points_xy;
      const std::int64_t* grouped_points;
      // Grid mode otherwise: position g is (iy, ix) = (g / nx, g % nx).
      double origin_m[2];
      double spacing_m[2];
      std::int64_t nx;

      std::uint32_t label_fields;  // label fields read at the label
      std::uint32_t output_fields;
      float* outputs[kSurfaceFieldCount];
      std::int64_t output_stride;      // field f of output row q at outputs[f][q * stride]
      unsigned long long* statistics;  // null when not requested
    };

    // The positions of a range launch: [0, point_count), or a group's bounds on the device.
    __device__ void query_range(const QueryArguments& args,
                                std::int64_t& first,
                                std::int64_t& count) {
      first = 0;
      count = args.point_count;
      if (args.group_bounds != nullptr) {
        first = static_cast<std::int64_t>(args.group_bounds[0]);
        count = static_cast<std::int64_t>(args.group_bounds[1]) - first;
      }
    }

    __device__ std::int64_t grid_stride() {
      return static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    }

    __device__ std::int64_t thread_slot() {
      return static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    }

    // Sum over tiles, in plan order, of each field in field_mask at label (ax, ay).
    __device__ void sum_tile_fields(const QueryArguments& args,
                                    double ax_m,
                                    double ay_m,
                                    std::uint32_t field_mask,
                                    double (&values)[kLabelFieldCount]) {
#pragma unroll
      for (int field = 0; field < kLabelFieldCount; ++field) values[field] = 0.0;
#pragma unroll
      for (int tile = 0; tile < kMaxCascadeTiles; ++tile) {
        if (tile >= args.tile_count) break;
        const TileView& view = args.tiles[tile];
        const AxisTaps x_taps = periodic_axis_taps(ax_m, view.nodes_per_m, view.n);
        const AxisTaps y_taps = periodic_axis_taps(ay_m, view.nodes_per_m, view.n);
        const std::uint32_t tile_mask = field_mask & view.field_mask;
#pragma unroll
        for (int field = 0; field < kLabelFieldCount; ++field) {
          if ((tile_mask & (1u << field)) != 0)
            values[field] += interpolate_periodic(view.fields[field], view.n, x_taps, y_taps);
        }
      }
    }

    // max over the warp of a nonnegative double, as its bit pattern (monotonic for x >= 0).
    __device__ unsigned long long warp_max_bits(unsigned long long bits) {
      for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
        const unsigned long long other = __shfl_down_sync(0xffffffffu, bits, offset);
        bits = other > bits ? other : bits;
      }
      return bits;
    }

    __device__ unsigned int warp_sum(unsigned int count) {
      for (int offset = kWarpSize / 2; offset > 0; offset /= 2)
        count += __shfl_down_sync(0xffffffffu, count, offset);
      return count;
    }

    __device__ void store(const QueryArguments& args,
                          SurfaceField field,
                          std::int64_t row,
                          double value) {
      const int slot = static_cast<int>(field);
      if ((args.output_fields & (1u << slot)) != 0)
        args.outputs[slot][row * args.output_stride] = static_cast<float>(value);
    }

    // NaN in every requested output of one row.
    __device__ void store_nan_row(std::uint32_t output_fields,
                                  float* const (&outputs)[kSurfaceFieldCount],
                                  std::int64_t output_stride,
                                  std::int64_t row) {
#pragma unroll
      for (int field = 0; field < kSurfaceFieldCount; ++field) {
        if ((output_fields & (1u << field)) != 0)
          outputs[field][row * output_stride] = CUDART_NAN_F;
      }
    }

    // The label solving a + c D(a) = x: Newton steps from a0 = x with the Jacobian
    // I + c dD/da of the spline-read displacement, undamped. A step where |J| is below
    // kSingularJacobian is skipped, so no NaN arises. With c = 0, a* = x exactly.
    __device__ void invert_label(const QueryArguments& args,
                                 double x_m,
                                 double y_m,
                                 double& ax_m,
                                 double& ay_m) {
      ax_m = x_m;
      ay_m = y_m;
      if (args.choppiness == 0.0) return;
      const double c = args.choppiness;
      double values[kLabelFieldCount];
      for (int step = 0; step < SeaSurface::kInversionIterations; ++step) {
        sum_tile_fields(args, ax_m, ay_m, kDisplacementBits | kDisplacementGradientBits, values);
        const double residual_x_m =
            ax_m + c * values[static_cast<int>(TileField::displacement_x)] - x_m;
        const double residual_y_m =
            ay_m + c * values[static_cast<int>(TileField::displacement_y)] - y_m;
        const double stretch_x = 1.0 + c * values[static_cast<int>(TileField::displacement_xx)];
        const double stretch_y = 1.0 + c * values[static_cast<int>(TileField::displacement_yy)];
        const double shear = c * values[static_cast<int>(TileField::displacement_xy)];
        const double jacobian = stretch_x * stretch_y - shear * shear;
        // A singular Jacobian keeps the label; the reported residual then shows it.
        if (::fabs(jacobian) < kSingularJacobian) continue;
        ax_m -= (stretch_y * residual_x_m - shear * residual_y_m) / jacobian;
        ay_m -= (stretch_x * residual_y_m - shear * residual_x_m) / jacobian;
      }
    }

    // The output row and scene position of query position `position`.
    __device__ std::int64_t query_position(const QueryArguments& args,
                                           std::int64_t position,
                                           double& x_m,
                                           double& y_m) {
      if (args.points_xy != nullptr) {
        const std::int64_t row = args.grouped_points[position];
        x_m = args.points_xy[2 * row];
        y_m = args.points_xy[2 * row + 1];
        return row;
      }
      const std::int64_t iy = position / args.nx;
      const std::int64_t ix = position - iy * args.nx;
      x_m = args.origin_m[0] + static_cast<double>(ix) * args.spacing_m[0];
      y_m = args.origin_m[1] + static_cast<double>(iy) * args.spacing_m[1];
      return position;
    }

    // Second order: the label of each query position (NaN for a nonfinite point), for the
    // correction.
    __global__ void label_kernel(QueryArguments args, double* labels) {
      std::int64_t first = 0;
      std::int64_t count = 0;
      query_range(args, first, count);
      for (std::int64_t slot = thread_slot(); slot < count; slot += grid_stride()) {
        const std::int64_t position = first + slot;
        double x_m = 0.0;
        double y_m = 0.0;
        query_position(args, position, x_m, y_m);
        double ax_m = CUDART_NAN;
        double ay_m = CUDART_NAN;
        if (::isfinite(x_m) && ::isfinite(y_m)) invert_label(args, x_m, y_m, ax_m, ay_m);
        labels[2 * position] = ax_m;
        labels[2 * position + 1] = ay_m;
      }
    }

    // One query position: every requested field, and its share of the statistics.
    __device__ void query_point(const QueryArguments& args,
                                std::int64_t position,
                                unsigned int& folded,
                                unsigned long long& residual_bits) {
      double x_m = 0.0;
      double y_m = 0.0;
      const std::int64_t row = query_position(args, position, x_m, y_m);
      if (!::isfinite(x_m) || !::isfinite(y_m)) {
        // A nonfinite point gets NaN in every output and no statistics.
        store_nan_row(args.output_fields, args.outputs, args.output_stride, row);
        return;
      }

      double ax_m = 0.0;
      double ay_m = 0.0;
      if (args.labels != nullptr) {
        ax_m = args.labels[2 * position];
        ay_m = args.labels[2 * position + 1];
      } else {
        invert_label(args, x_m, y_m, ax_m, ay_m);
      }

      double values[kLabelFieldCount];
      sum_tile_fields(args, ax_m, ay_m, args.label_fields, values);
      const double displacement_x_m =
          args.choppiness * values[static_cast<int>(TileField::displacement_x)];
      const double displacement_y_m =
          args.choppiness * values[static_cast<int>(TileField::displacement_y)];
      // z = mean + eta1, and with second order + o + eta_c; grad z likewise.
      LabelGradients gradients{};
      gradients.height_x = values[static_cast<int>(TileField::slope_x)];
      gradients.height_y = values[static_cast<int>(TileField::slope_y)];
      double height_m = args.mean_level_m + values[static_cast<int>(TileField::elevation)];
      if (args.corrections != nullptr) {
        const double* correction = args.corrections + 3 * position;
        height_m += *args.correction_offset_m + correction[0];
        gradients.height_x += correction[1];
        gradients.height_y += correction[2];
      }
      gradients.displacement_xx = values[static_cast<int>(TileField::displacement_xx)];
      gradients.displacement_yy = values[static_cast<int>(TileField::displacement_yy)];
      gradients.displacement_xy = values[static_cast<int>(TileField::displacement_xy)];
      const SurfaceOrientation orientation = surface_orientation(args.choppiness, gradients);

      // Every tile's u and v carry the current; the sum keeps it once, and with no tile
      // below the band limit it is the current alone.
      const double repeated_current = static_cast<double>(args.tile_count - 1);
      store(args, SurfaceField::elevation, row, height_m);
      store(args, SurfaceField::slope_x, row, orientation.slope[0]);
      store(args, SurfaceField::slope_y, row, orientation.slope[1]);
      store(args, SurfaceField::normal_x, row, orientation.normal[0]);
      store(args, SurfaceField::normal_y, row, orientation.normal[1]);
      store(args, SurfaceField::normal_z, row, orientation.normal[2]);
      store(args, SurfaceField::displacement_x, row, displacement_x_m);
      store(args, SurfaceField::displacement_y, row, displacement_y_m);
      store(
          args,
          SurfaceField::velocity_u,
          row,
          values[static_cast<int>(TileField::velocity_u)] - repeated_current * args.current_mps[0]);
      store(
          args,
          SurfaceField::velocity_v,
          row,
          values[static_cast<int>(TileField::velocity_v)] - repeated_current * args.current_mps[1]);
      store(args, SurfaceField::velocity_w, row, values[static_cast<int>(TileField::velocity_w)]);
      store(args, SurfaceField::jacobian, row, orientation.jacobian);
      store(args, SurfaceField::velocity_divergence, row, values[kDivergenceSlot]);

      if (args.statistics != nullptr) {
        folded += orientation.jacobian <= 0.0 ? 1u : 0u;
        const double residual_m =
            ::hypot(ax_m + displacement_x_m - x_m, ay_m + displacement_y_m - y_m);
        const unsigned long long bits =
            static_cast<unsigned long long>(__double_as_longlong(residual_m));
        residual_bits = bits > residual_bits ? bits : residual_bits;
      }
    }

    // A grid-stride loop over the query positions. Every thread of a block reaches the warp
    // reductions.
    __global__ void surface_query_kernel(QueryArguments args) {
      std::int64_t first = 0;
      std::int64_t count = 0;
      query_range(args, first, count);
      unsigned int folded = 0;
      unsigned long long residual_bits = 0;
      for (std::int64_t slot = thread_slot(); slot < count; slot += grid_stride())
        query_point(args, first + slot, folded, residual_bits);

      if (args.statistics == nullptr) return;
      folded = warp_sum(folded);
      residual_bits = warp_max_bits(residual_bits);
      if (threadIdx.x % kWarpSize == 0) {
        if (folded != 0) atomicAdd(&args.statistics[kFoldedCount], folded);
        if (residual_bits != 0) atomicMax(&args.statistics[kResidualBits], residual_bits);
      }
    }

    // The time grouping of evaluate_points: bounds[0 .. M] then cursors[0 .. M - 1].
    struct GroupArguments {
      const std::uint32_t* time_index;
      const double* times_s;
      std::int64_t point_count;
      std::int32_t time_count;
      unsigned long long* bounds;
      std::int64_t* grouped_points;
      // A point with no valid time gets a NaN row here.
      std::uint32_t output_fields;
      float* outputs[kSurfaceFieldCount];
      std::int64_t output_stride;
    };

    // The point's time index when it names a finite time of the table, otherwise -1.
    __device__ std::int64_t valid_time_index(const GroupArguments& args, std::int64_t point) {
      const std::uint32_t index = args.time_index[point];
      if (index >= static_cast<std::uint32_t>(args.time_count)) return -1;
      return ::isfinite(args.times_s[index]) ? static_cast<std::int64_t>(index) : -1;
    }

    // Counts each time's points into bounds[m + 1] (zeroed before); the others get NaN rows.
    __global__ void count_groups_kernel(GroupArguments args) {
      for (std::int64_t point = thread_slot(); point < args.point_count; point += grid_stride()) {
        const std::int64_t index = valid_time_index(args, point);
        if (index >= 0)
          atomicAdd(&args.bounds[index + 1], 1ull);
        else
          store_nan_row(args.output_fields, args.outputs, args.output_stride, point);
      }
    }

    // One thread: the counts become bounds by a running sum, and each cursor starts at its
    // group's first position.
    __global__ void group_bounds_kernel(GroupArguments args) {
      unsigned long long* cursors = args.bounds + args.time_count + 1;
      for (std::int32_t time = 0; time < args.time_count; ++time) {
        args.bounds[time + 1] += args.bounds[time];
        cursors[time] = args.bounds[time];
      }
    }

    // Each point with a valid time takes a position in its group. The order within a group
    // follows the atomics; no result depends on it.
    __global__ void fill_groups_kernel(GroupArguments args) {
      unsigned long long* cursors = args.bounds + args.time_count + 1;
      for (std::int64_t point = thread_slot(); point < args.point_count; point += grid_stride()) {
        const std::int64_t index = valid_time_index(args, point);
        if (index < 0) continue;
        const unsigned long long position = atomicAdd(&cursors[index], 1ull);
        args.grouped_points[position] = point;
      }
    }

    unsigned int block_count(std::int64_t thread_count) {
      return static_cast<unsigned int>((thread_count + kThreadsPerBlock - 1) / kThreadsPerBlock);
    }

    // invalid_argument unless the mask is known and every requested output is set.
    Status check_outputs(std::uint32_t field_mask, float* const* device_outputs) {
      if ((field_mask & ~kAllSurfaceFieldsMask) != 0)
        return invalid("sea surface: unknown surface field in mask");
      if (field_mask == 0) return success();
      if (device_outputs == nullptr) return invalid("sea surface: device_outputs must not be null");
      for (int field = 0; field < kSurfaceFieldCount; ++field) {
        if ((field_mask & (1u << field)) != 0 && device_outputs[field] == nullptr)
          return invalid("sea surface: a requested surface field has a null output");
      }
      return success();
    }

    bool needs_divergence(std::uint32_t field_mask) {
      return (field_mask & surface_bit(SurfaceField::velocity_divergence)) != 0;
    }

    constexpr std::size_t kMaxBytes = std::numeric_limits<std::size_t>::max();

    // count * element_bytes, or kMaxBytes when it overflows.
    std::size_t saturating_bytes(std::int64_t count, std::size_t element_bytes) {
      if (count <= 0) return 0;
      const std::size_t elements = static_cast<std::size_t>(count);
      return elements > kMaxBytes / element_bytes ? kMaxBytes : elements * element_bytes;
    }

    std::size_t saturating_sum(std::size_t first, std::size_t second) {
      return first > kMaxBytes - second ? kMaxBytes : first + second;
    }

  }  // namespace

  SeaSurface::SeaSurface() = default;

  SeaSurface::~SeaSurface() { release(); }

  const CascadePlan& SeaSurface::plan() const noexcept { return plan_; }

  SecondOrderReport SeaSurface::second_order_report() const noexcept {
    if (low_rank_ == nullptr) return {false, 0, 0, 0.0};
    const LowRankDiagnostics& diagnostics = low_rank_->diagnostics();
    return {true, diagnostics.rank, diagnostics.node_count, low_rank_->mean_offset_m()};
  }

  const LowRankDiagnostics* SeaSurface::low_rank_diagnostics() const noexcept {
    return low_rank_ == nullptr ? nullptr : &low_rank_->diagnostics();
  }

  std::size_t SeaSurface::second_order_create_peak_bytes() const noexcept {
    return second_order_create_peak_bytes_;
  }

  void SeaSurface::release() noexcept {
    evaluators_.clear();
    for (TileFieldStorage& storage : tile_storage_) {
      cudaFree(storage.stored);
      cudaFree(storage.velocities);
      cudaFree(storage.divergence);
    }
    tile_storage_.clear();
    tile_field_bytes_ = 0;
    low_rank_.reset();
    second_order_create_peak_bytes_ = 0;
    cudaFree(device_labels_);
    device_labels_ = nullptr;
    cudaFree(device_corrections_);
    device_corrections_ = nullptr;
    correction_capacity_ = 0;
    cudaFree(device_statistics_);
    device_statistics_ = nullptr;
    cudaFree(device_grouped_points_);
    device_grouped_points_ = nullptr;
    cudaFree(device_group_bounds_);
    device_group_bounds_ = nullptr;
    grouping_point_capacity_ = 0;
    grouping_time_capacity_ = 0;
    launch_block_cap_ = 1;
    parameters_ = SeaParameters{};
    plan_ = CascadePlan{};
    created_ = false;
  }

  std::size_t SeaSurface::device_bytes() const noexcept {
    std::size_t bytes = tile_field_bytes_;
    for (const std::unique_ptr<TileEvaluator>& evaluator : evaluators_)
      bytes += evaluator->device_bytes();
    if (low_rank_ != nullptr) bytes += low_rank_->device_bytes();
    bytes += static_cast<std::size_t>(correction_capacity_) * kCorrectionBytesPerPoint;
    if (device_statistics_ != nullptr) bytes += kStatisticsSlotCount * sizeof(unsigned long long);
    bytes += static_cast<std::size_t>(grouping_point_capacity_) * kGroupingBytesPerPoint;
    if (device_group_bounds_ != nullptr)
      bytes += (static_cast<std::size_t>(grouping_time_capacity_) + 1) * kGroupingBytesPerTime;
    return bytes;
  }

  std::size_t SeaSurface::growth_bytes(std::int64_t point_count,
                                       std::int32_t time_count,
                                       std::uint32_t field_mask,
                                       bool grouped) const noexcept {
    if (!created_) return 0;
    std::size_t bytes = 0;
    const std::uint32_t tile_fields = tile_fields_for(field_mask);
    for (std::size_t tile = 0; tile < tile_storage_.size(); ++tile) {
      const std::size_t field_bytes =
          static_cast<std::size_t>(plan_.tiles[tile].n) * plan_.tiles[tile].n * sizeof(float);
      if ((tile_fields & kVelocityBits) != 0 && tile_storage_[tile].velocities == nullptr)
        bytes += 3 * field_bytes;
      if (needs_divergence(field_mask) && tile_storage_[tile].divergence == nullptr)
        bytes += field_bytes;
    }
    if (needs_correction(field_mask) && point_count > correction_capacity_)
      bytes = saturating_sum(
          bytes,
          saturating_bytes(point_count - correction_capacity_, kCorrectionBytesPerPoint));
    if (!grouped) return bytes;
    if (point_count > grouping_point_capacity_)
      bytes = saturating_sum(
          bytes,
          saturating_bytes(point_count - grouping_point_capacity_, kGroupingBytesPerPoint));
    if (device_group_bounds_ == nullptr || time_count > grouping_time_capacity_) {
      const std::int64_t held_times =
          device_group_bounds_ == nullptr ? 0 : std::int64_t{grouping_time_capacity_} + 1;
      bytes = saturating_sum(
          bytes,
          saturating_bytes(std::int64_t{time_count} + 1 - held_times, kGroupingBytesPerTime));
    }
    return bytes;
  }

  Status SeaSurface::create(const SeaParameters& parameters,
                            cudaStream_t stream,
                            std::size_t device_budget_bytes) {
    release();
    CascadePlan plan{};
    Status status = plan_cascade(parameters, plan);
    if (!is_ok(status)) return status;
    if (plan.tiles.size() > static_cast<std::size_t>(kMaxCascadeTiles))
      return invalid("sea surface: the plan has more than 4 tiles");

    // Range launches fill the device and loop over a range the host does not see.
    int device = 0;
    int processors = 0;
    status = cuda_status(cudaGetDevice(&device));
    if (is_ok(status))
      status =
          cuda_status(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device));
    if (!is_ok(status)) return status;

    // Stored at create: elevation .. displacement_xy. The velocities and the divergence are
    // allocated on their first request; the elevation Hessian is not read.
    const bool second_order = parameters.second_order.enabled;
    std::vector<std::vector<std::complex<double>>> unfiltered_h0;
    const std::uint32_t stored_fields = kAllTileFieldsMask & ~kVelocityBits & ~kHessianBits;
    std::vector<std::complex<double>> h0;
    for (std::size_t tile = 0; tile < plan.tiles.size() && is_ok(status); ++tile) {
      const TileBand& band = plan.tiles[tile];
      status = initial_spectrum(parameters, band, static_cast<int>(tile), h0);
      if (!is_ok(status)) break;
      // The correction takes every tile's unfiltered h0.
      if (second_order) unfiltered_h0.push_back(h0);
      // The evaluator's fields are then B-spline coefficients.
      evaluators_.push_back(std::make_unique<TileEvaluator>());
      status = evaluators_.back()->create(parameters,
                                          band,
                                          spline_prefiltered_spectrum(band, h0),
                                          stream);
      if (!is_ok(status)) break;

      const std::size_t field_points = static_cast<std::size_t>(band.n) * band.n;
      const std::size_t bytes =
          static_cast<std::size_t>(std::popcount(stored_fields)) * field_points * sizeof(float);
      tile_storage_.emplace_back();
      TileFieldStorage& storage = tile_storage_.back();
      status = cuda_status(cudaMalloc(reinterpret_cast<void**>(&storage.stored), bytes));
      if (!is_ok(status)) break;
      tile_field_bytes_ += bytes;
      std::size_t slot = 0;
      for (int field = 0; field < kTileFieldCount; ++field) {
        if ((stored_fields & (1u << field)) != 0)
          storage.fields[field] = storage.stored + slot++ * field_points;
      }
    }
    if (is_ok(status) && second_order) {
      // What is held now, the tile evaluators and fields, stays held through its create.
      const std::size_t held_bytes = device_bytes();
      second_order_create_peak_bytes_ = held_bytes;
      low_rank_ = std::make_unique<LowRankCorrection>();
      if (held_bytes > device_budget_bytes)
        status = failure(StatusCode::work_limit,
                         "sea surface: the tile fields exceed the device budget");
      else
        status = low_rank_->create(parameters,
                                   plan,
                                   unfiltered_h0,
                                   stream,
                                   device_budget_bytes - held_bytes);
      if (is_ok(status))
        second_order_create_peak_bytes_ += low_rank_->diagnostics().create_peak_device_bytes;
    }
    if (is_ok(status))
      status = cuda_status(cudaMalloc(reinterpret_cast<void**>(&device_statistics_),
                                      kStatisticsSlotCount * sizeof(unsigned long long)));
    if (!is_ok(status)) {
      release();
      return status;
    }

    parameters_ = parameters;
    plan_ = std::move(plan);
    launch_block_cap_ = std::max(1, processors * kResidentBlocksPerProcessor);
    created_ = true;
    return success();
  }

  std::uint32_t SeaSurface::tile_fields_for(std::uint32_t field_mask) const noexcept {
    const bool choppy = parameters_.choppiness != 0.0;
    std::uint32_t tile_fields = 0;
    // The Newton inversion, the residual and the Jacobian read D and dD/da only when
    // c != 0; with c = 0 they are a* = x, 0 and 1 whatever D holds.
    if (choppy) tile_fields |= kDisplacementBits | kDisplacementGradientBits;
    if (field_mask & surface_bit(SurfaceField::elevation))
      tile_fields |= tile_bit(TileField::elevation);
    if (field_mask & kOrientationOutputBits)
      tile_fields |= tile_bit(TileField::slope_x) | tile_bit(TileField::slope_y);
    if (field_mask &
        (surface_bit(SurfaceField::displacement_x) | surface_bit(SurfaceField::displacement_y)))
      tile_fields |= kDisplacementBits;
    if (field_mask & surface_bit(SurfaceField::velocity_u))
      tile_fields |= tile_bit(TileField::velocity_u);
    if (field_mask & surface_bit(SurfaceField::velocity_v))
      tile_fields |= tile_bit(TileField::velocity_v);
    if (field_mask & surface_bit(SurfaceField::velocity_w))
      tile_fields |= tile_bit(TileField::velocity_w);
    return tile_fields;
  }

  bool SeaSurface::needs_correction(std::uint32_t field_mask) const noexcept {
    return low_rank_ != nullptr && (field_mask & kCorrectedOutputBits) != 0;
  }

  Status SeaSurface::allocate_tile_fields(std::uint32_t tile_field_mask, bool divergence) {
    for (std::size_t tile = 0; tile < tile_storage_.size(); ++tile) {
      TileFieldStorage& storage = tile_storage_[tile];
      const std::size_t field_points =
          static_cast<std::size_t>(plan_.tiles[tile].n) * plan_.tiles[tile].n;
      if ((tile_field_mask & kVelocityBits) != 0 && storage.velocities == nullptr) {
        const std::size_t bytes = 3 * field_points * sizeof(float);
        const Status status =
            cuda_status(cudaMalloc(reinterpret_cast<void**>(&storage.velocities), bytes));
        if (!is_ok(status)) return status;
        tile_field_bytes_ += bytes;
        storage.fields[static_cast<int>(TileField::velocity_u)] = storage.velocities;
        storage.fields[static_cast<int>(TileField::velocity_v)] = storage.velocities + field_points;
        storage.fields[static_cast<int>(TileField::velocity_w)] =
            storage.velocities + 2 * field_points;
      }
      if (divergence && storage.divergence == nullptr) {
        const std::size_t bytes = field_points * sizeof(float);
        const Status status =
            cuda_status(cudaMalloc(reinterpret_cast<void**>(&storage.divergence), bytes));
        if (!is_ok(status)) return status;
        tile_field_bytes_ += bytes;
      }
    }
    return success();
  }

  Status SeaSurface::evaluate_tile_fields(const EvaluationTime& time,
                                          double k_max_rad_m,
                                          std::uint32_t tile_field_mask,
                                          bool divergence,
                                          cudaStream_t stream) {
    for (std::size_t tile = 0; tile < evaluators_.size(); ++tile) {
      const TileBand& band = plan_.tiles[tile];
      if (band.k_lo_rad_m >= k_max_rad_m) continue;
      // A tile wholly below the limit is evaluated unlimited, bit for bit as without it.
      const double tile_k_max_rad_m =
          k_max_rad_m >= band.k_hi_rad_m ? kUnlimitedBand_rad_m : k_max_rad_m;
      TileFieldStorage& storage = tile_storage_[tile];
      const Status status = evaluators_[tile]->evaluate(time,
                                                        tile_k_max_rad_m,
                                                        tile_field_mask,
                                                        storage.fields,
                                                        divergence ? storage.divergence : nullptr,
                                                        stream);
      if (!is_ok(status)) return status;
    }
    return success();
  }

  Status SeaSurface::reserve_corrections(std::int64_t point_count) {
    if (point_count <= correction_capacity_) return success();
    cudaFree(device_labels_);
    cudaFree(device_corrections_);
    device_labels_ = nullptr;
    device_corrections_ = nullptr;
    correction_capacity_ = 0;
    Status status =
        cuda_status(cudaMalloc(reinterpret_cast<void**>(&device_labels_),
                               static_cast<std::size_t>(point_count) * 2 * sizeof(double)));
    if (is_ok(status))
      status = cuda_status(cudaMalloc(reinterpret_cast<void**>(&device_corrections_),
                                      static_cast<std::size_t>(point_count) * 3 * sizeof(double)));
    if (is_ok(status)) correction_capacity_ = point_count;
    return status;
  }

  Status SeaSurface::reserve_grouping(std::int64_t point_count, std::int32_t time_count) {
    Status status = success();
    if (point_count > grouping_point_capacity_) {
      cudaFree(device_grouped_points_);
      device_grouped_points_ = nullptr;
      grouping_point_capacity_ = 0;
      status =
          cuda_status(cudaMalloc(reinterpret_cast<void**>(&device_grouped_points_),
                                 static_cast<std::size_t>(point_count) * kGroupingBytesPerPoint));
      if (!is_ok(status)) return status;
      grouping_point_capacity_ = point_count;
    }
    if (device_group_bounds_ == nullptr || time_count > grouping_time_capacity_) {
      cudaFree(device_group_bounds_);
      device_group_bounds_ = nullptr;
      grouping_time_capacity_ = 0;
      status = cuda_status(
          cudaMalloc(reinterpret_cast<void**>(&device_group_bounds_),
                     (static_cast<std::size_t>(time_count) + 1) * kGroupingBytesPerTime));
      if (!is_ok(status)) return status;
      grouping_time_capacity_ = time_count;
    }
    return status;
  }

  Status SeaSurface::reserve_points(std::int64_t max_points,
                                    std::int32_t max_times,
                                    std::uint32_t field_mask,
                                    cudaStream_t /*stream: the allocations synchronize*/) {
    if (!created_) return invalid("sea surface: not created");
    if (max_points < 0 || max_times < 0)
      return invalid("sea surface: max_points and max_times must be >= 0");
    if ((field_mask & ~kAllSurfaceFieldsMask) != 0)
      return invalid("sea surface: unknown surface field in mask");
    Status status = allocate_tile_fields(tile_fields_for(field_mask), needs_divergence(field_mask));
    if (is_ok(status)) status = reserve_grouping(max_points, max_times);
    if (is_ok(status) && needs_correction(field_mask)) status = reserve_corrections(max_points);
    return status;
  }

  namespace {

    // The launch arguments shared by grid and point queries, with the tiles that hold a
    // mode below k_max.
    QueryArguments query_arguments(const SeaParameters& parameters,
                                   const CascadePlan& plan,
                                   const std::vector<SeaSurface::TileFieldStorage>& tile_storage,
                                   double k_max_rad_m,
                                   std::uint32_t label_fields,
                                   std::uint32_t field_mask,
                                   float* const* device_outputs,
                                   std::int64_t output_stride,
                                   unsigned long long* device_statistics) {
      QueryArguments args{};
      args.tile_count = 0;
      for (std::size_t tile = 0; tile < plan.tiles.size(); ++tile) {
        const TileBand& band = plan.tiles[tile];
        if (band.k_lo_rad_m >= k_max_rad_m) continue;
        const SeaSurface::TileFieldStorage& storage = tile_storage[tile];
        TileView& view = args.tiles[args.tile_count++];
        view.n = band.n;
        view.nodes_per_m = band.n / band.size_m;
        view.field_mask = label_fields;
        for (int field = 0; field < kTileFieldCount; ++field)
          view.fields[field] =
              (view.field_mask & (1u << field)) != 0 ? storage.fields[field] : nullptr;
        view.fields[kDivergenceSlot] =
            (view.field_mask & kDivergenceLabelBit) != 0 ? storage.divergence : nullptr;
      }
      args.choppiness = parameters.choppiness;
      args.mean_level_m = parameters.mean_level_m;
      args.current_mps[0] = parameters.current_mps[0];
      args.current_mps[1] = parameters.current_mps[1];
      args.label_fields = label_fields;
      args.output_fields = field_mask;
      for (int field = 0; field < kSurfaceFieldCount; ++field)
        args.outputs[field] = (field_mask & (1u << field)) != 0 ? device_outputs[field] : nullptr;
      args.output_stride = output_stride;
      args.statistics = device_statistics;
      return args;
    }

    // The label fields of a request: its tile fields and, in its own slot, the divergence.
    std::uint32_t label_fields_of(std::uint32_t tile_fields, std::uint32_t field_mask) {
      return (tile_fields & kAllTileFieldsMask) |
             (needs_divergence(field_mask) ? kDivergenceLabelBit : 0u);
    }

    // Reads the device statistics after the stream has finished the queries.
    Status read_statistics(const unsigned long long* device_statistics,
                           std::int64_t point_count,
                           cudaStream_t stream,
                           SurfaceStatistics& statistics) {
      unsigned long long host_statistics[kStatisticsSlotCount] = {0, 0};
      Status status = cuda_status(cudaMemcpyAsync(host_statistics,
                                                  device_statistics,
                                                  sizeof(host_statistics),
                                                  cudaMemcpyDeviceToHost,
                                                  stream));
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      if (!is_ok(status)) return status;
      statistics.point_count = static_cast<std::uint64_t>(point_count);
      statistics.folded_count = host_statistics[kFoldedCount];
      statistics.max_inversion_residual_m =
          std::bit_cast<double>(static_cast<std::uint64_t>(host_statistics[kResidualBits]));
      return success();
    }

  }  // namespace

  Status SeaSurface::evaluate_grid(const GridSpec& grid,
                                   double t_s,
                                   std::uint32_t field_mask,
                                   float* const* device_outputs,
                                   SurfaceStatistics* statistics,
                                   cudaStream_t stream) {
    if (!created_) return invalid("sea surface: not created");
    if (grid.nx <= 0 || grid.ny <= 0) return invalid("sea surface: grid nx and ny must be > 0");
    if (!std::isfinite(grid.origin[0]) || !std::isfinite(grid.origin[1]) ||
        !std::isfinite(grid.spacing[0]) || !std::isfinite(grid.spacing[1]))
      return invalid("sea surface: grid origin and spacing must be finite");
    if (!std::isfinite(t_s)) return invalid("sea surface: t_s must be finite");
    Status status = check_outputs(field_mask, device_outputs);
    if (!is_ok(status)) return status;
    if (field_mask == 0 && statistics == nullptr) return success();

    const bool with_statistics = statistics != nullptr;
    const bool divergence = needs_divergence(field_mask);
    const std::uint32_t tile_fields = tile_fields_for(field_mask);
    const std::int64_t point_count = static_cast<std::int64_t>(grid.nx) * grid.ny;
    const EvaluationTime time{nullptr, t_s};
    status = allocate_tile_fields(tile_fields, divergence);
    if (is_ok(status) && needs_correction(field_mask)) status = reserve_corrections(point_count);
    if (is_ok(status))
      status = evaluate_tile_fields(time, kUnlimitedBand_rad_m, tile_fields, divergence, stream);
    if (is_ok(status) && with_statistics)
      status = cuda_status(cudaMemsetAsync(device_statistics_,
                                           0,
                                           kStatisticsSlotCount * sizeof(unsigned long long),
                                           stream));
    if (!is_ok(status)) return status;

    QueryArguments args = query_arguments(parameters_,
                                          plan_,
                                          tile_storage_,
                                          kUnlimitedBand_rad_m,
                                          label_fields_of(tile_fields, field_mask),
                                          field_mask,
                                          device_outputs,
                                          1,
                                          with_statistics ? device_statistics_ : nullptr);
    args.point_count = point_count;
    args.origin_m[0] = grid.origin[0];
    args.origin_m[1] = grid.origin[1];
    args.spacing_m[0] = grid.spacing[0];
    args.spacing_m[1] = grid.spacing[1];
    args.nx = grid.nx;
    const unsigned int blocks = block_count(point_count);
    if (needs_correction(field_mask)) {
      label_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(args, device_labels_);
      status = cuda_status(cudaGetLastError());
      if (is_ok(status))
        status = low_rank_->evaluate(time,
                                     kUnlimitedBand_rad_m,
                                     device_labels_,
                                     LabelRange{point_count, nullptr},
                                     device_corrections_,
                                     stream);
      if (is_ok(status))
        status =
            low_rank_->band_mean_offset(kUnlimitedBand_rad_m, stream, args.correction_offset_m);
      if (!is_ok(status)) return status;
      args.labels = device_labels_;
      args.corrections = device_corrections_;
    }
    surface_query_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(args);
    status = cuda_status(cudaGetLastError());
    if (!is_ok(status) || !with_statistics) return status;
    return read_statistics(device_statistics_, point_count, stream, *statistics);
  }

  Status SeaSurface::evaluate_points(const double* device_points_xy,
                                     std::int64_t point_count,
                                     const double* device_times_s,
                                     std::int32_t time_count,
                                     const std::uint32_t* device_time_index,
                                     double k_max_rad_m,
                                     std::uint32_t field_mask,
                                     float* const* device_outputs,
                                     SurfaceStatistics* statistics,
                                     cudaStream_t stream) {
    return evaluate_points(device_points_xy,
                           point_count,
                           device_times_s,
                           time_count,
                           device_time_index,
                           k_max_rad_m,
                           field_mask,
                           device_outputs,
                           1,
                           statistics,
                           stream);
  }

  Status SeaSurface::evaluate_points(const double* device_points_xy,
                                     std::int64_t point_count,
                                     const double* device_times_s,
                                     std::int32_t time_count,
                                     const std::uint32_t* device_time_index,
                                     double k_max_rad_m,
                                     std::uint32_t field_mask,
                                     float* const* device_outputs,
                                     std::int64_t output_stride,
                                     SurfaceStatistics* statistics,
                                     cudaStream_t stream) {
    if (!created_) return invalid("sea surface: not created");
    if (point_count < 0 || time_count < 0)
      return invalid("sea surface: point_count and time_count must be >= 0");
    if (output_stride < 1) return invalid("sea surface: output_stride must be >= 1");
    if (point_count > 0 && (device_points_xy == nullptr || device_times_s == nullptr ||
                            device_time_index == nullptr || time_count == 0))
      return invalid("sea surface: points, times and time indices must be given");
    if (!(k_max_rad_m > 0.0)) return invalid("sea surface: k_max must be > 0");
    Status status = check_outputs(field_mask, device_outputs);
    if (!is_ok(status)) return status;
    if (point_count > grouping_point_capacity_ || time_count > grouping_time_capacity_)
      return failure(StatusCode::work_limit,
                     "sea surface: more points or times than reserve_points sized");
    const bool divergence = needs_divergence(field_mask);
    const std::uint32_t tile_fields = tile_fields_for(field_mask);
    const bool with_correction = needs_correction(field_mask);
    for (const TileFieldStorage& storage : tile_storage_)
      if (((tile_fields & kVelocityBits) != 0 && storage.velocities == nullptr) ||
          (divergence && storage.divergence == nullptr))
        return invalid("sea surface: a requested field was not reserved");
    if (with_correction && point_count > correction_capacity_)
      return invalid("sea surface: a requested field was not reserved");
    const bool with_statistics = statistics != nullptr;
    if (point_count == 0 || (field_mask == 0 && !with_statistics)) {
      if (with_statistics) *statistics = SurfaceStatistics{0, 0, 0.0};
      return success();
    }

    // Group the points by time index: count, bounds, fill.
    GroupArguments group{};
    group.time_index = device_time_index;
    group.times_s = device_times_s;
    group.point_count = point_count;
    group.time_count = time_count;
    group.bounds = device_group_bounds_;
    group.grouped_points = device_grouped_points_;
    group.output_fields = field_mask;
    for (int field = 0; field < kSurfaceFieldCount; ++field)
      group.outputs[field] = (field_mask & (1u << field)) != 0 ? device_outputs[field] : nullptr;
    group.output_stride = output_stride;
    const unsigned int blocks =
        std::min(block_count(point_count), static_cast<unsigned int>(launch_block_cap_));
    status = cuda_status(
        cudaMemsetAsync(device_group_bounds_,
                        0,
                        (static_cast<std::size_t>(time_count) + 1) * sizeof(unsigned long long),
                        stream));
    if (is_ok(status) && with_statistics)
      status = cuda_status(cudaMemsetAsync(device_statistics_,
                                           0,
                                           kStatisticsSlotCount * sizeof(unsigned long long),
                                           stream));
    if (!is_ok(status)) return status;
    count_groups_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(group);
    group_bounds_kernel<<<1, 1, 0, stream>>>(group);
    fill_groups_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(group);
    status = cuda_status(cudaGetLastError());
    if (!is_ok(status)) return status;

    QueryArguments args = query_arguments(parameters_,
                                          plan_,
                                          tile_storage_,
                                          k_max_rad_m,
                                          label_fields_of(tile_fields, field_mask),
                                          field_mask,
                                          device_outputs,
                                          output_stride,
                                          with_statistics ? device_statistics_ : nullptr);
    args.points_xy = device_points_xy;
    args.grouped_points = device_grouped_points_;
    args.point_count = point_count;
    if (with_correction) {
      status = low_rank_->band_mean_offset(k_max_rad_m, stream, args.correction_offset_m);
      if (!is_ok(status)) return status;
    }

    // Per time: its tile fields, then (second order) the labels and the correction of its
    // group, then the queries. Every launch reads the group's bounds on the device.
    for (std::int32_t time_slot = 0; time_slot < time_count; ++time_slot) {
      const EvaluationTime time{device_times_s + time_slot, 0.0};
      status = evaluate_tile_fields(time, k_max_rad_m, tile_fields, divergence, stream);
      if (!is_ok(status)) return status;
      args.group_bounds = device_group_bounds_ + time_slot;
      args.labels = nullptr;
      args.corrections = nullptr;
      if (with_correction) {
        label_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(args, device_labels_);
        status = cuda_status(cudaGetLastError());
        if (is_ok(status))
          status = low_rank_->evaluate(time,
                                       k_max_rad_m,
                                       device_labels_,
                                       LabelRange{point_count, args.group_bounds},
                                       device_corrections_,
                                       stream);
        if (!is_ok(status)) return status;
        args.labels = device_labels_;
        args.corrections = device_corrections_;
      }
      surface_query_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(args);
      status = cuda_status(cudaGetLastError());
      if (!is_ok(status)) return status;
    }
    if (!with_statistics) return success();
    return read_statistics(device_statistics_, point_count, stream, *statistics);
  }

}  // namespace curf::ocean_surface
