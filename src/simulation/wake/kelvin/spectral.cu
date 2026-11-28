// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The Kelvin spectral kernels (spectral.hpp): history accumulation and the time
 * spectrum (one thread per mode, steps staged in shared memory, the Kochin value reused while
 * heading and closure repeat), the scatter of a field pair onto the fine grid, and the
 * exponential-of-semicircle reads at the points. Every kernel has a fixed order of operations
 * per mode or per point, so results do not depend on the launch configuration or the batch.
 */
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <curf/core/constants.hpp>
#include <utility>
#include <vector>

#include "kelvin/device_math.cuh"
#include "kelvin/discretization.hpp"
#include "kelvin/spectral.hpp"

namespace curf::wake::kelvin {
  namespace {
    using device::cadd;
    using device::cconj;
    using device::cmul;
    using device::cscale;
    using device::kochin_read;
    using device::unit_phasor;

    constexpr int kThreads = 256;
    constexpr std::int64_t kMaxBlocks = 1 << 30;

    __host__ __device__ std::int64_t level_modes(const LevelView& level) {
      return static_cast<std::int64_t>(2 * level.modes_x + 1) * (2 * level.modes_y + 1);
    }

    unsigned int blocks_for(std::int64_t count) {
      return static_cast<unsigned int>(
          std::min<std::int64_t>((count + kThreads - 1) / kThreads, kMaxBlocks));
    }

    // The wavenumber of rectangle index `mode`.
    struct Mode {
      std::int32_t ix, iy;
      double kx, ky, kappa;
    };

    __device__ Mode mode_of(const LevelView& level, std::int64_t mode) {
      const std::int32_t width = 2 * level.modes_x + 1;
      Mode out;
      out.ix = static_cast<std::int32_t>(mode % width) - level.modes_x;
      out.iy = static_cast<std::int32_t>(mode / width) - level.modes_y;
      out.kx = out.ix * level.dk_x;
      out.ky = out.iy * level.dk_y;
      out.kappa = sqrt(out.kx * out.kx + out.ky * out.ky);
      return out;
    }

    __device__ bool in_support(const LevelView& level, double kappa) {
      return kappa > 0.0 && kappa >= level.support_low && kappa < level.support_high;
    }

    // The smooth half-octave step: 0 below split / sqrt 2, 1 above split sqrt 2.
    __device__ float smooth_step(float kappa, float split) {
      const float s = log2f(kappa / split) + 0.5f;
      if (s <= 0.0f) return 0.0f;
      if (s >= 1.0f) return 1.0f;
      const float sine = sinpif(0.5f * s);
      return sine * sine;
    }

    __device__ float level_window(const LevelView& level, float kappa) {
      float window = 1.0f;
      if (level.lower_split > 0.0f) window *= smooth_step(kappa, level.lower_split);
      if (level.upper_split > 0.0f) window *= 1.0f - smooth_step(kappa, level.upper_split);
      return window;
    }

    // The time of entry `time` of the call, after the time origin; NaN for a bad entry.
    __device__ double query_time(const PointQuery& query, std::int32_t time, double fixed_time_s) {
      if (query.times_s == nullptr) return fixed_time_s;
      if (time < 0 || time >= query.time_count) return CUDART_NAN;
      const double value = query.times_s[time];
      return query.epoch_offset_s + value;
    }

    // The track at time t by cubic Hermite interpolation of the pose table.
    struct TrackState {
      double x_m, y_m, velocity_x_mps, velocity_y_mps, heading_rad, speed_mps;
    };

    __device__ bool track_at(const PoseTableView& poses, double t, TrackState& out) {
      if (poses.count < 2 || !(t >= poses.nodes[0].time_s) ||
          !(t <= poses.nodes[poses.count - 1].time_s))
        return false;
      std::int32_t index = static_cast<std::int32_t>(floor((t - poses.first_s) / poses.spacing_s));
      index = max(0, min(index, poses.count - 2));
      while (index > 0 && t < poses.nodes[index].time_s) --index;
      while (index < poses.count - 2 && t > poses.nodes[index + 1].time_s) ++index;
      const PoseNode& a = poses.nodes[index];
      const PoseNode& b = poses.nodes[index + 1];
      const double width = b.time_s - a.time_s;
      const double u = width > 0.0 ? (t - a.time_s) / width : 0.0;
      const double h00 = (1.0 + 2.0 * u) * (1.0 - u) * (1.0 - u), h10 = u * (1.0 - u) * (1.0 - u);
      const double h01 = u * u * (3.0 - 2.0 * u), h11 = u * u * (u - 1.0);
      out.x_m = h00 * a.x_m + h10 * width * a.velocity_x_mps + h01 * b.x_m +
                h11 * width * b.velocity_x_mps;
      out.y_m = h00 * a.y_m + h10 * width * a.velocity_y_mps + h01 * b.y_m +
                h11 * width * b.velocity_y_mps;
      out.heading_rad = h00 * a.heading_rad + h10 * width * a.heading_rate_rad_s +
                        h01 * b.heading_rad + h11 * width * b.heading_rate_rad_s;
      out.velocity_x_mps = a.velocity_x_mps + u * (b.velocity_x_mps - a.velocity_x_mps);
      out.velocity_y_mps = a.velocity_y_mps + u * (b.velocity_y_mps - a.velocity_y_mps);
      out.speed_mps = a.speed_mps + u * (b.speed_mps - a.speed_mps);
      return true;
    }

    // The source of a track state as a history step of `weight_s` (0 gives the instantaneous
    // source U H exp(-i k.xi) through weight 1).
    __device__ HistoryStep step_of(const LevelView& level,
                                   const WakeClock& clock,
                                   const TrackState& state,
                                   double tau_s,
                                   double weight_s) {
      HistoryStep step;
      step.tau_s = tau_s;
      step.x_m = state.x_m - clock.current_mps[0] * tau_s - level.origin_x;
      step.y_m = state.y_m - clock.current_mps[1] * tau_s - level.origin_y;
      const double2 heading = device::exact_phasor(state.heading_rad);
      step.cos_heading = static_cast<float>(heading.x);
      step.sin_heading = static_cast<float>(heading.y);
      const double speed = state.speed_mps > 0.0 ? state.speed_mps : 0.0;
      step.weight_speed = static_cast<float>(weight_s * speed);
      step.closure_m = static_cast<float>(0.5 * kPi * speed * speed / kStandardGravity);
      step.width_s = static_cast<float>(weight_s);
      step.velocity_x_mps = static_cast<float>(state.velocity_x_mps - clock.current_mps[0]);
      step.velocity_y_mps = static_cast<float>(state.velocity_y_mps - clock.current_mps[1]);
      step.unused = 0.0f;
      return step;
    }

    // sin(x) / x in FP32 (sinpi has no large-argument path).
    __device__ float sinc_float(float x) {
      return fabsf(x) < 1e-3f ? 1.0f - x * x * (1.0f / 6.0f)
                              : sinpif(x * static_cast<float>(device::kInverseTwoPi * 2.0)) / x;
    }

    // The step's exact time-integral factors for the sums P+, P- and Q.
    struct StepFactors {
      float plus, minus, total;
    };

    __device__ StepFactors step_factors(const Mode& mode, double omega, const HistoryStep& step) {
      const float drift = static_cast<float>(mode.kx) * step.velocity_x_mps +
                          static_cast<float>(mode.ky) * step.velocity_y_mps;
      const float half = 0.5f * step.width_s;
      const float rate = static_cast<float>(omega);
      return {sinc_float((rate - drift) * half),
              sinc_float((-rate - drift) * half),
              sinc_float(-drift * half)};
    }

    // b = dt U H(|k|, k.e; l) exp(-i k.xi), with H reused while heading and closure repeat.
    struct StepSource {
      float last_cos = 2.0f, last_sin = 2.0f, last_closure = -1.0f;
      float2 kochin = make_float2(0.0f, 0.0f);

      __device__ float2 operator()(const KochinTableView& table,
                                   const Mode& mode,
                                   const HistoryStep& step) {
        if (step.cos_heading != last_cos || step.sin_heading != last_sin ||
            step.closure_m != last_closure) {
          const float q =
              static_cast<float>(mode.kx * step.cos_heading + mode.ky * step.sin_heading);
          kochin = kochin_read(table, static_cast<float>(mode.kappa), q, step.closure_m);
          last_cos = step.cos_heading;
          last_sin = step.sin_heading;
          last_closure = step.closure_m;
        }
        const float2 shift = unit_phasor(-(mode.kx * step.x_m + mode.ky * step.y_m));
        return cscale(cmul(kochin, shift), step.weight_speed);
      }
    };

    __global__ void accumulate_kernel(LevelView level,
                                      KochinTableView table,
                                      std::int32_t first,
                                      std::int32_t last,
                                      double2* plus,
                                      double2* total) {
      __shared__ HistoryStep staged[kThreads];
      const std::int64_t mode_index =
          static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      const bool active = mode_index < level_modes(level);
      Mode mode{};
      if (active) mode = mode_of(level, mode_index);
      const bool contributes = active && in_support(level, mode.kappa);
      const double omega = contributes ? sqrt(kStandardGravity * mode.kappa) : 0.0;
      double2 sum_plus = contributes ? plus[mode_index] : make_double2(0.0, 0.0);
      double2 sum_total = contributes ? total[mode_index] : make_double2(0.0, 0.0);
      StepSource source;
      for (std::int32_t tile = first; tile < last; tile += kThreads) {
        __syncthreads();
        const std::int32_t load = tile + static_cast<std::int32_t>(threadIdx.x);
        if (load < last) staged[threadIdx.x] = level.steps[load];
        __syncthreads();
        if (!contributes) continue;
        const std::int32_t count = min(kThreads, last - tile);
        for (std::int32_t entry = 0; entry < count; ++entry) {
          const HistoryStep& step = staged[entry];
          if (step.weight_speed == 0.0f) continue;
          const float2 b = source(table, mode, step);
          const StepFactors factors = step_factors(mode, omega, step);
          const float2 rotated = cmul(b, unit_phasor(omega * step.tau_s));
          sum_plus.x += factors.plus * rotated.x;
          sum_plus.y += factors.plus * rotated.y;
          sum_total.x += factors.total * b.x;
          sum_total.y += factors.total * b.y;
        }
      }
      if (!contributes) return;
      plus[mode_index] = sum_plus;
      total[mode_index] = sum_total;
    }

    __global__ void time_spectrum_kernel(LevelView level,
                                         KochinTableView table,
                                         PoseTableView poses,
                                         WakeClock clock,
                                         const double2* plus,
                                         const double2* total,
                                         PointQuery query,
                                         std::int32_t time,
                                         double fixed_time_s,
                                         TimeSpectrum* spectrum) {
      const std::int64_t count = level_modes(level);
      const std::int64_t mode_index =
          static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (mode_index >= count) return;
      const float2 zero = make_float2(0.0f, 0.0f);
      TimeSpectrum out{zero, zero, zero, zero};
      const Mode mode = mode_of(level, mode_index);
      const double t = query_time(query, time, fixed_time_s);
      if (!in_support(level, mode.kappa) || !(t >= clock.emission_start_s)) {
        spectrum[mode_index] = out;
        return;
      }
      const double omega = sqrt(kStandardGravity * mode.kappa);
      const double end = fmin(t, clock.emission_end_s);
      // P+ and P- = conj(P+(-k)) of the accumulated steps, then the steps up to `end`.
      double2 sum_plus = plus[mode_index];
      const double2 mirrored = plus[count - 1 - mode_index];
      double2 sum_minus = make_double2(mirrored.x, -mirrored.y);
      double2 sum_total = total[mode_index];
      const double steps_done = floor((end - level.first_edge_s) / level.step_s);
      const std::int32_t full = static_cast<std::int32_t>(
          fmin(fmax(steps_done, 0.0), static_cast<double>(level.step_count)));
      const std::int32_t low = min(full, level.accumulated_steps);
      const std::int32_t high = max(full, level.accumulated_steps);
      const double sign = full >= level.accumulated_steps ? 1.0 : -1.0;
      StepSource source;
      const auto add = [&](const HistoryStep& step, double weight) {
        if (step.weight_speed == 0.0f) return;
        const float2 b = source(table, mode, step);
        const StepFactors factors = step_factors(mode, omega, step);
        const float2 forward = cmul(b, unit_phasor(omega * step.tau_s));
        const float2 backward = cmul(b, unit_phasor(-omega * step.tau_s));
        sum_plus.x += weight * factors.plus * forward.x;
        sum_plus.y += weight * factors.plus * forward.y;
        sum_minus.x += weight * factors.minus * backward.x;
        sum_minus.y += weight * factors.minus * backward.y;
        sum_total.x += weight * factors.total * b.x;
        sum_total.y += weight * factors.total * b.y;
      };
      for (std::int32_t index = low; index < high; ++index) add(level.steps[index], sign);
      // The newest partial step [edge, end], its source at its center.
      const double edge = level.first_edge_s + level.step_s * full;
      TrackState state{};
      if (end > edge && track_at(poses, 0.5 * (edge + end), state))
        add(step_of(level, clock, state, 0.5 * (edge + end), end - edge), 1.0);

      const float2 at_t = unit_phasor(omega * t);
      const float2 plus_value =
          make_float2(static_cast<float>(sum_plus.x), static_cast<float>(sum_plus.y));
      const float2 minus_value =
          make_float2(static_cast<float>(sum_minus.x), static_cast<float>(sum_minus.y));
      const float2 rising = cmul(at_t, minus_value);         // exp(i omega t) P-
      const float2 falling = cmul(cconj(at_t), plus_value);  // exp(-i omega t) P+
      out.cosine = make_float2(0.5f * (rising.x + falling.x), 0.5f * (rising.y + falling.y));
      // (rising - falling) / 2i
      out.sine = make_float2(0.5f * (rising.y - falling.y), -0.5f * (rising.x - falling.x));
      out.total = make_float2(static_cast<float>(sum_total.x), static_cast<float>(sum_total.y));
      if (t <= clock.emission_end_s && track_at(poses, t, state)) {
        StepSource now;
        out.instant = now(table, mode, step_of(level, clock, state, t, 1.0));
      }
      spectrum[mode_index] = out;
    }

    __global__ void scatter_kernel(LevelView level,
                                   const TimeSpectrum* spectrum,
                                   FieldPair pair,
                                   float k_limit,
                                   float scale,
                                   float2* fine) {
      const std::int64_t mode_index =
          static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (mode_index >= level_modes(level)) return;
      const Mode mode = mode_of(level, mode_index);
      if (!in_support(level, mode.kappa) || !(mode.kappa < k_limit)) return;
      const TimeSpectrum s = spectrum[mode_index];
      const float kx = static_cast<float>(mode.kx), ky = static_cast<float>(mode.ky);
      const float kappa = static_cast<float>(mode.kappa);
      const float omega = sqrtf(static_cast<float>(kStandardGravity) * kappa);
      const float2 elevation = make_float2(-s.cosine.x, -s.cosine.y);
      const float2 strain =
          make_float2((s.total.x - s.cosine.x) / kappa, (s.total.y - s.cosine.y) / kappa);
      const auto times_i = [](float2 value, float factor) {
        return make_float2(-factor * value.y, factor * value.x);
      };
      float2 first = make_float2(0.0f, 0.0f), second = make_float2(0.0f, 0.0f);
      switch (pair) {
        case kPairElevationW:
          first = elevation;
          second = make_float2(omega * s.sine.x - s.instant.x, omega * s.sine.y - s.instant.y);
          break;
        case kPairSlope:
          first = times_i(elevation, kx);
          second = times_i(elevation, ky);
          break;
        case kPairVelocity: {
          const float2 potential = cscale(s.sine, omega / kappa);
          first = times_i(potential, kx);
          second = times_i(potential, ky);
          break;
        }
        case kPairDisplacement:
          first = times_i(strain, kx);
          second = times_i(strain, ky);
          break;
        case kPairStrainDiagonal:
          first = cscale(strain, -kx * kx);
          second = cscale(strain, -ky * ky);
          break;
        case kPairStrainDivergence:
          first = cscale(strain, -kx * ky);
          second = cscale(s.sine, -kappa * omega);
          break;
      }
      const float factor = scale * level_window(level, kappa) *
                           level.deconvolve_x[mode.ix + level.modes_x] *
                           level.deconvolve_y[mode.iy + level.modes_y];
      const std::int32_t column = mode.ix >= 0 ? mode.ix : mode.ix + level.fine_x;
      const std::int32_t row = mode.iy >= 0 ? mode.iy : mode.iy + level.fine_y;
      fine[static_cast<std::int64_t>(row) * level.fine_x + column] =
          make_float2(factor * (first.x - second.y), factor * (first.y + second.x));
    }

    // The exponential-of-semicircle weights of the kKernelWidth nodes from `first` around u.
    __device__ void kernel_weights(double u, std::int64_t& first, float (&weights)[kKernelWidth]) {
      const double base = floor(u);
      first = static_cast<std::int64_t>(base) - (kKernelWidth / 2 - 1);
      const float offset = static_cast<float>(u - base);
      for (int tap = 0; tap < kKernelWidth; ++tap) {
        const float z =
            (offset + static_cast<float>(kKernelWidth / 2 - 1 - tap)) / (0.5f * kKernelWidth);
        const float inside = 1.0f - z * z;
        weights[tap] =
            inside > 0.0f ? expf(static_cast<float>(kKernelBeta) * (sqrtf(inside) - 1.0f)) : 0.0f;
      }
    }

    // The pair at water-frame position (x, y) from the synthesized fine grid.
    __device__ float2 read_fine(const LevelView& level, const float2* fine, double x, double y) {
      const double period_x = level.spacing_x * level.fine_x,
                   period_y = level.spacing_y * level.fine_y;
      double rx = x - level.origin_x, ry = y - level.origin_y;
      rx -= floor(rx / period_x) * period_x;
      ry -= floor(ry / period_y) * period_y;
      std::int64_t first_x = 0, first_y = 0;
      float weight_x[kKernelWidth], weight_y[kKernelWidth];
      kernel_weights(rx / level.spacing_x, first_x, weight_x);
      kernel_weights(ry / level.spacing_y, first_y, weight_y);
      float2 sum = make_float2(0.0f, 0.0f);
      for (int row_tap = 0; row_tap < kKernelWidth; ++row_tap) {
        std::int64_t row = (first_y + row_tap) % level.fine_y;
        if (row < 0) row += level.fine_y;
        const float2* line = fine + row * level.fine_x;
        float2 row_sum = make_float2(0.0f, 0.0f);
        for (int column_tap = 0; column_tap < kKernelWidth; ++column_tap) {
          std::int64_t column = (first_x + column_tap) % level.fine_x;
          if (column < 0) column += level.fine_x;
          const float2 value = __ldg(line + column);
          row_sum.x += weight_x[column_tap] * value.x;
          row_sum.y += weight_x[column_tap] * value.y;
        }
        sum.x += weight_y[row_tap] * row_sum.x;
        sum.y += weight_y[row_tap] * row_sum.y;
      }
      return sum;
    }

    // The scene position of point p, or false for a nonfinite one or one outside the region.
    __device__ bool scene_point(const PointQuery& query, std::int64_t point, double& x, double& y) {
      x = query.anchor_m[0] + static_cast<double>(query.points_m[3 * point]);
      y = query.anchor_m[1] + static_cast<double>(query.points_m[3 * point + 1]);
      if (!isfinite(x) || !isfinite(y)) return false;
      return x >= query.region_min_m[0] && x <= query.region_max_m[0] &&
             y >= query.region_min_m[1] && y <= query.region_max_m[1];
    }

    __global__ void interpolate_kernel(LevelView level,
                                       WakeClock clock,
                                       const float2* fine,
                                       ValueSlot first_slot,
                                       ValueSlot second_slot,
                                       PointQuery query,
                                       std::int32_t time,
                                       float* values,
                                       std::int32_t slots) {
      const std::int64_t point = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (point >= query.point_count ||
          static_cast<std::int32_t>(query.time_index[point]) != time ||
          query.time_index[point] >= static_cast<std::uint32_t>(query.time_count))
        return;
      const double t = query_time(query, time, 0.0);
      double x = 0.0, y = 0.0;
      if (!(t >= clock.emission_start_s) || !scene_point(query, point, x, y)) return;
      const float2 value =
          read_fine(level, fine, x - clock.current_mps[0] * t, y - clock.current_mps[1] * t);
      float* row = values + point * slots;
      row[first_slot] += value.x;
      row[second_slot] += value.y;
    }

    __global__ void interpolate_frozen_kernel(LevelView level,
                                              WakeClock clock,
                                              PoseTableView poses,
                                              FrozenPose epoch_pose,
                                              const float2* fine,
                                              bool vector,
                                              ValueSlot first_slot,
                                              ValueSlot second_slot,
                                              PointQuery query,
                                              float* values,
                                              std::int32_t slots) {
      const std::int64_t point = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (point >= query.point_count ||
          query.time_index[point] >= static_cast<std::uint32_t>(query.time_count))
        return;
      const double t = query_time(query, static_cast<std::int32_t>(query.time_index[point]), 0.0);
      double x = 0.0, y = 0.0;
      if (!(t >= clock.emission_start_s) || !scene_point(query, point, x, y)) return;
      float* row = values + point * slots;
      TrackState state{};
      if (!track_at(poses, t, state)) {  // no track at t: no frozen field to move there
        row[first_slot] = CUDART_NAN_F;
        row[second_slot] = CUDART_NAN_F;
        return;
      }
      // x' = p(t_e) + R(t_e) R(t)^T (x - p(t)), then the water frame at t_e.
      const double2 turn = device::exact_phasor(epoch_pose.heading_rad - state.heading_rad);
      const double cosine = turn.x, sine = turn.y;
      const double dx = x - state.x_m, dy = y - state.y_m;
      const double moved_x =
          epoch_pose.x_m + cosine * dx - sine * dy - clock.current_mps[0] * epoch_pose.time_s;
      const double moved_y =
          epoch_pose.y_m + sine * dx + cosine * dy - clock.current_mps[1] * epoch_pose.time_s;
      const float2 value = read_fine(level, fine, moved_x, moved_y);
      // Vectors turn with the ship by R(t) R(t_e)^T; scalars and the strain's determinant do not.
      if (vector) {
        const float c = static_cast<float>(cosine), s = static_cast<float>(-sine);
        row[first_slot] += c * value.x - s * value.y;
        row[second_slot] += s * value.x + c * value.y;
      } else {
        row[first_slot] += value.x;
        row[second_slot] += value.y;
      }
    }

  }  // namespace

  double deconvolution_factor(double k_rad_m, double spacing_m) {
    // phi_hat(xi) = 2 int_0^1 exp(beta (sqrt(1 - z^2) - 1)) cos(xi z) dz, with z = sin(theta).
    static const auto quadrature = [] {
      std::vector<double> nodes, weights;
      gauss_legendre(96, nodes, weights);
      return std::pair{nodes, weights};
    }();
    const double xi = k_rad_m * kKernelWidth * spacing_m * 0.5;
    double integral = 0.0;
    for (std::size_t i = 0; i < quadrature.first.size(); ++i) {
      const double theta = 0.25 * kPi * (quadrature.first[i] + 1.0);
      const double weight = 0.25 * kPi * quadrature.second[i];
      integral += weight * std::exp(kKernelBeta * (std::cos(theta) - 1.0)) *
                  std::cos(xi * std::sin(theta)) * std::cos(theta);
    }
    return 2.0 / (kKernelWidth * 2.0 * integral);
  }

  Status accumulate_history(const LevelView& level,
                            const KochinTableView& table,
                            std::int32_t first,
                            std::int32_t last,
                            double2* plus,
                            double2* total,
                            cudaStream_t stream) noexcept {
    if (last <= first) return success();
    accumulate_kernel<<<blocks_for(level_modes(level)), kThreads, 0, stream>>>(level,
                                                                               table,
                                                                               first,
                                                                               last,
                                                                               plus,
                                                                               total);
    return cuda_status(cudaGetLastError());
  }

  Status time_spectrum(const LevelView& level,
                       const KochinTableView& table,
                       const PoseTableView& poses,
                       const WakeClock& clock,
                       const double2* plus,
                       const double2* total,
                       const PointQuery& query,
                       std::int32_t time,
                       double fixed_time_s,
                       TimeSpectrum* spectrum,
                       cudaStream_t stream) noexcept {
    time_spectrum_kernel<<<blocks_for(level_modes(level)), kThreads, 0, stream>>>(level,
                                                                                  table,
                                                                                  poses,
                                                                                  clock,
                                                                                  plus,
                                                                                  total,
                                                                                  query,
                                                                                  time,
                                                                                  fixed_time_s,
                                                                                  spectrum);
    return cuda_status(cudaGetLastError());
  }

  Status scatter_pair(const LevelView& level,
                      const TimeSpectrum* spectrum,
                      FieldPair pair,
                      double k_limit_rad_m,
                      float2* fine,
                      cudaStream_t stream) noexcept {
    const float scale = static_cast<float>(level.dk_x * level.dk_y / kPi);
    const float k_limit = static_cast<float>(std::min(k_limit_rad_m, 1e30));
    scatter_kernel<<<blocks_for(level_modes(level)), kThreads, 0, stream>>>(level,
                                                                            spectrum,
                                                                            pair,
                                                                            k_limit,
                                                                            scale,
                                                                            fine);
    return cuda_status(cudaGetLastError());
  }

  Status interpolate_pair(const LevelView& level,
                          const WakeClock& clock,
                          const float2* fine,
                          FieldPair pair,
                          const PointQuery& query,
                          std::int32_t time,
                          float* values,
                          std::int32_t slots,
                          cudaStream_t stream) noexcept {
    if (query.point_count <= 0) return success();
    interpolate_kernel<<<blocks_for(query.point_count), kThreads, 0, stream>>>(level,
                                                                               clock,
                                                                               fine,
                                                                               kPairSlots[pair][0],
                                                                               kPairSlots[pair][1],
                                                                               query,
                                                                               time,
                                                                               values,
                                                                               slots);
    return cuda_status(cudaGetLastError());
  }

  Status interpolate_frozen_pair(const LevelView& level,
                                 const WakeClock& clock,
                                 const PoseTableView& poses,
                                 const FrozenPose& epoch_pose,
                                 const float2* fine,
                                 FieldPair pair,
                                 const PointQuery& query,
                                 float* values,
                                 std::int32_t slots,
                                 cudaStream_t stream) noexcept {
    if (query.point_count <= 0) return success();
    const bool vector = pair == kPairSlope || pair == kPairVelocity || pair == kPairDisplacement;
    interpolate_frozen_kernel<<<blocks_for(query.point_count), kThreads, 0, stream>>>(
        level,
        clock,
        poses,
        epoch_pose,
        fine,
        vector,
        kPairSlots[pair][0],
        kPairSlots[pair][1],
        query,
        values,
        slots);
    return cuda_status(cudaGetLastError());
  }

}  // namespace curf::wake::kelvin
