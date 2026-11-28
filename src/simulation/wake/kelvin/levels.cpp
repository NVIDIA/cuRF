// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Track sampling and the band-level plan of a vessel's Kelvin grids (levels.hpp). The
 * plan with the fewest estimated mode-steps and synthesis points wins among the octave splits.
 */
#include "kelvin/levels.hpp"

#include <algorithm>
#include <cmath>
#include <curf/core/constants.hpp>
#include <limits>
#include <numbers>

#include "kelvin/discretization.hpp"

namespace curf::wake::kelvin {
  namespace {
    constexpr double kInfinity = std::numeric_limits<double>::infinity();
    constexpr std::int64_t kPoseChunk = 8192;
    // Safety on the group-velocity reach of a band (the Airy front has a finite width).
    constexpr double kReachSafety = 1.25;
    // Splits stop where the band's group velocity would exceed the speed (k < k0 / 4).
    constexpr int kMaxSplits = 6;
    // The lowest band's box reaches this many times the largest speed beyond its sources: the
    // group velocity of k0 / 4. An abrupt start or stop radiates faster long waves, which
    // otherwise wrap around the periodic box into the region (half the speed let them in).
    constexpr double kLowestBandSpread = 1.0;
    // Relative weight of one synthesis point against one mode-step in the plan's cost.
    constexpr double kSynthesisWeight = 50.0;

    TensorView host_view(double* data, std::int64_t rows, std::int64_t width) {
      TensorView view{data,
                      DType::f64,
                      Device::host,
                      static_cast<std::uint8_t>(width ? 2 : 1),
                      0,
                      -1,
                      {rows}};
      if (width) view.shape[1] = width;
      return view;
    }

    // Distance from the hull's centerline segment at a node to the box (water frame at tau).
    double hull_distance(const PlanInputs& inputs, const PoseNode& node) {
      const double cosine = std::cos(node.heading_rad), sine = std::sin(node.heading_rad);
      const double x = node.x_m - inputs.clock.current_mps[0] * node.time_s;
      const double y = node.y_m - inputs.clock.current_mps[1] * node.time_s;
      double nearest = kInfinity;
      for (int sample = 0; sample <= 4; ++sample) {
        const double body =
            inputs.body_x_min_m + (inputs.body_x_max_m - inputs.body_x_min_m) * sample / 4.0;
        nearest =
            std::min(nearest, distance_to_box(inputs.region, x + body * cosine, y + body * sine));
      }
      return nearest;
    }

    void extend(Box& box, double x, double y) {
      box.min_m[0] = std::min(box.min_m[0], x);
      box.min_m[1] = std::min(box.min_m[1], y);
      box.max_m[0] = std::max(box.max_m[0], x);
      box.max_m[1] = std::max(box.max_m[1], y);
    }

    struct Band {
      double low, high, lower_split, upper_split;
    };

    // The level of one band with its history, box and grids; returns its estimated cost.
    double plan_band(const PlanInputs& inputs, const Band& band, LevelPlan& plan) {
      const std::vector<PoseNode>& lattice = *inputs.lattice;
      const WakeClock& clock = inputs.clock;
      plan.support_low = band.low;
      plan.support_high = band.high;
      plan.lower_split = band.lower_split;
      plan.upper_split = band.upper_split;

      // The step: the rule at the band's top, as a power-of-two multiple of the cap's step.
      const double band_rule_s = rule_time_step(band.high, inputs.reference_speed_mps);
      int multiple = 0;
      while (inputs.unrefined_step_s * std::exp2(multiple + 1) <= band_rule_s * (1.0 + 1e-12))
        ++multiple;
      plan.step_s = inputs.step_s * std::exp2(multiple);
      plan.lattice_stride = 1 << multiple;
      const double span_s = clock.emission_end_s - clock.emission_start_s;
      const auto total_steps = static_cast<std::int32_t>(std::floor(span_s / plan.step_s + 1e-9));

      // The oldest source whose band can reach the region: a band above k travels at most at
      // 1/2 sqrt(g / k); the lowest band keeps every source.
      const double reach_mps =
          band.low > 0.0 ? kReachSafety * 0.5 * std::sqrt(kStandardGravity / band.low) : kInfinity;
      const double length_m = inputs.body_x_max_m - inputs.body_x_min_m;
      double oldest_s = kInfinity;
      for (const PoseNode& node : lattice) {
        if (node.time_s > clock.emission_end_s) break;
        if (!(node.speed_mps > 0.0) || node.time_s >= oldest_s) continue;
        if (hull_distance(inputs, node) <=
            reach_mps * (clock.emission_end_s - node.time_s) + length_m)
          oldest_s = node.time_s;
      }
      if (!std::isfinite(oldest_s)) {
        plan.first_step = total_steps;
        plan.step_count = 0;
      } else {
        plan.first_step = std::clamp(static_cast<std::int32_t>(std::floor(
                                         (oldest_s - clock.emission_start_s) / plan.step_s)),
                                     0,
                                     total_steps);
        plan.step_count = total_steps - plan.first_step;
      }
      const double kept_from_s = clock.emission_start_s + plan.first_step * plan.step_s;
      const auto pre = static_cast<std::int32_t>(
          std::floor((inputs.accumulate_until_s - clock.emission_start_s) / plan.step_s + 1e-9));
      plan.accumulated_steps = std::clamp(pre - plan.first_step, 0, plan.step_count);

      // The box: the region and every kept source, widened by the spread of their waves (half
      // the largest speed for the lowest band, whose slow components dominate).
      Box box = inputs.region;
      for (const PoseNode& node : lattice) {
        if (node.time_s < kept_from_s || node.time_s > clock.emission_end_s) continue;
        const double cosine = std::cos(node.heading_rad), sine = std::sin(node.heading_rad);
        const double x = node.x_m - clock.current_mps[0] * node.time_s;
        const double y = node.y_m - clock.current_mps[1] * node.time_s;
        extend(box, x + inputs.body_x_min_m * cosine, y + inputs.body_x_min_m * sine);
        extend(box, x + inputs.body_x_max_m * cosine, y + inputs.body_x_max_m * sine);
      }
      const double spread_mps =
          std::isfinite(reach_mps) ? reach_mps : kLowestBandSpread * inputs.max_speed_mps;
      const double margin_m = spread_mps * std::max(0.0, clock.emission_end_s - kept_from_s) +
                              length_m + 4.0 * kPi / band.high;
      double cost = 0.0;
      std::int64_t rectangle = 1, synthesis = 1;
      for (int axis = 0; axis < 2; ++axis) {
        plan.origin_m[axis] = box.min_m[axis] - margin_m;
        const double period = box.max_m[axis] - box.min_m[axis] + 2.0 * margin_m;
        const double dk = 2.0 * kPi / period;
        plan.modes[axis] = std::max(1, static_cast<std::int32_t>(std::floor(band.high / dk)));
        plan.fine[axis] =
            fft_size(static_cast<std::int64_t>(kOversampling) * (2 * plan.modes[axis] + 1));
        plan.period_m[axis] = period;
        rectangle *= 2 * plan.modes[axis] + 1;
        synthesis *= plan.fine[axis];
      }
      cost = static_cast<double>(rectangle) * std::max(plan.step_count, 1) +
             kSynthesisWeight * static_cast<double>(synthesis);
      return cost;
    }
  }  // namespace

  double distance_to_box(const Box& box, double x_m, double y_m) {
    const double dx = std::max({box.min_m[0] - x_m, 0.0, x_m - box.max_m[0]});
    const double dy = std::max({box.min_m[1] - y_m, 0.0, y_m - box.max_m[1]});
    return std::hypot(dx, dy);
  }

  std::int32_t fft_size(std::int64_t size) {
    for (std::int64_t candidate = std::max<std::int64_t>(size, 1);; ++candidate) {
      std::int64_t rest = candidate;
      for (const std::int64_t factor : {2, 3, 5, 7})
        while (rest % factor == 0) rest /= factor;
      if (rest == 1) return static_cast<std::int32_t>(candidate);
    }
  }

  Status sample_track(const IKinematics& track,
                      Epoch epoch,
                      double time_origin_s,
                      double first_s,
                      double spacing_s,
                      std::int64_t count,
                      const double (&current_mps)[2],
                      std::vector<PoseNode>& out) noexcept {
    try {
      out.assign(static_cast<std::size_t>(std::max<std::int64_t>(count, 0)), PoseNode{});
      std::vector<double> times, position, velocity, attitude;
      for (std::int64_t start = 0; start < count; start += kPoseChunk) {
        const std::int64_t rows = std::min(kPoseChunk, count - start);
        times.resize(static_cast<std::size_t>(rows));
        position.assign(static_cast<std::size_t>(3 * rows), 0.0);
        velocity.assign(static_cast<std::size_t>(3 * rows), 0.0);
        attitude.assign(static_cast<std::size_t>(4 * rows), 0.0);
        for (std::int64_t row = 0; row < rows; ++row)
          times[static_cast<std::size_t>(row)] =
              time_origin_s + first_s + spacing_s * static_cast<double>(start + row);
        const Status status = track.pose(epoch,
                                         host_view(times.data(), rows, 0),
                                         host_view(position.data(), rows, 3),
                                         host_view(velocity.data(), rows, 3),
                                         host_view(attitude.data(), rows, 4),
                                         TensorView{});
        if (!is_ok(status)) return status;
        for (std::int64_t row = 0; row < rows; ++row) {
          const auto r = static_cast<std::size_t>(row);
          PoseNode& node = out[static_cast<std::size_t>(start + row)];
          node.time_s = first_s + spacing_s * static_cast<double>(start + row);
          node.x_m = position[3 * r];
          node.y_m = position[3 * r + 1];
          node.velocity_x_mps = velocity[3 * r];
          node.velocity_y_mps = velocity[3 * r + 1];
          const double w = attitude[4 * r], x = attitude[4 * r + 1], y = attitude[4 * r + 2],
                       z = attitude[4 * r + 3];
          node.heading_rad = std::atan2(2.0 * (x * y + z * w), 1.0 - 2.0 * (y * y + z * z));
          node.speed_mps = (node.velocity_x_mps - current_mps[0]) * std::cos(node.heading_rad) +
                           (node.velocity_y_mps - current_mps[1]) * std::sin(node.heading_rad);
          if (!std::isfinite(node.x_m) || !std::isfinite(node.y_m) ||
              !std::isfinite(node.velocity_x_mps) || !std::isfinite(node.velocity_y_mps) ||
              !std::isfinite(node.heading_rad))
            return failure(StatusCode::invalid_argument,
                           "curf.wake.vessels: a vessel track has no finite pose");
        }
      }
      for (std::size_t index = 1; index < out.size(); ++index) {
        const double jump = out[index].heading_rad - out[index - 1].heading_rad;
        out[index].heading_rad -= 2.0 * kPi * std::round(jump / (2.0 * kPi));
      }
      for (std::size_t index = 0; index < out.size(); ++index) {
        const std::size_t before = index > 0 ? index - 1 : index;
        const std::size_t after = index + 1 < out.size() ? index + 1 : index;
        const double width = out[after].time_s - out[before].time_s;
        out[index].heading_rate_rad_s =
            width > 0.0 ? (out[after].heading_rad - out[before].heading_rad) / width : 0.0;
      }
      return success();
    } catch (...) {
      return failure(StatusCode::out_of_memory, "curf.wake.vessels: track sampling failed");
    }
  }

  std::vector<LevelPlan> plan_levels(const PlanInputs& inputs) {
    std::vector<LevelPlan> best;
    if (!(inputs.reference_speed_mps > 0.0) || !(inputs.k_cap_rad_m > 0.0)) return best;
    const double k0 = kStandardGravity / (inputs.reference_speed_mps * inputs.reference_speed_mps);
    double best_cost = kInfinity;
    for (int splits = 0; splits <= kMaxSplits; ++splits) {
      const double lowest_split = inputs.k_cap_rad_m / std::exp2(splits);
      if (splits > 0 && lowest_split / std::numbers::sqrt2 < 0.25 * k0) break;
      std::vector<LevelPlan> plans(static_cast<std::size_t>(splits) + 1);
      double cost = 0.0;
      for (int band = 0; band <= splits; ++band) {
        const double upper = band == 0 ? 0.0 : inputs.k_cap_rad_m / std::exp2(band);
        const double lower = band == splits ? 0.0 : inputs.k_cap_rad_m / std::exp2(band + 1);
        const Band edges{lower > 0.0 ? lower / std::numbers::sqrt2 : 0.0,
                         upper > 0.0 ? upper * std::numbers::sqrt2 : inputs.k_cap_rad_m,
                         lower,
                         upper};
        cost += plan_band(inputs, edges, plans[static_cast<std::size_t>(band)]);
      }
      if (cost < best_cost) {
        best_cost = cost;
        best = std::move(plans);
      }
    }
    return best;
  }

  std::vector<HistoryStep> level_steps(const PlanInputs& inputs, const LevelPlan& plan) {
    std::vector<HistoryStep> steps(static_cast<std::size_t>(plan.step_count));
    const std::vector<PoseNode>& lattice = *inputs.lattice;
    for (std::int32_t index = 0; index < plan.step_count; ++index) {
      const std::int64_t step = plan.first_step + index;
      const auto node_index = static_cast<std::size_t>((2 * step + 1) * plan.lattice_stride);
      const PoseNode& node = lattice[std::min(node_index, lattice.size() - 1)];
      HistoryStep& out = steps[static_cast<std::size_t>(index)];
      out.tau_s = inputs.clock.emission_start_s + (static_cast<double>(step) + 0.5) * plan.step_s;
      out.x_m = node.x_m - inputs.clock.current_mps[0] * out.tau_s - plan.origin_m[0];
      out.y_m = node.y_m - inputs.clock.current_mps[1] * out.tau_s - plan.origin_m[1];
      out.cos_heading = static_cast<float>(std::cos(node.heading_rad));
      out.sin_heading = static_cast<float>(std::sin(node.heading_rad));
      const double speed = node.speed_mps > 0.0 ? node.speed_mps : 0.0;
      out.weight_speed = static_cast<float>(plan.step_s * speed);
      out.closure_m = static_cast<float>(0.5 * kPi * speed * speed / kStandardGravity);
      out.width_s = static_cast<float>(plan.step_s);
      out.velocity_x_mps = static_cast<float>(node.velocity_x_mps - inputs.clock.current_mps[0]);
      out.velocity_y_mps = static_cast<float>(node.velocity_y_mps - inputs.clock.current_mps[1]);
    }
    return steps;
  }

}  // namespace curf::wake::kelvin
