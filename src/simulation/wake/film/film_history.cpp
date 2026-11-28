// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief One vessel's film history (film_history.hpp): the track table, the interval
 * parameters, the section and group layout, the fallback share and the foam chunks.
 */
#include "film/film_history.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <curf/core/diagnostics.hpp>
#include <limits>
#include <new>
#include <optional>

namespace curf::wake::film {
  namespace {
    constexpr double kInfinity = std::numeric_limits<double>::infinity();
    // Sections are at most this many sigma long; a group's grid spacing is this many sigma.
    constexpr double kSectionSigmas = 0.5;
    // A group's chord is at most this many sigma long, and on a curved path at most
    // 4 sqrt(R sigma), which keeps its sag from the chord near 2 sigma.
    constexpr double kGroupSigmas = 32.0;
    // A section reaches this many sigma: the 2D Gaussian beyond it holds below 1e-9.
    constexpr double kReachSigmas = 6.5;
    // The stern may move faster between nodes than at them.
    constexpr double kSpeedMargin = 1.1;
    constexpr int kChebyshevNodes = 24;

    TensorView host_tensor(void* data, DType dtype, std::int64_t rows, std::int64_t width = 0) {
      TensorView view{data,
                      dtype,
                      Device::host,
                      static_cast<std::uint8_t>(width != 0 ? 2 : 1),
                      0,
                      -1,
                      {rows}};
      if (width != 0) view.shape[1] = width;
      return view;
    }

    Status uncovered(std::int64_t mesh_id, double first_s, double last_s) noexcept {
      try {
        char line[320];
        std::snprintf(line,
                      sizeof(line),
                      "curf.wake.vessels: the track of mesh id %lld does not cover "
                      "[%.17g, %.17g] s after the collection epoch (the film history)",
                      static_cast<long long>(mesh_id),
                      first_s,
                      last_s);
        log(LogLevel::error, line);
      } catch (...) {  // NOLINT(bugprone-empty-catch): logging is best effort
      }
      return failure(StatusCode::invalid_argument,
                     "curf.wake.vessels: a vessel track does not cover the film history; "
                     "see the log for the mesh id");
    }

    double vector_length(const double* values, std::size_t node) {
      return std::hypot(values[2 * node], values[2 * node + 1]);
    }

    // Chebyshev interpolation of a smooth function on [low, high].
    class Chebyshev {
     public:
      template <typename Function>
      Chebyshev(double low, double high, const Function& function)
          : middle_(0.5 * (low + high)), half_(0.5 * (high - low)) {
        double values[kChebyshevNodes];
        for (int node = 0; node < kChebyshevNodes; ++node)
          values[node] = function(middle_ + half_ * std::cos(kPi * (node + 0.5) / kChebyshevNodes));
        for (int order = 0; order < kChebyshevNodes; ++order) {
          double sum = 0.0;
          for (int node = 0; node < kChebyshevNodes; ++node)
            sum += values[node] * std::cos(kPi * order * (node + 0.5) / kChebyshevNodes);
          coefficients_[order] = 2.0 * sum / kChebyshevNodes;
        }
      }

      double operator()(double value) const {
        const double x = std::clamp((value - middle_) / half_, -1.0, 1.0);
        double next = 0.0, after = 0.0;
        for (int order = kChebyshevNodes - 1; order >= 1; --order) {
          const double current = coefficients_[order] + 2.0 * x * next - after;
          after = next;
          next = current;
        }
        return 0.5 * coefficients_[0] + x * next - after;
      }

     private:
      double middle_;
      double half_;
      double coefficients_[kChebyshevNodes] = {};
    };

    struct WidthBounds {
      double diffusivity_low = kInfinity, diffusivity_high = 0.0;
      double entrainment_low = kInfinity, entrainment_high = 0.0;
      bool any = false;

      void add(const IntervalParameters& parameters) {
        diffusivity_low = std::min(diffusivity_low, parameters.diffusivity_m2_s);
        diffusivity_high = std::max(diffusivity_high, parameters.diffusivity_m2_s);
        entrainment_low = std::min(entrainment_low, parameters.entrainment_m_s);
        entrainment_high = std::max(entrainment_high, parameters.entrainment_m_s);
        any = true;
      }
    };

    bool emitting(const TrackTable& table, std::size_t interval) {
      return table.arc_m[interval + 1] > table.arc_m[interval];
    }
  }  // namespace

  double TrackTable::time_s(std::size_t node) const {
    return first_time_s + static_cast<double>(node) * kTrackStep_s;
  }

  std::size_t TrackTable::interval_of(double time, double& fraction) const {
    return static_cast<std::size_t>(
        table_interval(first_time_s, kTrackStep_s, static_cast<int>(node_count()), time, fraction));
  }

  double TrackTable::arc_at(double time) const {
    double fraction = 0.0;
    const std::size_t interval = interval_of(time, fraction);
    return arc_m[interval] + fraction * (arc_m[interval + 1] - arc_m[interval]);
  }

  Status covered_nodes(const IKinematics& track,
                       Epoch epoch,
                       std::int64_t first_node,
                       int direction,
                       std::int64_t count,
                       std::int64_t& covered) noexcept {
    covered = 0;
    if (count <= 0) return success();
    try {
      // One batch's buffers, reused: the probe holds kProbeBatch nodes at most, whatever the
      // count.
      const auto rows = static_cast<std::size_t>(std::min<std::int64_t>(count, kProbeBatch));
      std::vector<double> times(rows), position(3 * rows), velocity(3 * rows), attitude(4 * rows),
          angular(3 * rows);
      // The leading nodes [begin, end) of the batch with a finite pose, from one pose() call
      // over them; a call refused with invalid_argument (a time the model does not cover)
      // answers 0, and any other refusal (out_of_memory, internal, ...) is `error`.
      Status error = success();
      const auto leading = [&](std::size_t begin, std::size_t end) -> std::size_t {
        const auto n = static_cast<std::int64_t>(end - begin);
        const Status status = track.pose(epoch,
                                         host_tensor(times.data() + begin, DType::f64, n),
                                         host_tensor(position.data() + 3 * begin, DType::f64, n, 3),
                                         host_tensor(velocity.data() + 3 * begin, DType::f64, n, 3),
                                         host_tensor(attitude.data() + 4 * begin, DType::f64, n, 4),
                                         host_tensor(angular.data() + 3 * begin, DType::f64, n, 3));
        if (!is_ok(status)) {
          if (status.code != StatusCode::invalid_argument) error = status;
          return 0;
        }
        for (std::size_t node = begin; node < end; ++node) {
          bool finite = std::isfinite(attitude[4 * node + 3]);
          for (std::size_t i = 0; finite && i < 3; ++i)
            finite = std::isfinite(position[3 * node + i]) &&
                     std::isfinite(velocity[3 * node + i]) &&
                     std::isfinite(attitude[4 * node + i]) && std::isfinite(angular[3 * node + i]);
          if (!finite) return node - begin;
        }
        return end - begin;
      };
      while (covered < count) {
        const auto batch = static_cast<std::size_t>(
            std::min<std::int64_t>(count - covered, static_cast<std::int64_t>(rows)));
        for (std::size_t node = 0; node < batch; ++node)
          times[node] = static_cast<double>(
                            first_node + direction * (covered + static_cast<std::int64_t>(node))) *
                        kTrackStep_s;
        std::size_t good = leading(0, batch);
        if (!is_ok(error)) return error;
        // A model may refuse a call with any time it does not cover rather than answer NaN
        // there: then one node at a time, up to the first refused or nonfinite one.
        if (good == 0 && batch > 1)
          while (good < batch && leading(good, good + 1) == 1) ++good;
        if (!is_ok(error)) return error;
        covered += static_cast<std::int64_t>(good);
        if (good < batch) break;
      }
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory,
                     "curf.wake.vessels film track probe allocation failed");
    }
  }

  Status tabulate_track(const IKinematics& track,
                        std::int64_t mesh_id,
                        Epoch epoch,
                        double first_s,
                        double last_s,
                        double stern_x_m,
                        const double (&current_mps)[2],
                        TrackTable& table) noexcept {
    try {
      const auto first_node = static_cast<std::int64_t>(std::floor(first_s / kTrackStep_s)) - 2;
      const auto last_node = static_cast<std::int64_t>(std::ceil(last_s / kTrackStep_s)) + 2;
      const std::int64_t count = last_node - first_node + 1;
      const auto nodes = static_cast<std::size_t>(count);
      std::vector<double> times(nodes), position(3 * nodes), velocity(3 * nodes),
          attitude(4 * nodes), angular(3 * nodes);
      for (std::size_t node = 0; node < nodes; ++node)
        times[node] =
            static_cast<double>(first_node + static_cast<std::int64_t>(node)) * kTrackStep_s;
      const Status status = track.pose(epoch,
                                       host_tensor(times.data(), DType::f64, count),
                                       host_tensor(position.data(), DType::f64, count, 3),
                                       host_tensor(velocity.data(), DType::f64, count, 3),
                                       host_tensor(attitude.data(), DType::f64, count, 4),
                                       host_tensor(angular.data(), DType::f64, count, 3));
      // A refused time is a track that does not cover the history; other failures propagate.
      if (!is_ok(status) && status.code != StatusCode::invalid_argument) return status;
      bool finite = is_ok(status);
      for (std::size_t i = 0; finite && i < position.size(); ++i)
        finite =
            std::isfinite(position[i]) && std::isfinite(velocity[i]) && std::isfinite(angular[i]);
      for (std::size_t i = 0; finite && i < attitude.size(); ++i)
        finite = std::isfinite(attitude[i]);
      if (!finite) return uncovered(mesh_id, times.front(), times.back());

      TrackTable result;
      result.first_time_s = times.front();
      result.stern_m.resize(2 * nodes);
      result.stern_rate_mps.resize(2 * nodes);
      result.origin_m.resize(2 * nodes);
      result.origin_rate_mps.resize(2 * nodes);
      result.heading_rad.resize(nodes);
      result.heading_rate_rad_s.resize(nodes);
      result.arc_m.assign(nodes, 0.0);
      result.radius_m.assign(nodes, kInfinity);
      for (std::size_t node = 0; node < nodes; ++node) {
        const double* place = &position[3 * node];
        const double* motion = &velocity[3 * node];
        const double* quaternion = &attitude[4 * node];
        const double* spin = &angular[3 * node];
        // The body x axis in the scene frame (Hamilton quaternion w, x, y, z, body to scene).
        const double axis[3] = {
            1.0 - 2.0 * (quaternion[2] * quaternion[2] + quaternion[3] * quaternion[3]),
            2.0 * (quaternion[1] * quaternion[2] + quaternion[0] * quaternion[3]),
            2.0 * (quaternion[1] * quaternion[3] - quaternion[0] * quaternion[2])};
        const double stern[3] = {stern_x_m * axis[0], stern_x_m * axis[1], stern_x_m * axis[2]};
        // A body point moves at vel + w x R r.
        const double stern_velocity[2] = {motion[0] + spin[1] * stern[2] - spin[2] * stern[1],
                                          motion[1] + spin[2] * stern[0] - spin[0] * stern[2]};
        const double time = times[node];
        result.stern_m[2 * node] = place[0] + stern[0] - current_mps[0] * time;
        result.stern_m[2 * node + 1] = place[1] + stern[1] - current_mps[1] * time;
        result.stern_rate_mps[2 * node] = stern_velocity[0] - current_mps[0];
        result.stern_rate_mps[2 * node + 1] = stern_velocity[1] - current_mps[1];
        result.origin_m[2 * node] = place[0];
        result.origin_m[2 * node + 1] = place[1];
        result.origin_rate_mps[2 * node] = motion[0];
        result.origin_rate_mps[2 * node + 1] = motion[1];
        double heading = std::atan2(axis[1], axis[0]);
        if (node > 0) {
          const double previous = result.heading_rad[node - 1];
          heading += 2.0 * kPi * std::round((previous - heading) / (2.0 * kPi));
        }
        result.heading_rad[node] = heading;
        result.heading_rate_rad_s[node] = spin[2];
        if (node > 0) {
          // The reference point's water-frame displacement over the step.
          const double dx = place[0] - position[3 * node - 3] - current_mps[0] * kTrackStep_s;
          const double dy = place[1] - position[3 * node - 2] - current_mps[1] * kTrackStep_s;
          result.arc_m[node] = result.arc_m[node - 1] + std::hypot(dx, dy);
        }
      }

      // R = |c'|^3 / |c' x c''| of the water-frame stern path, c'' by central differences.
      for (std::size_t node = 0; node < nodes; ++node) {
        const std::size_t before = node > 0 ? node - 1 : node;
        const std::size_t after = node + 1 < nodes ? node + 1 : node;
        if (after == before) continue;
        const double span = static_cast<double>(after - before) * kTrackStep_s;
        const double* rate = result.stern_rate_mps.data();
        const double acceleration[2] = {(rate[2 * after] - rate[2 * before]) / span,
                                        (rate[2 * after + 1] - rate[2 * before + 1]) / span};
        const double speed = vector_length(rate, node);
        const double cross =
            std::fabs(rate[2 * node] * acceleration[1] - rate[2 * node + 1] * acceleration[0]);
        if (speed > 0.0 && cross > 0.0) result.radius_m[node] = speed * speed * speed / cross;
      }
      table = std::move(result);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "curf.wake.vessels film track allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "curf.wake.vessels film track failed");
    }
  }

  double mean_speed_mps(const TrackTable& table, double first_s, double last_s) {
    if (last_s > first_s)
      return (table.arc_at(last_s) - table.arc_at(first_s)) / (last_s - first_s);
    double fraction = 0.0;
    const std::size_t interval = table.interval_of(first_s, fraction);
    return (table.arc_m[interval + 1] - table.arc_m[interval]) / kTrackStep_s;
  }

  std::vector<IntervalParameters> interval_parameters(const VesselRules& rules,
                                                      const TrackTable& table) {
    const std::size_t intervals = table.node_count() - 1;
    std::vector<double> speeds(intervals);
    double low = kInfinity, high = 0.0;
    for (std::size_t interval = 0; interval < intervals; ++interval) {
      speeds[interval] = (table.arc_m[interval + 1] - table.arc_m[interval]) / kTrackStep_s;
      if (speeds[interval] > 0.0) {
        low = std::min(low, speeds[interval]);
        high = std::max(high, speeds[interval]);
      }
    }

    // The calibration scale S(U) depends on U only through sigma(a): one value at a constant
    // speed or a speed-free width, else a Chebyshev interpolant over the emitted speeds.
    const auto deposit_at = [&](double speed) {
      return calibrated_deposit_mol_m(rules.width(speed),
                                      rules.film_lifetime_s(),
                                      rules.bubble_lifetime_s());
    };
    const bool constant =
        !(high > low) || !rules.width_follows_speed() || high - low <= 1e-9 * high;
    const double constant_deposit = deposit_at(high > 0.0 ? 0.5 * (low + high) : 0.0);
    std::vector<IntervalParameters> result(intervals);
    std::optional<Chebyshev> deposit;
    if (!constant) deposit.emplace(low, high, deposit_at);
    for (std::size_t interval = 0; interval < intervals; ++interval) {
      const double speed = speeds[interval];
      const Width width = rules.width(speed);
      const Contents contents =
          rules.contents(deposit && speed > 0.0 ? (*deposit)(speed) : constant_deposit);
      result[interval] = {width.diffusivity_m2_s,
                          width.entrainment_m_s,
                          contents.film_source_mol_m,
                          contents.film_exchange_mol_m,
                          rules.foam_lifetime_s(speed)};
    }

    // An interval that emits nothing takes the parameters of the nearest emitting one, so a
    // section that spans a stop or a start keeps the width and contents of what it emitted.
    std::vector<std::ptrdiff_t> nearest(intervals, -1);
    std::ptrdiff_t last = -1;
    for (std::size_t interval = 0; interval < intervals; ++interval) {
      if (speeds[interval] > 0.0) last = static_cast<std::ptrdiff_t>(interval);
      nearest[interval] = last;
    }
    last = -1;
    for (std::size_t index = intervals; index-- > 0;) {
      if (speeds[index] > 0.0) {
        last = static_cast<std::ptrdiff_t>(index);
        continue;
      }
      const auto here = static_cast<std::ptrdiff_t>(index);
      if (last >= 0 && (nearest[index] < 0 || last - here < here - nearest[index]))
        nearest[index] = last;
    }
    for (std::size_t interval = 0; interval < intervals; ++interval)
      if (!(speeds[interval] > 0.0) && nearest[interval] >= 0)
        result[interval] = result[static_cast<std::size_t>(nearest[interval])];
    return result;
  }

  Status lay_out_sections(const TrackTable& table,
                          const std::vector<IntervalParameters>& intervals,
                          double sigma0_m,
                          double horizon_s,
                          double split_s,
                          double first_s,
                          double last_s,
                          SectionLayout& layout) noexcept {
    try {
      SectionLayout result;
      result.ages_s.push_back(0.0);
      WidthBounds bounds;
      for (std::size_t interval = 0; interval < intervals.size(); ++interval)
        if (emitting(table, interval)) bounds.add(intervals[interval]);
      double fastest = 0.0, tightest = kInfinity;
      for (std::size_t node = 0; node < table.node_count(); ++node) {
        fastest = std::max(fastest, vector_length(table.stern_rate_mps.data(), node));
        tightest = std::min(tightest, table.radius_m[node]);
      }
      fastest *= kSpeedMargin;
      if (!bounds.any || !(horizon_s > 0.0) || !(fastest > 0.0)) {
        layout = std::move(result);
        return success();
      }
      const auto lower_sigma = [&](double age_s) {
        return element_width_m(sigma0_m, bounds.diffusivity_low, bounds.entrainment_low, age_s);
      };

      // Sections: at most sigma / 2 of stern path each, at the narrowest width any element of
      // that age can have.
      double age = 0.0;
      while (age < horizon_s) {
        const double step = kSectionSigmas * lower_sigma(age) / fastest;
        double next = age + step;
        const double stop = split_s > age && split_s < horizon_s ? split_s : horizon_s;
        if (next > stop - 0.25 * step) next = stop;
        result.ages_s.push_back(next);
        age = next;
        if (static_cast<std::int64_t>(result.ages_s.size()) > kMaxSections)
          return failure(StatusCode::invalid_argument,
                         "curf.wake.vessels: the film history needs more than 2^22 sections; use a "
                         "larger initial_width_m or a shorter max_age_s");
      }

      // Groups: consecutive sections whose grid covers every time of the run.
      const std::int32_t sections = static_cast<std::int32_t>(result.ages_s.size()) - 1;
      std::int32_t first = 0;
      while (first < sections) {
        const double start_sigma = lower_sigma(result.ages_s[first]);
        double chord_limit = kGroupSigmas * start_sigma;
        if (std::isfinite(tightest))
          chord_limit = std::min(chord_limit, 4.0 * std::sqrt(tightest * start_sigma));
        std::int32_t end = first + 1;
        while (end < sections && end - first < kGroupSections &&
               fastest * (result.ages_s[end + 1] - result.ages_s[first]) <= chord_limit)
          ++end;
        const double youngest = result.ages_s[first];
        const double oldest = result.ages_s[end];

        // The widths of the group's elements at every time of the run.
        WidthBounds local;
        double fraction = 0.0;
        const std::size_t from = table.interval_of(first_s - oldest - kTrackStep_s, fraction);
        const std::size_t to = table.interval_of(last_s - youngest + kTrackStep_s, fraction);
        for (std::size_t interval = from; interval <= to; ++interval)
          if (emitting(table, interval)) local.add(intervals[interval]);
        if (!local.any) local = bounds;
        const double narrowest =
            element_width_m(sigma0_m, local.diffusivity_low, local.entrainment_low, youngest);
        const double widest =
            element_width_m(sigma0_m, local.diffusivity_high, local.entrainment_high, oldest);

        GroupLayout group;
        group.first_section = first;
        group.first_age = first;
        group.section_count = end - first;
        const double spacing = kSectionSigmas * narrowest;
        const double chord = fastest * (oldest - youngest);
        const double bend = std::isfinite(tightest)
                                ? std::min(0.5 * chord, 1.5 * chord * chord / (8.0 * tightest))
                                : 0.0;
        const double half_length = 0.5 * chord + 0.05 * spacing;
        const double half_width = bend + 0.05 * spacing;
        const double reach = kReachSigmas * widest;
        group.spacing_m = static_cast<float>(spacing);
        group.half_length_m = static_cast<float>(half_length);
        group.half_width_m = static_cast<float>(half_width);
        group.nodes_along =
            2 * static_cast<std::int32_t>(std::ceil((half_length + reach) / spacing)) + 5;
        group.nodes_across =
            2 * static_cast<std::int32_t>(std::ceil((half_width + reach) / spacing)) + 5;
        group.node_offset = result.node_count;
        result.node_count += static_cast<std::int64_t>(group.nodes_along) * group.nodes_across;
        if (result.node_count > kMaxNodes)
          return failure(StatusCode::invalid_argument,
                         "curf.wake.vessels: the film history needs more than 2^27 grid nodes; use "
                         "a larger initial_width_m or a shorter max_age_s");
        result.groups.push_back(group);
        first = end;
      }
      layout = std::move(result);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "curf.wake.vessels film layout allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "curf.wake.vessels film layout failed");
    }
  }

  double fallback_share(const TrackTable& table,
                        const std::vector<IntervalParameters>& intervals,
                        const SectionLayout& layout,
                        double sigma0_m,
                        double time_s,
                        double horizon_s) {
    const std::size_t sections = layout.ages_s.size() - 1;
    if (sections == 0 || !(horizon_s > 0.0)) return 0.0;
    double share = 0.0;
    for (std::size_t section = 0; section < sections; ++section) {
      const double young = layout.ages_s[section];
      const double old = layout.ages_s[section + 1];
      if (old > horizon_s) break;
      const double middle = 0.5 * (young + old);
      double fraction = 0.0;
      const std::size_t interval = table.interval_of(time_s - middle, fraction);
      const IntervalParameters& parameters = intervals[interval];
      const double sigma = element_width_m(sigma0_m,
                                           parameters.diffusivity_m2_s,
                                           parameters.entrainment_m_s,
                                           middle);
      const double radius = std::min(table.radius_m[interval], table.radius_m[interval + 1]);
      if (5.0 * sigma >= radius) share += old - young;
    }
    return share / horizon_s;
  }

  double grid_fallback_share(const TrackTable& table,
                             const SectionLayout& layout,
                             double time_s,
                             double horizon_s) {
    if (layout.groups.empty() || !(horizon_s > 0.0)) return 0.0;
    const auto stern_at = [&](double time) {
      double fraction = 0.0;
      const std::size_t interval = table.interval_of(time, fraction);
      return hermite_point(table.stern_m.data(),
                           table.stern_rate_mps.data(),
                           static_cast<int>(interval),
                           fraction,
                           kTrackStep_s);
    };
    double share = 0.0;
    for (const GroupLayout& group : layout.groups) {
      const double* ages = layout.ages_s.data() + group.first_age;
      // The group's chord frame and its section endpoints, as the build kernel forms them.
      const PlanePoint young_end = stern_at(time_s - ages[0]);
      const PlanePoint old_end = stern_at(time_s - ages[group.section_count]);
      const PlanePoint origin{0.5 * (young_end.x + old_end.x), 0.5 * (young_end.y + old_end.y)};
      const double chord = std::hypot(young_end.x - old_end.x, young_end.y - old_end.y);
      const float axis_x =
          chord > 0.0 ? static_cast<float>((young_end.x - old_end.x) / chord) : 1.0F;
      const float axis_y =
          chord > 0.0 ? static_cast<float>((young_end.y - old_end.y) / chord) : 0.0F;
      float along = 0.0F, across = 0.0F;
      for (int boundary = 0; boundary <= group.section_count; ++boundary) {
        const PlanePoint point = stern_at(time_s - ages[boundary]);
        const auto x = static_cast<float>(point.x - origin.x);
        const auto y = static_cast<float>(point.y - origin.y);
        along = std::max(along, std::fabs(x * axis_x + y * axis_y));
        across = std::max(across, std::fabs(-x * axis_y + y * axis_x));
      }
      if (along <= group.half_length_m && across <= group.half_width_m) continue;
      share += std::min(ages[group.section_count], horizon_s) - std::min(ages[0], horizon_s);
    }
    return share / horizon_s;
  }

  std::vector<FoamChunk> foam_chunks(const TrackTable& table) {
    const std::size_t intervals = table.node_count() - 1;
    std::vector<FoamChunk> chunks((intervals + kFoamChunkIntervals - 1) / kFoamChunkIntervals);
    for (std::size_t chunk = 0; chunk < chunks.size(); ++chunk) {
      const std::size_t first = chunk * kFoamChunkIntervals;
      const std::size_t last = std::min(first + kFoamChunkIntervals, intervals);
      FoamChunk box{{kInfinity, kInfinity}, {-kInfinity, -kInfinity}};
      double fastest = 0.0;
      for (std::size_t node = first; node <= last; ++node) {
        for (int axis = 0; axis < 2; ++axis) {
          box.min_m[axis] = std::min(box.min_m[axis], table.stern_m[2 * node + axis]);
          box.max_m[axis] = std::max(box.max_m[axis], table.stern_m[2 * node + axis]);
        }
        fastest = std::max(fastest, vector_length(table.stern_rate_mps.data(), node));
      }
      // The cubic between two nodes stays within a step's travel of them.
      const double pad = fastest * kTrackStep_s;
      for (int axis = 0; axis < 2; ++axis) {
        box.min_m[axis] -= pad;
        box.max_m[axis] += pad;
      }
      chunks[chunk] = box;
    }
    return chunks;
  }

}  // namespace curf::wake::film
