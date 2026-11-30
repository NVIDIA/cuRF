// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The rules of one dwell that depend on the mode: its timing and the instants it
 * queries, its IDs and their bounds, the trajectories whose knots must cover it, and whether
 * its pipeline can run a second dwell.
 *
 * Each rule is a switch on ConfigData::mode. Pulse-Doppler and SAR (both domains) share one
 * implementation, since a SAR collection is the pulse-Doppler pipeline without history pulses:
 * the timeline's fixed-PRF or staggered arithmetic with history fill pulses, the base
 * transmission IDs plus a running offset, and the knots of the targets and of each platform.
 * The stepped-frequency timeline generates the same fixed-PRF times and takes no ID offset:
 * its dwells carry the offset IDs in the scenario's transmission IDs instead (pipeline.cpp),
 * with the same arithmetic here. FMCW has its own: the dechirped timeline's ramp schedule
 * (computed by the radio functions the timeline calls, so the times agree bit for bit), ramp
 * IDs from the first window moved by the running offset, and the same knots.
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <new>
#include <optional>
#include <string>
#include <vector>

#include "internal.hpp"
#include "radio/knot_rules.hpp"

namespace curf::simulator_detail {
  namespace {
    constexpr std::int64_t kInt64Max = std::numeric_limits<std::int64_t>::max();
    constexpr Status kUnsupportedMode = unsupported("the Simulator does not support this mode");

    // Exact instants, as the sampled motion and the point scene compare query and knot times
    // (radio/knot_rules.hpp): epoch + offset_s without rounding.
    using Instant = scene::detail::MotionInstant;
    using scene::detail::compare;
    bool instant(Epoch epoch, double offset_s, Instant& out) noexcept {
      return is_ok(scene::detail::motion_instant(epoch, offset_s, out));
    }

    // Pulse-Doppler and SAR, as the timeline's generated timing: from start_time_s = 0, fixed
    // PRF at start + i * PRI, a staggered pattern by running sums; fills precede pulse zero.
    // Explicit times (no fills) end as the timeline's explicit_end computes; the dwell queries
    // its start (the point scene's snapshot at the block epoch, before the first pulse at or
    // after 0) to its last pulse.
    Status pulse_timing(const TimingData& timing, DwellTiming& out) {
      const Timing& t = timing.value;
      const std::vector<double>& pattern = timing.pri_pattern_s;
      const std::int64_t fills = t.history_pulses > 0 ? t.history_pulses + 1 : 0;
      const double start_s = 0.0;
      double end_s = start_s, last_s = start_s, first_s = start_s;
      if (!timing.pulse_times_s.empty()) {
        if (!explicit_end(timing.pulse_times_s,
                          t.sample_delay_s,
                          t.samples,
                          t.sample_rate_hz,
                          end_s))
          return invalid("the dwell duration is not representable");
        last_s = timing.pulse_times_s.back();
        first_s = std::min(timing.pulse_times_s.front(), start_s);
        last_s = std::max(last_s, start_s);
      } else if (pattern.empty()) {
        const double pri_s = 1 / t.prf_hz;
        end_s = start_s + static_cast<double>(t.pulses) * pri_s;
        last_s = t.pulses > 1 ? start_s + static_cast<double>(t.pulses - 1) * pri_s : start_s;
        if (fills) first_s = start_s + static_cast<double>(-fills) * pri_s;
      } else {
        double nominal = start_s;
        for (std::int64_t i = 0; i < t.pulses; ++i) {
          if (i == t.pulses - 1) last_s = nominal;
          nominal = nominal + pattern[static_cast<std::size_t>(i) % pattern.size()];
        }
        end_s = nominal;
      }
      if (!std::isfinite(end_s) || std::abs(end_s) > 0x1p32 || !std::isfinite(first_s))
        return invalid("the dwell duration is not representable");
      // Without explicit IDs pulse i has ID i + 1, so the largest is the pulse count.
      const std::vector<std::int64_t>& ids = timing.transmission_ids;
      if (ids.empty() && t.pulses < 1) return invalid("the dwell has no pulses");
      // The fills take the IDs after the largest receive ID, so max(T) is that ID plus the
      // fill count.
      const std::int64_t largest =
          ids.empty() ? t.pulses : *std::max_element(ids.begin(), ids.end());
      if (largest > kInt64Max - fills) return work_limit("the dwell's transmission IDs overflow");
      DwellTiming result;
      result.end_s = end_s;
      result.end_ns = std::llround(end_s * 1e9);
      result.first_query_s = first_s - t.jitter_bound_s;
      result.last_query_s = last_s + t.jitter_bound_s;
      result.step = largest + fills;
      out = result;
      return success();
    }

    // FMCW, as the dechirped timeline generates it: every declared ramp from the first window
    // on is one window (the first window is the first declared ramp, so there is no fill), at
    // its ramp start. The targets are queried at the ramp starts and at the dwell's start (the
    // point scene's snapshot at the block epoch), the platforms at the ramp starts only. The
    // dwell lasts N ramp intervals (sawtooth) or N / 2 pair periods (triangle), after
    // origin_s when it is positive: computed as the timeline computes the end of a schedule
    // with origin max(origin_s, 0), one interval after its last ramp's start (sawtooth) or at
    // its next pair's start (triangle). So the duration is positive, and the next dwell's first
    // ramp starts one interval (or pair period) after this dwell's last when origin_s is at most
    // 0, and one interval (or pair period) plus origin_s after it when origin_s is positive:
    // dwells never overlap. The first window is the base ID of ramp 0.
    Status ramp_timing(const ConfigData& config, const TimingData& timing, DwellTiming& out) {
      const Timing& t = timing.value;
      if (t.pulses < 1) return invalid("the dwell has no ramps");
      radio::FmcwSchedule schedule{};
      double first_s = 0, last_s = 0;
      if (!is_ok(fmcw_schedule(config.ramp, timing, schedule)) ||
          !is_ok(radio::fmcw_ramp_start(schedule, 0, first_s)) ||
          !is_ok(radio::fmcw_ramp_start(schedule, t.pulses - 1, last_s)))
        return invalid("the dechirped timeline refuses the ramp schedule");
      double end_s = 0;
      if (config.ramp.value.origin_s > 0) {
        end_s = fmcw_end(schedule, last_s);
      } else {
        RampData unshifted;
        unshifted.value = config.ramp.value;
        unshifted.value.origin_s = 0;
        radio::FmcwSchedule shifted{};
        double shifted_last_s = 0;
        if (!is_ok(fmcw_schedule(unshifted, timing, shifted)) ||
            !is_ok(radio::fmcw_ramp_start(shifted, t.pulses - 1, shifted_last_s)))
          return invalid("the dechirped timeline refuses the ramp schedule");
        end_s = fmcw_end(shifted, shifted_last_s);
      }
      if (!std::isfinite(end_s) || std::abs(end_s) > 0x1p32 || !std::isfinite(first_s))
        return invalid("the dwell duration is not representable");
      if (!(end_s > 0) || std::llround(end_s * 1e9) < 1)
        return invalid("the dwell lasts less than one nanosecond");
      if (t.first_window < 1 || t.first_window > kInt64Max - (t.pulses - 1))
        return work_limit("the dwell's transmission IDs overflow");
      DwellTiming result;
      result.end_s = end_s;
      result.end_ns = std::llround(end_s * 1e9);
      // The point scene also takes a snapshot at the block epoch, the dwell's start, so the
      // queried instants include 0 whatever the origin.
      result.first_query_s = first_s < 0 ? first_s : 0.0;
      result.last_query_s = last_s > 0 ? last_s : 0.0;
      result.step = t.first_window + (t.pulses - 1);
      out = result;
      return success();
    }

    // Pulse-Doppler and SAR: pulse i has base ID transmission_ids[i], or i + 1 without a list.
    void pulse_ids(const TimingData& timing, std::int64_t offset, std::vector<std::int64_t>& out) {
      if (timing.transmission_ids.empty()) {
        out.resize(static_cast<std::size_t>(std::max<std::int64_t>(timing.value.pulses, 0)));
        for (std::size_t i = 0; i < out.size(); ++i)
          out[i] = static_cast<std::int64_t>(i) + 1 + offset;
      } else {
        out = timing.transmission_ids;
        for (std::int64_t& id : out) id += offset;
      }
    }

    // One trajectory whose knots the dwell queries, and how a refusal names it.
    struct Covered {
      Epoch reference{};
      const std::vector<double>* times = nullptr;
      std::string path;
      const char* message = "";
    };

    // Calls `visit` with each trajectory of `config` the dwell queries: the targets' shared
    // knots when there is a target, and the knots of each platform that has some (a platform
    // without knots is static): the monostatic platform, or the transmitter and the receiver,
    // named by their index in SimulatorConfig::platforms. One interval covers them all: the
    // receiver is queried at its windows' reference times, the transmit times of the pulses,
    // which the transmit times of the history fills only widen.
    template <class Visit>
    void each_trajectory(const ConfigData& config, Visit&& visit) {
      if (!config.targets.targets.empty())
        visit(Covered{config.targets.reference,
                      &config.targets.times_s,
                      "targets.times",
                      "the target knots do not cover the instants the dwell queries "
                      "(Simulator::next_dwell)"});
      const TrajectoryData& platform = config.platform.trajectory;
      if (!platform.times_s.empty())
        visit(config.receiver_platform
                  ? Covered{platform.reference,
                            &platform.times_s,
                            coverage_path(config.platform.index),
                            "the transmitter platform's knots do not cover the instants the "
                            "dwell queries (Simulator::next_dwell)"}
                  : Covered{platform.reference,
                            &platform.times_s,
                            "platform.times",
                            "the platform knots do not cover the instants the dwell queries "
                            "(Simulator::next_dwell)"});
      if (config.receiver_platform && !config.receiver_platform->trajectory.times_s.empty())
        visit(Covered{config.receiver_platform->trajectory.reference,
                      &config.receiver_platform->trajectory.times_s,
                      coverage_path(config.receiver_platform->index),
                      "the receiver platform's knots do not cover the instants the dwell "
                      "queries (Simulator::next_dwell)"});
      // The knots of every sampled motion model the dwell evaluates; the other kinds
      // extrapolate.
      for (std::size_t i = 0; i < config.motions.size(); ++i) {
        const MotionData& motion = config.motions[i];
        if (motion.value.kind != MotionKind::sampled || !motion_queried(config, i)) continue;
        visit(Covered{motion.trajectory.reference,
                      &motion.trajectory.times_s,
                      "motions[" + std::to_string(i) + "].trajectory.times",
                      "the sampled motion model's knots do not cover the instants the dwell "
                      "queries (Simulator::next_dwell)"});
      }
    }

    void describe(config::Error& error, const char* path, const char* message) noexcept {
      std::snprintf(error.path, sizeof(error.path), "%s", path);
      std::snprintf(error.message, sizeof(error.message), "%s", message);
    }
  }  // namespace

  bool explicit_end(std::span<const double> times_s,
                    double sample_delay_s,
                    std::int64_t samples,
                    double sample_rate_hz,
                    double& end_s) noexcept {
    if (times_s.empty()) return false;
    double pri_s = 0;
    const bool uniform = uniform_times(times_s, pri_s);
    // collection_end_s: the sample axis of the scenario's timeline, axis0 = sample_delay_s and
    // axis_step = 1 / sample_rate_hz, with its int32 sample count.
    const double last_s = times_s.back();
    const double axis_step = 1 / sample_rate_hz;
    const auto count = static_cast<std::int32_t>(samples);
    const double end = uniform ? last_s + pri_s : last_s + sample_delay_s + count * axis_step;
    if (!std::isfinite(end) || std::abs(end) > 0x1p32) return false;
    end_s = end;
    return true;
  }

  bool uniform_times(std::span<const double> times_s, double& pri_s) noexcept {
    // The timeline's uniform_interval: every interval within 64 ulp of the first, scaled by
    // the larger time or the interval, with two or more pulses.
    const std::size_t windows = times_s.size();
    pri_s = windows >= 2 ? times_s[1] - times_s[0] : 0;
    bool uniform = windows >= 2 && std::isfinite(pri_s) && pri_s > 0;
    for (std::size_t i = 1; uniform && i < windows; ++i) {
      const double interval_s = times_s[i] - times_s[i - 1];
      const double scale = std::max({std::abs(times_s[i]), std::abs(times_s[i - 1]), pri_s});
      uniform = std::isfinite(interval_s) &&
                std::abs(interval_s - pri_s) <= 64 * std::numeric_limits<double>::epsilon() * scale;
    }
    return uniform;
  }

  Status fmcw_chirp(const RampData& ramp, radio::FmcwChirp& out) noexcept {
    radio::FmcwChirpSpec spec{};
    spec.slope_hz_per_s = ramp.value.slope_hz_per_s;
    spec.nominal_ramp_duration_s = ramp.value.duration_s;
    spec.triangle = ramp.value.sweep == Sweep::triangle;
    spec.author_sample_rate_hz = ramp.value.author_sample_rate_hz;
    return radio::prepare_fmcw_chirp(spec, out);
  }

  Status fmcw_schedule(const RampData& ramp,
                       const TimingData& timing,
                       radio::FmcwSchedule& out) noexcept {
    radio::FmcwChirp chirp{};
    const Status status = fmcw_chirp(ramp, chirp);
    if (!is_ok(status)) return status;
    // The timeline's schedule as the scenario expands it: prf_hz is the ramp rate, so a
    // sawtooth ramp every 1 / prf_hz and a triangle pair every 2 / prf_hz; the waveform's
    // support and authoring rate; the authored schedule keys.
    radio::FmcwScheduleSpec spec{};
    spec.origin_s = ramp.value.origin_s;
    spec.first_ramp_id = 0;
    spec.ramp_count = timing.value.pulses;
    spec.ramp_duration_s = chirp.ramp_duration_s;
    spec.pairs = chirp.law_count == 2;
    spec.author_sample_rate_hz = chirp.laws[0].author_sample_rate_hz;
    if (spec.pairs) {
      spec.has_sweep_interval = true;
      spec.sweep_interval_s = 2 / timing.value.prf_hz;
    } else {
      spec.interval_s = 1 / timing.value.prf_hz;
    }
    return radio::prepare_fmcw_schedule(spec, out);
  }

  double fmcw_end(const radio::FmcwSchedule& schedule, double last_start_s) noexcept {
    // A pair's next start, as the schedule places pair j (up ramp) at origin + j * period.
    if (schedule.spec.pairs) {
      const std::int64_t pairs = schedule.spec.ramp_count / 2;
      return schedule.spec.origin_s + static_cast<double>(pairs) * schedule.period_s;
    }
    return last_start_s + schedule.period_s;
  }

  DwellShape dwell_shape(const ConfigData& config, const DwellIdentity& identity) noexcept {
    DwellShape shape;
    shape.channels = config.antenna.has_array
                         ? static_cast<std::int64_t>(config.antenna.rx_offsets_body_m.size())
                         : 1;
    shape.windows = config.timing.value.pulses;
    shape.samples = config.timing.value.samples;
    shape.first_window = config.timing.value.first_window;
    // FMCW moves its first window (the first ramp ID) by the offset; check_identity bounds it.
    if (config.mode == Mode::fmcw)
      shape.first_window = identity.id_offset > kInt64Max - shape.first_window
                               ? kInt64Max
                               : shape.first_window + identity.id_offset;
    return shape;
  }

  Status dwell_timing(const ConfigData& config,
                      const TimingData& timing,
                      DwellTiming& out) noexcept {
    try {
      switch (config.mode) {
        case Mode::pulse_doppler:
        case Mode::sar:
          return pulse_timing(timing, out);
        case Mode::fmcw:
          return ramp_timing(config, timing, out);
      }
      return kUnsupportedMode;
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
    }
  }

  void receive_ids(const ConfigData& config, std::int64_t offset, std::vector<std::int64_t>& out) {
    switch (config.mode) {
      case Mode::pulse_doppler:
      case Mode::sar:
        pulse_ids(config.timing, offset, out);
        return;
      case Mode::fmcw: {
        // Ramp i has the ID first window + offset + i.
        const std::int64_t first = config.timing.value.first_window + offset;
        out.resize(static_cast<std::size_t>(std::max<std::int64_t>(config.timing.value.pulses, 0)));
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = first + static_cast<std::int64_t>(i);
        return;
      }
    }
    out.clear();
  }

  Status check_identity(const ConfigData& config,
                        const DwellTiming& timing,
                        const DwellIdentity& identity,
                        const char*& path) noexcept {
    // The collection counter runs out at INT64_MAX in every mode.
    path = "timing.collection_id";
    if (identity.collection_id < 1 || identity.collection_id == kInt64Max)
      return work_limit("the dwell's collection or transmission IDs overflow");
    const auto offset_ids = [&] {
      // T + O for this dwell and O + max(T) for the next one stay representable.
      path = "timing.transmission_ids";
      if (identity.id_offset < 0 || timing.step <= 0 ||
          identity.id_offset > kInt64Max - timing.step)
        return work_limit("the dwell's collection or transmission IDs overflow");
      return success();
    };
    switch (config.mode) {
      case Mode::pulse_doppler:
      case Mode::sar:
        return offset_ids();
      case Mode::fmcw: {
        // The ramps F + O to F + O + N - 1 and the next offset O + max(T) stay representable,
        // and so does F + O + N, the end of the declared ramps the dechirped timeline checks:
        // one ID more than the offset rule above.
        path = "timing.first_window";
        const auto tx = config.ramp.ddm()
                            ? static_cast<std::int64_t>(
                                  std::max<std::size_t>(config.antenna.tx_offsets_body_m.size(), 1))
                            : 1;
        if (identity.id_offset < 0 || timing.step <= 0 ||
            identity.id_offset > kInt64Max / tx - 1 - timing.step)
          return work_limit("the dwell's collection or transmission IDs overflow");
        return success();
      }
    }
    path = "mode";
    return kUnsupportedMode;
  }

  DwellIdentity following(const DwellIdentity& identity, const DwellTiming& timing) noexcept {
    return {identity.epoch,
            identity.collection_id + 1,
            identity.id_offset + timing.step,
            identity.motion_origin};
  }

  Status check_coverage(const ConfigData& config,
                        Epoch start,
                        const DwellTiming& timing,
                        config::Error& error) noexcept {
    Instant first{}, last{};
    if (!instant(start, timing.first_query_s, first) ||
        !instant(start, timing.last_query_s, last)) {
      describe(error, "start", "the dwell leaves the Epoch range");
      return invalid("the dwell leaves the Epoch range");
    }
    // The first trajectory that does not cover the dwell is refused.
    try {
      std::optional<Covered> refused;
      each_trajectory(config, [&](const Covered& trajectory) {
        const std::vector<double>& times = *trajectory.times;
        Instant front{}, back{};
        const bool covers = !times.empty() && instant(trajectory.reference, times.front(), front) &&
                            instant(trajectory.reference, times.back(), back) &&
                            compare(front, first) <= 0 && compare(back, last) >= 0;
        if (!covers && !refused) refused = trajectory;
      });
      if (!refused) return success();
      describe(error, refused->path.c_str(), refused->message);
      return invalid("a Simulator input is outside its range");
    } catch (const std::bad_alloc&) {
      describe(error, "", "out of memory");
      return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
    }
  }

  Status check_prepare_coverage(const ConfigData& config,
                                Epoch start,
                                const DwellTiming& timing,
                                config::Error& error) noexcept {
    try {
      // Calls `visit` with each motion model on the base chain of `index` (itself included).
      const auto chain = [&](std::size_t index, const auto& visit) {
        std::optional<std::size_t> at = index;
        for (std::size_t step = 0; at && step <= config.motions.size(); ++step) {
          visit(*at);
          const MotionModel& model = config.motions[*at].value;
          at = model.kind == MotionKind::oscillation || model.kind == MotionKind::seakeeping
                   ? model.base
                   : std::nullopt;
        }
      };
      // The first sampled model on a chain whose knots do not cover [first, last] seconds
      // after `start`.
      std::optional<std::size_t> refused;
      const char* message = "";
      const auto require = [&](std::size_t index, double first_s, double last_s, const char* why) {
        chain(index, [&](std::size_t at) {
          const MotionData& motion = config.motions[at];
          if (refused || motion.value.kind != MotionKind::sampled) return;
          const std::vector<double>& times = motion.trajectory.times_s;
          Instant first{}, last{}, front{}, back{};
          const bool covers = !times.empty() && instant(start, first_s, first) &&
                              instant(start, last_s, last) &&
                              instant(motion.trajectory.reference, times.front(), front) &&
                              instant(motion.trajectory.reference, times.back(), back) &&
                              compare(front, first) <= 0 && compare(back, last) >= 0;
          if (!covers) {
            refused = at;
            message = why;
          }
        });
      };
      // A seakeeping model reads its base over its response table when it is prepared.
      for (std::size_t i = 0; i < config.motions.size() && !refused; ++i) {
        const MotionData& motion = config.motions[i];
        if (motion.value.kind != MotionKind::seakeeping || !motion_queried(config, i)) continue;
        double before_s = 0, after_s = 0;
        seakeeping_margins(config, motion, before_s, after_s);
        // The table starts at the first window's time less the spin-up and two steps; the plain
        // scene (which binds every model as a body) reads every body's pose at the dwell's start,
        // which explicit pulse times may leave outside it (the model refuses such a pose while
        // the dwell runs, which fails it). The trajectory form, the schedule and the meshes read
        // a seakeeping model only within the table.
        const std::vector<double>& explicit_times =
            plain_scene(config) ? config.timing.pulse_times_s : std::vector<double>{};
        const double lead_s = before_s - std::max(0.0, -config.timing.value.sample_delay_s);
        if (!explicit_times.empty() && !(explicit_times.front() - lead_s <= 0)) {
          const std::string text =
              "with a seakeeping model (motions[" + std::to_string(i) +
              "]) the first pulse may come at most its response table's lead "
              "(the spin-up and two steps, " +
              std::to_string(lead_s) +
              " s) after the dwell's start, where the plain scene reads every body's pose";
          describe(error, "timing.pulse_times_s", text.c_str());
          return invalid("a Simulator input is outside its range");
        }
        if (motion.value.base)
          require(*motion.value.base,
                  timing.first_query_s - before_s,
                  timing.last_query_s + after_s,
                  "the sampled motion model's knots do not cover the response table of a "
                  "seakeeping model it is the base of: the dwell, with the spin-up before it "
                  "(SeakeepingMethod::wave_follower) and the receive span and one second after "
                  "it");
      }
      // The wake reads each vessel's track when it is prepared: over the dwell's windows and
      // their receive span, and with max_age_s that long before the dwell (the model checks the
      // tracks over [first - max_age_s, last] at prepare, wake_model.cpp; without the cap each
      // component's horizon, which only the model knows).
      if (config.wakes)
        for (const WakeVessel& vessel : config.wakes->vessels) {
          if (refused || vessel.mesh >= config.meshes.size()) continue;
          const std::optional<std::size_t> kinematics = config.meshes[vessel.mesh].value.kinematics;
          if (!kinematics) continue;
          const double history_s = config.wakes->value.max_age_s.value_or(0.0);
          require(*kinematics,
                  timing.first_query_s - history_s,
                  timing.last_query_s + receive_span(config),
                  "the sampled motion model's knots do not cover the instants a wake vessel's "
                  "track is read: the dwell and its last window's receive span, and "
                  "wakes.max_age_s before it");
        }
      if (!refused) return success();
      const std::string path = "motions[" + std::to_string(*refused) + "].trajectory.times";
      describe(error, path.c_str(), message);
      return invalid("a Simulator input is outside its range");
    } catch (const std::bad_alloc&) {
      describe(error, "", "out of memory");
      return failure(StatusCode::out_of_memory, "the Simulator is out of memory");
    }
  }

  const char* rearm_blocker(const ConfigData& config) noexcept {
    switch (config.mode) {
      case Mode::pulse_doppler:
        break;
      case Mode::fmcw:
        return "a dechirped timeline cannot restart for a next collection";
      case Mode::sar:
        if (config.domain == SampleDomain::frequency)
          return "a stepped-FD timeline cannot restart for a next collection";
        break;
    }
    if (config.receiver.value.phase_error) return "the phase-error effect does not support re-arm";
    return content_rearm_blocker(config);
  }
}  // namespace curf::simulator_detail
