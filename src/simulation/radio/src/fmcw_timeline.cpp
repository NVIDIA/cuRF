// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief FMCW ramp laws and checked O(1) lookup in a finite single-TX ramp schedule.
 *
 * Host setup code: resolves rounded triangle sampling and its trapezoidal turn
 * phase, and ramp timing by ID. Nothing here allocates per ramp or per
 * sample; scene queries, CUDA and FFTs live in the models and stages.
 */
#include <cfenv>
#include <cmath>
#include <curf/simulation/radio/fmcw_phase.cuh>
#include <limits>

namespace curf::radio {
  namespace {
    /** Start of the ramp at a zero-based row, in seconds from the epoch. */
    double ramp_start_s(const FmcwSchedule& schedule, std::int64_t index) {
      // A pair shares one origin; the down ramp starts L later. Pair idle
      // lives in period_s, never between the up and down ramps.
      if (!schedule.spec.pairs) return schedule.spec.origin_s + double(index) * schedule.period_s;
      const std::int64_t pair = index / 2;
      return (schedule.spec.origin_s + double(pair) * schedule.period_s) +
             (index % 2 ? schedule.spec.ramp_duration_s : 0.0);
    }

    /** The up (or sawtooth) law and, for a triangle, the down law. The slope
     * keeps B/T from the nominal duration, while L = n/fs is the actual support.
     */
    void ramp_laws(FmcwChirp& chirp) {
      WaveformForm::Fmcw up{};
      up.slope_hz_per_s = chirp.spec.slope_hz_per_s;
      up.author_sample_rate_hz = chirp.spec.author_sample_rate_hz;
      chirp.laws = {up, up};
      chirp.law_count = 1;
      if (!chirp.spec.triangle) return;

      const double slope_hz_per_s = chirp.spec.slope_hz_per_s;
      const double bandwidth_hz = slope_hz_per_s * chirp.spec.nominal_ramp_duration_s;
      up.final_up_bridge = true;
      up.bridge_start_s = double(chirp.ramp_samples - 1) / chirp.spec.author_sample_rate_hz;
      const double bridge_duration_s = chirp.ramp_duration_s - up.bridge_start_s;
      // The last up sample is at b = (n-1)/fs. Ramp frequency linearly from
      // k*b to B over [b, L] and integrate it: every sampled up value and the
      // trapezoidal turn phase are kept even when T*fs is not an integer or
      // n = 1, which a plain k*t^2/2 continuation would not do.
      up.bridge_slope_hz_per_s =
          (bandwidth_hz - slope_hz_per_s * up.bridge_start_s) / bridge_duration_s;

      // Down law: Pturn + B*v - k*v^2/2, storing Pturn modulo whole cycles.
      // The next up ramp restarts at zero, as the tiled pair does.
      WaveformForm::Fmcw down{};
      down.initial_frequency_hz = bandwidth_hz;
      down.slope_hz_per_s = -slope_hz_per_s;
      down.anchor_fraction = fmcw_modulation_phase_fraction(up, chirp.ramp_duration_s);
      down.author_sample_rate_hz = chirp.spec.author_sample_rate_hz;
      chirp.laws = {up, down};
      chirp.law_count = 2;
    }

    /** Reject a resolved copy whose derived fields do not match its spec. */
    Status check_resolved(const FmcwSchedule& schedule) {
      FmcwSchedule expected{};
      Status status = prepare_fmcw_schedule(schedule.spec, expected);
      if (!is_ok(status)) return status;
      return schedule.period_s == expected.period_s
                 ? success()
                 : invalid("resolved FMCW schedule differs from its specification");
    }

    /** Range check written to avoid int64 overflow. */
    bool contains(const FmcwSchedule& schedule, std::int64_t id) {
      return id >= schedule.spec.first_ramp_id &&
             id - schedule.spec.first_ramp_id < schedule.spec.ramp_count;
    }
  }  // namespace

  Status prepare_fmcw_chirp(const FmcwChirpSpec& spec, FmcwChirp& out) noexcept {
    if (!std::isfinite(spec.nominal_ramp_duration_s) || spec.nominal_ramp_duration_s <= 0 ||
        !std::isfinite(spec.slope_hz_per_s) || spec.slope_hz_per_s == 0)
      return invalid("FMCW ramp duration or slope is invalid");

    FmcwChirp chirp{};
    chirp.spec = spec;
    chirp.ramp_duration_s = spec.nominal_ramp_duration_s;
    if (spec.triangle) {
      if (std::fegetround() != FE_TONEAREST || spec.slope_hz_per_s <= 0 ||
          !std::isfinite(spec.author_sample_rate_hz) || spec.author_sample_rate_hz <= 0)
        return invalid("triangle needs a positive author rate and slope and ties-to-even");

      const double ramp_samples =
          std::nearbyint(spec.nominal_ramp_duration_s * spec.author_sample_rate_hz);
      if (!std::isfinite(ramp_samples) || ramp_samples < 1 || ramp_samples >= 0x1p62)
        return invalid("triangle rounded ramp count or doubled count overflows");
      chirp.ramp_samples = static_cast<std::int64_t>(ramp_samples);
      chirp.ramp_duration_s = double(chirp.ramp_samples) / spec.author_sample_rate_hz;

      // The first down sample is at B. Ties-to-even rounding gives n-1 < T*fs,
      // so the last up sample is below B, but its evaluated value is still
      // checked for finiteness and Nyquist.
      const double bandwidth_hz = spec.slope_hz_per_s * spec.nominal_ramp_duration_s;
      const double last_up_hz =
          spec.slope_hz_per_s * (double(chirp.ramp_samples - 1) / spec.author_sample_rate_hz);
      if (!std::isfinite(bandwidth_hz) || bandwidth_hz > 0.5 * spec.author_sample_rate_hz ||
          !std::isfinite(last_up_hz) || last_up_hz > 0.5 * spec.author_sample_rate_hz ||
          !std::isfinite(chirp.ramp_duration_s) || chirp.ramp_duration_s <= 0 ||
          !(double(chirp.ramp_samples - 1) / spec.author_sample_rate_hz < chirp.ramp_duration_s))
        return invalid("triangle frequency or support is not representable");
    } else if (spec.author_sample_rate_hz != 0) {
      return invalid("an analytic FMCW sweep has no authoring sample rate");
    }

    ramp_laws(chirp);
    for (int law = 0; law < chirp.law_count; ++law) {
      const WaveformForm::Fmcw& modulation = chirp.laws[law];
      if (!std::isfinite(modulation.anchor_fraction) ||
          !std::isfinite(modulation.bridge_slope_hz_per_s) ||
          !std::isfinite(fmcw_modulation_frequency_hz(modulation, chirp.ramp_duration_s)) ||
          !std::isfinite(fmcw_modulation_phase_fraction(modulation, chirp.ramp_duration_s)))
        return invalid("FMCW local modulation frequency or phase overflows");
    }
    out = chirp;
    return success();
  }

  Status prepare_fmcw_schedule(const FmcwScheduleSpec& spec, FmcwSchedule& out) noexcept {
    if (!std::isfinite(spec.origin_s) || spec.first_ramp_id < 0 || spec.ramp_count < 1 ||
        spec.first_ramp_id > INT64_MAX - (spec.ramp_count - 1) ||
        !std::isfinite(spec.ramp_duration_s) || spec.ramp_duration_s <= 0 ||
        !std::isfinite(spec.interval_s))
      return invalid("FMCW schedule extent, interval or ramp duration is invalid");

    FmcwSchedule schedule{};
    schedule.spec = spec;
    schedule.period_s = spec.interval_s;
    if (spec.pairs) {
      if (spec.ramp_count % 2 || !std::isfinite(spec.author_sample_rate_hz) ||
          spec.author_sample_rate_hz <= 0)
        return invalid("triangle pairs need complete pairs and a positive author rate");
      // The ramp is n samples long; recover n from L = n / fs.
      const double ramp_samples = std::nearbyint(spec.ramp_duration_s * spec.author_sample_rate_hz);
      if (std::fegetround() != FE_TONEAREST || !std::isfinite(ramp_samples) || ramp_samples < 1 ||
          ramp_samples >= 0x1p62)
        return invalid("triangle pair sample count is not representable");
      double interval_samples = 2 * ramp_samples;
      if (spec.has_sweep_interval) {
        const double authored = std::nearbyint(spec.sweep_interval_s * spec.author_sample_rate_hz);
        if (!std::isfinite(spec.sweep_interval_s) || !std::isfinite(authored) ||
            authored < interval_samples || authored >= 0x1p63)
          return invalid("triangle interval is shorter than its sampled pair or overflows");
        interval_samples = authored;
      }
      schedule.period_s = interval_samples / spec.author_sample_rate_hz;
      if (!std::isfinite(schedule.period_s) || schedule.period_s < 2 * spec.ramp_duration_s)
        return invalid("triangle pair interval is not representable");
    } else if (!std::isfinite(schedule.period_s) || schedule.period_s < spec.ramp_duration_s ||
               spec.has_sweep_interval) {
      return invalid("sawtooth FMCW schedule has an invalid interval or a sweep interval");
    }

    // Row coordinates are multiplied as doubles, so they must be exact
    // binary64 integers (IDs themselves may be larger). Adjacent starts must
    // stay distinguishable at both ends of the schedule.
    const std::int64_t largest_coordinate =
        spec.pairs ? (spec.ramp_count - 1) / 2 : spec.ramp_count - 1;
    if (largest_coordinate > (std::int64_t{1} << 53))
      return invalid("FMCW schedule coordinate exceeds exact binary64 integers");
    const std::int64_t last = spec.ramp_count - 1;
    const double duration = spec.ramp_duration_s;
    if (!std::isfinite(ramp_start_s(schedule, 0)) || !std::isfinite(ramp_start_s(schedule, last)) ||
        !std::isfinite(ramp_start_s(schedule, last) + duration) ||
        !(ramp_start_s(schedule, 0) + duration > ramp_start_s(schedule, 0)) ||
        !(ramp_start_s(schedule, last) + duration > ramp_start_s(schedule, last)) ||
        (last > 0 && (!(ramp_start_s(schedule, 0) < ramp_start_s(schedule, 1)) ||
                      !(ramp_start_s(schedule, last - 1) < ramp_start_s(schedule, last)))) ||
        (last > 1 && !(ramp_start_s(schedule, last - 2) < ramp_start_s(schedule, last - 1))))
      return invalid("FMCW schedule starts or support are not distinguishable");

    out = schedule;
    return success();
  }

  Status fmcw_ramp_start(const FmcwSchedule& schedule, std::int64_t id, double& start_s) noexcept {
    Status status = check_resolved(schedule);
    if (!is_ok(status)) return status;
    if (!contains(schedule, id)) return invalid("FMCW ramp ID is outside the finite schedule");

    const std::int64_t index = id - schedule.spec.first_ramp_id;
    const double start = ramp_start_s(schedule, index);
    // Setup only checked the endpoints; in a very long schedule an interior
    // rounded start can still collide, so check the queried neighbors too.
    if (!std::isfinite(start) || !(start + schedule.spec.ramp_duration_s > start) ||
        (index > 0 && !(ramp_start_s(schedule, index - 1) < start)) ||
        (index + 1 < schedule.spec.ramp_count && !(start < ramp_start_s(schedule, index + 1))))
      return invalid("queried FMCW ramp start/support is not distinguishable");

    start_s = start;
    return success();
  }

  Status fmcw_ramp_gap(const FmcwSchedule& schedule,
                       std::int64_t source_id,
                       std::int64_t lo_id,
                       double& out_s) noexcept {
    Status status = check_resolved(schedule);
    if (!is_ok(status)) return status;
    if (source_id > lo_id || !contains(schedule, source_id) || !contains(schedule, lo_id))
      return invalid("FMCW source/LO ID or order differs from its schedule");

    const std::int64_t source = source_id - schedule.spec.first_ramp_id;
    const std::int64_t lo = lo_id - schedule.spec.first_ramp_id;
    const std::int64_t pair_gap = lo / 2 - source / 2;
    const double gap_s = schedule.spec.pairs
                             ? double(pair_gap) * schedule.period_s +
                                   double(lo % 2 - source % 2) * schedule.spec.ramp_duration_s
                             : double(lo - source) * schedule.period_s;
    if (!std::isfinite(gap_s) || gap_s < 0) return invalid("FMCW integer-lag gap overflows");

    out_s = gap_s;
    return success();
  }
}  // namespace curf::radio
