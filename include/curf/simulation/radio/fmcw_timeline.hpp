// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief FMCW ramp laws (the waveform) and finite single-TX ramp schedules (the timeline).
 *
 * The chirp half resolves an up, down or sampled-triangle sweep into one or
 * two local phase laws (WaveformForm::Fmcw) and the ramp support. The
 * schedule half places declared ramp IDs in time: sawtooth ramps every
 * interval, or up/down pairs whose down ramp starts one support after its up
 * ramp. Analytic sweeps keep their bandwidth independent of ADC rate; sampled
 * triangles follow the authoring grid with a continuous up-to-down bridge.
 * fmcw_phase.cuh evaluates the laws on host and device. Host setup only.
 */
#pragma once
#include <curf/simulation/radio/definitions.hpp>

namespace curf::radio {
  /** Authored sweep. slope_hz_per_s is signed (positive for a triangle);
   * nominal_ramp_duration_s is T, so the bandwidth is slope * T. A triangle
   * samples each ramp on author_sample_rate_hz; an analytic sweep leaves it 0.
   */
  struct FmcwChirpSpec {
    double slope_hz_per_s = 0, nominal_ramp_duration_s = 0;
    bool triangle = false;  ///< Sampled up/down triangle; false for one analytic sweep.
    double author_sample_rate_hz = 0;
  };

  /** A resolved sweep. ramp_duration_s is the actual support L (T, or n / fs
   * with n = round(T * fs) for a triangle). laws[0] is the sawtooth or up law,
   * laws[1] the triangle's down law; law_count is 1 or 2. With k = B/T,
   * h = 1/fs, the turn phase is Pturn = k*n*(n-1)*h^2/2 + B*h/2 (not k*L^2/2),
   * the down law is Pturn + B*t - k*t^2/2, and each pair restarts at zero phase.
   */
  struct FmcwChirp {
    FmcwChirpSpec spec{};
    std::int64_t ramp_samples = 0;  ///< n for a triangle; 0 for an analytic sweep.
    double ramp_duration_s = 0;
    std::array<WaveformForm::Fmcw, 2> laws{};
    int law_count = 1;
  };

  /** Validate and resolve a sweep (no allocation or CUDA). Triangles require
   * the FE_TONEAREST rounding mode and keep the bandwidth and every sampled up
   * frequency within Nyquist; an analytic sweep has no authoring rate. Every
   * refusal returns invalid_argument and leaves out unchanged.
   */
  CURF_RADIO_EXPORT Status prepare_fmcw_chirp(const FmcwChirpSpec& spec, FmcwChirp& out) noexcept;

  /** Authored single-TX ramp schedule; times are seconds from the timeline
   * epoch. IDs run from first_ramp_id to first_ramp_id + ramp_count - 1, and
   * first_ramp_id is the first physical transmission. Sawtooth ramps start
   * every interval_s (at least ramp_duration_s). Pairs need an even
   * ramp_count; each pair spans sweep_interval_s rounded to the authoring grid
   * when given, else exactly two ramps, and interval_s is ignored.
   * ramp_duration_s and author_sample_rate_hz come from the waveform.
   */
  struct FmcwScheduleSpec {
    double origin_s = 0;  ///< Start of ramp first_ramp_id.
    std::int64_t first_ramp_id = 0, ramp_count = 0;
    double interval_s = 0, ramp_duration_s = 0;
    bool pairs = false;                ///< Up/down triangle pairs; false for sawtooth ramps.
    double author_sample_rate_hz = 0;  ///< Read only for pairs, where it must be > 0.
    bool has_sweep_interval = false;   ///< sweep_interval_s is given; allowed only for pairs.
    double sweep_interval_s = 0;
  };

  /** A resolved schedule: period_s is one sawtooth interval or one pair. */
  struct FmcwSchedule {
    FmcwScheduleSpec spec{};
    double period_s = 0;
  };

  /** Validate and resolve a schedule; starts must stay distinguishable. Pairs
   * require FE_TONEAREST. Every refusal returns invalid_argument and leaves
   * out unchanged.
   */
  CURF_RADIO_EXPORT Status prepare_fmcw_schedule(const FmcwScheduleSpec& spec,
                                                 FmcwSchedule& out) noexcept;

  /** Start of one declared ramp in seconds from the epoch. A schedule that
   * differs from prepare_fmcw_schedule's result, an undeclared ID or an
   * indistinguishable start returns invalid_argument; start_s is then unchanged.
   */
  CURF_RADIO_EXPORT Status fmcw_ramp_start(const FmcwSchedule& schedule,
                                           std::int64_t id,
                                           double& start_s) noexcept;

  /** LO start minus source start in seconds, computed from the integer lag and
   * pair parity rather than by subtracting rounded absolute times. Requires
   * source_id <= lo_id, both declared, and a schedule equal to
   * prepare_fmcw_schedule's result; otherwise returns invalid_argument and
   * leaves out_s unchanged.
   */
  CURF_RADIO_EXPORT Status fmcw_ramp_gap(const FmcwSchedule& schedule,
                                         std::int64_t source_id,
                                         std::int64_t lo_id,
                                         double& out_s) noexcept;
}  // namespace curf::radio
