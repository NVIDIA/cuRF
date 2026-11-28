// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Resolves the sampled timing and frequency law of time-domain stepped FM.
 *
 * Setup returns host step frequencies and boundaries (linear in step count,
 * not in samples); synthesis and pulse compression consume them downstream.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/simulation/radio/definitions.hpp>
#include <vector>

namespace curf::radio {
  /** Resolved stepped-FM parameters; frequencies are baseband Hz.
   *
   * sample_rate_hz is the authoring rate and requested_step_duration_s the
   * nominal input. prepare_stepped_fm sets samples_per_step =
   * round(requested_step_duration_s * sample_rate_hz) (ties to even) and
   * total_samples = num_steps * samples_per_step; the pulse support is
   * [0, total_samples / sample_rate_hz) whatever the receive rate.
   */
  struct SteppedFmDefinition {
    double sample_rate_hz = 0;
    double requested_step_duration_s = 0;
    double start_frequency_hz = 0;
    double frequency_step_hz = 0;
    double frequency_offset_hz = 0;
    std::int64_t num_steps = 0;
    std::int64_t samples_per_step = 0;
    std::int64_t total_samples = 0;
  };

  /** Resolve a stepped-FM law on the host.
   *
   * Inputs must be finite with positive rate, step duration and step count,
   * and the rounding mode must be FE_TONEAREST (checked, not set).
   *
   * frequencies_hz gets num_steps values, in this exact operation order:
   *   f_j = (start_frequency_hz + double(j)*frequency_step_hz) + frequency_offset_hz.
   * Each f_j must lie in [-fs/2, fs/2] with 2*pi*f_j finite. edges_s gets
   * num_steps + 1 strictly increasing values e_j = (j*n)/fs, n =
   * samples_per_step. Bandwidth num_steps*frequency_step_hz must be finite.
   *
   * Phase resets at every step: sample k of step j is exp(+i*2*pi*f_j*(k/fs)),
   * and a delayed evaluation at time t uses e_j <= t < e_(j+1) and t - e_j.
   *
   * maximum_setup_bytes bounds the new payload, 16*num_steps + 8 bytes.
   * Errors: invalid_argument (inputs, aliased outputs, rounding mode,
   * overflow), work_limit (budget), out_of_memory. On failure all three
   * outputs are unchanged; on success they are replaced together.
   */
  CURF_RADIO_EXPORT Status prepare_stepped_fm(double sample_rate_hz,
                                              std::int64_t num_steps,
                                              double step_duration_s,
                                              double start_frequency_hz,
                                              double frequency_step_hz,
                                              double frequency_offset_hz,
                                              std::size_t maximum_setup_bytes,
                                              SteppedFmDefinition& definition,
                                              std::vector<double>& frequencies_hz,
                                              std::vector<double>& edges_s) noexcept;
}  // namespace curf::radio
