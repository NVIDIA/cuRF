// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Prepares host timing and frequencies for time-domain stepped FM.
 *
 * Each step has a rounded sample count and resets phase. The timing is
 * resolved once at the authoring rate; the adapter that uploads the result
 * owns its device copy.
 */
#include <cfenv>
#include <cmath>
#include <curf/core/constants.hpp>
#include <curf/simulation/radio/stepped_fm.hpp>
#include <limits>

#if defined(__FAST_MATH__)
#error "Stepped-FM setup requires strict binary64 operation order and rounding"
#endif

namespace curf::radio {
  namespace {
    constexpr double kTwoPi = 2 * kPi;
    static_assert(std::numeric_limits<double>::is_iec559 &&
                  std::numeric_limits<double>::digits == 53 &&
                  std::numeric_limits<double>::max_exponent == 1024 && sizeof(double) == 8);

    // The operation order is part of the contract: adding the offset first or
    // contracting the product changes cancellation and Nyquist-edge rounding.
    // The radio target builds this file without fast math or contraction.
    double frequency_at_step(std::int64_t step,
                             double start_hz,
                             double step_hz,
                             double offset_hz) noexcept {
      return (start_hz + static_cast<double>(step) * step_hz) + offset_hz;
    }
  }  // namespace

  Status prepare_stepped_fm(double sample_rate_hz,
                            std::int64_t num_steps,
                            double step_duration_s,
                            double start_frequency_hz,
                            double frequency_step_hz,
                            double frequency_offset_hz,
                            std::size_t maximum_setup_bytes,
                            SteppedFmDefinition& definition,
                            std::vector<double>& frequencies_hz,
                            std::vector<double>& edges_s) noexcept {
    if (&frequencies_hz == &edges_s)
      return failure(StatusCode::invalid_argument,
                     "stepped-FM frequency and edge output vectors must be distinct");
    if (std::fegetround() != FE_TONEAREST)
      return failure(StatusCode::invalid_argument,
                     "stepped-FM setup requires round-to-nearest ties-to-even");
    if (!std::isfinite(sample_rate_hz) || sample_rate_hz <= 0 || !std::isfinite(step_duration_s) ||
        step_duration_s <= 0 || num_steps <= 0 || !std::isfinite(start_frequency_hz) ||
        !std::isfinite(frequency_step_hz) || !std::isfinite(frequency_offset_hz))
      return failure(StatusCode::invalid_argument,
                     "stepped-FM rate, duration, count or frequency is invalid");

    // Round the binary64 product (ties to even under FE_TONEAREST). Compare
    // against exactly 2^63 before the cast: INT64_MAX as a double rounds up.
    const double requested_samples = step_duration_s * sample_rate_hz;
    if (!std::isfinite(requested_samples))
      return failure(StatusCode::invalid_argument, "stepped-FM duration-rate product is nonfinite");
    const double rounded_samples = std::nearbyint(requested_samples);
    if (rounded_samples < 1 || rounded_samples >= 0x1p63)
      return failure(StatusCode::invalid_argument,
                     "stepped-FM rounded step sample count is outside positive int64");
    const auto samples_per_step = static_cast<std::int64_t>(rounded_samples);
    constexpr std::int64_t maximum_count = std::numeric_limits<std::int64_t>::max();
    if (num_steps == maximum_count || num_steps > maximum_count / samples_per_step)
      return failure(StatusCode::invalid_argument,
                     "stepped-FM total sample or edge count overflows int64");
    const std::int64_t total_samples = num_steps * samples_per_step;

    // Nominal bandwidth is the signed N*step convention, not the occupied
    // span (N-1)*|step|.
    const double duration_s = static_cast<double>(total_samples) / sample_rate_hz;
    const double bandwidth_hz = static_cast<double>(num_steps) * frequency_step_hz;
    if (!std::isfinite(duration_s) || duration_s <= 0 || !std::isfinite(bandwidth_hz))
      return failure(StatusCode::invalid_argument,
                     "stepped-FM support or bandwidth metadata is nonfinite or empty");

    // Check both sizes, byte products and their sum before allocating. The
    // payload must also fit the signed byte extent of the upload tensor.
    std::vector<double> frequencies, edges;
    const auto count_unsigned = static_cast<std::uint64_t>(num_steps);
    if (count_unsigned > std::numeric_limits<std::size_t>::max())
      return failure(StatusCode::invalid_argument,
                     "stepped-FM step count exceeds the host size range");
    const auto count = static_cast<std::size_t>(count_unsigned);
    if (count == std::numeric_limits<std::size_t>::max())
      return failure(StatusCode::invalid_argument, "stepped-FM edge count overflows host size");
    const std::size_t edge_count = count + 1;
    if (count > frequencies.max_size() || edge_count > edges.max_size() ||
        count > std::numeric_limits<std::size_t>::max() / sizeof(double) ||
        edge_count > std::numeric_limits<std::size_t>::max() / sizeof(double))
      return failure(StatusCode::invalid_argument, "stepped-FM vector storage size overflows");
    const std::size_t frequency_bytes = count * sizeof(double);
    const std::size_t edge_bytes = edge_count * sizeof(double);
    if (frequency_bytes > std::numeric_limits<std::size_t>::max() - edge_bytes)
      return failure(StatusCode::invalid_argument, "stepped-FM combined storage size overflows");
    const std::size_t payload_bytes = frequency_bytes + edge_bytes;
    if (payload_bytes > static_cast<std::uint64_t>(maximum_count))
      return failure(StatusCode::invalid_argument, "stepped-FM upload byte extent exceeds int64");
    if (payload_bytes > maximum_setup_bytes)
      return failure(StatusCode::work_limit, "stepped-FM storage exceeds the setup byte budget");

    // Reject a bad endpoint before allocating; every step is checked below.
    // Exactly +/-Nyquist is valid. The evaluator forms (2*pi)*frequency before
    // multiplying by time, so that product must be finite too.
    const double nyquist_hz = 0.5 * sample_rate_hz;
    const double first_frequency =
        frequency_at_step(0, start_frequency_hz, frequency_step_hz, frequency_offset_hz);
    const double last_frequency = frequency_at_step(num_steps - 1,
                                                    start_frequency_hz,
                                                    frequency_step_hz,
                                                    frequency_offset_hz);
    if (!std::isfinite(first_frequency) || !std::isfinite(last_frequency) ||
        std::abs(first_frequency) > nyquist_hz || std::abs(last_frequency) > nyquist_hz ||
        !std::isfinite(kTwoPi * first_frequency) || !std::isfinite(kTwoPi * last_frequency))
      return failure(StatusCode::invalid_argument,
                     "stepped-FM frequency is outside Nyquist or angular frequency is nonfinite");

    try {
      frequencies.resize(count);
      edges.resize(edge_count);
    } catch (...) {
      return failure(StatusCode::out_of_memory, "stepped-FM host storage allocation failed");
    }

    // j*n cannot overflow after the total-sample check. Each rounded edge is
    // checked because a finite duration alone does not keep adjacent
    // boundaries distinct in binary64.
    for (std::int64_t j = 0; j < num_steps; ++j) {
      const auto index = static_cast<std::size_t>(j);
      const double frequency =
          frequency_at_step(j, start_frequency_hz, frequency_step_hz, frequency_offset_hz);
      const double edge = static_cast<double>(j * samples_per_step) / sample_rate_hz;
      if (!std::isfinite(frequency) || std::abs(frequency) > nyquist_hz ||
          !std::isfinite(kTwoPi * frequency))
        return failure(StatusCode::invalid_argument,
                       "stepped-FM frequency is outside Nyquist or angular frequency is nonfinite");
      if (!std::isfinite(edge) || (j != 0 && edge <= edges[index - 1]))
        return failure(StatusCode::invalid_argument,
                       "stepped-FM boundaries must be finite and strictly increasing");
      frequencies[index] = frequency;
      edges[index] = edge;
    }
    if (duration_s <= edges[count - 1])
      return failure(StatusCode::invalid_argument,
                     "stepped-FM final boundary does not follow its last step");
    edges[count] = duration_s;

    // Nothing below throws, so the three outputs change together.
    SteppedFmDefinition value{};
    value.sample_rate_hz = sample_rate_hz;
    value.requested_step_duration_s = step_duration_s;
    value.start_frequency_hz = start_frequency_hz;
    value.frequency_step_hz = frequency_step_hz;
    value.frequency_offset_hz = frequency_offset_hz;
    value.num_steps = num_steps;
    value.samples_per_step = samples_per_step;
    value.total_samples = total_samples;
    frequencies_hz.swap(frequencies);
    edges_s.swap(edges);
    definition = value;
    return success();
  }
}  // namespace curf::radio
