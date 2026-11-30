// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The authoring-grid rule of a triangle FMCW ramp, shared by the scenario expander and
 *        the typed checks of curf::Simulator.
 *
 * A triangle is drawn on its authoring grid (author_sample_rate_hz), the model of the ramp
 * generator's clock: its ramp and its ramp interval 1 / prf_hz must each be a whole number of
 * authoring samples, to within rounding error, so the ramps run exactly as written and are
 * never rounded. Header-only and free of allocation and exceptions, so both callers accept the
 * same values and refuse the rest with the same message, each at its own path.
 */
#pragma once

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdio>

namespace curf::radio::detail {
  /// How far from a whole number of authoring samples a value may be: rounding error only.
  inline constexpr double kTriangleGridToleranceSamples = 1e-6;

  /// The whole number of authoring samples in `seconds` at `rate_hz`, for comparing values that
  /// passed triangle_grid() by their counts rather than by seconds that may differ by rounding.
  inline double triangle_grid_samples(double seconds, double rate_hz) noexcept {
    return std::nearbyint(seconds * rate_hz);
  }

  /**
   * Checks that `seconds` is a whole number of samples at `rate_hz`. Returns true when it is,
   * or when the product is not finite (other checks refuse that). Otherwise returns false and
   * writes the refusal into `message`, naming the count, `rate_name` (the authoring rate's
   * key) and the nearest whole counts as `key` values: the duration (count / rate) or, with
   * `as_rate`, the rate (rate / count). The suggested values are written in the shortest form
   * that reads back as the same double, so a suggestion copied back passes this check.
   */
  inline bool triangle_grid(const char* what,
                            const char* key,
                            const char* rate_name,
                            bool as_rate,
                            double seconds,
                            double rate_hz,
                            char* message,
                            std::size_t size) noexcept {
    const double samples = seconds * rate_hz;
    if (!std::isfinite(samples) ||
        std::abs(samples - std::nearbyint(samples)) <= kTriangleGridToleranceSamples)
      return true;
    const double below = std::floor(samples), above = below + 1;
    const auto value = [&](double count, char(&text)[32]) {
      const double v = as_rate ? rate_hz / count : count / rate_hz;
      *std::to_chars(text, text + sizeof(text) - 1, v).ptr = '\0';
      return text;
    };
    char low[32], high[32], nearest[160];
    if (below >= 1)
      std::snprintf(nearest,
                    sizeof(nearest),
                    "%s %s (%.10g samples) or %s (%.10g samples)",
                    key,
                    value(below, low),
                    below,
                    value(above, high),
                    above);
    else
      std::snprintf(nearest,
                    sizeof(nearest),
                    "%s %s (%.10g samples)",
                    key,
                    value(above, high),
                    above);
    std::snprintf(message,
                  size,
                  "gives %s of %.10g samples of %s %.10g; a triangle is drawn on that grid, so "
                  "it must be a whole number of samples, such as %s",
                  what,
                  samples,
                  rate_name,
                  rate_hz,
                  nearest);
    return false;
  }
}  // namespace curf::radio::detail
