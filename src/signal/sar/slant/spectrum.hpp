// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** @file @brief Spatial-frequency support of a uniformly weighted FX spotlight aperture. */
#ifndef CURF_SRC_SIGNAL_SAR_SLANT_SPECTRUM_HPP_
#define CURF_SRC_SIGNAL_SAR_SLANT_SPECTRUM_HPP_

#include <algorithm>
#include <limits>
#include <numbers>
#include <numeric>
#include <span>
#include <vector>

#include "curf/coordinates/math.hpp"
#include "signal/sar/slant/projection.hpp"

namespace curf::signal {
  /// @brief One pulse's two-leg directions and contiguous valid frequency samples.
  struct SarFrequencyLine {
    Vec3 path_gradient;  ///< Sum of unit vectors from each sensor to the scene centre.
    double first_hz;     ///< Frequency of the first included sample.
    double spacing_hz;   ///< Positive frequency increment.
    std::int64_t samples;
  };

  /// @brief Nominal support and half-power impulse-response width for a single axis at the SCP.
  struct SarAxisSpectrum {
    double center, lower, upper;  ///< Carrier and offsets about it, in cycles per metre.
    double impulse_response_width_m;
  };

  /// @brief Project the valid samples onto an axis and compute their uniform-weight 3 dB width.
  /// @details Uses the Fourier response of the sampled frequencies at the SCP. It describes
  /// nominal resolution, independent of interpolation error, defocus, or radiometric corrections.
  inline SarAxisSpectrum spotlight_axis_spectrum(std::span<const SarFrequencyLine> aperture,
                                                 Vec3 direction) {
    using namespace projection_detail;  // NOLINT(build/namespaces)
    struct SpatialLine {
      double center, step;
      std::int64_t samples;
    };

    direction = unit(direction);
    double minimum = std::numeric_limits<double>::infinity(), maximum = -minimum;
    std::vector<SpatialLine> lines;
    lines.reserve(aperture.size());
    double mass = 0;
    for (const auto& pulse : aperture) {
      if (!(pulse.first_hz > 0 && pulse.spacing_hz > 0) || !std::isfinite(pulse.first_hz) ||
          !std::isfinite(pulse.spacing_hz) || !std::isfinite(norm(pulse.path_gradient)) ||
          pulse.samples < 2)
        throw std::invalid_argument("Invalid spotlight frequency line");
      const double slope = dot(pulse.path_gradient, direction) / kSpeedOfLight;
      const double first = pulse.first_hz * slope;
      const double step = pulse.spacing_hz * slope;
      const double last = first + (pulse.samples - 1) * step;
      minimum = std::min({minimum, first, last});
      maximum = std::max({maximum, first, last});
      lines.push_back({std::midpoint(first, last), step, pulse.samples});
      mass += static_cast<double>(pulse.samples);
    }
    const double bandwidth = maximum - minimum;
    if (!(bandwidth > 0) || !std::isfinite(bandwidth))
      throw std::invalid_argument("Degenerate spotlight spatial-frequency support");
    const double center = std::midpoint(minimum, maximum);

    const auto sinc = [](double cycles) {
      const double angle = std::numbers::pi * cycles;
      return std::abs(angle) < 1e-9 ? 1. : std::sin(angle) / angle;
    };
    const auto power = [&](double offset) {
      double real = 0, imag = 0;
      for (const auto& line : lines) {
        const auto length = static_cast<double>(line.samples);
        const double cycles = line.step * offset;
        const double nearest = std::round(cycles);
        const double phase_cycles = (line.center - center) * offset + nearest * (length - 1) / 2;
        const c128 phase = phase_value(phase_cycles);
        const double fractional = cycles - nearest;
        const double amplitude = length * sinc(length * fractional) / sinc(fractional);
        real += phase.real() * amplitude;
        imag += phase.imag() * amplitude;
      }
      return (real * real + imag * imag) / (mass * mass);
    };
    // Search from the central peak so sidelobes cannot supply the measured width.
    const double interval = 1 / (16 * bandwidth);
    double lower = 0, upper = interval;
    for (int step = 1; power(upper) > 0.5; ++step) {
      if (step >= 128) throw std::invalid_argument("Cannot resolve spotlight impulse width");
      lower = upper;
      upper += interval;
    }
    for (int step = 0; step < 24; ++step) {
      const double middle = std::midpoint(lower, upper);
      if (power(middle) > 0.5)
        lower = middle;
      else
        upper = middle;
    }
    return {center, minimum - center, maximum - center, lower + upper};
  }
}  // namespace curf::signal
#endif  // CURF_SRC_SIGNAL_SAR_SLANT_SPECTRUM_HPP_
