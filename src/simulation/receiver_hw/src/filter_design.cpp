// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Analog prototypes, settling span, sampled response, kernel and FFT table in FP64.
 */
#include "src/filter_design.hpp"

#include <algorithm>
#include <cmath>
#include <curf/coordinates/math.hpp>
#include <curf/core/constants.hpp>
#include <curf/signal/taper.hpp>
#include <curf_internal/fft.hpp>
#include <limits>
#include <new>
#include <utility>

namespace curf::receiver_hw {
  namespace {
    using complex = std::complex<double>;

    // Settling threshold of the analog impulse response, relative to its peak.
    constexpr double kSettlingThreshold = 1e-9;

    // Polynomial p (coefficients ascending) at s, by Horner's rule.
    complex polynomial(const std::vector<double>& p, complex s) noexcept {
      complex value = 0;
      for (std::size_t i = p.size(); i-- > 0;) value = value * s + p[i];
      return value;
    }

    // prod_{j != k} (z_k - z_j).
    complex others_product(const std::vector<complex>& z, std::size_t k) noexcept {
      complex product = 1;
      for (std::size_t j = 0; j < z.size(); ++j)
        if (j != k) product *= z[k] - z[j];
      return product;
    }

    // Bisection of a monotone `above(x)` (true below the crossing, false
    // beyond it) on [0, high], `high` doubled first until it is beyond.
    // Returns the final bracket [low, high] after 200 halvings.
    template <class Above>
    std::pair<double, double> bisect(Above above, double high) {
      double low = 0;
      while (above(high)) high *= 2;
      for (int i = 0; i < 200; ++i) {
        const double middle = 0.5 * (low + high);
        (above(middle) ? low : high) = middle;
      }
      return {low, high};
    }

    // Roots of a monic real polynomial of degree <= 10 (Durand-Kerner, then
    // Newton polishing). Bessel polynomials have simple, well-separated roots.
    std::vector<complex> roots(const std::vector<double>& p) {
      const std::size_t degree = p.size() - 1;
      // Start on a circle of the roots' geometric-mean magnitude.
      const double radius = std::pow(std::abs(p[0]), 1.0 / static_cast<double>(degree));
      std::vector<complex> z(degree);
      for (std::size_t i = 0; i < degree; ++i)
        z[i] = std::polar(radius,
                          2 * kPi * (static_cast<double>(i) + 0.25) / static_cast<double>(degree));
      for (int iteration = 0; iteration < 2000; ++iteration) {
        double change = 0;
        for (std::size_t i = 0; i < degree; ++i) {
          const complex step = polynomial(p, z[i]) / others_product(z, i);
          z[i] -= step;
          change = std::max(change, std::abs(step) / std::max(1.0, std::abs(z[i])));
        }
        if (change < 1e-15) break;
      }
      // Newton polishing on the full polynomial and its derivative.
      std::vector<double> derivative(degree);
      for (std::size_t i = 0; i < degree; ++i)
        derivative[i] = static_cast<double>(i + 1) * p[i + 1];
      for (complex& root : z)
        for (int iteration = 0; iteration < 8; ++iteration) {
          const complex slope = polynomial(derivative, root);
          if (slope == complex(0)) break;
          root -= polynomial(p, root) / slope;
        }
      return z;
    }

    // scipy besselap(order, norm='mag'): roots of the Bessel polynomial
    // theta_N (group delay one at DC), scaled so |H(j)| = 1 / sqrt(2).
    std::vector<complex> bessel_poles(int order) {
      std::vector<double> theta(static_cast<std::size_t>(order) + 1);
      for (int k = 0; k <= order; ++k) {
        long double value = 1;  // (2N - k)! / (2^(N - k) k! (N - k)!)
        for (int i = order + 1; i <= 2 * order - k; ++i) value *= i;  // (2N-k)!/N!
        for (int i = 2; i <= k; ++i) value /= i;
        for (int i = 0; i < order - k; ++i) value /= 2;
        // N! / (N - k)! completes (2N - k)! / (N - k)!.
        for (int i = order - k + 1; i <= order; ++i) value *= i;
        theta[static_cast<std::size_t>(k)] = static_cast<double>(value);
      }
      const double dc = theta[0];
      auto magnitude = [&](double omega) {
        return dc / std::abs(polynomial(theta, complex(0, omega)));
      };
      const auto [low, high] =
          bisect([&](double omega) { return magnitude(omega) > std::sqrt(0.5); }, 1);
      const double omega3 = 0.5 * (low + high);
      std::vector<complex> poles = roots(theta);
      for (complex& pole : poles) pole /= omega3;
      return poles;
    }

    // Time after which the impulse-response envelope sum_k |r_k| e^(Re p_k t)
    // stays below the threshold relative to the response's peak.
    double settling_time(const std::vector<complex>& poles) {
      const std::size_t n = poles.size();
      complex gain = 1;
      for (const complex& pole : poles) gain *= -pole;
      std::vector<complex> residues(n);
      double slowest = std::numeric_limits<double>::infinity();
      for (std::size_t k = 0; k < n; ++k) {
        residues[k] = gain / others_product(poles, k);
        slowest = std::min(slowest, -poles[k].real());
      }
      auto envelope = [&](double t) {
        double value = 0;
        for (std::size_t k = 0; k < n; ++k)
          value += std::abs(residues[k]) * std::exp(poles[k].real() * t);
        return value;
      };
      auto first_below = [&](double threshold) {
        return bisect([&](double t) { return envelope(t) > threshold; }, 1 / slowest).second;
      };
      // The peak lies where the envelope is still above 1e-3 of its start.
      const double main_lobe = first_below(1e-3 * envelope(0));
      double peak = 0;
      for (int i = 0; i <= 8192; ++i) {
        const double t = main_lobe * i / 8192;
        complex value = 0;
        for (std::size_t k = 0; k < n; ++k) value += residues[k] * std::exp(poles[k] * t);
        peak = std::max(peak, std::abs(value.real()));
      }
      return first_below(kSettlingThreshold * peak);
    }
  }  // namespace

  std::vector<complex> convolution_table(const FilterDesign& design, std::size_t length) {
    std::vector<complex> table(length, complex(0));
    for (std::size_t i = 0; i < design.kernel.size() && i < length; ++i)
      table[i] = design.kernel[i];
    internal::fft(table, internal::FftDirection::forward);
    for (complex& value : table) value /= static_cast<double>(length);
    return table;
  }

  Status analog_poles(const FilterSpec& spec, std::vector<complex>& out) noexcept {
    if (spec.order < 1 || spec.order > 10) return invalid("filter: order must be 1 to 10");
    if (!std::isfinite(spec.cutoff_hz) || spec.cutoff_hz <= 0)
      return invalid("filter: cutoff_hz must be positive");
    const double wn = 2 * kPi * spec.cutoff_hz;
    const int n = spec.order;
    try {
      std::vector<complex> poles;
      switch (spec.family) {
        case FilterFamily::butterworth:
          // scipy buttap: p = -exp(j pi m / (2N)), m = -N+1, -N+3, ..., N-1.
          for (int m = -n + 1; m < n; m += 2)
            poles.push_back(-std::exp(complex(0, kPi * m / (2.0 * n))));
          break;
        case FilterFamily::chebyshev1: {
          // scipy cheb1ap: p = -sinh(mu + j theta), mu = asinh(1 / eps) / N.
          if (!std::isfinite(spec.ripple_db) || spec.ripple_db <= 0)
            return invalid("filter: ripple_db must be positive");
          const double eps = std::sqrt(std::pow(10.0, 0.1 * spec.ripple_db) - 1);
          const double mu = std::asinh(1 / eps) / n;
          for (int m = -n + 1; m < n; m += 2)
            poles.push_back(-std::sinh(complex(mu, kPi * m / (2.0 * n))));
          break;
        }
        case FilterFamily::bessel:
          poles = bessel_poles(n);
          break;
        default:
          return invalid("filter: unknown family");
      }
      for (complex& pole : poles) pole *= wn;
      out = std::move(poles);
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "filter design allocation failed");
    }
    return success();
  }

  complex analog_response(const std::vector<complex>& poles, double omega) noexcept {
    const complex s(0, omega);
    complex value = 1;
    for (const complex& pole : poles) value /= 1.0 - s / pole;
    return value;
  }

  Status design_filter(const FilterSpec& spec, double fs, FilterDesign& out) noexcept {
    if (!std::isfinite(fs) || fs <= 0)
      return invalid("filter: needs the signal's sample rate (sample_rate_hz > 0)");
    if (!(spec.cutoff_hz > 0 && spec.cutoff_hz < fs / 2))
      return invalid("filter: cutoff_hz must be between 0 and half the sample rate");
    try {
      std::vector<complex> poles;
      Status status = analog_poles(spec, poles);
      if (!is_ok(status)) return status;

      FilterDesign design;
      design.sample_rate_hz = fs;
      for (const complex& pole : poles) design.group_delay_s -= (1.0 / pole).real();
      design.tau0_s = spec.compensate_delay ? design.group_delay_s : 0;

      // Grid: M = 2^k + 1 >= twice the span of lags [-advance, settling] and at
      // least 1025 points, so the taper below acts only on the band-edge tail.
      const double settling = std::ceil(settling_time(poles) * fs);
      const double advance = std::ceil(design.tau0_s * fs);
      const double span = settling + advance + 1;
      int exponent = kMinimumGridExponent;
      while (exponent <= kMaximumGridExponent && std::ldexp(1.0, exponent) < 2 * span) ++exponent;
      if (exponent > kMaximumGridExponent)
        return invalid("filter: the response is longer than 2^18 samples; raise cutoff_hz");
      const std::size_t grid = (std::size_t{1} << exponent) + 1;
      design.grid = grid;
      design.lead = static_cast<std::int64_t>(advance) +
                    (static_cast<std::int64_t>(grid) - static_cast<std::int64_t>(span)) / 2;
      design.fft_length = std::size_t{1} << (exponent + 2);
      design.segment = design.fft_length - grid + 1;

      // Response on the grid in DFT order; f_k = k fs / M, |k| <= (M - 1) / 2.
      design.response.resize(grid);
      const std::int64_t half = static_cast<std::int64_t>(grid - 1) / 2;
      for (std::size_t i = 0; i < grid; ++i) {
        const std::int64_t k = static_cast<std::int64_t>(i) <= half
                                   ? static_cast<std::int64_t>(i)
                                   : static_cast<std::int64_t>(i) - static_cast<std::int64_t>(grid);
        const double f = static_cast<double>(k) * fs / static_cast<double>(grid);
        const complex value =
            analog_response(poles, 2 * kPi * f) * std::polar(1.0, 2 * kPi * f * design.tau0_s);
        design.response[i] = value;
      }

      // IDFT_M(H): real, since the grid is symmetric about zero.
      std::vector<complex> impulse = design.response;
      internal::fft(impulse, internal::FftDirection::inverse);
      design.kernel.resize(grid);
      for (std::size_t i = 0; i < grid; ++i) {
        const std::int64_t lag = static_cast<std::int64_t>(i) - design.lead;
        const auto index = static_cast<std::size_t>(
            (lag % static_cast<std::int64_t>(grid) + static_cast<std::int64_t>(grid)) %
            static_cast<std::int64_t>(grid));
        design.kernel[i] = impulse[index].real() / static_cast<double>(grid);
      }

      // Tukey taper over the outer quarter on each side, which holds only the
      // band-edge (Gibbs) tail: the settling span sits in the middle half.
      // Without it the tail's truncation leaves a ripple of up to ~3e-3 across
      // the passband. The tapered kernel is renormalized to unit DC gain.
      const std::size_t edge = grid / 4;
      std::vector<double> edge_window(2 * edge + 1);
      const Status window_status = radio::taper_weights({TaperFamily::hann}, edge_window);
      if (!is_ok(window_status)) return window_status;
      for (std::size_t i = 0; i < edge; ++i) {
        // The rising half of a (2 edge + 1)-point Hann window.
        const double weight = edge_window[i];
        design.kernel[i] *= weight;
        design.kernel[grid - 1 - i] *= weight;
      }
      double dc = 0;
      for (const double value : design.kernel) dc += value;
      double power = 0;
      for (double& value : design.kernel) {
        value /= dc;
        power += value * value;
      }
      design.power_gain = power;
      if (!std::isfinite(design.power_gain) || design.power_gain <= 0)
        return invalid("filter: power gain is not finite and positive");

      out = std::move(design);
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "filter design allocation failed");
    }
    return success();
  }
}  // namespace curf::receiver_hw
