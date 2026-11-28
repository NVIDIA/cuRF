// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Host-side accuracy metrics for validation: complex error norms, point-target
 * image quality, two-sample statistics and power-spectrum error.
 *
 * Sums are accumulated in long double and narrowed to double once; results
 * that do not fit double are reported as work_limit.
 */
#include <algorithm>
#include <cmath>
#include <complex>
#include <curf/validation/comparison.hpp>
#include <limits>
#include <new>
#include <numbers>
#include <vector>

namespace curf::validation {
  namespace {
    using WideComplex = std::complex<long double>;
    constexpr double kInfinity = std::numeric_limits<double>::infinity();
    constexpr long double kWideInfinity = std::numeric_limits<long double>::infinity();
    constexpr long double kPi = std::numbers::pi_v<long double>;

    Status overflow() noexcept {
      return failure(StatusCode::work_limit, "finite metric exceeds double range");
    }

    bool representable(long double value) noexcept {
      return std::isfinite(value) &&
             std::abs(value) <= static_cast<long double>(std::numeric_limits<double>::max());
    }

    template <class Complex>
    bool finite(Complex value) noexcept {
      return std::isfinite(value.real()) && std::isfinite(value.imag());
    }

    template <class Complex>
    WideComplex wide(Complex value) noexcept {
      return {static_cast<long double>(value.real()), static_cast<long double>(value.imag())};
    }

    // error / denominator with 0/0 = 0 and nonzero/0 = +inf.
    long double normalized(long double error, long double denominator) noexcept {
      if (error == 0) return 0;
      if (denominator == 0) return kWideInfinity;
      return error / denominator;
    }

    Status metrics(long double error_squared,
                   long double maximum,
                   long double reference_squared,
                   const ComparisonOptions& options,
                   ErrorMetrics& output) noexcept {
      const long double error = std::sqrt(error_squared);
      const long double reference = std::sqrt(reference_squared);
      const long double relative = normalized(error, reference);
      const long double cancellation =
          options.has_uncancelled_reference ? error / options.uncancelled_reference_l1 : 0;
      if (!representable(error) || !representable(maximum) || !representable(cancellation)) {
        return overflow();
      }
      // A ratio of finite norms can exceed double range: saturate the reported
      // relative error, but form SER from separate logarithms so it stays finite.
      const double reported_relative =
          relative > std::numeric_limits<double>::max() ? kInfinity : static_cast<double>(relative);
      output = {static_cast<double>(error),
                static_cast<double>(maximum),
                reported_relative,
                error == 0
                    ? kInfinity
                    : (reference == 0
                           ? -kInfinity
                           : static_cast<double>(20 * (std::log10(reference) - std::log10(error)))),
                static_cast<double>(cancellation)};
      return success();
    }

    template <class Complex>
    Status compare(std::span<const Complex> reference,
                   std::span<const Complex> candidate,
                   const ComparisonOptions& options,
                   ComplexComparison& output) noexcept {
      if (reference.empty() || reference.size() != candidate.size()) {
        return invalid("complex vectors must be nonempty and have equal size");
      }
      if (!finite(options.fixed_scale) || !std::isfinite(options.uncancelled_reference_l1) ||
          (options.has_uncancelled_reference && options.uncancelled_reference_l1 <= 0)) {
        return invalid("scale and cancellation denominator must be finite and valid");
      }

      WideComplex scale{1, 0};
      long double reference_squared = 0;
      long double candidate_squared = 0;
      WideComplex cross{0, 0};
      for (std::size_t i = 0; i < reference.size(); ++i) {
        if (!finite(reference[i]) || !finite(candidate[i])) {
          return invalid("complex vector contains a nonfinite component");
        }
        const WideComplex reference_value = wide(reference[i]);
        const WideComplex candidate_value = wide(candidate[i]);
        reference_squared += std::norm(reference_value);
        candidate_squared += std::norm(candidate_value);
        cross += std::conj(candidate_value) * reference_value;
      }

      // The least-squares fit minimizes ||scale * candidate - reference||.
      switch (options.scale_policy) {
        case ScalePolicy::none:
          break;
        case ScalePolicy::fixed:
          scale = wide(options.fixed_scale);
          break;
        case ScalePolicy::fit_complex_diagnostic:
          if (candidate_squared == 0) return invalid("zero-energy candidate has no fitted scale");
          scale = cross / candidate_squared;
          break;
        default:
          return invalid("unknown scale policy");
      }
      if (!representable(scale.real()) || !representable(scale.imag())) return overflow();
      const c128 public_scale{static_cast<double>(scale.real()), static_cast<double>(scale.imag())};
      // Use the scale rounded to double, as reported, so the scaled errors are
      // reproducible from it (even if a tiny fitted component rounds to zero).
      scale = wide(public_scale);

      long double raw_squared = 0;
      long double scaled_squared = 0;
      long double raw_maximum = 0;
      long double scaled_maximum = 0;
      for (std::size_t i = 0; i < reference.size(); ++i) {
        const WideComplex reference_value = wide(reference[i]);
        const WideComplex candidate_value = wide(candidate[i]);
        const WideComplex raw = candidate_value - reference_value;
        const WideComplex scaled = scale * candidate_value - reference_value;
        raw_squared += std::norm(raw);
        scaled_squared += std::norm(scaled);
        raw_maximum = std::max(raw_maximum, std::abs(raw));
        scaled_maximum = std::max(scaled_maximum, std::abs(scaled));
      }

      ComplexComparison result;
      result.candidate_scale = public_scale;
      result.scale_policy = options.scale_policy;
      result.has_uncancelled_reference = options.has_uncancelled_reference;
      Status status = metrics(raw_squared, raw_maximum, reference_squared, options, result.raw);
      if (!is_ok(status)) return status;
      status = metrics(scaled_squared, scaled_maximum, reference_squared, options, result.scaled);
      if (!is_ok(status)) return status;
      output = result;
      return success();
    }

    long double power(c128 value) noexcept { return std::norm(wide(value)); }

    // Impulse response width: distance between the linearly interpolated
    // half-power crossings on each side of the peak. False when a side has none.
    template <class Getter>
    bool width(Getter get,
               std::size_t count,
               std::size_t peak,
               long double half,
               long double& result) noexcept {
      std::size_t left = peak;
      while (left > 0 && get(left) > half) --left;
      std::size_t right = peak;
      while (right + 1 < count && get(right) > half) ++right;
      if (left == peak || right == peak || get(left) > half || get(right) > half) return false;

      const long double left_cross = left + (half - get(left)) / (get(left + 1) - get(left));
      const long double right_cross =
          right - 1 + (half - get(right - 1)) / (get(right) - get(right - 1));
      result = right_cross - left_cross;
      return true;
    }

    // Sub-sample peak offset in [-0.5, 0.5] from a parabola through the three
    // samples around the peak; 0 at an edge or without a maximum.
    template <class Getter>
    long double peak_offset(Getter get, std::size_t count, std::size_t peak) noexcept {
      if (peak == 0 || peak + 1 == count) return 0;
      const long double before = get(peak - 1);
      const long double at_peak = get(peak);
      const long double after = get(peak + 1);
      const long double curvature = before - 2 * at_peak + after;
      if (curvature >= 0) return 0;
      return std::clamp((before - after) / (2 * curvature), -0.5L, 0.5L);
    }

    long double db_ratio(long double numerator, long double denominator) noexcept {
      if (numerator == 0) return -kWideInfinity;
      return 10 * std::log10(numerator / denominator);
    }

    struct WideMoments {
      long double mean;
      long double population_variance;
      long double mean_standard_error;
      long double variance_standard_error;
    };

    SampleMoments narrow(WideMoments moments) noexcept {
      return {static_cast<double>(moments.mean),
              static_cast<double>(moments.population_variance),
              static_cast<double>(moments.mean_standard_error),
              static_cast<double>(moments.variance_standard_error)};
    }

    // Population mean and variance with their standard errors; false on overflow.
    bool moments(std::span<const double> samples, WideMoments& output) noexcept {
      long double mean = 0;
      for (double value : samples) mean += static_cast<long double>(value) / samples.size();
      long double variance = 0;
      long double fourth = 0;
      for (double value : samples) {
        const long double delta = value - mean;
        const long double squared = delta * delta;
        variance += squared / samples.size();
        fourth += squared * squared / samples.size();
      }

      const long double mean_se = std::sqrt(variance / samples.size());
      const long double variance_se =
          std::sqrt(std::max(0.0L, fourth - variance * variance) / samples.size());
      if (!representable(mean) || !representable(variance) || !representable(mean_se) ||
          !representable(variance_se))
        return false;
      output = {mean, variance, mean_se, variance_se};
      return true;
    }

    // Asymptotic two-sided Kolmogorov-Smirnov p-value Q(lambda). Small lambda
    // uses the Jacobi theta form 1 - sqrt(2*pi)/lambda * sum exp(-(2k-1)^2 pi^2 / (8 lambda^2)),
    // which converges faster there than the alternating series.
    double ks_probability(long double distance, long double effective_count) noexcept {
      if (distance == 0) return 1;
      const long double root = std::sqrt(effective_count);
      const long double lambda = root * distance;
      long double probability = 0;
      if (lambda < 1.18L) {
        long double cdf = 0;
        for (int k = 1; k <= 100; ++k) {
          const long double odd = 2 * k - 1;
          const long double term = std::exp(-odd * odd * kPi * kPi / (8 * lambda * lambda));
          cdf += term;
          if (term < 1e-20L) break;
        }
        probability = 1 - std::sqrt(2 * kPi) * cdf / lambda;
      } else {
        for (int k = 1; k <= 100; ++k) {
          const long double term = 2 * std::exp(-2 * k * k * lambda * lambda);
          probability += k % 2 == 1 ? term : -term;
          if (term < 1e-20L) break;
        }
      }
      return static_cast<double>(std::clamp(probability, 0.0L, 1.0L));
    }
  }  // namespace

  Status compare_complex(std::span<const c128> reference,
                         std::span<const c128> candidate,
                         const ComparisonOptions& options,
                         ComplexComparison& output) noexcept {
    return compare(reference, candidate, options, output);
  }

  Status compare_complex(std::span<const c64> reference,
                         std::span<const c64> candidate,
                         const ComparisonOptions& options,
                         ComplexComparison& output) noexcept {
    return compare(reference, candidate, options, output);
  }

  Status measure_image(std::span<const c128> image,
                       std::size_t rows,
                       std::size_t columns,
                       MainlobeRegion mainlobe,
                       ImageMetrics& output) noexcept {
    if (rows < 3 || columns < 3 || rows > std::numeric_limits<std::size_t>::max() / columns ||
        image.size() != rows * columns || mainlobe.row_begin >= mainlobe.row_end ||
        mainlobe.column_begin >= mainlobe.column_end || mainlobe.row_end > rows ||
        mainlobe.column_end > columns) {
      return invalid("invalid image shape or mainlobe rectangle");
    }

    long double maximum = 0;
    std::size_t peak = 0;
    for (std::size_t i = 0; i < image.size(); ++i) {
      if (!finite(image[i])) return invalid("image contains a nonfinite component");
      const long double value = power(image[i]);
      if (value > maximum) {
        maximum = value;
        peak = i;
      }
    }

    if (maximum == 0) return invalid("all-zero image has no impulse response");
    if (!representable(maximum)) return overflow();

    const std::size_t peak_row = peak / columns;
    const std::size_t peak_column = peak % columns;
    if (peak_row < mainlobe.row_begin || peak_row >= mainlobe.row_end ||
        peak_column < mainlobe.column_begin || peak_column >= mainlobe.column_end) {
      return invalid("mainlobe rectangle does not contain peak");
    }

    const auto along_row = [&](std::size_t row) {
      return power(image[row * columns + peak_column]);
    };

    const auto along_column = [&](std::size_t column) {
      return power(image[peak_row * columns + column]);
    };

    long double row_width = 0;
    long double column_width = 0;
    if (!width(along_row, rows, peak_row, maximum / 2, row_width) ||
        !width(along_column, columns, peak_column, maximum / 2, column_width)) {
      return invalid("image has no half-power crossing on each side of the peak");
    }

    long double main_sum = 0;
    long double side_sum = 0;
    long double side_maximum = 0;
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t column = 0; column < columns; ++column) {
        const long double value = power(image[row * columns + column]);
        if (row >= mainlobe.row_begin && row < mainlobe.row_end &&
            column >= mainlobe.column_begin && column < mainlobe.column_end) {
          main_sum += value;
        } else {
          side_sum += value;
          side_maximum = std::max(side_maximum, value);
        }
      }
    }

    output = {static_cast<double>(peak_row + peak_offset(along_row, rows, peak_row)),
              static_cast<double>(peak_column + peak_offset(along_column, columns, peak_column)),
              static_cast<double>(maximum),
              static_cast<double>(row_width),
              static_cast<double>(column_width),
              static_cast<double>(db_ratio(side_maximum, maximum)),
              static_cast<double>(db_ratio(side_sum, main_sum))};
    return success();
  }

  Status compare_samples(std::span<const double> reference,
                         std::span<const double> candidate,
                         StatisticalComparison& output) noexcept {
    if (reference.size() < 2 || candidate.size() < 2)
      return invalid("each sample set needs two values");
    for (std::span<const double> samples : {reference, candidate}) {
      for (double value : samples) {
        if (!std::isfinite(value)) return invalid("sample set contains a nonfinite value");
      }
    }

    StatisticalComparison result;
    WideMoments reference_moments;
    WideMoments candidate_moments;
    if (!moments(reference, reference_moments) || !moments(candidate, candidate_moments))
      return overflow();
    // Form the scores from the wide moments: a tiny nonzero SE can round to
    // zero as a double while the dimensionless score is still finite.
    result.mean_difference_standard_errors = static_cast<double>(normalized(
        std::abs(candidate_moments.mean - reference_moments.mean),
        std::hypot(reference_moments.mean_standard_error, candidate_moments.mean_standard_error)));
    result.variance_difference_standard_errors = static_cast<double>(normalized(
        std::abs(candidate_moments.population_variance - reference_moments.population_variance),
        std::hypot(reference_moments.variance_standard_error,
                   candidate_moments.variance_standard_error)));
    result.reference = narrow(reference_moments);
    result.candidate = narrow(candidate_moments);

    // KS distance: walk both sorted sets, stepping past every copy of the next
    // value so ties move both empirical CDFs together.
    try {
      std::vector<double> sorted_reference(reference.begin(), reference.end());
      std::vector<double> sorted_candidate(candidate.begin(), candidate.end());
      std::sort(sorted_reference.begin(), sorted_reference.end());
      std::sort(sorted_candidate.begin(), sorted_candidate.end());
      std::size_t i = 0;
      std::size_t j = 0;
      long double distance = 0;
      while (i < sorted_reference.size() || j < sorted_candidate.size()) {
        const double value = i == sorted_reference.size()
                                 ? sorted_candidate[j]
                                 : (j == sorted_candidate.size()
                                        ? sorted_reference[i]
                                        : std::min(sorted_reference[i], sorted_candidate[j]));
        while (i < sorted_reference.size() && sorted_reference[i] == value) ++i;
        while (j < sorted_candidate.size() && sorted_candidate[j] == value) ++j;
        distance = std::max(distance,
                            std::abs(static_cast<long double>(i) / sorted_reference.size() -
                                     static_cast<long double>(j) / sorted_candidate.size()));
      }
      result.ks_distance = static_cast<double>(distance);
      const long double effective =
          static_cast<long double>(sorted_reference.size()) * sorted_candidate.size() /
          (static_cast<long double>(sorted_reference.size()) + sorted_candidate.size());
      result.ks_asymptotic_p = ks_probability(distance, effective);
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "KS scratch allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "KS scratch construction failed");
    }

    output = result;
    return success();
  }

  Status compare_power_spectra(std::span<const double> reference,
                               std::span<const double> candidate,
                               SpectrumComparison& output) noexcept {
    if (reference.empty() || reference.size() != candidate.size()) {
      return invalid("power spectra must be nonempty and have equal size");
    }

    long double squared = 0;
    long double maximum = 0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
      const double reference_power = reference[i];
      const double candidate_power = candidate[i];
      if (!std::isfinite(reference_power) || !std::isfinite(candidate_power) ||
          reference_power < 0 || candidate_power < 0) {
        return invalid("power spectra must contain finite nonnegative bins");
      }
      const long double error =
          reference_power == candidate_power
              ? 0
              : (reference_power == 0 || candidate_power == 0
                     ? kWideInfinity
                     : std::abs(10 * (std::log10(static_cast<long double>(candidate_power)) -
                                      std::log10(static_cast<long double>(reference_power)))));
      maximum = std::max(maximum, error);
      squared += error * error;
    }

    output = {static_cast<double>(maximum),
              static_cast<double>(std::sqrt(squared / reference.size()))};
    return success();
  }
}  // namespace curf::validation
