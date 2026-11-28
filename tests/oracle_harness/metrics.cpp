// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cmath>
#include <curf/validation/comparison.hpp>
#include <iostream>
#include <limits>

namespace {
  using namespace curf;
  using namespace curf::validation;
  int failures = 0;
  void check(bool result, const char* message) {
    if (!result) {
      std::cerr << message << '\n';
      ++failures;
    }
  }
  void near(double actual, double expected, const char* message, double tolerance = 1e-12) {
    check(std::abs(actual - expected) <= tolerance, message);
  }
  void complex_checks() {
    const std::array<c128, 2> reference{{{3, 4}, {0, 0}}};
    const std::array<c128, 2> candidate{{{3, 4}, {0, 1}}};
    ComplexComparison result;
    check(is_ok(compare_complex(reference, candidate, {}, result)), "complex comparison status");
    near(result.raw.absolute_l2, 1, "analytical complex L2");
    near(result.raw.maximum_absolute, 1, "analytical complex max error");
    near(result.raw.relative_l2, 0.2, "analytical relative L2");
    near(result.raw.ser_db, 20 * std::log10(5), "analytical SER");

    const std::array<c128, 2> doubled{{{6, 8}, {0, 0}}};
    ComparisonOptions fixed;
    fixed.scale_policy = ScalePolicy::fixed;
    fixed.fixed_scale = {0.5, 0};
    check(is_ok(compare_complex(reference, doubled, fixed, result)), "fixed scale status");
    near(result.raw.relative_l2, 1, "raw radiometry remains visible");
    check(result.scaled.relative_l2 == 0 && result.scaled.ser_db > 0 &&
              std::isinf(result.scaled.ser_db),
          "fixed scale exact equality");

    const std::array<c128, 2> independent{{{1, 0}, {1, 0}}};
    const std::array<c128, 2> range_change{{{1, 0}, {2, 0}}};
    ComparisonOptions fit;
    fit.scale_policy = ScalePolicy::fit_complex_diagnostic;
    check(is_ok(compare_complex(independent, range_change, fit, result)), "fit scale status");
    near(result.candidate_scale.real(), 0.6, "diagnostic scale");
    near(result.scaled.absolute_l2, std::sqrt(0.2), "range dependence remains after fitting");
    near(result.raw.absolute_l2, 1, "range-dependent raw error");

    const std::array<c128, 1> zero{{{0, 0}}};
    const std::array<c128, 1> residual{{{1e-12, 0}}};
    ComparisonOptions cancellation;
    cancellation.has_uncancelled_reference = true;
    cancellation.uncancelled_reference_l1 = 2;
    check(is_ok(compare_complex(zero, residual, cancellation, result)), "cancellation status");
    near(result.raw.absolute_l2, 1e-12, "absolute cancellation error", 1e-25);
    near(result.raw.absolute_over_uncancelled_l1, 5e-13, "uncancelled normalization", 1e-25);
    check(std::isinf(result.raw.relative_l2) && result.raw.ser_db < 0 &&
              std::isinf(result.raw.ser_db),
          "zero reference mismatch semantics");
    check(is_ok(compare_complex(zero, zero, {}, result)), "both-zero status");
    check(result.raw.relative_l2 == 0 && std::isinf(result.raw.ser_db) && result.raw.ser_db > 0,
          "both-zero equality semantics");
    result.raw.absolute_l2 = 123;
    check(!is_ok(compare_complex(zero, zero, fit, result)), "undefined zero fit rejected");
    near(result.raw.absolute_l2, 123, "bad fit preserves output");
    check(!is_ok(compare_complex(reference, zero, {}, result)), "size mismatch rejected");
    const std::array<c128, 1> nan{{{std::numeric_limits<double>::quiet_NaN(), 0}}};
    check(!is_ok(compare_complex(nan, zero, {}, result)), "nonfinite component rejected");
    cancellation.uncancelled_reference_l1 = 0;
    check(!is_ok(compare_complex(zero, residual, cancellation, result)),
          "zero denominator rejected");
    const std::array<c64, 1> single_ref{{{1, 0}}};
    const std::array<c64, 1> single_candidate{{{1, 1}}};
    check(is_ok(compare_complex(single_ref, single_candidate, {}, result)), "c64 overload");
    near(result.raw.relative_l2, 1, "c64 analytical error");

    const std::array<c128, 1> tiny{{{1e-250, 0}}};
    const std::array<c128, 1> huge{{{1e250, 0}}};
    check(is_ok(compare_complex(tiny, huge, {}, result)), "finite norms with overflowing ratio");
    check(std::isinf(result.raw.relative_l2) && result.raw.relative_l2 > 0,
          "relative L2 saturates above double range");
    near(result.raw.absolute_l2 / 1e250, 1, "extreme finite absolute L2");
    near(result.raw.ser_db, -10000, "SER retains finite extreme ratio");

    const std::array<c128, 2> mixed{{{1e250, 0}, {1e-250, 0}}};
    const std::array<c128, 2> lost_tiny{{{1e250, 0}, {0, 0}}};
    check(is_ok(compare_complex(mixed, lost_tiny, {}, result)),
          "finite norms with underflowing ratio");
    check(result.raw.relative_l2 == 0, "relative L2 rounds below double range");
    near(result.raw.absolute_l2 / 1e-250, 1, "tiny finite absolute L2");
    near(result.raw.ser_db, 10000, "SER retains finite inverse extreme ratio");

    check(is_ok(compare_complex(tiny, huge, fit, result)), "underflowing fitted scale status");
    check(result.candidate_scale == c128{0, 0}, "underflowing fit reports actual public scale");
    near(result.scaled.absolute_l2 / 1e-250, 1, "scaled error uses returned zero scale");
    near(result.scaled.relative_l2, 1, "scaled relative error uses returned zero scale");
    near(result.scaled.ser_db, 0, "scaled SER uses returned zero scale");
  }

  void image_checks() {
    std::array<c128, 25> image{};
    image[12] = {2, 0};
    image[7] = image[11] = image[13] = image[17] = {1, 0};
    image[0] = {0.5, 0};
    ImageMetrics result;
    check(is_ok(measure_image(image, 5, 5, {1, 4, 1, 4}, result)), "image measurement status");
    near(result.peak_row, 2, "symmetric row peak");
    near(result.peak_column, 2, "symmetric column peak");
    near(result.row_irw_pixels, 4.0 / 3, "analytical row half-power width");
    near(result.column_irw_pixels, 4.0 / 3, "analytical column half-power width");
    near(result.pslr_db, 10 * std::log10(1.0 / 16), "analytical sidelobe peak");
    near(result.islr_db, 10 * std::log10(1.0 / 32), "analytical integrated sidelobe");
    image[13] = {std::sqrt(3.0), 0};
    check(is_ok(measure_image(image, 5, 5, {1, 4, 1, 4}, result)), "asymmetric image status");
    near(result.peak_column, 2.25, "parabolic subpixel peak");
    near(result.column_irw_pixels, 2, "asymmetric half-power width");
    image[0] = {0, 0};
    check(is_ok(measure_image(image, 5, 5, {1, 4, 1, 4}, result)), "zero sidelobe status");
    check(std::isinf(result.pslr_db) && result.pslr_db < 0 && std::isinf(result.islr_db),
          "zero sidelobe logarithms");
    result.peak_power = 123;
    check(!is_ok(measure_image(image, 5, 5, {0, 1, 0, 1}, result)),
          "peak outside mainlobe rejected");
    near(result.peak_power, 123, "invalid image preserves output");
    image.fill({0, 0});
    check(!is_ok(measure_image(image, 5, 5, {1, 4, 1, 4}, result)), "all-zero image rejected");
    image.fill({1, 0});
    check(!is_ok(measure_image(image, 5, 5, {0, 5, 0, 5}, result)), "missing crossings rejected");
  }

  void statistical_checks() {
    const std::array<double, 2> reference{-1, 1};
    const std::array<double, 2> candidate{1, 3};
    StatisticalComparison result;
    check(is_ok(compare_samples(reference, candidate, result)), "statistical comparison status");
    near(result.reference.mean, 0, "analytical mean");
    near(result.reference.population_variance, 1, "analytical population variance");
    near(result.reference.mean_standard_error, std::sqrt(0.5), "analytical mean SE");
    near(result.reference.variance_standard_error, 0, "analytical variance SE");
    near(result.mean_difference_standard_errors, 2, "analytical mean difference score");
    near(result.ks_distance, 0.5, "tied-value KS distance");
    check(is_ok(compare_samples(reference, reference, result)), "identical sample status");
    near(result.ks_distance, 0, "identical sample KS distance");
    near(result.ks_asymptotic_p, 1, "zero-distance KS p");
    const std::array<double, 2> low{-1, -1};
    const std::array<double, 2> high{1, 1};
    check(is_ok(compare_samples(low, high, result)), "constant sample status");
    check(std::isinf(result.mean_difference_standard_errors), "zero SE nonzero difference");
    near(result.ks_distance, 1, "separated sample distance");
    const double expected_p =
        2 * (std::exp(-2.0) - std::exp(-8.0) + std::exp(-18.0) - std::exp(-32.0) + std::exp(-50.0));
    near(result.ks_asymptotic_p, expected_p, "nonzero analytical asymptotic KS p", 1e-14);
    const std::array<double, 4> repeated{-1, -1, 1, 1};
    check(is_ok(compare_samples(reference, repeated, result)), "unequal sample count allowed");
    near(result.ks_distance, 0, "unequal count empirical distributions");
    const std::array<double, 1> short_set{1};
    check(!is_ok(compare_samples(short_set, reference, result)), "one sample rejected");
    const std::array<double, 2> nonfinite{0, std::numeric_limits<double>::infinity()};
    check(!is_ok(compare_samples(nonfinite, reference, result)), "nonfinite samples rejected");

    const double amplitude = 1e-200;
    const std::array<double, 3> tiny_reference{-amplitude, 0, amplitude};
    const std::array<double, 3> tiny_candidate{-2 * amplitude, 0, 2 * amplitude};
    check(is_ok(compare_samples(tiny_reference, tiny_candidate, result)),
          "tiny finite moments status");
    near(result.variance_difference_standard_errors,
         std::sqrt(54.0 / 17),
         "dimensionless variance score survives public variance underflow");
    check(result.reference.population_variance == 0 && result.candidate.population_variance == 0,
          "public tiny variances narrow to double zero");

    const std::array<double, 3> power_reference{1, 10, 0};
    const std::array<double, 3> power_candidate{10, 1, 0};
    SpectrumComparison spectrum;
    check(is_ok(compare_power_spectra(power_reference, power_candidate, spectrum)),
          "spectrum status");
    near(spectrum.maximum_absolute_db, 10, "power dB uses factor ten");
    near(spectrum.rms_db, std::sqrt(200.0 / 3), "zero bins included in RMS");
    const std::array<double, 1> zeros{0};
    const std::array<double, 1> ones{1};
    check(is_ok(compare_power_spectra(zeros, ones, spectrum)), "one-zero spectrum status");
    check(std::isinf(spectrum.maximum_absolute_db) && std::isinf(spectrum.rms_db),
          "one-zero spectrum infinite error");
    const std::array<double, 1> negative{-1};
    check(!is_ok(compare_power_spectra(negative, ones, spectrum)), "negative power rejected");
  }
}  // namespace

int main() {
  complex_checks();
  image_checks();
  statistical_checks();
  return failures == 0 ? 0 : 1;
}
