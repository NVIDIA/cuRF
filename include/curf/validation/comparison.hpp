// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Accuracy metrics used by validation cases to compare a candidate with a reference.
 *
 * All functions take dense host data, leave output unchanged on failure and
 * apply no acceptance threshold; callers decide pass or fail.
 */
#pragma once

#include <cstddef>
#include <curf/core/status.hpp>
#include <span>

#if defined(_WIN32)
#if defined(CURF_VALIDATION_BUILD)
#define CURF_VALIDATION_EXPORT __declspec(dllexport)
#else
#define CURF_VALIDATION_EXPORT __declspec(dllimport)
#endif
#else
#define CURF_VALIDATION_EXPORT __attribute__((visibility("default")))
#endif

namespace curf::validation {
  /**
   * How the scaled metrics scale the candidate: not at all, by
   * ComparisonOptions::fixed_scale, or by the least-squares complex scale that
   * minimizes ||scale * candidate - reference||. A fitted scale is for
   * diagnosis only; a fixed scale comes from a separate calibration case.
   */
  enum class ScalePolicy { none, fixed, fit_complex_diagnostic };

  /** Inputs of compare_complex besides the data. */
  struct ComparisonOptions {
    ScalePolicy scale_policy{ScalePolicy::none};  ///< how the scaled metrics scale the candidate
    c128 fixed_scale{1.0, 0.0};                   ///< used by ScalePolicy::fixed; always finite
    bool has_uncancelled_reference{false};        ///< enables absolute_over_uncancelled_l1
    /** Denominator of ErrorMetrics::absolute_over_uncancelled_l1; positive when enabled. */
    double uncancelled_reference_l1{0.0};
  };

  /** Error norms of one comparison; see compare_complex. */
  struct ErrorMetrics {
    double absolute_l2{0.0};       ///< E = ||candidate - reference||
    double maximum_absolute{0.0};  ///< largest |candidate[i] - reference[i]|
    double relative_l2{0.0};
    double ser_db{0.0};
    double absolute_over_uncancelled_l1{0.0};  ///< 0 unless has_uncancelled_reference
  };

  /** Unscaled and scaled error metrics and the scale that was applied. */
  struct ComplexComparison {
    ErrorMetrics raw;                ///< of candidate - reference
    ErrorMetrics scaled;             ///< of candidate_scale * candidate - reference
    c128 candidate_scale{1.0, 0.0};  ///< the applied scale, rounded to double; 1 for none
    ScalePolicy scale_policy{ScalePolicy::none};  ///< copied from ComparisonOptions
    bool has_uncancelled_reference{false};        ///< copied from ComparisonOptions
  };

  /**
   * With E = ||candidate - reference|| and R = ||reference||: relative L2 = E/R
   * and SER = 20 log10(R/E). E = 0 gives 0 and +inf (also when R = 0); R = 0 < E
   * gives +inf and -inf. absolute_over_uncancelled_l1 = E / uncancelled_reference_l1,
   * which must be positive when enabled. Empty or mismatched vectors, nonfinite
   * values or options and a fit to a zero-energy candidate return
   * invalid_argument; a finite metric beyond double range returns work_limit.
   */
  CURF_VALIDATION_EXPORT Status compare_complex(std::span<const c128> reference,
                                                std::span<const c128> candidate,
                                                const ComparisonOptions& options,
                                                ComplexComparison& output) noexcept;
  /** compare_complex for single-precision data, with the same long double accumulation. */
  CURF_VALIDATION_EXPORT Status compare_complex(std::span<const c64> reference,
                                                std::span<const c64> candidate,
                                                const ComparisonOptions& options,
                                                ComplexComparison& output) noexcept;

  /** Half-open row and column ranges [begin, end) of the mainlobe. */
  struct MainlobeRegion {
    std::size_t row_begin{0};
    std::size_t row_end{0};
    std::size_t column_begin{0};
    std::size_t column_end{0};
  };

  /** Point-target quality of an image; see measure_image. */
  struct ImageMetrics {
    /// @{
    /** Peak position in fractional pixels: the peak sample plus a parabolic offset. */
    double peak_row{0.0};
    double peak_column{0.0};
    /// @}
    double peak_power{0.0};         ///< |z|^2 of the peak sample
    double row_irw_pixels{0.0};     ///< IRW across rows, through the peak column
    double column_irw_pixels{0.0};  ///< IRW across columns, through the peak row
    double pslr_db{0.0};
    double islr_db{0.0};
  };

  /**
   * Point-target quality of a row-major complex image, with power = |z|^2. The
   * half-open mainlobe rectangle must contain the peak. The peak position uses
   * a three-point parabolic fit per axis; the impulse response width (IRW) uses
   * interpolated half-power crossings through the peak. PSLR = 10 log10(max
   * side / peak) and ISLR = 10 log10(sum side / sum main), -inf with no sidelobe
   * power. An image smaller than 3 x 3 or not rows * columns long, an empty or
   * out-of-range rectangle, nonfinite values, missing crossings or an all-zero
   * image return invalid_argument.
   */
  CURF_VALIDATION_EXPORT Status measure_image(std::span<const c128> image,
                                              std::size_t rows,
                                              std::size_t columns,
                                              MainlobeRegion mainlobe,
                                              ImageMetrics& output) noexcept;

  /** Population moments of one sample set and their standard errors. */
  struct SampleMoments {
    double mean{0.0};
    double population_variance{0.0};
    double mean_standard_error{0.0};
    double variance_standard_error{0.0};
  };

  /** Two-sample comparison; see compare_samples. */
  struct StatisticalComparison {
    SampleMoments reference;
    SampleMoments candidate;
    /** |candidate mean - reference mean| over the two SEs in quadrature. */
    double mean_difference_standard_errors{0.0};
    /** |candidate variance - reference variance| over the two SEs in quadrature. */
    double variance_difference_standard_errors{0.0};
    double ks_distance{0.0};
    double ks_asymptotic_p{0.0};
  };

  /**
   * Needs at least two finite samples per set (else invalid_argument); counts
   * may differ. Moments use the population variance: SE(mean) = sqrt(var/n),
   * SE(var) = sqrt((m4 - var^2)/n) with m4 the fourth central moment.
   * Difference scores divide by the two SEs added in quadrature (0/0 = 0,
   * nonzero/0 = +inf). The Kolmogorov-Smirnov distance D treats ties together;
   * its asymptotic two-sided p-value is
   * Q(lambda) = 2 sum_{k>=1} (-1)^(k-1) exp(-2 k^2 lambda^2) with
   * lambda = D sqrt(n m / (n + m)), clamped to [0, 1], with no finite-sample
   * correction. Allocates host scratch for the sort.
   */
  CURF_VALIDATION_EXPORT Status compare_samples(std::span<const double> reference,
                                                std::span<const double> candidate,
                                                StatisticalComparison& output) noexcept;

  /** dB error of two power spectra; see compare_power_spectra. */
  struct SpectrumComparison {
    double maximum_absolute_db{0.0};  ///< largest per-bin |dB| error
    double rms_db{0.0};               ///< root mean square of the per-bin dB errors
  };

  /**
   * Per-bin dB error of paired nonnegative finite power bins, without any
   * fitted normalization. Two zero bins have 0 dB error; one zero bin is +inf.
   * Empty or mismatched spectra or a negative or nonfinite bin return
   * invalid_argument.
   */
  CURF_VALIDATION_EXPORT Status compare_power_spectra(std::span<const double> reference,
                                                      std::span<const double> candidate,
                                                      SpectrumComparison& output) noexcept;
}  // namespace curf::validation
