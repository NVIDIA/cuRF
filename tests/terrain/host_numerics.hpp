// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Independent host numerics for the terrain tests: a portable random
// sequence, compensated sums, digamma and trigamma, sample statistics and a 2-D wrapper of the
// shared FP64 host FFT. Nothing here calls the plug-in.

#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <curf_internal/fft.hpp>
#include <limits>
#include <numbers>
#include <utility>
#include <vector>

namespace terrain_test {

  inline constexpr double kPi = std::numbers::pi;
  inline constexpr double kTwoPi = 2.0 * std::numbers::pi;
  inline constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

  using Complex = std::complex<double>;

  // A point in the scene frame, m.
  struct Point {
    double x = 0.0;
    double y = 0.0;
  };

  // One FP32 ulp of |value|.
  inline double float_ulp(double value) {
    const float magnitude = static_cast<float>(std::abs(value));
    return static_cast<double>(std::nextafter(magnitude, std::numeric_limits<float>::infinity()) -
                               magnitude);
  }

  // ---- Random numbers: SplitMix64, a fixed portable sequence ----

  class SplitMix64 {
   public:
    explicit SplitMix64(std::uint64_t seed) : state_(seed) {}

    std::uint64_t next() {
      state_ += 0x9e3779b97f4a7c15ULL;
      std::uint64_t value = state_;
      value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
      value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
      return value ^ (value >> 31);
    }

    // Uniform in [0, 1).
    double uniform() { return static_cast<double>(next() >> 11) * 0x1p-53; }

    // Uniform in (0, 1).
    double open_uniform() { return (static_cast<double>(next() >> 12) + 0.5) * 0x1p-52; }

    // Uniform integer in [0, count).
    std::uint64_t below(std::uint64_t count) {
      return static_cast<std::uint64_t>(uniform() * static_cast<double>(count)) % count;
    }

    // Standard normal (Box-Muller, one value per call).
    double normal() {
      const double radius = std::sqrt(-2.0 * std::log(open_uniform()));
      return radius * std::cos(kTwoPi * uniform());
    }

   private:
    std::uint64_t state_;
  };

  // ---- Sums and sample statistics ----

  // Neumaier compensated sum.
  class CompensatedSum {
   public:
    void add(double term) {
      const double total = sum_ + term;
      compensation_ +=
          std::abs(sum_) >= std::abs(term) ? (sum_ - total) + term : (term - total) + sum_;
      sum_ = total;
    }
    double value() const { return sum_ + compensation_; }

   private:
    double sum_ = 0.0;
    double compensation_ = 0.0;
  };

  inline double mean_of(const std::vector<double>& values) {
    CompensatedSum sum;
    for (const double value : values) {
      sum.add(value);
    }
    return values.empty() ? kNaN : sum.value() / static_cast<double>(values.size());
  }

  // Sample standard deviation (n - 1).
  inline double sd_of(const std::vector<double>& values) {
    if (values.size() < 2) {
      return kNaN;
    }
    const double mean = mean_of(values);
    CompensatedSum sum;
    for (const double value : values) {
      sum.add((value - mean) * (value - mean));
    }
    return std::sqrt(sum.value() / static_cast<double>(values.size() - 1));
  }

  // Quantile by linear interpolation between order statistics (Hyndman-Fan type 7).
  inline double quantile_of(std::vector<double> values, double probability) {
    if (values.empty()) {
      return kNaN;
    }
    std::sort(values.begin(), values.end());
    const double position = probability * static_cast<double>(values.size() - 1);
    const std::size_t lower = static_cast<std::size_t>(std::floor(position));
    const std::size_t upper = std::min(lower + 1, values.size() - 1);
    const double fraction = position - static_cast<double>(lower);
    return values[lower] + fraction * (values[upper] - values[lower]);
  }

  // ---- Digamma and trigamma (recurrence to x >= 8, then the asymptotic series) ----

  inline double digamma(double x) {
    double shift = 0.0;
    while (x < 8.0) {
      shift -= 1.0 / x;
      x += 1.0;
    }
    const double inverse = 1.0 / x;
    const double inverse2 = inverse * inverse;
    const double series =
        inverse2 * (1.0 / 12.0 -
                    inverse2 * (1.0 / 120.0 -
                                inverse2 * (1.0 / 252.0 -
                                            inverse2 * (1.0 / 240.0 - inverse2 * (1.0 / 132.0)))));
    return shift + std::log(x) - 0.5 * inverse - series;
  }

  // Trigamma: recurrence to x >= 12, then the asymptotic series through the Bernoulli B_10 term;
  // the first omitted term, (691/2730) x^-13, is below 3e-15 there.
  inline double trigamma(double x) {
    double shift = 0.0;
    while (x < 12.0) {
      shift += 1.0 / (x * x);
      x += 1.0;
    }
    const double inverse = 1.0 / x;
    const double inverse2 = inverse * inverse;
    const double series =
        inverse *
        (1.0 +
         inverse *
             (0.5 + inverse * (1.0 / 6.0 -
                               inverse2 * (1.0 / 30.0 -
                                           inverse2 * (1.0 / 42.0 -
                                                       inverse2 * (1.0 / 30.0 -
                                                                   inverse2 * (5.0 / 66.0)))))));
    return shift + series;
  }

  // ---- FFT: the shared FP64 host FFT ----

  // In-place unscaled 2-D transform of a row-major [ny, nx] array (rows, then columns); sign -1
  // is the forward transform exp(-2 pi i k n / N), +1 the inverse.
  inline void fft_2d(std::vector<Complex>& data, int nx, int ny, int sign) {
    curf::internal::fft_2d(
        data,
        static_cast<std::size_t>(ny),
        static_cast<std::size_t>(nx),
        sign < 0 ? curf::internal::FftDirection::forward : curf::internal::FftDirection::inverse);
  }

  // Signed frequency index of DFT bin `index` of length n: 0..n/2 then -(n - index).
  inline int signed_frequency(int index, int n) { return index <= n / 2 ? index : index - n; }

}  // namespace terrain_test
