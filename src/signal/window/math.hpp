// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_WINDOW_MATH_HPP_
#define CURF_SRC_DETAIL_WINDOW_MATH_HPP_

#include <cmath>
#include <cstdint>

#include "curf/signal/window.h"
#ifdef __CUDACC__
#define CURF_WINDOW_HD __host__ __device__
#else
#define CURF_WINDOW_HD
#endif
namespace curf::detail {
  inline constexpr double window_pi = 3.141592653589793238462643383279502884;

  inline double kaiser_beta_from_attenuation(double attenuation) {
    if (attenuation > 50) return 0.1102 * (attenuation - 8.7);
    if (attenuation > 21)
      return 0.5842 * std::pow(attenuation - 21, 0.4) + 0.07886 * (attenuation - 21);
    return 0;
  }

  struct CosineWindow {
    double coefficients[5];
  };

  CURF_WINDOW_HD inline CosineWindow cosine_window(std::uint32_t type) {
    switch (type) {
      case CURF_WINDOW_HANN:
        return {{0.5, -0.5}};
      case CURF_WINDOW_HAMMING:
        return {{0.54, -0.46}};
      case CURF_WINDOW_BLACKMAN:
        return {{0.42, -0.5, 0.08}};
      case CURF_WINDOW_BLACKMAN_HARRIS:
        return {{0.35875, -0.48829, 0.14128, -0.01168}};
      case CURF_WINDOW_FLAT_TOP:
        return {{0.21557895, -0.41663158, 0.277263158, -0.083578947, 0.006947368}};
      default:
        return {};
    }
  }

  // Exponentially scaled I0. The large-argument expansion avoids overflow.
  CURF_WINDOW_HD inline double bessel_i0e(double x) {
    double term = 1.0, sum = 1.0;
    if (x <= 30.0) {
      for (int k = 1; k < 100; ++k) {
        const double ratio = (x / 2.0) / k;
        term *= ratio * ratio;
        sum += term;
        if (term <= 0x1p-53 * sum) break;
      }
      return std::exp(-x) * sum;
    }
    for (int k = 1; k < 100; ++k) {
      const double odd = 2.0 * k - 1.0;
      const double next = term * ((odd * odd / (8.0 * k)) / x);
      if (next >= term) break;
      term = next;
      sum += term;
      if (term <= 0x1p-53 * sum) break;
    }
    return (sum / std::sqrt(x)) / std::sqrt(2.0 * window_pi);
  }

  CURF_WINDOW_HD inline double simple_window_value(std::uint32_t type,
                                                   std::int64_t n,
                                                   std::int64_t index,
                                                   double beta,
                                                   double alpha,
                                                   bool relative_kaiser = false) {
    if (n == 1 || type == CURF_WINDOW_NONE) return 1;
    if (type == CURF_WINDOW_KAISER) {
      const auto mirrored = index < n - 1 - index ? index : n - 1 - index;
      const double r =
          static_cast<double>(n - 1 - mirrored - mirrored) / static_cast<double>(n - 1);
      const double radius = std::sqrt(std::fmax(0.0, 1 - r * r));
      const double center_r = relative_kaiser && n % 2 == 0 ? 1.0 / static_cast<double>(n - 1) : 0;
      const double center_radius = std::sqrt(1 - center_r * center_r);
      const double denominator_radius = relative_kaiser ? center_radius : 1;
      const double divisor = radius + denominator_radius;
      const double exponent = divisor == 0 ? 0 : -beta * ((r * r - center_r * center_r) / divisor);
      const double numerator = bessel_i0e(beta * radius);
      const double denominator = bessel_i0e(beta * denominator_radius);
      return exponent < -700 ? std::exp(exponent + std::log(numerator) - std::log(denominator))
                             : std::exp(exponent) * (numerator / denominator);
    }
    if (type == CURF_WINDOW_TUKEY) {
      const double t = static_cast<double>(index) / static_cast<double>(n - 1);
      if (alpha == 0 || (t >= alpha / 2 && t <= 1 - alpha / 2)) return 1;
      const double edge = t < alpha / 2 ? t : 1 - t;
      return 0.5 * (1 + std::cos(window_pi * (2 * edge / alpha - 1)));
    }
    const auto x = static_cast<double>(index), denominator = static_cast<double>(n - 1);
    if (type == CURF_WINDOW_HANN) return 0.5 * (1 - std::cos(2 * window_pi * x / denominator));
    const CosineWindow window = cosine_window(type);
    double result = window.coefficients[0];
    for (int harmonic = 1; harmonic < 5; ++harmonic)
      if (window.coefficients[harmonic])
        result +=
            window.coefficients[harmonic] * std::cos(2 * window_pi * harmonic * x / denominator);
    return result;
  }

  inline double cosine_window_mean(std::uint32_t type, std::int64_t n) {
    const double constant = cosine_window(type).coefficients[0];
    // Each nonconstant harmonic sums to one unless it aliases DC.
    if (n > 5) return constant + (simple_window_value(type, n, 0, 0, 0) - constant) / n;
    double sum = 0;
    for (std::int64_t i = 0; i < n; ++i) sum += simple_window_value(type, n, i, 0, 0);
    return sum / n;
  }
}  // namespace curf::detail

#undef CURF_WINDOW_HD
#endif  // CURF_SRC_DETAIL_WINDOW_MATH_HPP_
