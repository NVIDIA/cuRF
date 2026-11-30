// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Shared helpers for the ocean-surface tests: a check log that prints one measured-vs-expected
// line per check, adaptive Gauss-Kronrod quadrature, compensated sums, and an independent
// transcription of the spectrum formulas of docs/explanation/simulation/physics/ocean-surface.md.
// Expected values never come from the plugin; only its outputs are measured here.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <curf/core/constants.hpp>
#include <curf/core/status.hpp>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numbers>
#include <queue>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace ocean_surface_test {

  inline constexpr double kPi = std::numbers::pi;
  inline constexpr double kTwoPi = 2.0 * std::numbers::pi;

  // Prints one line per check and remembers whether any failed.
  class CheckLog {
   public:
    explicit CheckLog(std::string test_name) : test_name_(std::move(test_name)) {}

    bool near_abs(const std::string& what, double measured, double expected, double tolerance) {
      const double error = std::abs(measured - expected);
      return record(what, measured, expected, error, tolerance, error <= tolerance);
    }

    bool near_rel(const std::string& what, double measured, double expected, double tolerance) {
      const double error = std::abs(measured - expected) / std::abs(expected);
      return record(what, measured, expected, error, tolerance, error <= tolerance);
    }

    // Bitwise-equal doubles (the same value, printed with 17 significant digits).
    bool same(const std::string& what, double measured, double expected) {
      const bool pass = measured == expected;
      std::ostringstream line;
      line << std::setprecision(17) << test_name_ << ": " << what << ": measured " << measured
           << " expected " << expected << (pass ? " ok" : " FAIL");
      std::cout << line.str() << '\n';
      failed_ = failed_ || !pass;
      return pass;
    }

    // Passes when measured <= limit; "expected" is printed as the limit.
    bool at_most(const std::string& what, double measured, double limit) {
      return record(what, measured, limit, measured, limit, measured <= limit);
    }

    bool at_least(const std::string& what, double measured, double limit) {
      return record(what, measured, limit, measured, limit, measured >= limit);
    }

    // Passes when low <= measured <= high.
    bool within(const std::string& what, double measured, double low, double high) {
      const bool pass = measured >= low && measured <= high;
      std::ostringstream line;
      line << std::setprecision(15) << test_name_ << ": " << what << ": measured " << measured
           << " expected [" << low << ", " << high << "]" << (pass ? " ok" : " FAIL");
      std::cout << line.str() << '\n';
      failed_ = failed_ || !pass;
      return pass;
    }

    bool equal(const std::string& what, std::int64_t measured, std::int64_t expected) {
      std::cout << test_name_ << ": " << what << ": measured " << measured << " expected "
                << expected << (measured == expected ? " ok" : " FAIL") << '\n';
      failed_ = failed_ || measured != expected;
      return measured == expected;
    }

    bool is_true(const std::string& what, bool condition, const std::string& detail = "") {
      std::cout << test_name_ << ": " << what << (detail.empty() ? "" : ": ") << detail
                << (condition ? " ok" : " FAIL") << '\n';
      failed_ = failed_ || !condition;
      return condition;
    }

    bool status_ok(const std::string& what, const curf::Status& status) {
      return status_code(what, status, curf::StatusCode::ok);
    }

    bool status_code(const std::string& what,
                     const curf::Status& status,
                     curf::StatusCode expected) {
      const bool pass = status.code == expected;
      std::cout << test_name_ << ": " << what << ": status " << static_cast<int>(status.code)
                << " expected " << static_cast<int>(expected)
                << (status.message != nullptr ? std::string(" (") + status.message + ")" : "")
                << (pass ? " ok" : " FAIL") << '\n';
      failed_ = failed_ || !pass;
      return pass;
    }

    void note(const std::string& text) const { std::cout << test_name_ << ": " << text << '\n'; }

    int finish() const {
      std::cout << test_name_ << (failed_ ? ": FAILED" : ": passed") << '\n';
      return failed_ ? 1 : 0;
    }

   private:
    bool record(const std::string& what,
                double measured,
                double expected,
                double error,
                double tolerance,
                bool pass) {
      std::ostringstream line;
      line << std::setprecision(15) << test_name_ << ": " << what << ": measured " << measured
           << " expected " << expected << " error " << error << " tolerance " << tolerance
           << (pass ? " ok" : " FAIL");
      std::cout << line.str() << '\n';
      failed_ = failed_ || !pass;
      return pass;
    }

    std::string test_name_;
    bool failed_ = false;
  };

  // The larger of the two, where a NaN candidate (or a NaN so far) wins, so it fails the check.
  inline double worst_of(double worst_so_far, double candidate) {
    if (std::isnan(worst_so_far)) {
      return worst_so_far;
    }
    return candidate <= worst_so_far ? worst_so_far : candidate;
  }

  inline std::string format(double value, int digits = 6) {
    std::ostringstream text;
    text << std::setprecision(digits) << value;
    return text.str();
  }

  // Neumaier compensated sum: the error does not grow with the number of terms.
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

  struct QuadratureResult {
    double value = 0.0;
    double error_estimate = 0.0;
    bool converged = false;
    std::int64_t segment_count = 0;
  };

  namespace detail {

    // 15-point Gauss-Kronrod rule on [-1, 1] (QUADPACK qk15): positive nodes, descending,
    // then the center. Odd indices 1, 3, 5 and the center are also the 7-point Gauss nodes.
    inline constexpr double kKronrodNodes[8] = {0.991455371120812639206854697526329,
                                                0.949107912342758524526189684047851,
                                                0.864864423359769072789712788640926,
                                                0.741531185599394439863864773280788,
                                                0.586087235467691130294144845693013,
                                                0.405845151377397166906606412076961,
                                                0.207784955007898467600689403773245,
                                                0.000000000000000000000000000000000};
    inline constexpr double kKronrodWeights[8] = {0.022935322010529224963732008058970,
                                                  0.063092092629978553290700663189204,
                                                  0.104790010322250183839876322541518,
                                                  0.140653259715525918745189590510238,
                                                  0.169004726639267902826583426598550,
                                                  0.190350578064785409913256402421014,
                                                  0.204432940075298892414161999234649,
                                                  0.209482141084727828012999174891714};
    inline constexpr double kGaussWeights[4] = {0.129484966168869693270611432679082,
                                                0.279705391489276667901467771423780,
                                                0.381830050505118944950369775488975,
                                                0.417959183673469387755102040816327};

    struct Segment {
      double lower;
      double upper;
      double integral;
      double error;
    };

    // The Kronrod estimate, with |Kronrod - Gauss| as its (conservative) error.
    template <typename Function>
    Segment gauss_kronrod_15(const Function& integrand, double lower, double upper) {
      const double center = 0.5 * (lower + upper);
      const double half_width = 0.5 * (upper - lower);
      const double center_value = integrand(center);
      double kronrod = center_value * kKronrodWeights[7];
      double gauss = center_value * kGaussWeights[3];
      for (int i = 0; i < 7; ++i) {
        const double offset = half_width * kKronrodNodes[i];
        const double pair = integrand(center - offset) + integrand(center + offset);
        kronrod += kKronrodWeights[i] * pair;
        if (i % 2 == 1) {
          gauss += kGaussWeights[i / 2] * pair;
        }
      }
      return {lower, upper, kronrod * half_width, std::abs((kronrod - gauss) * half_width)};
    }

  }  // namespace detail

  // Globally adaptive Gauss-Kronrod quadrature (QUADPACK QAG strategy): the segment with the
  // largest error is bisected until the summed error is at most
  // max(absolute_tolerance, relative_tolerance * |integral|). The breakpoints (ascending)
  // start the segment list; put kinks and cusps there.
  template <typename Function>
  QuadratureResult integrate(const Function& integrand,
                             const std::vector<double>& breakpoints,
                             double relative_tolerance,
                             double absolute_tolerance = 0.0,
                             std::int64_t max_segments = 2000) {
    using detail::Segment;
    const auto smaller_error = [](const Segment& a, const Segment& b) { return a.error < b.error; };
    std::priority_queue<Segment, std::vector<Segment>, decltype(smaller_error)> segments(
        smaller_error);

    double integral = 0.0;
    double error = 0.0;
    for (std::size_t i = 0; i + 1 < breakpoints.size(); ++i) {
      if (breakpoints[i + 1] > breakpoints[i]) {
        const Segment segment =
            detail::gauss_kronrod_15(integrand, breakpoints[i], breakpoints[i + 1]);
        integral += segment.integral;
        error += segment.error;
        segments.push(segment);
      }
    }

    QuadratureResult result;
    while (!segments.empty()) {
      if (error <= std::max(absolute_tolerance, relative_tolerance * std::abs(integral))) {
        result.converged = true;
        break;
      }
      if (static_cast<std::int64_t>(segments.size()) >= max_segments) {
        break;
      }
      const Segment worst = segments.top();
      const double middle = 0.5 * (worst.lower + worst.upper);
      if (!(middle > worst.lower && middle < worst.upper)) {
        break;
      }
      segments.pop();
      const Segment left = detail::gauss_kronrod_15(integrand, worst.lower, middle);
      const Segment right = detail::gauss_kronrod_15(integrand, middle, worst.upper);
      integral += left.integral + right.integral - worst.integral;
      error += left.error + right.error - worst.error;
      segments.push(left);
      segments.push(right);
    }

    // Recompute the totals from the final segments, so the update rounding does not remain.
    CompensatedSum integral_sum;
    CompensatedSum error_sum;
    result.segment_count = static_cast<std::int64_t>(segments.size());
    while (!segments.empty()) {
      integral_sum.add(segments.top().integral);
      error_sum.add(segments.top().error);
      segments.pop();
    }
    result.value = integral_sum.value();
    result.error_estimate = error_sum.value();
    const double target = std::max(absolute_tolerance, relative_tolerance * std::abs(result.value));
    result.converged = result.converged || result.error_estimate <= target;
    return result;
  }

  // ---- Independent transcription of the spectrum formulas ----

  inline double peak_angular_frequency_rad_s(double tp_s) { return kTwoPi / tp_s; }

  // S(omega) / A_gamma (the frequency spectrum):
  // (5/16) Hs^2 wp^4 w^-5 exp(-1.25 (wp/w)^4) gamma^r, r = exp(-(w - wp)^2 / (2 sigma^2 wp^2)),
  // sigma = 0.07 for w <= wp and 0.09 above.
  inline double jonswap_shape_m2s(double hs_m, double tp_s, double gamma, double omega_rad_s) {
    if (!(omega_rad_s > 0.0)) {
      return 0.0;
    }
    const double peak_rad_s = peak_angular_frequency_rad_s(tp_s);
    const double sigma = omega_rad_s <= peak_rad_s ? 0.07 : 0.09;
    const double offset = (omega_rad_s - peak_rad_s) / (sigma * peak_rad_s);
    const double enhancement_exponent = std::exp(-0.5 * offset * offset);
    const double peak_ratio = peak_rad_s / omega_rad_s;
    const double peak_ratio_4 = (peak_ratio * peak_ratio) * (peak_ratio * peak_ratio);
    const double pierson_moskowitz_m2s =
        (5.0 / 16.0) * hs_m * hs_m * peak_ratio_4 / omega_rad_s * std::exp(-1.25 * peak_ratio_4);
    return pierson_moskowitz_m2s * std::pow(gamma, enhancement_exponent);
  }

  // s(omega) of the directional spreading.
  inline double spreading_exponent(double spreading_s_max, double tp_s, double omega_rad_s) {
    const double peak_rad_s = peak_angular_frequency_rad_s(tp_s);
    const double ratio = omega_rad_s / peak_rad_s;
    return omega_rad_s <= peak_rad_s ? spreading_s_max * std::pow(ratio, 5.0)
                                     : spreading_s_max * std::pow(ratio, -2.5);
  }

  // ln G(s), G(s) = 2^(2s-1) Gamma(s+1)^2 / (pi Gamma(2s+1)), from lgamma so large s stays finite.
  inline double log_spreading_normalization(double spreading_exponent_value) {
    const double s = spreading_exponent_value;
    return (2.0 * s - 1.0) * std::numbers::ln2 + 2.0 * std::lgamma(s + 1.0) - std::log(kPi) -
           std::lgamma(2.0 * s + 1.0);
  }

  // D(theta) = G(s) cos^(2s)((theta - theta0) / 2), with theta - theta0 reduced to [-pi, pi].
  inline double spreading_per_rad(double spreading_exponent_value,
                                  double mean_direction_rad,
                                  double theta_rad) {
    const double offset_rad = std::remainder(theta_rad - mean_direction_rad, kTwoPi);
    const double half_cosine = std::cos(0.5 * offset_rad);
    if (!(half_cosine > 0.0)) {
      return 0.0;
    }
    return std::exp(log_spreading_normalization(spreading_exponent_value) +
                    2.0 * spreading_exponent_value * std::log(half_cosine));
  }

  // The sea a reference evaluation needs; normalization is A_gamma.
  struct SeaShape {
    double hs_m;
    double tp_s;
    double gamma;
    double spreading_s_max;
    double direction_rad;
    double normalization;
  };

  inline double frequency_spectrum_m2s(const SeaShape& sea, double omega_rad_s) {
    return sea.normalization * jonswap_shape_m2s(sea.hs_m, sea.tp_s, sea.gamma, omega_rad_s);
  }

  // Phi(kx, ky) = S(w) D(theta; w) (dw/dk) / k, deep water w = sqrt(g k).
  inline double wavenumber_density_m4(const SeaShape& sea, double kx_rad_m, double ky_rad_m) {
    const double k_rad_m = std::hypot(kx_rad_m, ky_rad_m);
    if (!(k_rad_m > 0.0)) {
      return 0.0;
    }
    const double omega_rad_s = std::sqrt(curf::kStandardGravity * k_rad_m);
    const double theta_rad = std::atan2(ky_rad_m, kx_rad_m);
    const double s = spreading_exponent(sea.spreading_s_max, sea.tp_s, omega_rad_s);
    const double group_factor = curf::kStandardGravity / (2.0 * omega_rad_s);
    return frequency_spectrum_m2s(sea, omega_rad_s) *
           spreading_per_rad(s, sea.direction_rad, theta_rad) * group_factor / k_rad_m;
  }

  // ---- Quadrature of S and Phi over frequency and wavenumber ----

  // Frequency breakpoints, as multiples of the peak frequency: the sigma switch at the peak,
  // and decades of the omega^-5 tail.
  inline std::vector<double> log_frequency_breakpoints(double lower_log_ratio,
                                                       double upper_log_ratio) {
    std::vector<double> breakpoints{lower_log_ratio};
    for (double ratio : {0.5, 0.8, 1.0, 1.25, 2.0, 4.0, 10.0, 100.0, 1000.0}) {
      const double log_ratio = std::log(ratio);
      if (log_ratio > lower_log_ratio && log_ratio < upper_log_ratio) {
        breakpoints.push_back(log_ratio);
      }
    }
    breakpoints.push_back(upper_log_ratio);
    return breakpoints;
  }

  // Frequencies below 0.1 wp hold exp(-1.25e4) of m0; above 1e4 wp they hold
  // 1 - exp(-1.25e-16) < 2e-16 of m0 (the Pierson-Moskowitz cumulative distribution).
  inline constexpr double kLowestFrequencyRatio = 0.1;
  inline constexpr double kHighestFrequencyRatio = 1.0e4;

  // Integral of spectrum(omega) d omega over omega in (lower, upper) rad/s, with omega = wp e^v.
  // A zero lower or infinite upper limit is replaced by the ratios above.
  template <typename Spectrum>
  QuadratureResult frequency_integral(const Spectrum& spectrum,
                                      double tp_s,
                                      double lower_rad_s,
                                      double upper_rad_s,
                                      double relative_tolerance) {
    const double peak_rad_s = peak_angular_frequency_rad_s(tp_s);
    const double lower_log_ratio =
        lower_rad_s > 0.0 ? std::log(lower_rad_s / peak_rad_s) : std::log(kLowestFrequencyRatio);
    const double upper_log_ratio = std::isfinite(upper_rad_s) ? std::log(upper_rad_s / peak_rad_s)
                                                              : std::log(kHighestFrequencyRatio);
    const auto integrand = [&](double log_ratio) {
      const double omega_rad_s = peak_rad_s * std::exp(log_ratio);
      return spectrum(omega_rad_s) * omega_rad_s;
    };
    return integrate(integrand,
                     log_frequency_breakpoints(lower_log_ratio, upper_log_ratio),
                     relative_tolerance,
                     0.0,
                     4000);
  }

  // Integrals of |k|^power Phi(kx, ky) d^2k over an annulus, in polar coordinates. The radial
  // variable is v = ln(w / wp) with k = w^2 / g, so d^2k = k dk dtheta = 2 k^2 dv dtheta. The
  // angular integral at each k is cached, so the m0 and slope integrals share it.
  template <typename Density>
  class PolarIntegrator {
   public:
    PolarIntegrator(const Density& density, double tp_s, double direction_rad)
        : density_(density), tp_s_(tp_s), direction_rad_(direction_rad) {}

    double angular_integral(double k_rad_m) {
      const auto cached = angular_cache_.find(k_rad_m);
      if (cached != angular_cache_.end()) {
        return cached->second;
      }
      const auto integrand = [&](double theta_rad) {
        return density_(k_rad_m * std::cos(theta_rad), k_rad_m * std::sin(theta_rad));
      };
      // The spreading peaks at direction_rad and has its cusp half a turn away.
      const QuadratureResult result =
          integrate(integrand,
                    {direction_rad_ - kPi, direction_rad_, direction_rad_ + kPi},
                    kAngularRelativeTolerance,
                    1e-300,
                    2000);
      unconverged_angular_integrals_ += result.converged ? 0 : 1;
      angular_cache_.emplace(k_rad_m, result.value);
      return result.value;
    }

    // Integral of |k|^k_power Phi over k_lower <= |k| < k_upper (rad/m). k_lower = 0 starts
    // at kLowestFrequencyRatio; an infinite k_upper ends at kHighestFrequencyRatio.
    QuadratureResult annulus_integral(double k_lower_rad_m,
                                      double k_upper_rad_m,
                                      int k_power,
                                      double relative_tolerance) {
      const double peak_rad_s = peak_angular_frequency_rad_s(tp_s_);
      const double lower_log_ratio =
          k_lower_rad_m > 0.0
              ? std::log(std::sqrt(curf::kStandardGravity * k_lower_rad_m) / peak_rad_s)
              : std::log(kLowestFrequencyRatio);
      const double upper_log_ratio =
          std::isfinite(k_upper_rad_m)
              ? std::log(std::sqrt(curf::kStandardGravity * k_upper_rad_m) / peak_rad_s)
              : std::log(kHighestFrequencyRatio);
      const auto integrand = [&](double log_ratio) {
        const double omega_rad_s = peak_rad_s * std::exp(log_ratio);
        const double k_rad_m = omega_rad_s * omega_rad_s / curf::kStandardGravity;
        return 2.0 * k_rad_m * k_rad_m * std::pow(k_rad_m, k_power) * angular_integral(k_rad_m);
      };
      return integrate(integrand,
                       log_frequency_breakpoints(lower_log_ratio, upper_log_ratio),
                       relative_tolerance,
                       0.0,
                       2000);
    }

    std::int64_t unconverged_angular_integrals() const { return unconverged_angular_integrals_; }

   private:
    static constexpr double kAngularRelativeTolerance = 1e-11;

    Density density_;
    double tp_s_;
    double direction_rad_;
    std::map<double, double> angular_cache_;
    std::int64_t unconverged_angular_integrals_ = 0;
  };

  inline double degrees_to_radians(double degrees) { return degrees * (kPi / 180.0); }

  // ---- Statistics ----

  // Q(a, x) = Gamma(a, x) / Gamma(a), the regularized upper incomplete gamma function: the
  // series for P = 1 - Q below x = a + 1, a modified Lentz continued fraction above
  // (Numerical Recipes, section 6.2). NaN for a <= 0 or x < 0.
  inline double regularized_upper_gamma(double a, double x) {
    if (!(a > 0.0) || !(x >= 0.0)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    if (x == 0.0) {
      return 1.0;
    }
    const double log_prefactor = a * std::log(x) - x - std::lgamma(a);
    if (x < a + 1.0) {
      double term = 1.0 / a;
      double sum = term;
      for (int n = 1; n < 100000 && std::abs(term) > std::abs(sum) * 1e-17; ++n) {
        term *= x / (a + n);
        sum += term;
      }
      return 1.0 - sum * std::exp(log_prefactor);
    }
    constexpr double kTiny = 1e-300;
    double b = x + 1.0 - a;
    double c = 1.0 / kTiny;
    double d = 1.0 / b;
    double fraction = d;
    for (int n = 1; n < 100000; ++n) {
      const double coefficient = -n * (n - a);
      b += 2.0;
      d = coefficient * d + b;
      d = std::abs(d) < kTiny ? kTiny : d;
      c = b + coefficient / c;
      c = std::abs(c) < kTiny ? kTiny : c;
      d = 1.0 / d;
      const double step = d * c;
      fraction *= step;
      if (std::abs(step - 1.0) < 3e-16) {
        break;
      }
    }
    return std::exp(log_prefactor) * fraction;
  }

  // P(X > statistic) for X chi-square distributed with the given degrees of freedom.
  inline double chi_square_upper_tail(double statistic, int degrees_of_freedom) {
    return regularized_upper_gamma(0.5 * degrees_of_freedom, 0.5 * statistic);
  }

}  // namespace ocean_surface_test
