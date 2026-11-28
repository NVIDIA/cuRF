// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief JONSWAP spectrum with quadrature normalization, cos-2s spreading, the deep-water
 * wavenumber density and the band limits.
 *
 * The spectrum is written in x = omega / omega_p, where it no longer depends on hs or tp:
 *   S(omega) = A_gamma (hs^2 / 16) (1 / omega_p) p(x) gamma^r(x),
 *   p(x) = 5 x^-5 exp(-1.25 x^-4),
 * and p is the Pierson-Moskowitz shape, whose integral from 0 to x is exp(-1.25 x^-4).
 */
#include "spectrum/spectrum.hpp"

// lgamma_r is POSIX and is declared by <math.h>, not by <cmath>.
#include <math.h>  // NOLINT(modernize-deprecated-headers)

#include <cmath>
#include <curf/core/constants.hpp>
#include <limits>
#include <numbers>

#include "spectrum/constants.hpp"

namespace curf::ocean_surface {
  namespace {

    // gamma^r - 1 is below 1e-30 farther than this many sigma from the peak, so the peak
    // enhancement is integrated only inside that window.
    constexpr double kPeakWindowSigmas = 12.0;

    // The fraction of m0 below k_min. Well under the 1e-6 bound, which leaves the band
    // wide enough that the 2048-point 20 km coarse tile of a 20 km sea-state-0 scene still
    // reaches k_min within its 0.8 Nyquist limit; it costs only a 20 % longer coarse tile.
    constexpr double kEnergyFractionBelowKMin = 2.0e-9;

    // Adaptive Gauss-Kronrod: absolute tolerance on integrals of order 1 (A_gamma needs
    // 1e-9), the deepest bisection, and a floor in units of the panel value's rounding, so
    // rounding noise in |K15 - G7| never forces further splits.
    constexpr double kQuadratureTolerance = 1.0e-13;
    constexpr int kQuadratureMaxDepth = 30;
    constexpr double kQuadratureRoundingFloor = 50.0 * std::numeric_limits<double>::epsilon();

    // Pierson-Moskowitz shape p(x) = 5 x^-5 exp(-1.25 x^-4); 0 where the exponential
    // underflows, so tiny x never forms inf * 0.
    double pierson_moskowitz_shape(double x) {
      if (!(x > 0.0)) return 0.0;
      const double inverse_x = 1.0 / x;
      const double inverse_x4 = (inverse_x * inverse_x) * (inverse_x * inverse_x);
      const double exponent = 1.25 * inverse_x4;
      if (!(exponent < kExpUnderflowArgument)) return 0.0;
      return 5.0 * inverse_x4 * inverse_x * std::exp(-exponent);
    }

    // Integral of p from 0 to x: exp(-1.25 x^-4); 1 at x = +inf.
    double pierson_moskowitz_cumulative(double x) {
      if (!(x > 0.0)) return 0.0;
      const double inverse_x = 1.0 / x;
      return std::exp(-1.25 * (inverse_x * inverse_x) * (inverse_x * inverse_x));
    }

    // r(x) = exp(-(x - 1)^2 / (2 sigma^2)) with the two-sided JONSWAP width.
    double peak_shape(double x) {
      const double sigma = x <= 1.0 ? kJonswapSigmaBelowPeak : kJonswapSigmaAbovePeak;
      const double offset = x - 1.0;
      return std::exp(-(offset * offset) / (2.0 * sigma * sigma));
    }

    // p(x) (gamma^r - 1): the peak enhancement's addition to the PM shape. expm1 keeps it
    // accurate far from the peak, where gamma^r is close to 1.
    double peak_enhancement_excess(double x, double log_gamma) {
      return pierson_moskowitz_shape(x) * std::expm1(peak_shape(x) * log_gamma);
    }

    // Kronrod 15-point nodes on [-1, 1] (nonnegative half, the center last) and weights;
    // the odd entries are also the 7-point Gauss nodes.
    constexpr double kKronrodNodes[8] = {0.991455371120812639206854697526329,
                                         0.949107912342758524526189684047851,
                                         0.864864423359769072789712788640926,
                                         0.741531185599394439863864773280788,
                                         0.586087235467691130294144845693013,
                                         0.405845151377397166906606412076961,
                                         0.207784955007898467600689403773245,
                                         0.0};
    constexpr double kKronrodWeights[8] = {0.022935322010529224963732008058970,
                                           0.063092092629978553290700663189204,
                                           0.104790010322250183839876322541518,
                                           0.140653259715525918745189590510238,
                                           0.169004726639267902826583426598550,
                                           0.190350578064785409913256402421014,
                                           0.204432940075298892414161999234649,
                                           0.209482141084727828012999174891714};
    constexpr double kGaussWeights[4] = {0.129484966168869693270611432679082,
                                         0.279705391489276667901467771423780,
                                         0.381830050505118944950369775488975,
                                         0.417959183673469387755102040816327};

    // Adaptive G7-K15 of the peak-enhancement excess over [low, high]. Each half gets
    // half the tolerance; the K15 value is returned once it agrees with G7 to the
    // tolerance or to the rounding floor.
    double integrate_excess(double low,
                            double high,
                            double log_gamma,
                            double tolerance,
                            int depth) {
      const double center = 0.5 * (low + high);
      const double half_width = 0.5 * (high - low);
      const double center_value = peak_enhancement_excess(center, log_gamma);
      double kronrod = kKronrodWeights[7] * center_value;
      double gauss = kGaussWeights[3] * center_value;
      for (int node = 0; node < 7; ++node) {
        const double offset = half_width * kKronrodNodes[node];
        const double pair = peak_enhancement_excess(center - offset, log_gamma) +
                            peak_enhancement_excess(center + offset, log_gamma);
        kronrod += kKronrodWeights[node] * pair;
        if (node % 2 == 1) gauss += kGaussWeights[node / 2] * pair;
      }
      kronrod *= half_width;
      gauss *= half_width;

      const double accepted_error =
          std::fmax(tolerance, kQuadratureRoundingFloor * std::abs(kronrod));
      if (std::abs(kronrod - gauss) <= accepted_error || depth >= kQuadratureMaxDepth)
        return kronrod;
      return integrate_excess(low, center, log_gamma, 0.5 * tolerance, depth + 1) +
             integrate_excess(center, high, log_gamma, 0.5 * tolerance, depth + 1);
    }

    // Integral of p(x) gamma^r(x) over [low, high] (high may be +inf): the PM part in
    // closed form plus the peak excess by quadrature, split at the peak where sigma
    // changes. For x from 0 to inf it is 1 / A_gamma.
    double shape_integral(double gamma, double low, double high) {
      if (!(high > low)) return 0.0;
      const double pm_part = pierson_moskowitz_cumulative(high) - pierson_moskowitz_cumulative(low);
      const double log_gamma = std::log(gamma);
      if (log_gamma == 0.0) return pm_part;

      double excess = 0.0;
      const double windows[2][2] = {{1.0 - kPeakWindowSigmas * kJonswapSigmaBelowPeak, 1.0},
                                    {1.0, 1.0 + kPeakWindowSigmas * kJonswapSigmaAbovePeak}};
      for (const auto& window : windows) {
        const double window_low = std::fmax(low, window[0]);
        const double window_high = std::fmin(high, window[1]);
        if (window_high > window_low)
          excess += integrate_excess(window_low, window_high, log_gamma, kQuadratureTolerance, 0);
      }
      return pm_part + excess;
    }

    // ln Gamma(x) by lgamma_r, which, unlike std::lgamma, does not write the global signgam.
    double log_gamma_function(double x) {
      int sign = 0;
      return ::lgamma_r(x, &sign);
    }

    double significant_variance_m2(const SeaParameters& parameters) {
      return parameters.hs_m * parameters.hs_m / 16.0;
    }

    // Fraction of m0 below x = omega / omega_p.
    double energy_fraction_below(double gamma, double x) {
      return jonswap_normalization(gamma) * shape_integral(gamma, 0.0, x);
    }

  }  // namespace

  double jonswap_normalization(double gamma) {
    if (!std::isfinite(gamma) || !(gamma > 0.0)) return std::numeric_limits<double>::quiet_NaN();

    // One value per thread: every evaluation of one sea uses the same gamma.
    thread_local double cached_gamma = std::numeric_limits<double>::quiet_NaN();
    thread_local double cached_normalization = 1.0;
    if (gamma != cached_gamma) {
      cached_normalization =
          1.0 / shape_integral(gamma, 0.0, std::numeric_limits<double>::infinity());
      cached_gamma = gamma;
    }
    return cached_normalization;
  }

  double frequency_spectrum(const SeaParameters& parameters, double omega_rad_s) {
    if (!(omega_rad_s > 0.0)) return 0.0;
    const double peak_rad_s = parameters.peak_angular_frequency_rad_s;
    const double x = omega_rad_s / peak_rad_s;
    const double shape = pierson_moskowitz_shape(x);
    if (shape == 0.0) return 0.0;

    const double enhancement = std::exp(peak_shape(x) * std::log(parameters.gamma));
    return jonswap_normalization(parameters.gamma) * significant_variance_m2(parameters) /
           peak_rad_s * shape * enhancement;
  }

  double frequency_spectrum_integral(const SeaParameters& parameters,
                                     double omega_low_rad_s,
                                     double omega_high_rad_s) {
    const double low_rad_s = std::fmax(omega_low_rad_s, 0.0);
    if (!(omega_high_rad_s > low_rad_s)) return 0.0;
    const double peak_rad_s = parameters.peak_angular_frequency_rad_s;
    return jonswap_normalization(parameters.gamma) * significant_variance_m2(parameters) *
           shape_integral(parameters.gamma, low_rad_s / peak_rad_s, omega_high_rad_s / peak_rad_s);
  }

  double spreading_exponent(const SeaParameters& parameters, double omega_rad_s) {
    if (!(omega_rad_s > 0.0)) return 0.0;
    // Mitsuyasu/Goda: narrowest at the peak, broader on both sides.
    const double x = omega_rad_s / parameters.peak_angular_frequency_rad_s;
    if (x <= 1.0) return parameters.spreading_s_max * std::pow(x, 5.0);
    return parameters.spreading_s_max * std::pow(x, -2.5);
  }

  double spreading(const SeaParameters& parameters, double omega_rad_s, double theta_rad) {
    const double s = spreading_exponent(parameters, omega_rad_s);

    // G(s) = 2^(2s-1) Gamma(s+1)^2 / (pi Gamma(2s+1)) in logs, so large s stays finite.
    const double log_normalization = (2.0 * s - 1.0) * std::numbers::ln2 +
                                     2.0 * log_gamma_function(s + 1.0) -
                                     log_gamma_function(2.0 * s + 1.0) - std::log(curf::kPi);

    // |cos(delta / 2)| is 2 pi periodic in delta; wrapping first keeps the angle small.
    const double delta_rad = std::remainder(theta_rad - parameters.direction_rad, 2.0 * curf::kPi);
    const double half_angle_cosine = std::abs(std::cos(0.5 * delta_rad));
    return std::exp(log_normalization) * std::pow(half_angle_cosine, 2.0 * s);
  }

  double wavenumber_density(const SeaParameters& parameters, double kx_rad_m, double ky_rad_m) {
    const double k_rad_m = std::hypot(kx_rad_m, ky_rad_m);
    if (!(k_rad_m > 0.0)) return 0.0;

    // Deep water: omega = sqrt(g k), d omega / dk = g / (2 omega). The polar Jacobian 1/k
    // makes the integral over the plane equal the integral of S over omega.
    const double omega_rad_s = std::sqrt(curf::kStandardGravity * k_rad_m);
    const double group_factor = curf::kStandardGravity / (2.0 * omega_rad_s);
    const double theta_rad = std::atan2(ky_rad_m, kx_rad_m);
    return frequency_spectrum(parameters, omega_rad_s) *
           spreading(parameters, omega_rad_s, theta_rad) * group_factor / k_rad_m;
  }

  Status band_limits(const SeaParameters& parameters, BandLimits& limits) {
    const double peak_rad_s = parameters.peak_angular_frequency_rad_s;
    if (!std::isfinite(parameters.hs_m) || !(parameters.hs_m > 0.0))
      return failure(StatusCode::invalid_argument, "band limits: hs_m must be finite and > 0");
    if (!std::isfinite(peak_rad_s) || !(peak_rad_s > 0.0))
      return failure(StatusCode::invalid_argument,
                     "band limits: the peak angular frequency must be finite and > 0");
    if (!std::isfinite(parameters.gamma) || !(parameters.gamma > 0.0))
      return failure(StatusCode::invalid_argument, "band limits: gamma must be finite and > 0");
    if (!std::isfinite(parameters.region.spacing_m) || !(parameters.region.spacing_m > 0.0))
      return failure(StatusCode::invalid_argument,
                     "band limits: region spacing_m must be finite and > 0");

    // The energy below k_min equals the integral of S below omega = sqrt(g k_min), so
    // solve on x = omega / omega_p. Bisection keeps the low end, whose fraction is at
    // most the target. The fraction rises monotonically from 0 at x = 0 to about 0.3 at
    // x = 1, and crosses the target near x = 0.5.
    double low_x = 0.0;
    double high_x = 1.0;
    for (int step = 0; step < 200 && high_x - low_x > 1.0e-15; ++step) {
      const double middle_x = 0.5 * (low_x + high_x);
      if (energy_fraction_below(parameters.gamma, middle_x) <= kEnergyFractionBelowKMin)
        low_x = middle_x;
      else
        high_x = middle_x;
    }
    const double omega_min_rad_s = low_x * peak_rad_s;
    const double k_min_rad_m = omega_min_rad_s * omega_min_rad_s / curf::kStandardGravity;
    // The shortest wave spans two raster cells.
    const double k_max_rad_m = curf::kPi / parameters.region.spacing_m;
    if (!(k_max_rad_m > k_min_rad_m))
      return failure(StatusCode::invalid_argument,
                     "band limits: the raster spacing is too coarse for the sea (pi / spacing_m "
                     "<= k_min)");

    limits.k_min_rad_m = k_min_rad_m;
    limits.k_max_rad_m = k_max_rad_m;
    return success();
  }

}  // namespace curf::ocean_surface
