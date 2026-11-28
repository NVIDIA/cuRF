// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The Kudryavtsev et al. (2003, "KHCC") wind and short-wave saturation spectrum
 * B_K(k, phi) (eqs. 12-26) in FP64, with the Marangoni damping of a surface film of modulus |E|
 * on its viscous term. The one spectrum sea clutter's sigma0 tables and the wake's fade
 * horizon evaluate; every KHCC constant of the wind and the spectrum is defined here.
 *
 * k is the wavenumber in rad/m and phi the wave direction from the direction the wind blows
 * toward. B_K depends on direction only through exp(-dphi^2) in beta_nu, so a KhccWaveState
 * holds everything that depends on k alone and saturation() adds the direction.
 */
#pragma once

#include <math.h>

#include <curf/core/constants.hpp>
#include <curf/core/host_device.hpp>
#include <curf/simulation/environment/sea_surface/film_equation_of_state.hpp>
#include <curf/simulation/environment/sea_surface/marangoni_damping.hpp>

namespace curf::sea_surface {

  /// @{
  /** Standard physical values; KHCC does not print them. */
  inline constexpr double kAirWaterDensityRatio = 1.225 / 1025.0;
  inline constexpr double kAirViscosity_m2_s = 1.5e-5;
  /// @}

  /// @{
  /** Wind profile: U10 = (u* / kappa) ln(10 m / z0), z0 = a* u*^2/g + a_nu nu_a/u* (KHCC eq. 21).
   */
  inline constexpr double kVonKarman = 0.4;
  inline constexpr double kCharnock = 0.018;
  inline constexpr double kSmoothFlowRoughness = 0.1;
  inline constexpr double kWindReferenceHeight_m = 10.0;
  /// @}

  // Short-wave spectrum B_K (KHCC eqs. 17-26). The mean growth parameter C_beta bar is a
  // wind-independent constant, set from KHCC Figs. 2-4.
  inline constexpr double kGrowthCoefficient = 1.5;      ///< B_K growth coefficient, eq. (19)
  inline constexpr double kGravityRangeExponent = 5.0;   ///< n_g
  inline constexpr double kSaturationLevel = 2.5e-3;     ///< a
  inline constexpr double kMeanGrowthParameter = 0.024;  ///< C_beta bar
  inline constexpr double kFilterLowEdge = 1.5;          ///< k_l of the filter, eq. (24)
  /** The spectral breaking scale 2 pi / 0.15 m: the gravity/transition split of eqs. (21)-(26). */
  inline constexpr double kSpectralBreakingWavenumber_rad_m = 2.0 * curf::kPi / 0.15;
  /** f of eq. (25) is normalized at k = 2 k_gamma, where its integral has converged to 1e-5. */
  inline constexpr double kTransitionNormalizationX = 2.0;

  // The breaking source of short waves I_sw(k, phi) = N exp(-dphi^2) I_bar(k) (Kudryavtsev et al.
  // 2005 eq. 5; Hansen et al. 2016 eq. 14), I_bar(k) = c_b omega(k)^-1 J(k_m): c_b of Yurovskaya
  // et al. (2013) eq. (A4) and the upper end k_m = min(k / 10, k_wb) of the source integral J,
  // with k_wb the spectral breaking wavenumber (KHCC [21]). J runs from k_wb / 100.
  inline constexpr double kBreakingSourceLevel = 4.5e-3;     ///< c_b
  inline constexpr double kBreakingSourceRatio = 0.1;        ///< k_m / k
  inline constexpr double kBreakingSourceLowerRatio = 0.01;  ///< lower end of J over k_wb

  /// @{
  /**
   * J(K) = int_{k_lo}^{K} omega int (1/2)(B_r / alpha)^(n+1) dphi d ln k' lives on a uniform ln k
   * grid from k_lo = k_wb / 100 to k_wb (two decades), so k / 10 of a node is the node
   * kKhccSourceStepsPerDecade lower. The integrand takes kKhccSourceAngleNodes midpoints in phi.
   */
  inline constexpr int kKhccSourceStepsPerDecade = 400;
  inline constexpr int kKhccSourceNodeCount = 2 * kKhccSourceStepsPerDecade + 1;
  inline constexpr int kKhccSourceAngleNodes = 256;
  /// @}

  /**
   * f(x) = int_0^x phi(1 / x') dx' / int_0^2 phi(1 / x') dx' on kKhccTransitionPanels equal
   * panels: the cumulative integral and its integrand at the panel edges, read with cubic
   * Hermite interpolation (error below 1e-9 of f at this panel count).
   */
  inline constexpr int kKhccTransitionPanels = 16384;

  /** Neutral wind state: friction velocity and roughness length. */
  struct KhccWind {
    double friction_mps = 0.0;  ///< u*
    double roughness_m = 0.0;   ///< z0
  };

  /** z0 = a* u*^2 / g + a_nu nu_a / u* (KHCC eq. 21). */
  CURF_HOST_DEVICE inline double khcc_roughness_length_m(double friction_mps) {
    return kCharnock * friction_mps * friction_mps / curf::kStandardGravity +
           kSmoothFlowRoughness * kAirViscosity_m2_s / friction_mps;
  }

  /**
   * u* of the neutral log profile U10 = (u* / kappa) ln(10 m / z0(u*)). The fixed-point map
   * contracts with factor about 2 / ln(10 m / z0) < 1.
   */
  CURF_HOST_DEVICE inline KhccWind khcc_wind(double wind_speed_mps) {
    double friction = 0.04 * wind_speed_mps;
    for (int iteration = 0; iteration < 500; ++iteration) {
      const double next = kVonKarman * wind_speed_mps /
                          ::log(kWindReferenceHeight_m / khcc_roughness_length_m(friction));
      const bool converged = ::fabs(next - friction) <= 1e-15 * wind_speed_mps;
      friction = next;
      if (converged) break;
    }
    return {friction, khcc_roughness_length_m(friction)};
  }

  /** k_gamma = (g / gamma)^(1/2), gamma = sigma_s / rho. */
  CURF_HOST_DEVICE inline double khcc_capillary_wavenumber_rad_m() {
    return ::sqrt(curf::kStandardGravity / kSurfaceTensionPerDensity_m3_s2);
  }

  /**
   * phi(k_hat) = U(k_hat - k_l) - U(k_hat - k_h), U(x) = (erf(2 x) + 1) / 2, k_h = k_gamma / k_wb
   * (eq. 24).
   */
  CURF_HOST_DEVICE inline double khcc_capillary_filter(double k_hat) {
    const double high_edge = khcc_capillary_wavenumber_rad_m() / kSpectralBreakingWavenumber_rad_m;
    return 0.5 * (::erf(2.0 * (k_hat - kFilterLowEdge)) - ::erf(2.0 * (k_hat - high_edge)));
  }

  /** The integrand of f, phi(1 / x); 0 at x = 0. */
  CURF_HOST_DEVICE inline double khcc_transition_density(double x) {
    return x > 0.0 ? khcc_capillary_filter(1.0 / x) : 0.0;
  }

  /** beta_nu(k, phi) = beta_nu(k, 0) exp(-dphi^2) with dphi wrapped to [-pi, pi] (eq. 20). */
  CURF_HOST_DEVICE inline double khcc_directional_spreading(double phi) {
    const double direction = ::remainder(phi, 2.0 * curf::kPi);
    return ::exp(-direction * direction);
  }

  /**
   * The table behind f: cumulative[p] = int_0^(p h) phi(1 / x) dx and density[p] =
   * phi(1 / (p h)), p = 0 .. kKhccTransitionPanels, h = 2 / kKhccTransitionPanels. Host or
   * device memory, as the caller evaluates the spectrum.
   */
  struct KhccTransitionTable {
    const double* cumulative = nullptr;
    const double* density = nullptr;
  };

  /// @{
  /** 8-point Gauss-Legendre nodes on [-1, 1] and weights, for the host build of the table. */
  inline constexpr double kKhccGaussNodes[8] = {-0.960289856497536232,
                                                -0.796666477413626740,
                                                -0.525532409916328986,
                                                -0.183434642495649805,
                                                0.183434642495649805,
                                                0.525532409916328986,
                                                0.796666477413626740,
                                                0.960289856497536232};
  inline constexpr double kKhccGaussWeights[8] = {0.101228536290376259,
                                                  0.222381034453374471,
                                                  0.313706645877887287,
                                                  0.362683783378361983,
                                                  0.362683783378361983,
                                                  0.313706645877887287,
                                                  0.222381034453374471,
                                                  0.101228536290376259};
  /// @}

  /**
   * Host: fills cumulative and density, [kKhccTransitionPanels + 1] each, with one 8-point
   * Gauss-Legendre panel per table panel, summed in panel order (as the sea-clutter build does
   * on the device).
   */
  inline void build_khcc_transition_table(double* cumulative, double* density) {
    const double width = kTransitionNormalizationX / kKhccTransitionPanels;
    for (int panel = 0; panel <= kKhccTransitionPanels; ++panel) {
      density[panel] = khcc_transition_density(panel * width);
      if (panel == kKhccTransitionPanels) continue;
      const double low = panel * width;
      const double high = (panel + 1) * width;
      const double center = 0.5 * (low + high);
      const double half_width = 0.5 * (high - low);
      double sum = 0.0;
      for (int node = 0; node < 8; ++node) {
        sum += kKhccGaussWeights[node] *
               khcc_transition_density(center + half_width * kKhccGaussNodes[node]);
      }
      cumulative[panel + 1] = half_width * sum;
    }
    cumulative[0] = 0.0;
    for (int panel = 1; panel <= kKhccTransitionPanels; ++panel) {
      cumulative[panel] += cumulative[panel - 1];
    }
  }

  /**
   * N = 2 pi / int_{-pi}^{pi} exp(-phi^2) dphi = 2 sqrt(pi) / erf(pi): the breaking source
   * N exp(-dphi^2) I_bar has the angular mean I_bar.
   */
  CURF_HOST_DEVICE inline double khcc_source_normalization() {
    return 2.0 * ::sqrt(curf::kPi) / ::erf(curf::kPi);
  }

  /** ln k_lo, the first node of the source grid, k_lo = k_wb / 100. */
  CURF_HOST_DEVICE inline double khcc_source_grid_log_start() {
    return ::log(kBreakingSourceLowerRatio * kSpectralBreakingWavenumber_rad_m);
  }

  /** Spacing of the source grid in ln k. */
  CURF_HOST_DEVICE inline double khcc_source_grid_log_step() {
    return ::log(10.0) / kKhccSourceStepsPerDecade;
  }

  /** Wavenumber of source-grid node `node`. */
  CURF_HOST_DEVICE inline double khcc_source_node_wavenumber_rad_m(int node) {
    return ::exp(khcc_source_grid_log_start() + node * khcc_source_grid_log_step());
  }

  /**
   * x >= 0 with x^(n+1) = beta x + s, s >= 0: B / alpha at the balance of eq. (13), with beta the
   * effective growth rate and s the sources over alpha. Without sources the root is beta^(1/n)
   * (beta > 0) or 0 (eq. 17). With s > 0 the non-negative root is unique and positive for either
   * sign of beta. It is solved in y = ln x on F(y) = (n + 1) y - ln(beta e^y + s), increasing in
   * y; where beta e^y + s <= 0 (beta < 0, above the root) F counts as positive. A Newton step is
   * taken only inside the bracket and only while it at least halves the previous step, else the
   * bracket is bisected. The iteration starts at the lower bracket end, where
   * F' = (n + 1) - beta x / (beta x + s) lies between n and n + 1 (beta >= 0) or stays near
   * n + 1 (beta < 0; F' grows without bound toward the upper end). It stops when the bracket
   * holds no double between its ends, or when F is within rounding of 0.
   */
  CURF_HOST_DEVICE inline double khcc_balance_root(double growth, double source, double exponent) {
    if (!(source > 0.0)) return growth > 0.0 ? ::pow(growth, 1.0 / exponent) : 0.0;
    double low = 0.0;
    double high = 0.0;
    if (growth >= 0.0) {
      low = ::log(source) / (exponent + 1.0);
      if (growth > 0.0) low = ::fmax(low, ::log(growth) / exponent);
      high = ::log(
          ::fmax(::pow(2.0 * growth, 1.0 / exponent), ::pow(2.0 * source, 1.0 / (exponent + 1.0))));
    } else {
      low = ::log(::fmin(::pow(0.5 * source, 1.0 / (exponent + 1.0)), 0.5 * source / -growth));
      high = ::fmin(::log(source) / (exponent + 1.0), ::log(source / -growth));
    }
    double y = low;
    double previous_step = high - low;
    for (int iteration = 0; iteration < 200; ++iteration) {
      const double scaled = growth * ::exp(y);
      const double argument = scaled + source;
      const bool defined = argument > 0.0;
      const double residual = defined ? (exponent + 1.0) * y - ::log(argument) : 1.0;
      if (residual == 0.0) break;
      if (residual < 0.0) {
        low = y;
      } else {
        high = y;
      }
      const double middle = 0.5 * (low + high);
      if (!(middle > low && middle < high)) break;
      double next = middle;
      if (defined) {
        const double slope = (exponent + 1.0) - scaled / argument;
        const double newton = y - residual / slope;
        const double step = ::fabs(newton - y);
        const double tolerance = 4e-16 * ((exponent + 1.0) * ::fabs(y) + ::fabs(::log(argument)));
        if (::fabs(residual) <= tolerance) break;
        if (newton > low && newton < high && step <= 0.5 * previous_step) next = newton;
      }
      previous_step = ::fabs(next - y);
      y = next;
    }
    return ::exp(y);
  }

  /**
   * J at the nodes of the source grid, [kKhccSourceNodeCount] in host or device memory; null for
   * a spectrum without the breaking source.
   */
  struct KhccBreakingSourceTable {
    const double* integral = nullptr;
  };

  /** The parts of B_K at one wavenumber that do not depend on direction. */
  struct KhccWaveState {
    double alpha = 0.0;             ///< alpha(k), eq. (26)
    double inverse_exponent = 0.0;  ///< 1 / n(k), eq. (22)
    double growth = 0.0;            ///< beta_nu(k) along the wind, eq. (20)
    double breaking_source = 0.0;   ///< N I_bar(k): I_sw along the wind
    /**
     * The parasitic-capillary source (eqs. 14, 16): phi(k / k_gamma) and the generating wave
     * k_g = k_gamma^2 / k.
     */
    double source_filter = 0.0;
    /// @{
    /** alpha, 1 / n, beta_nu and N I_bar at k_g; set only when source_filter > 0, else 0. */
    double generating_alpha = 0.0;
    double generating_inverse_exponent = 0.0;
    double generating_growth = 0.0;
    double generating_breaking_source = 0.0;
    /// @}
  };

  /**
   * B_K for one wind and film: the root of the KHCC energy balance (eq. 13) with the
   * parasitic-capillary source (eqs. 14-16) and the breaking source of short waves (K05 eq. 5).
   * elasticity_n_m = 0 is the clean spectrum; |E| > 0 multiplies the viscous dissipation
   * 4 nu k^2 / omega by marangoni_damping_ratio(k, |E|). The breaking source is the wind's J
   * (build_khcc_breaking_source_table); without a table it is 0.
   */
  struct KhccSpectrum {
    KhccWind wind;
    KhccTransitionTable transition;
    double elasticity_n_m = 0.0;  ///< Film dilational modulus |E|.
    KhccBreakingSourceTable breaking_source_table{};

    /** f(k / k_gamma) of eqs. (23), (25), clamped to [0, 1]. */
    CURF_HOST_DEVICE double transition_function(double x) const {
      if (!(x > 0.0)) return 0.0;
      if (x >= kTransitionNormalizationX) return 1.0;
      const double width = kTransitionNormalizationX / kKhccTransitionPanels;
      int panel = static_cast<int>(x / width);
      panel = panel < kKhccTransitionPanels - 1 ? panel : kKhccTransitionPanels - 1;
      const double u = x / width - panel;
      const double u2 = u * u;
      const double u3 = u2 * u;
      const double* cumulative = transition.cumulative;
      const double* density = transition.density;
      const double integral = (2.0 * u3 - 3.0 * u2 + 1.0) * cumulative[panel] +
                              (u3 - 2.0 * u2 + u) * width * density[panel] +
                              (-2.0 * u3 + 3.0 * u2) * cumulative[panel + 1] +
                              (u3 - u2) * width * density[panel + 1];
      const double value = integral / cumulative[kKhccTransitionPanels];
      return ::fmin(::fmax(value, 0.0), 1.0);
    }

    /** 1/n = 1/n_g + (1 - 1/n_g) f(k / k_gamma) (eq. 22). */
    CURF_HOST_DEVICE double inverse_exponent(double k) const {
      const double gravity_inverse = 1.0 / kGravityRangeExponent;
      return gravity_inverse +
             (1.0 - gravity_inverse) * transition_function(k / khcc_capillary_wavenumber_rad_m());
    }

    /** ln alpha = ln a - (1/n) ln C_beta bar (eq. 26). */
    CURF_HOST_DEVICE static double alpha(double inverse_exponent) {
      return ::exp(::log(kSaturationLevel) - inverse_exponent * ::log(kMeanGrowthParameter));
    }

    /** C_beta = 1.5 (rho_a / rho_w) (kappa^-1 ln(pi / (k z0)) - c / u*) (eq. 19). */
    CURF_HOST_DEVICE double growth_parameter(double k) const {
      const double phase_speed_mps = capillary_gravity_frequency_rad_s(k) / k;
      return kGrowthCoefficient * kAirWaterDensityRatio *
             (::log(curf::kPi / (k * wind.roughness_m)) / kVonKarman -
              phase_speed_mps / wind.friction_mps);
    }

    /**
     * beta_nu along the wind: C_beta u*^2 / c^2 - 4 nu k^2 D(k; E) / omega (eq. 20); the clean
     * expression at E = 0. elasticity_n_m is the film's |E| >= 0; callers clamp it.
     */
    CURF_HOST_DEVICE double growth(double k) const {
      const double omega = capillary_gravity_frequency_rad_s(k);
      const double speed_ratio = wind.friction_mps * k / omega;
      if (elasticity_n_m == 0.0) {
        return growth_parameter(k) * speed_ratio * speed_ratio -
               4.0 * kSeaWaterViscosity_m2_s * k * k / omega;
      }
      return growth_parameter(k) * speed_ratio * speed_ratio -
             4.0 * kSeaWaterViscosity_m2_s * k * k / omega *
                 marangoni_damping_ratio(k, elasticity_n_m);
    }

    /** J(K), Catmull-Rom between the source grid's nodes: 0 below k_lo, constant above k_wb. */
    CURF_HOST_DEVICE double source_integral(double k) const {
      const double* integral = breaking_source_table.integral;
      if (integral == nullptr || !(k > 0.0)) return 0.0;
      const double u = (::log(k) - khcc_source_grid_log_start()) / khcc_source_grid_log_step();
      if (!(u > 0.0)) return 0.0;
      const int last = kKhccSourceNodeCount - 1;
      if (u >= last) return integral[last];
      const int node = static_cast<int>(u);
      const double t = u - node;
      const double p0 = integral[node > 0 ? node - 1 : 0];
      const double p1 = integral[node];
      const double p2 = integral[node + 1];
      const double p3 = integral[node + 2 < last ? node + 2 : last];
      return p1 + 0.5 * t *
                      (p2 - p0 +
                       t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)));
    }

    /**
     * N I_bar(k) = N c_b omega(k)^-1 J(min(k / 10, k_wb)): I_sw along the wind; 0 for
     * k <= 10 k_lo.
     */
    CURF_HOST_DEVICE double breaking_source(double k) const {
      const double limit = ::fmin(kBreakingSourceRatio * k, kSpectralBreakingWavenumber_rad_m);
      const double integral = source_integral(limit);
      if (!(integral > 0.0)) return 0.0;
      return khcc_source_normalization() * kBreakingSourceLevel /
             capillary_gravity_frequency_rad_s(k) * integral;
    }

    /** The direction-free state at wavenumber k, for saturation(state, phi). */
    CURF_HOST_DEVICE KhccWaveState wave(double k) const {
      KhccWaveState state;
      state.inverse_exponent = inverse_exponent(k);
      state.alpha = alpha(state.inverse_exponent);
      state.growth = growth(k);
      state.breaking_source = breaking_source(k);
      const double k_gamma = khcc_capillary_wavenumber_rad_m();
      state.source_filter = khcc_capillary_filter(k / k_gamma);
      if (state.source_filter > 0.0) {
        const double generating_k = k_gamma * k_gamma / k;
        state.generating_inverse_exponent = inverse_exponent(generating_k);
        state.generating_alpha = alpha(state.generating_inverse_exponent);
        state.generating_growth = growth(generating_k);
        state.generating_breaking_source = breaking_source(generating_k);
      }
      return state;
    }

    /**
     * B_K: the root of eq. (13), beta_nu B - B (B / alpha)^n + I_pc + I_sw = 0. The parasitic
     * source I_pc = beta_nu+(k_g) B_r(k_g) phi(k / k_gamma) takes the generating wave's B_r, its
     * root with the breaking source alone.
     */
    CURF_HOST_DEVICE static double saturation(const KhccWaveState& state, double phi) {
      const double spreading = khcc_directional_spreading(phi);
      double source = state.breaking_source * spreading;
      if (state.source_filter > 0.0) {
        const double generating_beta = state.generating_growth * spreading;
        if (generating_beta > 0.0) {
          const double generating_saturation =
              state.generating_alpha * khcc_balance_root(generating_beta,
                                                         state.generating_breaking_source *
                                                             spreading / state.generating_alpha,
                                                         1.0 / state.generating_inverse_exponent);
          source += generating_beta * generating_saturation * state.source_filter;
        }
      }
      return state.alpha * khcc_balance_root(state.growth * spreading,
                                             source / state.alpha,
                                             1.0 / state.inverse_exponent);
    }

    /** B_K(k, phi): saturation(wave(k), phi). */
    CURF_HOST_DEVICE double saturation(double k, double phi) const {
      return saturation(wave(k), phi);
    }

    /**
     * omega int (1/2)(B_r / alpha)^(n+1) dphi, the integrand of J at k (KHCC eq. 57's breaking
     * crest length weighted by omega), with B_r the root with the breaking source alone, whose
     * level along the wind is source (N I_bar(k)); kKhccSourceAngleNodes midpoints in phi.
     */
    CURF_HOST_DEVICE double breaking_crest_density(double k, double source) const {
      const double inverse = inverse_exponent(k);
      const double level = alpha(inverse);
      const double along_wind = growth(k);
      const double angle_step = 2.0 * curf::kPi / kKhccSourceAngleNodes;
      double sum = 0.0;
      for (int angle = 0; angle < kKhccSourceAngleNodes; ++angle) {
        const double spreading =
            khcc_directional_spreading(-curf::kPi + (angle + 0.5) * angle_step);
        const double ratio =
            khcc_balance_root(along_wind * spreading, source * spreading / level, 1.0 / inverse);
        sum += 0.5 * ::pow(ratio, 1.0 / inverse + 1.0);
      }
      return capillary_gravity_frequency_rad_s(k) * sum * angle_step;
    }
  };

  /**
   * The integrand of J at source-grid node `node` for a spectrum without the breaking source
   * (clean, its wind and transition table) and the integrals below it: below 10 k_lo the node
   * has no source; above, I_bar = c_b omega^-1 J(k / 10) takes J at the node
   * kKhccSourceStepsPerDecade lower, already integrated.
   */
  CURF_HOST_DEVICE inline double khcc_source_integrand(const KhccSpectrum& spectrum,
                                                       int node,
                                                       const double* integrals) {
    const double k = khcc_source_node_wavenumber_rad_m(node);
    const int lower = node - kKhccSourceStepsPerDecade;
    const double source = lower > 0 ? khcc_source_normalization() * kBreakingSourceLevel /
                                          capillary_gravity_frequency_rad_s(k) * integrals[lower]
                                    : 0.0;
    return spectrum.breaking_crest_density(k, source);
  }

  /**
   * Host: J of one wind at the source grid's [kKhccSourceNodeCount] nodes, the cumulative
   * trapezoid in ln k of khcc_source_integrand, marched up in two passes (nodes up to 10 k_lo,
   * then the rest, whose source reads the first pass) as the sea-clutter build does on the
   * device.
   */
  inline void build_khcc_breaking_source_table(const KhccWind& wind,
                                               KhccTransitionTable transition,
                                               double* integrals) {
    const KhccSpectrum spectrum{wind, transition, 0.0, {}};
    double integrands[kKhccSourceNodeCount];
    const double half_step = 0.5 * khcc_source_grid_log_step();
    const int first_sourced = kKhccSourceStepsPerDecade + 1;
    const int passes[3] = {0, first_sourced, kKhccSourceNodeCount};
    for (int pass = 0; pass < 2; ++pass) {
      for (int node = passes[pass]; node < passes[pass + 1]; ++node)
        integrands[node] = khcc_source_integrand(spectrum, node, integrals);
      for (int node = passes[pass]; node < passes[pass + 1]; ++node)
        integrals[node] =
            node == 0 ? 0.0
                      : integrals[node - 1] + half_step * (integrands[node - 1] + integrands[node]);
    }
  }

}  // namespace curf::sea_surface
