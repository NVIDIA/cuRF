// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// FP64 host references of the sea-clutter mechanism checks
// (docs/explanation/simulation/physics/sea-clutter.md). Built on the sigma0 reference
// (sigma0_reference.hpp); production code never includes this header.
//   - published: CDOP (Mouche et al. 2012, IEEE TGRS 50(7) 2901, Fig. 1(a, c)) digitized;
//   - the mechanism's rules in closed form: the breaker pool (binomial tail), the speckle
//     coherence time, the breaker velocity (Y19 eq. 5 with 1/4), the forward-face breaking
//     weight;
//   - the nested mean: resolved Gaussian tilt outside, the patch table (intermediate band)
//     inside, against the calibrated mean T;
//   - the Doppler models: the semi-analytic footprint and cell spectra and the decided model
//     (resolved band explicit, unresolved band as AR(1) speckle), as autocorrelations, and the
//     Blackman-Tukey estimator applied identically to the model and to the measurement.
// Angles: phi_h is the horizontal direction from the radar to the cell, from the direction the
// wind blows toward (0 downwind, pi upwind). Velocities are line of sight, positive toward the
// radar.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <curf/core/constants.hpp>
#include <limits>
#include <numbers>
#include <vector>

#include "sigma0_reference.hpp"

namespace sea_clutter_test::mechanism_reference {

  namespace ref = sea_clutter_test::reference;
  using curf::kStandardGravity;
  using ref::kPi;
  using ref::kTwoPi;
  using ref::square;

  // ---- Model constants ----
  inline constexpr double kJacobianFloor = 0.05;
  inline constexpr double kBreakerSlot_s = 1.0;  // T_b
  inline constexpr double kPoolOverflow = 1e-9;  // binomial tail
  inline constexpr double kJoinK = 2.0 * std::numbers::pi;
  inline constexpr double kCarrierMatch = 0.01;  // radar carrier within 1%
  // The sigma0 tables' lookup budget (0.015 dB) and coefficient budget (1% per coefficient, 2%
  // for their combination), as in sigma0_tables_test.cu.
  inline const double kTableRelative = std::pow(10.0, 0.0015) - 1.0;
  inline constexpr double kCoefficientRelative = 0.02;

  // Sea-state presets of the plug-in (ocean_surface/spectrum/sea_inputs.cpp): U10, H_s, T_p,
  // JONSWAP gamma 3.3, s_max 10.
  inline const ref::SeaState kSeaState3{0.85, 5.0, 3.3, 10.0};  // U10 6.5 m/s
  inline const ref::SeaState kSeaState4{1.75, 6.5, 3.3, 10.0};  // U10 9.0 m/s

  // ---- CDOP, Mouche et al. (2012), Fig. 1(a) and (c): VV, U10 = 7 m/s, ASAR 5.331 GHz ----
  // Digitized from the paper's black/colored model curves (not the data points) on a 600-dpi
  // render of p. 2903 (Archimer 00088/19896): axes 21.48 px/Hz and 24.53 px/deg, the curve
  // center read per column. Downwind is plotted as an absolute value; the sign is restored
  // (negative: away from the radar). The appendix omits the gamma and lambda coefficients of
  // the network, so the curves are the only usable form of CDOP.
  struct CdopValue {
    double incidence_deg;
    double upwind_hz;    // phi_h = pi
    double downwind_hz;  // phi_h = 0
  };
  inline constexpr double kAsarFrequencyHz = 5.331e9;
  inline constexpr std::array<CdopValue, 5> kCdopVv7{{{20.0, 26.49, -20.16},
                                                      {25.0, 25.65, -19.04},
                                                      {30.0, 24.44, -17.20},
                                                      {35.0, 22.81, -14.57},
                                                      {40.0, 20.86, -11.87}}};
  inline constexpr double kCdopCrosswind40Hz = 1.5;  // Fig. 1(c) at 90 deg (curve inside the bars)
  inline constexpr double kCdopReadingHz = 0.3;      // colored curves: width and calibration
  inline constexpr double kCdopCrosswindReadingHz = 1.0;
  // Mouche et al. (2012) section II-B, p. 2904: mean difference of CDOP against 576830 ASCAT
  // collocations, VV (HH: 1.8 Hz).
  inline constexpr double kCdopMeanDifferenceHz = 1.58;
  inline double asar_hz_to_los(double hz) {
    return hz * curf::kSpeedOfLight / kAsarFrequencyHz / 2.0;
  }

  // ---- The breaker pool: the smallest c with P(Bin(n, q) > c) <= p ----
  inline std::int64_t binomial_capacity(std::int64_t n, double q, double p = kPoolOverflow) {
    if (n <= 0 || !(q > 0.0)) return 0;
    if (q >= 1.0) return n;
    const double log_q = std::log(q);
    const double log_r = std::log1p(-q);
    const auto log_pmf = [&](std::int64_t k) {
      return std::lgamma(n + 1.0) - std::lgamma(k + 1.0) - std::lgamma(n - k + 1.0) + k * log_q +
             (n - k) * log_r;
    };
    const std::int64_t mode = static_cast<std::int64_t>(std::floor((n + 1) * q));
    std::int64_t top = mode;
    while (top < n && log_pmf(top) > std::log(p) - 60.0) ++top;
    double tail = 0.0;  // P(K > c), accumulated from the top
    for (std::int64_t c = top; c >= 0; --c) {
      if (c < top) tail += std::exp(log_pmf(c + 1));
      if (tail > p) return c + 1;
    }
    return 0;
  }

  // ---- Velocity and first moments of the bands ----

  struct VelocityMoments {  // orbital velocity variances, m^2/s^2
    double along = 0.0;     // horizontal, along the wind
    double across = 0.0;    // horizontal, across the wind
    double vertical = 0.0;
  };

  inline VelocityMoments sea_velocity(const ref::SeaSpectrum& sea, double k_lo, double k_hi) {
    const ref::SeaMoments m = sea.moments(k_lo, k_hi);
    return {m[2], m[3], m[4]};
  }

  // B_K over [k_lo, k_hi): int int omega^2 k^-2 B (cos^2, sin^2, 1) dphi d ln k.
  inline VelocityMoments short_wave_velocity(const ref::ShortWaveSpectrum& spectrum,
                                             double k_lo,
                                             double k_hi) {
    VelocityMoments v;
    if (!(k_hi > k_lo)) return v;
    const std::vector<double> angles = ref::angle_nodes(ref::kAngleNodes);
    const double weight = kTwoPi / ref::kAngleNodes;
    const auto part = [&](double u, int which) {
      const double k = std::exp(u);
      const double scale = square(ref::angular_frequency(k)) / (k * k);
      double sum = 0.0;
      for (const double phi : angles) {
        const double b = spectrum.saturation(k, phi);
        sum += which == 0 ? b * square(std::cos(phi)) : which == 1 ? b * square(std::sin(phi)) : b;
      }
      return sum * weight * scale;
    };
    const std::vector<double> splits = ref::log_splits(spectrum);
    for (int which = 0; which < 3; ++which) {
      const double value = ref::integrate_split([&](double u) { return part(u, which); },
                                                std::log(k_lo),
                                                std::log(k_hi),
                                                splits,
                                                ref::kLogPanelWidth);
      (which == 0 ? v.along : which == 1 ? v.across : v.vertical) = value;
    }
    return v;
  }

  inline VelocityMoments operator+(const VelocityMoments& a, const VelocityMoments& b) {
    return {a.along + b.along, a.across + b.across, a.vertical + b.vertical};
  }

  // Line-of-sight variance: v = -sin(theta) u.h + cos(theta) w; u.h and w are uncorrelated
  // (quadrature) and the spreading is symmetric about the wind.
  inline double los_variance(const VelocityMoments& v, double theta, double phi_h) {
    return square(std::sin(theta)) *
               (v.along * square(std::cos(phi_h)) + v.across * square(std::sin(phi_h))) +
           square(std::cos(theta)) * v.vertical;
  }

  // The slope-vertical-velocity covariance along the wind of the sea over a band:
  // I1 = int omega k <cos phi> Phi d^2k, <cos phi> = s/(s+1) for cos-2s spreading. With
  // extra_k = 1: I2 = int omega k^2 <cos phi> Phi d^2k (k = omega^2 / g), the
  // divergence-slope covariance.
  inline double sea_first_moment(const ref::SeaSpectrum& sea,
                                 double k_lo,
                                 double k_hi,
                                 int extra_k = 0) {
    if (!(k_hi > k_lo)) return 0.0;
    const double wp = sea.peak_rad_s();
    const double low = std::log(std::sqrt(curf::kStandardGravity * std::max(k_lo, 0.0)) / wp);
    const double high = std::log(std::sqrt(curf::kStandardGravity * k_hi) / wp);
    const double start = std::isfinite(low) ? low : std::log(0.05);
    const std::vector<double> splits = {std::log(1.0 - 12.0 * 0.07),
                                        0.0,
                                        std::log(1.0 + 12.0 * 0.09)};
    return ref::integrate_split(
        [&](double u) {
          const double omega = wp * std::exp(u);
          const double s = sea.spreading_exponent(omega);
          const double k = omega * omega / curf::kStandardGravity;
          return sea.frequency_spectrum(omega) * omega * omega * k * (extra_k == 1 ? k : 1.0) * s /
                 (s + 1.0);
        },
        start,
        high,
        splits,
        0.01);
  }

  // The same for B_K over [k_lo, k_hi): int int omega k^-1 B cos(phi) dphi d ln k.
  inline double short_wave_first_moment(const ref::ShortWaveSpectrum& spectrum,
                                        double k_lo,
                                        double k_hi) {
    if (!(k_hi > k_lo)) return 0.0;
    const std::vector<double> angles = ref::angle_nodes(ref::kAngleNodes);
    const double weight = kTwoPi / ref::kAngleNodes;
    return ref::integrate_split(
        [&](double u) {
          const double k = std::exp(u);
          double sum = 0.0;
          for (const double phi : angles) sum += spectrum.saturation(k, phi) * std::cos(phi);
          return sum * weight * ref::angular_frequency(k) / k;
        },
        std::log(k_lo),
        std::log(k_hi),
        ref::log_splits(spectrum),
        ref::kLogPanelWidth);
  }

  // ---- Speckle coherence time ----
  // Unresolved LOS velocity variance: the sea over [k_cut, join) plus B_K over [join, k_r/4).
  inline double unresolved_los_variance(const ref::SeaSpectrum* sea,
                                        const ref::ShortWaveSpectrum& spectrum,
                                        double k_cut,
                                        double k_radar,
                                        double theta,
                                        double phi_h) {
    VelocityMoments v = short_wave_velocity(spectrum, kJoinK, ref::kTiltDividing * k_radar);
    if (sea != nullptr) v = v + sea_velocity(*sea, k_cut, kJoinK);
    return los_variance(v, theta, phi_h);
  }
  // tau_c = lambda / (2 sqrt(2) pi sigma_v): the 1/e time of a Gaussian cell spectrum.
  inline double coherence_time(double wavelength, double los_variance_value) {
    return wavelength / (2.0 * std::sqrt(2.0) * kPi * std::sqrt(los_variance_value));
  }

  // ---- Bragg phase speed and the breaker velocity ----
  inline double bragg_phase_speed(double k) { return ref::phase_speed(k); }

  // u_b = (1/4) int int beta+ B_K c(k) cos(phi) / int int beta+ B_K over k_wb/100 <= k <= k_wb,
  // c = (g/k)^(1/2): the mean of the breaker distribution (Y19 eq. 5 with Y19's 1/4),
  // along the wind (the sin part vanishes by symmetry). m/s, horizontal.
  inline double breaker_speed(const ref::ShortWaveSpectrum& spectrum, double k_radar) {
    const double k_upper = ref::breaking_limit(k_radar);
    const std::vector<double> angles = ref::angle_nodes(ref::kAngleNodes);
    const auto part = [&](double u, bool first) {
      const double k = std::exp(u);
      double sum = 0.0;
      for (const double phi : angles) {
        const double w =
            std::max(spectrum.effective_growth(k, phi), 0.0) * spectrum.saturation(k, phi);
        sum += first ? w * std::sqrt(curf::kStandardGravity / k) * std::cos(phi) : w;
      }
      return sum;
    };
    const double low = std::log(ref::kBreakingLowerRatio * k_upper);
    const double high = std::log(k_upper);
    const std::vector<double> splits = ref::log_splits(spectrum);
    const double numerator = ref::integrate_split([&](double u) { return part(u, true); },
                                                  low,
                                                  high,
                                                  splits,
                                                  ref::kLogPanelWidth);
    const double denominator = ref::integrate_split([&](double u) { return part(u, false); },
                                                    low,
                                                    high,
                                                    splits,
                                                    ref::kLogPanelWidth);
    return denominator > 0.0 ? 0.25 * numerator / denominator : 0.0;
  }

  // ---- Facet geometry: local incidence, Bragg azimuth shift, rotation ----
  struct Facet {
    bool visible = false;  // cos theta_l > 0
    double theta_l = 0.0;
    double delta = 0.0;     // phi_l = phi_h + delta
    double rotation = 0.0;  // sin^2 psi
  };
  // zx, zy: look-frame slopes (x along the horizontal look, radar to cell; y 90 deg CCW).
  inline Facet facet(double theta, double zx, double zy) {
    Facet f;
    const double c0 = std::cos(theta), s0 = std::sin(theta);
    const double n2 = 1.0 + zx * zx + zy * zy;
    const double projection = c0 + zx * s0;  // N cos theta_l
    if (!(projection > 0.0)) return f;
    f.visible = true;
    const double cos_l = projection / std::sqrt(n2);
    f.theta_l = std::acos(std::min(1.0, cos_l));
    const double plane = s0 - c0 * zx;
    f.rotation = zy == 0.0 ? 0.0 : zy * zy / (plane * plane + zy * zy);
    f.delta = std::atan2(-projection * zy / n2, s0 - projection * zx / n2);
    return f;
  }

  // ---- The patch-table values on a (theta_l, phi_l) grid, bicubic-free bilinear in phi and
  // cubic (Catmull-Rom) in theta ----
  struct PatchValues {  // the shares of the patch table (intermediate band), physics
    double bragg[2][2] = {{0, 0}, {0, 0}};  // [pol hh, vv][toward, away]
    double specular = 0.0;
    double breaking = 0.0;  // sigma_wb q
  };

  inline PatchValues patch_values(const ref::Sigma0Model& model, double theta, double phi) {
    PatchValues v;
    const double q = model.breaking().fraction;
    if (!(theta > 0.0) || theta >= 0.5 * kPi) return v;
    const ref::BraggFacet b = model.bragg_average(theta, phi);
    for (int p = 0; p < 2; ++p)
      for (int d = 0; d < 2; ++d) v.bragg[p][d] = b.values[p][d] * (1.0 - q);
    v.specular = model.specular(theta, phi) * (1.0 - q);
    v.breaking = model.breaker(theta, phi) * q;
    return v;
  }

  class PatchTable {
   public:
    PatchTable(const ref::Sigma0Model& model,
               double theta_lo,
               double theta_hi,
               double theta_step,
               double phi_lo,
               double phi_hi,
               double phi_step)
        : theta0_(theta_lo), dtheta_(theta_step), phi0_(phi_lo), dphi_(phi_step) {
      nt_ = static_cast<int>(std::ceil((theta_hi - theta_lo) / theta_step)) + 1;
      np_ = std::max(1, static_cast<int>(std::ceil((phi_hi - phi_lo) / phi_step)) + 1);
      nodes_.resize(static_cast<std::size_t>(nt_) * np_);
      for (int j = 0; j < np_; ++j)
        for (int i = 0; i < nt_; ++i)
          nodes_[static_cast<std::size_t>(j) * nt_ + i] =
              patch_values(model, theta0_ + i * dtheta_, phi0_ + j * dphi_);
    }
    PatchValues at(double theta, double phi) const {
      const double x = std::clamp((theta - theta0_) / dtheta_, 0.0, nt_ - 1.0);
      const double y = np_ > 1 ? std::clamp((phi - phi0_) / dphi_, 0.0, np_ - 1.0) : 0.0;
      const int j0 = std::min(static_cast<int>(y), np_ - 1);
      const int j1 = std::min(j0 + 1, np_ - 1);
      const double ty = y - j0;
      PatchValues a = along(j0, x), b = along(j1, x), out;
      for (int p = 0; p < 2; ++p)
        for (int d = 0; d < 2; ++d) out.bragg[p][d] = (1 - ty) * a.bragg[p][d] + ty * b.bragg[p][d];
      out.specular = (1 - ty) * a.specular + ty * b.specular;
      out.breaking = (1 - ty) * a.breaking + ty * b.breaking;
      return out;
    }

   private:
    PatchValues along(int j, double x) const {
      const int i1 = std::min(static_cast<int>(x), nt_ - 1);
      const double t = x - i1;
      const auto node = [&](int i) -> const PatchValues& {
        return nodes_[static_cast<std::size_t>(j) * nt_ + std::clamp(i, 0, nt_ - 1)];
      };
      // Catmull-Rom weights; values are clamped at 0 (cross sections are nonnegative).
      const double w0 = ((-t + 2) * t - 1) * t / 2, w1 = ((3 * t - 5) * t * t + 2) / 2,
                   w2 = ((-3 * t + 4) * t + 1) * t / 2, w3 = (t - 1) * t * t / 2;
      const PatchValues &a = node(i1 - 1), &b = node(i1), &c = node(i1 + 1), &d = node(i1 + 2);
      PatchValues out;
      const auto mix = [&](double pa, double pb, double pc, double pd) {
        return std::max(0.0, w0 * pa + w1 * pb + w2 * pc + w3 * pd);
      };
      for (int p = 0; p < 2; ++p)
        for (int k = 0; k < 2; ++k)
          out.bragg[p][k] = mix(a.bragg[p][k], b.bragg[p][k], c.bragg[p][k], d.bragg[p][k]);
      out.specular = mix(a.specular, b.specular, c.specular, d.specular);
      out.breaking = mix(a.breaking, b.breaking, c.breaking, d.breaking);
      return out;
    }
    double theta0_, dtheta_, phi0_, dphi_;
    int nt_ = 0, np_ = 0;
    std::vector<PatchValues> nodes_;
  };

  // The per-patch powers with the polarization rotation for the resolved cross slope: per Bragg
  // direction, S_hh = cos^2 psi sqrt(s_hh) + sin^2 psi sqrt(s_vv),
  // S_vv = cos^2 psi sqrt(s_vv) + sin^2 psi sqrt(s_hh); specular and breaking are
  // polarization-independent. pol 0 = hh, 1 = vv.
  inline double rotated_bragg(const PatchValues& v, int pol, int direction, double rotation) {
    const double own = std::sqrt(v.bragg[pol][direction]);
    const double other = std::sqrt(v.bragg[1 - pol][direction]);
    return square((1.0 - rotation) * own + rotation * other);
  }

  // ---- The sea's band statistics as the mechanism receives them (spectral_moments) ----
  // resolved: [0, k_cut); intermediate: [k_cut, join). i1: the first moment of sea_first_moment.
  // From a continuous spectrum (the plug-in's definition) or, in the GPU checks, the modal sea's
  // own discrete sums below k_cut (mechanism_support.hpp ModalSea).
  // A resolved mode of a discrete sea: a2 = A^2 / 2, wavenumber k, direction (cos, sin) from the
  // wind, omega = (g k)^(1/2).
  struct ResolvedMode {
    double a2 = 0.0, k = 0.0, cos_phi = 1.0, sin_phi = 0.0, omega = 0.0;
  };
  struct SeaBands {
    ref::SeaMoments resolved{};
    ref::SeaMoments intermediate{};
    double i1_resolved = 0.0;
    double i1_intermediate = 0.0;
    // I2 = int omega k^2 <cos phi> Phi d^2k over [0, k_cut), the covariance of the
    // divergence with the along-wind slope (D = -k w per mode).
    double i2_resolved = 0.0;
    // The resolved modes of a discrete sea (the GPU checks' ModalSea); empty for a continuous
    // spectrum. They let the decided Doppler model follow the modulation recursion over a pulse
    // schedule.
    std::vector<ResolvedMode> modes;
    ref::SeaMoments full() const {
      ref::SeaMoments m{};
      for (int i = 0; i < 6; ++i) m[i] = resolved[i] + intermediate[i];
      return m;
    }
  };
  // ---- The bounded relaxation start ----
  // Omega^2 = g^2 (m_0 + m_1) / m_4 of the resolved band: the mean of omega^2 weighted by the
  // vertical-velocity spectrum (g^2 k^2 = omega^4 in deep water); 0 without resolved waves.
  inline double resolved_frequency_sq(const ref::SeaMoments& m) {
    return m[4] > 0.0 ? curf::kStandardGravity * curf::kStandardGravity * (m[0] + m[1]) / m[4]
                      : 0.0;
  }
  // b is held at 0 where r <= 0 or r < Omega / 10 (against-wind ripples relax over hours).
  inline bool modulated(double rate, double frequency_sq) {
    return rate > 0.0 && !(100.0 * rate * rate < frequency_sq);
  }
  // b_0 = c D_0 with c = S r / (r^2 + Omega^2). Derivation: for one wave
  // D = Re(D^ e^{-i Omega t}) the periodic solution of db/dt = -r b + S D is
  // b^ = S D^ / (r - i Omega) = S D^ (r + i Omega) / (r^2 + Omega^2); c keeps its in-phase part.
  // It is exact (the quasi-static S / r) for r >> Omega and bounded by |S| / (2 Omega) otherwise,
  // where the frozen S / r reached |b| ~ 5e3 for the against-wind component.
  inline double modulation_start(double forcing, double rate, double frequency_sq) {
    return forcing * rate / (rate * rate + frequency_sq);
  }

  inline SeaBands bands_of(const ref::SeaSpectrum& sea, double k_cut) {
    SeaBands b;
    b.resolved = sea.moments(0.0, k_cut);
    b.intermediate = sea.moments(k_cut, kJoinK);
    b.i1_resolved = sea_first_moment(sea, 0.0, k_cut);
    b.i1_intermediate = sea_first_moment(sea, k_cut, kJoinK);
    b.i2_resolved = sea_first_moment(sea, 0.0, k_cut, 1);
    return b;
  }
  inline VelocityMoments velocity_of(const ref::SeaMoments& m) { return {m[2], m[3], m[4]}; }

  // ---- The nested mean (check nested_mean) ----
  struct NestedCase {
    double frequency_hz = 5.405e9;
    double wind_mps = 6.5;
    SeaBands bands{};
    double spacing_m = 2.0;
    double theta = 35.0 * kPi / 180.0;
    double phi_h = kPi;
  };
  struct NestedResult {
    double calibrated[2] = {0, 0};  // T per pol
    double nested[2] = {0, 0};  // E over resolved tilts of the decided per-patch power / Delta^2
    double component[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};  // toward, away, specular, breaking
    // VV breaking of the variants that take sigma_wb at the local incidence (not the decided
    // model): with the forward-face weight and with p = q.
    double breaking_local_forward = 0.0;
    double breaking_local_uniform = 0.0;
    double nested_no_rotation[2] = {0, 0};
    ref::CalibrationFactors factors[2];
    double resolved_slope_std = 0.0;
  };

  // Resolved look-frame covariance of the sea over [0, k_cut).
  inline ref::LookCovariance resolved_covariance(const ref::SeaMoments& m, double phi_h) {
    const double c = std::cos(phi_h), s = std::sin(phi_h);
    return {m[0] * c * c + m[1] * s * s, m[0] * s * s + m[1] * c * c, (m[1] - m[0]) * s * c};
  }

  inline NestedResult nested_mean(const NestedCase& nc) {
    NestedResult r;
    const ref::SeaMoments resolved = nc.bands.resolved;
    const ref::Calibration calibration(nc.frequency_hz, nc.wind_mps, kJoinK, nc.bands.full());
    const ref::Sigma0Model patch(nc.frequency_hz,
                                 nc.wind_mps,
                                 kJoinK,
                                 nc.bands.intermediate,
                                 calibration.breaking_scale());
    const double q = patch.breaking().fraction;
    for (int p = 0; p < 2; ++p) {
      const ref::Pol pol = p == 0 ? ref::Pol::hh : ref::Pol::vv;
      r.calibrated[p] = calibration.calibrated_mean(nc.theta, nc.phi_h, pol);
      r.factors[p] = calibration.factors(nc.theta, nc.phi_h, pol);
    }
    const ref::LookCovariance cov = resolved_covariance(resolved, nc.phi_h);
    // Cholesky: zx = a u, zy = b u + c v.
    const double a = std::sqrt(cov.xx);
    const double b = cov.xy / a;
    const double c = std::sqrt(std::max(cov.yy - b * b, 0.0));
    r.resolved_slope_std = std::sqrt(cov.xx + cov.yy);
    const double sigma_w = std::sqrt(resolved[0]);  // along-wind slope std
    const double span = 6.0 * std::max(a, std::sqrt(cov.yy)) + 0.02;
    const PatchTable table(patch,
                           std::max(1e-3, nc.theta - span - 0.05),
                           std::min(1.55, nc.theta + span + 0.05),
                           0.25 * kPi / 180.0,
                           nc.phi_h - std::min(1.2, 3.0 * span),
                           nc.phi_h + std::min(1.2, 3.0 * span),
                           2.0 * kPi / 180.0);
    // Gauss-Legendre-8 panels on [-6, 6] in each standardized variable (48 panels).
    const ref::Rule& rule = ref::rule8();
    const int panels = 48;
    const double h = 12.0 / panels;
    std::vector<double> x, w;
    for (int panel = 0; panel < panels; ++panel)
      for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
        const double u = -6.0 + h * (panel + 0.5 * (rule.nodes[i] + 1.0));
        x.push_back(u);
        w.push_back(0.5 * h * rule.weights[i] * std::exp(-0.5 * u * u) / std::sqrt(kTwoPi));
      }
    const double cw = std::cos(nc.phi_h), sw = std::sin(nc.phi_h);
    // Breaker sigma0 at the nominal incidence and azimuth (KHCC eq. 55 already carries the
    // breaker-zone tilt statistics); the forward-face weight only places the breakers.
    const double breaking_nominal = table.at(nc.theta, nc.phi_h).breaking;
    for (std::size_t i = 0; i < x.size(); ++i)
      for (std::size_t j = 0; j < x.size(); ++j) {
        const double weight = w[i] * w[j];
        const double zx = a * x[i];
        const double zy = b * x[i] + c * x[j];
        const Facet f = facet(nc.theta, zx, zy);
        if (!f.visible) continue;
        const PatchValues v = table.at(f.theta_l, nc.phi_h + f.delta);
        // Slope along the wind in the look frame: the wind is at -phi_h from the look.
        const double s_wind = zx * cw - zy * sw;
        const double forward =
            sigma_w > 0.0 ? std::sqrt(kTwoPi) * std::max(0.0, -s_wind / sigma_w) : 1.0;
        for (int p = 0; p < 2; ++p) {
          const double pp = r.factors[p].polarized, bb = r.factors[p].breaking;
          const double bt = rotated_bragg(v, p, 0, f.rotation),
                       ba = rotated_bragg(v, p, 1, f.rotation);
          r.component[p][0] += weight * pp * bt;
          r.component[p][1] += weight * pp * ba;
          r.component[p][2] += weight * pp * v.specular;
          r.component[p][3] += weight * bb * breaking_nominal * forward;
          r.nested_no_rotation[p] += weight * (pp * (v.bragg[p][0] + v.bragg[p][1] + v.specular) +
                                               bb * breaking_nominal * forward);
          if (p == 1) {
            r.breaking_local_forward += weight * bb * v.breaking * forward;
            r.breaking_local_uniform += weight * bb * v.breaking;
          }
        }
      }
    for (int p = 0; p < 2; ++p)
      r.nested[p] = r.component[p][0] + r.component[p][1] + r.component[p][2] + r.component[p][3];
    (void)q;
    return r;
  }

  // ---- Doppler models as autocorrelations (check doppler_spectrum) ----

  struct DopplerLine {    // a Gaussian in LOS velocity
    double weight = 0.0;  // power share
    double mean_mps = 0.0;
    double sigma_mps = 0.0;
  };
  struct DopplerModel {
    std::vector<DopplerLine> lines;
    double tau_c_s = std::numeric_limits<double>::infinity();  // AR(1) envelope exp(-|tau|/tau_c)
  };

  inline std::complex<double> model_acf(const DopplerModel& model, double wavelength, double tau) {
    std::complex<double> sum = 0.0;
    double total = 0.0;
    for (const DopplerLine& line : model.lines) {
      const double f = 2.0 * line.mean_mps / wavelength;
      const double s = 2.0 * line.sigma_mps / wavelength;
      sum += line.weight *
             std::exp(std::complex<double>(-2.0 * kPi * kPi * s * s * tau * tau, kTwoPi * f * tau));
      total += line.weight;
    }
    const double envelope =
        std::isfinite(model.tau_c_s) ? std::exp(-std::abs(tau) / model.tau_c_s) : 1.0;
    return total > 0.0 ? sum * envelope / total : 0.0;
  }

  inline double model_centroid_mps(const DopplerModel& model) {
    double sum = 0.0, total = 0.0;
    for (const DopplerLine& line : model.lines) {
      sum += line.weight * line.mean_mps;
      total += line.weight;
    }
    return total > 0.0 ? sum / total : 0.0;
  }

  // Blackman-Tukey: S(f) = sum_{|m|<M} (1 - |m|/M) R(m) e^{-i 2 pi f m dt}, R(-m) = conj R(m),
  // on `bins` frequencies over [-1/(2 dt), 1/(2 dt)), normalized to unit sum.
  inline std::vector<double> blackman_tukey(const std::vector<std::complex<double>>& acf,
                                            double dt,
                                            int bins) {
    const int lags = static_cast<int>(acf.size());
    std::vector<double> s(bins, 0.0);
    double total = 0.0;
    for (int j = 0; j < bins; ++j) {
      const double f = (-0.5 + static_cast<double>(j) / bins) / dt;
      double value = acf[0].real();
      for (int m = 1; m < lags; ++m)
        value += 2.0 * (1.0 - static_cast<double>(m) / lags) *
                 (acf[m] * std::exp(std::complex<double>(0.0, -kTwoPi * f * m * dt))).real();
      s[j] = std::max(value, 0.0);
      total += s[j];
    }
    for (double& v : s) v /= total;
    return s;
  }

  // Centroid and RMS width of a sampled (PRF-periodic) spectrum normalized to unit sum.
  // The centroid is circular: f_c = arg(sum_j S_j e^{i 2 pi f_j dt}) / (2 pi dt) (Madsen 1989,
  // IEEE TAES 25(2), the ACCC Doppler-centroid estimator). For the Blackman-Tukey spectrum of
  // `bins` >= 2 lags this equals arg(w(1) R(dt)) / (2 pi dt) = arg R(dt) / (2 pi dt) exactly: the
  // first trigonometric moment of the DFT keeps lag 1 only, and the lag window w(1) > 0 and the
  // (1 - m/N) factor of a biased ACF are real and positive. The linear first moment over the
  // principal band is biased toward 0: for a spectrum shifted by f_c,
  // d(linear)/d f_c = 1 - f_s S(f_s/2), so linear ~ f_c (1 - f_s S(f_s/2)); S(f_s/2) is the
  // aliased density at the band edge, raised by the Lorentzian tail of the AR(1) speckle and by
  // the Bartlett (Fejer) leakage. Kept for the report only. The width is the RMS of the deviation
  // from f_c wrapped into [-f_s/2, f_s/2).
  struct SpectrumMeasures {
    double centroid_hz = 0.0;  // circular
    double width_hz = 0.0;
    double linear_centroid_hz = 0.0;  // biased, reported
    double edge_density = 0.0;        // f_s S(f_s/2): the linear moment's relative bias
  };
  inline SpectrumMeasures measures(const std::vector<double>& s, double dt) {
    const int bins = static_cast<int>(s.size());
    const double fs = 1.0 / dt;
    SpectrumMeasures m;
    std::complex<double> first = 0.0;
    for (int j = 0; j < bins; ++j) {
      const double f = (-0.5 + static_cast<double>(j) / bins) * fs;
      m.linear_centroid_hz += s[j] * f;
      first += s[j] * std::exp(std::complex<double>(0.0, kTwoPi * f * dt));
    }
    m.centroid_hz = std::arg(first) / (kTwoPi * dt);
    for (int j = 0; j < bins; ++j) {
      double d = (-0.5 + static_cast<double>(j) / bins) * fs - m.centroid_hz;
      d -= fs * std::floor(d / fs + 0.5);
      m.width_hz += s[j] * d * d;
    }
    m.width_hz = std::sqrt(m.width_hz);
    m.edge_density = bins * s[0];  // bin 0 is f = -f_s/2; density x f_s = S_0 x bins
    return m;
  }

  // Deterministic bias of the circular centroid against the first moment f = sum w_k f_k of a
  // model with a common envelope (the decided footprint). At lag dt each line contributes
  // w_k g_k e^{i 2 pi dt f_k}, g_k = exp(-(2 pi dt 2 sigma_k/lambda)^2/2) its Gaussian factor; the
  // common envelope cancels in arg R(dt). With w'_k = w_k g_k/sum w g and
  // delta_k = 2 pi dt (f_k - f), the estimator is arg(sum w'_k e^{i delta_k})/(2 pi dt) + f, and
  // with |sin d - d| <= |d|^3/6, cos d >= 1 - d^2/2 and |atan x| <= |x|:
  //   |bias| <= (|<delta>'| + <|delta|^3>'/6) / (1 - <delta^2>'/2) / (2 pi dt).
  // With one common width w' = w and <delta>' = 0 (the former bound). No variance: the input ACF
  // is exact. (The forward-face breaker mixture gives its sub-lines narrower widths.)
  inline double circular_centroid_bias_bound_hz(const DopplerModel& model,
                                                double wavelength,
                                                double dt) {
    double total = 0.0, mean = 0.0, total_g = 0.0;
    for (const DopplerLine& line : model.lines) {
      total += line.weight;
      mean += line.weight * 2.0 * line.mean_mps / wavelength;
    }
    if (!(total > 0.0)) return 0.0;
    mean /= total;
    const auto g = [&](const DopplerLine& line) {
      const double x = kTwoPi * dt * 2.0 * line.sigma_mps / wavelength;
      return std::exp(-0.5 * x * x);
    };
    for (const DopplerLine& line : model.lines) total_g += line.weight * g(line);
    double first = 0.0, second = 0.0, third = 0.0;
    for (const DopplerLine& line : model.lines) {
      const double w = line.weight * g(line) / total_g;
      const double d = kTwoPi * dt * (2.0 * line.mean_mps / wavelength - mean);
      first += w * d;
      second += w * d * d;
      third += w * std::abs(d * d * d);
    }
    return (std::abs(first) + third / 6.0) / (1.0 - 0.5 * second) / (kTwoPi * dt);
  }
  inline double l1_distance(const std::vector<double>& a, const std::vector<double>& b) {
    double sum = 0.0;
    for (std::size_t j = 0; j < a.size(); ++j) sum += std::abs(a[j] - b[j]);
    return sum;
  }

  // First lag time with |R| <= 1/e, linear between lags; +inf if none.
  inline double first_crossing(const std::vector<double>& magnitude, double dt) {
    const double level = std::exp(-1.0);
    for (std::size_t m = 1; m < magnitude.size(); ++m)
      if (magnitude[m] <= level) {
        const double t = (magnitude[m - 1] - level) / (magnitude[m - 1] - magnitude[m]);
        return dt * (static_cast<double>(m) - 1.0 + t);
      }
    return std::numeric_limits<double>::infinity();
  }

  // ---- The hydrodynamic-modulation term of the decided model ----
  // Per Bragg direction, b is linear in the resolved modes: with D = Re(i a Omega K e^{i psi})
  // per mode (psi = K.a - Omega t + psi_0; D = -K w), b(t) = sum_m Re(beta_m(t) a_m e^{i psi_m}).
  // The relaxation recursion with the bounded start, (r, S) at the nominal look:
  //   start   beta = c i Omega K, c = modulation_start(S, r, Omega^2);
  //   step h  beta <- e^{-rh} e^{i Omega h} beta + S i Omega K (phi_1 e^{i Omega h} + phi_2)
  //           (e^{i psi(t - h)} = e^{i Omega h} e^{i psi(t)}; phi_1, phi_2 the step weights);
  //   beta = 0 where modulated(r, Omega^2) is false.
  // Expectations over the random phases (<Re(x e^{i psi}) Re(y e^{i psi})> = Re(x y*) / 2):
  //   <b v_LOS> = sum a2 Omega Re(beta T*), T = -sin(theta) (k.h) - i cos(theta) (the T_v /
  //   Omega of single_wave_kinematics),
  //   <b z_x>   = sum a2 K (k.h) Im(beta),   z_x = Re(i a K (k.h) e^{i psi}) the slope
  //   along the look.
  // At the start (no step) b = c D and D = -K w per mode, so <b v> = c cos(theta) <D w>
  // = -c cos(theta) sum a2 K Omega^2 = -c cos(theta) g (m_0 + m_1), and <b z_x> = c I2 cos(phi_h)
  // (the horizontal velocity is in quadrature with D): the closed form used without modes.
  struct HydroTerms {
    double velocity_mps = 0.0;  // <b v_LOS>, averaged over the schedule
    double tilt = 0.0;          // <b z_x>, averaged over the schedule
    double gain = 0.0;          // c of the bounded start (0: not modulated)
  };
  inline HydroTerms hydro_terms(const SeaBands& bands,
                                const ref::ModulationCoefficients& co,
                                double theta,
                                double phi_h,
                                const std::vector<double>& times) {
    HydroTerms out;
    const double frequency_sq = resolved_frequency_sq(bands.resolved);
    if (!modulated(co.rate_per_s, frequency_sq)) return out;
    const double r = co.rate_per_s, forcing = co.forcing;
    out.gain = modulation_start(forcing, r, frequency_sq);
    const double ct = std::cos(theta), st = std::sin(theta), ch = std::cos(phi_h),
                 sh = std::sin(phi_h);
    if (bands.modes.empty() || times.size() <= 1) {
      out.velocity_mps =
          -out.gain * ct * curf::kStandardGravity * (bands.resolved[0] + bands.resolved[1]);
      out.tilt = out.gain * bands.i2_resolved * ch;
      return out;
    }
    const std::complex<double> i(0.0, 1.0);
    const std::vector<ResolvedMode>& modes = bands.modes;
    std::vector<std::complex<double>> beta(modes.size());
    for (std::size_t m = 0; m < modes.size(); ++m)
      beta[m] = out.gain * i * modes[m].omega * modes[m].k;
    double velocity = 0.0, tilt = 0.0;
    for (std::size_t n = 0; n < times.size(); ++n) {
      const double h = n > 0 ? times[n] - times[n - 1] : 0.0;
      if (h > 0.0) {
        const double decay = r * h;
        const double phi2 = (decay + std::expm1(-decay)) / (r * r * h);
        const double phi1 = -std::expm1(-decay) / r - phi2;
        const double keep = std::exp(-decay);
        for (std::size_t m = 0; m < modes.size(); ++m) {
          const std::complex<double> turn = std::exp(i * (modes[m].omega * h));
          beta[m] = keep * turn * beta[m] +
                    forcing * i * modes[m].omega * modes[m].k * (phi1 * turn + phi2);
        }
      }
      for (std::size_t m = 0; m < modes.size(); ++m) {
        const ResolvedMode& mode = modes[m];
        const double along = mode.cos_phi * ch + mode.sin_phi * sh;  // k.h
        velocity += mode.a2 * mode.omega * (-st * along * beta[m].real() - ct * beta[m].imag());
        tilt += mode.a2 * mode.k * along * beta[m].imag();
      }
    }
    out.velocity_mps = velocity / static_cast<double>(times.size());
    out.tilt = tilt / static_cast<double>(times.size());
    return out;
  }

  // The decided breaker line. A breaker exists over a
  // slot when a uniform < q f/<f>, f = s+ the along-wind downslope at the slot start t_s, so its
  // LOS velocity v at t_s + tau is the resolved v weighted by s+(t_s). For a Gaussian sea, with
  // s = sigma_s z: z has the Rayleigh density z e^{-z^2/2} (z > 0), and given z,
  //   v ~ N(C(tau) z/sigma_s, var_v - C(tau)^2/sigma_s^2),
  //   C(tau) = cov(v(t_s + tau), s(t_s)) = sum_m a2 k cos_phi omega [cos(theta) cos(omega tau)
  //            - sin(theta) (k.h) sin(omega tau)]        (C(0) = cos(theta) I1),
  // per mode eta = a cos(psi), s = a k cos_phi sin(psi), w = a omega sin(psi), u = a omega
  // cos(psi). tau is each pulse time's offset in its slot. The line is a mixture of Gaussians over
  // z (Gauss-Legendre, 48 nodes on [0, 8] with the Rayleigh weight) and the schedule's tau (16
  // bins). Its mean is sqrt(pi/2) C(tau)/sigma_s, which at tau = 0 is the former single line.
  inline std::vector<DopplerLine> breaker_lines(const SeaBands& bands,
                                                double weight,
                                                double line_mps,
                                                double var_v,
                                                double theta,
                                                double phi_h,
                                                const std::vector<double>& times) {
    std::vector<DopplerLine> out;
    const double sigma_s = std::sqrt(bands.resolved[0]);
    if (!(sigma_s > 0.0)) {
      out.push_back({weight, line_mps, std::sqrt(var_v)});
      return out;
    }
    const double ct = std::cos(theta), st = std::sin(theta), ch = std::cos(phi_h),
                 sh = std::sin(phi_h);
    const auto cov = [&](double tau) {
      if (bands.modes.empty()) return ct * bands.i1_resolved;
      double sum = 0.0;
      for (const ResolvedMode& m : bands.modes) {
        const double along = m.cos_phi * ch + m.sin_phi * sh;
        sum += m.a2 * m.k * m.cos_phi * m.omega *
               (ct * std::cos(m.omega * tau) - st * along * std::sin(m.omega * tau));
      }
      return sum;
    };
    constexpr int kTauBins = 16;
    std::array<double, kTauBins> tau_weight{};
    const std::vector<double> schedule = times.empty() ? std::vector<double>{0.0} : times;
    for (const double t : schedule) {
      const double offset = t - kBreakerSlot_s * std::floor(t / kBreakerSlot_s);
      tau_weight[std::min(kTauBins - 1, static_cast<int>(offset / kBreakerSlot_s * kTauBins))] +=
          1.0 / schedule.size();
    }
    const ref::Rule rule = ref::gauss_legendre(48);
    std::vector<double> z(rule.nodes.size()), wz(rule.nodes.size());
    double norm = 0.0;
    for (std::size_t j = 0; j < rule.nodes.size(); ++j) {
      z[j] = 4.0 + 4.0 * rule.nodes[j];
      wz[j] = 4.0 * rule.weights[j] * z[j] * std::exp(-0.5 * z[j] * z[j]);
      norm += wz[j];
    }
    for (int bin = 0; bin < kTauBins; ++bin) {
      if (!(tau_weight[bin] > 0.0)) continue;
      // The bin's mean offset over the schedule is used; within a 1/16-s bin cos(omega tau) moves
      // by at most omega/16 (< 0.2 for the resolved band of the cases).
      double tau = 0.0, count = 0.0;
      for (const double t : schedule) {
        const double offset = t - kBreakerSlot_s * std::floor(t / kBreakerSlot_s);
        if (std::min(kTauBins - 1, static_cast<int>(offset / kBreakerSlot_s * kTauBins)) == bin) {
          tau += offset;
          count += 1.0;
        }
      }
      tau /= count;
      const double c = cov(tau);
      const double sigma = std::sqrt(std::max(var_v - c * c / (sigma_s * sigma_s), 0.0));
      for (std::size_t j = 0; j < z.size(); ++j) {
        out.push_back(
            {weight * tau_weight[bin] * wz[j] / norm, line_mps + c * z[j] / sigma_s, sigma});
      }
    }
    return out;
  }

  // The component weights and tilt shifts of one look, for the semi-analytic model ("physics") and
  // the decided model ("decided"). Weights: the calibrated shares of the patch table at the nominal
  // look; shifts: V_c = M_c cos(theta) I1 cos(phi_h), M_c = d ln sigma_c / d theta.
  // The decided Bragg lines add the hydrodynamic term to first order in b and the tilt,
  // with P_k = w_k (1 - M_k z_x) (1 + b_k(theta_l)) and the line LOS c_B(2 k_r sin theta_l) sin
  // theta:
  //   weight w_k (1 + d_k), d_k = <b_k(theta_l)> - M_k <z_x b_k> = -(M_k + d ln c_k / d theta) <z_x
  //   b_k>; mean   line_k + (V_k + <b_k v> - line_k' <z_x b_k>) / (1 + d_k).
  // The clamp max(0, 1 + b) and the terms of second order in the tilt are left out.
  struct DopplerCase {
    double frequency_hz = 5.405e9;
    double wind_mps = 7.0;
    SeaBands bands{};
    double spacing_m = 2.0;
    double theta = 35.0 * kPi / 180.0;
    double phi_h = kPi;
    int pol = 1;             // 0 hh, 1 vv
    bool breaking = true;    // false: doppler_spectrum's cell case (components.breaking off)
    bool modulation = true;  // components.modulation
    // Pulse times of one run, s from its first pulse (the bounded start); the hydrodynamic term is
    // averaged over them. Empty: the start alone.
    std::vector<double> times_s;
  };
  struct DopplerPair {
    DopplerModel physics_footprint, decided_footprint, physics_cell, decided_cell;
    double tau_c_s = 0.0;
    double resolved_sigma_mps = 0.0, total_sigma_mps = 0.0, cell_sigma_mps = 0.0;
    // Per Bragg line (toward, away): <b v>, the relative weight change d_k, and the
    // decided centroid without the hydrodynamic term (reported).
    double hydro_velocity_mps[2] = {0.0, 0.0};
    double hydro_weight[2] = {0.0, 0.0};
    double decided_static_centroid_mps = 0.0;
  };

  inline DopplerPair doppler_models(const DopplerCase& dc) {
    DopplerPair out;
    const ref::Calibration calibration(dc.frequency_hz, dc.wind_mps, kJoinK, dc.bands.full());
    const ref::Sigma0Model patch(dc.frequency_hz,
                                 dc.wind_mps,
                                 kJoinK,
                                 dc.bands.intermediate,
                                 calibration.breaking_scale());
    const ref::Pol pol = dc.pol == 0 ? ref::Pol::hh : ref::Pol::vv;
    const ref::CalibrationFactors f = calibration.factors(dc.theta, dc.phi_h, pol);
    const double k_r = patch.k_radar();
    const double wavelength = kTwoPi / k_r;
    const double k_t = ref::kTiltDividing * k_r;
    const auto shares = [&](double theta) {
      const PatchValues v = patch_values(patch, theta, dc.phi_h);
      return std::array<double, 4>{f.polarized * v.bragg[dc.pol][0],
                                   f.polarized * v.bragg[dc.pol][1],
                                   f.polarized * v.specular,
                                   dc.breaking ? f.breaking * v.breaking : 0.0};
    };
    const std::array<double, 4> w = shares(dc.theta);
    const double step = 1e-3;
    const std::array<double, 4> up = shares(dc.theta + step), down = shares(dc.theta - step);
    const double c = std::cos(dc.theta), s = std::sin(dc.theta);
    const double i1_resolved = dc.bands.i1_resolved;
    const double i1_tilt = dc.bands.i1_resolved + dc.bands.i1_intermediate +
                           short_wave_first_moment(patch.spectrum(), kJoinK, k_t);
    const double k_b = 2.0 * k_r * s;
    const double bragg_los = bragg_phase_speed(k_b) * s;
    const double breaker_los = -s * std::cos(dc.phi_h) * breaker_speed(patch.spectrum(), k_r);
    const VelocityMoments v_res = velocity_of(dc.bands.resolved);
    const VelocityMoments v_short = short_wave_velocity(patch.spectrum(), kJoinK, k_t);
    const VelocityMoments v_all = velocity_of(dc.bands.full()) + v_short;
    const double var_res = los_variance(v_res, dc.theta, dc.phi_h);
    const double var_all = los_variance(v_all, dc.theta, dc.phi_h);
    const double var_cell =
        los_variance(velocity_of(dc.bands.intermediate) + v_short, dc.theta, dc.phi_h);
    out.tau_c_s = coherence_time(wavelength, var_cell);
    out.resolved_sigma_mps = std::sqrt(var_res);
    out.total_sigma_mps = std::sqrt(var_all);
    out.cell_sigma_mps = std::sqrt(var_cell);
    // Breakers sit on forward faces: their mean vertical velocity is
    // sqrt(pi/2) cov(w, zeta) = sqrt(pi/2) I1 / sigma_w (resolved band), toward the radar via cos.
    const double sigma_w = std::sqrt(dc.bands.resolved[0]);
    const double breaker_orbital =
        sigma_w > 0.0 ? c * std::sqrt(kPi / 2.0) * i1_resolved / sigma_w : 0.0;
    const double line[4] = {bragg_los, -bragg_los, 0.0, breaker_los};
    // d(c_B(2 k_r sin theta_l)) / d theta_l sin(theta): the Bragg line's tilt sensitivity.
    const double bragg_slope = (bragg_phase_speed(2.0 * k_r * std::sin(dc.theta + step)) -
                                bragg_phase_speed(2.0 * k_r * std::sin(dc.theta - step))) /
                               (2.0 * step) * s;
    const double frequency_sq = resolved_frequency_sq(dc.bands.resolved);
    DopplerModel decided_static;
    for (int k = 0; k < 4; ++k) {
      if (!(w[k] > 0.0)) continue;
      const double m =
          (std::log(std::max(up[k], 1e-300)) - std::log(std::max(down[k], 1e-300))) / (2.0 * step);
      const double v_physics = m * c * i1_tilt * std::cos(dc.phi_h);
      // The decided breaker power does not follow the local tilt (nominal sigma_wb), so its
      // tilt-velocity correlation comes from the forward-face placement alone.
      const double v_decided = k == 3 ? breaker_orbital : m * c * i1_resolved * std::cos(dc.phi_h);
      double weight = w[k], shift = v_decided;
      if (k < 2 && dc.modulation) {
        const ref::BraggDirection direction =
            k == 0 ? ref::BraggDirection::toward : ref::BraggDirection::away;
        const HydroTerms hydro =
            hydro_terms(dc.bands,
                        patch.modulation(dc.theta, dc.phi_h, direction),
                        dc.theta,
                        dc.phi_h,
                        dc.times_s.empty() ? std::vector<double>{0.0} : dc.times_s);
        double log_gain_slope = 0.0;
        const auto gain_at = [&](double theta) {
          const ref::ModulationCoefficients co = patch.modulation(theta, dc.phi_h, direction);
          return modulated(co.rate_per_s, frequency_sq)
                     ? modulation_start(co.forcing, co.rate_per_s, frequency_sq)
                     : 0.0;
        };
        const double g_up = gain_at(dc.theta + step), g_down = gain_at(dc.theta - step);
        if (g_up * g_down > 0.0)
          log_gain_slope = (std::log(std::abs(g_up)) - std::log(std::abs(g_down))) / (2.0 * step);
        const double sign = k == 0 ? 1.0 : -1.0;
        const double change = -(m + log_gain_slope) * hydro.tilt;
        out.hydro_velocity_mps[k] = hydro.velocity_mps;
        out.hydro_weight[k] = change;
        weight = w[k] * (1.0 + change);
        shift = (v_decided + hydro.velocity_mps - sign * bragg_slope * hydro.tilt) / (1.0 + change);
      }
      out.physics_footprint.lines.push_back({w[k], line[k] + v_physics, std::sqrt(var_all)});
      if (k == 3) {
        // The breaker line is the forward-face-weighted resolved velocity distribution.
        for (const DopplerLine& sub :
             breaker_lines(dc.bands, w[k], line[k], var_res, dc.theta, dc.phi_h, dc.times_s)) {
          decided_static.lines.push_back(sub);
          out.decided_footprint.lines.push_back(sub);
        }
      } else {
        decided_static.lines.push_back({w[k], line[k] + v_decided, std::sqrt(var_res)});
        out.decided_footprint.lines.push_back({weight, line[k] + shift, std::sqrt(var_res)});
      }
      out.physics_cell.lines.push_back({w[k], line[k], std::sqrt(var_cell)});
      out.decided_cell.lines.push_back({weight, line[k], 0.0});
    }
    out.decided_static_centroid_mps = model_centroid_mps(decided_static);
    out.decided_footprint.tau_c_s = out.tau_c_s;
    out.decided_cell.tau_c_s = out.tau_c_s;
    return out;
  }

}  // namespace sea_clutter_test::mechanism_reference
