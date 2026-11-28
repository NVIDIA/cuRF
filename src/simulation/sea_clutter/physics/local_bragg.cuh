// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Two-scale Bragg in the full local frame of a tilted facet (Valenzuela 1968), averaged
 * over the bivariate Gaussian slope distribution of the tilt band, in device FP64.
 *
 * The look frame has x along the radar-to-cell horizontal direction and y 90 deg
 * counterclockwise; a facet has slopes (zx, zy) there. Each Bragg direction carries
 * pi S_p^2 (B(k_B, direction) / 2) / sin^4(theta_l).
 */
#pragma once

#include <curf/core/constants.hpp>

#include "physics/short_wave_spectrum.cuh"
#include "physics/sigma0_tables.hpp"

namespace curf::sea_clutter {
  // The Gaussian averages run over +-kTiltRangeSigmas (tails below 3e-11) in Gauss-Legendre
  // panels of at most kTiltPanelSigmas standard deviations, split where the integrand jumps.
  inline constexpr double kTiltRangeSigmas = 7.0;
  inline constexpr double kTiltPanelSigmas = 2.0;
  // Toward a beta_nu crossing the zx panels shrink by this ratio over this many levels; on each
  // graded panel distance^(1/n) is analytic within a Bernstein ellipse of parameter 3, so
  // Gauss-Legendre-8 is good to about 3^-16 of it, and the end panel holds 4^-6 of the block.
  inline constexpr double kCrossingGradingRatio = 4.0;
  inline constexpr int kCrossingGradingLevels = 6;

  struct LookCovariance {
    double xx = 0.0;
    double yy = 0.0;
    double xy = 0.0;
  };

  // The wind-frame slope variances rotated into the frame of look phi_h.
  __device__ inline LookCovariance look_covariance(double up_variance,
                                                   double cross_variance,
                                                   double azimuth_rad) {
    const double c = cos(azimuth_rad);
    const double s = sin(azimuth_rad);
    return {up_variance * c * c + cross_variance * s * s,
            up_variance * s * s + cross_variance * c * c,
            (cross_variance - up_variance) * s * c};
  }

  // Bragg cross sections [pol: hh, vv][direction: toward, away].
  struct BraggSections {
    double values[kPolCount][kBraggDirectionCount] = {{0.0, 0.0}, {0.0, 0.0}};
  };

  __device__ inline double gaussian_density(double offset, double sigma) {
    const double scaled = offset / sigma;
    return exp(-0.5 * scaled * scaled) / (sigma * sqrt(kTwoPi));
  }

  // Sorts a short array in place (insertion sort).
  __device__ inline void sort_ascending(double* values, int count) {
    for (int i = 1; i < count; ++i) {
      for (int j = i; j > 0 && values[j] < values[j - 1]; --j) {
        const double swap = values[j];
        values[j] = values[j - 1];
        values[j - 1] = swap;
      }
    }
  }

  // The clean spectrum (E = 0) of the table kernels. The modulus is a constant here, so the
  // film's branch of the growth rate folds away and the hot loops keep their registers.
  struct CleanSpectrum {
    sea_surface::KhccWind wind;
    sea_surface::KhccTransitionTable transition;
    sea_surface::KhccBreakingSourceTable breaking_source;

    __device__ sea_surface::KhccWaveState wave(double k) const {
      return sea_surface::KhccSpectrum{wind, transition, 0.0, breaking_source}.wave(k);
    }
  };

  // The local-frame Bragg sections of one nominal look (incidence theta, azimuth phi_h).
  struct LocalBragg {
    CleanSpectrum spectrum;
    double radar_wavenumber_rad_m = 0.0;
    double cosine = 1.0;  // cos(theta)
    double sine = 0.0;    // sin(theta)
    double azimuth_rad = 0.0;

    // Adds weight times the facet's sections. With N^2 = 1 + zx^2 + zy^2: N cos(theta_l) =
    // cos(theta) + zx sin(theta) and N^2 sin^2(theta_l) = (sin(theta) - zx cos(theta))^2 + zy^2;
    // the polarizations turn by psi, sin^2(psi) = zy^2 / (N^2 sin^2(theta_l)), so S_hh =
    // cos^2(psi) G_h + sin^2(psi) G_v and S_vv = cos^2(psi) G_v + sin^2(psi) G_h at theta_l; the
    // Bragg wave 2 k_r sin(theta_l) lies at phi_h + delta, the incident direction projected on the
    // facet. Zero for back-facing facets and below the Bragg band.
    __device__ void add_facet(double zx, double zy, double weight, BraggSections& sum) const {
      const double norm2 = 1.0 + zx * zx + zy * zy;
      const double projection = cosine + zx * sine;
      if (!(projection > 0.0)) return;
      const double in_plane = sine - cosine * zx;
      const double lateral2 = in_plane * in_plane + zy * zy;
      const double sine_local2 = lateral2 / norm2;
      if (sine_local2 < kBraggCutoffSine * kBraggCutoffSine) return;

      const double cosine_local = projection / sqrt(norm2);
      const double rotation = zy * zy / lateral2;
      const double vertical = sqrt(vv_coefficient(cosine_local, sine_local2));
      const double horizontal = sqrt(hh_coefficient(cosine_local));
      const double hh = (1.0 - rotation) * horizontal + rotation * vertical;
      const double vv = (1.0 - rotation) * vertical + rotation * horizontal;
      const double delta = atan2(-projection * zy / norm2, sine - projection * zx / norm2);

      const sea_surface::KhccWaveState wave =
          spectrum.wave(2.0 * radar_wavenumber_rad_m * sqrt(sine_local2));
      const double toward =
          sea_surface::KhccSpectrum::saturation(wave, azimuth_rad + delta + curf::kPi);
      const double away = sea_surface::KhccSpectrum::saturation(wave, azimuth_rad + delta);
      const double common = weight * 0.5 * curf::kPi / (sine_local2 * sine_local2);
      sum.values[0][0] += common * hh * hh * toward;
      sum.values[0][1] += common * hh * hh * away;
      sum.values[1][0] += common * vv * vv * toward;
      sum.values[1][1] += common * vv * vv * away;
    }

    // The conics sin(theta_l) = const of the facet plane, as r = cos^2(theta_l) on them: [0] the
    // Bragg cutoff (B jumps to 0 there), then each sign change of beta_nu at k_B = 2 k_r
    // sin(theta_l) inside the Bragg band, where B ~ distance^(1/n) vanishes on one side wherever
    // the breaking source is absent (and is smooth where it is present).
    int conic_count = 1;
    double conic_r[1 + kMaxGrowthCrossings] = {1.0 - kBraggCutoffSine * kBraggCutoffSine};

    // Adds weight times one Gauss-Legendre panel of the zx average on [low, high].
    __device__ void add_panel(double zy,
                              double mean,
                              double sigma,
                              double weight,
                              double low,
                              double high,
                              BraggSections& sum) const {
      const double center = 0.5 * (low + high);
      const double half = 0.5 * (high - low);
      for (int node = 0; node < 8; ++node) {
        const double zx = center + half * kGaussNodes[node];
        add_facet(zx,
                  zy,
                  weight * half * kGaussWeights[node] * gaussian_density(zx - mean, sigma),
                  sum);
      }
    }

    // Equal panels of at most kTiltPanelSigmas sigma on [low, high].
    __device__ void add_regular(double zy,
                                double mean,
                                double sigma,
                                double weight,
                                double low,
                                double high,
                                BraggSections& sum) const {
      const double length = high - low;
      if (!(length > 0.0)) return;
      const int panels = max(1, static_cast<int>(ceil(length / (kTiltPanelSigmas * sigma))));
      const double width = length / panels;
      for (int panel = 0; panel < panels; ++panel) {
        add_panel(zy, mean, sigma, weight, low + panel * width, low + (panel + 1) * width, sum);
      }
    }

    // [low, high] with the last kTiltPanelSigmas sigma toward a beta_nu crossing graded
    // geometrically (ratio kCrossingGradingRatio, kCrossingGradingLevels panels and the end
    // panel): B ~ distance^(1/n) there, which equal panels resolve only algebraically.
    __device__ void add_graded(double zy,
                               double mean,
                               double sigma,
                               double weight,
                               double low,
                               double high,
                               bool toward_high,
                               BraggSections& sum) const {
      const double block = fmin(kTiltPanelSigmas * sigma, high - low);
      double d = block;
      if (toward_high) {
        add_regular(zy, mean, sigma, weight, low, high - block, sum);
        for (int level = 0; level < kCrossingGradingLevels; ++level, d /= kCrossingGradingRatio) {
          add_panel(zy, mean, sigma, weight, high - d, high - d / kCrossingGradingRatio, sum);
        }
        add_panel(zy, mean, sigma, weight, high - d, high, sum);
      } else {
        add_regular(zy, mean, sigma, weight, low + block, high, sum);
        for (int level = 0; level < kCrossingGradingLevels; ++level, d /= kCrossingGradingRatio) {
          add_panel(zy, mean, sigma, weight, low + d / kCrossingGradingRatio, low + d, sum);
        }
        add_panel(zy, mean, sigma, weight, low, low + d, sum);
      }
    }

    // Adds weight times the average over zx ~ N(mean, sigma^2) at fixed zy. The integrand jumps
    // where the facet turns away (zx = -cot(theta)) and at the Bragg cutoff, and may have a
    // distance^(1/n) edge at each beta_nu crossing (where the breaking source is absent): the
    // roots of (cos + zx sin)^2 = r (1 + zx^2 + zy^2) for each conic's r.
    __device__ void add_line(double zy,
                             double mean,
                             double sigma,
                             double weight,
                             BraggSections& sum) const {
      if (!(sigma > 0.0)) {
        add_facet(mean, zy, weight, sum);
        return;
      }
      const double low = mean - kTiltRangeSigmas * sigma;
      const double high = mean + kTiltRangeSigmas * sigma;
      constexpr int kMaxEdges = 3 + 2 * (1 + kMaxGrowthCrossings);
      double edges[kMaxEdges] = {};
      bool graded[kMaxEdges] = {};
      int edge_count = 0;
      const auto add_split = [&](double split, bool crossing) {
        if (!(split > low && split < high)) return;
        int at = edge_count++;
        for (; at > 0 && edges[at - 1] > split; --at) {
          edges[at] = edges[at - 1];
          graded[at] = graded[at - 1];
        }
        edges[at] = split;
        graded[at] = crossing;
      };
      if (sine > 0.0) add_split(-cosine / sine, false);
      for (int conic = 0; conic < conic_count; ++conic) {
        const double r = conic_r[conic];
        const double qa = sine * sine - r;
        const double qb = 2.0 * cosine * sine;
        const double qc = cosine * cosine - r * (1.0 + zy * zy);
        if (fabs(qa) > 1e-14) {
          const double discriminant = qb * qb - 4.0 * qa * qc;
          if (discriminant >= 0.0) {
            add_split((-qb + sqrt(discriminant)) / (2.0 * qa), conic > 0);
            add_split((-qb - sqrt(discriminant)) / (2.0 * qa), conic > 0);
          }
        } else if (qb != 0.0) {
          add_split(-qc / qb, conic > 0);
        }
      }

      double start = low;
      bool start_graded = false;
      for (int edge = 0; edge <= edge_count; ++edge) {
        const double end = edge < edge_count ? edges[edge] : high;
        const bool end_graded = edge < edge_count && graded[edge];
        if (end > start) {
          if (start_graded && end_graded) {
            const double middle = 0.5 * (start + end);
            add_graded(zy, mean, sigma, weight, start, middle, false, sum);
            add_graded(zy, mean, sigma, weight, middle, end, true, sum);
          } else if (start_graded || end_graded) {
            add_graded(zy, mean, sigma, weight, start, end, end_graded, sum);
          } else {
            add_regular(zy, mean, sigma, weight, start, end, sum);
          }
        }
        start = end;
        start_graded = end_graded;
      }
    }
  };

  // The Bragg sections averaged over the look-frame Gaussian of (zx, zy): zy outer, zx | zy inner
  // (conditional mean zy s_xy / s_yy, variance s_xx - s_xy^2 / s_yy). Finite at nadir. Each conic
  // (the Bragg cutoff and the beta_nu crossings of `surface`) is bounded in zy by
  // |zy| <= zy* = ((1 - r) / (r - sin^2 theta))^(1/2); the chord inside it grows as
  // (zy*^2 - zy^2)^(1/2), so the outer integral is split at every +-zy* and taken in
  // zy = middle + half sin(t) on the segments between them, where the chords are smooth in t.
  __device__ inline BraggSections tilt_averaged_bragg(const CleanSpectrum& spectrum,
                                                      double radar_wavenumber_rad_m,
                                                      double incidence_rad,
                                                      double azimuth_rad,
                                                      const LookCovariance& covariance,
                                                      const SurfaceParameters& surface) {
    LocalBragg local{spectrum,
                     radar_wavenumber_rad_m,
                     cos(incidence_rad),
                     sin(incidence_rad),
                     azimuth_rad};
    for (int c = 0; c < surface.growth_crossing_count && c < kMaxGrowthCrossings; ++c) {
      const double crossing = surface.growth_crossing_sine[c];
      local.conic_r[local.conic_count++] = 1.0 - crossing * crossing;
    }
    BraggSections sum;
    if (!(covariance.xx > 0.0)) {
      local.add_facet(0.0, 0.0, 1.0, sum);
      return sum;
    }
    if (!(covariance.yy > 0.0)) {
      local.add_line(0.0, 0.0, sqrt(covariance.xx), 1.0, sum);
      return sum;
    }

    const double sigma_y = sqrt(covariance.yy);
    const double regression = covariance.xy / covariance.yy;
    const double sigma_x =
        sqrt(fmax(covariance.xx - covariance.xy * covariance.xy / covariance.yy, 0.0));
    const double range = kTiltRangeSigmas * sigma_y;
    const double panel_width = kTiltPanelSigmas * sigma_y;
    // Equal panels; `even` makes zy = 0 a panel edge on a segment symmetric about it: at the looks
    // along the wind axis (phi_h = 0, pi) one Bragg direction looks against the wind there
    // (delta = 0), where B has the cusp of exp(-dphi^2) at dphi = pi.
    const auto add_plain = [&](double low, double high, bool even) {
      const double length = high - low;
      if (!(length > 0.0)) return;
      int panels = max(1, static_cast<int>(ceil(length / panel_width)));
      if (even) panels += panels % 2;
      const double width = length / panels;
      for (int panel = 0; panel < panels; ++panel) {
        const double center = low + (panel + 0.5) * width;
        for (int node = 0; node < 8; ++node) {
          const double zy = center + 0.5 * width * kGaussNodes[node];
          const double weight = 0.5 * width * kGaussWeights[node] * gaussian_density(zy, sigma_y);
          local.add_line(zy, regression * zy, sigma_x, weight, sum);
        }
      }
    };
    // zy = middle + half sin(t), t in [-pi/2, pi/2].
    const auto add_sine = [&](double low, double high, bool even) {
      const double half = 0.5 * (high - low);
      if (!(half > 0.0)) return;
      const double middle = 0.5 * (high + low);
      int panels = max(2, static_cast<int>(ceil(curf::kPi * half / panel_width)));
      if (even) panels += panels % 2;
      const double width = curf::kPi / panels;
      for (int panel = 0; panel < panels; ++panel) {
        const double center = -0.5 * curf::kPi + (panel + 0.5) * width;
        for (int node = 0; node < 8; ++node) {
          const double t = center + 0.5 * width * kGaussNodes[node];
          const double zy = middle + half * sin(t);
          const double weight =
              0.5 * width * kGaussWeights[node] * half * cos(t) * gaussian_density(zy, sigma_y);
          local.add_line(zy, regression * zy, sigma_x, weight, sum);
        }
      }
    };

    const double sine2 = local.sine * local.sine;
    double tangencies[1 + kMaxGrowthCrossings];
    int tangency_count = 0;
    for (int conic = 0; conic < local.conic_count; ++conic) {
      const double r = local.conic_r[conic];
      if (!(r > sine2)) continue;
      const double tangency = sqrt((1.0 - r) / (r - sine2));
      if (tangency < range) tangencies[tangency_count++] = tangency;
    }
    sort_ascending(tangencies, tangency_count);
    if (tangency_count == 0) {
      add_plain(-range, range, true);
      return sum;
    }

    add_plain(-range, -tangencies[tangency_count - 1], false);
    for (int t = tangency_count - 1; t > 0; --t)
      add_sine(-tangencies[t], -tangencies[t - 1], false);
    add_sine(-tangencies[0], tangencies[0], true);
    for (int t = 1; t < tangency_count; ++t) add_sine(tangencies[t - 1], tangencies[t], false);
    add_plain(tangencies[tangency_count - 1], range, false);
    return sum;
  }
}  // namespace curf::sea_clutter
