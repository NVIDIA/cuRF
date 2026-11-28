// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "reference/diffuse_reference.hpp"

#include <cmath>
#include <numbers>
#include <vector>

namespace curf::complex_scene::reference {
  namespace {

    double dot(const Direction& a, const Direction& b) {
      return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    }

    // Sionna's I_k(theta_i).
    long double lobe_term(int k, double theta_i_rad) {
      const long double base = 2.0L * std::numbers::pi_v<long double> / (k + 1);
      if (k % 2 == 0) return base;
      long double sum = 0.0L;
      const long double sine = std::sin(static_cast<long double>(theta_i_rad));
      for (int w = 0; w <= (k - 1) / 2; ++w) {
        sum += binomial(2 * w, w) * std::pow(sine, 2 * w) / std::pow(2.0L, 2 * w);
      }
      return base * std::cos(static_cast<long double>(theta_i_rad)) * sum;
    }

    // Nodes and weights of Gauss-Legendre on [-1, 1] by Newton iteration.
    void gauss_legendre(int count, std::vector<double>& nodes, std::vector<double>& weights) {
      nodes.assign(count, 0.0);
      weights.assign(count, 0.0);
      for (int i = 0; i < count; ++i) {
        long double x = std::cos(std::numbers::pi_v<long double> * (i + 0.75L) / (count + 0.5L));
        long double derivative = 0.0L;
        for (int iteration = 0; iteration < 100; ++iteration) {
          long double p0 = 1.0L, p1 = x;
          for (int n = 2; n <= count; ++n) {
            const long double p2 = ((2.0L * n - 1.0L) * x * p1 - (n - 1.0L) * p0) / n;
            p0 = p1;
            p1 = p2;
          }
          derivative = count * (x * p1 - p0) / (x * x - 1.0L);
          const long double step = p1 / derivative;
          x -= step;
          if (std::fabs(step) < 1e-19L) break;
        }
        nodes[i] = static_cast<double>(x);
        weights[i] = static_cast<double>(2.0L / ((1.0L - x * x) * derivative * derivative));
      }
    }

  }  // namespace

  long double binomial(int n, int k) {
    long double value = 1.0L;
    for (int j = 1; j <= k; ++j) value = value * (n - k + j) / j;
    return value;
  }

  double sionna_lobe_normalization(int alpha, double theta_i_rad) {
    long double total = 0.0L;
    for (int k = 0; k <= alpha; ++k) total += binomial(alpha, k) * lobe_term(k, theta_i_rad);
    return static_cast<double>(total / std::pow(2.0L, alpha));
  }

  double sionna_pattern(const ReferenceDiffuse& diffuse,
                        const Direction& incident,
                        const Direction& scattered,
                        const Direction& normal) {
    const double cos_scattered = dot(scattered, normal);
    if (cos_scattered <= 0.0) return 0.0;
    const double theta_i = std::acos(std::fmin(std::fmax(-dot(incident, normal), -1.0), 1.0));
    if (diffuse.pattern == ReferencePattern::lambertian) return cos_scattered / std::numbers::pi;
    const double incidence_dot_normal = dot(incident, normal);
    const Direction specular{incident[0] - 2.0 * incidence_dot_normal * normal[0],
                             incident[1] - 2.0 * incidence_dot_normal * normal[1],
                             incident[2] - 2.0 * incidence_dot_normal * normal[2]};
    const double forward = std::pow(0.5 * (1.0 + dot(specular, scattered)), diffuse.alpha_r);
    if (diffuse.pattern == ReferencePattern::directive)
      return forward / sionna_lobe_normalization(diffuse.alpha_r, theta_i);
    const double backward = std::pow(0.5 * (1.0 - dot(incident, scattered)), diffuse.alpha_i);
    const double lambda = diffuse.lambda_r;
    return (lambda * forward + (1.0 - lambda) * backward) /
           (lambda * sionna_lobe_normalization(diffuse.alpha_r, theta_i) +
            (1.0 - lambda) * sionna_lobe_normalization(diffuse.alpha_i, theta_i));
  }

  double fresnel_reflectivity(std::complex<double> permittivity,
                              bool perfect_conductor,
                              bool horizontal,
                              double theta_i_rad) {
    if (perfect_conductor) return 1.0;
    const double cosine = std::cos(theta_i_rad);
    const double sine = std::sin(theta_i_rad);
    const std::complex<double> root = std::sqrt(permittivity - sine * sine);
    const std::complex<double> gamma =
        horizontal ? (cosine - root) / (cosine + root)
                   : (permittivity * cosine - root) / (permittivity * cosine + root);
    return std::norm(gamma);
  }

  double sionna_backscatter_pattern(const ReferenceDiffuse& diffuse, double theta_i_rad) {
    // The general form with k_s = -k_i, in long double from theta_i itself, so that
    // 1 + k_r . k_s = 2 cos^2(theta_i) keeps its relative precision near grazing.
    using L = long double;
    const L theta = theta_i_rad;
    const L sine = std::sin(theta), cosine = std::cos(theta);
    const L incident[3] = {sine, 0.0L, -cosine};
    const L normal[3] = {0.0L, 0.0L, 1.0L};
    const L scattered[3] = {-incident[0], -incident[1], -incident[2]};
    const L cos_scattered = scattered[2];
    if (diffuse.pattern == ReferencePattern::lambertian)
      return static_cast<double>(cos_scattered / std::numbers::pi_v<L>);
    const L incidence_dot_normal = incident[2] * normal[2];
    L forward_dot = 0.0L, backward_dot = 0.0L;
    for (int j = 0; j < 3; ++j) {
      const L specular = incident[j] - 2.0L * incidence_dot_normal * normal[j];
      forward_dot += specular * scattered[j];
      backward_dot += incident[j] * scattered[j];
    }
    const L forward = std::pow(0.5L * (1.0L + forward_dot), diffuse.alpha_r);
    const L forward_norm = sionna_lobe_normalization(diffuse.alpha_r, theta_i_rad);
    if (diffuse.pattern == ReferencePattern::directive)
      return static_cast<double>(forward / forward_norm);
    const L backward = std::pow(0.5L * (1.0L - backward_dot), diffuse.alpha_i);
    const L lambda = diffuse.lambda_r;
    return static_cast<double>(
        (lambda * forward + (1.0L - lambda) * backward) /
        (lambda * forward_norm +
         (1.0L - lambda) * sionna_lobe_normalization(diffuse.alpha_i, theta_i_rad)));
  }

  double sionna_backscatter_sigma0(const ReferenceDiffuse& diffuse,
                                   double reflectivity,
                                   double theta_i_rad) {
    const double s = diffuse.scattering_coefficient;
    return static_cast<double>(4.0L * std::numbers::pi_v<long double> * s * s * reflectivity *
                               std::cos(static_cast<long double>(theta_i_rad)) *
                               sionna_backscatter_pattern(diffuse, theta_i_rad));
  }

  double hemisphere_integral(const std::function<double(const Direction&)>& g,
                             int theta_nodes,
                             int phi_nodes) {
    std::vector<double> nodes, weights;
    gauss_legendre(theta_nodes, nodes, weights);
    const double half = 0.25 * std::numbers::pi;  // theta in [0, pi/2]: center and half width
    long double total = 0.0L;
    for (int i = 0; i < theta_nodes; ++i) {
      const double theta = half + half * nodes[i];
      const double sine = std::sin(theta);
      long double ring = 0.0L;
      for (int j = 0; j < phi_nodes; ++j) {
        const double phi = 2.0 * std::numbers::pi * j / phi_nodes;
        ring += g({sine * std::cos(phi), sine * std::sin(phi), std::cos(theta)});
      }
      total +=
          weights[i] * half * sine * ring * (2.0L * std::numbers::pi_v<long double> / phi_nodes);
    }
    return static_cast<double>(total);
  }

}  // namespace curf::complex_scene::reference
