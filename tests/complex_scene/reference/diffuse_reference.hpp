// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Test reference for diffuse scattering: Sionna RT's effective-roughness formulas
 *        written out directly, independently of po/diffuse_math.hpp, plus hemisphere
 *        quadrature.
 *
 * Sionna RT, "Diffuse Reflection": f_s is normalized so that its integral over the outgoing
 * hemisphere (sin(theta_s) d theta_s d phi_s) is 1; the scattered field is proportional to
 * S Gamma sqrt(f_s cos(theta_i) dA), so the bistatic RCS of an area dA is
 * 4 pi S^2 |Gamma|^2 cos(theta_i) f_s dA. The normalizations use explicit binomials and
 * sums, not the recurrences of the plug-in.
 */
#pragma once

#include <array>
#include <complex>
#include <functional>

namespace curf::complex_scene::reference {

  using Direction = std::array<double, 3>;

  enum class ReferencePattern { lambertian, directive, backscattering };

  struct ReferenceDiffuse {
    double scattering_coefficient;
    ReferencePattern pattern;
    int alpha_r;
    int alpha_i;
    double lambda_r;
  };

  // C(n, k), exactly as a long double product.
  long double binomial(int n, int k);

  // Sionna's F_alpha(theta_i) with explicit binomials.
  double sionna_lobe_normalization(int alpha, double theta_i_rad);

  // f_s(k_i, k_s) with k_i the incidence propagation direction, k_s the outgoing
  // direction and n the unit normal on the incidence side (all unit vectors).
  double sionna_pattern(const ReferenceDiffuse& diffuse,
                        const Direction& incident,
                        const Direction& scattered,
                        const Direction& normal);

  // |Gamma_h|^2 (hh) or |Gamma_v|^2 (vv) of a half space of relative permittivity eps
  // (exp(+j omega t), Im eps <= 0) at incidence angle theta_i; 1 for a perfect conductor.
  double fresnel_reflectivity(std::complex<double> permittivity,
                              bool perfect_conductor,
                              bool horizontal,
                              double theta_i_rad);

  // f_s(k_i, -k_i) at incidence angle theta_i, from the general form in long double.
  double sionna_backscatter_pattern(const ReferenceDiffuse& diffuse, double theta_i_rad);

  // Monostatic sigma0 = 4 pi S^2 |Gamma|^2 cos(theta_i) f_s(k_i, -k_i).
  double sionna_backscatter_sigma0(const ReferenceDiffuse& diffuse,
                                   double reflectivity,
                                   double theta_i_rad);

  // The integral of g over the hemisphere about +z (sin(theta) d theta d phi):
  // Gauss-Legendre in theta with theta_nodes nodes, the periodic trapezoid rule in phi.
  double hemisphere_integral(const std::function<double(const Direction&)>& g,
                             int theta_nodes,
                             int phi_nodes);

}  // namespace curf::complex_scene::reference
