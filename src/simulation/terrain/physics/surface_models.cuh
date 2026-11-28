// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The land surface models of the sigma0 table build, in device FP64: the Dobson et al.
 * (1985) soil permittivity, the half-space Fresnel reflectivities, the Oh, Sarabandi and Ulaby
 * (1992) bare-surface model and the Attema and Ulaby (1978) water-cloud model over it.
 */
#pragma once

#include "physics/sigma0_tables.hpp"

namespace curf::terrain {
  namespace models {
    struct Complex64 {
      double re;
      double im;
    };

    __device__ inline Complex64 operator+(Complex64 a, Complex64 b) {
      return {a.re + b.re, a.im + b.im};
    }

    __device__ inline Complex64 operator-(Complex64 a, Complex64 b) {
      return {a.re - b.re, a.im - b.im};
    }

    __device__ inline Complex64 scaled(Complex64 a, double factor) {
      return {a.re * factor, a.im * factor};
    }

    __device__ inline double norm(Complex64 a) { return a.re * a.re + a.im * a.im; }

    // The principal square root.
    __device__ inline Complex64 complex_sqrt(Complex64 z) {
      const double modulus = hypot(z.re, z.im);
      if (z.re >= 0.0) {
        const double half = sqrt(0.5 * (modulus + z.re));
        return {half, z.im / (2.0 * half)};
      }
      const double half = sqrt(0.5 * (modulus - z.re));
      return {fabs(z.im) / (2.0 * half), copysign(half, z.im)};
    }

    // ---- Dobson et al. (1985) semi-empirical soil permittivity ----
    // Loam (sand 0.40, clay 0.20), bulk density 1.4 g/cm^3, specific density 2.66 g/cm^3, 20 C:
    //   eps'^a = 1 + (rho_b / rho_s)(eps_s^a - 1) + mv^b1 eps'_fw^a - mv,  eps'' = mv^(b2 / a)
    //   eps''_fw, a = 0.65, eps_s = (1.01 + 0.44 rho_s)^2 - 0.062, b1 = 1.2748 - 0.519 S - 0.152
    //   C, b2 = 1.33797 - 0.603 S - 0.166 C, sigma_eff = -1.645 + 1.939 rho_b - 2.25622 S + 1.594
    //   C,
    // with the Debye free water eps'_fw = eps_inf + (eps_w0 - eps_inf) / (1 + (2 pi f tau)^2),
    // eps''_fw = 2 pi f tau (eps_w0 - eps_inf) / (1 + (2 pi f tau)^2)
    //            + sigma_eff (rho_s - rho_b) / (2 pi eps0 f rho_s mv),
    // eps_inf = 4.9 and Stogryn's eps_w0(T) and 2 pi tau(T) (Ulaby and Long 2014, eq. 4.68).
    inline constexpr double kSand = 0.40;
    inline constexpr double kClay = 0.20;
    inline constexpr double kBulkDensity = 1.4;       // g/cm^3
    inline constexpr double kSpecificDensity = 2.66;  // g/cm^3
    inline constexpr double kSoilTemperature_c = 20.0;
    inline constexpr double kDobsonAlpha = 0.65;
    inline constexpr double kWaterHighFrequencyPermittivity = 4.9;
    inline constexpr double kVacuumPermittivity_f_per_m = 8.8541878128e-12;  // CODATA 2018

    // eps' + j eps'' (positive imaginary part).
    __device__ inline Complex64 dobson_permittivity(double moisture, double frequency_hz) {
      const double t = kSoilTemperature_c;
      const double static_water = 88.045 - 0.4147 * t + 6.295e-4 * t * t + 1.075e-5 * t * t * t;
      const double two_pi_relaxation_s =
          1.1109e-10 - 3.824e-12 * t + 6.938e-14 * t * t - 5.096e-16 * t * t * t;
      const double beta_real = 1.2748 - 0.519 * kSand - 0.152 * kClay;
      const double beta_imag = 1.33797 - 0.603 * kSand - 0.166 * kClay;
      const double conductivity_s_per_m =
          -1.645 + 1.939 * kBulkDensity - 2.25622 * kSand + 1.594 * kClay;
      const double solid = pow(1.01 + 0.44 * kSpecificDensity, 2.0) - 0.062;

      const double x = frequency_hz * two_pi_relaxation_s;
      const double eps_inf = kWaterHighFrequencyPermittivity;
      const double water_real = eps_inf + (static_water - eps_inf) / (1.0 + x * x);
      const double water_imag =
          x * (static_water - eps_inf) / (1.0 + x * x) +
          conductivity_s_per_m / (2.0 * kPi * kVacuumPermittivity_f_per_m * frequency_hz) *
              (kSpecificDensity - kBulkDensity) / (kSpecificDensity * moisture);
      const double ratio = kBulkDensity / kSpecificDensity;
      const double real_a = 1.0 + ratio * (pow(solid, kDobsonAlpha) - 1.0) +
                            pow(moisture, beta_real) * pow(water_real, kDobsonAlpha) - moisture;
      return {pow(real_a, 1.0 / kDobsonAlpha),
              pow(moisture, beta_imag / kDobsonAlpha) * water_imag};
    }

    // Dobson's free-water term alone, eps'_fw + j eps''_fw without the conductivity: Debye fresh
    // water at 20 C (positive imaginary part), the same expressions as dobson_permittivity.
    __device__ inline Complex64 debye_water_permittivity(double frequency_hz) {
      const double t = kSoilTemperature_c;
      const double static_water = 88.045 - 0.4147 * t + 6.295e-4 * t * t + 1.075e-5 * t * t * t;
      const double two_pi_relaxation_s =
          1.1109e-10 - 3.824e-12 * t + 6.938e-14 * t * t - 5.096e-16 * t * t * t;
      const double x = frequency_hz * two_pi_relaxation_s;
      const double eps_inf = kWaterHighFrequencyPermittivity;
      return {eps_inf + (static_water - eps_inf) / (1.0 + x * x),
              x * (static_water - eps_inf) / (1.0 + x * x)};
    }

    // ---- Fresnel reflectivities of a half space (mu_r = 1) ----

    struct Reflectivities {
      double vertical;
      double horizontal;
    };

    // |R_v|^2 and |R_h|^2 at incidence theta: R_v = (eps cos - root) / (eps cos + root),
    // R_h = (cos - root) / (cos + root), root = sqrt(eps - sin^2).
    __device__ inline Reflectivities fresnel(Complex64 eps, double incidence_rad) {
      const double cosine = cos(incidence_rad);
      const double sine = sin(incidence_rad);
      const Complex64 root = complex_sqrt({eps.re - sine * sine, eps.im});
      const Complex64 vertical = scaled(eps, cosine);
      const Complex64 horizontal{cosine, 0.0};
      return {norm(vertical - root) / norm(vertical + root),
              norm(horizontal - root) / norm(horizontal + root)};
    }

    // Gamma0 = |(1 - sqrt eps) / (1 + sqrt eps)|^2.
    __device__ inline double nadir_reflectivity(Complex64 eps) {
      const Complex64 root = complex_sqrt(eps);
      const Complex64 one{1.0, 0.0};
      return norm(one - root) / norm(one + root);
    }

    // ---- Oh, Sarabandi and Ulaby (1992) ----
    // p = [1 - (2 theta / pi)^(1 / (3 Gamma0)) e^(-ks)]^2,
    // sigma_vv = 0.7 [1 - e^(-0.65 (ks)^1.8)] cos^3(theta) (Gamma_v + Gamma_h) / sqrt(p),
    // sigma_hh = p sigma_vv. The correlation length does not enter.
    __device__ inline double oh1992(Complex64 eps, double ks, double incidence_rad, Pol pol) {
      const double gamma0 = nadir_reflectivity(eps);
      const Reflectivities gamma = fresnel(eps, incidence_rad);
      const double ratio = 1.0 - pow(2.0 * incidence_rad / kPi, 1.0 / (3.0 * gamma0)) * exp(-ks);
      const double p = ratio * ratio;
      const double cosine = cos(incidence_rad);
      const double vv = 0.7 * (1.0 - exp(-0.65 * pow(ks, 1.8))) * cosine * cosine * cosine *
                        (gamma.vertical + gamma.horizontal) / sqrt(p);
      return pol == Pol::hh ? p * vv : vv;
    }

    // ---- Water-cloud model (Attema and Ulaby 1978) ----
    // sigma0 = A V cos(theta) (1 - tau^2) + tau^2 sigma0_soil, tau^2 = exp(-2 B V / cos theta),
    // at the class's nominal NDVI V (grass 0.65, crop and shrub 0.75). B = 0.5513 at both bands
    // (Baghdadi et al. 2017 at C; B_X = B_C). A: fitted per class and polarization at X,
    // Baghdadi's 0.0950 at C.
    struct WaterCloud {
      double a;
      double b;
      double v;
    };

    inline constexpr double kWaterCloudB = 0.5513;
    inline constexpr double kWaterCloudA_C = 0.0950;
    inline constexpr double kGrassNdvi = 0.65;
    inline constexpr double kCropNdvi = 0.75;  // also shrub
    inline constexpr double kGrassA_X_HH = 0.08774069747944917;
    inline constexpr double kGrassA_X_VV = 0.03029646161208866;
    inline constexpr double kCropA_X_HH = 0.19045103785287962;
    inline constexpr double kCropA_X_VV = 0.20083315545646419;

    // surface 1 grass, 2 crop, 3 shrub.
    __host__ __device__ constexpr WaterCloud water_cloud(int surface, Band band, Pol pol) {
      const bool grass = surface == 1;
      double a = kWaterCloudA_C;
      if (band == Band::x) {
        if (grass)
          a = pol == Pol::hh ? kGrassA_X_HH : kGrassA_X_VV;
        else
          a = pol == Pol::hh ? kCropA_X_HH : kCropA_X_VV;
      }
      return {a, kWaterCloudB, grass ? kGrassNdvi : kCropNdvi};
    }

    __device__ inline double water_cloud_sigma0(const WaterCloud& cloud,
                                                double incidence_rad,
                                                double soil_sigma0) {
      const double cosine = cos(incidence_rad);
      const double two_way = exp(-2.0 * cloud.b * cloud.v / cosine);
      return cloud.a * cloud.v * cosine * (1.0 - two_way) + two_way * soil_sigma0;
    }
  }  // namespace models
}  // namespace curf::terrain
