// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Constants of the sea-clutter sigma0 model: the Kudryavtsev et al. (2003, "KHCC")
 * physics engine with the K05 tilt band, its calibration to the empirical mean, and the layout
 * of the GPU tables.
 */
#pragma once
#include <curf/core/constants.hpp>

namespace curf::sea_clutter {
  inline constexpr double kTwoPi = 2.0 * curf::kPi;
  inline constexpr double kDegree_rad = curf::kPi / 180.0;

  // |R(0)|^2, Fresnel for eps = 81. The wind and the short-wave spectrum's constants, its
  // breaking source included, are the shared core ones
  // (curf/simulation/environment/sea_surface/short_wave_spectrum.hpp).
  inline constexpr double kSpecularReflectivity = 0.64;

  // Bragg scattering coefficients for eps = 81 (KHCC eqs. 3-4, after Plant 1986).
  inline constexpr double kBraggCoefficientTerm = 0.111;

  // The tilt and specular band is k < d k_r (K05). The Bragg band starts there, so Bragg
  // scattering needs sin(theta_l) >= d / 2, the cutoff sine.
  inline constexpr double kTiltBandRatio = 0.25;
  inline constexpr double kBraggCutoffSine = 0.5 * kTiltBandRatio;

  // Breaking (KHCC eqs. 55-60): c_q, the breaker-zone slope variance s_wb^2, its side
  // reflection eps_wb and the breaker tilt theta_wb. q is q_T of eqs. (56)-(57), unscaled.
  inline constexpr double kBreakingCq = 10.5;
  inline constexpr double kBreakerSlopeVariance = 0.19;
  inline constexpr double kBreakerSideReflection = 0.005;
  inline constexpr double kBreakerTilt_rad = 0.05;
  // k_wb = min(0.1 k_r, 2 pi / 0.15); the breaking integrals run over k_wb / 100 <= k <= k_wb.
  inline constexpr double kBreakingRadarRatio = 0.1;
  inline constexpr double kBreakingLowerRatio = 0.01;

  // The relaxation forcing d ln B / d ln k is a central difference with this step in ln k.
  inline constexpr double kRelaxationLogStep = 1e-4;

  // Calibration to the empirical mean. Below the lowest valid incidence the log of the uniform
  // ratio blends to 0 at this incidence, where the physics takes over alone. The calibrated means
  // are split into a polarized and a non-polarized part only where the polarized part is at least
  // this share of the physics mean and of the calibrated mean less the non-polarized part (each
  // polarization at C band, VV at X band).
  inline constexpr double kSpecularBlendIncidence_deg = 10.0;
  inline constexpr double kPolarizedShare = 0.1;

  // Breaking is calibrated at C band only: an X-band build computes C band's breaking level and
  // per-node breaking factor at this frequency (Sentinel-1 and Radarsat-2, the C band of the
  // decomposition's source data) and carries them to X.
  inline constexpr double kBreakingCalibrationFrequency_hz = 5.405e9;

  // Table grid: incidence nodes i * 89 deg / (count - 1), azimuth nodes j * 360 deg / count.
  // The 0.1 deg incidence step resolves the low-wind specular term and puts every kink of the
  // calibration (10, 18, 20, 43, 45 and 65 deg) on a node; the 2 deg azimuth step meets the
  // derived 3 deg bound of the table resolution.
  inline constexpr double kMaxIncidence_deg = 89.0;
  inline constexpr double kMaxIncidence_rad = kMaxIncidence_deg * kDegree_rad;
  inline constexpr int kIncidenceCount = 891;
  inline constexpr int kAzimuthCount = 180;
}  // namespace curf::sea_clutter
