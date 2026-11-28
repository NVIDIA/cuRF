// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The surface film's equation of state: the Langmuir-Szyszkowski isotherm, which turns a
 * surfactant surface excess Gamma into the film's dilational modulus |E| (purely elastic,
 * insoluble film). The wake model emits |E|; sea clutter and complex_scene damp with it.
 */
#pragma once

#include <curf/core/host_device.hpp>

namespace curf::sea_surface {

  /** Molar gas constant R. */
  inline constexpr double kGasConstant_J_per_mol_K = 8.314462618;
  /** The sea surface temperature of the film (15 C). */
  inline constexpr double kFilmTemperature_K = 288.15;
  /** Gamma_inf: 0.20 nm^2 per molecule, the close-packed area of C16-C18 amphiphiles. */
  inline constexpr double kFilmSaturationExcess_mol_m2 = 8.3027e-6;
  /** x = Gamma / Gamma_inf is capped below the isotherm's singularity at x = 1. */
  inline constexpr double kFilmCoverageCap = 0.99;
  /** R T Gamma_inf, about 19.89 mN/m: the modulus scale and the dilute limit E = Pi = R T Gamma. */
  inline constexpr double kFilmModulusScale_N_m =
      kGasConstant_J_per_mol_K * kFilmTemperature_K * kFilmSaturationExcess_mol_m2;

  /**
   * |E| = R T Gamma_inf x / (1 - x), x = Gamma / Gamma_inf clamped to [0, 0.99], N/m; NaN for
   * a NaN Gamma.
   */
  CURF_HOST_DEVICE inline double film_modulus_n_m(double surface_excess_mol_m2) {
    if (surface_excess_mol_m2 != surface_excess_mol_m2) return surface_excess_mol_m2;
    double coverage = surface_excess_mol_m2 / kFilmSaturationExcess_mol_m2;
    coverage = coverage > 0.0 ? coverage : 0.0;
    coverage = coverage < kFilmCoverageCap ? coverage : kFilmCoverageCap;
    return kFilmModulusScale_N_m * coverage / (1.0 - coverage);
  }

  /** The inverse below the cap: x = |E| / (R T Gamma_inf + |E|). */
  CURF_HOST_DEVICE inline double film_coverage(double modulus_n_m) {
    return modulus_n_m / (kFilmModulusScale_N_m + modulus_n_m);
  }

  /** The modulus at the coverage cap, the largest |E| the isotherm gives. */
  CURF_HOST_DEVICE inline double film_modulus_cap_n_m() {
    return kFilmModulusScale_N_m * kFilmCoverageCap / (1.0 - kFilmCoverageCap);
  }

}  // namespace curf::sea_surface
