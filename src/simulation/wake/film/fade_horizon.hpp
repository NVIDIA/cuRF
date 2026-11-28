// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The dark wake's fade age T_D: the age after which the film's Bragg contrast stays below
 * a threshold. Host FP64 at reservation, from the shared core Kudryavtsev short-wave spectrum
 * (the one sea clutter's sigma0 tables use) with the Marangoni damping of the film.
 */
#pragma once

#include "film/film_physics.hpp"

namespace curf::wake::film {

  // 10 log10(B_K,clean / B_K,damped) at the Bragg wavenumber of a band (X 9.65 GHz or C 5.405
  // GHz) at 30 degrees incidence, along the wind, for a film of modulus |E| (N/m) under the
  // wind U10 (m/s). 0 when the two are equal (E = 0, or no wind), +inf when the film removes
  // the Bragg wave.
  double bragg_contrast_db(double wind_speed_mps, double modulus_n_m, bool x_band);

  // T_D: the age after which max over the X- and C-band Bragg wavenumbers of |contrast| at the
  // straight-track centerline film M_f(a) / (sqrt(2 pi) sigma(a)) stays below threshold_db.
  // Ages on 241 log-spaced nodes in [1, 1e6] s, then 50 bisections in ln a; 0 when no node
  // reaches the threshold, +inf when the last one does (a threshold of 0 never fades).
  double fade_age_s(const Width& width,
                    const Contents& contents,
                    double wind_speed_mps,
                    double threshold_db);

}  // namespace curf::wake::film
