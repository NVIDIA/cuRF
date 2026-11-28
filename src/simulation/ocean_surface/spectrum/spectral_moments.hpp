// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Band moments of the expected sea spectrum (spectrum.hpp), by quadrature on the GPU.
 *
 * The moments describe the wave field alone: deep water, omega^2 = g k, and no current.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <curf/core/status.hpp>

#include "spectrum/sea_inputs.hpp"

namespace curf::ocean_surface {

  // The order of the moments in the output, each an integral of Phi over k_lo <= |k| < k_hi
  // with theta measured from SeaParameters::direction_rad (along the wind).
  enum class SpectralMoment : int {
    slope_along = 0,        // k^2 cos^2 theta, 1
    slope_across = 1,       // k^2 sin^2 theta, 1
    velocity_along = 2,     // omega^2 cos^2 theta, m^2/s^2
    velocity_across = 3,    // omega^2 sin^2 theta, m^2/s^2
    velocity_vertical = 4,  // omega^2, m^2/s^2
    elevation = 5,          // 1, m^2
  };
  inline constexpr int kSpectralMomentCount = 6;

  // The constants of the expected spectrum that the device quadrature reads, resolved once
  // on the host from SeaParameters.
  struct MomentSpectrum {
    double variance_m2;      // A_gamma hs^2 / 16
    double peak_rad_s;       // omega_p
    double log_gamma;        // ln gamma
    double spreading_s_max;  // s_max
  };

  // The constants of parameters; jonswap_normalization runs here (host, at setup).
  MomentSpectrum moment_spectrum(const SeaParameters& parameters);

  // Writes the six moments over k_lo <= |k| < k_hi to out_device (f64 [6], on the current
  // device) in SpectralMoment order; zeros for an empty band. The band must be finite with
  // 0 <= k_lo <= k_hi (the caller checks it). One single-block kernel on stream, with a fixed
  // reduction order; no allocation, copy or synchronization.
  Status launch_spectral_moments(const MomentSpectrum& spectrum,
                                 double k_lo_rad_m,
                                 double k_hi_rad_m,
                                 double* out_device,
                                 cudaStream_t stream);

}  // namespace curf::ocean_surface
