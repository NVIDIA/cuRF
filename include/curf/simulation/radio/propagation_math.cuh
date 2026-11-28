// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Shared propagation geometry, aperture and array steering arithmetic.
 *
 * Host/device helpers used by every synthesis, imaging and beamforming path;
 * phase reduction and vector sums come from core math.
 */
#pragma once
#include <cmath>
#include <curf/coordinates/math.hpp>
#include <curf/coordinates/relationships.hpp>

#if defined(__CUDACC__)
#define CURF_PROPAGATION_HD __host__ __device__
#else
#define CURF_PROPAGATION_HD
#endif
namespace curf::radio::propagation {
  /** Apply the receive aperture lambda/sqrt(4*pi), lambda = c/fc, to a voltage.
   * The radar equation's two-leg field is sqrt(Pt/L) * with_aperture(gain, fc)
   * / (4*pi*Rt*Rr) times the target's sqrt(RCS) and complex coefficient.
   */
  CURF_PROPAGATION_HD inline double with_aperture(double voltage, double carrier_hz) {
    return voltage * kSpeedOfLight / carrier_hz / sqrt(4 * kPi);
  }

  CURF_PROPAGATION_HD inline double
  steering_cycles_from_inverse_wavelength(double inverse_wavelength, Vec3 look, Vec3 offset) {
    return inverse_wavelength * dot(look, offset);
  }

  /** Plane-wave phase in cycles of an element at offset r for unit look
   * direction u: carrier_hz/c * u.r. A received field has phase
   * exp(+i*2*pi*cycles); a dechirped (LO * conj(RX)) signal has the conjugate.
   */
  CURF_PROPAGATION_HD inline double steering_cycles(double carrier_hz, Vec3 look, Vec3 offset) {
    return steering_cycles_from_inverse_wavelength(carrier_hz / kSpeedOfLight, look, offset);
  }
}  // namespace curf::radio::propagation
#undef CURF_PROPAGATION_HD
