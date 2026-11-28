// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Free-space direct-path (TX straight to RX) voltage law for PD and FMCW.
 *
 * Host/device helper for the one-leg link. The caller supplies the antenna
 * voltage product from the two antenna models and applies its own carrier
 * phase or dechirp law.
 */
#pragma once
#include <cmath>
#include <curf/coordinates/math.hpp>

#if defined(__CUDACC__)
#define CURF_DIRECT_HD __host__ __device__
#else
#define CURF_DIRECT_HD
#endif
namespace curf::radio::direct {
  /** Receiver-input field in sqrt(W) from Friis: sqrt(Pt/L) * lambda /
   * (4*pi*R) times the signed antenna voltage product, so the power is
   * Pt/L * (lambda/(4*pi*R))^2 * |gain|^2. loss is a power ratio and range_m
   * must be positive.
   */
  CURF_DIRECT_HD inline double field_voltage(double power_w,
                                             double loss,
                                             double carrier_hz,
                                             double range_m,
                                             double antenna_voltage) {
    return sqrt(power_w / loss) * (kSpeedOfLight / carrier_hz) / (4 * kPi * range_m) *
           antenna_voltage;
  }
}  // namespace curf::radio::direct
#undef CURF_DIRECT_HD
