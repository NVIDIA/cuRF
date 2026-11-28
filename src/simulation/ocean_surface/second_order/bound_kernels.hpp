// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Deep-water second-order interaction kernels B+ and B- (Sharma and Dean 1981 in the
 * deep-water limit, as written by Forristall 2000), shared by the host and the GPU gather.
 *
 * With R = |k| (deep water), s = sqrt(|k_m|), r = sqrt(|k_n|):
 *   K+ = [D+ - (k_m.k_n - |k_m||k_n|)] / sqrt(|k_m||k_n|) + |k_m| + |k_n|,
 *   D+ = 2 (s + r)^2 (k_m.k_n - |k_m||k_n|) / ((s + r)^2 - |k_m + k_n|),
 *   K- = [D- - (k_m.k_n + |k_m||k_n|)] / sqrt(|k_m||k_n|) + |k_m| + |k_n|,
 *   D- = 2 (s - r)^2 (k_m.k_n + |k_m||k_n|) / ((s - r)^2 - |k_m - k_n|),
 * and B+- = K+- / 4, so one wave of amplitude a gives eta2 = 0.5 k a^2 cos(2 psi).
 * Collinear limits (Longuet-Higgins 1963): B+ = (k_m + k_n) / 4, B- = -|k_m - k_n| / 4.
 */
#pragma once

#include <math.h>

#include "sampling/host_device.hpp"

namespace curf::ocean_surface {

  struct WaveVector {
    double x_rad_m;
    double y_rad_m;
    double magnitude_rad_m;  // hypot(x, y)
    double root;             // sqrt(magnitude)
  };

  CURF_OCEAN_HD inline WaveVector make_wave_vector(double kx_rad_m, double ky_rad_m) {
    const double magnitude_rad_m = ::hypot(kx_rad_m, ky_rad_m);
    return {kx_rad_m, ky_rad_m, magnitude_rad_m, ::sqrt(magnitude_rad_m)};
  }

  // k_m.k_n - |k_m||k_n| and k_m.k_n + |k_m||k_n|. The one that cancels near (anti)parallel
  // pairs is formed from the cross product: k_m.k_n -+ |k_m||k_n| = -+cross^2 / (|k_m||k_n| +-
  // dot).
  struct DirectionalProducts {
    double dot_minus_product;  // <= 0
    double dot_plus_product;   // >= 0
  };

  CURF_OCEAN_HD inline DirectionalProducts directional_products(const WaveVector& m,
                                                                const WaveVector& n) {
    const double dot = m.x_rad_m * n.x_rad_m + m.y_rad_m * n.y_rad_m;
    const double product = m.magnitude_rad_m * n.magnitude_rad_m;
    const double cross = m.x_rad_m * n.y_rad_m - m.y_rad_m * n.x_rad_m;
    if (dot >= 0.0) return {-(cross * cross) / (product + dot), dot + product};
    return {dot - product, (cross * cross) / (product - dot)};
  }

  // B+(k_m, k_n), from D+ - M = M ((s + r)^2 + |k_m + k_n|) / ((s + r)^2 - |k_m + k_n|) with
  // M = k_m.k_n - |k_m||k_n|. The denominator is at least 2 s r, so it never vanishes.
  // 0 when either wavevector is zero.
  CURF_OCEAN_HD inline double sum_kernel_of(const WaveVector& m, const WaveVector& n) {
    if (m.magnitude_rad_m == 0.0 || n.magnitude_rad_m == 0.0) return 0.0;
    const DirectionalProducts products = directional_products(m, n);
    const double root_product = ::sqrt(m.magnitude_rad_m * n.magnitude_rad_m);
    const double root_sum = m.root + n.root;
    const double root_sum_squared = root_sum * root_sum;
    const double sum_magnitude = ::hypot(m.x_rad_m + n.x_rad_m, m.y_rad_m + n.y_rad_m);
    const double interaction = products.dot_minus_product * (root_sum_squared + sum_magnitude) /
                               ((root_sum_squared - sum_magnitude) * root_product);
    return 0.25 * (interaction + (m.magnitude_rad_m + n.magnitude_rad_m));
  }

  // B-(k_m, k_n), from D- - P = P ((s - r)^2 + |k_m - k_n|) / ((s - r)^2 - |k_m - k_n|) with
  // P = k_m.k_n + |k_m||k_n|. (s - r)^2 < |k_m - k_n| unless k_m = k_n, where D- -> 0 and
  // B- = 0 exactly (no deep-water set-up). s - r = (|k_m| - |k_n|) / (s + r) avoids
  // cancellation. 0 when either wavevector is zero.
  CURF_OCEAN_HD inline double difference_kernel_of(const WaveVector& m, const WaveVector& n) {
    if (m.magnitude_rad_m == 0.0 || n.magnitude_rad_m == 0.0) return 0.0;
    if (m.x_rad_m == n.x_rad_m && m.y_rad_m == n.y_rad_m) return 0.0;
    const DirectionalProducts products = directional_products(m, n);
    const double root_product = ::sqrt(m.magnitude_rad_m * n.magnitude_rad_m);
    const double root_difference = (m.magnitude_rad_m - n.magnitude_rad_m) / (m.root + n.root);
    const double root_difference_squared = root_difference * root_difference;
    const double difference_magnitude = ::hypot(m.x_rad_m - n.x_rad_m, m.y_rad_m - n.y_rad_m);
    const double interaction = products.dot_plus_product *
                               (root_difference_squared + difference_magnitude) /
                               ((root_difference_squared - difference_magnitude) * root_product);
    return 0.25 * (interaction + (m.magnitude_rad_m + n.magnitude_rad_m));
  }

}  // namespace curf::ocean_surface
