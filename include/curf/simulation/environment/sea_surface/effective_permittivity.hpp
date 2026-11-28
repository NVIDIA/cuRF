// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Effective permittivities of a bubbly sea surface and of foam by the Maxwell Garnett
 * mixing rule: air bubbles of void fraction beta in sea water, and sea-water
 * films of fraction 1 - beta_foam in air. Shared by sea clutter and complex_scene.
 */
#pragma once

#include <math.h>

#include <curf/core/host_device.hpp>
#include <curf/core/types.hpp>

namespace curf::sea_surface {

  /** The largest near-surface void fraction: random close packing of bubbles. */
  inline constexpr double kBubbleVoidFractionMax = 0.64;

  /**
   * Complex arithmetic that rounds alike on the host and the device: every product is a single
   * rounded multiply that the device compiler never fuses into an FMA. Near eps = 1 (dense
   * bubbles) |eps - 1| amplifies one rounding of eps by 1 / |eps - 1|, so a fused and an unfused
   * build would otherwise disagree well above the last bit. Host TUs that include this header
   * build with -ffp-contract=off (an FMA-capable host compiler could fuse them too).
   */
  namespace complex_math {

    /** first * second, never fused into an FMA on the device. */
    CURF_HOST_DEVICE inline double product(double first, double second) {
#if defined(__CUDA_ARCH__)
      return __dmul_rn(first, second);
#else
      return first * second;
#endif
    }

    /** value * factor. */
    CURF_HOST_DEVICE inline c128 scale(c128 value, double factor) {
      return {product(value.real(), factor), product(value.imag(), factor)};
    }

    /** first * second. */
    CURF_HOST_DEVICE inline c128 multiply(c128 first, c128 second) {
      return {product(first.real(), second.real()) - product(first.imag(), second.imag()),
              product(first.real(), second.imag()) + product(first.imag(), second.real())};
    }

    /** |value|^2. */
    CURF_HOST_DEVICE inline double squared_magnitude(c128 value) {
      return product(value.real(), value.real()) + product(value.imag(), value.imag());
    }

    /** numerator / denominator, without overflow scaling. */
    CURF_HOST_DEVICE inline c128 divide(c128 numerator, c128 denominator) {
      const double magnitude = squared_magnitude(denominator);
      return {(product(numerator.real(), denominator.real()) +
               product(numerator.imag(), denominator.imag())) /
                  magnitude,
              (product(numerator.imag(), denominator.real()) -
               product(numerator.real(), denominator.imag())) /
                  magnitude};
    }

    /** The principal root (Re >= 0, Im with the sign of the argument's), from sqrt only. */
    CURF_HOST_DEVICE inline c128 square_root(c128 value) {
      const double x = value.real();
      const double y = value.imag();
      if (x == 0.0 && y == 0.0) return {0.0, y};
      const double modulus = ::sqrt(squared_magnitude(value));
      if (x >= 0.0) {
        const double root = ::sqrt(0.5 * (modulus + x));
        return {root, y / (2.0 * root)};
      }
      const double root = ::sqrt(0.5 * (modulus - x));
      return {::fabs(y) / (2.0 * root), ::copysign(root, y)};
    }

  }  // namespace complex_math

  /**
   * eps_h (1 + 2 f c) / (1 - f c), c = (eps_i - eps_h) / (eps_i + 2 eps_h): spherical inclusions
   * of permittivity eps_i at volume fraction f in a host eps_h.
   */
  CURF_HOST_DEVICE inline c128 maxwell_garnett_permittivity(c128 host,
                                                            c128 inclusion,
                                                            double fraction) {
    using namespace complex_math;
    const c128 contrast = divide(inclusion - host, inclusion + scale(host, 2.0));
    const c128 weighted = scale(contrast, fraction);
    return divide(multiply(host, 1.0 + scale(weighted, 2.0)), 1.0 - weighted);
  }

  /**
   * Sea water eps_MW with air bubbles of void fraction beta; water itself, bitwise, at beta = 0.
   */
  CURF_HOST_DEVICE inline c128 bubbly_water_permittivity(c128 water, double void_fraction) {
    if (void_fraction == 0.0) return water;
    return maxwell_garnett_permittivity(water, c128{1.0, 0.0}, void_fraction);
  }

  /** Foam of void fraction beta_foam: water inclusions at 1 - beta_foam in air. */
  CURF_HOST_DEVICE inline c128 foam_permittivity(c128 water, double foam_void_fraction) {
    return maxwell_garnett_permittivity(c128{1.0, 0.0}, water, 1.0 - foam_void_fraction);
  }

}  // namespace curf::sea_surface
