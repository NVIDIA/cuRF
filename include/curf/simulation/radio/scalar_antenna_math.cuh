// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Scalar antenna rotations and signed voltage pattern laws.
 *
 * Host/device helpers shared by the built-in antenna and the per-carrier
 * antenna step: quaternion rotations, the front-hemisphere cut and signed
 * sinc sidelobes.
 */
#pragma once
#include <cmath>
#include <curf/coordinates/math.hpp>
#include <curf/simulation/radio/definitions.hpp>
#if defined(__CUDACC__)
#define CURF_RADIO_HD __host__ __device__
#else
#define CURF_RADIO_HD
#endif
namespace curf::radio::scalar {
  using Vec = Vec3;
  using curf::cross;
  using curf::dot;
  using curf::subtract;
  /** Unit active rotation [w,x,y,z], from local coordinates to parent axes. */
  struct Quat {
    double w, x, y, z;
  };

  /** Hamilton product p*m (body-to-scene times pattern-to-body), renormalized
   * to remove roundoff. Both inputs must be finite unit quaternions.
   */
  CURF_RADIO_HD inline Quat compose(Quat p, Quat m) {
    Quat q{p.w * m.w - p.x * m.x - p.y * m.y - p.z * m.z,
           p.w * m.x + p.x * m.w + p.y * m.z - p.z * m.y,
           p.w * m.y - p.x * m.z + p.y * m.w + p.z * m.x,
           p.w * m.z + p.x * m.y - p.y * m.x + p.z * m.w};
    const double inverse_norm = 1 / sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    q.w *= inverse_norm;
    q.x *= inverse_norm;
    q.y *= inverse_norm;
    q.z *= inverse_norm;
    return q;
  }

  /** Rotate v by unit quaternion q: v + 2w(u x v) + 2u x (u x v), u = (x,y,z). */
  CURF_RADIO_HD inline Vec rotate(Quat q, Vec v) {
    const Vec axis{q.x, q.y, q.z};
    const Vec a = cross(axis, v), b = cross(axis, a);
    return {v.x + 2 * (q.w * a.x + b.x), v.y + 2 * (q.w * a.y + b.y), v.z + 2 * (q.w * a.z + b.z)};
  }

  /** H and V unit vectors of a direction, as IAntennaPattern::field uses them. */
  struct Polarization {
    Vec h, v;
  };

  /** H = normalize(z x d), or +y at a pole, and V = d x H, for a unit d. */
  CURF_RADIO_HD inline Polarization polarization_basis(Vec direction) {
    const double transverse = hypot(direction.x, direction.y);
    const Vec h = transverse == 0 ? Vec{0, 1, 0}
                                  : Vec{-direction.y / transverse, direction.x / transverse, 0};
    return {h, cross(direction, h)};
  }

  /** sin(pi*x)/(pi*x), including exact zero at nonzero integer sidelobes. */
  CURF_RADIO_HD inline double sinc_pi(double x) {
    if (x == 0) return 1;
    if (x == nearbyint(x)) return 0;
#if defined(__CUDA_ARCH__)
    return sinpi(x) / kPi / x;
#else
    return sin(kPi * x) / kPi / x;
#endif
  }

  /** Signed voltage response toward a pattern-frame direction. Isotropic
   * patterns have no hemisphere cut; analytic ones are zero for local x <= 0.
   * Gaussian: peak*exp(-2*ln(2)*((az/wa)^2 + (el/we)^2)) with full half-power
   * widths. Sinc uses first-null widths; cos_n exponents apply to voltage.
   * A negative sidelobe is a phase reversal: callers must keep the sign.
   */
  CURF_RADIO_HD inline double voltage(ScalarPatternFamily family,
                                      double peak,
                                      double az_width,
                                      double el_width,
                                      Vec direction) {
    if (peak == 0) return 0;
    if (family == ScalarPatternFamily::isotropic) return peak;
    if (direction.x <= 0) return 0;
    const double az = atan2(direction.y, direction.x),
                 el = atan2(direction.z, hypot(direction.x, direction.y));
    double shape = 1;
    if (family == ScalarPatternFamily::gaussian) {
      const double az_ratio = az / az_width, el_ratio = el / el_width;
      shape = exp(-2 * ::log(2.0) * (az_ratio * az_ratio + el_ratio * el_ratio));
    } else if (family == ScalarPatternFamily::sinc) {
      shape = sinc_pi(az / az_width) * sinc_pi(el / el_width);
    } else {
      shape = pow(cos(az), az_width) * pow(cos(el), el_width);
    }
    return peak * shape;
  }
}  // namespace curf::radio::scalar
#undef CURF_RADIO_HD
