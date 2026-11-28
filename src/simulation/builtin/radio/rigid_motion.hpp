// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Rigid-body rotation math for the kinematics models: Hamilton quaternions
 *        [w,x,y,z] (body to scene), elementary axis rotations and the angular
 *        velocity of yaw-pitch-roll (Z-Y-X) Euler rates.
 *
 * Conventions: body x toward the bow,
 * y to port, z up; a positive angle turns right-handed about its axis, so a
 * positive roll raises port and a positive pitch puts the bow down.
 */
#pragma once

#include <array>
#include <cmath>

#if defined(__CUDACC__)
#define CURF_RIGID_HD __host__ __device__
#else
#define CURF_RIGID_HD
#endif

namespace curf::scene::detail::rigid {
  using Vec3 = std::array<double, 3>;
  using Quat = std::array<double, 4>;  // [w, x, y, z]

  CURF_RIGID_HD inline Vec3 add(const Vec3& a, const Vec3& b) noexcept {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
  }
  CURF_RIGID_HD inline Vec3 scale(const Vec3& a, double s) noexcept {
    return {a[0] * s, a[1] * s, a[2] * s};
  }
  CURF_RIGID_HD inline Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
  }
  CURF_RIGID_HD inline double dot(const Vec3& a, const Vec3& b) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }

  // Hamilton product a b: the rotation b followed by a.
  CURF_RIGID_HD inline Quat multiply(const Quat& a, const Quat& b) noexcept {
    return {a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]};
  }
  CURF_RIGID_HD inline Quat conjugate(const Quat& q) noexcept {
    return {q[0], -q[1], -q[2], -q[3]};
  }

  // R(q) v for a unit quaternion: v + 2 w (u x v) + 2 u x (u x v), u = (x, y, z).
  CURF_RIGID_HD inline Vec3 rotate(const Quat& q, const Vec3& v) noexcept {
    const Vec3 u{q[1], q[2], q[3]};
    const Vec3 t = scale(cross(u, v), 2);
    return add(add(v, scale(t, q[0])), cross(u, t));
  }

  // Rotation by `angle` about unit axis 0 (x), 1 (y) or 2 (z).
  CURF_RIGID_HD inline Quat about_axis(int axis, double angle) noexcept {
    Quat q{std::cos(0.5 * angle), 0, 0, 0};
    q[1 + axis] = std::sin(0.5 * angle);
    return q;
  }

  // Yaw psi about z, then pitch theta about the yawed y, then roll phi about the
  // twice-turned x: q = q_z(psi) q_y(theta) q_x(phi).
  CURF_RIGID_HD inline Quat yaw_pitch_roll(double psi, double theta, double phi) noexcept {
    return multiply(multiply(about_axis(2, psi), about_axis(1, theta)), about_axis(0, phi));
  }

  // Angular velocity of q_z(psi) q_y(theta) q_x(phi), in the frame those angles
  // are measured from: psi' z + R_z(psi) theta' y + R_z(psi) R_y(theta) phi' x.
  CURF_RIGID_HD inline Vec3 euler_rate(double psi,
                                       double theta,
                                       double psi_rate,
                                       double theta_rate,
                                       double phi_rate) noexcept {
    const Quat yaw = about_axis(2, psi);
    const Vec3 pitch_axis = rotate(yaw, Vec3{0, 1, 0});
    const Vec3 roll_axis = rotate(multiply(yaw, about_axis(1, theta)), Vec3{1, 0, 0});
    return add(add(Vec3{0, 0, psi_rate}, scale(pitch_axis, theta_rate)),
               scale(roll_axis, phi_rate));
  }

  // Normalize; returns false for a zero or nonfinite quaternion.
  CURF_RIGID_HD inline bool normalize(Quat& q) noexcept {
    const double norm = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (!std::isfinite(norm) || norm <= 0) return false;
    for (double& component : q) component /= norm;
    return true;
  }
}  // namespace curf::scene::detail::rigid
#undef CURF_RIGID_HD
