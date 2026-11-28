// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Device math of the Kelvin field: complex helpers, the closed-form depth and closure
 * factors of the thin-ship source, phases reduced in FP64, and the bilinear Kochin table read.
 */
#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <curf/core/constants.hpp>

#include "kelvin/kochin.hpp"

namespace curf::wake::kelvin::device {

  inline constexpr double kInverseTwoPi = 1.0 / (2.0 * kPi);
  static_assert(kInverseTwoPi == 0.15915494309189535);

  __host__ __device__ inline double2 cmul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
  }
  __host__ __device__ inline float2 cmul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
  }
  __host__ __device__ inline double2 cadd(double2 a, double2 b) {
    return make_double2(a.x + b.x, a.y + b.y);
  }
  __host__ __device__ inline float2 cadd(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
  }
  __host__ __device__ inline double2 cscale(double2 a, double s) {
    return make_double2(a.x * s, a.y * s);
  }
  __host__ __device__ inline float2 cscale(float2 a, float s) {
    return make_float2(a.x * s, a.y * s);
  }
  __host__ __device__ inline float2 cconj(float2 a) { return make_float2(a.x, -a.y); }
  __host__ __device__ inline double2 cconj(double2 a) { return make_double2(a.x, -a.y); }

  // exp(i theta) for a theta of any size: reduced to whole turns in FP64, then sincospi in
  // FP32 on |fraction| <= 1/2.
  __device__ inline float2 unit_phasor(double theta_rad) {
    const double turns = theta_rad * kInverseTwoPi;
    const float fraction = static_cast<float>(turns - rint(turns));
    float sine = 0.0f, cosine = 1.0f;
    sincospif(2.0f * fraction, &sine, &cosine);
    return make_float2(cosine, sine);
  }

  // exp(i theta) in FP64, reduced to whole turns first (no large-argument path).
  __device__ inline double2 exact_phasor(double theta_rad) {
    const double turns = theta_rad * kInverseTwoPi;
    double sine = 0.0, cosine = 1.0;
    sincospi(2.0 * (turns - rint(turns)), &sine, &cosine);
    return make_double2(cosine, sine);
  }

  // The integral of f(z) exp(kappa z) for f piecewise linear through (depth[n], jump[n]),
  // depth ascending.
  __device__ inline double sheet_depth_integral(double kappa,
                                                const double* depth,
                                                const double* jump,
                                                std::int32_t first,
                                                std::int32_t last) {
    double total = 0.0;
    for (std::int32_t node = first; node + 1 < last; ++node) {
      const double z0 = depth[node], z1 = depth[node + 1];
      const double height = z1 - z0;
      if (!(height > 0.0)) continue;
      const double t = kappa * height;
      const double e0 = exp(kappa * z0);
      double flat = 0.0, ramp = 0.0;  // int_0^1 exp(t s) ds and int_0^1 s exp(t s) ds
      if (fabs(t) < 1e-3) {
        flat = 1.0 + t / 2.0 + t * t / 6.0 + t * t * t / 24.0;
        ramp = 0.5 + t / 3.0 + t * t / 8.0 + t * t * t / 30.0;
      } else {
        const double et = exp(t);
        flat = (et - 1.0) / t;
        ramp = (et * (t - 1.0) + 1.0) / (t * t);
      }
      total += height * e0 * (jump[node] * flat + (jump[node + 1] - jump[node]) * ramp);
    }
    return total;
  }

  // The cos^2 closure's x-transform relative to an instant step, C(a) with a = q l:
  // (pi^2 / 2)(1 + exp(i a)) / (pi^2 - a^2), and its limit +-i pi / 4 at a = +-pi.
  __device__ inline double2 closure_factor(double a) {
    const double gap = (kPi - fabs(a)) * (kPi + fabs(a));
    if (fabs(gap) < 1e-9) return make_double2(0.0, a > 0.0 ? 0.25 * kPi : -0.25 * kPi);
    const double scale = 0.5 * kPi * kPi / gap;
    const double2 turn = exact_phasor(a);
    return make_double2(scale * (1.0 + turn.x), scale * turn.y);
  }

  __device__ inline double sinc(double x) {
    return fabs(x) < 1e-4 ? 1.0 - x * x / 6.0 : exact_phasor(x).y / x;
  }

  // Bilinear read of a phase-centered table at (kappa, q), phase center restored.
  __device__ inline float2 table_read(const float2* table,
                                      const KochinTableView& view,
                                      float kappa,
                                      float q,
                                      float2 center_phasor) {
    const float a = fminf(kappa / view.kappa_step_rad_m, static_cast<float>(view.kappa_count - 1));
    const float b = fminf(fmaxf((q - view.q_low_rad_m) / view.q_step_rad_m, 0.0f),
                          static_cast<float>(view.q_count - 1));
    const std::int32_t ia = min(static_cast<std::int32_t>(a), view.kappa_count - 2);
    const std::int32_t ib = min(static_cast<std::int32_t>(b), view.q_count - 2);
    const float fa = a - static_cast<float>(ia), fb = b - static_cast<float>(ib);
    const float2* row0 = table + static_cast<std::int64_t>(ia) * view.q_count + ib;
    const float2* row1 = row0 + view.q_count;
    const float2 v00 = __ldg(row0), v01 = __ldg(row0 + 1), v10 = __ldg(row1), v11 = __ldg(row1 + 1);
    const float w00 = (1.0f - fa) * (1.0f - fb), w01 = (1.0f - fa) * fb, w10 = fa * (1.0f - fb),
                w11 = fa * fb;
    const float2 value = make_float2(w00 * v00.x + w01 * v01.x + w10 * v10.x + w11 * v11.x,
                                     w00 * v00.y + w01 * v01.y + w10 * v10.y + w11 * v11.y);
    return cmul(value, center_phasor);
  }

  // H(kappa, q; l) per unit speed from the tables: forward + C(q l) aft.
  __device__ inline float2 kochin_read(const KochinTableView& view,
                                       float kappa,
                                       float q,
                                       float closure_m) {
    const float2 center = unit_phasor(-static_cast<double>(q) * view.phase_center_m);
    float2 value = table_read(view.forward, view, kappa, q, center);
    if (view.aft != nullptr) {
      const double2 factor = closure_factor(static_cast<double>(q) * closure_m);
      const float2 aft = table_read(view.aft, view, kappa, q, center);
      value =
          cadd(value,
               cmul(aft, make_float2(static_cast<float>(factor.x), static_cast<float>(factor.y))));
    }
    return value;
  }

}  // namespace curf::wake::kelvin::device
