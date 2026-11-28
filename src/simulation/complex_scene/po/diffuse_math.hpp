// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Diffuse scattering from materials: the effective-roughness law with
 *        Sionna RT's three patterns, and the seeded stratified points of a PO tile.
 *        Shared by the host and the CUDA kernels.
 *
 * A face with scattering coefficient S splits the power it reflects, |Gamma(theta_i)|^2,
 * into a specular part (1 - S^2)|Gamma|^2 and a diffuse part S^2 |Gamma|^2 spread over the
 * outgoing hemisphere by a pattern f_s with integral f_s dOmega = 1. The monostatic
 * diffuse normalized RCS is sigma0 = 4 pi S^2 |Gamma|^2 cos(theta_i) f_s(k_i, -k_i).
 *
 * Patterns (Sionna RT, "Diffuse Reflection"), with k_r the specular direction:
 *   lambertian      f_s = cos(theta_s) / pi
 *   directive       f_s = ((1 + k_r . k_s) / 2)^alpha_r / F_alpha_r(theta_i)
 *   backscattering  f_s = [L ((1 + k_r . k_s) / 2)^alpha_r + (1 - L) ((1 - k_i . k_s) / 2)^alpha_i]
 *                         / [L F_alpha_r(theta_i) + (1 - L) F_alpha_i(theta_i)]
 * with F_a(theta_i) = 2^-a sum_k C(a, k) I_k, I_k = 2 pi / (k + 1) for even k and
 * 2 pi / (k + 1) cos(theta_i) sum_{w=0}^{(k-1)/2} C(2w, w) sin^2w(theta_i) / 2^2w for odd k.
 * In backscatter k_r . k_s = cos(2 theta_i), so each forward lobe is cos^(2 alpha_r)(theta_i)
 * and the backward lobe is 1.
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <curf/coordinates/math.hpp>
#include <curf/core/constants.hpp>

#include "mesh/materials.hpp"
#include "po/triangle_po_math.hpp"

#if defined(__CUDACC__)
#define CURF_DIFFUSE_HD __host__ __device__
#else
#define CURF_DIFFUSE_HD
#endif

namespace curf::complex_scene {

  // The device form of a material's DiffuseParameters.
  struct DiffuseSurface {
    double scattering_coefficient;  // S
    double lambda_r;
    std::int32_t alpha_r;
    std::int32_t alpha_i;
    std::uint8_t law;      // DiffuseLaw
    std::uint8_t pattern;  // ScatteringPattern
  };

  inline DiffuseSurface diffuse_surface(const DiffuseParameters& parameters) {
    return {parameters.scattering_coefficient,
            parameters.lambda_r,
            parameters.alpha_r,
            parameters.alpha_i,
            static_cast<std::uint8_t>(parameters.law),
            static_cast<std::uint8_t>(parameters.pattern)};
  }

  namespace diffuse_detail {

    // F_alpha(theta_i), with the binomial weights C(a, k) / 2^a by recurrence and the odd-k
    // sums accumulated over k.
    CURF_DIFFUSE_HD inline double lobe_normalization(int alpha, double cosine) {
      const double sine_squared = fmax(1.0 - cosine * cosine, 0.0);
      double weight = ldexp(1.0, -alpha);  // C(a, 0) / 2^a
      double odd_sum = 0.0;                // sum_{w=0}^{(k-1)/2} C(2w, w) sin^2w / 2^2w
      double central = 1.0;                // C(2w, w) / 4^w
      double power = 1.0;                  // sin^2w
      double total = 0.0;
      for (int k = 0; k <= alpha; ++k) {
        double integral = 2.0 * curf::kPi / (k + 1);
        if (k % 2 == 1) {
          const int w = (k - 1) / 2;
          if (w > 0) {
            central *= (2.0 * w - 1.0) / (2.0 * w);
            power *= sine_squared;
          }
          odd_sum += central * power;
          integral *= cosine * odd_sum;
        }
        total += weight * integral;
        weight *= static_cast<double>(alpha - k) / (k + 1);
      }
      return total;
    }

    CURF_DIFFUSE_HD inline double integer_power(double base, int exponent) {
      double result = 1.0;
      double factor = base;
      for (int remaining = exponent; remaining > 0; remaining >>= 1) {
        if (remaining & 1) result *= factor;
        factor *= factor;
      }
      return result;
    }

  }  // namespace diffuse_detail

  // f_s for incidence direction incident (unit, propagating toward the face), outgoing
  // direction scattered (unit, leaving the face) and the face normal (unit, on the
  // incidence side). Zero below the surface.
  CURF_DIFFUSE_HD inline double scattering_pattern(const DiffuseSurface& surface,
                                                   curf::Vec3 incident,
                                                   curf::Vec3 scattered,
                                                   curf::Vec3 normal) {
    const double cos_scattered = curf::dot(scattered, normal);
    if (!(cos_scattered > 0.0)) return 0.0;
    const double cos_incident = fmin(fmax(-curf::dot(incident, normal), 0.0), 1.0);
    if (surface.pattern == static_cast<std::uint8_t>(ScatteringPattern::lambertian))
      return cos_scattered / curf::kPi;
    const curf::Vec3 specular =
        curf::subtract(incident, po_detail::scaled(normal, 2.0 * curf::dot(incident, normal)));
    const double forward =
        diffuse_detail::integer_power(0.5 * (1.0 + curf::dot(specular, scattered)),
                                      surface.alpha_r);
    const double forward_norm = diffuse_detail::lobe_normalization(surface.alpha_r, cos_incident);
    if (surface.pattern == static_cast<std::uint8_t>(ScatteringPattern::directive))
      return forward / forward_norm;
    const double backward =
        diffuse_detail::integer_power(0.5 * (1.0 - curf::dot(incident, scattered)),
                                      surface.alpha_i);
    const double backward_norm = diffuse_detail::lobe_normalization(surface.alpha_i, cos_incident);
    return (surface.lambda_r * forward + (1.0 - surface.lambda_r) * backward) /
           (surface.lambda_r * forward_norm + (1.0 - surface.lambda_r) * backward_norm);
  }

  // f_s(k_i, -k_i) at incidence cosine cos(theta_i) in (0, 1], in closed form.
  CURF_DIFFUSE_HD inline double backscatter_pattern(const DiffuseSurface& surface, double cosine) {
    if (surface.pattern == static_cast<std::uint8_t>(ScatteringPattern::lambertian))
      return cosine / curf::kPi;
    const double forward = diffuse_detail::integer_power(cosine * cosine, surface.alpha_r);
    const double forward_norm = diffuse_detail::lobe_normalization(surface.alpha_r, cosine);
    if (surface.pattern == static_cast<std::uint8_t>(ScatteringPattern::directive))
      return forward / forward_norm;
    const double backward_norm = diffuse_detail::lobe_normalization(surface.alpha_i, cosine);
    return (surface.lambda_r * forward + (1.0 - surface.lambda_r)) /
           (surface.lambda_r * forward_norm + (1.0 - surface.lambda_r) * backward_norm);
  }

  // The diffuse normalized RCS of a material's law in backscatter. effective_roughness:
  // sigma0 = 4 pi S^2 |Gamma|^2 cos(theta_i) f_s(k_i, -k_i), with reflectivity = |Gamma|^2.
  // Zero for cos(theta_i) <= 0 and for S = 0. A new law (a tabulated sigma0, say) adds a case.
  CURF_DIFFUSE_HD inline double diffuse_sigma0(const DiffuseSurface& surface,
                                               double reflectivity,
                                               double cosine) {
    if (!(cosine > 0.0) || surface.scattering_coefficient == 0.0) return 0.0;
    const double clamped = fmin(cosine, 1.0);
    switch (static_cast<DiffuseLaw>(surface.law)) {
      case DiffuseLaw::effective_roughness:
        return 4.0 * curf::kPi * surface.scattering_coefficient * surface.scattering_coefficient *
               reflectivity * clamped * backscatter_pattern(surface, clamped);
    }
    return 0.0;
  }

  // ---- Seeded stratified points of a PO tile ----

  namespace diffuse_detail {

    // splitmix64 finalizer.
    CURF_DIFFUSE_HD inline std::uint64_t mix(std::uint64_t value) {
      value += 0x9E3779B97F4A7C15ull;
      value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
      value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
      return value ^ (value >> 31);
    }

  }  // namespace diffuse_detail

  // Independent uniform draws in [0, 1) keyed by (seed, tile, index, stream).
  enum class DiffuseDraw : std::uint64_t { keep = 1, u = 2, v = 3, phase = 4 };

  CURF_DIFFUSE_HD inline double diffuse_uniform(std::uint64_t seed,
                                                std::uint64_t tile,
                                                std::uint64_t index,
                                                DiffuseDraw draw) {
    using diffuse_detail::mix;
    const std::uint64_t key =
        mix(mix(mix(mix(seed) ^ tile) ^ index) ^ static_cast<std::uint64_t>(draw));
    return static_cast<double>(key >> 11) * 0x1.0p-53;
  }

  // The scatterers of one tile: count points, each standing for weight_m2 of the tile.
  // levels >= 0: count = 2^levels stratified points; levels = -1: one point drawn
  // uniformly over a small tile that the random draw kept; count = 0: none.
  struct DiffuseTile {
    std::uint64_t first;     // index of the tile's first point in the row's diffuse columns
    std::uint32_t count;     // points
    std::uint32_t material;  // material id
    double weight_m2;        // represented area per point
    std::int32_t levels;     // halvings, or -1 for a kept small tile
    std::int32_t pad = 0;
  };

  // The point count of a tile of area_m2 at density density_per_m2 (both > 0), and each
  // point's represented area. With x = area * density: x >= 1 gives 2^m points, m the
  // smallest with 2^m >= x, each standing for area / 2^m; x < 1 keeps one point with
  // probability x (a seeded draw) standing for 1 / density, or none. The expected
  // represented area is area in both cases. Returns false when m would exceed max_levels.
  inline bool diffuse_tile_count(double area_m2,
                                 double density_per_m2,
                                 std::uint64_t seed,
                                 std::uint64_t tile,
                                 int max_levels,
                                 std::uint32_t& count,
                                 std::int32_t& levels,
                                 double& weight_m2) {
    const double expected = area_m2 * density_per_m2;
    if (!(expected >= 1.0)) {
      const bool keep = diffuse_uniform(seed, tile, 0, DiffuseDraw::keep) < expected;
      count = keep ? 1 : 0;
      levels = -1;
      weight_m2 = keep ? 1.0 / density_per_m2 : 0.0;
      return true;
    }
    int m = 0;
    while (std::ldexp(1.0, m) < expected) {
      if (++m > max_levels) return false;
    }
    count = std::uint32_t{1} << m;
    levels = m;
    weight_m2 = area_m2 / static_cast<double>(count);
    return true;
  }

  // Point index of a tile: for levels >= 0 the tile is halved levels times by the tiling
  // rule (longest edge, the first on ties, split at its midpoint; children (a, m, c) then
  // (m, b, c)), following the bits of index from the most significant; the point is then
  // uniform in that piece. For levels = -1 it is uniform over the whole tile.
  CURF_DIFFUSE_HD inline curf::Vec3 diffuse_point(const curf::Vec3 (&vertices_m)[3],
                                                  std::int32_t levels,
                                                  std::uint64_t index,
                                                  double u,
                                                  double v) {
    curf::Vec3 corner[3] = {vertices_m[0], vertices_m[1], vertices_m[2]};
    for (std::int32_t level = 0; level < levels; ++level) {
      double length[3];
      for (int edge = 0; edge < 3; ++edge) {
        const curf::Vec3 d = curf::subtract(corner[(edge + 1) % 3], corner[edge]);
        length[edge] = sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
      }
      const int longest = length[0] >= length[1] && length[0] >= length[2] ? 0
                          : length[1] >= length[2]                         ? 1
                                                                           : 2;
      const curf::Vec3 a = corner[longest];
      const curf::Vec3 b = corner[(longest + 1) % 3];
      const curf::Vec3 c = corner[(longest + 2) % 3];
      const curf::Vec3 middle{0.5 * (a.x + b.x), 0.5 * (a.y + b.y), 0.5 * (a.z + b.z)};
      const bool second = (index >> (levels - 1 - level)) & 1u;
      corner[0] = second ? middle : a;
      corner[1] = second ? b : middle;
      corner[2] = c;
    }
    if (u + v > 1.0) {
      u = 1.0 - u;
      v = 1.0 - v;
    }
    const curf::Vec3 first = curf::subtract(corner[1], corner[0]);
    const curf::Vec3 second = curf::subtract(corner[2], corner[0]);
    return {corner[0].x + u * first.x + v * second.x,
            corner[0].y + u * first.y + v * second.y,
            corner[0].z + u * first.z + v * second.z};
  }

}  // namespace curf::complex_scene

#undef CURF_DIFFUSE_HD
