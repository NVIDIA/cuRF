// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// FP64 host references of the checks in mesh_occlusion_*_test.cpp:
//   - the terrain materials (reflectivity): Dobson soil (sigma0_reference.hpp, eps' - j eps''),
//     the ITU-R P.2040 dry asphalt and concrete, Debye fresh water at 20 C (Dobson's free-water
//     term without the conductivity), with their reference table;
//   - the line of sight over a crest for a finite radar (ridge);
//   - segments against posed closed mesh triangles with edge and end margins, and the knot
//     visibility TX of the clutter's horizon test (the mesh shadow checks).
// Closed forms only; no expected value comes from the plug-ins' output.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

#include "sigma0_reference.hpp"

namespace terrain_test::mesh_occlusion {

  inline constexpr double kVacuumPermittivity = 8.8541878128e-12;  // CODATA 2018
  inline constexpr double kPi = 3.141592653589793;

  // Soil: Dobson (loam, 20 C) with the sign of Im flipped, eps' - j eps''.
  inline std::complex<double> soil(double moisture, double frequency_hz) {
    const Complex eps = sigma0::dobson_permittivity(moisture, frequency_hz);
    return {eps.real(), -eps.imag()};
  }

  // ITU-R P.2040: eps' = a f_GHz^b, sigma = c f_GHz^d S/m, eps'' = sigma / (2 pi f eps0).
  inline std::complex<double> p2040(double a, double b, double c, double d, double frequency_hz) {
    const double f_ghz = frequency_hz * 1e-9;
    const double conductivity = c * std::pow(f_ghz, d);
    return {a * std::pow(f_ghz, b),
            -conductivity / (2.0 * kPi * kVacuumPermittivity * frequency_hz)};
  }

  inline std::complex<double> asphalt(double frequency_hz) {
    return p2040(5.0, 0.0, 0.0534, 0.0, frequency_hz);
  }

  inline std::complex<double> concrete(double frequency_hz) {
    return p2040(5.24, 0.0, 0.0462, 0.7822, frequency_hz);
  }

  // Debye fresh water at 20 C: eps_inf + (eps_w0 - eps_inf) / (1 + j 2 pi f tau).
  inline std::complex<double> fresh_water(double frequency_hz) {
    const double x = frequency_hz * sigma0::stogryn_two_pi_relaxation_s(20.0);
    const double delta =
        sigma0::stogryn_static_water(20.0) - sigma0::kWaterHighFrequencyPermittivity;
    return {sigma0::kWaterHighFrequencyPermittivity + delta / (1.0 + x * x),
            -x * delta / (1.0 + x * x)};
  }

  inline constexpr double kWaterRmsHeight_m = 0.001;

  // The materials table (FP64; eps' - j eps'') at 9.65, 5.405 and 10.0 GHz.
  struct TableRow {
    const char* name;
    double moisture;  // the soil rows; 0 for the others
    std::array<std::complex<double>, 3> eps;
  };
  inline constexpr std::array<double, 3> kTableFrequencies_hz{9.65e9, 5.405e9, 10.0e9};
  inline const std::array<TableRow, 8> kTable{{
      {"soil 0.09",
       0.09,
       {{{5.49297386, -0.7174332109}, {5.883768229, -0.5844679685}, {5.457788447, -0.7255602312}}}},
      {"soil 0.15",
       0.15,
       {{{7.820958992, -1.569464221}, {8.575151224, -1.195608514}, {7.753364261, -1.591203206}}}},
      {"soil 0.20",
       0.20,
       {{{10.00525755, -2.461623626}, {11.11567589, -1.822712963}, {9.905993862, -2.498227463}}}},
      {"soil 0.25",
       0.25,
       {{{12.39583002, -3.502065854}, {13.90693786, -2.546749165}, {12.26100822, -3.556353441}}}},
      {"soil 0.31",
       0.31,
       {{{15.52090381, -4.930670201}, {17.56745631, -3.533968413}, {15.33862855, -5.00956992}}}},
      {"asphalt", 0.0, {{{5.0, -0.09946844885}, {5.0, -0.1775893675}, {5.0, -0.09598705314}}}},
      {"fresh water",
       0.0,
       {{{62.01904872, -32.12673347}, {73.30041144, -21.54828463}, {61.02292047, -32.71135644}}}},
      {"concrete", 0.0, {{{5.24, -0.5068545255}, {5.24, -0.5750564437}, {5.24, -0.5029367573}}}},
  }};

  // The height of the line from (y, z) toward a radar at (radar_y, radar_z) where it crosses
  // y = crest_y (the radar's x equals the point's: the look is along y).
  inline double line_of_sight_at(double y,
                                 double z,
                                 double crest_y,
                                 double radar_y,
                                 double radar_z) {
    return z + (radar_z - z) * (y - crest_y) / (y - radar_y);
  }

  // ---- Segments against posed closed meshes (FP64) ----

  using Point = std::array<double, 3>;
  struct Triangle {
    Point a, b, c;
  };

  inline Point minus(const Point& p, const Point& q) {
    return {p[0] - q[0], p[1] - q[1], p[2] - q[2]};
  }
  inline double dot(const Point& p, const Point& q) {
    return p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
  }
  inline Point cross(const Point& p, const Point& q) {
    return {p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]};
  }
  inline double norm(const Point& p) { return std::sqrt(dot(p, p)); }

  // Distance from x to the segment [p, q].
  inline double point_segment_distance(const Point& x, const Point& p, const Point& q) {
    const Point d = minus(q, p);
    const double length2 = dot(d, d);
    const double t = length2 > 0.0 ? std::clamp(dot(minus(x, p), d) / length2, 0.0, 1.0) : 0.0;
    return norm(minus(x, {p[0] + t * d[0], p[1] + t * d[1], p[2] + t * d[2]}));
  }

  /**
   * The segment from p to q against closed triangles (blocked by a hit at
   * 0 < t <= |q - p|; a point inside a closed mesh meets it on the way out). A hit is decided
   * when it lies farther than margin from both ends and from every edge of its triangle;
   * otherwise it is undecided. Blocked: some decided hit. Undecided (skipped by the shadow
   * checks): no decided hit but an undecided one, or the segment passes within margin of an edge
   * without a hit.
   */
  struct SegmentOutcome {
    bool blocked = false;
    bool undecided = false;
  };

  inline SegmentOutcome classify_segment(const Point& p,
                                         const Point& q,
                                         const std::vector<Triangle>& triangles,
                                         double margin) {
    SegmentOutcome out;
    const Point d = minus(q, p);
    const double length = norm(d);
    if (!(length > 0.0)) return out;
    const Point u{d[0] / length, d[1] / length, d[2] / length};
    bool near = false;
    for (const Triangle& tri : triangles) {
      const Point e1 = minus(tri.b, tri.a), e2 = minus(tri.c, tri.a);
      const Point h = cross(u, e2);
      const double det = dot(e1, h);
      // Edges near the segment (also for a parallel triangle): line-segment distances.
      const auto edge_near = [&](const Point& x, const Point& y) {
        // Closest points of the segments [p, q] and [x, y], by sampling-free formula.
        const Point r = minus(x, y), w = minus(p, y);
        const double a = dot(d, d), b = dot(d, r), c = dot(r, r), e = dot(d, w), f = dot(r, w);
        const double den = a * c - b * b;
        double s = den > 1e-30 ? std::clamp((b * f - c * e) / den, 0.0, 1.0) : 0.0;
        double t = c > 0.0 ? std::clamp((b * s + f) / c, 0.0, 1.0) : 0.0;
        s = a > 0.0 ? std::clamp((b * t - e) / a, 0.0, 1.0) : 0.0;
        const Point on_segment{p[0] + s * d[0], p[1] + s * d[1], p[2] + s * d[2]};
        const Point on_edge{y[0] + t * r[0], y[1] + t * r[1], y[2] + t * r[2]};
        return norm(minus(on_segment, on_edge)) <= margin;
      };
      const bool close_to_edge =
          edge_near(tri.a, tri.b) || edge_near(tri.b, tri.c) || edge_near(tri.c, tri.a);
      if (std::abs(det) < 1e-14 * norm(e1) * norm(e2)) {
        near = near || close_to_edge;
        continue;
      }
      const double inverse = 1.0 / det;
      const Point s = minus(p, tri.a);
      const double bu = inverse * dot(s, h);
      const Point qv = cross(s, e1);
      const double bv = inverse * dot(u, qv);
      const double t = inverse * dot(e2, qv);
      const bool inside = bu >= 0.0 && bv >= 0.0 && bu + bv <= 1.0;
      if (inside && t > 0.0 && t <= length) {
        const Point x{p[0] + t * u[0], p[1] + t * u[1], p[2] + t * u[2]};
        const bool decided = t > margin && t < length - margin &&
                             point_segment_distance(x, tri.a, tri.b) > margin &&
                             point_segment_distance(x, tri.b, tri.c) > margin &&
                             point_segment_distance(x, tri.c, tri.a) > margin;
        if (decided) {
          out.blocked = true;
          return out;
        }
        near = true;
      } else {
        // A miss decided only when the segment stays margin away from the edges and its ends
        // are not on the face (the plane distance of an end within margin inside the face).
        near = near || close_to_edge;
        const double t_plane = t;
        if (inside && (std::abs(t_plane) <= margin || std::abs(t_plane - length) <= margin))
          near = true;
      }
    }
    out.undecided = near;
    return out;
  }

  // The visibility TX of a row at time t (whole ns since the epoch) for the knot interval tau
  // (the nearest knot, ties to the later one): R + V (k tau - t) on the 2^-20 m grid.
  inline Point knot_tx(const Point& tx,
                       const Point& velocity,
                       std::int64_t time_ns,
                       std::int64_t tau_ns) {
    if (tau_ns <= 0) return tx;
    std::int64_t value = time_ns + tau_ns / 2;
    std::int64_t knot = value / tau_ns;
    if (value % tau_ns != 0 && value < 0) --knot;
    const double offset_s = static_cast<double>(knot * tau_ns - time_ns) * 1e-9;
    constexpr double grid = 1048576.0;
    return {std::rint((tx[0] + velocity[0] * offset_s) * grid) / grid,
            std::rint((tx[1] + velocity[1] * offset_s) * grid) / grid,
            std::rint((tx[2] + velocity[2] * offset_s) * grid) / grid};
  }

}  // namespace terrain_test::mesh_occlusion
