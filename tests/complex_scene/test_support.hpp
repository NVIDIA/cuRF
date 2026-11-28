// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Shared helpers for the complex-scene solver tests: a check log that prints one
// measured-vs-expected line per check, double-precision vector math, a portable
// seeded generator, and the analytic ray-triangle reference used by the tracing checks.
// Expected values never come from the plug-in; only its outputs are measured here.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <curf/core/constants.hpp>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "mesh/mesh.hpp"

namespace complex_scene_test {

  using Vec3 = std::array<double, 3>;
  using Triangle = std::array<Vec3, 3>;
  inline constexpr double kPi = std::numbers::pi;

  inline double dot(const Vec3& a, const Vec3& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }

  inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
  }

  inline Vec3 add(const Vec3& a, const Vec3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }

  inline Vec3 subtract(const Vec3& a, const Vec3& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
  }

  inline Vec3 scale(const Vec3& a, double factor) {
    return {a[0] * factor, a[1] * factor, a[2] * factor};
  }

  inline double length(const Vec3& a) { return std::sqrt(dot(a, a)); }

  inline Vec3 unit(const Vec3& a) { return scale(a, 1.0 / length(a)); }

  inline double wave_number(double frequency_hz) {
    return 2.0 * kPi * frequency_hz / curf::kSpeedOfLight;
  }

  inline double wavelength_m(double frequency_hz) { return curf::kSpeedOfLight / frequency_hz; }

  inline double to_db(double power_ratio) { return 10.0 * std::log10(power_ratio); }

  inline double wrap_phase_rad(double phase_rad) { return std::remainder(phase_rad, 2.0 * kPi); }

  inline double round_to_float(double value) {
    return static_cast<double>(static_cast<float>(value));
  }

  inline Vec3 round_to_float(const Vec3& a) {
    return {round_to_float(a[0]), round_to_float(a[1]), round_to_float(a[2])};
  }

  inline Triangle mesh_triangle(const curf::complex_scene::TriangleMesh& mesh,
                                std::size_t triangle) {
    const std::array<std::uint32_t, 3>& indices = mesh.triangles[triangle];
    return {mesh.vertices_m[indices[0]], mesh.vertices_m[indices[1]], mesh.vertices_m[indices[2]]};
  }

  inline Vec3 triangle_centroid(const Triangle& vertices) {
    return scale(add(add(vertices[0], vertices[1]), vertices[2]), 1.0 / 3.0);
  }

  // Unit normal from the counter-clockwise winding, (b - a) x (c - a).
  inline Vec3 winding_normal(const Triangle& vertices) {
    return unit(cross(subtract(vertices[1], vertices[0]), subtract(vertices[2], vertices[0])));
  }

  inline double winding_area_m2(const Triangle& vertices) {
    return 0.5 *
           length(cross(subtract(vertices[1], vertices[0]), subtract(vertices[2], vertices[0])));
  }

  // Prints one line per check and remembers whether any failed.
  class CheckLog {
   public:
    explicit CheckLog(std::string test_name) : test_name_(std::move(test_name)) {}

    bool near_abs(const std::string& what, double measured, double expected, double tolerance) {
      const double error = std::abs(measured - expected);
      return record(what, measured, expected, error, tolerance, error <= tolerance);
    }

    bool near_rel(const std::string& what, double measured, double expected, double tolerance) {
      const double error = std::abs(measured - expected) / std::abs(expected);
      return record(what, measured, expected, error, tolerance, error <= tolerance);
    }

    // Passes when measured <= limit; "expected" is printed as the limit.
    bool at_most(const std::string& what, double measured, double limit) {
      return record(what, measured, limit, measured, limit, measured <= limit);
    }

    bool at_least(const std::string& what, double measured, double limit) {
      return record(what, measured, limit, measured, limit, measured >= limit);
    }

    bool equal(const std::string& what, std::int64_t measured, std::int64_t expected) {
      std::cout << test_name_ << ": " << what << ": measured " << measured << " expected "
                << expected << (measured == expected ? " ok" : " FAIL") << '\n';
      failed_ = failed_ || measured != expected;
      return measured == expected;
    }

    bool is_true(const std::string& what, bool condition, const std::string& detail = "") {
      std::cout << test_name_ << ": " << what << (detail.empty() ? "" : ": ") << detail
                << (condition ? " ok" : " FAIL") << '\n';
      failed_ = failed_ || !condition;
      return condition;
    }

    bool status_ok(const std::string& what, const curf::Status& status) {
      const bool ok = status.code == curf::StatusCode::ok;
      std::cout << test_name_ << ": " << what << ": status " << static_cast<int>(status.code)
                << (status.message != nullptr ? std::string(" (") + status.message + ")" : "")
                << (ok ? " ok" : " FAIL") << '\n';
      failed_ = failed_ || !ok;
      return ok;
    }

    void note(const std::string& text) const { std::cout << test_name_ << ": " << text << '\n'; }

    int finish() const {
      std::cout << test_name_ << (failed_ ? ": FAILED" : ": passed") << '\n';
      return failed_ ? 1 : 0;
    }

   private:
    bool record(const std::string& what,
                double measured,
                double expected,
                double error,
                double tolerance,
                bool pass) {
      std::ostringstream line;
      line << std::setprecision(12) << test_name_ << ": " << what << ": measured " << measured
           << " expected " << expected << " error " << error << " tolerance " << tolerance
           << (pass ? " ok" : " FAIL");
      std::cout << line.str() << '\n';
      failed_ = failed_ || !pass;
      return pass;
    }

    std::string test_name_;
    bool failed_ = false;
  };

  // SplitMix64: a portable seeded generator, so the ray and triangle sets do not
  // depend on the standard library's distribution implementations.
  class SeededGenerator {
   public:
    explicit SeededGenerator(std::uint64_t seed) : state_(seed) {}

    std::uint64_t next() {
      state_ += 0x9E3779B97F4A7C15ULL;
      std::uint64_t value = state_;
      value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
      value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
      return value ^ (value >> 31);
    }

    // Uniform on [0, 1).
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }

    double uniform(double low, double high) { return low + (high - low) * uniform(); }

    // Uniform on the unit sphere (Archimedes: z uniform on [-1, 1]).
    Vec3 unit_vector() {
      const double z = uniform(-1.0, 1.0);
      const double azimuth_rad = uniform(0.0, 2.0 * kPi);
      const double radius = std::sqrt(std::max(0.0, 1.0 - z * z));
      return {radius * std::cos(azimuth_rad), radius * std::sin(azimuth_rad), z};
    }

    // Uniform in the ball of the given radius.
    Vec3 point_in_ball(const Vec3& center, double radius) {
      return add(center, scale(unit_vector(), radius * std::cbrt(uniform())));
    }

   private:
    std::uint64_t state_;
  };

  inline double point_segment_distance(const Vec3& point, const Vec3& start, const Vec3& end) {
    const Vec3 segment = subtract(end, start);
    const double fraction =
        std::clamp(dot(subtract(point, start), segment) / dot(segment, segment), 0.0, 1.0);
    return length(subtract(point, add(start, scale(segment, fraction))));
  }

  struct ReferenceHit {
    double distance = std::numeric_limits<double>::infinity();  // in units of |direction|
    std::int64_t triangle = -1;
    double barycentric_u = 0.0;  // weight of the triangle's second vertex
    double barycentric_v = 0.0;  // weight of the triangle's third vertex
    bool near_edge = false;      // the ray passes within the edge margin of a candidate's boundary
  };

  // Nearest hit by a double-precision Moller-Trumbore loop over every triangle except
  // skip_triangle, both faces, 0 < t <= max_distance. A ray is flagged near_edge when
  // any triangle whose plane it crosses no farther than the nearest hit (or anywhere,
  // for a miss) is crossed within edge_margin_m of that triangle's boundary, inside or
  // outside. Those rays have no unambiguous expected triangle and are excluded.
  inline ReferenceHit reference_first_hit(const std::vector<Triangle>& triangles,
                                          const Vec3& origin,
                                          const Vec3& direction,
                                          double max_distance,
                                          double edge_margin_m,
                                          std::int64_t skip_triangle = -1) {
    struct PlaneCrossing {
      double distance;
      bool near_boundary;
    };
    std::vector<PlaneCrossing> crossings;
    ReferenceHit hit;

    for (std::size_t index = 0; index < triangles.size(); ++index) {
      if (static_cast<std::int64_t>(index) == skip_triangle) {
        continue;
      }
      const Triangle& vertices = triangles[index];
      const Vec3 edge1 = subtract(vertices[1], vertices[0]);
      const Vec3 edge2 = subtract(vertices[2], vertices[0]);
      const Vec3 p = cross(direction, edge2);
      const double determinant = dot(edge1, p);
      if (determinant == 0.0) {
        continue;
      }
      const double inverse = 1.0 / determinant;
      const Vec3 offset = subtract(origin, vertices[0]);
      const double u = dot(offset, p) * inverse;
      const Vec3 q = cross(offset, edge1);
      const double v = dot(direction, q) * inverse;
      const double t = dot(edge2, q) * inverse;
      if (!(t > 0.0) || t > max_distance) {
        continue;
      }

      const double w = 1.0 - u - v;
      const bool inside = u >= 0.0 && v >= 0.0 && w >= 0.0;
      bool near_boundary = false;
      if (std::min({u, v, w}) > -0.05) {
        const Vec3 point = add(origin, scale(direction, t));
        const double boundary_distance =
            std::min({point_segment_distance(point, vertices[0], vertices[1]),
                      point_segment_distance(point, vertices[1], vertices[2]),
                      point_segment_distance(point, vertices[2], vertices[0])});
        near_boundary = boundary_distance <= edge_margin_m;
      }
      if (near_boundary) {
        crossings.push_back({t, true});
      }
      if (inside && t < hit.distance) {
        hit.distance = t;
        hit.triangle = static_cast<std::int64_t>(index);
        hit.barycentric_u = u;
        hit.barycentric_v = v;
      }
    }

    const double horizon = hit.triangle >= 0 ? hit.distance * (1.0 + 1e-9) : max_distance;
    for (const PlaneCrossing& crossing : crossings) {
      hit.near_edge = hit.near_edge || (crossing.near_boundary && crossing.distance <= horizon);
    }
    return hit;
  }

  inline std::vector<Triangle> mesh_triangles(const curf::complex_scene::TriangleMesh& mesh) {
    std::vector<Triangle> triangles;
    triangles.reserve(mesh.triangles.size());
    for (std::size_t index = 0; index < mesh.triangles.size(); ++index) {
      triangles.push_back(mesh_triangle(mesh, index));
    }
    return triangles;
  }

}  // namespace complex_scene_test
