// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The FP64 host references of the placement and object checks: the footprint rectangle, the
// exact minimum of the surface's bilinear elevation over it (upright), the lattice
// least-squares plane (conform), the closed-form poses and quaternions in the repository's body
// convention (x bow, y port, z up; q = q_z(psi) q_y(theta) q_x(phi), Hamilton, body to scene),
// and the segment/box and swept-rectangle geometry the shadow and clearing checks use. Nothing
// here comes from the plug-in.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <vector>

#include "layer_files.hpp"
#include "layer_reference.hpp"

namespace terrain_test::placement {

  using terrain_test::kPi;

  using Vec3 = std::array<double, 3>;
  using Quat = std::array<double, 4>;  // [w, x, y, z]

  // ---- Quaternions (the repository's rigid-motion convention) ----

  inline Quat multiply(const Quat& a, const Quat& b) {
    return {a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]};
  }

  inline Quat about_axis(int axis, double angle) {
    Quat q{std::cos(0.5 * angle), 0.0, 0.0, 0.0};
    q[1 + axis] = std::sin(0.5 * angle);
    return q;
  }

  // Yaw psi about z, then pitch theta about the yawed y, then roll phi about the twice-turned x.
  // Positive pitch puts the bow down; positive roll raises port (tests/kinematics).
  inline Quat yaw_pitch_roll(double psi, double theta, double phi) {
    return multiply(multiply(about_axis(2, psi), about_axis(1, theta)), about_axis(0, phi));
  }

  inline Vec3 rotate(const Quat& q, const Vec3& v) {
    const Quat p{0.0, v[0], v[1], v[2]};
    const Quat conjugate{q[0], -q[1], -q[2], -q[3]};
    const Quat r = multiply(multiply(q, p), conjugate);
    return {r[1], r[2], r[3]};
  }

  inline double norm(const Quat& q) {
    return std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  }

  // Largest componentwise difference of two quaternions up to the sign (q and -q are one
  // rotation).
  inline double rotation_distance(const Quat& a, const Quat& b) {
    double plus = 0.0;
    double minus = 0.0;
    for (int j = 0; j < 4; ++j) {
      plus = std::max(plus, std::abs(a[j] - b[j]));
      minus = std::max(minus, std::abs(a[j] + b[j]));
    }
    return std::min(plus, minus);
  }

  // Heading, pitch and roll of a body-to-scene rotation, read from its body axes:
  // x = (cos psi cos theta, sin psi cos theta, -sin theta), y_z = cos theta sin phi,
  // z_z = cos theta cos phi.
  struct Angles {
    double heading = 0.0;
    double pitch = 0.0;
    double roll = 0.0;
  };

  inline Angles angles_of(const Quat& q) {
    const Vec3 x = rotate(q, {1.0, 0.0, 0.0});
    const Vec3 y = rotate(q, {0.0, 1.0, 0.0});
    const Vec3 z = rotate(q, {0.0, 0.0, 1.0});
    Angles a;
    a.heading = std::atan2(x[1], x[0]);
    a.pitch = std::atan2(-x[2], std::hypot(x[0], x[1]));
    a.roll = std::atan2(y[2], z[2]);
    return a;
  }

  // Smallest signed difference of two angles, in (-pi, pi].
  inline double angle_difference(double a, double b) {
    double d = std::fmod(a - b, 2.0 * kPi);
    if (d > kPi) {
      d -= 2.0 * kPi;
    } else if (d <= -kPi) {
      d += 2.0 * kPi;
    }
    return d;
  }

  // ---- The footprint rectangle ----

  struct Footprint {
    double px = 0.0;  // center (scene frame, m)
    double py = 0.0;
    double heading_rad = 0.0;  // body x azimuth, from +x toward +y
    double length = 1.0;       // along body x
    double width = 1.0;        // along body y

    std::array<double, 2> along() const { return {std::cos(heading_rad), std::sin(heading_rad)}; }
    std::array<double, 2> across() const { return {-std::sin(heading_rad), std::cos(heading_rad)}; }

    // Body-frame coordinates (u along x, v along y) of a scene point.
    std::array<double, 2> local(double x, double y) const {
      const auto a = along();
      const auto c = across();
      const double dx = x - px;
      const double dy = y - py;
      return {dx * a[0] + dy * a[1], dx * c[0] + dy * c[1]};
    }

    std::array<double, 2> point(double u, double v) const {
      const auto a = along();
      const auto c = across();
      return {px + u * a[0] + v * c[0], py + u * a[1] + v * c[1]};
    }

    // Closed rectangle grown by `margin` on every side (negative: eroded).
    bool contains(double x, double y, double margin = 0.0) const {
      const auto uv = local(x, y);
      return std::abs(uv[0]) <= 0.5 * length + margin && std::abs(uv[1]) <= 0.5 * width + margin;
    }

    // Corners in the order (-,-), (+,-), (+,+), (-,+) of (u, v).
    std::array<std::array<double, 2>, 4> corners() const {
      const double a = 0.5 * length;
      const double b = 0.5 * width;
      return {point(-a, -b), point(a, -b), point(a, b), point(-a, b)};
    }
  };

  // Every corner inside the closed layer rectangle (the surface's "inside").
  inline bool inside_terrain(const LayerGrid& grid, const Footprint& footprint) {
    for (const auto& corner : footprint.corners()) {
      if (!inside_rectangle(grid, corner[0], corner[1])) {
        return false;
      }
    }
    return true;
  }

  // ---- The surface's bilinear elevation in FP64 (layer_reference.hpp's stencil rule) ----

  inline double bilinear(const LayerGrid& grid, const std::vector<float>& h, double x, double y) {
    const Stencil s = bilinear_stencil(grid, x, y);
    const auto at = [&](int i, int j) { return static_cast<double>(h[cell_index(grid, i, j)]); };
    return (1.0 - s.ty) * ((1.0 - s.tx) * at(s.i[0], s.j[0]) + s.tx * at(s.i[1], s.j[0])) +
           s.ty * ((1.0 - s.tx) * at(s.i[0], s.j[1]) + s.tx * at(s.i[1], s.j[1]));
  }

  // The exact minimum of the bilinear elevation over the closed footprint (the frozen upright
  // definition). The piecewise-bilinear surface is harmonic inside each patch and piecewise
  // linear along the cell-center lines, so its minimum over the rectangle is attained at a
  // layer node inside the rectangle or on the rectangle's boundary. On each boundary piece
  // between two crossings of cell-center lines the restriction is one quadratic, whose minimum
  // is at a piece end or at its stationary point.
  inline double exact_min(const LayerGrid& grid, const std::vector<float>& h, const Footprint& f) {
    double lowest = std::numeric_limits<double>::infinity();
    // (a) nodes inside the closed rectangle
    for (int j = 0; j < grid.ny; ++j) {
      for (int i = 0; i < grid.nx; ++i) {
        const double x = grid.x0 + (i + 0.5) * grid.spacing;
        const double y = grid.y0 + (j + 0.5) * grid.spacing;
        if (f.contains(x, y)) {
          lowest = std::min(lowest, static_cast<double>(h[cell_index(grid, i, j)]));
        }
      }
    }
    // (b) the boundary, piece by piece
    const auto corners = f.corners();
    for (int edge = 0; edge < 4; ++edge) {
      const auto& a = corners[edge];
      const auto& b = corners[(edge + 1) % 4];
      std::vector<double> cuts{0.0, 1.0};
      const auto add_crossings = [&](double start, double end, double origin, int count) {
        if (start == end) {
          return;
        }
        for (int k = 0; k < count; ++k) {
          const double line = origin + (k + 0.5) * grid.spacing;
          const double t = (line - start) / (end - start);
          if (t > 0.0 && t < 1.0) {
            cuts.push_back(t);
          }
        }
      };
      add_crossings(a[0], b[0], grid.x0, grid.nx);
      add_crossings(a[1], b[1], grid.y0, grid.ny);
      std::sort(cuts.begin(), cuts.end());
      const auto value = [&](double t) {
        return bilinear(grid, h, a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]));
      };
      for (std::size_t k = 0; k + 1 < cuts.size(); ++k) {
        const double t0 = cuts[k];
        const double t1 = cuts[k + 1];
        if (t1 <= t0) {
          continue;
        }
        const double f0 = value(t0);
        const double f1 = value(t1);
        const double fm = value(0.5 * (t0 + t1));
        lowest = std::min({lowest, f0, f1});
        // Quadratic through the three values on s in [0, 1]: f = f0 + p s + q s^2.
        const double q = 2.0 * (f0 + f1 - 2.0 * fm);
        const double p = f1 - f0 - q;
        if (q > 0.0) {
          const double s = -p / (2.0 * q);
          if (s > 0.0 && s < 1.0) {
            lowest = std::min(lowest, value(t0 + s * (t1 - t0)));
          }
        }
      }
    }
    return lowest;
  }

  // Brute-force minimum over an n x n lattice of the closed rectangle plus 8n points on each
  // edge (a self-test of exact_min; never lower than the exact minimum).
  inline double sampled_min(const LayerGrid& grid,
                            const std::vector<float>& h,
                            const Footprint& f,
                            int n) {
    double lowest = std::numeric_limits<double>::infinity();
    const double a = 0.5 * f.length;
    const double b = 0.5 * f.width;
    for (int k = 0; k <= n; ++k) {
      for (int m = 0; m <= n; ++m) {
        const auto p = f.point(-a + 2.0 * a * k / n, -b + 2.0 * b * m / n);
        lowest = std::min(lowest, bilinear(grid, h, p[0], p[1]));
      }
    }
    const int edge_points = 8 * n;
    for (int k = 0; k <= edge_points; ++k) {
      const double s = static_cast<double>(k) / edge_points;
      for (const auto& p : {f.point(-a + 2.0 * a * s, -b),
                            f.point(-a + 2.0 * a * s, b),
                            f.point(-a, -b + 2.0 * b * s),
                            f.point(a, -b + 2.0 * b * s)}) {
        lowest = std::min(lowest, bilinear(grid, h, p[0], p[1]));
      }
    }
    return lowest;
  }

  // ---- The conform lattice and its least-squares plane ----

  // n = max(2, ceil(side / L - 1e-9)) samples per side at the cell-centered offsets
  // -side/2 + (k + 1/2) side / n.
  inline int lattice_count(double side, double spacing) {
    return std::max(2, static_cast<int>(std::ceil(side / spacing - 1e-9)));
  }

  inline std::vector<double> lattice_offsets(double side, double spacing) {
    const int n = lattice_count(side, spacing);
    std::vector<double> offsets(static_cast<std::size_t>(n));
    for (int k = 0; k < n; ++k) {
      offsets[static_cast<std::size_t>(k)] = -0.5 * side + (k + 0.5) * side / n;
    }
    return offsets;
  }

  // z ~ c0 + b u + c v in body coordinates (u along the heading, v toward port). The lattice
  // is a centered product grid (sum u = sum v = sum u v = 0), so the normal equations are
  // diagonal.
  struct PlaneFit {
    double c0 = 0.0;
    double b = 0.0;  // dz/du, along the heading
    double c = 0.0;  // dz/dv, toward port
    std::size_t samples = 0;
    double sum_abs_u = 0.0, sum_u2 = 0.0, sum_abs_v = 0.0, sum_v2 = 0.0;  // for error bounds
    std::vector<std::array<double, 2>> points;                            // scene xy of each sample
  };

  template <typename Elevation>
  PlaneFit lattice_fit(const LayerGrid& grid, const Footprint& f, const Elevation& elevation) {
    PlaneFit fit;
    const std::vector<double> us = lattice_offsets(f.length, grid.spacing);
    const std::vector<double> vs = lattice_offsets(f.width, grid.spacing);
    double sum = 0.0, uz = 0.0, vz = 0.0;
    for (const double u : us) {
      for (const double v : vs) {
        const auto p = f.point(u, v);
        const double z = elevation(p[0], p[1]);
        sum += z;
        uz += u * z;
        vz += v * z;
        fit.sum_abs_u += std::abs(u);
        fit.sum_abs_v += std::abs(v);
        fit.sum_u2 += u * u;
        fit.sum_v2 += v * v;
        fit.points.push_back(p);
        ++fit.samples;
      }
    }
    fit.c0 = sum / static_cast<double>(fit.samples);
    fit.b = uz / fit.sum_u2;
    fit.c = vz / fit.sum_v2;
    return fit;
  }

  inline PlaneFit lattice_fit(const LayerGrid& grid,
                              const std::vector<float>& h,
                              const Footprint& f) {
    return lattice_fit(grid, f, [&](double x, double y) { return bilinear(grid, h, x, y); });
  }

  // ---- Closed-form poses ----

  struct Pose {
    Vec3 position{};
    Quat attitude{1.0, 0.0, 0.0, 0.0};
    double pitch = 0.0;
    double roll = 0.0;
  };

  inline Pose upright_pose(const Footprint& f, double base_z, double base_offset) {
    Pose pose;
    pose.position = {f.px, f.py, base_z + base_offset};
    pose.attitude = about_axis(2, f.heading_rad);
    return pose;
  }

  // Heading preserved: body x lies in the vertical plane of the heading and in the fitted
  // plane, so theta = -atan(b); body y lies in the fitted plane, so tan(phi) = c cos(theta).
  inline Pose conform_pose(const Footprint& f, double c0, double b, double c, double base_offset) {
    Pose pose;
    pose.pitch = -std::atan(b);
    pose.roll = std::atan(c / std::sqrt(1.0 + b * b));
    pose.position = {f.px, f.py, c0 + base_offset};
    pose.attitude = yaw_pitch_roll(f.heading_rad, pose.pitch, pose.roll);
    return pose;
  }

  // Slopes of a scene-frame gradient (gx, gy) along the heading and toward port.
  inline std::array<double, 2> body_slopes(const Footprint& f, double gx, double gy) {
    const auto a = f.along();
    const auto c = f.across();
    return {gx * a[0] + gy * a[1], gx * c[0] + gy * c[1]};
  }

  // Error bounds of the fitted slopes for per-sample errors <= eps (the normal equations are
  // diagonal): |db| <= eps sum|u| / sum u^2, |dc| <= eps sum|v| / sum v^2. Pitch and roll
  // errors follow: |d theta| <= |db|, |d phi| <= |dc| + |c| |db|.
  struct AngleBounds {
    double c0 = 0.0, pitch = 0.0, roll = 0.0;
  };

  inline AngleBounds fit_bounds(const PlaneFit& fit, double eps) {
    AngleBounds bounds;
    const double db = eps * fit.sum_abs_u / fit.sum_u2;
    const double dc = eps * fit.sum_abs_v / fit.sum_v2;
    bounds.c0 = eps;
    bounds.pitch = db;
    bounds.roll = dc + std::abs(fit.c) * db;
    return bounds;
  }

  // ---- The sampling tolerance over a footprint's neighborhood ----

  // 2^-20 max|h| + 2 D du (the sampling tolerance of layer_reference.hpp), with max|h| and
  // the largest neighbor difference D over every node within one cell of the footprint, and du
  // at the footprint's farthest corner.
  inline double footprint_tolerance(const LayerGrid& grid,
                                    const std::vector<float>& h,
                                    const Footprint& f) {
    double largest = 0.0;
    double spread = 0.0;
    double du = 0.0;
    for (const auto& corner : f.corners()) {
      du = std::max(du, position_uncertainty_cells(grid, corner[0], corner[1]));
    }
    const double reach = 0.5 * std::hypot(f.length, f.width) + 2.0 * grid.spacing;
    for (int j = 0; j < grid.ny; ++j) {
      for (int i = 0; i < grid.nx; ++i) {
        const double x = grid.x0 + (i + 0.5) * grid.spacing;
        const double y = grid.y0 + (j + 0.5) * grid.spacing;
        if (std::hypot(x - f.px, y - f.py) > reach) {
          continue;
        }
        const double value = h[cell_index(grid, i, j)];
        largest = std::max(largest, std::abs(value));
        if (i + 1 < grid.nx) {
          spread = std::max(spread, std::abs(value - h[cell_index(grid, i + 1, j)]));
        }
        if (j + 1 < grid.ny) {
          spread = std::max(spread, std::abs(value - h[cell_index(grid, i, j + 1)]));
        }
        if (i + 1 < grid.nx && j + 1 < grid.ny) {
          spread = std::max(spread, std::abs(value - h[cell_index(grid, i + 1, j + 1)]));
        }
      }
    }
    return kRounding * largest + 2.0 * spread * du;
  }

  // ---- Geometry of the shadow and clearing checks ----

  // Does the segment from p to r meet the box {footprint} x [z0, z1]? (slab clipping in the
  // footprint's body frame).
  inline bool segment_hits_box(const Footprint& f,
                               double z0,
                               double z1,
                               const Vec3& p,
                               const Vec3& r) {
    const auto lp = f.local(p[0], p[1]);
    const auto lr = f.local(r[0], r[1]);
    const std::array<double, 3> start{lp[0], lp[1], p[2]};
    const std::array<double, 3> delta{lr[0] - lp[0], lr[1] - lp[1], r[2] - p[2]};
    const std::array<double, 3> low{-0.5 * f.length, -0.5 * f.width, z0};
    const std::array<double, 3> high{0.5 * f.length, 0.5 * f.width, z1};
    double t0 = 0.0;
    double t1 = 1.0;
    for (int axis = 0; axis < 3; ++axis) {
      if (delta[axis] == 0.0) {
        if (start[axis] < low[axis] || start[axis] > high[axis]) {
          return false;
        }
        continue;
      }
      double a = (low[axis] - start[axis]) / delta[axis];
      double b = (high[axis] - start[axis]) / delta[axis];
      if (a > b) {
        std::swap(a, b);
      }
      t0 = std::max(t0, a);
      t1 = std::min(t1, b);
      if (t0 > t1) {
        return false;
      }
    }
    return true;
  }

  // Does the horizontal segment from (x, y) along the unit direction (dx, dy) of length s
  // meet the footprint grown by `margin`?
  inline bool sweep_hits(const Footprint& f,
                         double margin,
                         double x,
                         double y,
                         double dx,
                         double dy,
                         double s) {
    Footprint grown = f;
    grown.length += 2.0 * margin;
    grown.width += 2.0 * margin;
    return segment_hits_box(grown, -1.0, 1.0, {x, y, 0.0}, {x + s * dx, y + s * dy, 0.0});
  }

}  // namespace terrain_test::placement
