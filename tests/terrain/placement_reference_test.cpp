// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host self-checks of the FP64 references in placement_reference.hpp. No plug-in, no GPU.
//
// Usage: curf_terrain_placement_reference_test <check>

#include "placement_reference.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "check_log.hpp"
#include "host_numerics.hpp"

namespace {

  using namespace terrain_test;
  using namespace terrain_test::placement;

  // The quaternion convention of the repository (tests/kinematics motion_laws_test):
  // positive pitch puts the bow down, positive roll raises port; angles_of inverts
  // yaw_pitch_roll.
  int quaternion_convention() {
    CheckLog log("terrain.placement_reference.quaternion_convention");
    const Quat pitched = yaw_pitch_roll(0.3, 0.1, 0.0);
    log.is_true("positive pitch puts the bow down", rotate(pitched, {1.0, 0.0, 0.0})[2] < 0.0);
    const Quat rolled = yaw_pitch_roll(0.3, 0.0, 0.1);
    log.is_true("positive roll raises port", rotate(rolled, {0.0, 1.0, 0.0})[2] > 0.0);
    const Quat yawed = about_axis(2, kPi / 2.0);
    const Vec3 bow = rotate(yawed, {1.0, 0.0, 0.0});
    log.near_abs("heading 90 deg: bow along +y (x)", bow[0], 0.0, 1e-15);
    log.near_abs("heading 90 deg: bow along +y (y)", bow[1], 1.0, 1e-15);
    SplitMix64 numbers(4001);
    double worst = 0.0;
    for (int k = 0; k < 2000; ++k) {
      const double psi = (2.0 * numbers.uniform() - 1.0) * kPi;
      const double theta = (2.0 * numbers.uniform() - 1.0) * 1.4;
      const double phi = (2.0 * numbers.uniform() - 1.0) * 1.4;
      const Angles a = angles_of(yaw_pitch_roll(psi, theta, phi));
      worst = std::max({worst,
                        std::abs(angle_difference(a.heading, psi)),
                        std::abs(a.pitch - theta),
                        std::abs(a.roll - phi)});
    }
    log.at_most("angles_of(yaw_pitch_roll(psi, theta, phi)) round trip, largest error (rad)",
                worst,
                1e-12);
    return log.finish();
  }

  // conform_pose: body z is the plane's upward normal, body x keeps the heading's azimuth and
  // both body x and y lie in the plane, for random gradients and headings.
  int conform_closed_form() {
    CheckLog log("terrain.placement_reference.conform_closed_form");
    SplitMix64 numbers(4002);
    double normal_error = 0.0;
    double heading_error = 0.0;
    double in_plane = 0.0;
    for (int k = 0; k < 2000; ++k) {
      Footprint f;
      f.heading_rad = (2.0 * numbers.uniform() - 1.0) * kPi;
      const double gx = (2.0 * numbers.uniform() - 1.0) * 0.8;
      const double gy = (2.0 * numbers.uniform() - 1.0) * 0.8;
      const auto slopes = body_slopes(f, gx, gy);
      const Pose pose = conform_pose(f, 0.0, slopes[0], slopes[1], 0.0);
      const double length = std::sqrt(1.0 + gx * gx + gy * gy);
      const Vec3 normal{-gx / length, -gy / length, 1.0 / length};
      const Vec3 z = rotate(pose.attitude, {0.0, 0.0, 1.0});
      const Vec3 x = rotate(pose.attitude, {1.0, 0.0, 0.0});
      const Vec3 y = rotate(pose.attitude, {0.0, 1.0, 0.0});
      for (int j = 0; j < 3; ++j) {
        normal_error = std::max(normal_error, std::abs(z[j] - normal[j]));
      }
      heading_error = std::max(heading_error,
                               std::abs(angle_difference(std::atan2(x[1], x[0]), f.heading_rad)));
      const auto dot = [&](const Vec3& v) {
        return v[0] * normal[0] + v[1] * normal[1] + v[2] * normal[2];
      };
      in_plane = std::max({in_plane, std::abs(dot(x)), std::abs(dot(y))});
    }
    log.at_most("body z vs the plane normal, largest component error", normal_error, 1e-12);
    log.at_most("body x azimuth vs the heading, largest error (rad)", heading_error, 1e-12);
    log.at_most("body x and y in the plane, largest |axis . n|", in_plane, 1e-12);
    return log.finish();
  }

  LayerGrid small_grid() {
    LayerGrid grid;
    grid.x0 = -4.0;
    grid.y0 = -3.0;
    grid.spacing = 0.5;
    grid.nx = 16;
    grid.ny = 14;
    return grid;
  }

  // exact_min against a dense sampled minimum on random node values; exact on a plane.
  int exact_minimum() {
    CheckLog log("terrain.placement_reference.exact_minimum");
    const LayerGrid grid = small_grid();
    SplitMix64 numbers(4003);
    std::int64_t below = 0;
    std::int64_t far = 0;
    for (int trial = 0; trial < 200; ++trial) {
      std::vector<float> h(grid.cells());
      for (float& value : h) {
        value = static_cast<float>(4.0 * numbers.uniform() - 2.0);
      }
      Footprint f;
      f.px = -1.0 + 2.0 * numbers.uniform();
      f.py = -1.0 + 2.0 * numbers.uniform();
      f.heading_rad = (2.0 * numbers.uniform() - 1.0) * kPi;
      f.length = 0.3 + 3.0 * numbers.uniform();
      f.width = 0.2 + 2.0 * numbers.uniform();
      if (!inside_terrain(grid, f)) {
        continue;
      }
      const double exact = exact_min(grid, h, f);
      const double sampled = sampled_min(grid, h, f, 200);
      // A sampled minimum is never below the exact one; the dense lattice (spacing <= 3.3/200
      // m, gradient <= 4 m / 0.5 m = 8 per m along each axis) is within 8 * 2 * 0.0165 m of it.
      below += sampled < exact - 1e-12 ? 1 : 0;
      far += sampled - exact > 0.3 ? 1 : 0;
    }
    log.equal("trials with a sampled minimum below exact_min", below, 0);
    log.equal("trials with a sampled minimum farther than the lattice bound", far, 0);

    // A plane: the minimum is the lowest corner.
    std::vector<float> plane(grid.cells());
    for (int j = 0; j < grid.ny; ++j) {
      for (int i = 0; i < grid.nx; ++i) {
        plane[cell_index(grid, i, j)] =
            static_cast<float>(0.25 * (grid.x0 + (i + 0.5) * grid.spacing) -
                               0.5 * (grid.y0 + (j + 0.5) * grid.spacing));
      }
    }
    Footprint f{0.2, 0.4, 0.6, 3.0, 1.5};
    double corner_min = 1e300;
    for (const auto& c : f.corners()) {
      corner_min = std::min(corner_min, bilinear(grid, plane, c[0], c[1]));
    }
    log.near_abs("plane: exact_min vs the lowest corner (m)",
                 exact_min(grid, plane, f),
                 corner_min,
                 1e-12);
    return log.finish();
  }

  // The lattice: counts per side and an exact fit of a plane.
  int lattice() {
    CheckLog log("terrain.placement_reference.lattice");
    log.equal("4.5 m at 0.5 m: samples", lattice_count(4.5, 0.5), 9);
    log.equal("1.8 m at 0.5 m: samples", lattice_count(1.8, 0.5), 4);
    log.equal("0.4 m at 0.5 m: samples (at least 2)", lattice_count(0.4, 0.5), 2);
    log.equal("16 m at 0.25 m: samples", lattice_count(16.0, 0.25), 64);
    const LayerGrid grid = small_grid();
    Footprint f{0.3, -0.2, 2.2, 4.5, 1.8};
    const double gx = 0.2;
    const double gy = -0.1;
    const PlaneFit fit =
        lattice_fit(grid, f, [&](double x, double y) { return 1.5 + gx * x + gy * y; });
    const auto slopes = body_slopes(f, gx, gy);
    log.near_abs("plane: c0 (m)", fit.c0, 1.5 + gx * f.px + gy * f.py, 1e-12);
    log.near_abs("plane: b (along the heading)", fit.b, slopes[0], 1e-12);
    log.near_abs("plane: c (toward port)", fit.c, slopes[1], 1e-12);
    log.equal("samples", static_cast<std::int64_t>(fit.samples), 36);
    return log.finish();
  }

  // segment_hits_box and the far-wall shadow length d* = h (y_wall - R_y) / (R_z - h) of a box
  // on flat ground lit along +y.
  int box_geometry() {
    CheckLog log("terrain.placement_reference.box_geometry");
    const Footprint box{0.0, 0.0, 0.0, 10.0, 10.0};
    const double h = 12.0;
    const Vec3 radar{0.0, -2383.5, 2000.0};
    const double d_star = h * (5.0 - radar[1]) / (radar[2] - h);
    log.is_true("a ground point d* - 0.01 m behind the wall is shadowed",
                segment_hits_box(box, 0.0, h, {0.0, 5.0 + d_star - 0.01, 0.0}, radar));
    log.is_true("a ground point d* + 0.01 m behind the wall is lit",
                !segment_hits_box(box, 0.0, h, {0.0, 5.0 + d_star + 0.01, 0.0}, radar));
    log.is_true("a point in front of the box is lit",
                !segment_hits_box(box, 0.0, h, {0.0, -6.0, 0.0}, radar));
    log.is_true("a point beside the box is lit",
                !segment_hits_box(box, 0.0, h, {7.0, 8.0, 0.0}, radar));
    log.is_true("sweep from behind the wall toward the radar hits",
                sweep_hits(box, 0.0, 0.0, 9.0, 0.0, -1.0, 5.0));
    log.is_true("sweep that stops short misses", !sweep_hits(box, 0.0, 0.0, 9.0, 0.0, -1.0, 3.9));
    log.is_true("sweep with a margin reaches", sweep_hits(box, 0.2, 0.0, 9.0, 0.0, -1.0, 3.9));
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " <check>\n";
    return 2;
  }
  const std::string check = argv[1];
  if (check == "quaternion_convention") return quaternion_convention();
  if (check == "conform_closed_form") return conform_closed_form();
  if (check == "exact_minimum") return exact_minimum();
  if (check == "lattice") return lattice();
  if (check == "box_geometry") return box_geometry();
  std::cerr << "unknown check " << check << '\n';
  return 2;
}
