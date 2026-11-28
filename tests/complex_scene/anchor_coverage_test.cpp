// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Check of cover_look_directions against a host farthest-point loop.
 *
 * 10^5 points whose directions from the center fill a 0.3 rad cap: the GPU selection must
 * pick the same indices as the host loop, in coverage mode and in count mode, with the
 * same final coverage radius to 1e-15 rad. Exact cases then pin the tie rule (lowest
 * index), the stop at a radius equal to the coverage (<=), and repeated directions.
 *
 * Usage: curf_complex_scene_anchor_coverage_test
 */
#include "sbr/anchor_coverage.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {
  using Point = std::array<double, 3>;
  int failures = 0;

  void check(bool ok, const char* what) {
    if (!ok) {
      std::fprintf(stderr, "FAIL: %s\n", what);
      ++failures;
    }
  }

  Point unit_from(const Point& center, const Point& point) {
    const double x = point[0] - center[0], y = point[1] - center[1], z = point[2] - center[2];
    const double length = std::sqrt(x * x + y * y + z * z);
    const double scale = 1.0 / length;
    return {x * scale, y * scale, z * scale};
  }

  double angle(const Point& a, const Point& b) {
    const double cx = a[1] * b[2] - a[2] * b[1], cy = a[2] * b[0] - a[0] * b[2],
                 cz = a[0] * b[1] - a[1] * b[0];
    return std::atan2(std::sqrt(cx * cx + cy * cy + cz * cz),
                      a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
  }

  // The host loop: the same rule, in the same arithmetic.
  void host_cover(const std::vector<Point>& points,
                  const Point& center,
                  std::int64_t max_count,
                  double coverage,
                  std::vector<std::int64_t>& picked,
                  double& radius) {
    const std::int64_t count = static_cast<std::int64_t>(points.size());
    std::vector<Point> directions(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) directions[i] = unit_from(center, points[i]);
    std::vector<double> nearest(points.size(), std::numeric_limits<double>::infinity());
    const std::int64_t limit = max_count > 0 ? std::min(max_count, count) : count;
    picked.clear();
    const auto add = [&](std::int64_t index) {
      picked.push_back(index);
      for (std::size_t i = 0; i < points.size(); ++i)
        nearest[i] =
            std::int64_t(i) == index
                ? -1.0
                : std::fmin(nearest[i], angle(directions[std::size_t(index)], directions[i]));
    };
    if (max_count > 0 && limit == count) {
      for (std::int64_t i = 0; i < count; ++i) picked.push_back(i);
      radius = 0.0;
      return;
    }
    add(0);
    if (count > 1 && limit > 1) add(count - 1);
    while (true) {
      const auto farthest = std::max_element(nearest.begin(), nearest.end());
      radius = std::max(*farthest, 0.0);
      if (std::int64_t(picked.size()) >= limit || *farthest <= 0.0 ||
          (max_count <= 0 && *farthest <= coverage))
        break;
      add(farthest - nearest.begin());
    }
    std::sort(picked.begin(), picked.end());
  }
}  // namespace

int main() {
  std::mt19937_64 random(20261105);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  const Point center{12.0, -3.0, 4.0};
  std::vector<Point> points(100000);
  for (Point& point : points) {
    // A direction within 0.3 rad of +y, at a range of 900..1100 m.
    const double polar = 0.3 * std::sqrt(uniform(random)),
                 azimuth = 6.283185307179586 * uniform(random);
    const double range = 900.0 + 200.0 * uniform(random);
    const Point direction{std::sin(polar) * std::cos(azimuth),
                          std::cos(polar),
                          std::sin(polar) * std::sin(azimuth)};
    for (int j = 0; j < 3; ++j) point[j] = center[j] + range * direction[j];
  }

  for (const auto& [count, coverage] :
       std::vector<std::pair<std::int64_t, double>>{{0, 0.02}, {0, 0.05}, {25, 0.0}, {2, 0.0}}) {
    std::vector<std::int64_t> device_picked, host_picked;
    double device_radius = 0.0, host_radius = 0.0;
    const curf::Status status = curf::complex_scene::cover_look_directions(points,
                                                                           center,
                                                                           count,
                                                                           coverage,
                                                                           device_picked,
                                                                           device_radius);
    check(curf::is_ok(status), "cover_look_directions succeeds");
    host_cover(points, center, count, coverage, host_picked, host_radius);
    std::printf("count %lld coverage %.3f: %zu anchors, radius %.17g (host %zu, %.17g)\n",
                static_cast<long long>(count),
                coverage,
                device_picked.size(),
                device_radius,
                host_picked.size(),
                host_radius);
    check(device_picked == host_picked, "the device picks the host loop's anchors");
    check(std::abs(device_radius - host_radius) <= 1e-15, "the coverage radius agrees");
    if (count == 0) check(device_radius <= coverage, "coverage mode reaches its angle");
    if (count > 0) check(std::int64_t(device_picked.size()) == count, "count mode picks count");
  }

  // Every point when the count exceeds them; radius 0.
  std::vector<Point> few(points.begin(), points.begin() + 5);
  std::vector<std::int64_t> picked;
  double radius = 1.0;
  check(
      curf::is_ok(curf::complex_scene::cover_look_directions(few, center, 9, 0.0, picked, radius)),
      "a count above the point count succeeds");
  check(picked == std::vector<std::int64_t>{0, 1, 2, 3, 4} && radius == 0.0,
        "a count above the point count picks every point, radius 0");
  check(
      !curf::is_ok(curf::complex_scene::cover_look_directions(few, center, 0, 0.0, picked, radius)),
      "no count and no positive angle is refused");
  // Exact cases on the axes, center at the origin: point 0 along +x, point 3 along -x,
  // points 1 and 2 along +y and -y. After the first and last anchor, points 1 and 2 both
  // lie pi/2 away: the tie goes to index 1.
  const std::vector<Point> axes{{1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {-1, 0, 0}};
  const Point origin{0, 0, 0};
  const double right = angle(Point{1, 0, 0}, Point{0, 1, 0});
  check(
      curf::is_ok(curf::complex_scene::cover_look_directions(axes, origin, 3, 0.0, picked, radius)),
      "the axis case succeeds");
  check(picked == std::vector<std::int64_t>{0, 1, 3}, "a tie goes to the lowest index");
  check(radius == right, "the axis radius after three anchors is pi/2");
  // A coverage equal to the radius stops (<=): the first and last anchor suffice.
  check(curf::is_ok(
            curf::complex_scene::cover_look_directions(axes, origin, 0, right, picked, radius)),
        "the equal-coverage case succeeds");
  check(picked == std::vector<std::int64_t>{0, 3} && radius == right,
        "a radius equal to the coverage stops");
  // Repeated directions: five points, two directions. A count of 4 gives the two
  // distinct directions, not repeats of index 0.
  const std::vector<Point> repeated{{1, 0, 0}, {2, 0, 0}, {0, 1, 0}, {3, 0, 0}, {0, 2, 0}};
  check(curf::is_ok(
            curf::complex_scene::cover_look_directions(repeated, origin, 4, 0.0, picked, radius)),
        "the repeated case succeeds");
  check(picked == std::vector<std::int64_t>{0, 4} && radius == 0.0,
        "repeated directions are not chosen twice");
  if (failures) std::fprintf(stderr, "%d failure(s)\n", failures);
  return failures ? 1 : 0;
}
