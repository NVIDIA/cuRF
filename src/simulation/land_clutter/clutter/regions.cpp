// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Clutter region parameters, shape checks, the patch lattice and distance bounds.
 */
#include "clutter/regions.hpp"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <limits>

namespace curf::land_clutter {
  namespace {
    thread_local char message_buffer[512];

    // Sign of the cross product (b - a) x (c - a); 0 when collinear.
    int orientation(const std::array<double, 2>& a,
                    const std::array<double, 2>& b,
                    const std::array<double, 2>& c) noexcept {
      const double value = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
      return static_cast<int>(value > 0) - static_cast<int>(value < 0);
    }

    // Whether collinear point c lies within the bounding box of segment ab.
    bool on_segment(const std::array<double, 2>& a,
                    const std::array<double, 2>& b,
                    const std::array<double, 2>& c) noexcept {
      return std::min(a[0], b[0]) <= c[0] && c[0] <= std::max(a[0], b[0]) &&
             std::min(a[1], b[1]) <= c[1] && c[1] <= std::max(a[1], b[1]);
    }

    // Closed segments ab and cd intersect or touch.
    bool segments_meet(const std::array<double, 2>& a,
                       const std::array<double, 2>& b,
                       const std::array<double, 2>& c,
                       const std::array<double, 2>& d) noexcept {
      const int o1 = orientation(a, b, c), o2 = orientation(a, b, d);
      const int o3 = orientation(c, d, a), o4 = orientation(c, d, b);
      if (o1 != o2 && o3 != o4 && o1 * o2 <= 0 && o3 * o4 <= 0) return true;
      return (o1 == 0 && on_segment(a, b, c)) || (o2 == 0 && on_segment(a, b, d)) ||
             (o3 == 0 && on_segment(c, d, a)) || (o4 == 0 && on_segment(c, d, b));
    }

    bool in_sector(const Annulus& annulus, double azimuth_deg) noexcept {
      if (annulus.full) return true;
      double relative = std::fmod(azimuth_deg - annulus.azimuth_min_deg, kDegreesPerTurn);
      if (relative < 0) relative += kDegreesPerTurn;
      return relative <= annulus.azimuth_span_deg;
    }

    double degrees(double radians) noexcept { return radians * (180.0 / kPi); }

    double radians_of(double degrees_value) noexcept { return degrees_value * (kPi / 180.0); }

    // Distance from p to the segment ab.
    double segment_distance(double px,
                            double py,
                            double ax,
                            double ay,
                            double bx,
                            double by) noexcept {
      const double ux = bx - ax, uy = by - ay;
      const double length_squared = ux * ux + uy * uy;
      double t = length_squared > 0 ? ((px - ax) * ux + (py - ay) * uy) / length_squared : 0;
      t = std::clamp(t, 0.0, 1.0);
      return std::hypot(px - (ax + t * ux), py - (ay + t * uy));
    }

    // Lattice index range covering [low, high] (m), widened by one cell either side.
    void index_range(double low_m,
                     double high_m,
                     double spacing_m,
                     std::int64_t& first,
                     std::int64_t& last) noexcept {
      first = static_cast<std::int64_t>(std::floor(low_m / spacing_m - 0.5)) - 1;
      last = static_cast<std::int64_t>(std::ceil(high_m / spacing_m - 0.5)) + 1;
    }

    void check_lattice(std::int64_t first, std::int64_t last) {
      constexpr std::int64_t low = std::numeric_limits<std::int32_t>::min() + 2;
      constexpr std::int64_t high = std::numeric_limits<std::int32_t>::max() - 2;
      if (first < low || last > high)
        throw formatted(StatusCode::invalid_argument,
                        "region lattice indices leave int32; increase patch_spacing_m");
    }

    // Bounding box of an annular sector.
    void annulus_box(const Annulus& a,
                     double& x_min,
                     double& x_max,
                     double& y_min,
                     double& y_max) noexcept {
      x_min = y_min = std::numeric_limits<double>::infinity();
      x_max = y_max = -std::numeric_limits<double>::infinity();
      const auto add = [&](double radius, double angle_deg) {
        const double x = a.center_x_m + radius * std::cos(radians_of(angle_deg));
        const double y = a.center_y_m + radius * std::sin(radians_of(angle_deg));
        x_min = std::min(x_min, x);
        x_max = std::max(x_max, x);
        y_min = std::min(y_min, y);
        y_max = std::max(y_max, y);
      };
      if (a.full) {
        x_min = a.center_x_m - a.range_max_m;
        x_max = a.center_x_m + a.range_max_m;
        y_min = a.center_y_m - a.range_max_m;
        y_max = a.center_y_m + a.range_max_m;
        return;
      }
      const double end = a.azimuth_min_deg + a.azimuth_span_deg;
      for (const double radius : {a.range_min_m, a.range_max_m}) {
        add(radius, a.azimuth_min_deg);
        add(radius, end);
      }
      // Axis directions within the sector reach the outer radius.
      const double first = std::ceil(a.azimuth_min_deg / 90.0) * 90.0;
      for (int quarter = 0; first + 90.0 * quarter <= end; ++quarter)
        add(a.range_max_m, first + 90.0 * quarter);
      // Pad by a relative rounding slack; candidates are tested exactly anyway.
      const double slack = 1e-9 * (a.range_max_m + 1.0);
      x_min -= slack;
      y_min -= slack;
      x_max += slack;
      y_max += slack;
    }

    // Visit the polygon rows: per lattice row, the sorted crossings, then each center in
    // the [x_2m, x_2m+1) intervals (the crossing-number rule with half-open edges).
    template <class Visit>
    void polygon_rows(const RegionSpec& region, double d, Visit&& visit) {
      double y_min = std::numeric_limits<double>::infinity(), y_max = -y_min;
      double x_min = y_min, x_max = -y_min;
      for (const auto& vertex : region.polygon) {
        x_min = std::min(x_min, vertex[0]);
        x_max = std::max(x_max, vertex[0]);
        y_min = std::min(y_min, vertex[1]);
        y_max = std::max(y_max, vertex[1]);
      }
      std::int64_t j_first = 0, j_last = 0, i_first = 0, i_last = 0;
      index_range(y_min, y_max, d, j_first, j_last);
      index_range(x_min, x_max, d, i_first, i_last);
      check_lattice(j_first, j_last);
      check_lattice(i_first, i_last);
      std::vector<double> crossings;
      crossings.reserve(region.polygon.size());
      const std::size_t count = region.polygon.size();
      for (std::int64_t j = j_first; j <= j_last; ++j) {
        const double yc = lattice_center(static_cast<std::int32_t>(j), d);
        crossings.clear();
        for (std::size_t k = 0; k < count; ++k) {
          const auto& a = region.polygon[k];
          const auto& b = region.polygon[(k + 1) % count];
          if ((a[1] > yc) != (b[1] > yc))
            crossings.push_back(a[0] + (yc - a[1]) * (b[0] - a[0]) / (b[1] - a[1]));
        }
        std::sort(crossings.begin(), crossings.end());
        for (std::size_t m = 0; m + 1 < crossings.size(); m += 2) {
          std::int64_t first = 0, last = 0;
          index_range(crossings[m], crossings[m + 1], d, first, last);
          for (std::int64_t i = first; i <= last; ++i) {
            const double xc = lattice_center(static_cast<std::int32_t>(i), d);
            if (crossings[m] <= xc && xc < crossings[m + 1])
              if (!visit(static_cast<std::int32_t>(i), static_cast<std::int32_t>(j))) return;
          }
        }
      }
    }

    // Visit the annulus rows: per lattice row, the ring's x intervals clipped to the
    // sector's box, each candidate center tested with the membership predicate.
    template <class Visit>
    void annulus_rows(const RegionSpec& region, double d, Visit&& visit) {
      const Annulus& a = region.annulus;
      double x_min = 0, x_max = 0, y_min = 0, y_max = 0;
      annulus_box(a, x_min, x_max, y_min, y_max);
      std::int64_t j_first = 0, j_last = 0, i_first = 0, i_last = 0;
      index_range(y_min, y_max, d, j_first, j_last);
      index_range(x_min, x_max, d, i_first, i_last);
      check_lattice(j_first, j_last);
      check_lattice(i_first, i_last);
      const double outer = a.range_max_m * a.range_max_m, inner = a.range_min_m * a.range_min_m;
      for (std::int64_t j = j_first; j <= j_last; ++j) {
        const double yc = lattice_center(static_cast<std::int32_t>(j), d);
        const double dy = yc - a.center_y_m;
        if (dy * dy > outer * (1 + 1e-12) + 1e-9) continue;
        const double half_outer = std::sqrt(std::max(0.0, outer - dy * dy));
        const double half_inner = inner > dy * dy ? std::sqrt(inner - dy * dy) : 0.0;
        // Up to two intervals: [-outer, -inner] and [inner, outer] about the center.
        const double intervals[2][2] = {{a.center_x_m - half_outer, a.center_x_m - half_inner},
                                        {a.center_x_m + half_inner, a.center_x_m + half_outer}};
        std::int64_t previous_last = std::numeric_limits<std::int64_t>::min();
        for (const auto& interval : intervals) {
          const double low = std::max(interval[0], x_min), high = std::min(interval[1], x_max);
          if (low > high + d) continue;
          std::int64_t first = 0, last = 0;
          index_range(low, high, d, first, last);
          first = std::max(first, previous_last + 1);  // the two intervals may share cells
          for (std::int64_t i = first; i <= last; ++i) {
            const double xc = lattice_center(static_cast<std::int32_t>(i), d);
            if (contains(region, xc, yc))
              if (!visit(static_cast<std::int32_t>(i), static_cast<std::int32_t>(j))) return;
          }
          previous_last = std::max(previous_last, last);
        }
      }
    }
  }  // namespace

  bool finite_coordinate(double value) noexcept {
    return std::isfinite(value) && std::abs(value) <= kMaxCoordinateM;
  }

  void check_polygon(std::size_t region, const std::vector<std::array<double, 2>>& vertices) {
    const std::size_t count = vertices.size();
    for (const auto& vertex : vertices)
      if (!finite_coordinate(vertex[0]) || !finite_coordinate(vertex[1]))
        throw formatted(StatusCode::invalid_argument,
                        "$.params.regions[%zu].shape.polygon: vertices must be finite and within "
                        "1e9 m of the origin",
                        region);
    double twice_area = 0;
    for (std::size_t k = 0; k < count; ++k) {
      const auto& a = vertices[k];
      const auto& b = vertices[(k + 1) % count];
      if (a == b)
        throw formatted(
            StatusCode::invalid_argument,
            "$.params.regions[%zu].shape.polygon: consecutive vertices %zu and %zu are equal",
            region,
            k,
            (k + 1) % count);
      twice_area += a[0] * b[1] - b[0] * a[1];
    }
    // Adjacent edges must not fold back onto each other; non-adjacent edges must not meet.
    for (std::size_t k = 0; k < count; ++k) {
      const auto& a = vertices[k];
      const auto& b = vertices[(k + 1) % count];
      const auto& c = vertices[(k + 2) % count];
      if (orientation(a, b, c) == 0 && (on_segment(a, b, c) || on_segment(b, c, a)))
        throw formatted(StatusCode::invalid_argument,
                        "$.params.regions[%zu].shape.polygon: edges %zu and %zu overlap",
                        region,
                        k,
                        (k + 1) % count);
      for (std::size_t l = k + 2; l < count; ++l) {
        if (k == 0 && l == count - 1) continue;  // adjacent through the closing edge
        if (segments_meet(a, b, vertices[l], vertices[(l + 1) % count]))
          throw formatted(StatusCode::invalid_argument,
                          "$.params.regions[%zu].shape.polygon: edges %zu and %zu intersect; the "
                          "polygon must not intersect itself",
                          region,
                          k,
                          l);
      }
    }
    if (!(std::abs(twice_area) > 0))
      throw formatted(StatusCode::invalid_argument,
                      "$.params.regions[%zu].shape.polygon: the polygon has zero area",
                      region);
  }

  Status formatted(StatusCode code, const char* format, ...) noexcept {
    va_list arguments;
    va_start(arguments, format);
    // va_start above initializes the list; the analyzer does not model it here.
    // NOLINTNEXTLINE(clang-analyzer-valist.Uninitialized)
    std::vsnprintf(message_buffer, sizeof(message_buffer), format, arguments);
    va_end(arguments);
    return {code, message_buffer};
  }

  bool contains(const RegionSpec& region, double x_m, double y_m) noexcept {
    if (region.kind == ShapeKind::annulus) {
      const Annulus& a = region.annulus;
      const double dx = x_m - a.center_x_m, dy = y_m - a.center_y_m;
      const double squared = dx * dx + dy * dy;
      if (squared < a.range_min_m * a.range_min_m || squared > a.range_max_m * a.range_max_m)
        return false;
      return in_sector(a, degrees(std::atan2(dy, dx)));
    }
    bool inside = false;
    const std::size_t count = region.polygon.size();
    for (std::size_t k = 0; k < count; ++k) {
      const auto& a = region.polygon[k];
      const auto& b = region.polygon[(k + 1) % count];
      if ((a[1] > y_m) != (b[1] > y_m) && a[0] + (y_m - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) > x_m)
        inside = !inside;
    }
    return inside;
  }

  std::int64_t enumerate_patches(const RegionSpec& region,
                                 double spacing_m,
                                 std::int64_t limit,
                                 std::vector<LatticeIndex>* out) {
    std::int64_t count = 0;
    const auto visit = [&](std::int32_t i, std::int32_t j) {
      ++count;
      if (out) out->push_back({i, j});
      return limit < 0 || count <= limit;
    };
    if (region.kind == ShapeKind::polygon)
      polygon_rows(region, spacing_m, visit);
    else
      annulus_rows(region, spacing_m, visit);
    return count;
  }

  PatchBounds patch_bounds(const RegionSpec& region,
                           double spacing_m,
                           const std::vector<LatticeIndex>& indices) {
    PatchBounds bounds{};
    // Only the first and last center of each lattice row can be hull vertices.
    std::vector<std::array<double, 2>> points;
    for (std::size_t k = 0; k < indices.size(); ++k) {
      const bool first = k == 0 || indices[k - 1].j != indices[k].j;
      const bool last = k + 1 == indices.size() || indices[k + 1].j != indices[k].j;
      if (first || last)
        points.push_back(
            {lattice_center(indices[k].i, spacing_m), lattice_center(indices[k].j, spacing_m)});
    }
    std::sort(points.begin(), points.end());
    points.erase(std::unique(points.begin(), points.end()), points.end());
    // Andrew's monotone chain, counterclockwise, collinear points dropped.
    const auto cross = [](const std::array<double, 2>& o,
                          const std::array<double, 2>& a,
                          const std::array<double, 2>& b) {
      return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    };
    std::vector<std::array<double, 2>>& hull = bounds.hull;
    if (points.size() < 3) {
      hull = points;
    } else {
      hull.resize(2 * points.size());
      std::size_t size = 0;
      for (const std::array<double, 2>& point : points) {
        while (size >= 2 && cross(hull[size - 2], hull[size - 1], point) <= 0) --size;
        hull[size++] = point;
      }
      for (std::size_t k = points.size() - 1, lower = size + 1; k-- > 0;) {
        while (size >= lower && cross(hull[size - 2], hull[size - 1], points[k]) <= 0) --size;
        hull[size++] = points[k];
      }
      hull.resize(size - 1);
    }
    if (region.kind == ShapeKind::annulus) {
      bounds.annulus = true;
      bounds.center_x_m = region.annulus.center_x_m;
      bounds.center_y_m = region.annulus.center_y_m;
      bounds.radius_min_m = std::numeric_limits<double>::infinity();
      for (const LatticeIndex& index : indices) {
        const double radius = std::hypot(lattice_center(index.i, spacing_m) - bounds.center_x_m,
                                         lattice_center(index.j, spacing_m) - bounds.center_y_m);
        bounds.radius_min_m = std::min(bounds.radius_min_m, radius);
        bounds.radius_max_m = std::max(bounds.radius_max_m, radius);
      }
    }
    return bounds;
  }

  namespace {
    using Point = std::array<double, 2>;

    double point_segment(const Point& p, const Point& a, const Point& b) noexcept {
      return segment_distance(p[0], p[1], a[0], a[1], b[0], b[1]);
    }

    double segment_segment(const Point& a,
                           const Point& b,
                           const Point& c,
                           const Point& d) noexcept {
      if (segments_meet(a, b, c, d)) return 0.0;
      return std::min({point_segment(a, c, d),
                       point_segment(b, c, d),
                       point_segment(c, a, b),
                       point_segment(d, a, b)});
    }

    // Point inside or on a counterclockwise convex polygon of at least 3 vertices.
    bool in_convex(const std::vector<Point>& hull, const Point& p) noexcept {
      for (std::size_t k = 0; k < hull.size(); ++k)
        if (orientation(hull[k], hull[(k + 1) % hull.size()], p) < 0) return false;
      return true;
    }
  }  // namespace

  void box_distance_bounds(const PatchBounds& bounds,
                           double x0,
                           double x1,
                           double y0,
                           double y1,
                           double& minimum_m,
                           double& maximum_m) noexcept {
    const Point box[4] = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
    const std::vector<Point>& hull = bounds.hull;
    double farthest = 0;
    for (const Point& corner : box)
      for (const Point& vertex : hull)
        farthest = std::max(farthest, std::hypot(corner[0] - vertex[0], corner[1] - vertex[1]));

    double nearest = std::numeric_limits<double>::infinity();
    bool overlap = false;
    for (const Point& vertex : hull)
      overlap =
          overlap || (vertex[0] >= x0 && vertex[0] <= x1 && vertex[1] >= y0 && vertex[1] <= y1);
    if (hull.size() >= 3)
      for (const Point& corner : box) overlap = overlap || in_convex(hull, corner);
    if (overlap) {
      nearest = 0;
    } else {
      for (std::size_t k = 0; k < hull.size(); ++k) {
        const Point& a = hull[k];
        const Point& b = hull[(k + 1) % hull.size()];
        for (int e = 0; e < 4; ++e)
          nearest = std::min(nearest, segment_segment(a, b, box[e], box[(e + 1) % 4]));
      }
    }
    if (bounds.annulus) {
      // Distance from the annulus center to the box, nearest and farthest.
      const double dx = std::max({x0 - bounds.center_x_m, 0.0, bounds.center_x_m - x1});
      const double dy = std::max({y0 - bounds.center_y_m, 0.0, bounds.center_y_m - y1});
      const double near_center = std::hypot(dx, dy);
      const double far_center =
          std::hypot(std::max(std::abs(x0 - bounds.center_x_m), std::abs(x1 - bounds.center_x_m)),
                     std::max(std::abs(y0 - bounds.center_y_m), std::abs(y1 - bounds.center_y_m)));
      nearest = std::max(
          {nearest, bounds.radius_min_m - far_center, near_center - bounds.radius_max_m, 0.0});
    }
    minimum_m = nearest;
    maximum_m = std::max(farthest, nearest);
  }

}  // namespace curf::land_clutter
