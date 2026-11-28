// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** @file @brief Constant-time monostatic SAR image-plane geometry and projection. */
#ifndef CURF_SRC_SIGNAL_SAR_SLANT_PROJECTION_HPP_
#define CURF_SRC_SIGNAL_SAR_SLANT_PROJECTION_HPP_

#include <array>
#include <cmath>
#include <stdexcept>

#include "coordinates/processing/wgs84.hpp"
#include "curf/coordinates/image_grid.hpp"
#include "curf/coordinates/math.hpp"
#include "curf/coordinates/transform.hpp"

namespace curf::signal {
  namespace projection_detail {
    inline Vec3 vec(const std::array<double, 3>& a) { return {a[0], a[1], a[2]}; }
    inline std::array<double, 3> array(Vec3 a) { return {a.x, a.y, a.z}; }
    inline double norm(Vec3 a) { return std::hypot(a.x, a.y, a.z); }
    inline Vec3 scale(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
    inline Vec3 add(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
    inline Vec3 unit(Vec3 a) {
      const double length = norm(a);
      if (!(length > 0) || !std::isfinite(length))
        throw std::invalid_argument("Degenerate SAR projection geometry");
      return scale(a, 1 / length);
    }
  }  // namespace projection_detail

  namespace projection_detail {
    struct SlantOrientation {
      Vec3 normal;
      bool left;
    };

    inline SlantOrientation slant_orientation(Vec3 scp, Vec3 arp, Vec3 velocity) {
      const Vec3 line = unit(subtract(scp, arp));
      const Vec3 direction = unit(velocity);
      const double side = dot(cross(unit(arp), direction), line);
      if (std::abs(side) <= 1e-10)
        throw std::invalid_argument("Slant-plane look side is indeterminate");
      return {scale(unit(cross(direction, line)), side > 0 ? 1. : -1.), side > 0};
    }
  }  // namespace projection_detail

  /// @brief Fixed-time monostatic projection in ECEF metres and metres per second.
  struct MonostaticProjection {
    Vec3 arp_m;
    Vec3 velocity_mps;

    /// @brief One-way range and its time derivative at a stationary ECEF point.
    std::array<double, 2> contour(Vec3 point) const {
      using namespace projection_detail;  // NOLINT(build/namespaces)
      const Vec3 relative = subtract(arp_m, point);
      return {norm(relative), dot(unit(relative), velocity_mps)};
    }

    /// @brief Intersect a pixel's contour with WGS84 HAE near the reference scene point.
    /// @throws std::invalid_argument If the local intersection is singular or does not converge.
    std::array<double, 3> to_height(Vec3 pixel, Vec3 scene_reference, double height_m) const {
      using namespace projection_detail;  // NOLINT(build/namespaces)
      const auto target = contour(pixel);
      Vec3 point = scene_reference;
      const double speed = norm(velocity_mps);
      if (!(speed > 0) || !std::isfinite(height_m))
        throw std::invalid_argument("Invalid SAR projection velocity or height");
      for (int iteration = 0; iteration < 12; ++iteration) {
        const auto ecef = array(point);
        const auto anchor = curf::detail::wgs84::inverse(ecef.data());
        if (!(std::abs(anchor.height) <= 100000 + 1e-6))
          throw std::invalid_argument("SAR height projection left the near-surface domain");
        double normal[3];
        curf::detail::wgs84::normal(anchor, normal);
        const Vec3 up{normal[0], normal[1], normal[2]};
        const auto current = contour(point);
        const Vec3 range_gradient = unit(subtract(point, arp_m));
        const Vec3 rate_gradient =
            scale(add(velocity_mps, scale(range_gradient, current[1])), -1 / speed);
        const Vec3 rate_cross_up = cross(rate_gradient, up);
        const double determinant = dot(range_gradient, rate_cross_up);
        if (std::abs(determinant) < 1e-10)
          throw std::invalid_argument("Singular SAR contour intersection with WGS84 height");
        const double range_error = target[0] - current[0];
        const double rate_error = (target[1] - current[1]) * current[0] / speed;
        const double height_error = height_m - anchor.height;
        const Vec3 delta = scale(add(add(scale(rate_cross_up, range_error),
                                         scale(cross(up, range_gradient), rate_error)),
                                     scale(cross(range_gradient, rate_gradient), height_error)),
                                 1 / determinant);
        if (norm(delta) < 1e-6) return array(point);
        point = add(point, delta);
      }
      throw std::invalid_argument("SAR contour did not converge on WGS84 height");
    }

    /// @brief Intersect a scene contour with the image plane; return fractional row and column.
    std::array<double, 2> to_image(Vec3 scene,
                                   const coordinates::ImageGrid& grid,
                                   Vec3 near_point) const {
      using namespace projection_detail;  // NOLINT(build/namespaces)
      const Vec3 row = vec(grid.row_step_m());
      const Vec3 column = vec(grid.column_step_m());
      const Vec3 origin = vec(grid.origin_m());
      const Vec3 normal = unit(cross(row, column));
      const Vec3 velocity_in_plane =
          subtract(velocity_mps, scale(normal, dot(velocity_mps, normal)));
      const double in_plane_speed = norm(velocity_in_plane);
      if (!(in_plane_speed > 1e-10 * norm(velocity_mps)))
        throw std::invalid_argument("SAR projection has indeterminate in-plane velocity");
      const Vec3 along = scale(velocity_in_plane, 1 / in_plane_speed);
      const Vec3 across = cross(normal, along);
      const auto target = contour(scene);
      const double height = dot(subtract(arp_m, origin), normal);
      const double along_distance =
          (height * dot(velocity_mps, normal) - target[0] * target[1]) / in_plane_speed;
      const double across_squared =
          target[0] * target[0] - height * height - along_distance * along_distance;
      if (!(across_squared >= 0))
        throw std::invalid_argument("SAR contour does not intersect the image plane");
      const Vec3 nadir = subtract(arp_m, scale(normal, height));
      const Vec3 point = add(add(nadir, scale(along, along_distance)),
                             scale(across,
                                   std::copysign(std::sqrt(across_squared),
                                                 dot(subtract(near_point, nadir), across))));
      const Vec3 displacement = subtract(point, origin);
      const double determinant = dot(cross(row, column), normal);
      return {dot(cross(displacement, column), normal) / determinant,
              dot(cross(row, displacement), normal) / determinant};
    }
  };

  /// @brief Resolve a slant-plane grid with an integer SCP pixel and rows increasing in range.
  inline coordinates::ImageGrid make_slant_plane(Vec3 scp,
                                                 const MonostaticProjection& projection,
                                                 std::int64_t rows,
                                                 std::int64_t columns,
                                                 double row_spacing,
                                                 double column_spacing) {
    using namespace projection_detail;  // NOLINT(build/namespaces)
    if (!(row_spacing > 0) || !(column_spacing > 0))
      throw std::invalid_argument("Slant-plane sample spacing must be positive");
    const Vec3 row = unit(subtract(scp, projection.arp_m));
    const Vec3 normal = slant_orientation(scp, projection.arp_m, projection.velocity_mps).normal;
    const Vec3 row_step = scale(row, row_spacing);
    const Vec3 column_step = scale(cross(normal, row), column_spacing);
    const Vec3 origin = subtract(subtract(scp, scale(row_step, static_cast<double>(rows / 2))),
                                 scale(column_step, static_cast<double>(columns / 2)));
    return {coordinates::CartesianFrame::ecef().frame(),
            array(origin),
            array(row_step),
            array(column_step),
            rows,
            columns};
  }
}  // namespace curf::signal
#endif  // CURF_SRC_SIGNAL_SAR_SLANT_PROJECTION_HPP_
