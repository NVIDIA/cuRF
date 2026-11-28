// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include "common/processing/metadata_regions.hpp"
#include "curf/coordinates/array_geometry.h"

#if defined(__CUDACC__)
#define CURF_SPATIAL_HD __host__ __device__
#else
#define CURF_SPATIAL_HD
#endif

namespace curf::detail {
  inline void check_spatial_metadata(std::span<const MetadataRegion> writable,
                                     std::span<const MetadataRegion> borrowed = {}) {
    for (std::size_t i = 0; i < writable.size(); ++i) {
      for (std::size_t j = 0; j < i; ++j) require_disjoint_metadata(writable[i], writable[j]);
      for (const auto input : borrowed) require_disjoint_metadata(writable[i], input);
    }
  }
  struct Aperture {
    curf_aperture description{};
    std::vector<std::int64_t> channels;
  };

  void validate_array(curf_array_view array);
  Aperture classify_array(curf_array_view array);

  struct AngleFrame {
    curf_direction first, second, up;
    bool polar, cosine;
  };

  AngleFrame angle_frame(curf_angle_convention convention);

  CURF_SPATIAL_HD inline double direction_dot(curf_direction a, curf_direction b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
  }

  CURF_SPATIAL_HD inline bool unit_direction(curf_direction value, double tolerance) {
    return std::abs(direction_dot(value, value) - 1) <= tolerance;
  }

  CURF_SPATIAL_HD inline bool to_direction(AngleFrame frame,
                                           double a,
                                           double b,
                                           double tolerance,
                                           curf_direction& result) {
    constexpr double half_pi = 1.57079632679489661923;
    if (!std::isfinite(a) || !std::isfinite(b)) return false;
    if (frame.cosine) {
      const double radius = a * a + b * b;
      if (radius > 1 + tolerance) return false;
      const double scale = radius > 1 ? 1 / std::sqrt(radius) : 1;
      result = {std::sqrt(std::fmax(0., 1 - radius)), a * scale, b * scale};
      return true;
    }
    if (frame.polar) b = half_pi - b;
    if (std::abs(b) > half_pi) return false;
    const double horizontal = std::abs(b) == half_pi ? 0 : std::cos(b);
    const double x = std::cos(a) * horizontal, y = std::sin(a) * horizontal, z = std::sin(b);
    result = {x * frame.first.x + y * frame.second.x + z * frame.up.x,
              x * frame.first.y + y * frame.second.y + z * frame.up.y,
              x * frame.first.z + y * frame.second.z + z * frame.up.z};
    return true;
  }

  CURF_SPATIAL_HD inline bool from_direction(AngleFrame frame,
                                             curf_direction value,
                                             double tolerance,
                                             double& a,
                                             double& b) {
    if (!unit_direction(value, tolerance)) return false;
    if (frame.cosine) {
      if (value.x < 0) return false;
      const double radius = std::hypot(value.y, value.z);
      const double scale = radius > 1 ? 1 / radius : 1;
      a = value.y * scale;
      b = value.z * scale;
      return true;
    }
    const double x = direction_dot(value, frame.first), y = direction_dot(value, frame.second);
    const double transverse = std::hypot(x, y);
    a = transverse == 0 ? 0. : std::atan2(y, x);
    b = std::atan2(direction_dot(value, frame.up), transverse);
    if (frame.polar) b = 1.57079632679489661923 - b;
    return true;
  }
}  // namespace curf::detail
#undef CURF_SPATIAL_HD
