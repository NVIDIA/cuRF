// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Clutter regions: parameters, shapes and the fixed ground lattice.
 *
 * Host configuration code. A region is an annular sector or a polygon on the ground plane
 * z = 0 of the scene frame. Its patches are the centers ((i + 1/2) d, (j + 1/2) d) of a
 * square lattice of spacing d that lie inside the shape (patch-center membership).
 */
#pragma once

#include <array>
#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/simulation/land/reflectivity.hpp>
#include <curf/simulation/land/terrain_presets.hpp>
#include <vector>

namespace curf::land_clutter {

  /** Largest region count and polygon vertex count (the schema's bounds). */
  inline constexpr std::size_t kMaxRegions = 256;
  inline constexpr std::size_t kMaxPolygonVertices = 1024;

  /** Coordinates, ranges and spacings must lie within this distance of the origin, m. */
  inline constexpr double kMaxCoordinateM = 1e9;
  inline constexpr double kMaxSpacingM = 1e5;

  /** Distribution shape bounds (schema and model): finite, nonzero draws. */
  inline constexpr double kMinimumKShape = 0.05, kMaximumKShape = 1000.0;
  inline constexpr double kMinimumWeibullShape = 0.1, kMaximumWeibullShape = 50.0;
  inline constexpr double kMinimumLognormalShape = 0.01, kMaximumLognormalShape = 8.0;

  /** Speed of light, m/s. */

  enum class ShapeKind : std::int32_t { annulus, polygon };

  /** An annular sector about a center; azimuth counterclockwise from +x, degrees. */
  struct Annulus {
    double center_x_m = 0, center_y_m = 0;
    double range_min_m = 0, range_max_m = 0;
    double azimuth_min_deg = -180, azimuth_span_deg = 360;
    bool full = true;  // span 360: no azimuth test
  };

  /** One region as configured (params.regions[i]). */
  struct RegionSpec {
    ShapeKind kind = ShapeKind::annulus;
    Annulus annulus{};
    std::vector<std::array<double, 2>> polygon;
    ReflectivitySpec terrain{};
    DistributionDefault distribution = kPresetDefaultDistribution;
    double wind_mps = 0;
    bool auto_spacing = true;
    double spacing_m = 0;  // when !auto_spacing
    std::uint64_t seed = 0;
  };

  /** The model's params. */
  struct ClutterSpec {
    std::vector<RegionSpec> regions;
    std::int64_t max_patches = 100000;
    std::int32_t motion_phasors = 32;
    bool unbounded_span = false;  // receive_span: unbounded (no receive-span culling)
    // GPS origin of the internal-motion clock; absent: the collection epoch at bind.
    bool has_motion_reference = false;
    std::int64_t motion_reference_epoch_gps_ns = 0;
  };

  /** One patch: its lattice indices (center ((i + 1/2) d, (j + 1/2) d)). */
  struct LatticeIndex {
    std::int32_t i, j;
  };

  /**
   * A status whose message has static storage duration: a thread-local buffer that the
   * next formatted message overwrites. The composer copies it at once. A message of the
   * form "$.<path>: <text>" names a path relative to the model.
   */
  Status formatted(StatusCode code, const char* format, ...) noexcept
      __attribute__((format(printf, 2, 3)));

  inline constexpr double kDegreesPerTurn = 360.0;

  // Shared shape validation used by the simulator's parameter adapter.
  bool finite_coordinate(double value) noexcept;
  void check_polygon(std::size_t region, const std::vector<std::array<double, 2>>& vertices);

  /** The patch center coordinate (i + 1/2) d, on the host exactly as on the device. */
  inline double lattice_center(std::int32_t index, double spacing_m) noexcept {
    return (static_cast<double>(index) + 0.5) * spacing_m;
  }

  /** Whether a ground point lies in the region. */
  bool contains(const RegionSpec& region, double x_m, double y_m) noexcept;

  /**
   * Visit the region's patches with spacing d, rows j ascending then i ascending; append
   * them to `out` when it is not null. Stops once the count exceeds `limit` (limit >= 0)
   * and returns that count; otherwise returns the region's patch count. Throws a Status
   * when the region's lattice indices would leave int32.
   */
  std::int64_t enumerate_patches(const RegionSpec& region,
                                 double spacing_m,
                                 std::int64_t limit,
                                 std::vector<LatticeIndex>* out);

  /**
   * What the per-block host checks need of a region's patch centers, built once at prepare:
   * the convex hull of the centers (counterclockwise) and, for an annulus, the smallest and
   * largest center radius about its center.
   */
  struct PatchBounds {
    std::vector<std::array<double, 2>> hull;
    bool annulus = false;
    double center_x_m = 0, center_y_m = 0, radius_min_m = 0, radius_max_m = 0;
  };

  /** Bounds of the patches `indices` (in lattice order) of a region with spacing d. */
  PatchBounds patch_bounds(const RegionSpec& region,
                           double spacing_m,
                           const std::vector<LatticeIndex>& indices);

  /**
   * Horizontal distances (m) from the box [x0, x1] x [y0, y1] to a region's patch centers:
   * `maximum_m` is the largest distance from any box point to any center (exact), and
   * `minimum_m` a lower bound on the smallest (0 when the box meets the hull; for an annulus
   * also the gap to the ring of center radii).
   */
  void box_distance_bounds(const PatchBounds& bounds,
                           double x0,
                           double x1,
                           double y0,
                           double y1,
                           double& minimum_m,
                           double& maximum_m) noexcept;

}  // namespace curf::land_clutter
