// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Crown geometry of one vegetation instance: the vertical extent of its crown above a
 * horizontal point, as heights above a given ground, for stamping the canopy layers. Crowns
 * follow the template shapes, stretched to the instance's semi-axes, sheared by the stem lean
 * and bounded by
 * an irregular edge r0 (1 + eps sum_m cos(m psi + phi_m) / sqrt(5)) / sqrt(1 + eps^2 / 2),
 * which keeps every crown's horizontal area and volume exact.
 */
#pragma once

#include <math.h>

#include <cstdint>

#include "generator/vegetation_templates.hpp"
#include "layers/layer_catalog.hpp"

namespace curf::terrain::vegetation {
  // A column thinner than this is not crown (keeps canopy base < top in every stamped cell).
  inline constexpr double kMinimumColumn_m = 1e-3;

  // Edge irregularity of one crown: amplitude eps and the mode phases as unit vectors.
  struct CrownEdge {
    double irregularity = 0.0;
    double phase_cos[kEdgeModeCount] = {1.0, 1.0, 1.0, 1.0, 1.0};
    double phase_sin[kEdgeModeCount] = {};
  };

  struct PreparedCrown {
    CrownShape shape;
    double stem_x_m;
    double stem_y_m;
    double cos_rotation;
    double sin_rotation;
    double semi_major_m;
    double semi_minor_m;
    double top_m;   // above ground
    double base_m;  // above ground
    double lean_x;  // horizontal offset per meter of height above ground
    double lean_y;
    double edge_amplitude;  // eps / sqrt(5)
    double edge_scale;      // 1 / sqrt(1 + eps^2 / 2)
    double phase_cos[kEdgeModeCount];
    double phase_sin[kEdgeModeCount];
    double reach_m;  // every covered point lies within this distance of the stem
  };

  struct CrownColumn {
    bool covered;
    float top_m;
    float base_m;
  };

  CURF_TERRAIN_HOST_DEVICE inline PreparedCrown prepare_crown(const VegetationInstance& instance,
                                                              const CrownEdge& edge) {
    PreparedCrown crown{};
    crown.shape = template_constants(static_cast<VegetationTemplate>(instance.template_id)).shape;
    crown.stem_x_m = instance.x_m;
    crown.stem_y_m = instance.y_m;
    crown.cos_rotation = ::cos(static_cast<double>(instance.crown_rotation_rad));
    crown.sin_rotation = ::sin(static_cast<double>(instance.crown_rotation_rad));
    crown.semi_major_m = instance.crown_semi_major_m;
    crown.semi_minor_m = instance.crown_semi_minor_m;
    crown.top_m = instance.height_m;
    crown.base_m = instance.crown_base_m;
    const double lean_slope = ::tan(static_cast<double>(instance.lean_angle_rad));
    crown.lean_x = lean_slope * ::cos(static_cast<double>(instance.lean_azimuth_rad));
    crown.lean_y = lean_slope * ::sin(static_cast<double>(instance.lean_azimuth_rad));
    crown.edge_amplitude = edge.irregularity / ::sqrt(static_cast<double>(kEdgeModeCount));
    crown.edge_scale = 1.0 / ::sqrt(1.0 + 0.5 * edge.irregularity * edge.irregularity);
    for (int m = 0; m < kEdgeModeCount; ++m) {
      crown.phase_cos[m] = edge.phase_cos[m];
      crown.phase_sin[m] = edge.phase_sin[m];
    }
    if (crown.shape == CrownShape::extruded_half_ellipse) {
      crown.reach_m =
          ::sqrt(crown.semi_major_m * crown.semi_major_m + crown.semi_minor_m * crown.semi_minor_m);
    } else {
      const double largest_edge = (1.0 + crown.edge_amplitude * kEdgeModeCount) * crown.edge_scale;
      crown.reach_m = largest_edge * crown.semi_major_m + crown.top_m * lean_slope;
    }
    return crown;
  }

  namespace detail {
    // The part of [low, high] where a t^2 + 2 b t + c <= 0, for the convex crown sections
    // below (a single interval there). False when empty.
    CURF_TERRAIN_HOST_DEVICE inline bool quadratic_interval(double a,
                                                            double b,
                                                            double c,
                                                            double low,
                                                            double high,
                                                            double& first,
                                                            double& last) {
      constexpr double kFlat = 1e-300;
      if (a > kFlat || a < -kFlat) {
        const double discriminant = b * b - a * c;
        if (discriminant < 0.0) {
          if (a > 0.0) return false;
          first = low;  // a < 0 and no root: the quadratic is negative everywhere
          last = high;
          return low <= high;
        }
        const double root = ::sqrt(discriminant);
        const double r1 = (-b - root) / a;
        const double r2 = (-b + root) / a;
        const double small = r1 < r2 ? r1 : r2;
        const double large = r1 < r2 ? r2 : r1;
        if (a > 0.0) {
          first = small > low ? small : low;
          last = large < high ? large : high;
          return first <= last;
        }
        // a < 0: the two rays t <= small and t >= large; the upper one is the crown's.
        first = large > low ? large : low;
        last = high;
        if (first <= last) return true;
        first = low;
        last = small < high ? small : high;
        return first <= last;
      }
      if (b > 0.0) {
        first = low;
        const double bound = -c / (2.0 * b);
        last = bound < high ? bound : high;
      } else if (b < 0.0) {
        const double bound = -c / (2.0 * b);
        first = bound > low ? bound : low;
        last = high;
      } else {
        if (c > 0.0) return false;
        first = low;
        last = high;
      }
      return first <= last;
    }

    // Edge factor at the direction (cos psi, sin psi) of the normalized crown plane.
    CURF_TERRAIN_HOST_DEVICE inline double edge_factor(const PreparedCrown& crown,
                                                       double cos_psi,
                                                       double sin_psi) {
      if (crown.edge_amplitude == 0.0) return 1.0;
      // e^{i m psi} for m = 3..7 by repeated multiplication.
      double power_cos = cos_psi * cos_psi - sin_psi * sin_psi;
      double power_sin = 2.0 * cos_psi * sin_psi;
      double modulation = 0.0;
      for (int m = 0; m < kEdgeModeCount; ++m) {
        const double next_cos = power_cos * cos_psi - power_sin * sin_psi;
        const double next_sin = power_sin * cos_psi + power_cos * sin_psi;
        power_cos = next_cos;
        power_sin = next_sin;
        modulation += power_cos * crown.phase_cos[m] - power_sin * crown.phase_sin[m];
      }
      return (1.0 + crown.edge_amplitude * modulation) * crown.edge_scale;
    }
  }  // namespace detail

  /**
   * The crown's vertical extent above the point (stem + (dx_m, dy_m)), m above a ground that
   * lies ground_offset_m below the stem's ground (the stem's ground elevation minus the
   * ground's; 0 gives heights above the stem's ground). The base is clamped at that ground; a
   * point where the crown lies at or below it is not covered. In the crown's normalized plane
   * (rotated to its axes, divided by the semi-axes) a horizontal slice at height z is the
   * template's profile rho(z) around the leaned center z (lean_x, lean_y), scaled by the edge
   * factor at the point's direction from the mid-crown center.
   */
  CURF_TERRAIN_HOST_DEVICE inline CrownColumn crown_column(const PreparedCrown& crown,
                                                           double dx_m,
                                                           double dy_m,
                                                           double ground_offset_m) {
    const CrownColumn empty{false, 0.0f, 0.0f};
    const double along_m = crown.cos_rotation * dx_m + crown.sin_rotation * dy_m;
    const double across_m = -crown.sin_rotation * dx_m + crown.cos_rotation * dy_m;
    double top = 0.0;
    double base = 0.0;

    if (crown.shape == CrownShape::extruded_half_ellipse) {
      if (::fabs(along_m) > crown.semi_major_m || ::fabs(across_m) > crown.semi_minor_m)
        return empty;
      const double across = across_m / crown.semi_minor_m;
      top = crown.top_m * ::sqrt(1.0 - across * across);
    } else {
      double wx = along_m / crown.semi_major_m;
      double wy = across_m / crown.semi_minor_m;
      double sx = (crown.cos_rotation * crown.lean_x + crown.sin_rotation * crown.lean_y) /
                  crown.semi_major_m;
      double sy = (-crown.sin_rotation * crown.lean_x + crown.cos_rotation * crown.lean_y) /
                  crown.semi_minor_m;
      const double middle_m = crown.shape == CrownShape::half_ellipsoid
                                  ? 0.5 * crown.top_m
                                  : 0.5 * (crown.top_m + crown.base_m);
      const double rx = wx - middle_m * sx;
      const double ry = wy - middle_m * sy;
      const double radius = ::sqrt(rx * rx + ry * ry);
      const double factor =
          radius > 0.0 ? detail::edge_factor(crown, rx / radius, ry / radius) : 1.0;
      wx /= factor;
      wy /= factor;
      sx /= factor;
      sy /= factor;
      const double lean_squared = sx * sx + sy * sy;
      double first = 0.0;
      double last = 0.0;

      if (crown.shape == CrownShape::cone_on_cylinder) {
        // Cylinder z in [base, joint], |w - z s| <= 1; cone z in [joint, top] with
        // |w - z s| <= (top - z) / k, solved in zeta = top - z.
        const double length_m = crown.top_m - crown.base_m;
        const double joint_m = crown.base_m + kConiferCylinderFraction * length_m;
        const double cone_m = (1.0 - kConiferCylinderFraction) * length_m;
        bool any = false;
        if (detail::quadratic_interval(lean_squared,
                                       -(wx * sx + wy * sy),
                                       wx * wx + wy * wy - 1.0,
                                       crown.base_m,
                                       joint_m,
                                       first,
                                       last)) {
          base = first;
          top = last;
          any = true;
        }
        const double vx = wx - crown.top_m * sx;
        const double vy = wy - crown.top_m * sy;
        if (detail::quadratic_interval(lean_squared - 1.0 / (cone_m * cone_m),
                                       vx * sx + vy * sy,
                                       vx * vx + vy * vy,
                                       0.0,
                                       cone_m,
                                       first,
                                       last)) {
          const double cone_base = crown.top_m - last;
          const double cone_top = crown.top_m - first;
          base = any && base < cone_base ? base : cone_base;
          top = any && top > cone_top ? top : cone_top;
          any = true;
        }
        if (!any) return empty;
      } else {
        // Ellipsoid around the mid-crown height (the shrub's half-ellipsoid is centered on
        // the ground and clipped to z >= 0): |u - zeta s|^2 + (zeta / c)^2 <= 1.
        const bool on_ground = crown.shape == CrownShape::half_ellipsoid;
        const double center_m = on_ground ? 0.0 : 0.5 * (crown.top_m + crown.base_m);
        const double vertical_m = on_ground ? crown.top_m : 0.5 * (crown.top_m - crown.base_m);
        const double ux = wx - center_m * sx;
        const double uy = wy - center_m * sy;
        if (!detail::quadratic_interval(lean_squared + 1.0 / (vertical_m * vertical_m),
                                        -(ux * sx + uy * sy),
                                        ux * ux + uy * uy - 1.0,
                                        on_ground ? 0.0 : -vertical_m,
                                        vertical_m,
                                        first,
                                        last))
          return empty;
        base = center_m + first;
        top = center_m + last;
      }
    }

    top = (top < crown.top_m ? top : crown.top_m) + ground_offset_m;
    base += ground_offset_m;
    base = base > 0.0 ? base : 0.0;
    if (!(top - base > kMinimumColumn_m)) return empty;  // also a nonfinite ground
    return {true, static_cast<float>(top), static_cast<float>(base)};
  }
}  // namespace curf::terrain::vegetation
