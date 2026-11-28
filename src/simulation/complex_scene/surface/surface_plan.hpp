// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The host plan of one surface patch, for spectral and static surfaces: a cluster's
 *        footprint and top, the patch's reference height, half span, slope bound and fitted
 *        plane, the rectangle they ask for, the horizon search and the union step's merge and
 *        clamp. Used by SurfacePatches::plan.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <limits>
#include <vector>

namespace curf::complex_scene {

  // An axis-aligned rectangle in the scene's x, y (m).
  struct Rectangle {
    double x0 = std::numeric_limits<double>::infinity();
    double y0 = std::numeric_limits<double>::infinity();
    double x1 = -std::numeric_limits<double>::infinity();
    double y1 = -std::numeric_limits<double>::infinity();

    void add(double x, double y) {
      x0 = std::min(x0, x);
      y0 = std::min(y0, y);
      x1 = std::max(x1, x);
      y1 = std::max(y1, y);
    }
    void add(const Rectangle& other) {
      add(other.x0, other.y0);
      add(other.x1, other.y1);
    }
    bool overlaps(const Rectangle& other) const {
      return x0 <= other.x1 && other.x0 <= x1 && y0 <= other.y1 && other.y0 <= y1;
    }
    // The rectangle grown by dx on both x sides and dy on both y sides.
    Rectangle grown(double dx, double dy) const { return {x0 - dx, y0 - dy, x1 + dx, y1 + dy}; }
    // The rectangle and its copy moved by (dx, dy).
    Rectangle swept(double dx, double dy) const {
      Rectangle out = *this;
      out.add(x0 + dx, y0 + dy);
      out.add(x1 + dx, y1 + dy);
      return out;
    }
  };

  // One mesh (or cluster) over one interval: its footprint and top.
  struct MeshSpan {
    Rectangle footprint;
    double z_low_m = std::numeric_limits<double>::infinity();
    double z_top_m = -std::numeric_limits<double>::infinity();
  };

  // A patch's height reference for the plan: the reference height h, the half span s
  // of the vertex elevations about it, and the slope bound g, with the lowest and highest
  // vertex elevation of a static patch (0 for a spectral one). A static patch also carries
  // its least-squares plane z = plane_z_m + plane_a (x - plane_x_m) + plane_b (y - plane_y_m)
  // (plane_x_m, plane_y_m the lattice rectangle's center), the largest vertex distance from
  // it (residual_m, s_r) and the largest triangle gradient's distance from (plane_a, plane_b)
  // (residual_slope, g_r).
  struct PatchHeights {
    double reference_m = 0.0;
    double span_m = 0.0;
    double slope = 0.0;
    double lowest_m = 0.0;
    double highest_m = 0.0;
    double plane_z_m = 0.0;
    double plane_a = 0.0;
    double plane_b = 0.0;
    double plane_x_m = 0.0;
    double plane_y_m = 0.0;
    double residual_m = 0.0;
    double residual_slope = 0.0;
  };

  // The share of the grazing angle the slope rule keeps at least.
  inline constexpr double kPatchGrazingFloorFraction = 0.25;

  inline constexpr char kLookDown[] =
      "complex scene scene_sbr: the radar must look down on the surface";
  inline constexpr char kCalmBeyondExtent[] =
      "complex scene scene_sbr: the meshes' calm specular points reach beyond "
      "surface_patch.max_extent_m; raise max_extent_m";

  // What a cluster's plan looked toward: its calm rectangle (the part a cut must keep), the
  // horizontal direction of the radar side (unit, or the plane rule's in-plane direction)
  // and the grazing angle it was planned at (the lowest over the interval's looks).
  struct PatchPlanLook {
    Rectangle calm;
    double toward_x = 0.0;
    double toward_y = 0.0;
    double grazing_rad = 0.0;
  };

  /**
   * The patch rectangle of one cluster over the radar positions radar_m[first .. end) for
   * the heights: grazing psi = atan2(radar_z - h, horizontal), lowest over the looks;
   * top = max(z_top, h); rise = (top - h) + s; margin 2 spacing + s; lateral growth
   * 2 g rise across the radar direction; calm reach (top - h) / tan psi, whose grown
   * rectangle must fit max_extent_m (work_limit); reach rise / tan(max(psi - 2 g,
   * psi / 4)); cut to max_extent_m on the radar side. invalid_argument when the radar does
   * not look down on the surface.
   *
   * With a finite ground_m (a static surface: its highest elevation over the cluster's
   * footprint) the sweep toward the radar is also at least (ground_m - z_low) /
   * tan(psi_eff): a ray from a mesh point below the surface toward the radar crosses the
   * surface within it, so the patch hides that point. The rectangle then contains the one
   * without ground_m; ground_m does not depend on the patch, so the static plan's iteration
   * gains no feedback from it.
   *
   * With h = 0, s = 4 sigma_eta and g = kSlopeSigmas s_rms and no ground_m (a spectral
   * surface) the reference height changes no bit of the result: x - 0.0 and x + 0.0 are x,
   * and 2 (2 s_rms) is 2 * 2 * s_rms (power-of-two factors). look, when given, receives the
   * calm rectangle, the radar direction and the grazing angle; it changes no value.
   */
  inline Status surface_patch_rectangle(const MeshSpan& span,
                                        const PatchHeights& heights,
                                        const std::array<double, 3>* radar_m,
                                        std::size_t first,
                                        std::size_t end,
                                        double spacing_m,
                                        double max_extent_m,
                                        Rectangle& patch,
                                        double ground_m = -std::numeric_limits<double>::infinity(),
                                        PatchPlanLook* look = nullptr) noexcept {
    const double margin_m = 2.0 * spacing_m + heights.span_m;
    const double center_x = 0.5 * (span.footprint.x0 + span.footprint.x1);
    const double center_y = 0.5 * (span.footprint.y0 + span.footprint.y1);
    // The lowest grazing of the interval over the reference height, and the horizontal
    // direction to the radar there.
    double grazing_rad = std::numeric_limits<double>::infinity();
    double toward_x = 0.0, toward_y = 0.0;
    for (std::size_t look = first; look < end; ++look) {
      const double dx = radar_m[look][0] - center_x, dy = radar_m[look][1] - center_y;
      const double horizontal_m = std::hypot(dx, dy);
      const double grazing = std::atan2(radar_m[look][2] - heights.reference_m, horizontal_m);
      if (grazing < grazing_rad && horizontal_m > 0.0) {
        grazing_rad = grazing;
        toward_x = dx / horizontal_m;
        toward_y = dy / horizontal_m;
      }
    }
    if (!(grazing_rad > 0.0) || !std::isfinite(grazing_rad))
      return failure(StatusCode::invalid_argument, kLookDown);
    const double top_m = std::max(span.z_top_m, heights.reference_m);
    const double rise_m = (top_m - heights.reference_m) + heights.span_m;
    // A cross slope s turns a reflected ray sideways by 2 s per unit of rise, so the
    // sides across the radar direction grow by lateral_m, and every side by the margin.
    const double lateral_m = 2.0 * heights.slope * rise_m;
    const double grow_x_m = lateral_m * std::abs(toward_y) + margin_m;
    const double grow_y_m = lateral_m * std::abs(toward_x) + margin_m;
    // The calm specular reach, grown, must fit the cap, so the cut below never trims it.
    const double calm_reach_m = (top_m - heights.reference_m) / std::tan(grazing_rad);
    const Rectangle calm = span.footprint.swept(calm_reach_m * toward_x, calm_reach_m * toward_y)
                               .grown(grow_x_m, grow_y_m);
    if (calm.x1 - calm.x0 > max_extent_m || calm.y1 - calm.y0 > max_extent_m)
      return failure(StatusCode::work_limit, kCalmBeyondExtent);
    if (look != nullptr) *look = {calm, toward_x, toward_y, grazing_rad};
    const double effective_rad =
        std::max(grazing_rad - 2.0 * heights.slope, kPatchGrazingFloorFraction * grazing_rad);
    double reach_m = rise_m / std::tan(effective_rad);
    if (std::isfinite(ground_m) && ground_m > span.z_low_m)
      reach_m = std::max(reach_m, (ground_m - span.z_low_m) / std::tan(effective_rad));
    patch = span.footprint.swept(reach_m * toward_x, reach_m * toward_y).grown(grow_x_m, grow_y_m);
    // Cut on the radar side. The patch and the calm rectangle share their far side, so the
    // cut keeps the calm rectangle.
    if (patch.x1 - patch.x0 > max_extent_m) {
      if (toward_x < 0.0)
        patch.x0 = patch.x1 - max_extent_m;
      else
        patch.x1 = patch.x0 + max_extent_m;
    }
    if (patch.y1 - patch.y0 > max_extent_m) {
      if (toward_y < 0.0)
        patch.y0 = patch.y1 - max_extent_m;
      else
        patch.y1 = patch.y0 + max_extent_m;
    }
    return success();
  }

  /**
   * The horizontal grazing psi_h over ground_m (the lowest over radar_m[first .. end)) and
   * the unit horizontal direction toward the radar at that look, as surface_patch_rectangle
   * finds them over the reference height. invalid_argument when the radar
   * does not look down on ground_m.
   */
  inline Status horizon_look(const MeshSpan& span,
                             const std::array<double, 3>* radar_m,
                             std::size_t first,
                             std::size_t end,
                             double ground_m,
                             double& grazing_rad,
                             double& toward_x,
                             double& toward_y) noexcept {
    const double center_x = 0.5 * (span.footprint.x0 + span.footprint.x1);
    const double center_y = 0.5 * (span.footprint.y0 + span.footprint.y1);
    grazing_rad = std::numeric_limits<double>::infinity();
    toward_x = toward_y = 0.0;
    for (std::size_t look = first; look < end; ++look) {
      const double dx = radar_m[look][0] - center_x, dy = radar_m[look][1] - center_y;
      const double horizontal_m = std::hypot(dx, dy);
      const double grazing = std::atan2(radar_m[look][2] - ground_m, horizontal_m);
      if (grazing < grazing_rad && horizontal_m > 0.0) {
        grazing_rad = grazing;
        toward_x = dx / horizontal_m;
        toward_y = dy / horizontal_m;
      }
    }
    if (!(grazing_rad > 0.0) || !std::isfinite(grazing_rad))
      return failure(StatusCode::invalid_argument, kLookDown);
    return success();
  }

  // The horizon search of one cluster: from n_x points on each footprint edge
  // along x and n_y on each along y (n = ceil(edge / spacing) + 1, corners included), samples
  // at d = m spacing, m = 1 .. steps, along the horizontal direction toward the radar.
  struct HorizonSearch {
    std::uint32_t edge_points_x = 1;
    std::uint32_t edge_points_y = 1;
    std::uint32_t steps = 0;

    std::uint64_t starts() const noexcept { return 2ull * edge_points_x + 2ull * edge_points_y; }
    std::uint64_t points() const noexcept { return starts() * steps; }
  };

  inline HorizonSearch horizon_search(const Rectangle& footprint,
                                      double spacing_m,
                                      double max_extent_m) noexcept {
    HorizonSearch search;
    search.edge_points_x =
        static_cast<std::uint32_t>(std::ceil((footprint.x1 - footprint.x0) / spacing_m)) + 1;
    search.edge_points_y =
        static_cast<std::uint32_t>(std::ceil((footprint.y1 - footprint.y0) / spacing_m)) + 1;
    search.steps = static_cast<std::uint32_t>(std::floor(max_extent_m / spacing_m));
    return search;
  }

  // The horizon reach H from the largest blocking step m (0: none blocks): m spacing +
  // spacing, at most max_extent_m.
  inline double horizon_reach_m(std::uint32_t largest_step,
                                double spacing_m,
                                double max_extent_m) noexcept {
    if (largest_step == 0) return 0.0;
    return std::min(double(largest_step) * spacing_m + spacing_m, max_extent_m);
  }

  /**
   * A static patch's specular rectangle of one cluster over radar_m[first .. end), with
   * ground_m the highest elevation over the cluster's snapped footprint and the horizontal
   * look (horizon_rad, horizon_x, horizon_y) over it (horizon_look). The horizon reach is not
   * part of it (horizon_sweep).
   *
   * A flat patch (lowest_m == highest_m) is surface_patch_rectangle with ground_m, bit for
   * bit. Otherwise the plane rule: n the fitted plane's unit normal, psi_p the lowest grazing
   * over the plane seen from the footprint's center on the plane, t its in-plane direction
   * toward the radar (t_xy its horizontal part, u = t_xy / |t_xy|); d_top the highest corner
   * of the footprint at z_top above the plane (along n), rise = d_top + s_r, margin
   * 2 spacing + s_r; reach rise / tan(max(psi_p - 2 g_r, psi_p / 4)) along t_xy, bury =
   * max(0, ground - z_low) / tan(max(psi_h - 2 g_r, psi_h / 4)) along the horizontal
   * direction; grown on every side by foot = rise |(a, b)| / N plus the margin and across u
   * by 2 g_r rise. The calm rectangle (the footprint swept by d_top / tan psi_p along t_xy,
   * grown by foot and the margin) must fit max_extent_m (work_limit); the cut to
   * max_extent_m is on the radar side (u), as in surface_patch_rectangle. invalid_argument
   * when the radar does not look down on the plane.
   */
  inline Status static_patch_rectangle(const MeshSpan& span,
                                       const PatchHeights& heights,
                                       const std::array<double, 3>* radar_m,
                                       std::size_t first,
                                       std::size_t end,
                                       double spacing_m,
                                       double max_extent_m,
                                       double ground_m,
                                       double horizon_rad,
                                       double horizon_x,
                                       double horizon_y,
                                       Rectangle& patch,
                                       PatchPlanLook& look) noexcept {
    const Rectangle& footprint = span.footprint;
    if (heights.lowest_m == heights.highest_m)
      return surface_patch_rectangle(span,
                                     heights,
                                     radar_m,
                                     first,
                                     end,
                                     spacing_m,
                                     max_extent_m,
                                     patch,
                                     ground_m,
                                     &look);

    const double a = heights.plane_a, b = heights.plane_b;
    const double norm = std::sqrt(1.0 + a * a + b * b);
    const double normal[3] = {-a / norm, -b / norm, 1.0 / norm};
    const auto plane_z = [&](double x, double y) {
      return heights.plane_z_m + a * (x - heights.plane_x_m) + b * (y - heights.plane_y_m);
    };
    const double center_x = 0.5 * (footprint.x0 + footprint.x1);
    const double center_y = 0.5 * (footprint.y0 + footprint.y1);
    const double center_z = plane_z(center_x, center_y);
    // The lowest grazing over the plane, and the in-plane direction toward the radar there.
    double lowest_sine = std::numeric_limits<double>::infinity();
    double toward[3] = {0.0, 0.0, 0.0};
    for (std::size_t index = first; index < end; ++index) {
      const double w[3] = {radar_m[index][0] - center_x,
                           radar_m[index][1] - center_y,
                           radar_m[index][2] - center_z};
      const double length = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
      if (!(length > 0.0)) continue;
      const double unit[3] = {w[0] / length, w[1] / length, w[2] / length};
      const double sine = normal[0] * unit[0] + normal[1] * unit[1] + normal[2] * unit[2];
      if (sine < lowest_sine) {
        lowest_sine = sine;
        for (int axis = 0; axis < 3; ++axis) toward[axis] = unit[axis] - sine * normal[axis];
      }
    }
    if (!std::isfinite(lowest_sine)) return failure(StatusCode::invalid_argument, kLookDown);
    const double grazing_rad = std::asin(std::min(lowest_sine, 1.0));
    if (!(grazing_rad > 0.0)) return failure(StatusCode::invalid_argument, kLookDown);
    // Straight down the normal there is no direction toward the radar (and no reach).
    const double cosine = std::cos(grazing_rad);
    const double t_x = cosine > 0.0 ? toward[0] / cosine : 0.0;
    const double t_y = cosine > 0.0 ? toward[1] / cosine : 0.0;
    const double t_xy = std::hypot(t_x, t_y);
    const double u_x = t_xy > 0.0 ? t_x / t_xy : 0.0, u_y = t_xy > 0.0 ? t_y / t_xy : 0.0;

    // The highest footprint corner at z_top above the plane, along the normal.
    double top_m = 0.0;
    for (const double x : {footprint.x0, footprint.x1})
      for (const double y : {footprint.y0, footprint.y1})
        top_m = std::max(top_m, (span.z_top_m - plane_z(x, y)) / norm);
    const double rise_m = top_m + heights.residual_m;
    const double margin_m = 2.0 * spacing_m + heights.residual_m;
    const double foot_m = rise_m * std::hypot(a, b) / norm;
    const double lateral_m = 2.0 * heights.residual_slope * rise_m;
    const double grow_x_m = lateral_m * std::abs(u_y) + foot_m + margin_m;
    const double grow_y_m = lateral_m * std::abs(u_x) + foot_m + margin_m;

    const double calm_reach_m = top_m / std::tan(grazing_rad);
    const Rectangle calm = footprint.swept(calm_reach_m * t_x, calm_reach_m * t_y)
                               .grown(foot_m + margin_m, foot_m + margin_m);
    if (calm.x1 - calm.x0 > max_extent_m || calm.y1 - calm.y0 > max_extent_m)
      return failure(StatusCode::work_limit, kCalmBeyondExtent);
    look = {calm, u_x, u_y, grazing_rad};

    const double effective_rad = std::max(grazing_rad - 2.0 * heights.residual_slope,
                                          kPatchGrazingFloorFraction * grazing_rad);
    const double reach_m = rise_m / std::tan(effective_rad);
    const double horizon_effective_rad = std::max(horizon_rad - 2.0 * heights.residual_slope,
                                                  kPatchGrazingFloorFraction * horizon_rad);
    const double bury_m = std::max(0.0, ground_m - span.z_low_m) / std::tan(horizon_effective_rad);
    patch = footprint.swept(reach_m * t_x, reach_m * t_y);
    patch.add(footprint.swept(bury_m * horizon_x, bury_m * horizon_y));
    patch = patch.grown(grow_x_m, grow_y_m);
    if (patch.x1 - patch.x0 > max_extent_m) {
      if (u_x < 0.0)
        patch.x0 = patch.x1 - max_extent_m;
      else
        patch.x1 = patch.x0 + max_extent_m;
    }
    if (patch.y1 - patch.y0 > max_extent_m) {
      if (u_y < 0.0)
        patch.y0 = patch.y1 - max_extent_m;
      else
        patch.y1 = patch.y0 + max_extent_m;
    }
    return success();
  }

  /**
   * The occluder rectangle of a cluster's horizon reach H: its footprint
   * swept by H along the horizontal direction toward the radar, grown by margin_m (2 spacing
   * plus the half span s of a flat patch, or the residual s_r of a fitted one). Planned after
   * the specular iteration has settled; it never feeds a patch's heights. Empty for H = 0.
   */
  inline Rectangle horizon_sweep(const Rectangle& footprint,
                                 double horizon_m,
                                 double horizon_x,
                                 double horizon_y,
                                 double margin_m) noexcept {
    if (!(horizon_m > 0.0)) return Rectangle{};
    return footprint.swept(horizon_m * horizon_x, horizon_m * horizon_y).grown(margin_m, margin_m);
  }

  // A rectangle snapped to the lattice: cells [i0, i1) x [j0, j1).
  struct LatticeBox {
    std::int64_t i0, j0, i1, j1;

    bool operator==(const LatticeBox&) const = default;
    void add(const LatticeBox& other) {
      i0 = std::min(i0, other.i0);
      j0 = std::min(j0, other.j0);
      i1 = std::max(i1, other.i1);
      j1 = std::max(j1, other.j1);
    }
    // Whether the boxes share a cell.
    bool shares_cell(const LatticeBox& other) const {
      return i0 < other.i1 && other.i0 < i1 && j0 < other.j1 && other.j0 < j1;
    }
    bool contains(const LatticeBox& other) const {
      return i0 <= other.i0 && other.i1 <= i1 && j0 <= other.j0 && other.j1 <= j1;
    }
  };

  // One cluster as the union step sees it: its snapped calm rectangle and its plan's radar
  // direction and grazing (PatchPlanLook).
  struct ClusterBox {
    LatticeBox calm;
    double toward_x;
    double toward_y;
    double grazing_rad;
  };

  /**
   * The steps after a static plan pass's union, in this order: boxes that
   * share a cell merge into their union until none do (box_of_cluster follows); each side
   * longer than max_cells is cut to max_cells on the radar side (the direction of the member
   * cluster with the lowest grazing), keeping the far side; work_limit when a cut removes a
   * cell of a member's calm rectangle. Afterwards no two boxes share a cell and every side
   * is at most max_cells.
   */
  inline Status unite_and_clamp(std::vector<LatticeBox>& boxes,
                                std::vector<std::size_t>& box_of_cluster,
                                const std::vector<ClusterBox>& clusters,
                                std::int64_t max_cells) {
    for (bool merged = true; merged;) {
      merged = false;
      for (std::size_t first = 0; first < boxes.size() && !merged; ++first)
        for (std::size_t second = first + 1; second < boxes.size() && !merged; ++second)
          if (boxes[first].shares_cell(boxes[second])) {
            boxes[first].add(boxes[second]);
            boxes.erase(boxes.begin() + std::ptrdiff_t(second));
            for (std::size_t& box : box_of_cluster) {
              if (box == second)
                box = first;
              else if (box > second)
                --box;
            }
            merged = true;
          }
    }
    for (std::size_t index = 0; index < boxes.size(); ++index) {
      const ClusterBox* lowest = nullptr;
      for (std::size_t cluster = 0; cluster < clusters.size(); ++cluster)
        if (box_of_cluster[cluster] == index &&
            (lowest == nullptr || clusters[cluster].grazing_rad < lowest->grazing_rad))
          lowest = &clusters[cluster];
      if (lowest == nullptr) continue;
      LatticeBox& box = boxes[index];
      if (box.i1 - box.i0 > max_cells) {
        if (lowest->toward_x < 0.0)
          box.i0 = box.i1 - max_cells;
        else
          box.i1 = box.i0 + max_cells;
      }
      if (box.j1 - box.j0 > max_cells) {
        if (lowest->toward_y < 0.0)
          box.j0 = box.j1 - max_cells;
        else
          box.j1 = box.j0 + max_cells;
      }
      for (std::size_t cluster = 0; cluster < clusters.size(); ++cluster)
        if (box_of_cluster[cluster] == index && !box.contains(clusters[cluster].calm))
          return failure(StatusCode::work_limit, kCalmBeyondExtent);
    }
    return success();
  }

}  // namespace curf::complex_scene
