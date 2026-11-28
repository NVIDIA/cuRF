// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief A vessel's thin-ship Kelvin source from its closed hull mesh (host setup): the exact
 * horizontal slices of the hull below the rest waterline, the panelized continuous half-breadth,
 * the half-breadth jumps grouped into sheets, and the validity statistics of thin-ship theory.
 * The source is unscaled thin-ship theory; the Kelvin field multiplies it by the vessel's
 * amplitude scale (kKelvinAmplitudeScale unless overridden) before upload.
 * The mesh frame is the body frame: x toward the bow, y to port, z up, rest waterline z = 0.
 */
#pragma once

#include <cstdint>
#include <curf/simulation/interfaces.hpp>
#include <vector>

namespace curf::wake::kelvin {

  // The global Kelvin amplitude calibration: the inverse geometric mean of the thin-ship
  // pooled wave-window R_A on KCS, DTMB 5415 and Series 60, to three significant figures.
  inline constexpr double kKelvinAmplitudeScale = 0.407;

  // One sheet of half-breadth jumps at one body x on consecutive rows. Its depth profile
  // dY(z) is piecewise linear through (depth_m, jump_m), depth ascending, and is integrated
  // against exp(kappa z) in closed form.
  struct SourceSheet {
    double x_m = 0.0;
    bool aft_facing = false;  // dY > 0 going forward: the body ends going aft (a transom)
    int rows = 0;
    std::vector<double> depth_m;
    std::vector<double> jump_m;
  };

  // The source for a unit speed through water: the continuous half-breadth Yc on an
  // N_x x N_z panel grid, and the jump sheets. Each row band is integrated in depth by
  // Simpson's rule over slices at its edges and center (2 N_z + 1 slices, slice r at
  // z = -r dz / 2); on each slice, panel i carries (Yc(x_i+1) - Yc(x_i)) / 2 pi and its first
  // moment int (x - x_c) Yc' dx / 2 pi, so the panel's x-transform is exact for a half-breadth
  // quadratic across the panel.
  struct HullSource {
    int nx = 0;
    int nz = 0;
    double x_min_m = 0.0;
    double dx_m = 0.0;
    double dz_m = 0.0;
    std::vector<double> slice_depth_m;   // [2 nz + 1]
    std::vector<double> slice_weight_m;  // Simpson weights, summing to the draft
    std::vector<double> strength;        // [2 nz + 1][nx]
    std::vector<double> moment;          // [2 nz + 1][nx]
    std::vector<SourceSheet> sheets;     // ascending x
    int jump_rows = 0;                   // rows over every sheet
  };

  // Hull particulars and the validity statistics (independent of the panel grid).
  struct HullGeometry {
    double x_min_m = 0.0;  // the underwater x range, which the panel grid spans
    double x_max_m = 0.0;
    double length_m = 0.0;  // waterline length of the z = 0 slice
    double beam_m = 0.0;    // largest waterline breadth
    double draft_m = 0.0;   // deepest immersed point
    // V / (length_m beam_m draft_m), V the exact volume of the triangulated mesh below z = 0.
    double block_coefficient = 0.0;
    // The mesh volume disagreed with the section-area volume by more than 2 %, so C_B uses the
    // section areas (a double-sided, mixed-winding or overlapping-shell mesh).
    bool volume_from_sections = false;
    double rms_slope = 0.0;
    double max_slope = 0.0;
    double bluff_share = 0.0;
    double transom_x_m = 0.0;  // aftmost waterline point
    double transom_beam_m = 0.0;
    double transom_draft_m = 0.0;
    double transom_area_m2 = 0.0;
    double transom_area_ratio = 0.0;  // A_T / A_M, A_M the largest section area
    bool has_transom = false;         // A_T / A_M >= 0.05
  };

  // The underwater triangles of a hull mesh with bucket indexes for slicing. Construction
  // throws std::invalid_argument for a mesh with no triangle below z = 0 or an out-of-range
  // vertex index.
  class HullSlicer {
   public:
    explicit HullSlicer(const IRigidMesh& mesh);

    HullGeometry geometry() const;
    HullSource source(const HullGeometry& geometry, int nx, int nz) const;

    // The half-breadth of the horizontal slice at z, at each x.
    std::vector<double> half_breadths(double z_m, const std::vector<double>& x_m) const;

   private:
    struct Triangle {
      double vertex[3][3];
      double low[3];
      double high[3];
    };
    class Slice;

    Slice horizontal_slice(double z_m) const;
    Slice vertical_slice(double x_m) const;
    // Area below z = 0, largest half-breadth and deepest wetted z of the section at x.
    void section(double x_m, double& area_m2, double& half_beam_m, double& deepest_z_m) const;
    // The volume of the closed mesh below z = 0, exact for its triangles.
    double underwater_volume_m3() const;

    std::vector<Triangle> triangles_;
    double x_low_ = 0.0, x_high_ = 0.0, z_low_ = 0.0;
    // Triangles by bucket along z (horizontal slices) and along x (vertical slices), CSR.
    std::vector<std::int32_t> z_offsets_, z_members_, x_offsets_, x_members_;
    double z_bucket_m_ = 1.0, x_bucket_m_ = 1.0;
  };

}  // namespace curf::wake::kelvin
