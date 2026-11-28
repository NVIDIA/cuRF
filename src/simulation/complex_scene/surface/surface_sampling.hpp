// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Device kernels of the surface patches: the label points a patch samples the surface
 *        at, a row's vertices from the samples at its two update keys, a static patch's
 *        elevation range, slope bound and fitted plane, the horizon search of a static plan,
 *        and the cell centers a surface's materials are evaluated at.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/core/status.hpp>

namespace curf::complex_scene {

  // A patch of the label lattice (spacing_m): vertex (a, b) is lattice point (i0 + a, j0 + b);
  // its frame's origin is lattice point (center_i, center_j) at height reference_m (0 for a
  // spectral surface, the patch's reference height for a static one), and its vertex
  // elevations are stored relative to that height.
  struct PatchLattice {
    std::int32_t i0;
    std::int32_t j0;
    std::uint32_t nx;
    std::uint32_t ny;
    std::int32_t center_i;
    std::int32_t center_j;
    double spacing_m;
    double reference_m = 0.0;
  };

  // The columns of one surface sample (IEnvironmentModel::sample, ascending field bits): the
  // elevation (column 0), the orbital velocity when present, the horizontal displacement when
  // present, then the wake's film modulus, bubble void fraction and foam coverage when present.
  struct SurfaceSampleColumns {
    std::uint32_t width;        // floats per sample
    std::int32_t velocity;      // its first column, or -1 without it (a static surface)
    std::int32_t displacement;  // its first column, or -1 without it
    std::int32_t elasticity = -1;
    std::int32_t bubble_fraction = -1;
    std::int32_t foam_coverage = -1;
  };

  // A static patch's vertex statistics (FP64 of the f32 samples): the lowest and highest
  // elevation, the largest gradient magnitude of the plane through any of its triangles, the
  // count of vertices whose elevation or displacement is not finite, and the least-squares
  // plane z = mean_m + a (x - x_c) + b (y - y_c) over the vertices' label positions (x_c, y_c
  // the lattice rectangle's center) with the largest vertex distance from it (residual_m) and
  // the largest |triangle gradient - (a, b)| (residual_slope).
  struct PatchExtent {
    double lowest_m;
    double highest_m;
    double slope;
    double nonfinite;
    double mean_m;
    double a;
    double b;
    double residual_m;
    double residual_slope;
  };

  // The horizon search of one cluster (surface_plan.hpp HorizonSearch): start
  // points on the footprint's edges (relative to its center: x0..x1, y0..y1), steps along the
  // unit horizontal direction (toward_x, toward_y), and the blocking rule: a sample at
  // d = m spacing blocks when z > ground_m and z >= z_low_m + d tan_grazing - step_rise_m.
  // The launchers below take the points [first, first + count) of the search (count 0: every
  // point from first), so the search runs in chunks of bounded scratch.
  struct HorizonLine {
    double x0, y0, x1, y1;
    std::uint32_t edge_points_x;
    std::uint32_t edge_points_y;
    std::uint32_t steps;
    double toward_x, toward_y;
    double spacing_m;
    double ground_m;
    double z_low_m;
    double tan_grazing;
    double step_rise_m;
    std::uint64_t first = 0;
    std::uint64_t count = 0;
  };

  // The finite horizon samples of a chunk: their bounding rectangle relative to the
  // footprint's center (empty, x0 > x1, when none) and whether any sample was not finite.
  struct HorizonBounds {
    float x0, y0, x1, y1;
    std::uint32_t nonfinite;
  };

  // Queues the patch's label points relative to its origin (f32, exact multiples of the
  // spacing, z = 0) for key_count keys, key-major, and each point's key as its time index.
  Status launch_surface_sample_points(const PatchLattice& patch,
                                      std::uint32_t key_count,
                                      float* points,
                                      std::uint32_t* time_index,
                                      cudaStream_t stream) noexcept;

  /**
   * Queues one row's patch vertices from the samples of keys first_key and second_key
   * (key-major, as launch_surface_sample_points laid them out): the label offset plus the
   * displacement, at the interpolated elevation minus patch.reference_m, as double x, y, z in
   * the patch frame, and the interpolated orbital velocity, both (1 - weight) * first +
   * weight * second in double; without a velocity column every velocity is +0.0f.
   */
  Status launch_surface_row_vertices(const PatchLattice& patch,
                                     const float* samples,
                                     SurfaceSampleColumns columns,
                                     std::uint32_t first_key,
                                     std::uint32_t second_key,
                                     double weight,
                                     double* vertices_m,
                                     float* velocities_m_s,
                                     cudaStream_t stream) noexcept;

  // As above, and with films non-null each vertex's interpolated film modulus, bubble void
  // fraction and foam coverage (0 for a column the samples lack).
  Status launch_surface_row_vertices(const PatchLattice& patch,
                                     const float* samples,
                                     SurfaceSampleColumns columns,
                                     std::uint32_t first_key,
                                     std::uint32_t second_key,
                                     double weight,
                                     double* vertices_m,
                                     float* velocities_m_s,
                                     float* films,
                                     cudaStream_t stream) noexcept;

  // Queues the PatchExtent of one key's samples of a patch (the vertex positions as
  // launch_surface_row_vertices places them, absolute elevations) into *out (device).
  Status launch_surface_patch_extent(const PatchLattice& patch,
                                     const float* samples,
                                     SurfaceSampleColumns columns,
                                     PatchExtent* out,
                                     cudaStream_t stream) noexcept;

  // Queues the horizon search's sample points relative to the footprint's center (f32, z = 0),
  // start-major: point s * steps + (m - 1) is start s moved m spacings toward the radar. Starts
  // run along the edges y0, y1 (edge_points_x each, x0 to x1), then x0, x1 (edge_points_y
  // each, y0 to y1). Every time index is 0.
  Status launch_surface_horizon_points(const HorizonLine& line,
                                       float* points,
                                       std::uint32_t* time_index,
                                       cudaStream_t stream) noexcept;

  // Queues the largest blocking step m of the horizon search (0: none) from its elevations
  // (column 0 of rows of `width` floats, as launch_surface_horizon_points laid them out) into
  // *largest (device; reset first). A NaN sample never blocks.
  Status launch_surface_horizon_reach(const HorizonLine& line,
                                      const float* samples,
                                      std::uint32_t width,
                                      std::uint32_t* largest,
                                      cudaStream_t stream) noexcept;

  // Queues the HorizonBounds of the chunk's points (as launch_surface_horizon_points laid them
  // out) and their elevations into *bounds (device; reset first).
  Status launch_surface_horizon_bounds(const HorizonLine& line,
                                       const float* points,
                                       const float* samples,
                                       std::uint32_t width,
                                       HorizonBounds* bounds,
                                       cudaStream_t stream) noexcept;

  // Queues the centers of `count` cells of a lattice box of box_nx cells per row whose cell
  // (0, 0) is lattice cell (box_i0, box_j0): cell k is box cell cells[k], its center
  // ((i + 1/2) spacing_m, (j + 1/2) spacing_m, 0) relative to lattice point
  // (center_i, center_j), as f32 x, y, z.
  Status launch_surface_cell_points(const std::uint32_t* cells,
                                    std::uint32_t count,
                                    std::int32_t box_i0,
                                    std::int32_t box_j0,
                                    std::uint32_t box_nx,
                                    std::int32_t center_i,
                                    std::int32_t center_j,
                                    double spacing_m,
                                    float* points,
                                    cudaStream_t stream) noexcept;

}  // namespace curf::complex_scene
