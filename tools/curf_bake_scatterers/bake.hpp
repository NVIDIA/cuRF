// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Bakes a mesh into a scattering-center table (scatterer_table/scatterer_table.hpp)
 *        with the complex-scene PO and SBR solvers.
 *
 * For each bin of the grid, a monostatic radar is placed far away along the bin-centre look
 * direction, measured from the mesh's bounding-box centre:
 *
 * - single bounce: the mesh is split into PO tiles no longer than the voxel size; each tile
 *   facing the radar whose shadow ray reaches it is a center at its centroid with its PO
 *   amplitude (as the `meshes` po method computes it);
 * - bounces 2..max_bounces: SBR candidates are discovered at the look directions of a batch
 *   of bins and evaluated at each of them; each path is a center at its equivalent point.
 *
 * Both run once per polarization (H, then V, with the body +z axis as the vertical). The
 * solvers model co-polarization only, so S_hv is 0. Their H axis is the table basis's
 * phi-hat and their V axis is -theta-hat, which changes the sign of S_hv only, so S_hh and
 * S_vv are stored as computed.
 *
 * The bin's contributions are then merged into voxels (merge_bin) and pruned.
 */
#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "mesh/geometry.hpp"
#include "mesh/materials.hpp"
#include "mesh/mesh.hpp"
#include "scatterer_table/scatterer_table.hpp"

namespace curf::bake {

  struct Options {
    double frequency_hz = 0;      ///< bake frequency, > 0
    double max_bandwidth_hz = 0;  ///< recorded in the table, > 0
    scatterer_table::Grid grid;
    int max_bounces = 5;  ///< 1 (PO only) .. 8
    /** Voxel edge (m), also the longest PO tile edge; 0 = default_voxel_size_m. A larger edge
     *  than voxel_limits allows is baked, with a warning. */
    double voxel_size_m = 0;
    /** Centers weaker than this (dB, <= 0) relative to the bin's strongest are dropped. */
    double prune_floor_db = -60;
    /** SBR launch-grid nodes per anchor (SbrDiscoveryControls::launch_nodes). */
    std::size_t launch_nodes = std::size_t{1} << 22;
    /** Bins whose SBR candidates are discovered together and evaluated in one pass. */
    std::size_t bins_per_batch = 16;
    /** Radar distance from the mesh centre (m); 0 = max(1e4 m, 1000 bounding-box diagonals). */
    double far_field_distance_m = 0;
  };

  /**
   * The largest voxel edges that keep the phase error of a merged center at most pi/4, the
   * merge being exact at the bake frequency f and bin centre:
   *
   * - angular_m, anywhere in the grid's widest bin: 2 k_max d dtheta_half = pi/4, with
   *   k_max = 2 pi (f + B/2) / c at the top of the band and dtheta_half half the largest bin
   *   extent, its row height or its azimuth width at the row's centre elevation (rad);
   * - bandwidth_m, anywhere in the band f +/- B/2 for B = max_bandwidth_hz: two members of a
   *   voxel differ in two-way range by at most 2 sqrt(3) d, whose phase moves by
   *   2 pi (B/2) / c per metre of path away from f, so 2 sqrt(3) d (2 pi (B/2) / c) = pi/4,
   *   d = c / (8 sqrt(3) B).
   */
  struct VoxelLimits {
    double angular_m;
    double bandwidth_m;
  };
  VoxelLimits voxel_limits(double frequency_hz,
                           double max_bandwidth_hz,
                           const scatterer_table::Grid& grid);

  /** The default voxel edge: the smaller of the two limits. */
  double default_voxel_size_m(double frequency_hz,
                              double max_bandwidth_hz,
                              const scatterer_table::Grid& grid);

  /** One center found for a bin before merging: body frame, sqrt(m^2) in the bin basis. */
  struct Contribution {
    complex_scene::Vec3 position_m;
    std::complex<double> hh;
    std::complex<double> vv;
    std::uint8_t bounce_order;
  };

  /** A merged center, ready for the table. */
  struct Center {
    std::array<float, 3> position_m;
    scatterer_table::Scattering s;  ///< S_hh, S_hv (0), S_vv
    std::uint8_t bounce_order;
  };

  /**
   * Merges a bin's contributions into voxels of edge voxel_m (cells floor(p / voxel_m)).
   * Each voxel becomes one center at the power-weighted centroid p_c of its members, with
   * S_c = sum S_i exp(-j 2 k (|R - p_i| - |R - p_c|)) for the bake radar R, which keeps the
   * coherent return exact at the bin centre. The bounce order is that of the strongest
   * member. Centers whose power max(|S_hh|^2, |S_vv|^2) is zero or below prune_floor_db
   * relative to the strongest are dropped; the rest are sorted by decreasing power, then by
   * position.
   */
  std::vector<Center> merge_bin(const std::vector<Contribution>& contributions,
                                const complex_scene::Vec3& radar_m,
                                double wave_number_rad_per_m,
                                double voxel_m,
                                double prune_floor_db);

  /** Progress after each batch: bins finished and the total. */
  using Progress = std::function<void(std::uint64_t done, std::uint64_t total)>;

  /** A warning the bake still goes ahead after, such as a voxel above its limits. */
  using Warning = std::function<void(const std::string& message)>;

  /**
   * Bakes `mesh` with `materials` (indexed by material id, as resolve_mesh_materials gives
   * them) on the current CUDA device into `table`. Sets the producer, frequency, bandwidth,
   * grid and a "baker" provenance object with every parameter used; callers add their own
   * provenance fields afterwards. A voxel_size_m above either voxel limit is baked as given:
   * `warning` is called once per limit exceeded and the provenance records it. False with a
   * reason in `error`.
   */
  bool bake(const complex_scene::TriangleMesh& mesh,
            const std::vector<complex_scene::Material>& materials,
            const Options& options,
            scatterer_table::Table& table,
            std::string& error,
            const Progress& progress = {},
            const Warning& warning = {});

}  // namespace curf::bake
