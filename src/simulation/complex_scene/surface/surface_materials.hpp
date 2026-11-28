// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The device side of a static surface's materials: the covered cells of the run's
 *        lattice box, and the material table with its dense per-cell index from the model's
 *        rows, deduplicated by bit pattern. No host memory proportional to the box or the
 *        covered cells.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <vector>

#include "po/triangle_po_math.hpp"

namespace curf::complex_scene {

  // A patch's cells in the lattice box: box cells [i0, i0 + nx) x [j0, j0 + ny).
  struct BoxPatch {
    std::uint32_t i0;
    std::uint32_t j0;
    std::uint32_t nx;
    std::uint32_t ny;
  };

  // What the material table build reports (device): the entry count and the first row
  // (in cell order) that is not finite, active (Im eps > 0) or has a negative sigma_h, or
  // kNoRefusedRow.
  struct SurfaceMaterialSummary {
    std::uint32_t entries;
    std::uint32_t first_refused;
  };
  inline constexpr std::uint32_t kNoRefusedRow = 0xffffffffu;

  // The device scratch bytes both launches below need for a box of box_cells cells with at
  // most `covered` covered cells (the sort keys, permutations, flags and the CUB storage).
  std::size_t surface_material_scratch_bytes(std::size_t box_cells, std::size_t covered) noexcept;

  // Queues the covered cells: index[box_cells] marked 1 under every patch (0 elsewhere), the
  // marked cells compacted in ascending order into cells, their number into *count (device).
  Status launch_surface_covered_cells(const std::vector<BoxPatch>& patches,
                                      std::uint32_t box_nx,
                                      std::size_t box_cells,
                                      std::uint32_t* index,
                                      std::uint32_t* cells,
                                      std::uint32_t* count,
                                      void* scratch,
                                      std::size_t scratch_bytes,
                                      cudaStream_t stream) noexcept;

  /**
   * Queues the material table of `count` rows (Re eps, Im eps, sigma_h) of cells[count]: one
   * entry per distinct bit pattern of the three doubles, in ascending lexicographic order of
   * their bits (independent of scheduling), each the prototype with the row's permittivity and
   * roughness; index[cells[k]] = the entry of row k, so every cell's material is its row bit
   * for bit. *summary (device) receives the entry count and the first refused row.
   */
  Status launch_surface_material_table(const double* rows,
                                       std::uint32_t count,
                                       const std::uint32_t* cells,
                                       const PoSurface& prototype,
                                       std::uint32_t* index,
                                       PoSurface* table,
                                       SurfaceMaterialSummary* summary,
                                       void* scratch,
                                       std::size_t scratch_bytes,
                                       cudaStream_t stream) noexcept;

}  // namespace curf::complex_scene
