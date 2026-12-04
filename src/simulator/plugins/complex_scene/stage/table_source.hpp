// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Scattering-center tables (src/simulation/scatterer_table) as a mesh model's source:
 *        each file read once and uploaded once, shared by every model and mechanism that
 *        names it.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/coordinates/math.hpp>
#include <curf/core/status.hpp>
#include <curf/core/types.hpp>
#include <curf_internal/device_buffer.hpp>
#include <memory>
#include <string>

#include "scatterer_table/scatterer_table.hpp"

namespace curf::complex_scene {

  /**
   * A table read from `path`, with what the mechanism derives from it: the most centers of any
   * bin (the carrier columns per row), and a sphere in the mesh frame that holds every center
   * and the mesh origin (where unused columns sit).
   */
  struct LoadedTable {
    std::string path;
    scatterer_table::Table table;
    std::size_t max_bin_centers = 0;
    curf::Vec3 center_m{0.0, 0.0, 0.0};
    double radius_m = 0;
  };

  /**
   * The table at `path`, read with scatterer_table::read_table the first time a path (made
   * absolute and normal) is asked for while an earlier result is still held, and shared after
   * that. A file whose size, modification time or inode changed is a new entry, read again.
   * Null with the reader's reason in `error` on a refusal. Thread-safe.
   */
  std::shared_ptr<const LoadedTable> load_scatterer_table(const std::string& path,
                                                          std::string& error);

  /**
   * A table's centers on the current CUDA device: positions f32 [N, 3], scattering f32
   * [N, 3, 2] (S_hh, S_hv, S_vv as re, im) and bounce orders u8 [N].
   */
  struct DeviceTable {
    internal::DeviceBuffer positions_m, scattering, bounce_orders;

    // Device bytes of a table with `centers` centers.
    static std::size_t bytes(std::size_t centers) noexcept { return centers * (12 + 24 + 1); }
  };

  /**
   * The device copy of `table`, uploaded the first time it is asked for while an earlier copy
   * is still held, and shared after that. Synchronous. Thread-safe.
   */
  Status device_scatterer_table(const std::shared_ptr<const LoadedTable>& table,
                                std::shared_ptr<const DeviceTable>& out) noexcept;

  /**
   * How many device copies device_scatterer_table has uploaded in this process (not those it
   * shared). For tests that check a table is uploaded once across rebuilt pipelines.
   */
  std::uint64_t scatterer_table_uploads() noexcept;

}  // namespace curf::complex_scene
