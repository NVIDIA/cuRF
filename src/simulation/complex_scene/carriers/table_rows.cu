// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief CUDA writer of scatterer-table carrier rows. It needs no ray tracing, so it builds
 *        without the OptiX headers.
 */
#include <cstddef>
#include <curf/core/types.hpp>

#include "carriers/carrier_writes.cuh"
#include "carriers/mesh_rows.hpp"

namespace curf::complex_scene {
  namespace {
    using namespace carrier_detail;

    // One thread per [row, slot]; the position arithmetic is mesh_point_in_scene.
    __global__ void table_rows_kernel(CarrierArrays arrays,
                                      TableRows rows,
                                      ScenePoint reference_anchor_m,
                                      std::int64_t instance_id) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= rows.row_count * rows.slot_count) return;
      const std::size_t row = index / rows.slot_count;
      const std::size_t slot = index % rows.slot_count;
      const std::size_t column = rows.first_column + slot;
      const bool used = slot < rows.center_count;
      curf::Vec3 local_m = rows.unused_m;
      c128 amplitude{0.0, 0.0};
      if (used) {
        const float* p = rows.positions_m + 3 * slot;
        local_m = {p[0], p[1], p[2]};
        const float* s = rows.scattering + 6 * slot;
        const double* w = rows.weights + 3 * row;
        amplitude = c128{w[0] * s[0], w[0] * s[1]} + c128{w[1] * s[2], w[1] * s[3]} +
                    c128{w[2] * s[4], w[2] * s[5]};
      }
      write_mesh_carrier(arrays,
                         row * rows.carrier_count + column,
                         rows.poses[row],
                         local_m,
                         reference_anchor_m,
                         amplitude);
      if (row == 0)
        write_mesh_labels(arrays,
                          column,
                          instance_id,
                          kPoClass,
                          used ? rows.bounce_orders[slot] : 0);
    }

  }  // namespace

  Status write_table_rows(const CarrierArrays& arrays,
                          const TableRows& rows,
                          const ScenePoint& reference_anchor_m,
                          std::int64_t instance_id,
                          cudaStream_t stream) noexcept {
    const std::size_t entry_count = rows.row_count * rows.slot_count;
    if (entry_count == 0) return success();
    unsigned blocks = 0;
    const Status status = launch_grid(entry_count, blocks);
    if (!is_ok(status)) return status;
    table_rows_kernel<<<blocks, kMeshThreads, 0, stream>>>(arrays,
                                                           rows,
                                                           reference_anchor_m,
                                                           instance_id);
    return launch_status();
  }
}  // namespace curf::complex_scene
