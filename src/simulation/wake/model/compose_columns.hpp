// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The output columns of curf.wake.vessels when a wake component is on: each column
 * is the base sea's value bit for bit, the base plus a wake perturbation, the base Jacobian
 * times the wake's det(I + dD/dx) (Eulerian composition), or a wake column.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/core/status.hpp>

#include "sampling/pass_through.hpp"

namespace curf::wake {

  enum class ColumnRule : std::uint8_t {
    copy,      // the base column's bits
    add,       // base + value
    jacobian,  // base * det(I + strain)
    wake,      // the value; NaN on a row the contract makes all-NaN
  };

  struct ComposeColumn {
    ColumnRule rule = ColumnRule::copy;
    std::int8_t base = -1;   // base column, or -1
    std::int8_t value = -1;  // value slot (wake_producer.hpp), or -1
  };

  struct ComposeMap {
    std::int32_t columns = 0;
    std::int32_t base_columns = 0;
    ComposeColumn column[kMaxColumns] = {};
  };

  // out [N, map.columns] from base_rows [N, map.base_columns] and values [N, value_slots].
  // Asynchronous on stream with no allocation, host copy or synchronization.
  Status compose_columns(const SampleRows& rows,
                         const float* base_rows,
                         const float* values,
                         std::int32_t value_slots,
                         const ComposeMap& map,
                         float* out,
                         cudaStream_t stream);

}  // namespace curf::wake
