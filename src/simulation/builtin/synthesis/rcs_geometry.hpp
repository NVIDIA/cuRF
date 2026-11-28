// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The looks a point target's RCS query carries, on the host and the device.
 *
 * Points gives the bound IRcsModel each echo's geometry: unit looks from the
 * target toward the transmit position and the paired receive position of the
 * echo's source TX row (the receive pose the carrier link uses for the RX
 * antenna, ReceiveRows). rcs_geometry.cu is compiled without FMA contraction,
 * so the device looks equal the host's (truth's) bit for bit.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstddef>
#include <curf/core/types.hpp>

#if defined(__CUDACC__)
#define CURF_RCS_GEOMETRY_HD __host__ __device__
#else
#define CURF_RCS_GEOMETRY_HD
#endif

namespace curf::scene::detail {
  // The unit vector from `point` toward `reference` (scene m). A zero-length
  // leg gives NaN components; the legs are checked separately.
  CURF_RCS_GEOMETRY_HD inline void unit_look(const double* point,
                                             const double* reference,
                                             double* look) noexcept {
    const double x = reference[0] - point[0], y = reference[1] - point[1],
                 z = reference[2] - point[2];
    const double length = ::sqrt(x * x + y * y + z * z);
    look[0] = x / length;
    look[1] = y / length;
    look[2] = z / length;
  }

  // For `rows` TX rows of `count` targets: state f64 [rows, count, 6] (the
  // position first), transmit and paired receive positions f64 [rows, 3];
  // writes tx_look and rx_look f64 [rows, count, 3]. Queued on `stream`.
  Status launch_rcs_geometry(const double* state,
                             const double* transmit,
                             const double* receive,
                             std::size_t rows,
                             std::size_t count,
                             double* tx_look,
                             double* rx_look,
                             cudaStream_t stream) noexcept;
}  // namespace curf::scene::detail
#undef CURF_RCS_GEOMETRY_HD
