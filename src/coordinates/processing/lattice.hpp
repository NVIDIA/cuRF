// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COORDINATES_LATTICE_HPP_
#define CURF_SRC_DETAIL_COORDINATES_LATTICE_HPP_

#include "curf/coordinates/lattice.h"

namespace curf::detail {
  /// @brief Generate points from exactly one validated regular or polar host value.
  void generate_points(const curf_image_grid* regular,
                       const curf_polar_auxiliary_grid* polar,
                       const DLTensor* output,
                       cudaStream_t stream);
}  // namespace curf::detail
#endif  // CURF_SRC_DETAIL_COORDINATES_LATTICE_HPP_
