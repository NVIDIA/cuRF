// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_AUTOFOCUS_AUTOFOCUS_HPP_
#define CURF_SRC_DETAIL_AUTOFOCUS_AUTOFOCUS_HPP_

#include <cstdint>

#include "curf/signal/autofocus.h"

namespace curf::detail {
  /// @brief Validate complete PGA roles and dispatch the shared private sample-precision stage.
  void pga_autofocus(const DLTensor* image,
                     const DLTensor* corrected,
                     const DLTensor* phase,
                     const DLTensor* sharpness,
                     const DLTensor* termination,
                     const DLTensor* iterations,
                     int axis,
                     std::int64_t max_iterations,
                     double fraction,
                     std::int64_t scatterers,
                     double max_span,
                     cudaStream_t stream);
}  // namespace curf::detail
#endif  // CURF_SRC_DETAIL_AUTOFOCUS_AUTOFOCUS_HPP_
