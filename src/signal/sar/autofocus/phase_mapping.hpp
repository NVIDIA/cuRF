// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_AUTOFOCUS_PHASE_MAPPING_HPP_
#define CURF_SRC_DETAIL_AUTOFOCUS_PHASE_MAPPING_HPP_

#include "curf/signal/phase_mapping.h"

namespace curf::detail {
  /// @brief Validate uniform physical sampling and execute MatX linear phase interpolation.
  void map_pga_phase(const DLTensor* input,
                     const DLTensor* output,
                     double source_origin,
                     double source_step,
                     double pulse_origin,
                     double pulse_step,
                     cudaStream_t stream);
}  // namespace curf::detail
#endif  // CURF_SRC_DETAIL_AUTOFOCUS_PHASE_MAPPING_HPP_
