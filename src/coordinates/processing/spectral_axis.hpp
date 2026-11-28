// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <dlpack/dlpack.h>

#include <cstdint>
#include <stdexcept>

namespace curf::detail {
  inline std::int64_t axis_output_length(const DLTensor* output) {
    if (!output || output->ndim != 1 || !output->shape || output->shape[0] < 1 ||
        output->dtype.code != kDLFloat || output->dtype.lanes != 1 ||
        (output->dtype.bits != 32 && output->dtype.bits != 64))
      throw std::invalid_argument("Physical axis requires a nonempty real float/double vector");
    return output->shape[0];
  }

  inline std::int64_t signed_spectrum_bin(std::int64_t index, std::int64_t length) {
    return index < length / 2 + length % 2 ? index : index - length;
  }
}  // namespace curf::detail
