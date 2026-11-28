// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/simulation/radio/receive_control.hpp>
namespace curf::receiver_hw {
  namespace {
    // One thread per real component (I or Q) of the call's samples.
    __global__ void adc_kernel(const float* input,
                               float* output,
                               std::size_t components,
                               double step,
                               double lowest,
                               double highest) {
      const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= components) return;
      double code = rint(__ddiv_rn(static_cast<double>(input[i]), step));
      // A NaN input takes the lowest code, like an overrange.
      if (!(code >= lowest)) code = lowest;
      if (code > highest) code = highest;
      output[i] = static_cast<float>(__dmul_rn(code, step));
    }
  }  // namespace
}  // namespace curf::receiver_hw
