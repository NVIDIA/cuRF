// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "radio/device_math.cuh"
namespace curf::scene::detail {
  namespace {
    // Apply a one-way power loss on both legs of an echo: power / loss^2, so
    // amplitudes are divided by `loss`, rounding once from double.
    __global__ void loss_kernel(c64* out, std::size_t count, double loss) {
      const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= count) return;
      const c128 value = c128{out[i].real(), out[i].imag()} / loss;
      out[i] = {static_cast<float>(value.real()), static_cast<float>(value.imag())};
    }
  }  // namespace
}  // namespace curf::scene::detail
