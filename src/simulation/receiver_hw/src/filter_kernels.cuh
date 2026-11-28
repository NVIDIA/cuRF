// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/simulation/radio/receive_control.hpp>
namespace curf::receiver_hw {
  namespace {
    struct Segments {
      std::size_t rows = 0, samples = 0;    // rows = channels * windows, samples per row
      std::size_t per_row = 0;              // S = ceil(samples / P)
      std::size_t segment = 0, length = 0;  // P and L
      std::int64_t lead = 0;
    };

    // Copy each segment's P input samples into its zero-padded L-sample slot;
    // slots past the last segment (the final batch's padding) are zero.
    __global__ void fill_kernel(const c64* input, c64* slots, Segments layout, std::size_t total) {
      const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= total) return;
      const std::size_t slot = i / layout.length, offset = i % layout.length;
      c64 value{0, 0};
      if (slot < layout.rows * layout.per_row && offset < layout.segment) {
        const std::size_t row = slot / layout.per_row,
                          sample = (slot % layout.per_row) * layout.segment + offset;
        if (sample < layout.samples) value = input[row * layout.samples + sample];
      }
      slots[i] = value;
    }

    // Multiply every slot's spectrum by the kernel table.
    __global__ void multiply_kernel(c64* slots,
                                    const c64* table,
                                    std::size_t length,
                                    std::size_t total) {
      const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= total) return;
      const c64 a = slots[i], b = table[i % length];
      slots[i] = {a.real() * b.real() - a.imag() * b.imag(),
                  a.real() * b.imag() + a.imag() * b.real()};
    }

    // Output sample n of a row sums, in segment order, the convolution sample
    // c = n + lead - s P of every segment s with 0 <= c < L.
    __global__ void gather_kernel(const c64* slots, c64* output, Segments layout) {
      const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= layout.rows * layout.samples) return;
      const std::size_t row = i / layout.samples;
      const std::int64_t n = static_cast<std::int64_t>(i % layout.samples) + layout.lead;
      const std::int64_t p = static_cast<std::int64_t>(layout.segment),
                         l = static_cast<std::int64_t>(layout.length);
      const std::int64_t low = n - (l - 1);
      std::int64_t first = low <= 0 ? 0 : (low + p - 1) / p;
      const std::int64_t last_segment = static_cast<std::int64_t>(layout.per_row) - 1;
      const std::int64_t last = n / p < last_segment ? n / p : last_segment;
      float re = 0, im = 0;
      for (std::int64_t s = first; s <= last; ++s) {
        const c64 value =
            slots[(row * layout.per_row + static_cast<std::size_t>(s)) * layout.length +
                  static_cast<std::size_t>(n - s * p)];
        re += value.real();
        im += value.imag();
      }
      output[i] = {re, im};
    }
  }  // namespace
}  // namespace curf::receiver_hw
