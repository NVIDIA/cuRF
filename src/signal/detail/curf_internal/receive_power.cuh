// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cuda/std/complex>
#include <type_traits>

namespace curf::detail {
  template <typename T, bool Amplitude>
  __device__ T receive_power(cuda::std::complex<T> sample) {
    if constexpr (Amplitude) {
      static_assert(std::is_same_v<T, float>);
      const float magnitude = hypotf(sample.real(), sample.imag());
      return __fmul_rn(magnitude, magnitude);
    } else {
      const T real = sample.real(), imag = sample.imag();
      return real * real + imag * imag;
    }
  }

  template <typename T>
  __device__ T receive_add(T a, T b) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
    if constexpr (std::is_same_v<T, float>)
      return __fadd_rn(a, b);
    else
      return __dadd_rn(a, b);
  }

  template <typename T, bool Amplitude>
  __device__ void store_receive_power(void* destination, std::size_t i, T power) {
    static_assert(!Amplitude || std::is_same_v<T, float>);
    if constexpr (Amplitude)
      static_cast<cuda::std::complex<T>*>(destination)[i] = {sqrtf(power), 0};
    else
      static_cast<T*>(destination)[i] = power;
  }

  template <typename T, bool Amplitude>
  __global__ void receive_sum_four(const cuda::std::complex<T>* input,
                                   void* output,
                                   std::size_t pixels) {
    for (auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < pixels;
         i += std::size_t(gridDim.x) * blockDim.x) {
      const T a = receive_power<T, Amplitude>(input[i]);
      const T b = receive_power<T, Amplitude>(input[pixels + i]);
      const T c = receive_power<T, Amplitude>(input[2 * pixels + i]);
      const T d = receive_power<T, Amplitude>(input[3 * pixels + i]);
      store_receive_power<T, Amplitude>(output,
                                        i,
                                        receive_add(receive_add(a, b), receive_add(c, d)));
    }
  }

  // A block covers a tile of pixels. Retain the channel lane and pairwise
  // accumulation order used by the simulator's CuPy reference.
  template <typename T, bool Amplitude>
  __global__ void receive_sum(const cuda::std::complex<T>* input,
                              void* output,
                              std::size_t channels,
                              std::size_t pixels,
                              unsigned stride) {
    __shared__ T values[512];
    const unsigned tid = threadIdx.x, lane = tid / stride, lanes = 512 / stride;
    for (auto base = std::size_t(blockIdx.x) * stride; base < pixels;
         base += std::size_t(gridDim.x) * stride) {
      const std::size_t cell = base + tid % stride;
      T value = 0;
      if (cell < pixels)
        for (std::size_t channel = lane; channel < channels; channel += lanes)
          value = receive_add(value, receive_power<T, Amplitude>(input[channel * pixels + cell]));
      values[tid] = value;
      __syncthreads();
      for (unsigned offset = 256; offset >= stride; offset >>= 1) {
        if (tid < offset) values[tid] = receive_add(values[tid], values[tid + offset]);
        __syncthreads();
      }
      if (tid < stride && cell < pixels)
        store_receive_power<T, Amplitude>(output, cell, values[tid]);
      __syncthreads();
    }
  }

  template <typename T, bool Amplitude = false>
  void launch_receive_power(const void* input,
                            void* output,
                            std::size_t channels,
                            std::size_t pixels,
                            cudaStream_t stream) {
    static_assert(!Amplitude || std::is_same_v<T, float>);
    if (!pixels) return;
    const auto* source = static_cast<const cuda::std::complex<T>*>(input);
    if (channels == 4) {
      const auto grid = static_cast<unsigned>(std::min(1 + (pixels - 1) / 256, std::size_t{65535}));
      receive_sum_four<T, Amplitude><<<grid, 256, 0, stream>>>(source, output, pixels);
    } else {
      const std::size_t target = std::max(std::min(pixels, std::size_t{32}),
                                          std::size_t{512} / std::max(channels, std::size_t{1}));
      unsigned stride = 1;
      while (stride <= target / 2) stride *= 2;
      const auto grid =
          static_cast<unsigned>(std::min(1 + (pixels - 1) / stride, std::size_t{65535}));
      receive_sum<T, Amplitude><<<grid, 512, 0, stream>>>(source, output, channels, pixels, stride);
    }
  }
}  // namespace curf::detail
