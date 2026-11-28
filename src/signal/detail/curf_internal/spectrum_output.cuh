// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
 * Copyright 2008-2013 NVIDIA Corporation
 * Copyright 2013 Filipe RNC Maia
 * Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// The scaled quotient adapts CuPy 13.6.0
// cupy/_core/include/cupy/complex/arithmetic.h:75-108, including its
// Inf*0 and NaN behavior.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cuda/std/cmath>
#include <cuda/std/complex>

namespace curf::detail {
  /// Preserve the simulator's existing CuPy-compatible complex quotient ordering.
  template <typename T>
  __device__ cuda::std::complex<T> spectrum_quotient(cuda::std::complex<T> left, T divisor) {
    const T a = left.real(), b = left.imag(), c = divisor, d = 0;
    T scale = cuda::std::abs(c) + cuda::std::abs(d);
    T reciprocal = T{1} / scale;
    const T ar = a * reciprocal, ai = b * reciprocal;
    const T br = c * reciprocal, bi = d * reciprocal;
    scale = br * br + bi * bi;
    reciprocal = T{1} / scale;
    return {(ar * br + ai * bi) * reciprocal, (ai * br - ar * bi) * reciprocal};
  }

  struct CompactSpectrumOutput {
    void* data;
    __device__ std::int64_t offset(std::int64_t index) const { return index; }
  };

  template <typename Index>
  struct MappedSpectrumOutput {
    Index view;
    std::int64_t bins, trailing;
    __device__ void* data() const { return view.data; }
    __device__ std::int64_t offset(std::int64_t index) const {
      const auto row = index / bins, bin = index % bins;
      return view.offset((row / trailing) * bins * trailing + row % trailing + bin * trailing);
    }
  };

  __device__ inline void* spectrum_destination(CompactSpectrumOutput output) { return output.data; }
  template <typename Index>
  __device__ void* spectrum_destination(MappedSpectrumOutput<Index> output) {
    return output.data();
  }

  /// One source owner for scaling, odd/even fftshift and placement into caller output.
  /// Divide is an explicit private compatibility policy; public stages use multiply scaling.
  template <typename T, bool Divide, bool Copy, typename Output>
  __global__ void spectrum_output_kernel(const cuda::std::complex<T>* input,
                                         Output output,
                                         std::int64_t length,
                                         std::int64_t count,
                                         bool centered,
                                         T factor) {
    const auto step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
    for (auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += step) {
      auto source = i;
      if (centered) {
        const auto column = i % length;
        source = i - column + (column + (length + 1) / 2) % length;
      }
      const auto value = input[source];
      cuda::std::complex<T> result;
      if constexpr (Copy)
        result = value;
      else if constexpr (Divide)
        result = spectrum_quotient(value, factor);
      else
        result = value * factor;
      static_cast<cuda::std::complex<T>*>(spectrum_destination(output))[output.offset(i)] = result;
    }
  }

  template <typename T, bool Divide = false, bool Copy = false, typename Output>
  void launch_spectrum_output(const cuda::std::complex<T>* input,
                              Output output,
                              std::int64_t length,
                              std::int64_t count,
                              bool centered,
                              T factor,
                              cudaStream_t stream) {
    if (!count) return;
    const auto requested = 1 + (count - 1) / 256;
    const auto blocks = static_cast<unsigned>(requested < 65535 ? requested : 65535);
    spectrum_output_kernel<T, Divide, Copy>
        <<<blocks, 256, 0, stream>>>(input, output, length, count, centered, factor);
  }
}  // namespace curf::detail
