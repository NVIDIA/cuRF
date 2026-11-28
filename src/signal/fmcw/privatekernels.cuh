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
// SPDX-License-Identifier: Apache-2.0
// The complex product and scaled quotient adapt CuPy 13.6.0
// cupy/_core/include/cupy/complex/arithmetic.h:75-108, including its
// Inf*0 and NaN behavior.
#pragma once
/**
 * @file
 * @brief CUDA kernels for FMCW window normalization, packing and FFT postprocessing.
 *
 * Packers read signed-stride inputs, apply the window, crop or zero-pad and
 * write dense c64 rows with the transformed axis last for cuFFT. Launchers
 * enqueue on the caller's stream and report only enqueue errors.
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <curf/signal/conditioning.h>
#include <curf/signal/window.h>

#include <cmath>
#include <curf/coordinates/math.hpp>
#include <curf/core/status.hpp>
#include <curf_internal/dl_cuda_tensor.hpp>
#include <curf_internal/processing_status.hpp>
#include <curf_internal/spectrum_output.cuh>
#include <curf_internal/spectrum_pack.cuh>
#include <fmcw/fmcw_fft.hpp>
#include <type_traits>

namespace curf::dsp::fmcw_detail {
  constexpr unsigned kKernelThreads = 256;
  constexpr std::uint64_t kGridLimit = 65535;

  // Cap the grid; the kernels cover larger extents with grid-stride loops.
  inline unsigned kernel_blocks(std::size_t count) noexcept {
    const std::size_t blocks = count / kKernelThreads + (count % kKernelThreads != 0);
    return static_cast<unsigned>(blocks < kGridLimit ? blocks : kGridLimit);
  }

  // Fixed-rank launch descriptor. pointer is the element at logical index
  // zero; strides are in elements and may be zero or negative.
  struct KernelInput {
    const void* pointer = nullptr;
    std::uint8_t rank = 0;
    std::int64_t shape[kMaxTensorRank]{}, strides[kMaxTensorRank]{};
  };

  // CuPy complex * (real + 0j). Two real multiplies would differ for Inf/NaN.
  __device__ inline c64 cupy_product(c64 left, float right) noexcept {
    const float a = left.real(), b = left.imag(), c = right, d = 0.0f;
    return c64(a * c - b * d, a * d + b * c);
  }

  // The checked normalizer reports invalid values with zero placeholders. Native
  // FFT preparation preserves a nonfinite result instead of accepting those zeros.
  __global__ void propagate_invalid_window(float* window,
                                           std::int64_t count,
                                           std::int64_t stride,
                                           const std::uint32_t* flags) {
    if (!*flags) return;
    const auto step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
    for (auto j = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; j < count;
         j += step)
      window[j * stride] = nanf("");
  }

  // Adapt the native signed-stride window to shared generation/normalization.
  // The existing mean slot carries the normalization status; the shared path
  // owns reduction scratch. No host readback or new caller allocation is needed.
  inline Status initialize_window(const FmcwFftShape& shape,
                                  std::uintptr_t origin,
                                  std::int64_t stride,
                                  const Tensor& backing,
                                  const Tensor& mean,
                                  cudaStream_t stream) noexcept {
    auto* window = reinterpret_cast<float*>(origin);
    std::int64_t length = shape.config.window_length;
    if (!length || shape.config.window_mode == FmcwWindowMode::supplied_as_given) return success();
    std::int64_t step = length == 1 ? 1 : stride;
    float* physical = window;
    // Hamming and coherent-gain normalization can use physical order even when reversed.
    if (step < 0) {
      physical += (length - 1) * step;
      step = -step;
    }
    DLTensor coefficients = internal::dl_cuda_tensor(physical,
                                                     backing.device(),
                                                     backing.device_id(),
                                                     internal::dl_data_type(DType::f32),
                                                     1,
                                                     &length,
                                                     &step);
    Status status = success();
    if (shape.config.window_mode == FmcwWindowMode::default_hamming) {
      curf_window_spec spec = CURF_WINDOW_DEFAULTS;
      spec.type = CURF_WINDOW_HAMMING;
      spec.normalization = CURF_WINDOW_NORMALIZATION_NONE;
      status =
          internal::processing_status(curf_generate_window(&coefficients, &spec, stream, nullptr),
                                      "FMCW Hamming generation failed");
      if (!is_ok(status)) return status;
    }

    DLTensor flag = internal::dl_cuda_tensor(mean, internal::dl_data_type(DType::u32), true);
    status =
        internal::processing_status(curf_normalize_window(&coefficients,
                                                          &coefficients,
                                                          &flag,
                                                          CURF_WINDOW_NORMALIZATION_COHERENT_GAIN,
                                                          stream,
                                                          nullptr),
                                    "FMCW shared window normalization failed");
    if (!is_ok(status)) return status;
    propagate_invalid_window<<<kernel_blocks(length), kKernelThreads, 0, stream>>>(
        physical,
        length,
        step,
        static_cast<const std::uint32_t*>(mean.data()));
    return cuda_status(cudaPeekAtLastError());
  }

  // Multiply one input value by its window coefficient. Real values promote
  // to f32 first; boolean storage is a byte where any nonzero value is true.
  template <typename T, bool BooleanBytes>
  __device__ inline c64 windowed_sample(T value, float coefficient) {
    if constexpr (std::is_same_v<T, float>) {
      const float weighted = value * coefficient;
      return c64(weighted, 0.0f);
    } else if constexpr (std::is_same_v<T, __half>) {
      const float promoted = __half2float(value);
      const float weighted = promoted * coefficient;
      return c64(weighted, 0.0f);
    } else if constexpr (BooleanBytes) {
      const float promoted = value != 0 ? 1.0f : 0.0f;
      const float weighted = promoted * coefficient;
      return c64(weighted, 0.0f);
    } else if constexpr (std::is_integral_v<T>) {
      const float promoted = static_cast<float>(value);
      const float weighted = promoted * coefficient;
      return c64(weighted, 0.0f);
    } else {
      return cupy_product(value, coefficient);
    }
  }

  template <typename T, bool BooleanBytes>
  struct WindowedInput {
    KernelInput input;
    const float* window;
    std::int64_t window_stride, window_count, rows_second;
    bool range;

    __device__ c64 operator()(std::int64_t row, std::int64_t sample) const {
      static_assert(!BooleanBytes || std::is_same_v<T, std::uint8_t>);
      std::int64_t offset = 0;
      if (input.rank <= 3) {
        const std::int64_t first = row / rows_second, second = row % rows_second;
        const std::int64_t coordinates[]{first, range ? second : sample, range ? sample : second};
        for (unsigned axis = 0; axis < 3; ++axis)
          offset += (input.shape[axis] == 1 ? 0 : coordinates[axis]) * input.strides[axis];
      } else {
        // Range at rank 4-5 keeps every leading axis; only the last broadcasts.
        std::int64_t prefix = row;
        for (unsigned axis = input.rank - 1; axis > 0; --axis) {
          const std::int64_t coordinate = prefix % input.shape[axis - 1];
          prefix /= input.shape[axis - 1];
          offset += coordinate * input.strides[axis - 1];
        }
        offset += (input.shape[input.rank - 1] == 1 ? 0 : sample) * input.strides[input.rank - 1];
      }

      const T value = static_cast<const T*>(input.pointer)[offset];
      const float coefficient = window[(window_count == 1 ? 0 : sample) * window_stride];
      return windowed_sample<T, BooleanBytes>(value, coefficient);
    }
  };

  template <typename T, bool BooleanBytes = false>
  inline Status launch_pack_window(const FmcwFftShape& shape,
                                   KernelInput input,
                                   const float* window,
                                   std::int64_t window_stride,
                                   const Tensor& output,
                                   cudaStream_t stream) noexcept {
    const std::size_t count = output.layout().elements;
    const std::int64_t second = shape.windowed.shape[1];
    const std::int64_t source = shape.windowed.shape[shape.windowed.rank - 1];
    const bool range = shape.config.mode == FmcwFftMode::range;
    const WindowedInput<T, BooleanBytes> reader{input,
                                                window,
                                                window_stride,
                                                shape.config.window_length,
                                                second,
                                                range};
    curf::detail::pack_spectrum_rows<<<kernel_blocks(count), kKernelThreads, 0, stream>>>(
        static_cast<c64*>(output.data()),
        reader,
        source,
        shape.fft_length,
        static_cast<std::int64_t>(count));
    return cuda_status(cudaPeekAtLastError());
  }

  // Launch the pack kernel for the input's dtype.
  inline Status pack_input(const FmcwFftShape& shape,
                           KernelInput input,
                           const float* window,
                           std::int64_t window_stride,
                           const Tensor& output,
                           cudaStream_t stream) noexcept {
    switch (shape.config.input_dtype) {
      case DType::f32:
        return launch_pack_window<float>(shape, input, window, window_stride, output, stream);
      case DType::c64:
        return launch_pack_window<c64>(shape, input, window, window_stride, output, stream);
      case DType::f16:
        return launch_pack_window<__half>(shape, input, window, window_stride, output, stream);
      case DType::i8:
        return launch_pack_window<std::int8_t>(shape, input, window, window_stride, output, stream);
      case DType::i16:
        return launch_pack_window<std::int16_t>(shape,
                                                input,
                                                window,
                                                window_stride,
                                                output,
                                                stream);
      case DType::u8:
        return launch_pack_window<std::uint8_t>(shape,
                                                input,
                                                window,
                                                window_stride,
                                                output,
                                                stream);
      case DType::u16:
        return launch_pack_window<std::uint16_t>(shape,
                                                 input,
                                                 window,
                                                 window_stride,
                                                 output,
                                                 stream);
      case DType::boolean:
        return launch_pack_window<std::uint8_t, true>(shape,
                                                      input,
                                                      window,
                                                      window_stride,
                                                      output,
                                                      stream);
      default:
        return failure(StatusCode::invalid_argument, "FMCW pack dtype is unsupported");
    }
  }

  // Use the same scaling/ordering implementation as the public spectral stages.
  // Simulator compatibility keeps sqrt(F) rounded before its complex division.
  inline Status finalize_fft(const Tensor& input,
                             Tensor& output,
                             std::int64_t length,
                             bool centered,
                             cudaStream_t stream) noexcept {
    const float divisor = static_cast<float>(std::sqrt(static_cast<double>(length)));
    curf::detail::launch_spectrum_output<float, true>(
        static_cast<const c64*>(input.data()),
        curf::detail::CompactSpectrumOutput{output.data()},
        length,
        static_cast<std::int64_t>(output.layout().elements),
        centered,
        divisor,
        stream);
    return cuda_status(cudaPeekAtLastError());
  }
}  // namespace curf::dsp::fmcw_detail
