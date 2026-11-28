// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>

#include "common/processing/cuda_tensor.hpp"
#include "common/processing/resources.hpp"
#include "signal/window/gpu.hpp"
#include "signal/window/host.hpp"
#include "signal/window/math.hpp"

namespace curf::detail {
  namespace {
    /// @brief Cap launch width while kernels cover remaining coefficients with grid-stride loops.
    int blocks_for(std::int64_t count) {
      return static_cast<int>(std::min<std::int64_t>((count - 1) / 256 + 1, 65535));
    }

    /// @brief Scatter cached contiguous coefficients into the caller's strided destination.
    template <typename T>
    __global__ void write_window(TensorView output, const T* coefficients) {
      for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           i < output.n0;
           i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        static_cast<T*>(output.data)[i * output.s0] = coefficients[i];
      }
    }

    /// @brief Evaluate closed-form families with an allocation-free optional mean reduction.
    template <typename T>
    __global__ void evaluate_window(TensorView output,
                                    std::uint32_t type,
                                    double beta,
                                    double alpha,
                                    bool relative,
                                    bool reduce_mean,
                                    double mean) {
      __shared__ double sums[256];
      if (reduce_mean) {
        double sum = 0;
        for (std::int64_t i = threadIdx.x; i < output.n0; i += blockDim.x)
          sum += curf::detail::simple_window_value(type, output.n0, i, beta, alpha, relative);
        sums[threadIdx.x] = sum;
        __syncthreads();
        for (int stride = 128; stride > 0; stride /= 2) {
          if (threadIdx.x < stride) sums[threadIdx.x] += sums[threadIdx.x + stride];
          __syncthreads();
        }
        mean = sums[0] / static_cast<double>(output.n0);
      }
      for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           i < output.n0;
           i += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const double value =
            curf::detail::simple_window_value(type, output.n0, i, beta, alpha, relative) / mean;
        static_cast<T*>(output.data)[i * output.s0] = static_cast<T>(value);
      }
    }

  }  // namespace

  /// @brief Validate the GPU role and choose direct evaluation or uncaptured preparation.
  template <typename T>
  void generate_window_gpu(const DLTensor* output,
                           const curf_window_spec* spec,
                           cudaStream_t stream) {
    if (output && output->device.device_type == kDLCUDAHost) {
      curf::detail::unsupported(
          "Pinned host output requires an explicit stream-ordered device transfer");
    }
    if (output && output->device.device_type == kDLCPU) {
      curf::detail::reject_capture(stream);
      throw std::invalid_argument("CUDA window entry requires CUDA/managed output");
    }
    const auto view = tensor_view(output, 1, kDLFloat, sizeof(T) * 8);
    curf::detail::check_stream_context(stream);
    if (view.n0 < 1) {
      throw std::invalid_argument("Window length must be positive");
    }
    curf_error diagnostic = CURF_ERROR_INIT;
    const curf_window_spec defaults = CURF_WINDOW_DEFAULTS;
    const auto status = curf_window_spec_validate(spec ? spec : &defaults, &diagnostic);
    if (status != CURF_SUCCESS) {
      throw curf::Error(status, diagnostic);
    }
    const auto& selected = spec ? *spec : defaults;
    const bool normalized = selected.normalization == CURF_WINDOW_NORMALIZATION_COHERENT_GAIN;
    if (view.n0 == 1 ||
        (selected.type != CURF_WINDOW_CHEBYSHEV && selected.type != CURF_WINDOW_TAYLOR)) {
      double beta = 0, alpha = 0;
      if (selected.type == CURF_WINDOW_KAISER)
        beta = selected.has_kaiser_beta
                   ? selected.kaiser_beta
                   : kaiser_beta_from_attenuation(selected.sidelobe_attenuation_db);
      if (selected.type == CURF_WINDOW_TUKEY) alpha = selected.tukey_alpha;
      const double constant = cosine_window(selected.type).coefficients[0];
      const bool reduce_mean =
          normalized && !constant && view.n0 > 1 && selected.type != CURF_WINDOW_NONE;
      const double mean = normalized && constant ? cosine_window_mean(selected.type, view.n0) : 1;
      if (!std::isfinite(mean) || mean == 0 ||
          (reduce_mean && simple_window_value(selected.type,
                                              view.n0,
                                              (view.n0 - 1) / 2,
                                              beta,
                                              alpha,
                                              normalized) == 0))
        throw std::invalid_argument("Window mean is zero; cannot normalize");
      evaluate_window<T><<<reduce_mean ? 1 : blocks_for(view.n0), 256, 0, stream>>>(view,
                                                                                    selected.type,
                                                                                    beta,
                                                                                    alpha,
                                                                                    normalized,
                                                                                    reduce_mean,
                                                                                    mean);
      cuda_check(cudaGetLastError());
      return;
    }
    curf::detail::reject_capture(stream);
    auto& cache = curf::detail::resource_cache();
    auto& device = cache.device();
    std::lock_guard lock(device.mutex);
    device.prepare();
    auto& window = device.window<T>(curf::detail::window_key(spec, view.n0, sizeof(T) * 8),
                                    stream,
                                    [&] { return curf::detail::host_window<T>(spec, view.n0); });
    curf::detail::ResourceUse use{nullptr, &window.done, stream};
    write_window<T>
        <<<blocks_for(view.n0), 256, 0, stream>>>(view, static_cast<const T*>(window.device));
    cuda_check(cudaGetLastError());
    use.finish();
  }

  template void generate_window_gpu<float>(const DLTensor*, const curf_window_spec*, cudaStream_t);
  template void generate_window_gpu<double>(const DLTensor*, const curf_window_spec*, cudaStream_t);
}  // namespace curf::detail
