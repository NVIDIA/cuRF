// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief CUDA kernels for range-bin ordering, Doppler row selection, layout
 * packing and receive power combining in the FMCW stages.
 *
 * Elementwise kernels use grid-stride loops with one writer per output cell.
 * Receive combining uses the shared reducer with the simulator's amplitude policy.
 */
#include <cuComplex.h>

#include <algorithm>
#include <cstdint>
#include <curf_internal/receive_power.cuh>
#include <fmcw/kernels.hpp>

namespace curf::fmcw_processing {
  namespace {
    constexpr unsigned kThreads = 256;

    // Cap the grid at 65,535 blocks; grid-stride loops cover larger counts.
    unsigned blocks(std::size_t count) {
      return unsigned(std::min((count + kThreads - 1) / kThreads, std::size_t{65535}));
    }

    __global__ void select_rows(const float2* input,
                                float2* output,
                                std::size_t channels,
                                std::size_t input_chirps,
                                std::size_t selected_chirps,
                                std::size_t ranges,
                                std::size_t first,
                                std::size_t stride,
                                bool reverse) {
      const std::size_t count = channels * selected_chirps * ranges;
      for (auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
           i += std::size_t(blockDim.x) * gridDim.x) {
        const std::size_t channel = i / (selected_chirps * ranges);
        const std::size_t row = (i / ranges) % selected_chirps, bin = i % ranges;
        const std::size_t source_bin = reverse && bin ? ranges - bin : bin;
        output[i] = input[(channel * input_chirps + first + row * stride) * ranges + source_bin];
      }
    }

    // Copy [channel, chirp, range]; a chirp whose reverse flag is set reads
    // bin k from (-k mod ranges).
    __global__ void order_rows(const float2* input,
                               float2* output,
                               std::size_t channels,
                               std::size_t chirps,
                               std::size_t ranges,
                               const std::uint8_t* reverse) {
      const std::size_t count = channels * chirps * ranges;
      for (auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
           i += std::size_t(blockDim.x) * gridDim.x) {
        const std::size_t row = i / ranges, bin = i % ranges;
        const std::size_t source_bin = reverse[row % chirps] && bin ? ranges - bin : bin;
        output[i] = input[row * ranges + source_bin];
      }
    }

    // [channel, range, Doppler] -> [channel, Doppler, range].
    __global__ void transpose(const float2* input,
                              float2* output,
                              std::size_t channels,
                              std::size_t doppler_bins,
                              std::size_t range_bins) {
      const std::size_t count = channels * doppler_bins * range_bins;
      for (auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
           i += std::size_t(blockDim.x) * gridDim.x) {
        const std::size_t channel = i / (doppler_bins * range_bins),
                          doppler = (i / range_bins) % doppler_bins, range = i % range_bins;
        output[i] = input[(channel * range_bins + range) * doppler_bins + doppler];
      }
    }

  }  // namespace

  cudaError_t order_range_bins(const void* input,
                               void* output,
                               std::size_t channels,
                               std::size_t chirps,
                               std::size_t range_bins,
                               const std::uint8_t* reverse,
                               cudaStream_t stream) noexcept {
    order_rows<<<blocks(channels * chirps * range_bins), kThreads, 0, stream>>>(
        static_cast<const float2*>(input),
        static_cast<float2*>(output),
        channels,
        chirps,
        range_bins,
        reverse);
    return cudaPeekAtLastError();
  }

  cudaError_t select_doppler(const void* input,
                             void* output,
                             std::size_t channels,
                             std::size_t input_chirps,
                             std::size_t selected_chirps,
                             std::size_t range_bins,
                             std::size_t first_chirp,
                             std::size_t chirp_stride,
                             bool reverse_range,
                             cudaStream_t stream) noexcept {
    select_rows<<<blocks(channels * selected_chirps * range_bins), kThreads, 0, stream>>>(
        static_cast<const float2*>(input),
        static_cast<float2*>(output),
        channels,
        input_chirps,
        selected_chirps,
        range_bins,
        first_chirp,
        chirp_stride,
        reverse_range);
    return cudaPeekAtLastError();
  }

  cudaError_t pack_doppler(const void* input,
                           void* output,
                           std::size_t channels,
                           std::size_t doppler_bins,
                           std::size_t range_bins,
                           cudaStream_t stream) noexcept {
    transpose<<<blocks(channels * doppler_bins * range_bins), kThreads, 0, stream>>>(
        static_cast<const float2*>(input),
        static_cast<float2*>(output),
        channels,
        doppler_bins,
        range_bins);
    return cudaPeekAtLastError();
  }

  cudaError_t combine_rx(const void* input,
                         void* output,
                         std::size_t channels,
                         std::size_t pixels,
                         cudaStream_t stream) noexcept {
    curf::detail::launch_receive_power<float, true>(input, output, channels, pixels, stream);
    return cudaPeekAtLastError();
  }
}  // namespace curf::fmcw_processing
