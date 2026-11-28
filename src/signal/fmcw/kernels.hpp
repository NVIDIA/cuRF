// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief CUDA helpers for the FMCW stages: range-bin ordering, Doppler row
 * selection, layout packing and receive-channel power combining.
 *
 * All arrays are dense c64 (float2 in the kernels) owned by the caller, who
 * validates sizes and keeps them alive until the stream completes. Each
 * function returns the launch status without waiting.
 */
#pragma once
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <detail/curf_internal/dsp_export.hpp>
namespace curf::fmcw_processing {
  // Copy the range FFT's [channel, chirp, range] into range order: a chirp
  // whose reverse[chirp] is nonzero (a down ramp, whose beat is negative)
  // reads bin k from (-k mod range_bins), without conjugating. reverse is a
  // device array of `chirps` flags.
  CURF_DSP_EXPORT cudaError_t order_range_bins(const void* input,
                                               void* output,
                                               std::size_t channels,
                                               std::size_t chirps,
                                               std::size_t range_bins,
                                               const std::uint8_t* reverse,
                                               cudaStream_t) noexcept;

  // Gather chirps first_chirp + j * chirp_stride and all range bins from
  // [channel, input_chirp, range] into dense [channel, selected_chirp, range].
  // reverse_range maps bin k to (-k mod range_bins), without conjugating;
  // it puts down-ramp rows in range order when the range FFT did not.
  CURF_DSP_EXPORT cudaError_t select_doppler(const void* input,
                                             void* output,
                                             std::size_t channels,
                                             std::size_t input_chirps,
                                             std::size_t selected_chirps,
                                             std::size_t range_bins,
                                             std::size_t first_chirp,
                                             std::size_t chirp_stride,
                                             bool reverse_range,
                                             cudaStream_t) noexcept;

  // Copy the FFT core's [channel, range, Doppler] output to dense
  // [channel, Doppler, range].
  CURF_DSP_EXPORT cudaError_t pack_doppler(const void* input,
                                           void* output,
                                           std::size_t channels,
                                           std::size_t doppler_bins,
                                           std::size_t range_bins,
                                           cudaStream_t) noexcept;

  // Noncoherent receive amplitude from a compact [channels, pixels] cube.
  CURF_DSP_EXPORT cudaError_t combine_rx(const void* input,
                                         void* output,
                                         std::size_t channels,
                                         std::size_t pixels,
                                         cudaStream_t) noexcept;
}  // namespace curf::fmcw_processing
