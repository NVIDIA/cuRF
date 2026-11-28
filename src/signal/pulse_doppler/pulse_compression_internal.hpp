// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SIGNAL_PULSE_DOPPLER_PULSE_COMPRESSION_INTERNAL_HPP_
#define CURF_SIGNAL_PULSE_DOPPLER_PULSE_COMPRESSION_INTERNAL_HPP_

#include <memory>
#include <span>

#include "common/processing/runtime_layout.hpp"
#include "curf/signal/pulse_compression.h"

#ifdef __CUDACC__
#include <cuda/std/complex>
#endif

namespace curf::detail {
  struct CompressionShape {
    RuntimeLayout input, reference;
    RuntimeIndex reference_rows;
    std::vector<std::int64_t> output, status;
    std::int64_t samples, taps, bins, length, rows, references, trailing, reference_trailing, crop,
        first_lag;
  };

  struct WeightedShape {
    CompressionShape compression;
    RuntimeLayout weights;
    RuntimeIndex reference_rows, weight_rows;
    std::int64_t reference_samples, reference_trailing, weight_trailing;
    std::int64_t grid, first, first_bin, band_bins;
    const curf_window_spec* window;
    bool centered;
  };

  RuntimeLayout reference_status_layout(const DLTensor* tensor);
  CompressionShape compression_shape(const DLTensor* input,
                                     const DLTensor* reference,
                                     int axis,
                                     curf_compression_output mode,
                                     curf_compression_normalization normalization,
                                     bool execution);
  WeightedShape weighted_shape(const DLTensor* input,
                               const DLTensor* reference,
                               const curf_pulse_weighting* spec,
                               int axis,
                               curf_compression_output mode,
                               curf_compression_normalization normalization,
                               bool execution,
                               bool input_metadata = false);
  void validate_destinations(const CompressionShape& shape,
                             const RuntimeLayout& input,
                             const RuntimeLayout& output,
                             const RuntimeLayout& status);

  void publish_compression_requirements(const CompressionShape& shape,
                                        std::uint8_t bits,
                                        curf_weighted_compression_requirements* output,
                                        std::int64_t* output_shape,
                                        std::uint64_t output_capacity,
                                        std::int64_t* status_shape,
                                        std::uint64_t status_capacity,
                                        std::span<const MetadataRegion> borrowed);

#ifdef __CUDACC__
  struct AsyncMemory;
  template <typename T>
  std::unique_ptr<AsyncMemory> design_filter(const WeightedShape& shape,
                                             RuntimeIndex status,
                                             curf_compression_normalization normalization,
                                             cudaStream_t stream);

  inline constexpr int threads = 256;
  inline unsigned blocks(std::int64_t count) {
    return static_cast<unsigned>(std::min<std::int64_t>(1 + (count - 1) / threads, 65535));
  }

  __device__ inline std::int64_t logical_element(std::int64_t row,
                                                 std::int64_t sample,
                                                 std::int64_t extent,
                                                 std::int64_t trailing) {
    // Insert the processing coordinate into the flattened nonprocessing row.
    return (row / trailing * extent + sample) * trailing + row % trailing;
  }

  template <typename T>
  using Complex = cuda::std::complex<T>;

#endif
}  // namespace curf::detail
#endif
