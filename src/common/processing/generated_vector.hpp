// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_COMMON_PROCESSING_GENERATED_VECTOR_HPP_
#define CURF_COMMON_PROCESSING_GENERATED_VECTOR_HPP_

#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

#include "common/processing/cuda_tensor.hpp"
#include "common/processing/requirements.hpp"
#include "curf/precision.h"

namespace curf::detail {
  inline void positive_generation_control(double value) {
    if (!std::isfinite(value) || value <= 0)
      throw std::invalid_argument("Generation control must be finite and positive");
  }

  inline void chirp_controls(double slope, double rate) {
    positive_generation_control(rate);
    if (!std::isfinite(slope) || slope == 0)
      throw std::invalid_argument("Chirp slope must be finite and nonzero");
  }

  inline void generated_requirements(std::int64_t length,
                                     curf_precision precision,
                                     bool complex,
                                     curf_tensor_requirements* output,
                                     std::int64_t* shape,
                                     std::uint64_t capacity) {
    if (length < 1 || (precision != CURF_PRECISION_FLOAT32 && precision != CURF_PRECISION_FLOAT64))
      throw std::invalid_argument("Generation length or precision is invalid");
    const DLDataType dtype{static_cast<std::uint8_t>(complex ? kDLComplex : kDLFloat),
                           static_cast<std::uint8_t>(precision * (complex ? 2 : 1)),
                           1};
    const std::array<std::int64_t, 1> extents{length};
    auto staged = prepare_tensor_requirements(dtype,
                                              extents,
                                              dtype.bits / 8,
                                              dtype.bits / 8,
                                              output,
                                              shape,
                                              capacity);
    staged.publish();
  }

  template <typename T>
  T generated_real(long double value) {
    if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<T>::max())
      throw std::invalid_argument("Generated value exceeds output precision");
    return static_cast<T>(value);
  }

  /// @brief Prepare completely before publishing; device upload waits before host staging dies.
  template <typename Value, int Code, typename Generator>
  void generated_vector(const DLTensor* output,
                        bool host,
                        cudaStream_t stream,
                        Generator generate) {
    const auto view = tensor_view(output, 1, Code, sizeof(Value) * 8, host);
    if (view.n0 < 1) throw std::invalid_argument("Generated vector must be nonempty");
    if (host && output->device.device_type != kDLCPU)
      throw std::invalid_argument("Explicit host generation requires CPU storage");
    if (!host) {
      check_stream_context(stream);
      reject_capture(stream);
    }
    std::vector<Value> values(static_cast<std::size_t>(view.n0));
    for (std::int64_t i = 0; i < view.n0; ++i) values[i] = generate(i, view.n0);
    if (host) {
      for (std::int64_t i = 0; i < view.n0; ++i)
        static_cast<Value*>(view.data)[i * view.s0] = values[i];
    } else {
      try {
        cuda_check(cudaMemcpy2DAsync(view.data,
                                     view.s0 * sizeof(Value),
                                     values.data(),
                                     sizeof(Value),
                                     sizeof(Value),
                                     view.n0,
                                     cudaMemcpyHostToDevice,
                                     stream));
        cuda_check(cudaStreamSynchronize(stream));
      } catch (...) {
        // Keep host staging alive through any partially submitted transfer.
        static_cast<void>(cudaStreamSynchronize(stream));
        throw;
      }
    }
  }
}  // namespace curf::detail
#endif
