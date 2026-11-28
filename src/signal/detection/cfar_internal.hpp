// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Private bridge from the runtime CFAR stage to the shared CA detector.
 *
 * The stage borrows runtime allocations instead of public Tensor handles. These
 * descriptors carry dense [batch, Doppler, range] metadata into the same
 * training ring that checked CFAR uses; the runtime keeps the allocations alive. The
 * library exports these entry points for the shipped CFAR plug-in only; the
 * header is not installed.
 */
#pragma once

#include <cstdint>
#include <curf/core/tensor.hpp>
#include <detail/curf_internal/dsp_export.hpp>
#include <span>

namespace curf::dsp {
  // Training and guard counts per side. The configured coefficient plane may broadcast
  // onto the input map. Stage configuration validates the Pfa separately.
  struct CfarOptions {
    std::uint32_t doppler_train{}, doppler_guard{}, range_train{}, range_guard{};
    std::int64_t num_pulses{}, num_samples{};
    double false_alarm_probability{};
  };
}  // namespace curf::dsp

namespace curf::dsp::cfar_detail {
  // Nonowning view of one device array; the caller keeps the allocation alive.
  struct Array {
    void* pointer{};
    TensorLayout descriptor{};
    DType type = DType::f32;
    Device memory = Device::host;
    int device = -1;

    void* data() const noexcept { return pointer; }

    // Shape and strides in elements, plus the logical byte count.
    const TensorLayout& layout() const noexcept { return descriptor; }
  };

  // Three disjoint, input-shaped real maps: |x|^2, training sum and thresholded ratio.
  struct Outputs {
    Array power, noise, metric;
  };

  // Drop ownership from a validated tensor; the caller keeps the tensor alive.
  inline Array array(const Tensor& tensor) noexcept {
    return {tensor.data(), tensor.layout(), tensor.dtype(), tensor.device(), tensor.device_id()};
  }

  // Metadata-only checks for the stage. They create no tensor, pool, plan or stream.

  // Validate the configured rank-3 shape, alpha broadcasting and index sizes.
  CURF_DSP_EXPORT Status stage_configuration(DType,
                                             std::span<const std::int64_t>,
                                             const CfarOptions&) noexcept;

  // The number of f64 coefficients for validated geometry; zero selects on-demand evaluation.
  CURF_DSP_EXPORT std::int64_t stage_coefficient_count(const CfarOptions&) noexcept;

  // Fill the caller-owned table and synchronize the preparation stream.
  // With no table, pass an invalid Tensor; no kernel or synchronization is needed.
  CURF_DSP_EXPORT Status prepare_stage(const CfarOptions&, const Tensor&, const Stream&) noexcept;

  // Validate the actual roles, disjoint spans and stream metadata without
  // writing payloads or submitting work.
  CURF_DSP_EXPORT Status stage_preflight(DType,
                                         const Array&,
                                         const Outputs&,
                                         const CfarOptions&,
                                         const Tensor& alpha,
                                         const Stream&) noexcept;

  // Refuse active capture; nonempty work also requires the current CUDA device.
  CURF_DSP_EXPORT Status stream_admission(const Stream&, bool nonempty) noexcept;

  // Submit the admitted dtype arithmetic on the stream; empty input
  // does no work. Callers order readiness and keep every owner alive.
  CURF_DSP_EXPORT Status run(DType,
                             const Array&,
                             const Outputs&,
                             const Tensor& alpha,
                             const CfarOptions&,
                             const Stream&) noexcept;
}  // namespace curf::dsp::cfar_detail
