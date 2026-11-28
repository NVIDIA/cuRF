// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief CUDA batch evaluation of triangle PO: one amplitude per TrianglePoCase.
 *
 * Each amplitude equals the test reference reference::triangle_po_amplitude for the same
 * case; both run the shared
 * double-precision math of po/triangle_po_math.hpp. Build cases on the host with
 * make_triangle_po_case.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <complex>
#include <cstddef>
#include <curf/core/status.hpp>
#include <curf/core/types.hpp>
#include <vector>

#include "po/triangle_po_math.hpp"

namespace curf::complex_scene {

  // Device form: cases and amplitudes are device arrays of count elements, and
  // amplitudes[i] belongs to cases[i]. The kernel is queued on stream without waiting.
  // The caller validates the surfaces (po_detail::surface_is_valid). Returns work_limit
  // when count needs more than 2^31 - 1 blocks.
  Status launch_triangle_po_amplitudes(const TrianglePoCase* cases,
                                       std::size_t count,
                                       c128* amplitudes,
                                       cudaStream_t stream) noexcept;

  // Host convenience on the current CUDA device: copies cases in, runs the device form
  // on stream, waits, and resizes amplitudes to cases.size(). Returns invalid_argument
  // when a case's surface is not finite and passive.
  Status triangle_po_amplitudes_cuda(const std::vector<TrianglePoCase>& cases,
                                     std::vector<std::complex<double>>& amplitudes,
                                     cudaStream_t stream = nullptr);

}  // namespace curf::complex_scene
