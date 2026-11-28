// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief CUDA kernel and batch wrappers for triangle PO, one thread per case.
 */
#include <cstdint>
#include <curf_internal/device_buffer.hpp>
#include <limits>

#include "po/triangle_po_cuda.hpp"

namespace curf::complex_scene {
  namespace {

    constexpr unsigned kThreadsPerBlock = 256;

    __global__ void triangle_po_amplitudes_kernel(const TrianglePoCase* cases,
                                                  std::size_t count,
                                                  c128* amplitudes) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      amplitudes[index] = triangle_po_case_amplitude(cases[index]);
    }
  }  // namespace

  Status launch_triangle_po_amplitudes(const TrianglePoCase* cases,
                                       std::size_t count,
                                       c128* amplitudes,
                                       cudaStream_t stream) noexcept {
    if (count == 0) return success();
    const std::size_t blocks = (count + kThreadsPerBlock - 1) / kThreadsPerBlock;
    if (blocks > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
      return failure(StatusCode::work_limit, "triangle PO: too many cases for one launch");
    }
    triangle_po_amplitudes_kernel<<<static_cast<unsigned>(blocks), kThreadsPerBlock, 0, stream>>>(
        cases,
        count,
        amplitudes);
    return launch_status();
  }

  Status triangle_po_amplitudes_cuda(const std::vector<TrianglePoCase>& cases,
                                     std::vector<std::complex<double>>& amplitudes,
                                     cudaStream_t stream) {
    amplitudes.clear();
    if (cases.empty()) return success();
    for (const TrianglePoCase& entry : cases) {
      if (!po_detail::surface_is_valid(entry.surface)) {
        return failure(StatusCode::invalid_argument,
                       "PO material permittivity must be finite with Im eps <= 0 (passive)");
      }
    }
    const std::size_t case_bytes = cases.size() * sizeof(TrianglePoCase);
    const std::size_t amplitude_bytes = cases.size() * sizeof(c128);

    internal::DeviceBuffer device_cases;
    internal::DeviceBuffer device_amplitudes;
    Status status = device_cases.allocate(case_bytes);
    if (!is_ok(status)) return status;
    status = device_amplitudes.allocate(amplitude_bytes);
    if (!is_ok(status)) return status;

    status = cuda_status(cudaMemcpyAsync(device_cases.data(),
                                         cases.data(),
                                         case_bytes,
                                         cudaMemcpyHostToDevice,
                                         stream));
    if (!is_ok(status)) return status;
    status = launch_triangle_po_amplitudes(static_cast<const TrianglePoCase*>(device_cases.data()),
                                           cases.size(),
                                           static_cast<c128*>(device_amplitudes.data()),
                                           stream);
    if (!is_ok(status)) return status;

    // std::complex<double> and c128 are both two adjacent doubles, real first.
    static_assert(sizeof(std::complex<double>) == sizeof(c128));
    amplitudes.resize(cases.size());
    status = cuda_status(cudaMemcpyAsync(amplitudes.data(),
                                         device_amplitudes.data(),
                                         amplitude_bytes,
                                         cudaMemcpyDeviceToHost,
                                         stream));
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
    if (!is_ok(status)) amplitudes.clear();
    return status;
  }

}  // namespace curf::complex_scene
