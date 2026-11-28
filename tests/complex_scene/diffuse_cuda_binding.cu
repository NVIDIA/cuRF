// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// CUDA batch evaluation of the diffuse backscatter law, for the device checks.

#include <cuda/std/complex>
#include <curf_internal/device_buffer.hpp>

#include "diffuse_cuda_binding.hpp"

namespace curf::complex_scene {
  namespace {

    constexpr int kThreadsPerBlock = 128;

    __global__ void diffuse_backscatter_kernel(const DiffuseBackscatterCase* cases,
                                               std::size_t count,
                                               double* outputs) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      const DiffuseBackscatterCase& entry = cases[index];
      const double reflectivity = cuda::std::norm(
          po_detail::reflection_factor(entry.reflector, entry.polarization, entry.cosine));
      outputs[3 * index] = reflectivity;
      outputs[3 * index + 1] = diffuse_sigma0(entry.diffuse, reflectivity, entry.cosine);
      outputs[3 * index + 2] = backscatter_pattern(entry.diffuse, entry.cosine);
    }

  }  // namespace

  Status diffuse_backscatter_cuda(const std::vector<DiffuseBackscatterCase>& cases,
                                  std::vector<double>& reflectivity,
                                  std::vector<double>& sigma0,
                                  std::vector<double>& pattern,
                                  cudaStream_t stream) {
    reflectivity.clear();
    sigma0.clear();
    pattern.clear();
    if (cases.empty()) return success();
    internal::DeviceBuffer device_cases;
    internal::DeviceBuffer device_outputs;
    Status status = device_cases.reserve(cases.size() * sizeof(DiffuseBackscatterCase));
    if (is_ok(status)) status = device_outputs.reserve(3 * cases.size() * sizeof(double));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(device_cases.data(),
                                           cases.data(),
                                           cases.size() * sizeof(DiffuseBackscatterCase),
                                           cudaMemcpyHostToDevice,
                                           stream));
    if (!is_ok(status)) return status;
    const unsigned blocks =
        static_cast<unsigned>((cases.size() + kThreadsPerBlock - 1) / kThreadsPerBlock);
    diffuse_backscatter_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
        static_cast<const DiffuseBackscatterCase*>(device_cases.data()),
        cases.size(),
        static_cast<double*>(device_outputs.data()));
    status = launch_status();
    std::vector<double> outputs(3 * cases.size());
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(outputs.data(),
                                           device_outputs.data(),
                                           outputs.size() * sizeof(double),
                                           cudaMemcpyDeviceToHost,
                                           stream));
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
    if (!is_ok(status)) return status;
    for (std::size_t i = 0; i < cases.size(); ++i) {
      reflectivity.push_back(outputs[3 * i]);
      sigma0.push_back(outputs[3 * i + 1]);
      pattern.push_back(outputs[3 * i + 2]);
    }
    return success();
  }

}  // namespace curf::complex_scene
