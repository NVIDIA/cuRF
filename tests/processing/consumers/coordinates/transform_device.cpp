// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/coordinates/transform_device.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>

#include "curf/tensor.hpp"

namespace {
  /** @brief Keep this installed-consumer smoke test independent of project-private helpers. */
  void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }

  /** @brief Own caller payload storage, separate from allocation-free library transform values. */
  struct Payload {
    double* input = nullptr;
    float* output = nullptr;
    std::uint32_t* status = nullptr;

    ~Payload() {
      static_cast<void>(cudaFree(input));
      static_cast<void>(cudaFree(output));
      static_cast<void>(cudaFree(status));
    }
  };
}  // namespace

int main() {
  try {
    namespace c = curf::coordinates;
    curf::check_contract();
    Payload data;
    check(cudaMallocManaged(&data.input, 3 * sizeof(double)));
    check(cudaMallocManaged(&data.output, 3 * sizeof(float)));
    check(cudaMallocManaged(&data.status, sizeof(std::uint32_t)));
    data.input[0] = 6378138;
    data.input[1] = 2;
    data.input[2] = 3;
    const c::CartesianTransform t(
        c::CartesianFrame::ecef(),
        c::CartesianFrame(c::CoordinateFrameType::ned, c::GeodeticAnchor{0, 0, 0}));
    const DLDevice device{kDLCUDAManaged, 0};
    const auto input =
        curf::make_tensor_descriptor(data.input, std::array<std::int64_t, 1>{3}, device);
    const auto output =
        curf::make_tensor_descriptor(data.output, std::array<std::int64_t, 1>{3}, device);
    const auto status =
        curf::make_tensor_descriptor(data.status, std::array<std::int64_t, 0>{}, device);
    c::transform_positions<double, float>(t,
                                          input.dl_tensor(),
                                          output.dl_tensor(),
                                          status.dl_tensor());
    check(cudaStreamSynchronize(cudaStreamPerThread));
    if (*data.status != 0 || data.output[0] != 3 || data.output[1] != 2 || data.output[2] != -1)
      throw std::runtime_error("Installed Cartesian position mismatch");
    if (curf_cartesian_transform_vectors(&t.c_record(),
                                         &input.dl_tensor(),
                                         &output.dl_tensor(),
                                         &status.dl_tensor(),
                                         cudaStreamPerThread,
                                         nullptr) != CURF_SUCCESS)
      throw std::runtime_error("Installed Cartesian C submission failed");
    check(cudaStreamSynchronize(cudaStreamPerThread));
    if (*data.status != 0 || data.output[0] != 3 || data.output[1] != 2 ||
        data.output[2] != -6378138)
      throw std::runtime_error("Installed Cartesian vector mismatch");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
