// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_IO_SICD_DEVICE_HPP_
#define CURF_SRC_IO_SICD_DEVICE_HPP_

#include <cuda.h>
#include <cuda_runtime_api.h>

#include "io/sicd/host.hpp"

namespace curf::io::sicd::detail {
  void admit_stream(cudaStream_t stream);

  class DeviceStaging {
   public:
    DeviceStaging() = default;
    DeviceStaging(const DeviceStaging&) = delete;
    DeviceStaging& operator=(const DeviceStaging&) = delete;
    ~DeviceStaging();

    void admit(const DLTensor& tensor, TensorView view);
    void read(int fd,
              ImageLayout layout,
              std::uint64_t offset,
              TensorView output,
              cudaStream_t stream);
    void write(int fd,
               ImageLayout layout,
               std::uint64_t offset,
               TensorView input,
               bool narrow,
               bool& wrote,
               cudaStream_t stream);
    void close();

   private:
    void wait();
    void record(cudaStream_t stream);
    void recover(cudaStream_t stream) noexcept;
    CUcontext context_ = nullptr;
    cudaEvent_t done_ = nullptr;
    std::byte* pinned_ = nullptr;
    std::size_t max_pitch_ = 0;
    bool pending_ = false;
    cudaError_t uncertain_ = cudaSuccess;
  };
}  // namespace curf::io::sicd::detail

#endif  // CURF_SRC_IO_SICD_DEVICE_HPP_
