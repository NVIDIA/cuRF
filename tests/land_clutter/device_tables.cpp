// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Upload of the reflectivity tables to the device (test helper).
 */
#include "device_tables.hpp"

namespace curf::land_clutter {

  DeviceReflectivityTables::~DeviceReflectivityTables() { release(); }

  void DeviceReflectivityTables::release() noexcept {
    if (data_ != nullptr) cudaFree(data_);
    data_ = nullptr;
    size_ = 0;
  }

  Status DeviceReflectivityTables::upload(std::span<const ReflectivityTable> tables,
                                          cudaStream_t stream) noexcept {
    if (tables.empty())
      return failure(StatusCode::invalid_argument, "no reflectivity tables to upload");
    release();
    const std::size_t bytes = tables.size_bytes();
    void* pointer = nullptr;
    Status status = cuda_status(cudaMalloc(&pointer, bytes));
    if (!is_ok(status)) return status;
    data_ = static_cast<ReflectivityTable*>(pointer);
    status =
        cuda_status(cudaMemcpyAsync(data_, tables.data(), bytes, cudaMemcpyHostToDevice, stream));
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
    if (!is_ok(status)) {
      release();
      return status;
    }
    size_ = tables.size();
    return success();
  }

}  // namespace curf::land_clutter
