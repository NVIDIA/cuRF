// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_TESTS_STREAM_GATE_HPP_
#define CURF_TESTS_STREAM_GATE_HPP_

#include <cuda_runtime_api.h>

#include <cstdint>

namespace curf_test {

  /**
   * @brief Hold a GPU stream behind a system-scope flag until the test explicitly releases it.
   * @details A pinned mapped flag and one tiny kernel avoid blocking CUDA's host callback thread,
   * which instrumentation may also need for API submission. No timer silently opens the gate;
   * CTest's process timeout bounds a deadlock. The caller keeps the stream alive through
   * destruction.
   */
  class GpuStreamGate {
   public:
    explicit GpuStreamGate(cudaStream_t stream);
    ~GpuStreamGate();

    GpuStreamGate(const GpuStreamGate&) = delete;
    GpuStreamGate& operator=(const GpuStreamGate&) = delete;

    /// @brief Release the waiting kernel with a system-scope store; repeated release is safe.
    void release() noexcept;

   private:
    cudaStream_t stream_;
    std::uint32_t* flag_ = nullptr;
  };

}  // namespace curf_test

#endif  // CURF_TESTS_STREAM_GATE_HPP_
