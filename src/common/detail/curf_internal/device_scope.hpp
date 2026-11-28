// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Makes a device current for one model call and restores the caller's device afterwards.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/core/status.hpp>

namespace curf::internal {
  class DeviceScope {
   public:
    DeviceScope() = default;
    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;
    ~DeviceScope() {
      if (changed_) cudaSetDevice(previous_);
    }

    // Records the current device and makes `device` current; the destructor restores the
    // recorded device only when this call changed it.
    Status enter(std::int32_t device) noexcept {
      Status status = cuda_status(cudaGetDevice(&previous_));
      if (!is_ok(status) || previous_ == device) return status;
      status = cuda_status(cudaSetDevice(device));
      changed_ = is_ok(status);
      return status;
    }

   private:
    int previous_ = 0;
    bool changed_ = false;
  };
}  // namespace curf::internal
