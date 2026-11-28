// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Test helper: a device copy of reflectivity tables for the device lookups.
 *
 * The plug-in keeps its tables in the clutter field's planned storage (clutter/field.hpp);
 * this owner exists only so device_test.cu can check sigma0() on the device.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <curf/core/status.hpp>
#include <curf/simulation/land/reflectivity.hpp>
#include <span>

namespace curf::land_clutter {

  /** Owns one device ReflectivityTable per region, in region order. */
  class DeviceReflectivityTables {
   public:
    DeviceReflectivityTables() = default;
    ~DeviceReflectivityTables();
    DeviceReflectivityTables(const DeviceReflectivityTables&) = delete;
    DeviceReflectivityTables& operator=(const DeviceReflectivityTables&) = delete;

    /**
     * Replace the contents with the tables: allocate, copy on the stream and wait for
     * the copy (prepare only). An empty span is invalid_argument.
     */
    Status upload(std::span<const ReflectivityTable> tables, cudaStream_t stream) noexcept;

    const ReflectivityTable* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }

   private:
    void release() noexcept;

    ReflectivityTable* data_ = nullptr;
    std::size_t size_ = 0;
  };

}  // namespace curf::land_clutter
