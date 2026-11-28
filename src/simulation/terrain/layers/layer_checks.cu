// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Kernels counting imported values outside their layer's rules, one thread per cell or
 * row and one atomic add per invalid entry.
 */
#include <algorithm>

#include "layers/layer_checks.hpp"

namespace curf::terrain {
  namespace {
    constexpr int kThreads = 256;
    constexpr std::int64_t kMaximumBlocks = 65535;

    // One rule per LayerId; values are read as their layer's dtype.
    struct CellRule {
      LayerId id;
      float low;  // the inclusive range of the soil layers
      float high;
      const std::uint8_t* land_cover;  // soil layers: road cells are exempt from the prior

      __device__ bool valid(const void* values, std::size_t cell) const {
        if (id == LayerId::land_cover)
          return static_cast<const std::uint8_t*>(values)[cell] < kLandClassCount;
        if (id == LayerId::canopy_template) {
          const std::uint8_t value = static_cast<const std::uint8_t*>(values)[cell];
          return value < kTemplateCount || value == kNoTemplate;
        }
        const float value = static_cast<const float*>(values)[cell];
        switch (id) {
          case LayerId::elevation:
            return isfinite(value);
          case LayerId::canopy_top:
          case LayerId::canopy_base:
            return isfinite(value) && value >= 0.0f;
          case LayerId::canopy_density:
            return value >= 0.0f && value <= 1.0f;
          case LayerId::row_direction:
            return !isinf(value);
          case LayerId::canopy_gain:
            return isfinite(value) && value > 0.0f;
          default:
            return (value >= low && value <= high) ||
                   (land_cover[cell] == id_of(LandClass::road) && isfinite(value) && value >= 0.0f);
        }
      }
    };

    __global__ void count_cells_kernel(CellRule rule,
                                       const void* values,
                                       std::size_t cell_count,
                                       unsigned long long* invalid) {
      const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
      for (std::size_t cell = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           cell < cell_count;
           cell += stride)
        if (!rule.valid(values, cell)) atomicAdd(invalid, 1ull);
    }

    __global__ void count_instances_kernel(const VegetationInstance* instances,
                                           std::int64_t count,
                                           LayerGrid grid,
                                           unsigned long long* invalid) {
      const double x_max_m = grid.origin_m[0] + grid.nx * grid.spacing_m;
      const double y_max_m = grid.origin_m[1] + grid.ny * grid.spacing_m;
      const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      for (std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           row < count;
           row += stride) {
        const VegetationInstance& instance = instances[row];
        const float values[] = {instance.ground_elevation_m,
                                instance.height_m,
                                instance.crown_semi_major_m,
                                instance.crown_semi_minor_m,
                                instance.crown_rotation_rad,
                                instance.crown_base_m,
                                instance.lean_azimuth_rad,
                                instance.lean_angle_rad,
                                instance.trunk_diameter_m};
        bool valid = instance.x_m >= grid.origin_m[0] && instance.x_m <= x_max_m &&
                     instance.y_m >= grid.origin_m[1] && instance.y_m <= y_max_m &&
                     instance.template_id < kTemplateCount &&
                     instance.process_id < kPlacementProcessCount;
        for (const float value : values) valid = valid && isfinite(value);
        valid = valid && instance.height_m >= 0.0f && instance.crown_semi_major_m >= 0.0f &&
                instance.crown_semi_minor_m >= 0.0f && instance.crown_base_m >= 0.0f &&
                instance.trunk_diameter_m >= 0.0f;
        if (!valid) atomicAdd(invalid, 1ull);
      }
    }

    int block_count(std::int64_t items) {
      return static_cast<int>(
          std::clamp<std::int64_t>((items + kThreads - 1) / kThreads, 1, kMaximumBlocks));
    }

    // Runs `launch(counter)` and returns the counter's final value; waits on the stream.
    template <class Launch>
    Status count_on_device(cudaStream_t stream, std::uint64_t& invalid, Launch&& launch) {
      unsigned long long* counter = nullptr;
      Status status = cuda_status(cudaMalloc(reinterpret_cast<void**>(&counter), sizeof(*counter)));
      if (!is_ok(status)) return status;
      unsigned long long host_count = 0;
      status = cuda_status(cudaMemsetAsync(counter, 0, sizeof(*counter), stream));
      if (is_ok(status)) {
        launch(counter);
        status = cuda_status(cudaGetLastError());
      }
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(&host_count,
                                             counter,
                                             sizeof(host_count),
                                             cudaMemcpyDeviceToHost,
                                             stream));
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      cudaFree(counter);
      invalid = host_count;
      return status;
    }
  }  // namespace

  Status count_invalid_cells(LayerId id,
                             const void* values,
                             const std::uint8_t* land_cover,
                             std::size_t cell_count,
                             cudaStream_t stream,
                             std::uint64_t& invalid) noexcept {
    CellRule rule{id, 0.0f, 0.0f, land_cover};
    if (id == LayerId::soil_moisture) {
      rule.low = static_cast<float>(kSoilMoistureMin);
      rule.high = static_cast<float>(kSoilMoistureMax);
    } else if (id == LayerId::soil_rms_height) {
      rule.low = static_cast<float>(kSoilRmsHeightMin_m);
      rule.high = static_cast<float>(kSoilRmsHeightMax_m);
    } else if (id == LayerId::soil_correlation_length) {
      rule.low = static_cast<float>(kSoilCorrelationLengthMin_m);
      rule.high = static_cast<float>(kSoilCorrelationLengthMax_m);
    }
    return count_on_device(stream, invalid, [&](unsigned long long* counter) {
      const int blocks = block_count(static_cast<std::int64_t>(cell_count));
      count_cells_kernel<<<blocks, kThreads, 0, stream>>>(rule, values, cell_count, counter);
    });
  }

  Status count_invalid_instances(const VegetationInstance* instances,
                                 std::int64_t count,
                                 const LayerGrid& grid,
                                 cudaStream_t stream,
                                 std::uint64_t& invalid) noexcept {
    invalid = 0;
    if (count == 0) return success();
    return count_on_device(stream, invalid, [&](unsigned long long* counter) {
      const int blocks = block_count(count);
      count_instances_kernel<<<blocks, kThreads, 0, stream>>>(instances, count, grid, counter);
    });
  }
}  // namespace curf::terrain
