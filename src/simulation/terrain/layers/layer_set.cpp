// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Device storage of the terrain layer set.
 */
#include "layers/layer_set.hpp"

#include <cuda_runtime_api.h>

#include <new>

namespace curf::terrain {
  LayerSet::~LayerSet() { release(); }

  void LayerSet::release() noexcept {
    for (void*& layer : layers_) {
      cudaFree(layer);
      layer = nullptr;
    }
    cudaFree(instances_);
    instances_ = nullptr;
    instance_count_ = 0;
    imported_layers_ = 0;
    instances_imported_ = false;
  }

  Status LayerSet::allocate(const LayerGrid& grid, const Georeference& georeference) noexcept {
    release();
    if (grid.nx <= 0 || grid.ny <= 0)
      return failure(StatusCode::invalid_argument, "terrain layer grid needs nx and ny > 0");
    try {
      georeference_ = georeference;
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "terrain layer set allocation failed");
    }
    grid_ = grid;
    for (const LayerInfo& info : kLayerInfos) {
      const std::size_t bytes = grid.cell_count() * dtype_bytes(info.dtype);
      const Status status =
          cuda_status(cudaMalloc(&layers_[static_cast<std::size_t>(info.id)], bytes));
      if (!is_ok(status)) {
        release();
        return status;
      }
    }
    return success();
  }

  float* LayerSet::f32(LayerId id) noexcept {
    return layer_info(id).dtype == LayerDType::f32 ? static_cast<float*>(data(id)) : nullptr;
  }

  std::uint8_t* LayerSet::u8(LayerId id) noexcept {
    return layer_info(id).dtype == LayerDType::u8 ? static_cast<std::uint8_t*>(data(id)) : nullptr;
  }

  Status LayerSet::resize_instances(std::int64_t count) noexcept {
    if (count < 0)
      return failure(StatusCode::invalid_argument, "terrain instance count must be >= 0");
    cudaFree(instances_);
    instances_ = nullptr;
    instance_count_ = 0;
    if (count == 0) return success();
    const Status status =
        cuda_status(cudaMalloc(reinterpret_cast<void**>(&instances_),
                               static_cast<std::size_t>(count) * sizeof(VegetationInstance)));
    if (is_ok(status)) instance_count_ = count;
    return status;
  }

  LayerViews LayerSet::views(std::int32_t device) const noexcept {
    const auto f32_layer = [this](LayerId id) { return static_cast<const float*>(data(id)); };
    const auto u8_layer = [this](LayerId id) { return static_cast<const std::uint8_t*>(data(id)); };
    return {grid_,
            device,
            f32_layer(LayerId::elevation),
            u8_layer(LayerId::land_cover),
            f32_layer(LayerId::canopy_top),
            f32_layer(LayerId::canopy_base),
            f32_layer(LayerId::canopy_density),
            u8_layer(LayerId::canopy_template),
            f32_layer(LayerId::soil_moisture),
            f32_layer(LayerId::soil_rms_height),
            f32_layer(LayerId::soil_correlation_length),
            f32_layer(LayerId::row_direction),
            f32_layer(LayerId::canopy_gain),
            instances_,
            instance_count_};
  }

  std::size_t LayerSet::device_bytes() const noexcept {
    std::size_t bytes = static_cast<std::size_t>(instance_count_) * sizeof(VegetationInstance);
    for (const LayerInfo& info : kLayerInfos)
      if (layers_[static_cast<std::size_t>(info.id)] != nullptr)
        bytes += grid_.cell_count() * dtype_bytes(info.dtype);
    return bytes;
  }
}  // namespace curf::terrain
