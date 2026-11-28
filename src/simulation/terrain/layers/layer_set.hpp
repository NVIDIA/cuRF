// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The terrain layer set: one device buffer per layer of the catalog on one grid, the
 * vegetation instance table, the georeference, and which layers an import supplied. The model
 * owns it; the generator fills it at prepare and the queries read it through LayerViews.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <string>

#include "layers/layer_catalog.hpp"
#include "layers/layer_views.hpp"

namespace curf::terrain {
  // Anchor of the local ENU frame. Metadata only; carried into the manifest.
  struct Georeference {
    double latitude_deg = 0.0;
    double longitude_deg = 0.0;
    double height_m = 0.0;
    std::string crs = "EPSG:4326";
  };

  class LayerSet {
   public:
    LayerSet() = default;
    LayerSet(const LayerSet&) = delete;
    LayerSet& operator=(const LayerSet&) = delete;
    ~LayerSet();

    /**
     * Allocates every layer for `grid` on the current device with cudaMalloc and clears the
     * instance table and the imported marks; layer contents are undefined until written.
     * Frees what an earlier call allocated first.
     */
    Status allocate(const LayerGrid& grid, const Georeference& georeference) noexcept;

    const LayerGrid& grid() const noexcept { return grid_; }
    const Georeference& georeference() const noexcept { return georeference_; }

    // Device storage of one layer, grid().cell_count() values of layer_info(id).dtype; null
    // before allocate. f32() is null for a u8 layer and u8() for an f32 layer.
    void* data(LayerId id) noexcept { return layers_[static_cast<std::size_t>(id)]; }
    const void* data(LayerId id) const noexcept { return layers_[static_cast<std::size_t>(id)]; }
    float* f32(LayerId id) noexcept;
    std::uint8_t* u8(LayerId id) noexcept;

    /**
     * Replaces the instance table by `count` rows on the current device (cudaMalloc),
     * contents undefined; count 0 frees it. invalid_argument for a negative count.
     */
    Status resize_instances(std::int64_t count) noexcept;
    VegetationInstance* instances() noexcept { return instances_; }
    const VegetationInstance* instances() const noexcept { return instances_; }
    std::int64_t instance_count() const noexcept { return instance_count_; }

    // Layers and the instance table an import supplied; the generator leaves them unchanged
    // and builds the rest consistently with them.
    std::uint32_t imported_layers() const noexcept { return imported_layers_; }
    bool layer_imported(LayerId id) const noexcept {
      return (imported_layers_ & layer_bit(id)) != 0;
    }
    bool instances_imported() const noexcept { return instances_imported_; }
    void mark_imported(LayerId id) noexcept { imported_layers_ |= layer_bit(id); }
    void mark_instances_imported() noexcept { instances_imported_ = true; }

    // The const device views; `device` is the device the buffers were allocated on.
    LayerViews views(std::int32_t device) const noexcept;

    // Bytes held on the device: the layers and the instance table.
    std::size_t device_bytes() const noexcept;

   private:
    void release() noexcept;

    LayerGrid grid_{};
    Georeference georeference_{};
    void* layers_[kLayerCount] = {};
    VegetationInstance* instances_ = nullptr;
    std::int64_t instance_count_ = 0;
    std::uint32_t imported_layers_ = 0;
    bool instances_imported_ = false;
  };
}  // namespace curf::terrain
