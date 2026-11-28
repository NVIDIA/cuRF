// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Whole-raster access to a terrain surface inside the plugin. The clutter
 * mechanism and the placement model bind their terrain slot as IEnvironmentModel and reach
 * this interface with terrain_layers_of; any other environment model there is refused at bind.
 */
#pragma once

#include <curf/core/status.hpp>
#include <curf/simulation/interfaces.hpp>

#include "layers/layer_views.hpp"

namespace curf::terrain {
  class ITerrainLayers {
   public:
    virtual ~ITerrainLayers() = default;

    /**
     * The layer grid, fixed by the surface's parameters at construction: valid before
     * prepare, so a binding model can check its region against it. It equals
     * LayerViews::grid after prepare.
     */
    virtual const LayerGrid& layer_grid() const noexcept = 0;

    /**
     * The const device views of every layer, the instance table and the grid, valid from a
     * successful prepare until the model is destroyed. invalid_argument before prepare. The
     * views never change after prepare, so readers need no synchronization with the model.
     */
    virtual Status layer_views(LayerViews& out) const noexcept = 0;
  };

  // The ITerrainLayers of a model (curf.terrain.surface), or null for any other model.
  inline const ITerrainLayers* terrain_layers_of(const IModel* model) noexcept {
    return dynamic_cast<const ITerrainLayers*>(model);
  }
}  // namespace curf::terrain
