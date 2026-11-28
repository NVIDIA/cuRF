// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief What the clutter mechanism reads from an object bound in its repeated `objects` slot:
 * the footprint rectangle, the base height, the top and the entity, plus the terrain the object
 * stands on. curf.terrain.placement implements it; the mechanism builds its object-top
 * raster and its footprint mask from it at prepare.
 */
#pragma once

#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/simulation/interfaces.hpp>

#include "layers/terrain_layers.hpp"

namespace curf::terrain {
  /**
   * The closed footprint {c + u along + v across : |u| <= length_m / 2, |v| <= width_m / 2} in
   * the scene frame, along = (cos psi, sin psi) and across = (-sin psi, cos psi) at the heading
   * psi. The top over the body offset (u, v) is base_z_m + slope_along u + slope_across v +
   * height_m: the slopes are those of the conform plane fit, 0 for an upright object. Heights are
   * m above the anchor.
   */
  struct TerrainObjectShape {
    double center_m[2];
    double along[2];
    double across[2];
    double length_m;
    double width_m;
    double base_z_m;
    double slope_along;
    double slope_across;
    double height_m;
    std::uint64_t entity_id;
  };

  class ITerrainObject {
   public:
    virtual ~ITerrainObject() = default;

    // The surface the object stands on; the clutter refuses an object on another surface.
    virtual const ITerrainLayers* object_terrain() const noexcept = 0;

    // The footprint and top; valid after the object's own prepare, invalid_argument before.
    virtual Status object_shape(TerrainObjectShape& out) const noexcept = 0;
  };

  // The ITerrainObject of a model bound in the clutter's `objects` slot, or null for any other.
  inline const ITerrainObject* terrain_object_of(const IModel* model) noexcept {
    return dynamic_cast<const ITerrainObject*>(model);
  }
}  // namespace curf::terrain
