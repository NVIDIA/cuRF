// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf.terrain.placement: the static IKinematics that sets an object
 * on the bound terrain surface, upright on the lowest terrain under its footprint or conformed
 * to the plane fitted under it. The pose is computed once on the device at prepare; pose()
 * copies it on the host. The clutter's `objects` slot reads it as an ITerrainObject.
 */
#pragma once

#include <array>
#include <cstdint>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <curf/simulator/stage.hpp>

#include "layers/terrain_layers.hpp"
#include "mechanism/terrain_object.hpp"
#include "placement/footprint.hpp"
#include "placement/placement_registration.hpp"

namespace curf::terrain {
  enum class PlacementMode : std::uint8_t { upright, conform };

  class TerrainPlacementModel final : public IKinematics,
                                      public IModelBinder,
                                      public ITerrainObject,
                                      public IEnvironmentSource {
   public:
    // Throws ParamError for a value the schema cannot refuse: a side, height or entity id
    // that is not positive, or a nonfinite number.
    explicit TerrainPlacementModel(const Params& params);

    ModelInfo info() const noexcept override;

    /**
     * Exactly one model, the curf.terrain.surface reached as ITerrainLayers, in the
     * `terrain` slot, once. A footprint with a corner outside the closed layer rectangle is
     * refused here: the surface's grid is known from its construction.
     */
    Status bind(const ModelBindings& bindings) noexcept override;

    /**
     * After the surface's prepare, once: refuses a footprint outside the terrain, then
     * evaluates the base on run.device (the surface's device) and caches the pose on the host.
     */
    Status prepare(const RunContext& run) noexcept override;

    std::uint64_t entity_id() const noexcept override { return entity_id_; }

    /**
     * Host f64 views (Device::host or host_pinned): t_s [N], pos [N, 3], vel [N, 3], attitude
     * [N, 4], angular_velocity [N, 3] or empty. Every row is the same static pose, bitwise,
     * whatever the epoch and time; velocities are exactly 0. Refused with the outputs
     * untouched before prepare, for any other view or for a nonfinite time.
     */
    Status pose(Epoch epoch,
                const TensorView& t_s,
                TensorView pos,
                TensorView vel,
                TensorView attitude,
                TensorView angular_velocity) const noexcept override;

    // The bound surface; null before bind.
    const ITerrainLayers* object_terrain() const noexcept override { return layers_; }

    // The bound surface as the environment the object stands on (IEnvironmentSource), so
    // a consumer such as scene_sbr can refuse a mesh placed on another surface than its own;
    // null before bind.
    const IEnvironmentModel* environment() const noexcept override { return environment_; }

    // The footprint, the pose z as the base (base_offset_m included), the conform slopes (0
    // when upright) and height_m; invalid_argument before prepare.
    Status object_shape(TerrainObjectShape& out) const noexcept override;

   private:
    std::uint64_t entity_id_ = 1;
    PlacementMode mode_ = PlacementMode::upright;
    double heading_rad_ = 0.0;
    double height_m_ = 0.0;
    double base_offset_m_ = 0.0;
    Footprint footprint_{};

    const ITerrainLayers* layers_ = nullptr;
    const IEnvironmentModel* environment_ = nullptr;
    bool prepared_ = false;

    std::array<double, 3> position_m_{};
    std::array<double, 4> attitude_{1.0, 0.0, 0.0, 0.0};  // body to scene, [w, x, y, z]
    double slope_along_ = 0.0;
    double slope_across_ = 0.0;
  };
}  // namespace curf::terrain
