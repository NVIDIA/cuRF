// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The meshes of curf.terrain.clutter: complex-scene
 * meshes bound through the optional repeated slot `meshes`, each placed by a placement that is
 * also bound in `objects`, traced with the complex-scene mesh occlusion
 * (<curf/simulation/complex_scene/mesh_occlusion.hpp>). A ground, canopy or trunk carrier is
 * dark in a TX row when the segment from its visibility point to the row's visibility TX (the
 * horizon march's endpoints) meets a posed mesh. The meshes are static: one frame, posed at
 * prepare. Only the candidates, the carriers whose segment to some planned visibility TX can meet a
 * mesh's bounding sphere, are traced; per tile and block, at the rows where the carrier kernel
 * evaluates its march.
 *
 * Without OptiX the mesh occlusion is a stub, and binding a mesh is refused (not_supported).
 * Evaluate with meshes is not graph-capturable: the occlusion queues structure work.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <memory>
#include <vector>

#include "mechanism/clutter_kernels.hpp"
#include "mechanism/terrain_object.hpp"

namespace curf::terrain {
  // What prepare needs from the mechanism, after its carrier lists.
  struct MeshShadowSetup {
    clutter::CarrierConstants constants;
    std::int64_t carrier_count;
    std::int64_t tile;   // carriers per tile
    std::int64_t tiles;  // tiles per block
    std::int64_t max_rows;
    bool shadow;                               // components.shadow: without it nothing is traced
    Epoch epoch;                               // the collection epoch: the meshes' pose time 0
    const std::vector<double>* visibility_tx;  // planned visibility TX [n][3]; null: unknown
    double region_corners_m[4][2];
  };

  class MeshShadows {
   public:
    MeshShadows() noexcept;
    ~MeshShadows();
    MeshShadows(const MeshShadows&) = delete;
    MeshShadows& operator=(const MeshShadows&) = delete;

    /**
     * The models bound to `slot`, after `objects` were read. invalid_argument for a model that
     * is not an IRigidMesh, a mesh without triangles or with open edges (the log names its
     * mesh id and the open-edge count), a mesh whose kinematics is not an
     * curf.terrain.placement on `terrain`, or whose placement is not in `objects`.
     * not_supported with meshes when the build lacks the complex-scene tracer. Without
     * meshes nothing is constructed.
     */
    Status bind(const ModelBindings& bindings,
                std::uint32_t slot,
                const ITerrainLayers* terrain,
                const std::vector<const ITerrainObject*>& objects) noexcept;
    bool present() const noexcept;

    // Per object of `objects`, in order: 1 when a bound mesh is placed by it.
    const std::vector<std::uint8_t>& meshed_objects() const noexcept;

    /**
     * After the carrier lists, on the prepare stream (synchronized here): the bounding spheres,
     * the candidates, their tile offsets, the occlusion (one frame, posed at time 0 of the
     * collection epoch, anchored at the mean pose origin) and the info line. With shadow off
     * only the line. Every candidate is kept when the planned visibility TX are unknown.
     */
    Status prepare(const MeshShadowSetup& setup, cudaStream_t stream) noexcept;

    /**
     * Queues the occlusion of tile `index`'s segments over the block's rows on stream and
     * returns the tile's view for the carrier kernel (blocked null with shadow off).
     */
    Status occlude_tile(std::int64_t index,
                        const clutter::CarrierConstants& constants,
                        const clutter::RowState* row_states,
                        std::int32_t rows,
                        clutter::MeshTile& out,
                        cudaStream_t stream) noexcept;

    void release() noexcept;  // frees the device state; the bindings stay

   private:
    struct State;
    std::unique_ptr<State> state_;
  };
}  // namespace curf::terrain
