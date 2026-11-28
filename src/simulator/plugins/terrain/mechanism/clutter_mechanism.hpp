// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf.terrain.clutter: the terrain clutter mechanism of the bound
 * curf.terrain.surface. Per TX row it writes diagonal [S_hh, S_vv] carriers in bounded tiles:
 * ground patches on the slope, canopy patches in dithered vertical layers and one
 * trunk-ground carrier per tree, attenuated through the crowns and shadowed by the terrain and
 * objects, with fixed speckle and Billingsley motion for the vegetated classes, and
 * with meshes bound also by those meshes. The mechanism declares no workspace:
 * prepare allocates the scratch of max_block_rows rows, and evaluate does no allocation, copy
 * or synchronization (graph-capturable without meshes).
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulation/land/internal_motion.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <curf/simulator/stage.hpp>
#include <memory>
#include <vector>

#include "layers/terrain_layers.hpp"
#include "mechanism/clutter_kernels.hpp"
#include "mechanism/clutter_settings.hpp"
#include "mechanism/mesh_shadows.hpp"
#include "mechanism/terrain_object.hpp"
#include "physics/sigma0_tables.hpp"

namespace curf::terrain {
  // Slot indices of curf.terrain.clutter, in registration order.
  inline constexpr std::uint32_t kClutterTerrainSlot = 0;
  inline constexpr std::uint32_t kClutterTimelineSlot = 1;
  inline constexpr std::uint32_t kClutterWaveformSlot = 2;
  inline constexpr std::uint32_t kClutterPlatformSlot = 3;
  inline constexpr std::uint32_t kClutterObjectsSlot = 4;
  inline constexpr std::uint32_t kClutterMeshesSlot = 5;

  class TerrainClutterMechanism final : public IScatteringMechanism, public IModelBinder {
   public:
    // Throws ParamError for a value the schema cannot refuse (read_clutter_settings).
    explicit TerrainClutterMechanism(const Params& params);
    ~TerrainClutterMechanism() override;
    TerrainClutterMechanism(const TerrainClutterMechanism&) = delete;
    TerrainClutterMechanism& operator=(const TerrainClutterMechanism&) = delete;

    ModelInfo info() const noexcept override;

    /**
     * Once, before prepare. invalid_argument for: a terrain that is not curf.terrain.surface;
     * a missing timeline or waveform; a platform that is not IKinematics; an object that
     * is not an ITerrainObject of the same surface; a carrier outside C or X band; a
     * region outside the terrain or off its layer grid; a patch spacing that does not divide
     * the layer spacing; an auto rule without a platform or with an unbounded timeline;
     * more carriers than one int32 header holds; a mesh refused by MeshShadows::bind
     * (not_supported for meshes without the complex-scene tracer). The auto spacing is
     * sized here from the range limit c / 2 B_r alone: the platform and timeline
     * may answer only after their own prepare, so prepare checks the aperture limit.
     */
    Status bind(const ModelBindings& bindings) noexcept override;

    // After bind: diagonal only, tiles of at most max_tile_carriers; invalid_argument before.
    Status capacity(MechanismCapacity& out) const noexcept override;

    /**
     * After the bound models' prepare, once: reads the layers, builds the sigma0 tables, the
     * object raster and the carrier lists, refuses more trunks than max_trunks, sets the
     * visibility interval and allocates the scratch of max_block_rows rows, on a private
     * stream it then waits for. invalid_argument for a run device other than the surface's, and
     * with auto spacing when the aperture limit (wavelength / 2 aperture angle at the first and
     * last planned TX) needs a finer spacing than bind sized. Warns for an object whose
     * footprint covers no layer cell center.
     */
    Status prepare(const RunContext& run) noexcept override;

    // invalid_argument before prepare; nothing to do after it.
    Status prepare_collection(const SceneSnapshot& scene,
                              const CollectionLookahead& lookahead,
                              const ExecCtx& ctx) noexcept override;

    /**
     * One reservation and submit per tile on ctx.stream, ordered after the sigma0 table build
     * (Sigma0Tables::wait) unless the stream is being captured; with meshes, each tile's mesh
     * occlusion first. invalid_argument before prepare, for a block without its device rows, a
     * row carrier in another band, or footprint culling without the SAR group; work_limit above
     * max_block_rows rows or the context's limits; not_supported with meshes on a capturing
     * stream (before any work).
     */
    Status evaluate(const PulseBlock& pulse,
                    const SceneSnapshot& scene,
                    ICarrierSink& sink,
                    const ExecCtx& ctx) const noexcept override;

    // The visibility interval in use after prepare (ns; 0 tests every pulse).
    std::int64_t visibility_interval_ns() const noexcept { return interval_ns_; }

   private:
    Status bind_models(const ModelBindings& bindings);
    Status bind_spacing();
    Status planned_transmissions(std::int64_t first_window,
                                 std::int64_t window_count,
                                 std::vector<double>& times_s) const;
    Status planned_poses(const std::vector<double>& times_s,
                         std::vector<double>& positions_m,
                         std::vector<double>& velocities_mps) const;
    Status aperture_spacing_limit(double& limit_m) const;
    Status derive_interval(const clutter::SceneExtremes& extremes);
    Status planned_visibility(std::vector<double>& tx_m) const;
    Status prepare_meshes(cudaStream_t stream);
    Status prepare_on(cudaStream_t stream, const RunContext& run);
    Status wait_for_tables(cudaStream_t stream) const noexcept;
    // invalid_argument with a formatted message held in this model until its next refusal.
    Status refusal(const char* format, ...) noexcept __attribute__((format(printf, 2, 3)));
    void release() noexcept;
    clutter::CarrierConstants constants() const noexcept;

    ClutterSettings settings_;
    char message_[512] = {};  // the text of the last refusal(), which a Status borrows
    bool bound_ = false;
    bool prepared_ = false;

    // Set by bind.
    const ITerrainLayers* layers_ = nullptr;
    const ITimeline* timeline_ = nullptr;
    const IWaveform* waveform_ = nullptr;
    const IKinematics* platform_ = nullptr;
    std::vector<const ITerrainObject*> objects_;
    std::unique_ptr<MeshShadows> meshes_;  // the `meshes` slot; nothing bound without meshes
    TimelineDescription timing_{};
    Band band_ = Band::x;
    LayerGrid grid_{};
    clutter::PatchLattice lattice_{};
    clutter::ReceiveSpan span_{};
    land_clutter::InternalMotion motion_{};
    double bandwidth_hz_ = 0.0;
    std::int64_t max_trunks_ = 0;
    MechanismCapacity capacity_{};

    // Set by prepare.
    Sigma0Tables tables_;
    LayerViews views_{};
    clutter::ListResult lists_{};
    TerrainObjectShape* shapes_ = nullptr;
    float* object_top_m_ = nullptr;
    std::uint8_t* meshed_ = nullptr;  // per object; null without meshes
    clutter::RowState* rows_ = nullptr;
    // The knot transmissivity cache; null without shadow or with tau = 0.
    clutter::KnotSlotState* knot_state_ = nullptr;
    clutter::RowKnot* row_knots_ = nullptr;
    clutter::KnotEntry* knot_entries_ = nullptr;
    std::int32_t object_count_ = 0;
    double stop_height_m_ = 0.0;
    double mesh_top_max_m_ = -INFINITY;  // the mesh objects' highest footprint top
    std::int64_t interval_ns_ = -1;
    std::int64_t carrier_count_ = 0;
  };
}  // namespace curf::terrain
