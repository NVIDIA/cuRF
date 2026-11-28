// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The device side of curf.terrain.clutter: the plain data its kernels take by value
 * and the launchers. Prepare builds the object-top raster, the scene extremes and the carrier
 * lists (CUB compaction, deterministic order); evaluate runs one row kernel per block and one
 * carrier kernel per tile, with no allocation, copy or synchronization (graph-capturable). With
 * meshes, prepare also compacts the mesh-shadow candidates, and each tile's segments
 * are written for the complex-scene mesh occlusion before its carrier kernel reads the result.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/core/types.hpp>
#include <curf/simulation/complex_scene/mesh_occlusion.hpp>
#include <vector>

#include "layers/layer_views.hpp"
#include "mechanism/terrain_object.hpp"
#include "physics/sigma0_tables.hpp"

namespace curf::terrain::clutter {
  // Components: the high byte of class_id.
  inline constexpr int kGroundComponent = 0;
  inline constexpr int kCanopyComponent = 1;
  inline constexpr int kTrunkComponent = 2;

  // Phasors of the Billingsley motion process g_p(t).
  inline constexpr int kMotionPhasors = 16;

  // The ground patches of the region: patch p = i_y nx + i_x at origin + ((i + 1/2) spacing).
  struct PatchLattice {
    double origin_m[2];
    double spacing_m;
    std::int32_t nx;
    std::int32_t ny;
  };

  /**
   * Objects of the `objects` slot: their shapes and the object-top raster on the layer
   * grid (absolute top z, -inf where no footprint covers the cell center). Null raster
   * and count 0 without objects. meshed [count] marks the mesh objects (placements of a mesh in
   * the `meshes` slot): their ground stays, hidden by the mesh, and their raster cells
   * hold -FLT_MAX (cleared for crowns, never opaque); null without meshes.
   */
  struct ObjectView {
    const TerrainObjectShape* shapes;
    std::int32_t count;
    const float* top_m;
    const std::uint8_t* meshed;
  };

  /**
   * The emitted carriers in their fixed order: ground patches, then canopy (patch-major, layer
   * minor), then trunks. A null ground list is the identity (every patch, no objects).
   */
  struct CarrierLists {
    std::int64_t ground_count;
    std::int64_t canopy_patch_count;
    std::int64_t trunk_count;
    std::int32_t canopy_layers;
    const std::int32_t* ground_patches;
    const std::int32_t* canopy_patches;
    const std::int32_t* trunk_instances;  // rows of the instance table
  };

  // The receive-window delays kept, with a slack below the culling margin.
  struct ReceiveSpan {
    std::int32_t enabled;  // 0 for fd_stepped
    double lower_s;
    double upper_s;
    double slack_s;
  };

  // One TX row of a block, derived on the device (no host copy in evaluate).
  struct RowState {
    double tx_m[3];          // the row's TX, scene frame
    double visibility_m[3];  // the TX of the horizon test: at the nearest knot
    double srp_m[2];         // the footprint-culling center (horizontal)
    double wavenumber_rad_m;
    double doppler_per_velocity;  // 2 f / c, Hz per m/s
    double motion_time_s;         // since the motion reference epoch
    float motion_dc;
    float motion_ac;
    std::int32_t has_srp;
    std::int32_t srp_window;  // the lowest window whose nominal row this is; INT32_MAX for none
  };

  struct RowInputs {
    std::int64_t epoch_ns;     // BlockHeader.epoch
    const double* anchor;      // [3]
    const double* tx_time;     // [T]
    const double* tx_pos;      // [T, 3]
    const float* tx_vel;       // [T, 3]
    const double* carrier_hz;  // [T]
    std::int32_t rows;
    const std::int32_t* nominal_tx;  // [W]; null without footprint culling
    const void* srp;                 // [W, 3], f64 or f32; null without footprint culling
    std::int32_t srp_is_f64;
    std::int32_t windows;
  };

  struct RowSettings {
    std::int64_t interval_ns;          // tau; 0 tests every pulse
    std::int64_t motion_reference_ns;  // the motion clock's origin (default: collection epoch)
    double ratio_reference;            // Billingsley r at reference_frequency_hz
    double reference_frequency_hz;
  };

  struct CarrierConstants {
    LayerViews layers;
    TableView tables;
    std::int32_t band;  // Band
    PatchLattice lattice;
    CarrierLists lists;
    ObjectView objects;
    std::int32_t shadow;
    std::int32_t motion;
    double march_step_m;    // delta s = L / 2
    double self_shadow_m;   // epsilon of the opaque test
    double stop_height_m;   // no surface or object rises above it
    RngKey speckle_key[2];  // ground, canopy
    RngKey dither_key;      // canopy position and height
    RngKey motion_key[2];   // ground, canopy
    double beta_s_per_m;    // Billingsley shape
    ReceiveSpan span;
    double footprint_radius_m;  // 0: no footprint culling
  };

  /**
   * The knot transmissivity cache. A carrier's transmissivity is a pure function of the
   * carrier and its row's visibility TX (a knot), so a march result is kept across blocks in
   * one of kKnotSlots slots, each keyed on the device by its knot (no host read). Each slot
   * assignment gets a new generation; an entry is valid for its slot's current generation only.
   */
  inline constexpr int kKnotSlots = 2;

  struct KnotEntry {
    float hh;
    float vv;
    std::uint32_t generation;  // 0: never written
    std::uint32_t unused;
  };

  // The slots' keys, zero-initialized at prepare (generation 0: empty).
  struct KnotSlotState {
    double key[kKnotSlots][3];
    std::uint32_t generation[kKnotSlots];
    std::uint32_t next_generation;
    std::int64_t last_used[kKnotSlots];
    std::int64_t blocks;
  };

  // A row's slot (-1: not cached, the row runs its own march) and the slot's generation.
  struct RowKnot {
    std::int32_t slot;
    std::uint32_t generation;
  };

  // entries [kKnotSlots][stride] by carrier index; rows null: no cache.
  struct KnotCacheView {
    const RowKnot* rows;
    KnotEntry* entries;
    std::int64_t stride;
  };

  /**
   * The mesh shadows of one tile: its candidates, candidates[first, first + count)
   * (ascending carrier indices of the whole list), and the occlusion of their segments,
   * blocked [rows][count]: segment (r, j) from candidate j's visibility point to row r's
   * visibility TX, traced only at the rows where the carrier kernel evaluates its march. Null
   * blocked without meshes or without shadow.
   */
  struct MeshTile {
    const std::int32_t* candidates;
    std::int64_t first;
    std::int32_t count;
    const std::uint8_t* blocked;
  };

  // One sub-batch: carriers [first, first + count) of the lists, every row of the block.
  struct CarrierTile {
    std::int64_t first;
    std::int32_t count;
    std::int32_t rows;
    const RowState* row_states;
    const double* block_anchor;  // [3]
    double* anchor;              // [3]
    double* position;            // [T, count, 3]
    float* velocity;             // [T, count, 3]
    c64* amplitude;              // [T, count, 2]
    std::int64_t* instance_id;
    std::uint16_t* class_id;
    std::uint8_t* bounce_order;
    MeshTile mesh;
    KnotCacheView knots;  // the knot transmissivity cache
  };

  // A mesh's bounding sphere as posed at prepare, scene frame (for the mesh-shadow candidates).
  struct MeshSphere {
    double center_m[3];
    double radius_m;
    double disk_m;  // the horizontal prefilter radius; +inf without a bound
  };

  // ---- Prepare ----

  // top_m [cells]: the object-top raster (-FLT_MAX for a mesh object);
  // covered_cells [count]: the number of cell centers inside each object's footprint.
  // meshed may be null.
  Status launch_object_raster(const LayerGrid& grid,
                              const TerrainObjectShape* shapes,
                              std::int32_t count,
                              const std::uint8_t* meshed,
                              float* top_m,
                              unsigned long long* covered_cells,
                              cudaStream_t stream) noexcept;

  /**
   * The largest elevation + canopy top of a cell (surface_max_m), the largest elevation,
   * canopy top and object top, and the smallest elevation, over the whole layer grid. Waits for
   * the stream (prepare only).
   */
  struct SceneExtremes {
    double surface_max_m;
    double elevation_max_m;
    double canopy_top_max_m;
    double object_top_max_m;  // -inf without objects
    double elevation_min_m;
  };
  Status scene_extremes(const LayerViews& layers,
                        const float* object_top_m,
                        SceneExtremes& out,
                        cudaStream_t stream) noexcept;

  /**
   * Compacts, in ascending order, the patches outside every footprint but the mesh objects'
   * (ground), the patches with canopy outside every footprint (canopy) and the instances with a
   * trunk carrier (trunk):
   * template broadleaf or conifer, trunk diameter > 0, stem in the half-open region, outside
   * every footprint. Each list is allocated (cudaMalloc) at its exact length; a null pointer
   * with count 0 when empty. The ground list is built only with objects. Waits for the stream.
   * trunk_id_overflow reports an instance id >= 2^63 among the trunks.
   */
  struct ListRequest {
    LayerViews layers;
    PatchLattice lattice;
    ObjectView objects;
    double region_origin_m[2];
    double region_extent_m[2];
    bool ground;
    bool canopy;
    bool trunk;
  };
  struct ListResult {
    std::int32_t* ground_patches = nullptr;
    std::int64_t ground_count = 0;
    std::int32_t* canopy_patches = nullptr;
    std::int64_t canopy_patch_count = 0;
    std::int32_t* trunk_instances = nullptr;
    std::int64_t trunk_count = 0;
    bool trunk_id_overflow = false;
  };
  Status build_lists(const ListRequest& request, ListResult& out, cudaStream_t stream) noexcept;

  // ---- Evaluate ----

  // RowState of every row of the block; with footprint culling, each window's SRP on its
  // nominal row.
  Status launch_row_states(const RowInputs& inputs,
                           const RowSettings& settings,
                           RowState* out,
                           cudaStream_t stream) noexcept;

  // Labels, positions, velocity 0 and amplitudes of one tile; thread 0 writes the anchor.
  Status launch_carriers(const CarrierConstants& constants,
                         const CarrierTile& tile,
                         cudaStream_t stream) noexcept;

  // Assigns the block's rows to knot slots (one thread, in row order): a row whose
  // visibility TX is a slot's key reads that slot; otherwise the least recently used slot that
  // no earlier row of the block holds takes the knot with a new generation; with none left the
  // row is not cached.
  Status launch_knot_slots(const RowState* rows,
                           std::int32_t count,
                           KnotSlotState* state,
                           RowKnot* out,
                           cudaStream_t stream) noexcept;

  // ---- Mesh shadows ----

  /**
   * Compacts, in ascending order, the carriers [0, carrier_count) whose segment from the
   * visibility point to some visibility TX of visibility_tx [tx_count][3] (device, scene frame)
   * meets the bounding sphere of some mesh (spheres [sphere_count], device), each sphere first
   * tested by its horizontal disk; every carrier with a null visibility_tx (the TX unknown).
   * Allocated at its exact length (cudaMalloc); null with count 0 when none. Waits for the
   * stream.
   */
  Status build_mesh_candidates(const CarrierConstants& constants,
                               std::int64_t carrier_count,
                               const MeshSphere* spheres,
                               std::int32_t sphere_count,
                               const double* visibility_tx,
                               std::int32_t tx_count,
                               std::int32_t*& candidates,
                               std::int64_t& candidate_count,
                               cudaStream_t stream) noexcept;

  // The lowest and highest visibility-point z of the carriers [0, carrier_count) (the disk
  // prefilter's height bounds). Waits for the stream.
  Status visibility_heights(const CarrierConstants& constants,
                            std::int64_t carrier_count,
                            double& low_m,
                            double& high_m,
                            cudaStream_t stream) noexcept;

  // The bounding sphere of `count` vertices (device, mesh frame, x y z rows) posed by rotation
  // and origin_m: the posed vertices' box center and the largest distance to it, plus margin_m
  // (deterministic: min and max reductions only); disk_m +inf. Waits for the stream.
  Status mesh_sphere(const double* vertices,
                     std::int64_t count,
                     const double (&rotation)[3][3],
                     const double (&origin_m)[3],
                     double margin_m,
                     MeshSphere& out,
                     cudaStream_t stream) noexcept;

  // offsets [tiles + 1]: the first candidate of every tile of `tile` carriers (and the count).
  // Waits for the stream.
  Status tile_candidate_offsets(const std::int32_t* candidates,
                                std::int64_t candidate_count,
                                std::int64_t tile,
                                std::int64_t tiles,
                                std::vector<std::int64_t>& offsets,
                                cudaStream_t stream) noexcept;

  // The segments of one tile's candidates over the block's rows, as MeshTile describes them.
  struct MeshSegments {
    const RowState* row_states;
    std::int32_t rows;
    const std::int32_t* candidates;
    std::int64_t first;  // the tile's first candidate
    std::int32_t count;  // the tile's candidates
    double anchor_m[3];  // the occlusion frame: scene minus anchor
  };

  // Segments (r, j) = r count + j in [first_segment, first_segment + segment_count), frame 0;
  // a row without a march evaluation gets a segment of kEmptySegment_m.
  Status launch_mesh_segments(const CarrierConstants& constants,
                              const MeshSegments& segments,
                              std::int64_t first_segment,
                              std::int64_t segment_count,
                              complex_scene::SegmentRay* rays,
                              std::uint32_t* frames,
                              cudaStream_t stream) noexcept;
}  // namespace curf::terrain::clutter
