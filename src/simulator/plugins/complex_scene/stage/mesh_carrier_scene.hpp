// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The carriers of a mesh scene: PO tiles, and for method sbr the SBR paths.
 *
 * The po and sbr mechanisms (stage/mechanism.cpp) use it: the tiles and the
 * memory plan at bind, the tracer and device storage at prepare, and per block
 * the TX row poses, the SBR paths and the carrier writers.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <curf/contracts/data.hpp>
#include <curf/core/status.hpp>
#include <curf/simulator/runtime/planning.hpp>
#include <curf_internal/device_buffer.hpp>
#include <span>
#include <vector>

#include "carriers/equivalent_points.hpp"
#include "stage/mesh_poses.hpp"
#include "stage/models.hpp"
#include "stage/sbr_path_slots.hpp"
#include "stage/stage_support.hpp"
#include "trace/cuda_resources.hpp"
#include "trace/tracer.hpp"

namespace curf::complex_scene {

  // How a mesh's carriers are made: alone (po, sbr: its own tracer, its columns from 0,
  // and for sbr its path slots), or as one member of a scene (scene_sbr: its PO tiles and
  // diffuse points only, from a column the scene assigns, shadowed by the scene).
  enum class MeshCarrierUse : std::uint8_t { alone, scene_member };

  // Occludes the shadow rays of a scene member's PO chunk against the whole scene. The
  // rays are in the mesh frame of chunk.poses; the call queues the flags into
  // chunk.blocked on stream and may rewrite the rays.
  class ShadowOcclusion {
   public:
    virtual Status occlude(const PoTileChunk& chunk,
                           std::uint32_t mesh,
                           cudaStream_t stream) noexcept = 0;

   protected:
    ~ShadowOcclusion() = default;
  };

  /**
   * plan (configure, host only) splits the mesh (mesh/tiling.hpp), builds one
   * TrianglePoCase template and centroid per tile and the bounding sphere of the tile
   * centroids, and sizes every private allocation for the runtime planner. prepare
   * builds the tracer in the mesh frame, uploads the tiles, allocates scratch for one
   * chunk of max_chunk_entries [TX row, tile] entries and, for method sbr, discovers the
   * candidate set at the anchors. Per block one upload carries the row poses, ahead of
   * the PO chunks on the scatter stage stream, so the next block's host work waits only for that
   * upload; the SBR evaluation of a block runs on the solver's stream after the previous
   * block's carrier writes. Scratch is reused across blocks: each block first waits for
   * the previous block's upload (host) and kernels (stream).
   *
   * With the solver's diffuse block enabled, the diffuse points of every tile follow
   * the tiles (po/diffuse_math.hpp: 2^m stratified points per tile, or one kept at random
   * for a small tile; none for a material with S = 0). Method sbr adds the path slots of
   * stage/sbr_path_slots.hpp after them, so every row has N = tiles + diffuse points +
   * max_paths_per_row carriers. A scene member (MeshCarrierUse::scene_member) has no
   * tracer and no path slots: prepare_member places its columns in the scene's rows and
   * routes its shadow rays to the scene's ShadowOcclusion.
   *
   * Declared memory (allocations()): on the device, the templates and tile geometry
   * (N * (sizeof(TrianglePoCase) + sizeof(PoTileGeometry))), the pose rows (512 *
   * sizeof(MeshRowPose)), the chunk scratch (E * (sizeof(TrianglePoCase) + 16), plus
   * E * (sizeof(Ray) + 1) with shadowing, E = min(max_chunk_entries, 512 * N)) and the
   * tracer's own estimate (Tracer::estimate_build_bytes at discovery); pinned, the pose rows; on
   * the host, the tile geometry and the templates kept until prepare; plus the SBR declarations of
   * SbrPathSlots::add_allocations.
   */
  class MeshCarrierScene {
   public:
    // The most TX rows one block may have: the size of the pose rows.
    static constexpr std::int32_t kMaximumRows = kMaximumWindows;

    MeshCarrierScene() = default;
    MeshCarrierScene(const MeshCarrierScene&) = delete;
    MeshCarrierScene& operator=(const MeshCarrierScene&) = delete;
    // Waits for the last queued block: its kernels use the tracer and the scratch.
    ~MeshCarrierScene();

    // Host work at configure; no CUDA work.
    Status plan(const MeshModel& mesh, const SolverSettings& solver, MeshCarrierUse use) noexcept;

    // Discovery: set the tracer row, a zero placeholder until then, from
    // Tracer::estimate_build_bytes, the OptiX accel-size query for this mesh (a CUDA call,
    // so not at configure).
    Status estimate_tracer(const MeshModel& mesh) noexcept;

    // The private allocations sized by plan, for PlanningStageInfo.
    std::span<const AllocationScale> allocations() const noexcept { return allocations_; }

    // maximum_rows (the planned block size) sizes the SBR path rows; anchors are the
    // SBR discovery geometries (method sbr; ignored for po).
    Status prepare(const MeshModel& mesh,
                   const SolverSettings& solver,
                   std::int32_t maximum_rows,
                   const std::vector<SbrGeometry>& anchors,
                   double anchor_coverage_rad) noexcept;

    // A scene member's setup: the uploads and scratch of prepare, its first column and the
    // scene's row stride (carriers per row), and the scene's occlusion, which `mesh` names
    // this member to. The occlusion must outlive the member.
    Status prepare_member(std::size_t first_column,
                          std::size_t row_stride,
                          std::uint32_t mesh,
                          ShadowOcclusion& occlusion) noexcept;

    // Carriers per TX row: the tiles, the diffuse points, then the SBR path slots.
    std::size_t carrier_count() const noexcept {
      return tiles_.size() + diffuse_count_ + path_slots_.slot_count();
    }
    // PO tiles of the planned mesh (after plan).
    std::size_t tile_count() const noexcept { return tiles_.size(); }
    // Diffuse points per TX row (after plan); 0 with the diffuse block disabled.
    std::size_t diffuse_count() const noexcept { return diffuse_count_; }

    // [TX row, tile] entries per PO chunk (after plan).
    std::size_t chunk_entries() const noexcept { return chunk_entries_; }
    // The mesh-frame PO tile geometry (after plan).
    const std::vector<PoTileGeometry>& tiles() const noexcept { return tiles_; }

    // TX rows one block may have: the pose rows, and for sbr the path rows.
    std::int32_t row_capacity() const noexcept;

    // Scene center (m) and radius of a sphere holding every tile centroid in a TX row
    // whose pose compute_poses filled; the center is posed with the arithmetic of the
    // writers, the radius is in the mesh frame.
    ScenePoint bounding_center(int tx_row) const noexcept;
    double bounding_radius_m() const noexcept { return bounding_radius_m_; }

    // Method sbr: a TX row's path count and total path-length range from compute_paths
    // (a monostatic path's equivalent point lies at half its length from the TX), and the
    // discovery that fixed the candidates.
    const SbrRowSummary& path_summary(int tx_row) const noexcept {
      return path_slots_.summary(tx_row);
    }
    bool has_paths() const noexcept { return path_slots_.slot_count() > 0; }
    const SbrPathSlots& path_slots() const noexcept { return path_slots_; }

    // Fill the pinned pose of every TX row from the mesh's kinematics at the row's TX
    // time: the mesh origin o(t), the mesh-to-scene rotation Q(t), the body motion, the
    // radar in the mesh frame Q^T (TxPos - o(t)), the scene vertical Q^T z and the carrier
    // frequency. The caller ensures tx_count <= row_capacity(). Waits first for the previous
    // block's upload from the same rows.
    Status compute_poses(const MeshModel& mesh, const PulseBlock& pulse) noexcept;

    // Method sbr: the SBR paths of the first row_count TX rows, from their poses
    // (SbrPathSlots::compute). Does nothing for method po.
    Status compute_paths(int row_count) noexcept;

    // The pose compute_poses filled for a TX row.
    const MeshRowPose& row_pose(int tx_row) const noexcept { return poses()[tx_row]; }

    // Upload the row poses and paths, and queue every carrier row of the block on stream.
    // A scene member queues its own columns; the scene queues its paths.
    Status write(const CarrierArrays& arrays,
                 std::size_t row_count,
                 const ScenePoint& reference_anchor_m,
                 cudaStream_t stream) noexcept;

   private:
    MeshRowPose* poses() const noexcept { return static_cast<MeshRowPose*>(host_poses_.get()); }

    Status split_mesh(const MeshModel& mesh, const SolverSettings& solver);
    Status plan_diffuse(const MeshModel& mesh,
                        const SolverSettings& solver,
                        const TriangleMesh& tiles);
    void plan_allocations(const MeshModel& mesh, const SolverSettings& solver);
    Status upload_tiles();
    Status allocate_scratch();
    Status occlude(const PoTileChunk& chunk, cudaStream_t stream);
    Status enqueue_chunks(const CarrierArrays& arrays,
                          std::size_t row_count,
                          const ScenePoint& reference_anchor_m,
                          cudaStream_t stream);

    PoseScratch pose_scratch_;  // kinematics outputs of one block's TX rows
    MeshCarrierUse use_ = MeshCarrierUse::alone;
    std::size_t first_column_ = 0;  // the column of tile 0
    std::size_t row_stride_ = 0;    // carriers per row of the carrier arrays
    std::uint32_t scene_mesh_ = 0;
    ShadowOcclusion* occlusion_ = nullptr;  // scene members
    std::int64_t instance_id_ = 0;
    bool shadowing_ = true;
    bool uses_tracer_ = false;
    double shadow_offset_m_ = 0;
    std::size_t chunk_entries_ = 0;
    curf::Vec3 bounding_center_m_{0.0, 0.0, 0.0};  // mesh frame
    double bounding_radius_m_ = 0;
    std::vector<PoTileGeometry> tiles_;      // host copy, for the mechanism checks
    std::vector<TrianglePoCase> templates_;  // host copy until prepare uploads it
    bool diffuse_ = false;
    std::uint64_t diffuse_seed_ = 0;
    std::size_t diffuse_count_ = 0;
    std::vector<DiffuseTile> diffuse_tiles_;        // [tiles], with the diffuse block only
    std::vector<DiffuseSurface> diffuse_surfaces_;  // [materials]
    std::vector<AllocationScale> allocations_;
    std::size_t tracer_row_ = 0;  // index of the tracer row in allocations_
    Tracer tracer_;
    internal::DeviceBuffer device_templates_, device_tiles_, device_poses_;
    internal::DeviceBuffer device_cases_, device_rays_, device_blocked_, device_amplitudes_;
    internal::DeviceBuffer device_diffuse_tiles_, device_diffuse_surfaces_;
    PinnedBuffer host_poses_;
    CudaEvent upload_done_, block_done_;
    SbrPathSlots path_slots_;  // method sbr; no slots for po
  };

}  // namespace curf::complex_scene
