// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The carriers of a scene of moving meshes (scene_sbr): every mesh's PO tiles,
 *        shadowed by the whole scene, then the SBR paths over every mesh.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <curf/contracts/data.hpp>
#include <curf/core/status.hpp>
#include <curf/simulator/runtime/planning.hpp>
#include <curf_internal/device_buffer.hpp>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "carriers/equivalent_points.hpp"
#include "sbr/scene_sbr.hpp"
#include "stage/mesh_carrier_scene.hpp"
#include "stage/models.hpp"
#include "stage/sbr_anchors.hpp"
#include "stage/surface_patches.hpp"
#include "trace/cuda_resources.hpp"
#include "trace/scene_tracer.hpp"

namespace curf::complex_scene {

  /**
   * Each mesh is a MeshCarrierScene scene member: its tiles and diffuse points take the
   * columns after the previous mesh's, and max_paths_per_row path slots follow them all.
   *
   * Every TX row has its own working frame: the scene frame minus the center of the box
   * around the meshes' posed bounding spheres, so values stay near the scene's size. Per
   * block, compute_poses poses every mesh at each row's TX time; compute_paths places the
   * meshes in the tracer's frames (one instance structure per row), evaluates every
   * candidate there and waits for it; write queues the tiles of every mesh, whose shadow
   * rays are traced in their row's frame against every mesh, then the path carriers.
   *
   * prepare builds the tracer (one GAS per mesh), discovers the candidates at the anchors
   * (each mesh posed at the anchor's transmission) and fixes slot k to candidate k for the
   * run. A slot's labels are its candidate's bounce order and the id of the mesh of its
   * last face that is not the surface; an unused slot carries bounce order 0 and the id of the
   * first mesh with tiles, and sits on that mesh's tile 0 centroid with amplitude and velocity 0.
   */
  class SceneCarriers final : public ShadowOcclusion {
   public:
    // The most TX rows one block may have.
    static constexpr std::int32_t kMaximumRows = kMaximumWindows;

    SceneCarriers() = default;
    SceneCarriers(const SceneCarriers&) = delete;
    SceneCarriers& operator=(const SceneCarriers&) = delete;
    // Waits for the last queued block: its kernels use the tracer and the scratch.
    ~SceneCarriers();

    // Host work at configure: every mesh's tiles and the memory plan. No CUDA work.
    Status plan(const std::vector<const MeshModel*>& meshes, const SolverSettings& solver) noexcept;

    // The surface (null for none) and its settings; before plan.
    Status bind_surface(IEnvironmentModel* surface, const SurfacePatchSettings& settings) noexcept {
      surface_.configure(settings);
      return surface_.bind(surface);
    }
    const SurfacePatches& surface() const noexcept { return surface_; }

    // With a surface, before prepare (at discovery with a memory plan): its kind and
    // statistics at the run's carrier (invalid_argument for a run of several carriers),
    // then, with the anchors chosen, its patches and their memory rows in allocations(),
    // the materials' bytes among them.
    Status prepare_surface(const RunContext& run, const CollectionLooks& looks) noexcept;
    Status plan_surface(const CollectionLooks& looks,
                        const std::vector<std::int64_t>& anchors) noexcept;

    // Discovery: the tracer's allocation row from SceneTracer::estimate_build_bytes.
    Status estimate_tracer() noexcept;

    std::span<const AllocationScale> allocations() const noexcept { return allocations_; }

    // maximum_rows sizes the frames and path rows: the planned block size when
    // rows_planned, else an upper bound. With a surface, the rows' surface must fit the free
    // device memory: an unplanned bound is lowered to what fits, and work_limit is returned
    // when a planned block or a single row does not fit; its materials are evaluated here.
    // anchors are the indices of the discovery anchors among looks, and anchor_coverage_rad
    // the coverage they reach, which every row is checked against. work_limit
    // (kCandidateOverflowMessage) for more candidates than
    // slots.
    Status prepare(const SolverSettings& solver,
                   std::int32_t maximum_rows,
                   bool rows_planned,
                   const CollectionLooks& looks,
                   const std::vector<std::int64_t>& anchors,
                   double anchor_coverage_rad) noexcept;

    // Carriers per TX row: every mesh's tiles and diffuse points, then the path slots.
    std::size_t carrier_count() const noexcept { return member_columns_ + slot_count_; }
    std::size_t mesh_count() const noexcept { return members_.size(); }
    const MeshCarrierScene& member(std::size_t mesh) const noexcept { return *members_[mesh]; }
    std::int32_t row_capacity() const noexcept { return maximum_rows_; }
    const SbrDiscoveryReport& discovery_report() const noexcept { return report_; }
    // The candidate face sequences (global triangles) and the mesh of a global triangle.
    Status candidates(std::vector<FaceSequence>& sequences) const {
      return solver_.candidates(sequences);
    }
    std::uint32_t face_mesh(std::int32_t triangle) const noexcept {
      return solver_.face_mesh(triangle);
    }
    // The path slots the candidates take: the union's size, or with a surface the window
    // slots.
    std::size_t slots_used() const noexcept { return solver_.slot_count(); }
    // The surface's diagnostics fields (SurfacePatches::diagnostics_json), empty without a
    // surface.
    std::string surface_diagnostics(const std::vector<std::int64_t>& anchors) const {
      return surface_.present() ? surface_.diagnostics_json(anchors) : std::string();
    }

    // Every mesh's pose at each TX row, and the rows' working frames. invalid_argument when
    // a row's look in some mesh's frame lies farther from every anchor than the anchors'
    // coverage plus 1 mrad (a timeline or platform that differs from the pulses).
    Status compute_poses(const PulseBlock& pulse) noexcept;

    // The SBR paths of the first row_count TX rows; waits for the evaluation.
    Status compute_paths(int row_count) noexcept;

    // A TX row's path count and total path-length range from compute_paths.
    const SbrRowSummary& path_summary(int tx_row) const noexcept { return summaries_[tx_row]; }
    // The origin of a TX row's working frame in the scene (compute_poses).
    ScenePoint row_origin(int tx_row) const noexcept;
    // An upper bound of any path carrier's speed at a TX row (compute_poses), m/s.
    double path_speed_bound_m_s(int tx_row) const noexcept { return path_speed_bounds_[tx_row]; }

    // Queue every carrier row of the block on stream.
    Status write(const CarrierArrays& arrays,
                 std::size_t row_count,
                 const ScenePoint& reference_anchor_m,
                 cudaStream_t stream) noexcept;

    // ShadowOcclusion: the chunk's rays moved into their rows' frames, traced there.
    Status occlude(const PoTileChunk& chunk,
                   std::uint32_t mesh,
                   cudaStream_t stream) noexcept override;

   private:
    // A mesh's bounding sphere in its own frame, and its look center.
    struct MeshSphere {
      Vec3 center_m;
      double radius_m;
      Vec3 look_center_m;
    };

    void plan_allocations(const SolverSettings& solver);
    // maximum_rows_ against the device's free memory for the rows' surface (see prepare).
    Status fit_surface_rows(bool rows_planned) noexcept;
    Status prepare_anchors(const SolverSettings& solver,
                           const CollectionLooks& looks,
                           const std::vector<std::int64_t>& anchors,
                           double anchor_coverage_rad);
    Status prepare_labels(const std::vector<FaceSequence>& candidates);
    Status allocate_rows();
    // The working frame of a row from the meshes' poses there (one per mesh): its origin
    // and the radius around it that holds every mesh.
    void row_frame(const MeshRowPose* poses, ScenePoint& origin_m, double& radius_m);
    Status check_anchor_span(int tx_row) const;

    std::vector<const MeshModel*> meshes_;
    std::vector<std::unique_ptr<MeshCarrierScene>> members_;
    std::vector<MeshSphere> spheres_;
    std::vector<ScenePoint> frame_centers_;  // row_frame's posed sphere centers, per mesh
    std::vector<MeshRowPose> row_poses_;     // compute_poses: one row's pose of each mesh
    std::size_t unused_mesh_ = 0;  // the first mesh with tiles: unused slots sit on its tile 0
    std::size_t member_columns_ = 0;
    std::size_t slot_count_ = 0;
    std::int32_t maximum_rows_ = 0;
    int max_bounces_ = 2;
    SbrEvaluationControls evaluation_{};
    std::vector<AllocationScale> allocations_;
    std::size_t tracer_row_ = 0;        // index of the tracer row in allocations_
    std::size_t surface_row_ = 0;       // index of the surface's device row in allocations_
    std::size_t surface_host_row_ = 0;  // index of the surface's host row in allocations_

    SceneTracer tracer_;
    SceneSbrSolver solver_;
    SurfacePatches surface_;
    CollectionLooks looks_;
    std::unordered_map<std::int64_t, std::int64_t> look_of_transmission_;
    std::vector<SurfaceRequest> surface_requests_;  // [row]
    SbrDiscoveryReport report_;
    // Per anchor and mesh, the unit look direction from the mesh's look center; a row may
    // lie anchor_tolerance_rad_ from its nearest anchor in every mesh's frame.
    std::vector<std::vector<Vec3>> anchor_directions_;
    double anchor_tolerance_rad_ = 0.0;

    // Per block, on the host: the meshes' poses at each row (pinned for the uploads), the
    // rows' radars, frames and placements, and the path summaries.
    PinnedBuffer host_rows_, host_poses_, host_extents_;
    std::vector<InstancePose> instance_poses_;  // [row][mesh]
    std::vector<double> path_speed_bounds_;     // [row]
    std::vector<SbrRowSummary> summaries_;      // [row]
    CudaStream stream_;                         // uploads, frames and evaluation
    CudaEvent rows_ready_, block_done_;
    internal::DeviceBuffer device_rows_, device_poses_, device_extents_;
    internal::DeviceBuffer device_paths_, device_velocities_, device_slot_orders_, device_slot_ids_;
    internal::DeviceBuffer device_ray_frames_;    // one chunk of shadow-ray frames
    internal::DeviceBuffer device_surface_rows_;  // [row][surface slot]
    PinnedBuffer host_surface_rows_;
  };

}  // namespace curf::complex_scene
