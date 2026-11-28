// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SBR over a scene of rigidly moving meshes on the GPU: face sequences of global
 *        (mesh, face) pairs discovered at anchors over the scene's instance structure,
 *        then every candidate evaluated exactly at every row with every mesh posed there.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <functional>
#include <memory>
#include <vector>

#include "mesh/materials.hpp"
#include "mesh/mesh.hpp"
#include "sbr/sbr.hpp"
#include "surface/sea_film.hpp"
#include "trace/scene_tracer.hpp"

namespace curf::complex_scene {

  // Two meshes share a discovery grid, and a surface patch, when their bounding spheres,
  // grown by this fraction of their radii, overlap.
  inline constexpr double kClusterMarginFraction = 0.1;

  // Clusters of spheres that overlap, directly or through others: the cluster index of each
  // sphere (count for a negative radius, which joins none), numbered in order of each
  // cluster's first sphere.
  std::vector<std::size_t> sphere_clusters(const std::vector<Vec3>& centers_m,
                                           const std::vector<double>& radii_m);

  // One mesh of an SBR scene: its triangles in its own frame and one material per id.
  struct SceneMesh {
    const TriangleMesh* mesh;
    const std::vector<Material>* materials;
  };

  // The surface of a scene: its faces' default material (sea water and roughness), the
  // lattice box of its global face ids (SurfaceLattice; nx = 0 for no surface), the
  // shadow_ray_offset_m of its largest patch, whose float GAS spans the patch's half-extent
  // (0 for no surface), with per-cell materials their device table and per-lattice-cell
  // index (both null without: every face has the default material), and the wake's film on
  // its faces (device tables; elasticity_count 0 when the surface has none of the wake's
  // fields).
  struct SceneSurface {
    PoSurface surface;
    SurfaceLattice lattice;
    double patch_offset_m;
    const PoSurface* materials = nullptr;
    const std::uint32_t* cell_materials = nullptr;
    SeaFilmView film{};
  };

  // One surface patch at a discovery anchor: its grid in the anchor's frame (SurfaceGrid; the
  // solver sets face_base), a host copy of its vertices (grid frame) and the lattice point of
  // its vertex (0, 0).
  struct AnchorSurfacePatch {
    SurfaceGrid grid;
    std::vector<Vec3> vertices_m;
    std::int32_t i0;
    std::int32_t j0;
  };

  // One discovery anchor of a scene, in the anchor's working frame: the monostatic radar,
  // its carrier and the scene vertical, and every mesh's placement.
  struct SceneAnchor {
    SbrGeometry geometry;
    std::vector<InstancePose> poses;  // one per mesh, in mesh order
  };

  // The surface patches of anchor `anchor` in its frame (none without a surface); their
  // grids' vertices stay valid until the next call.
  using AnchorSurfaceSource =
      std::function<Status(std::size_t anchor, std::vector<AnchorSurfacePatch>& patches)>;

  /**
   * SBR of a scene on the current CUDA device. A candidate is a sequence of global triangle
   * ids (SceneTracer::face_offset): a path may cross between meshes, and a sequence and its
   * reverse are two candidates. The candidate set is sorted by bounce order, then face
   * sequence, and candidate k keeps index k until the next discover.
   *
   * Discovery, at each anchor, places the tracer's frame 0 there and groups the meshes
   * into clusters whose posed bounding spheres, grown by 10%, overlap. Each cluster gets
   * sbr's launches with its own grid (over the cluster's projection, with the full
   * launch_nodes budget) and facet seeds toward each of its triangles, and the receiver's
   * launches; every ray is traced through the whole scene. With a surface, facet seeds also
   * aim at every surface face of the anchor's patches, sequences of surface faces only are
   * dropped (the surface's clutter owns them), and a surface face's id is its global lattice
   * id (SurfaceLattice), so the anchors' sets merge into one.
   * Evaluation is sbr's (exit phase cells, Gordon integral, vector Fresnel transport) with
   * every face posed at its row: the path is exact for the row's geometry, and its legs are
   * traced in the row's frame of the tracer, so every mesh can block it. Each path also
   * gets the velocity v = (dL/dt / 2) unit(exit - radar), with dL/dt = sum over the
   * hits of v_k . (u_in,k - u_out,k) (sbr/evaluate.hpp). The geometry tolerances scale
   * with the largest mesh's bounding-box diagonal, and the leg offset is the largest mesh's
   * shadow_ray_offset_m (or the surface's largest patch's), so a one-mesh scene uses sbr's
   * values.
   *
   * The meshes, materials and tracer (built from the same meshes, in order) must outlive
   * the solver. Not thread-safe.
   */
  class SceneSbrSolver {
   public:
    SceneSbrSolver();
    ~SceneSbrSolver();
    SceneSbrSolver(const SceneSbrSolver&) = delete;
    SceneSbrSolver& operator=(const SceneSbrSolver&) = delete;

    // invalid_argument for a malformed mesh or material table, a tracer built from other
    // meshes, or surface face ids beyond int32. diffuse as SbrSolver::start. Synchronous.
    Status start(const std::vector<SceneMesh>& meshes,
                 bool diffuse,
                 const SceneSurface& surface,
                 SceneTracer& tracer);

    // Replaces the candidate set with the union of what each anchor's launches find.
    // Errors as SbrSolver::discover. Uses the tracer's frame 0. Synchronous.
    // Without windows, candidate k is slot k for every row, and work_limit as soon as the
    // union exceeds max_candidates (0 = unbounded). With windows, a row evaluates only
    // its window's candidates: window w holds the rows from anchor w up to anchor w + 1 (the
    // last anchor's window holds the rest), and a candidate found at anchors first .. last
    // is in windows max(first - 1, 0) .. last, so each window holds the union of its two
    // anchors' sets (and any candidate found on both sides of it). Candidates take slots by
    // label class (bounce order, exit mesh) so that a slot keeps its labels for the run;
    // work_limit when the slots exceed max_candidates.
    Status discover(const std::vector<SceneAnchor>& anchors,
                    const AnchorSurfaceSource& surface,
                    const SbrDiscoveryControls& controls,
                    SbrDiscoveryReport& report,
                    std::size_t max_candidates,
                    bool windowed);

    // Device bytes the solver holds beyond the tracer, for planning: the surfaces, face
    // meshes and candidates, and discovery's posed mesh and trace pass.
    static std::size_t device_bytes(std::size_t vertex_count,
                                    std::size_t triangle_count,
                                    std::size_t max_candidates) noexcept;

    // Device bytes discovery holds for posed geometry (meshes or an anchor's surface patches)
    // of vertex_count vertices and triangle_count triangles: the posed scene's vertices and
    // index triples, and the facet seeds' triples.
    static std::size_t discovery_geometry_bytes(std::size_t vertex_count,
                                                std::size_t triangle_count) noexcept;
    // Host bytes discovery holds for an anchor's surface patches of that size: their vertex
    // copies, the posed scene's share, and the surface's extent and seeds.
    static std::size_t surface_discovery_host_bytes(std::size_t vertex_count,
                                                    std::size_t triangle_count) noexcept;

    // Device bytes evaluate holds for up to row_capacity rows of candidate_capacity
    // candidates of order <= max_bounces, with the leg rays' frames, for planning.
    static std::size_t evaluation_bytes(std::size_t row_capacity,
                                        std::size_t candidate_capacity,
                                        int max_bounces,
                                        const SbrEvaluationControls& controls) noexcept;

    // The lift of each hit off its face for the leg rays: the largest shadow_ray_offset_m of
    // the meshes and the surface's largest patch (after start).
    double leg_offset_m() const noexcept;

    // The union's size, and its host copy in index order.
    std::size_t candidate_count() const noexcept;
    Status candidates(std::vector<FaceSequence>& sequences) const;
    // The path slots a row needs: the union's size, or with windows the slots assigned.
    std::size_t slot_count() const noexcept;
    // One candidate per slot (its first occupant with windows), whose labels the slot keeps.
    Status slot_representatives(std::vector<FaceSequence>& sequences) const;
    // With windows, the window the next evaluate uses (synchronous when it changes); without,
    // nothing.
    Status use_window(std::size_t window);
    // The mesh of global triangle `triangle`, or kSurfaceMesh for a surface face.
    static constexpr std::uint32_t kSurfaceMesh = 0xFFFFFFFFu;
    std::uint32_t face_mesh(std::int32_t triangle) const noexcept;

    /**
     * Every candidate (of the current window, with windows) at rows[0 .. row_count) (device
     * memory, each row in its own working frame), queued on stream, waiting for the work
     * before returning. poses holds the rows' poses, row_count rows of mesh_count each,
     * extents the rows' extents and surface_patches each row's surface_patches_per_row
     * patches (device); the tracer's frames frame_offset .. frame_offset + row_count - 1 must
     * place the meshes and the surface as these do (SceneTracer::set_frames). slots and velocities
     * receive row r's slot s at r * slot_stride + s (device; with windows, every slot no
     * candidate of the window takes is written unused); summaries[row] (host) the row's
     * path count and length range. Errors as SbrSolver::evaluate.
     */
    Status evaluate(const SbrRow* rows,
                    const ScenePose* poses,
                    const SceneRowExtent* extents,
                    const SurfacePatchRow* surface_patches,
                    std::uint32_t surface_patches_per_row,
                    int row_count,
                    const SbrEvaluationControls& controls,
                    SbrPathCarrier* slots,
                    curf::Vec3* velocities,
                    std::size_t slot_stride,
                    SbrRowSummary* summaries,
                    std::uint32_t frame_offset,
                    cudaStream_t stream);

   private:
    struct State;
    std::unique_ptr<State> state_;
  };

}  // namespace curf::complex_scene
