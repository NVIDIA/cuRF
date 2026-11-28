// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief OptiX tracer over a scene of rigid instances: one triangle GAS per mesh and, per
 *        frame, one instance structure that places every mesh with its own pose.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <memory>
#include <span>
#include <vector>

#include "mesh/geometry.hpp"
#include "mesh/mesh.hpp"
#include "trace/ray_queries.hpp"

namespace curf::complex_scene {

  // A mesh placed in a frame: x_frame = rotation * x_mesh + origin_m.
  struct InstancePose {
    double rotation[3][3];
    double origin_m[3];
  };

  /**
   * A deforming surface (a surface patch, such as the sea's) in one frame: a regular grid of nx *
   * ny cells of two triangles (trace/surface_grid.hpp), its (nx + 1)(ny + 1) vertices as double x,
   * y, z in the grid's own frame (device; keep them near the grid's center so float traversal stays
   * fine), placed in the frame at origin_m by a translation. Its triangle t is the global triangle
   * face_base + t in hits.
   */
  struct SurfaceGrid {
    const double* vertices_m;
    std::uint32_t nx;
    std::uint32_t ny;
    double origin_m[3];
    std::uint32_t face_base;
  };

  // A surface grid placed in frame `frame`.
  struct FrameSurface {
    std::uint32_t frame;
    SurfaceGrid grid;
  };

  /**
   * Traces against scenes of rigid instances and deforming surface grids on the CUDA
   * device current at build.
   *
   * build makes one GAS per mesh in its own frame (float vertices relative to the mesh's
   * bounding-box center, as Tracer) and reserves frame_capacity frames. A frame is one
   * placement of every mesh plus up to surfaces_per_frame surface grids: set_frames builds
   * a GAS per surface grid (refit when its slot keeps its shape) and an instance structure
   * (IAS) per frame, refit in place while the frame keeps its instances. Frames are the
   * caller's working
   * coordinates, typically the scene frame minus an origin near the meshes, so that float
   * traversal error scales with the scene's size, not its distance from the scene origin.
   *
   * Triangle ids are global: triangle t of mesh m is face_offset(m) + t, meshes in the order
   * given to build. Rays and hits are in frame coordinates.
   *
   * Accuracy contract: as Tracer's, with the instance transform rounded to float for the
   * traversal. Each candidate is refined in double in its mesh's frame, the ray moved there
   * with the frame's double pose (a surface grid: its double vertices, the ray moved by the
   * grid's origin), and counts only when its distance lies in (0, max_distance_m].
   *
   * Device calls queue on the caller's stream and first wait for the last set_frames.
   * Callers order a set_frames after the queries that read the frames it replaces, and
   * finish every query before destroying the tracer. Not thread-safe.
   */
  class SceneTracer final : public RayQueries {
   public:
    SceneTracer();
    ~SceneTracer() override;
    SceneTracer(const SceneTracer&) = delete;
    SceneTracer& operator=(const SceneTracer&) = delete;

    // Builds the GAS of every mesh and reserves frame_capacity (>= 1) frames of up to
    // surfaces_per_frame surface grids. The meshes need not outlive the tracer. A mesh
    // without triangles has no instance. Synchronous.
    Status build(const std::vector<const TriangleMesh*>& meshes,
                 std::uint32_t frame_capacity,
                 std::uint32_t surfaces_per_frame);

    // Upper bound of the device memory build() and set_frames() allocate without surface
    // grids: every mesh's Tracer::estimate_build_bytes without its pipeline allowance, the
    // frames' instance structures, instances and poses, and one 32 MiB pipeline allowance.
    // Each surface grid adds about kSurfaceBytesPerTriangle per triangle.
    static Status estimate_build_bytes(const std::vector<const TriangleMesh*>& meshes,
                                       std::uint32_t frame_capacity,
                                       std::size_t& bytes);

    // Places the meshes in frames 0 .. frame_count - 1 (<= frame_capacity): poses holds
    // frame_count rows of mesh_count() poses each (host memory, read before return), and
    // surfaces the frames' surface grids, in frame order, at most surfaces_per_frame each
    // (their vertices must stay valid until the queries that use the frames finish). The
    // structures build on stream on the first use and refit after that; the host waits
    // only for the previous call's uploads.
    Status set_frames(const InstancePose* poses,
                      std::uint32_t frame_count,
                      std::span<const FrameSurface> surfaces,
                      cudaStream_t stream);

    // RayQueries; frames (null: frame 0) must name frames the last set_frames placed.
    Status trace_in_frames(const Ray* rays,
                           const std::uint32_t* frames,
                           std::size_t ray_count,
                           Hit* hits,
                           cudaStream_t stream) override;
    Status occluded_in_frames(const Ray* rays,
                              const std::uint32_t* frames,
                              std::size_t ray_count,
                              std::uint8_t* blocked,
                              cudaStream_t stream) override;
    Status occluded_sets_in_frames(const Ray* rays,
                                   const std::uint32_t* frames,
                                   std::size_t cell_count,
                                   unsigned rays_per_set,
                                   unsigned sets_per_cell,
                                   std::uint8_t* blocked,
                                   cudaStream_t stream) override;

    // Host conveniences in frame 0; synchronous.
    Status trace(const std::vector<Ray>& rays, std::vector<Hit>& hits);
    Status occluded(const std::vector<Ray>& rays, std::vector<std::uint8_t>& blocked);

    // The device geometry: double vertices in each mesh's own frame (meshes in order) and
    // three global vertex indices per global triangle.
    const double* vertices_m() const;
    const std::uint32_t* indices() const;

    std::size_t mesh_count() const;
    std::size_t triangle_count() const;
    std::size_t face_offset(std::size_t mesh) const;
    std::uint32_t frame_capacity() const;

    // A planning allowance per surface grid triangle: float vertices and index triple, and
    // the GAS output and scratch.
    static constexpr std::size_t kSurfaceBytesPerTriangle = 256;

   private:
    struct State;
    std::unique_ptr<State> state_;
  };

}  // namespace curf::complex_scene
