// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Launch parameters shared by the host tracers and the OptiX device programs.
 *
 * Plain C layouts, since the programs compile without the SDK headers. RayRecord and
 * HitRecord mirror Ray and Hit, and InstancePoseRecord mirrors InstancePose, byte for
 * byte (checked in tracer.cpp and scene_tracer.cpp).
 */
#pragma once

#include <optix_types.h>

namespace curf::complex_scene::trace_detail {

  struct RayRecord {
    double origin_m[3];
    double direction[3];
    double max_distance_m;
  };

  struct HitRecord {
    double distance_m;
    long long triangle;
    float barycentric_u;
    float barycentric_v;
  };

  struct LaunchParams {
    OptixTraversableHandle gas;
    // The GAS holds float vertices relative to this point; ray origins are shifted by
    // it, in double, before the float conversion.
    double frame_center_m[3];
    const double* vertices_m;     // absolute x, y, z per vertex in double, for the refinement
    const unsigned int* indices;  // three vertex indices per triangle
    const RayRecord* rays;
    HitRecord* hits;         // nearest-hit launches
    unsigned char* blocked;  // occlusion launches
    unsigned int ray_count;  // launch width: rays, or cells when sets_per_cell > 0
    // Occlusion by cells (RayQueries::occluded_sets_in_frames): each launch index traces
    // the sets_per_cell * rays_per_set rays of one cell; 0 traces one ray per index.
    unsigned int rays_per_set;
    unsigned int sets_per_cell;
  };

  // A mesh placed in a frame: x_frame = rotation * x_mesh + origin_m.
  struct InstancePoseRecord {
    double rotation[3][3];
    double origin_m[3];
  };

  // A deforming surface grid placed in one frame (trace/surface_grid.hpp): nx * ny cells of
  // two triangles, its (nx + 1)(ny + 1) double vertices in the grid's own frame, placed at
  // origin_m in the frame (translation only). Its triangle t is the global face_base + t.
  struct SurfaceRecord {
    const double* vertices_m;
    unsigned int nx;
    unsigned int ny;
    double origin_m[3];
    unsigned int face_base;
  };

  // The scene programs (trace/scene.optix.cu): one instance structure per frame over the
  // GAS of every mesh and the frame's surfaces. Rays and poses are in the frame's
  // coordinates; the double vertices are in each mesh's own frame. An instance id below
  // mesh_count is a mesh; the others are surface slots, mesh_count + slot.
  struct SceneLaunchParams {
    const OptixTraversableHandle* frames;  // the instance structure of each frame
    const InstancePoseRecord* poses;       // [frame][mesh]
    unsigned int mesh_count;
    const double* vertices_m;          // mesh frame, every mesh's vertices in mesh order
    const unsigned int* indices;       // three global vertex indices per global triangle
    const unsigned int* face_offsets;  // a mesh's first global triangle
    const SurfaceRecord* surfaces;     // [slot]
    const RayRecord* rays;
    const unsigned int* ray_frames;  // the frame of each ray; null: frame 0
    HitRecord* hits;                 // nearest-hit launches
    unsigned char* blocked;          // occlusion launches
    unsigned int ray_count;          // launch width: rays, or cells when sets_per_cell > 0
    // Occlusion by cells, as in LaunchParams.
    unsigned int rays_per_set;
    unsigned int sets_per_cell;
  };

  // Triangle payload left by the miss program.
  inline constexpr unsigned int kNoTriangle = 0xFFFFFFFFu;

}  // namespace curf::complex_scene::trace_detail
