// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Mesh poses and the scatterer-table carrier writer: the part of the carrier writers
 *        that needs no ray tracing, so builds without the OptiX headers have it too.
 *
 * equivalent_points.hpp (PO tiles, SBR paths, diffuse points) includes this header; the
 * writers share their per-carrier arithmetic through carriers/carrier_writes.cuh, so a table
 * center and a PO tile at the same point give bit-identical carriers.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/contracts/data.hpp>
#include <curf/coordinates/math.hpp>
#include <curf/core/status.hpp>
#include <curf/core/types.hpp>

#if defined(__CUDACC__)
#define COMPLEX_SCENE_HD __host__ __device__
#else
#define COMPLEX_SCENE_HD
#endif

namespace curf::complex_scene {
  // Scene-frame position in meters.
  struct ScenePoint {
    double x_m, y_m, z_m;
  };

  // True for a finite value; false for NaN and infinities, on host and device.
  COMPLEX_SCENE_HD inline bool finite_value(double value) noexcept {
    return ::fabs(value) <= DBL_MAX;
  }

  // The rigid pose of the mesh at one TX row
  // (docs/explanation/simulation/physics/ship-motion-and-ship-sea.md): a mesh point x is at
  // rotation * x + origin_m in the scene and moves at velocity_m_s + angular_velocity x (scene
  // point - body_origin_m). origin_m is the mesh origin in the scene (m), rotation the
  // mesh-to-scene rotation, body_origin_m the body origin (the rotation center) in the scene (m),
  // velocity_m_s its velocity and angular_velocity the scene-frame rate (rad/s). radar_local_m is
  // the radar in the mesh frame (m), up_local the scene vertical in the mesh frame (unit; read on
  // the host by SBR), carrier_hz the row's carrier frequency (Hz).
  struct MeshRowPose {
    double origin_m[3];
    double rotation[3][3];
    double body_origin_m[3];
    double velocity_m_s[3];
    double angular_velocity[3];
    curf::Vec3 radar_local_m;
    curf::Vec3 up_local;
    double carrier_hz;
  };

  /**
   * Scene position rotation * local_m + origin_m of a mesh-frame point, in binary64. Each
   * component sums its row x, y, z in that order and then adds the origin. The stage
   * checks and the carrier writer both call this, so they see the same bits.
   */
  COMPLEX_SCENE_HD inline ScenePoint mesh_point_in_scene(const MeshRowPose& pose,
                                                         const curf::Vec3& local_m) noexcept {
    double scene_m[3];
    for (int j = 0; j < 3; ++j) {
      double coordinate_m = pose.rotation[j][0] * local_m.x + pose.rotation[j][1] * local_m.y +
                            pose.rotation[j][2] * local_m.z;
      coordinate_m += pose.origin_m[j];
      scene_m[j] = coordinate_m;
    }
    return {scene_m[0], scene_m[1], scene_m[2]};
  }

  // Scene velocity (m/s) of the rigid body at a scene point: v + w x (point - body origin).
  // Without rotation it is exactly the body velocity.
  COMPLEX_SCENE_HD inline curf::Vec3 mesh_point_velocity(const MeshRowPose& pose,
                                                         const ScenePoint& point_m) noexcept {
    const double lever_m[3] = {point_m.x_m - pose.body_origin_m[0],
                               point_m.y_m - pose.body_origin_m[1],
                               point_m.z_m - pose.body_origin_m[2]};
    const double* w = pose.angular_velocity;
    if (w[0] == 0.0 && w[1] == 0.0 && w[2] == 0.0)
      return {pose.velocity_m_s[0], pose.velocity_m_s[1], pose.velocity_m_s[2]};
    return {pose.velocity_m_s[0] + (w[1] * lever_m[2] - w[2] * lever_m[1]),
            pose.velocity_m_s[1] + (w[2] * lever_m[0] - w[0] * lever_m[2]),
            pose.velocity_m_s[2] + (w[0] * lever_m[1] - w[1] * lever_m[0])};
  }

  /**
   * The carriers of one scatterer-table bin at TX rows 0 .. row_count - 1, all device memory.
   * Center k of the bin is carrier column first_column + k of every row; columns from
   * center_count to slot_count - 1 are unused and sit at unused_m (mesh frame) with amplitude
   * and velocity of the body there. A center's amplitude at a row is
   * weights[3 row] S_hh + weights[3 row + 1] S_hv + weights[3 row + 2] S_vv: the co-polarized
   * element of S re-expressed in the row's radar basis.
   */
  struct TableRows {
    const float* positions_m;           // [center_count, 3]; mesh frame
    const float* scattering;            // [center_count, 3, 2]: S_hh, S_hv, S_vv as (re, im)
    const std::uint8_t* bounce_orders;  // [center_count]
    const double* weights;              // [row_count, 3]
    const MeshRowPose* poses;           // [row_count]
    std::size_t row_count;
    std::size_t center_count;
    std::size_t slot_count;
    std::size_t first_column;
    std::size_t carrier_count;
    curf::Vec3 unused_m;
  };

  /**
   * Queue on stream the table carrier rows: entry_pos = f64(R * center + c(t) -
   * reference_anchor_m), velocity = f32(mesh_point_velocity), amplitude = c64 of the weighted
   * S. TX row zero also writes the labels: instance_id, class 0 and each center's bounce order
   * (0 for an unused slot). Returns the launch status.
   */
  Status write_table_rows(const CarrierArrays& arrays,
                          const TableRows& rows,
                          const ScenePoint& reference_anchor_m,
                          std::int64_t instance_id,
                          cudaStream_t stream) noexcept;
}  // namespace curf::complex_scene
