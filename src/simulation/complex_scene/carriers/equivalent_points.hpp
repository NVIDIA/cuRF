// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Equivalent-point carriers: one point row per scattering path and TX.
 *
 * A path through hit points x_1 ... x_N becomes a point at half the total path
 * length along the exit direction; a PO tile becomes its posed centroid. The
 * writers store CarrierBatch rows with the point-target arithmetic.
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

#include "po/diffuse_math.hpp"
#include "po/triangle_po_math.hpp"
#include "sbr/sbr.hpp"
#include "trace/tracer.hpp"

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

  /**
   * Equivalent point of a single-bounce path: the hit point itself, bit for
   * bit. The general formula below would give the same point, since then
   * L / 2 = |x_1 - p|, but with added rounding.
   */
  COMPLEX_SCENE_HD inline ScenePoint single_bounce_equivalent_point(
      const ScenePoint& hit_m) noexcept {
    return hit_m;
  }

  /**
   * Equivalent point of a multi-bounce monostatic path:
   * e = p + (L / 2) * (x_N - p) / |x_N - p|, with p the platform, L the total
   * path length (m) and x_N the exit point. Returns false, leaving
   * equivalent_m unchanged, when L is not positive and finite, when x_N
   * coincides with p, or when e is not finite; no NaN reaches a carrier.
   */
  COMPLEX_SCENE_HD inline bool multi_bounce_equivalent_point(const ScenePoint& platform_m,
                                                             double path_length_m,
                                                             const ScenePoint& exit_m,
                                                             ScenePoint& equivalent_m) noexcept {
    if (!finite_value(path_length_m) || path_length_m <= 0) return false;

    const double exit_x_m = exit_m.x_m - platform_m.x_m;
    const double exit_y_m = exit_m.y_m - platform_m.y_m;
    const double exit_z_m = exit_m.z_m - platform_m.z_m;
    const double exit_range_m =
        ::sqrt(exit_x_m * exit_x_m + exit_y_m * exit_y_m + exit_z_m * exit_z_m);
    if (!finite_value(exit_range_m) || exit_range_m <= 0) return false;

    const double scale = 0.5 * path_length_m / exit_range_m;
    const ScenePoint result{platform_m.x_m + scale * exit_x_m,
                            platform_m.y_m + scale * exit_y_m,
                            platform_m.z_m + scale * exit_z_m};
    if (!finite_value(result.x_m) || !finite_value(result.y_m) || !finite_value(result.z_m))
      return false;
    equivalent_m = result;
    return true;
  }

  // Rows per row-writer launch, chosen so the kernel arguments stay well
  // under CUDA's 32764-byte limit.
  inline constexpr std::size_t kEquivalentPointBatchSize = 64;

  /**
   * One equivalent point at one source TX time: the scene position (m) and
   * velocity (m/s), the scalar amplitude as coefficient * sqrt(rcs_sqm), the
   * instance label and the bounce count. No owning pointers.
   */
  struct EquivalentPointRow {
    double position_m[3];
    double velocity_m_s[3];
    double rcs_sqm;
    double coefficient_re, coefficient_im;
    std::int64_t instance_id;
    std::uint8_t bounce_order;
  };

  // A batch of rows for one source TX row; first is the carrier index of row 0.
  struct EquivalentPointBatch {
    EquivalentPointRow rows[kEquivalentPointBatchSize];
    std::size_t first = 0;
    std::size_t size = 0;
  };

  /**
   * Queue one batch on `stream` into the per_tx carrier arrays of
   * `carrier_count` carriers. entry_pos = f64(position - reference_anchor_m),
   * velocity = f32, amplitude = c64; TX row zero also writes the labels.
   * The anchor tensor is not written here. Returns the launch status.
   */
  Status write_equivalent_point_rows(const CarrierArrays& arrays,
                                     const EquivalentPointBatch& batch,
                                     const ScenePoint& reference_anchor_m,
                                     std::int32_t tx_row,
                                     std::size_t carrier_count,
                                     cudaStream_t stream) noexcept;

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

  // One PO tile in the mesh frame: its centroid (m) and its unit normal from the
  // winding (zero for a degenerate tile).
  struct PoTileGeometry {
    curf::Vec3 centroid_m;
    curf::Vec3 normal;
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
   * One chunk of PO [TX row, tile] entries, all device memory. Entry e is
   * row * tile_count + tile; the chunk covers entries first_entry ...
   * first_entry + entry_count - 1, and its scratch arrays (cases, shadow_rays,
   * blocked, amplitudes) are indexed from 0 within the chunk. Tile carriers are the
   * tile_count columns from first_column of the [T, carrier_count] carrier arrays (0 for
   * a mesh alone; a scene's meshes follow each other). shadow_rays and blocked are both
   * null when shadowing is off.
   */
  struct PoTileChunk {
    const TrianglePoCase* templates;  // [tile_count]; mesh frame, reference = centroid
    const PoTileGeometry* tiles;      // [tile_count]
    const MeshRowPose* poses;         // [T]
    std::size_t tile_count;
    std::size_t first_column;   // the column of tile 0
    std::size_t carrier_count;  // row stride of the carrier arrays, >= tile_count
    std::size_t first_entry;
    std::size_t entry_count;
    double shadow_offset_m;  // lift of the shadow-ray origin along the tile normal
    TrianglePoCase* cases;
    Ray* shadow_rays;
    std::uint8_t* blocked;
    c128* amplitudes;
  };

  /**
   * Queue on stream, per entry, the PO case of its tile seen from its row's radar
   * (radar_local_m, carrier_hz) and, with shadowing, the shadow ray from the lifted
   * tile centroid to that radar, as in the host reference reference::mesh_po_amplitudes_host. A
   * tile whose shadow ray has no length gets degenerate vertices, so its amplitude is 0. Returns
   * the launch status.
   */
  Status launch_po_tile_requests(const PoTileChunk& chunk, cudaStream_t stream) noexcept;

  /**
   * Queue on stream the carrier rows of the chunk: entry_pos = f64(R * centroid + c(t)
   * - reference_anchor_m), velocity = f32(mesh_point_velocity), amplitude = c64 of the tile
   * amplitude, or 0 when blocked. Row zero also writes the labels: instance_id,
   * class 0 and bounce order 1. Returns the launch status.
   */
  Status write_po_tile_rows(const CarrierArrays& arrays,
                            const PoTileChunk& chunk,
                            const ScenePoint& reference_anchor_m,
                            std::int64_t instance_id,
                            cudaStream_t stream) noexcept;

  // The diffuse points of the mesh: tile t's points are carrier columns
  // chunk.first_column + chunk.tile_count + tiles[t].first + j, j < tiles[t].count.
  struct DiffuseRows {
    const DiffuseTile* tiles;        // [tile_count]
    const DiffuseSurface* surfaces;  // [material count]
    std::uint64_t seed;
  };

  /**
   * Queue on stream the diffuse carriers of the chunk's entries, after its PO cases and
   * shadow flags. Per entry (row, tile), sigma0 is the material's diffuse_sigma0 at the
   * tile centroid's incidence on the row's radar, with |Gamma|^2 of reflection_factor; it is
   * 0 when the tile faces away or is blocked. Point j of the tile is diffuse_point of the
   * tile's own vertices with the seeded draws (seed, tile, j), and its amplitude is
   * sqrt(sigma0 * weight_m2) exp(j 2 pi u_phase). Positions and velocities follow the tile
   * writer; row zero also writes the labels: instance_id, class 1 (diffuse) and bounce
   * order 1. Returns the launch status.
   */
  Status write_diffuse_rows(const CarrierArrays& arrays,
                            const PoTileChunk& chunk,
                            const DiffuseRows& diffuse,
                            const ScenePoint& reference_anchor_m,
                            std::int64_t instance_id,
                            cudaStream_t stream) noexcept;

  /**
   * SBR path carriers of TX rows first_row ... first_row + row_count - 1, all device
   * memory. Path slot k of a row is carrier column first_column + k of the
   * [T, carrier_count] carrier arrays.
   */
  struct SbrPathRows {
    const SbrPathCarrier* paths;        // [row_count, slot_count]
    const std::uint8_t* bounce_orders;  // [slot_count]; the label of each slot
    const MeshRowPose* poses;           // [T]
    std::size_t first_row;
    std::size_t row_count;
    std::size_t slot_count;
    std::size_t first_column;
    std::size_t carrier_count;
  };

  /**
   * Queue on stream the path carrier rows: entry_pos = f64(R * equivalent + c(t) -
   * reference_anchor_m), velocity = f32(mesh_point_velocity), amplitude = c64 of the path
   * amplitude. TX row zero also writes the slot labels: instance_id, class 0 and the
   * slot's bounce order. Returns the launch status.
   */
  Status write_sbr_path_rows(const CarrierArrays& arrays,
                             const SbrPathRows& rows,
                             const ScenePoint& reference_anchor_m,
                             std::int64_t instance_id,
                             cudaStream_t stream) noexcept;

  /**
   * Queue on stream, per entry of a scene member's PO chunk, its shadow ray moved from
   * the mesh frame into its row's working frame (origin rotation * o + origin_m, direction
   * rotation * d, the same length) and the row as the ray's frame. poses holds
   * [T, mesh_count] scene poses; the chunk's mesh is `mesh`. Returns the launch status.
   */
  Status pose_shadow_rays(const PoTileChunk& chunk,
                          const ScenePose* poses,
                          std::uint32_t mesh,
                          std::uint32_t mesh_count,
                          std::uint32_t* frames,
                          cudaStream_t stream) noexcept;

  /**
   * The SBR path carriers of a scene's TX rows 0 .. row_count - 1, all device memory.
   * Candidate k of a row is paths[row * candidate_count + k] with its velocity, in the
   * row's working frame; slot k is carrier column first_column + k, and slots from
   * candidate_count on are unused.
   */
  struct ScenePathRows {
    const SbrPathCarrier* paths;        // [row_count, candidate_count]
    const curf::Vec3* velocities;       // [row_count, candidate_count]
    const SceneRowExtent* extents;      // [row_count]
    const std::uint8_t* bounce_orders;  // [slot_count]; the label of each slot
    const std::int64_t* instance_ids;   // [slot_count]; the label of each slot
    std::size_t row_count;
    std::size_t candidate_count;
    std::size_t slot_count;
    std::size_t first_column;
    std::size_t carrier_count;
  };

  /**
   * Queue on stream the scene path carrier rows: entry_pos = f64(origin + equivalent -
   * reference_anchor_m), velocity = f32(path velocity), amplitude = c64; an unused slot
   * sits at its row's unused point with amplitude and velocity 0. TX row zero also writes
   * the slot labels: the slot's instance_id, class 0 and bounce order. Returns the launch
   * status.
   */
  Status write_scene_path_rows(const CarrierArrays& arrays,
                               const ScenePathRows& rows,
                               const ScenePoint& reference_anchor_m,
                               cudaStream_t stream) noexcept;
}  // namespace curf::complex_scene
