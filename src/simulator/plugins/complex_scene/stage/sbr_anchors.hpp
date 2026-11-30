// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The SBR discovery anchors of a collection, from the bound timeline and platform:
 *        for one mesh (sbr) or for a scene of meshes (scene_sbr).
 */
#pragma once

#include <array>
#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/simulation/interfaces.hpp>
#include <vector>

#include "sbr/sbr.hpp"
#include "stage/models.hpp"

namespace curf::complex_scene {

  // The center of the mesh's bounding box (mesh frame): the origin of the look
  // directions that anchors are placed by and that the per-row span check measures.
  Vec3 mesh_look_center(const TriangleMesh& mesh) noexcept;

  // Every transmission of a collection within 2^62 ns of `epoch`, in transmission order:
  // its id, time (s after epoch), carrier (Hz) and the platform reference point (scene, m).
  struct CollectionLooks {
    Epoch epoch{};
    std::vector<std::int64_t> transmission_ids;
    std::vector<double> times_s;
    std::vector<double> carriers_hz;
    std::vector<std::array<double, 3>> platform_m;
  };

  // invalid_argument for an unbounded timeline or no transmissions; model errors are
  // passed on.
  Status collection_looks(const ITimeline& timeline,
                          const IKinematics& platform,
                          Epoch epoch,
                          CollectionLooks& looks) noexcept;

  // The platform of every look in the mesh frame, Q(t)^T (p(t) - o(t)) with the mesh pose
  // at the look's time, and those poses.
  Status mesh_frame_looks(const MeshModel& mesh,
                          const CollectionLooks& looks,
                          std::vector<std::array<double, 3>>& local_m,
                          std::vector<MeshRowPose>& poses) noexcept;

  /**
   * The SBR discovery anchors of the collection, placed by coverage of the look
   * directions in the mesh frame (docs/explanation/simulation/physics/complex-scene-scattering.md):
   * every transmission's radar is moved into the mesh frame with the platform and mesh
   * poses at its time (host kinematics), and cover_look_directions picks anchor_count
   * anchors (anchor_count > 0) or as many as keep every direction within coverage_rad of
   * one. Each anchor is a monostatic SbrGeometry in the mesh frame with its own scene
   * vertical; indices are the anchors' positions in transmission order and coverage_out
   * the largest angle from any transmission's direction to its nearest anchor. The
   * positions are the platform reference point, not the antenna phase centers: they
   * choose candidates, and every pulse is evaluated at its own TX position. The query
   * covers every transmission within 2^62 ns of the mesh epoch. invalid_argument for an
   * unbounded timeline or no transmissions; model and CUDA errors are passed on.
   */
  Status sbr_discovery_anchors(const ITimeline& timeline,
                               const IKinematics& platform,
                               const MeshModel& mesh,
                               std::int64_t anchor_count,
                               double coverage_rad,
                               std::vector<SbrGeometry>& anchors,
                               std::vector<std::int64_t>& indices,
                               double& coverage_out) noexcept;

  /**
   * The discovery anchors of a scene (scene_sbr): every look is moved into each mesh's
   * frame, and the anchors cover the looks in every frame at once
   * (cover_look_directions over frames): a look is covered when one anchor lies within
   * coverage_rad of it in every mesh's frame. Then, with anchor_max_s > 0, anchors are
   * added until consecutive anchors are at most anchor_max_s apart (the last look within
   * that time of the previous anchor; the next look when none is). indices are the anchors'
   * looks in ascending order, coverage_out the largest angle from any look to its nearest
   * anchor before that time rule.
   */
  Status scene_discovery_anchors(const CollectionLooks& looks,
                                 const std::vector<const MeshModel*>& meshes,
                                 std::int64_t anchor_count,
                                 double coverage_rad,
                                 double anchor_max_s,
                                 std::vector<std::int64_t>& indices,
                                 double& coverage_out) noexcept;

}  // namespace curf::complex_scene
