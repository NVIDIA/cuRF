// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief A collection's transmissions and the platform seen from a mesh's frame: host
 *        kinematics shared by the SBR anchors and the scatterer-table bin choice. It needs no
 *        ray tracing, so builds without the OptiX headers have it too.
 */
#pragma once

#include <array>
#include <cstdint>
#include <curf/core/status.hpp>
#include <vector>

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

}  // namespace curf::complex_scene
