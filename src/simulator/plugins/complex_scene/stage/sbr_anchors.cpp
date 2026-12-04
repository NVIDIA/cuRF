// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SBR discovery anchors from the timeline and platform (see sbr_anchors.hpp).
 */
#include "stage/sbr_anchors.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <new>

#include "sbr/anchor_coverage.hpp"
#include "stage/stage_support.hpp"

namespace curf::complex_scene {

  Status sbr_discovery_anchors(const ITimeline& timeline,
                               const IKinematics& platform,
                               const MeshModel& mesh,
                               std::int64_t anchor_count,
                               double coverage_rad,
                               std::vector<SbrGeometry>& anchors,
                               std::vector<std::int64_t>& indices,
                               double& coverage_out) noexcept {
    try {
      anchors.clear();
      indices.clear();
      coverage_out = 0.0;
      CollectionLooks looks;
      Status status = collection_looks(timeline, platform, mesh.epoch(), looks);
      std::vector<std::array<double, 3>> local_m;
      std::vector<MeshRowPose> mesh_poses;
      if (is_ok(status)) status = mesh_frame_looks(mesh, looks, local_m, mesh_poses);
      if (!is_ok(status)) return status;

      std::vector<std::int64_t> picked;
      const Vec3 center_m = mesh_look_center(mesh.mesh());
      status = cover_look_directions(local_m,
                                     center_m,
                                     anchor_count,
                                     coverage_rad,
                                     picked,
                                     coverage_out);
      if (!is_ok(status)) return status;

      indices = picked;
      for (const std::int64_t index : picked) {
        const auto row = static_cast<std::size_t>(index);
        const MeshRowPose& pose = mesh_poses[row];
        const Vec3 up = {pose.up_local.x, pose.up_local.y, pose.up_local.z};
        const Vec3 up_direction = scaled(up, 1.0 / norm(up));
        const double carrier_hz = looks.carriers_hz[row];
        if (!(carrier_hz > 0.0) || !std::isfinite(carrier_hz))
          return invalid("complex scene SBR discovery anchor is not finite");
        anchors.push_back({local_m[row], local_m[row], carrier_hz, up_direction});
      }
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene SBR anchor allocation failed");
    }
  }

  Status scene_discovery_anchors(const CollectionLooks& looks,
                                 const std::vector<const MeshModel*>& meshes,
                                 std::int64_t anchor_count,
                                 double coverage_rad,
                                 double anchor_max_s,
                                 std::vector<std::int64_t>& indices,
                                 double& coverage_out) noexcept {
    try {
      indices.clear();
      coverage_out = 0.0;
      std::vector<LookFrame> frames(meshes.size());
      for (std::size_t mesh = 0; mesh < meshes.size(); ++mesh) {
        std::vector<MeshRowPose> poses;
        const Status status = mesh_frame_looks(*meshes[mesh], looks, frames[mesh].points_m, poses);
        if (!is_ok(status)) return status;
        frames[mesh].center_m = mesh_look_center(meshes[mesh]->mesh());
      }
      std::vector<std::int64_t> picked;
      const Status status =
          cover_look_directions(frames, anchor_count, coverage_rad, picked, coverage_out);
      if (!is_ok(status)) return status;
      if (!(anchor_max_s > 0.0)) {
        indices = picked;
        return success();
      }

      // The time rule: walk the chosen anchors in order and fill each gap longer than
      // anchor_max_s with the last look within that time of the previous anchor.
      const std::vector<double>& times_s = looks.times_s;
      std::int64_t previous = picked.front();
      indices.push_back(previous);
      for (std::size_t next = 1; next <= picked.size(); ++next) {
        const std::int64_t target =
            next < picked.size() ? picked[next] : std::int64_t(times_s.size()) - 1;
        while (times_s[std::size_t(target)] - times_s[std::size_t(previous)] > anchor_max_s) {
          std::int64_t added = previous + 1;
          while (added + 1 < target &&
                 times_s[std::size_t(added + 1)] - times_s[std::size_t(previous)] <= anchor_max_s)
            ++added;
          indices.push_back(added);
          previous = added;
        }
        if (next < picked.size() && target != previous) {
          indices.push_back(target);
          previous = target;
        }
      }
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene SBR anchor allocation failed");
    }
  }

}  // namespace curf::complex_scene
