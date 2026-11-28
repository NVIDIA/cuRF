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
  namespace {

    // Half-width (ns) of the transmission query around the mesh epoch: about 146 years,
    // far below the int64 range for any GPS epoch.
    constexpr std::int64_t kQueryHalfWidthNs = std::int64_t{1} << 62;
    // Capacity doublings tried when the timeline has more transmissions than windows.
    constexpr int kCapacityAttempts = 8;

    template <class T>
    TensorView host_tensor(std::vector<T>& storage,
                           DType dtype,
                           std::int64_t rows,
                           std::int64_t width) {
      TensorView view{};
      view.data = storage.data();
      view.dtype = dtype;
      view.device = Device::host;
      view.device_id = -1;
      view.rank = width > 0 ? 2 : 1;
      view.shape[0] = rows;
      if (width > 0) view.shape[1] = width;
      return view;
    }

    // Host storage of one TransmitSlice query.
    struct SliceStorage {
      std::vector<std::int64_t> ids;
      std::vector<double> times_s, carriers_hz;
      std::vector<float> powers_w;
      std::vector<std::uint8_t> kinds;
      std::vector<std::uint32_t> transmitters, configs, waveforms, beams, patterns, phase_refs;

      TransmitSlice slice(std::int64_t capacity) {
        const auto rows = static_cast<std::size_t>(capacity);
        ids.assign(rows, 0);
        times_s.assign(rows, 0.0);
        carriers_hz.assign(rows, 0.0);
        powers_w.assign(rows, 0.0f);
        kinds.assign(rows, 0);
        for (std::vector<std::uint32_t>* column :
             {&transmitters, &configs, &waveforms, &beams, &patterns, &phase_refs})
          column->assign(rows, 0);
        TransmitSlice out{};
        out.count = static_cast<std::int32_t>(capacity);
        out.transmission_id = host_tensor(ids, DType::i64, capacity, 0);
        out.TxTime = host_tensor(times_s, DType::f64, capacity, 0);
        out.carrier_hz = host_tensor(carriers_hz, DType::f64, capacity, 0);
        out.peak_power_w = host_tensor(powers_w, DType::f32, capacity, 0);
        out.kind = host_tensor(kinds, DType::u8, capacity, 0);
        out.transmitter_id = host_tensor(transmitters, DType::u32, capacity, 0);
        out.tx_config_id = host_tensor(configs, DType::u32, capacity, 0);
        out.waveform_id = host_tensor(waveforms, DType::u32, capacity, 0);
        out.beam_cmd_id = host_tensor(beams, DType::u32, capacity, 0);
        out.tx_pattern_id = host_tensor(patterns, DType::u32, capacity, 0);
        out.tx_phase_ref_id = host_tensor(phase_refs, DType::u32, capacity, 0);
        return out;
      }
    };

  }  // namespace

  Vec3 mesh_look_center(const TriangleMesh& mesh) noexcept {
    if (mesh.vertices_m.empty()) return {0.0, 0.0, 0.0};
    Vec3 lowest_m = mesh.vertices_m.front(), highest_m = lowest_m;
    for (const Vec3& vertex_m : mesh.vertices_m)
      for (int axis = 0; axis < 3; ++axis) {
        lowest_m[axis] = std::min(lowest_m[axis], vertex_m[axis]);
        highest_m[axis] = std::max(highest_m[axis], vertex_m[axis]);
      }
    return scaled(sum(lowest_m, highest_m), 0.5);
  }

  Status collection_looks(const ITimeline& timeline,
                          const IKinematics& platform,
                          Epoch epoch,
                          CollectionLooks& looks) noexcept {
    try {
      looks = CollectionLooks{};
      looks.epoch = epoch;
      const std::int64_t windows = timeline.total_windows();
      if (windows < 0)
        return invalid("complex scene SBR discovery needs a bounded timeline (total_windows >= 0)");
      const Epoch begin{epoch.gps_ns - kQueryHalfWidthNs};
      const Epoch end{epoch.gps_ns + kQueryHalfWidthNs};
      SliceStorage storage;
      TransmitSlice slice{};
      Status status = success();
      std::int64_t capacity = std::max<std::int64_t>(windows, 1);
      for (int attempt = 0; attempt < kCapacityAttempts; ++attempt, capacity *= 2) {
        slice = storage.slice(capacity);
        status = timeline.transmissions(begin, end, epoch, slice);
        if (status.code != StatusCode::work_limit) break;
      }
      if (!is_ok(status)) return status;
      const std::int64_t count = slice.count;
      if (count <= 0) return invalid("complex scene SBR discovery found no transmissions");

      const auto rows = static_cast<std::size_t>(count);
      looks.transmission_ids.assign(storage.ids.begin(), storage.ids.begin() + count);
      looks.times_s.assign(storage.times_s.begin(), storage.times_s.begin() + count);
      looks.carriers_hz.assign(storage.carriers_hz.begin(), storage.carriers_hz.begin() + count);
      std::vector<double> positions_m(3 * rows), velocities_mps(3 * rows), attitudes(4 * rows);
      status = platform.pose(epoch,
                             host_tensor(looks.times_s, DType::f64, count, 0),
                             host_tensor(positions_m, DType::f64, count, 3),
                             host_tensor(velocities_mps, DType::f64, count, 3),
                             host_tensor(attitudes, DType::f64, count, 4),
                             TensorView{});
      if (!is_ok(status)) return status;
      looks.platform_m.resize(rows);
      for (std::size_t row = 0; row < rows; ++row)
        for (int j = 0; j < 3; ++j) looks.platform_m[row][j] = positions_m[3 * row + j];
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene SBR anchor allocation failed");
    }
  }

  Status mesh_frame_looks(const MeshModel& mesh,
                          const CollectionLooks& looks,
                          std::vector<std::array<double, 3>>& local_m,
                          std::vector<MeshRowPose>& poses) noexcept {
    try {
      const std::size_t rows = looks.times_s.size();
      poses.assign(rows, MeshRowPose{});
      local_m.assign(rows, std::array<double, 3>{});
      PoseScratch scratch(rows);
      const Status status =
          mesh.row_poses(looks.epoch, looks.times_s.data(), rows, poses.data(), scratch);
      if (!is_ok(status)) return status;
      // Every transmission's radar in the mesh frame, as compute_poses forms a row's.
      for (std::size_t row = 0; row < rows; ++row) {
        const MeshRowPose& pose = poses[row];
        double offset_m[3];
        for (int j = 0; j < 3; ++j) offset_m[j] = looks.platform_m[row][j] - pose.origin_m[j];
        for (int i = 0; i < 3; ++i)
          local_m[row][i] = pose.rotation[0][i] * offset_m[0] + pose.rotation[1][i] * offset_m[1] +
                            pose.rotation[2][i] * offset_m[2];
        if (!std::isfinite(local_m[row][0]) || !std::isfinite(local_m[row][1]) ||
            !std::isfinite(local_m[row][2]))
          return invalid("complex scene SBR discovery anchor is not finite");
      }
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene SBR anchor allocation failed");
    }
  }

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
