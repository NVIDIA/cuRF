// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SBR path slots: discovery at prepare, GPU evaluation per block into fixed slots,
 *        and the path carrier rows.
 */
#include "stage/sbr_path_slots.hpp"

#include <algorithm>
#include <cmath>
#include <new>

#include "sbr/launch.hpp"
#include "stage/sbr_anchors.hpp"
#include "stage/stage_support.hpp"

namespace curf::complex_scene {
  namespace {

    // A row may lie this much farther (rad) from its nearest anchor than the coverage the
    // anchors were placed with. The anchors use the platform reference point and the rows
    // their TX position, which an array's transmit offset moves: 1 mrad is a 1 m lever at
    // 1 km. The default coverage, 13 mrad, is far larger.
    constexpr double kAnchorToleranceMargin = 1.0e-3;

    // A row's scene vertical in the mesh frame, R^T z (the last row of R), as a unit
    // vector. The second scaling settles the rounding of the first, as the solver once
    // did for its single vertical, so a fixed vertical keeps its bits.
    Vec3 mesh_frame_up(const MeshRowPose& pose) {
      const Vec3 up = {pose.up_local.x, pose.up_local.y, pose.up_local.z};
      const Vec3 unit = scaled(up, 1.0 / norm(up));
      return scaled(unit, 1.0 / norm(unit));
    }

    Vec3 unit_from(const Vec3& from_m, const Vec3& to_m) {
      const Vec3 span_m = difference(to_m, from_m);
      return scaled(span_m, 1.0 / norm(span_m));
    }

    double angle_rad(const Vec3& first, const Vec3& second) {
      return std::atan2(norm(cross(first, second)), dot(first, second));
    }

  }  // namespace

  void SbrPathSlots::add_allocations(const SolverSettings& solver,
                                     const TriangleMesh& mesh,
                                     std::vector<AllocationScale>& allocations) {
    const std::size_t slots = solver.max_paths_per_row();
    // Per TX row: its path slots, its radar, and its evaluation scratch.
    const int bounces = solver.discovery_controls().max_bounces;
    const std::size_t fixed_evaluation_bytes =
        SbrSolver::evaluation_bytes(0, slots, bounces, solver.evaluation_controls());
    const std::size_t row_evaluation_bytes =
        SbrSolver::evaluation_bytes(1, slots, bounces, solver.evaluation_controls()) -
        fixed_evaluation_bytes;
    allocations.push_back({Device::cuda,
                           slots,
                           0,
                           slots * sizeof(SbrPathCarrier) + sizeof(SbrRow) + row_evaluation_bytes});
    allocations.push_back({Device::cuda,
                           sbr_detail::SbrTraceSession::device_bytes(mesh) +
                               mesh.triangles.size() * sizeof(PoSurface) +
                               slots * (sizeof(FaceSequence) + 2),  // sources and labels
                           0,
                           0});
    allocations.push_back({Device::cuda, fixed_evaluation_bytes, 0, 0});
    // Discovery runs once at prepare; its transient peak is declared for the whole run.
    allocations.push_back(
        {Device::cuda, SbrSolver::discovery_bytes(solver.discovery_controls(), slots), 0, 0});
  }

  Status SbrPathSlots::prepare(const MeshModel& mesh,
                               const SolverSettings& solver,
                               Tracer& tracer,
                               const std::vector<SbrGeometry>& anchors,
                               double anchor_coverage_rad,
                               std::int32_t maximum_rows,
                               const curf::Vec3& unused_slot_m) noexcept {
    try {
      slot_count_ = solver.max_paths_per_row();
      maximum_rows_ = maximum_rows;
      evaluation_ = solver.evaluation_controls();
      unused_slot_m_ = unused_slot_m;
      summaries_.assign(static_cast<std::size_t>(maximum_rows), SbrRowSummary{0, 0.0, 0.0});
      host_rows_.assign(static_cast<std::size_t>(maximum_rows), SbrRow{});

      Status status = stream_.create();
      if (is_ok(status))
        status = solver_.start(mesh.mesh(), mesh.materials(), solver.diffuse().enabled, tracer);
      if (is_ok(status))
        status = solver_.discover(anchors, solver.discovery_controls(), report_, slot_count_);
      if (status.code == StatusCode::work_limit ||
          (is_ok(status) && solver_.candidate_count() > slot_count_))
        return failure(StatusCode::work_limit, kCandidateOverflowMessage);
      if (!is_ok(status)) return status;

      // The anchors' look directions from the mesh center; a row may lie as far from
      // the nearest one as the measured coverage of every transmission allows.
      mesh_center_m_ = mesh_look_center(mesh.mesh());
      anchor_directions_.clear();
      for (const SbrGeometry& anchor : anchors)
        anchor_directions_.push_back(unit_from(mesh_center_m_, anchor.tx_m));
      anchor_tolerance_rad_ = anchor_coverage_rad + kAnchorToleranceMargin;

      // Labels: each candidate's bounce order, 0 for an unused slot.
      std::vector<FaceSequence> candidates;
      status = solver_.candidates(candidates);
      if (!is_ok(status)) return status;
      std::vector<std::uint8_t> orders(slot_count_, 0);
      for (std::size_t slot = 0; slot < candidates.size(); ++slot)
        orders[slot] = static_cast<std::uint8_t>(sbr_math::sequence_order(candidates[slot]));

      // Every slot of every row starts unused; evaluation rewrites the candidates' slots.
      const std::vector<SbrPathCarrier> unused_row(slot_count_,
                                                   SbrPathCarrier{unused_slot_m, c128{0.0, 0.0}});
      const std::size_t row_bytes = slot_count_ * sizeof(SbrPathCarrier);
      status = device_path_rows_.reserve(std::size_t(maximum_rows) * row_bytes);
      if (is_ok(status)) status = device_slot_orders_.reserve(slot_count_);
      if (is_ok(status)) status = device_rows_.reserve(std::size_t(maximum_rows) * sizeof(SbrRow));
      for (std::int32_t row = 0; is_ok(status) && row < maximum_rows; ++row)
        status = cuda_status(
            cudaMemcpyAsync(static_cast<char*>(device_path_rows_.data()) + row * row_bytes,
                            unused_row.data(),
                            row_bytes,
                            cudaMemcpyHostToDevice,
                            stream_.get()));
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(device_slot_orders_.data(),
                                             orders.data(),
                                             slot_count_,
                                             cudaMemcpyHostToDevice,
                                             stream_.get()));
      // enqueue reads the slot orders on the caller's stream.
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream_.get()));
      return status;
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene SBR slot allocation failed");
    }
  }

  Status SbrPathSlots::compute(const MeshRowPose* poses,
                               int row_count,
                               cudaEvent_t previous_block) noexcept {
    if (slot_count_ == 0 || row_count == 0) return success();
    for (int tx_row = 0; tx_row < row_count; ++tx_row) {
      const MeshRowPose& row_pose = poses[tx_row];
      const Vec3 radar_m = {row_pose.radar_local_m.x,
                            row_pose.radar_local_m.y,
                            row_pose.radar_local_m.z};
      // A row far from every anchor would be evaluated against candidates found for
      // other looks: a timeline or platform model that differs from the pulses.
      double nearest_rad = INFINITY;
      const Vec3 direction = unit_from(mesh_center_m_, radar_m);
      for (const Vec3& anchor : anchor_directions_)
        nearest_rad = std::min(nearest_rad, angle_rad(direction, anchor));
      if (!(nearest_rad <= anchor_tolerance_rad_))
        return invalid(
            "complex scene SBR row lies outside the discovery anchors' look span; bind the "
            "timeline and platform that schedule the pulses");
      const Vec3 up = mesh_frame_up(row_pose);
      host_rows_[std::size_t(tx_row)] = {row_pose.radar_local_m,
                                         row_pose.carrier_hz,
                                         curf::Vec3{up[0], up[1], up[2]}};
    }
    // The previous block's carrier writes read the path rows that are rewritten here.
    Status status = cuda_status(cudaStreamWaitEvent(stream_.get(), previous_block, 0));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(device_rows_.data(),
                                           host_rows_.data(),
                                           std::size_t(row_count) * sizeof(SbrRow),
                                           cudaMemcpyHostToDevice,
                                           stream_.get()));
    if (!is_ok(status)) return status;
    return solver_.evaluate(static_cast<const SbrRow*>(device_rows_.data()),
                            row_count,
                            evaluation_,
                            unused_slot_m_,
                            static_cast<SbrPathCarrier*>(device_path_rows_.data()),
                            slot_count_,
                            summaries_.data(),
                            stream_.get());
  }

  Status SbrPathSlots::enqueue(const CarrierArrays& arrays,
                               std::size_t row_count,
                               const MeshRowPose* device_poses,
                               std::size_t first_column,
                               std::size_t carrier_count,
                               const ScenePoint& reference_anchor_m,
                               std::int64_t instance_id,
                               cudaStream_t stream) noexcept {
    if (slot_count_ == 0) return success();
    SbrPathRows rows{};
    rows.paths = static_cast<const SbrPathCarrier*>(device_path_rows_.data());
    rows.bounce_orders = static_cast<const std::uint8_t*>(device_slot_orders_.data());
    rows.poses = device_poses;
    rows.first_row = 0;
    rows.row_count = row_count;
    rows.slot_count = slot_count_;
    rows.first_column = first_column;
    rows.carrier_count = carrier_count;
    return write_sbr_path_rows(arrays, rows, reference_anchor_m, instance_id, stream);
  }

}  // namespace curf::complex_scene
