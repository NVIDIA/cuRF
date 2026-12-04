// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Planning, bin selection and per-block work of a scattering-center table's carriers.
 */
#include "stage/table_carriers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <curf/core/diagnostics.hpp>
#include <limits>
#include <new>
#include <string>

#include "stage/collection_looks.hpp"
#include "stage/mesh_poses.hpp"

namespace curf::complex_scene {
  namespace {
    constexpr double kDegree = 0.017453292519943295;

    std::string number_text(double value) {
      char text[32];
      std::snprintf(text, sizeof(text), "%.6g", value);
      return text;
    }

    // The table's coverage as text for a refusal.
    std::string coverage_text(const scatterer_table::Grid& grid) {
      return "azimuth " + number_text(grid.azimuth_min_deg) + " deg + " +
             number_text(grid.azimuth_span_deg) + " deg, elevation " +
             number_text(grid.elevation_min_deg) + " to " + number_text(grid.elevation_max_deg) +
             " deg";
    }

    scatterer_table::Vec3 cross(const scatterer_table::Vec3& a, const scatterer_table::Vec3& b) {
      return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    }

    double dot(const scatterer_table::Vec3& a, const scatterer_table::Vec3& b) {
      return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    }

    /**
     * Weights (w_hh, w_hv, w_vv) of the bin's S_hh, S_hv and S_vv in the co-polarized element
     * of S in the radar basis at the bin's direction d with the scene vertical `up` (mesh
     * frame): h = up x d / |up x d|, v = d x h (the PO and SBR antenna axes). With
     * M_ij = bin_i . radar_j, S' = M^T S M, so S'_hh = M00^2 S_hh + 2 M00 M10 S_hv + M10^2 S_vv
     * and S'_vv = M01^2 S_hh + 2 M01 M11 S_hv + M11^2 S_vv. Where d is vertical the radar H is
     * undefined; the bin basis stands for it.
     */
    std::array<double, 3> co_polar_weights(const scatterer_table::Basis& bin,
                                           const scatterer_table::Vec3& d,
                                           const scatterer_table::Vec3& up,
                                           Polarization polarization) {
      const scatterer_table::Vec3 horizontal = cross(up, d);
      const double length = std::sqrt(dot(horizontal, horizontal));
      scatterer_table::Basis radar = bin;
      if (length > 1e-9) {
        radar.h = {horizontal[0] / length, horizontal[1] / length, horizontal[2] / length};
        radar.v = cross(d, radar.h);
      }
      const double m00 = dot(bin.h, radar.h), m01 = dot(bin.h, radar.v);
      const double m10 = dot(bin.v, radar.h), m11 = dot(bin.v, radar.v);
      if (polarization == Polarization::hh) return {m00 * m00, 2 * m00 * m10, m10 * m10};
      return {m01 * m01, 2 * m01 * m11, m11 * m11};
    }
  }  // namespace

  TableCarrierScene::~TableCarrierScene() {
    if (block_done_.get()) cudaEventSynchronize(block_done_.get());
  }

  Status TableCarrierScene::plan(const MeshModel& mesh, Polarization polarization) noexcept {
    try {
      table_ = mesh.table();
      if (!table_) return invalid("curf.complex_scene.table needs a mesh model with a table");
      polarization_ = polarization;
      instance_id_ = mesh.mesh_id();
      slots_ = table_->max_bin_centers;
      if (slots_ > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
        return unsupported("complex scene table bin is larger than a carrier row can hold");
      pose_scratch_ = PoseScratch(kMaximumRows);
      const std::size_t centers = table_->table.positions.size();
      const std::size_t row_bytes =
          std::size_t{kMaximumRows} * (sizeof(MeshRowPose) + 3 * sizeof(double));
      const std::size_t host_bytes =
          centers * (sizeof(std::array<float, 3>) + sizeof(scatterer_table::Scattering) +
                     sizeof(float) + 1) +
          table_->table.bin_offsets.size() * sizeof(std::uint64_t);
      allocations_.clear();
      allocations_.push_back({Device::cuda, DeviceTable::bytes(centers), 0, 0});
      allocations_.push_back({Device::cuda, row_bytes, 0, 0});
      allocations_.push_back({Device::host_pinned, row_bytes, 0, 0});
      allocations_.push_back({Device::host, host_bytes, 0, 0});
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene table planning failed");
    }
  }

  Status TableCarrierScene::select_bin(const MeshModel& mesh,
                                       const ITimeline& timeline,
                                       const IKinematics& platform,
                                       const IWaveform& waveform) {
    CollectionLooks looks;
    Status status = collection_looks(timeline, platform, mesh.epoch(), looks);
    if (!is_ok(status)) return status;
    std::vector<std::array<double, 3>> local_m;
    std::vector<MeshRowPose> poses;
    status = mesh_frame_looks(mesh, looks, local_m, poses);
    if (!is_ok(status)) return status;

    // The transmission nearest the middle of the collection.
    const double middle_s = 0.5 * (looks.times_s.front() + looks.times_s.back());
    std::size_t middle = 0;
    for (std::size_t i = 1; i < looks.times_s.size(); ++i)
      if (std::abs(looks.times_s[i] - middle_s) < std::abs(looks.times_s[middle] - middle_s))
        middle = i;

    const scatterer_table::Table& table = table_->table;
    const scatterer_table::Grid& grid = table.metadata.grid;
    const std::string target =
        "complex scene table " + table_->path + " (mesh id " + std::to_string(instance_id_) + ")";
    scatterer_table::Aspect aspect{};
    const std::array<double, 3>& radar = local_m[middle];
    if (!scatterer_table::aspect_of(radar[0], radar[1], radar[2], aspect))
      return invalid("complex scene table: the radar is at the mesh origin at mid-collection");
    std::uint64_t bin = 0;
    if (!scatterer_table::locate(grid, aspect, bin)) {
      log(LogLevel::error,
          target + ": the radar's look direction at mid-collection (azimuth " +
              number_text(aspect.azimuth_deg) + " deg, elevation " +
              number_text(aspect.elevation_deg) + " deg, mesh frame) lies outside the table's " +
              "coverage (" + coverage_text(grid) + ")");
      return invalid(
          "complex scene table: the look direction at mid-collection lies outside the table's "
          "coverage (the log gives both)");
    }
    bin_ = bin;
    bin_first_ = table.bin_offsets[bin_];
    bin_count_ = table.bin_offsets[bin_ + 1] - bin_first_;
    const scatterer_table::Aspect center = scatterer_table::bin_center(grid, bin_);
    basis_ = scatterer_table::basis_of(center);
    const double azimuth = center.azimuth_deg * kDegree, elevation = center.elevation_deg * kDegree;
    direction_ = {std::cos(elevation) * std::cos(azimuth),
                  std::cos(elevation) * std::sin(azimuth),
                  std::sin(elevation)};

    const double table_hz = table.metadata.frequency_hz;
    double farthest = 0;
    for (const double carrier_hz : looks.carriers_hz)
      farthest = std::max(farthest, std::abs(carrier_hz - table_hz) / table_hz);
    // Each message again only when what it reports changed: once per prepared pipeline, and
    // on a re-armed one when a later collection differs.
    if (farthest > kTableFrequencyTolerance && farthest != warned_frequency_)
      log(LogLevel::warning,
          target + ": the radar carrier differs from the table's " + number_text(table_hz) +
              " Hz by up to " + number_text(100 * farthest) +
              "%; its scattering may not hold there");
    warned_frequency_ = farthest > kTableFrequencyTolerance ? farthest : -1;
    double bandwidth_hz = 0;
    for (std::int32_t id = 0; id < waveform.count(); ++id)
      bandwidth_hz =
          std::max(bandwidth_hz,
                   std::abs(waveform.describe(static_cast<std::uint32_t>(id)).bandwidth_hz));
    const bool wide = bandwidth_hz > table.metadata.max_bandwidth_hz;
    if (wide && bandwidth_hz != warned_bandwidth_hz_)
      log(LogLevel::warning,
          target + ": the waveform bandwidth " + number_text(bandwidth_hz) +
              " Hz exceeds the table's max_bandwidth_hz " +
              number_text(table.metadata.max_bandwidth_hz) +
              "; it may resolve detail the table merged");
    warned_bandwidth_hz_ = wide ? bandwidth_hz : -1;
    if (bin_count_ == 0 && bin_ != reported_empty_bin_)
      log(LogLevel::info,
          target + ": bin " + std::to_string(bin_) + " (azimuth " +
              number_text(aspect.azimuth_deg) + " deg, elevation " +
              number_text(aspect.elevation_deg) +
              " deg) has no centers; the target returns "
              "nothing in this collection");
    reported_empty_bin_ = bin_count_ == 0 ? bin_ : kNoBin;
    return success();
  }

  Status TableCarrierScene::restart(const MeshModel& mesh,
                                    const ITimeline& timeline,
                                    const IKinematics& platform,
                                    const IWaveform& waveform) noexcept {
    try {
      if (!table_ || !device_table_)
        return invalid("complex scene table carriers are not prepared");
      return select_bin(mesh, timeline, platform, waveform);
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene table bin selection failed");
    }
  }

  Status TableCarrierScene::prepare(const MeshModel& mesh,
                                    const ITimeline& timeline,
                                    const IKinematics& platform,
                                    const IWaveform& waveform) noexcept {
    try {
      if (!table_) return invalid("complex scene table carriers are not planned");
      Status status = select_bin(mesh, timeline, platform, waveform);
      if (is_ok(status)) status = device_scatterer_table(table_, device_table_);
      const std::size_t rows = kMaximumRows;
      if (is_ok(status)) status = device_poses_.reserve(rows * sizeof(MeshRowPose));
      if (is_ok(status)) status = device_weights_.reserve(rows * 3 * sizeof(double));
      if (is_ok(status)) status = allocate_pinned(rows * sizeof(MeshRowPose), host_poses_);
      if (is_ok(status)) status = allocate_pinned(rows * 3 * sizeof(double), host_weights_);
      if (is_ok(status)) status = upload_done_.create();
      if (is_ok(status)) status = block_done_.create();
      return status;
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene table preparation failed");
    }
  }

  Status TableCarrierScene::compute_poses(const MeshModel& mesh, const PulseBlock& pulse) noexcept {
    Status status = cuda_status(cudaEventSynchronize(upload_done_.get()));
    if (is_ok(status)) status = pose_tx_rows(mesh, pulse, poses(), pose_scratch_);
    if (!is_ok(status)) return status;
    for (int row = 0; row < pulse.header.tx_count; ++row) {
      const curf::Vec3& up = poses()[row].up_local;
      const std::array<double, 3> w =
          co_polar_weights(basis_, direction_, {up.x, up.y, up.z}, polarization_);
      for (int k = 0; k < 3; ++k) weights()[3 * row + k] = w[k];
    }
    return success();
  }

  ScenePoint TableCarrierScene::bounding_center(int tx_row) const noexcept {
    return mesh_point_in_scene(poses()[tx_row], table_ ? table_->center_m : curf::Vec3{});
  }

  Status TableCarrierScene::write(const CarrierArrays& arrays,
                                  std::size_t row_count,
                                  const ScenePoint& reference_anchor_m,
                                  cudaStream_t stream) noexcept {
    if (row_count == 0 || slots_ == 0) return success();
    Status status = cuda_status(cudaStreamWaitEvent(stream, block_done_.get(), 0));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(device_poses_.data(),
                                           host_poses_.get(),
                                           row_count * sizeof(MeshRowPose),
                                           cudaMemcpyHostToDevice,
                                           stream));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(device_weights_.data(),
                                           host_weights_.get(),
                                           row_count * 3 * sizeof(double),
                                           cudaMemcpyHostToDevice,
                                           stream));
    if (is_ok(status)) status = cuda_status(cudaEventRecord(upload_done_.get(), stream));
    if (!is_ok(status)) return status;

    TableRows rows{};
    rows.positions_m =
        static_cast<const float*>(device_table_->positions_m.data()) + 3 * bin_first_;
    rows.scattering = static_cast<const float*>(device_table_->scattering.data()) + 6 * bin_first_;
    rows.bounce_orders =
        static_cast<const std::uint8_t*>(device_table_->bounce_orders.data()) + bin_first_;
    rows.weights = static_cast<const double*>(device_weights_.data());
    rows.poses = static_cast<const MeshRowPose*>(device_poses_.data());
    rows.row_count = row_count;
    rows.center_count = bin_count_;
    rows.slot_count = slots_;
    rows.first_column = 0;
    rows.carrier_count = slots_;
    rows.unused_m = {0.0, 0.0, 0.0};
    status = write_table_rows(arrays, rows, reference_anchor_m, instance_id_, stream);
    // Recorded even after a failure, so the next block waits for whatever was queued.
    const Status recorded = cuda_status(cudaEventRecord(block_done_.get(), stream));
    return is_ok(status) ? recorded : status;
  }
}  // namespace curf::complex_scene
