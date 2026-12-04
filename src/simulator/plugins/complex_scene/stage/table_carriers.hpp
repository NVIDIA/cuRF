// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The carriers of a scattering-center table (method table): one bin per collection,
 *        its centers posed with the mesh at every TX row.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <curf/contracts/data.hpp>
#include <curf/core/status.hpp>
#include <curf/simulator/runtime/planning.hpp>
#include <curf_internal/device_buffer.hpp>
#include <memory>
#include <span>
#include <vector>

#include "carriers/mesh_rows.hpp"
#include "stage/models.hpp"
#include "stage/stage_support.hpp"
#include "stage/table_source.hpp"
#include "trace/cuda_resources.hpp"

namespace curf::complex_scene {

  // A receive position farther than this from the transmit position, as seen from the
  // table's center, makes the geometry bistatic, which a monostatic table cannot describe.
  inline constexpr double kTableBistaticLimitRad = 0.017453292519943295;  // 1 degree

  // A radar centre frequency this far (relative) from the table's draws a warning.
  inline constexpr double kTableFrequencyTolerance = 0.05;

  /**
   * plan (configure, host only) sizes the carriers (the largest bin's center count per row)
   * and the private allocations. prepare uploads the table (shared with every mechanism that
   * names it), allocates the pose and weight rows, and selects the collection's bin: the
   * look direction from the mesh origin toward the platform at the transmission nearest the
   * middle of the collection, in the mesh frame. It refuses a direction outside the table's
   * coverage, warns when the radar's carrier or bandwidth is outside what the table was made
   * for, and reports an empty bin. restart selects the bin again for a re-armed pipeline's
   * next collection, repeating a warning or the empty-bin message only when it changed. Per block,
   * compute_poses fills each TX row's pose and the weights of S_hh, S_hv and S_vv that give the
   * co-polarized element in the row's radar H/V basis (h = up x d / |up x d|, v = d x h at the
   * bin's direction d); write uploads them and queues the carrier rows.
   *
   * Declared memory: on the device, the table (DeviceTable::bytes, charged to every mechanism
   * though they share it) and 512 rows of poses and weights; pinned, the same rows; on the
   * host, the table.
   */
  class TableCarrierScene {
   public:
    static constexpr std::int32_t kMaximumRows = kMaximumWindows;

    TableCarrierScene() = default;
    TableCarrierScene(const TableCarrierScene&) = delete;
    TableCarrierScene& operator=(const TableCarrierScene&) = delete;
    ~TableCarrierScene();

    Status plan(const MeshModel& mesh, Polarization polarization) noexcept;
    std::span<const AllocationScale> allocations() const noexcept { return allocations_; }

    // Carriers per TX row: the largest bin's center count.
    std::size_t carrier_count() const noexcept { return slots_; }

    Status prepare(const MeshModel& mesh,
                   const ITimeline& timeline,
                   const IKinematics& platform,
                   const IWaveform& waveform) noexcept;

    /**
     * Select the bin of the collection the timeline now describes, as prepare does, without
     * allocating device memory: for a re-armed pipeline, at its next collection's start.
     * The warnings and the empty-bin message are given again only when what they report
     * changed. On a refusal the bin is unchanged.
     */
    Status restart(const MeshModel& mesh,
                   const ITimeline& timeline,
                   const IKinematics& platform,
                   const IWaveform& waveform) noexcept;

    // The selected bin and its center count (after prepare).
    std::uint64_t bin() const noexcept { return bin_; }
    std::size_t bin_centers() const noexcept { return bin_count_; }

    // Fill each TX row's pose and weights. The caller ensures tx_count <= kMaximumRows. Waits
    // first for the previous block's upload from the same rows.
    Status compute_poses(const MeshModel& mesh, const PulseBlock& pulse) noexcept;
    const MeshRowPose& row_pose(int tx_row) const noexcept { return poses()[tx_row]; }

    // Scene center and mesh-frame radius of a sphere holding every center (and the unused
    // columns at the mesh origin) at a posed TX row.
    ScenePoint bounding_center(int tx_row) const noexcept;
    double bounding_radius_m() const noexcept { return table_ ? table_->radius_m : 0.0; }

    Status write(const CarrierArrays& arrays,
                 std::size_t row_count,
                 const ScenePoint& reference_anchor_m,
                 cudaStream_t stream) noexcept;

   private:
    MeshRowPose* poses() const noexcept { return static_cast<MeshRowPose*>(host_poses_.get()); }
    double* weights() const noexcept { return static_cast<double*>(host_weights_.get()); }
    Status select_bin(const MeshModel& mesh,
                      const ITimeline& timeline,
                      const IKinematics& platform,
                      const IWaveform& waveform);

    std::shared_ptr<const LoadedTable> table_;
    std::shared_ptr<const DeviceTable> device_table_;
    Polarization polarization_ = Polarization::hh;
    std::size_t slots_ = 0;
    std::int64_t instance_id_ = 0;
    std::uint64_t bin_ = 0;
    std::size_t bin_first_ = 0, bin_count_ = 0;
    // The bin's direction toward the radar and its look-direction basis (mesh frame).
    scatterer_table::Vec3 direction_{1.0, 0.0, 0.0};
    scatterer_table::Basis basis_{};
    // What the last warnings and empty-bin message reported (negative, or kNoBin: nothing), so a
    // restarted collection repeats only a changed one.
    static constexpr std::uint64_t kNoBin = ~std::uint64_t{0};
    double warned_frequency_ = -1, warned_bandwidth_hz_ = -1;
    std::uint64_t reported_empty_bin_ = kNoBin;
    std::vector<AllocationScale> allocations_;
    PoseScratch pose_scratch_;
    internal::DeviceBuffer device_poses_, device_weights_;
    PinnedBuffer host_poses_, host_weights_;
    CudaEvent upload_done_, block_done_;
  };

}  // namespace curf::complex_scene
