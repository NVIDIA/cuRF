// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The SBR path carriers of a mesh scene: candidates discovered once at prepare,
 *        one fixed slot per candidate, evaluated on the GPU for every TX row.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <curf/contracts/data.hpp>
#include <curf/core/status.hpp>
#include <curf/simulator/runtime/planning.hpp>
#include <curf_internal/device_buffer.hpp>
#include <vector>

#include "carriers/equivalent_points.hpp"
#include "sbr/sbr.hpp"
#include "stage/models.hpp"
#include "trace/cuda_resources.hpp"
#include "trace/tracer.hpp"

namespace curf::complex_scene {

  // The work-limit refusal of a discovery that finds more candidates than slots.
  inline constexpr char kCandidateOverflowMessage[] =
      "complex scene SBR discovery found more candidate face sequences than "
      "max_paths_per_row (or its refinement exceeded 2^26 rays); raise "
      "max_paths_per_row or lower the discovery's launch_nodes or "
      "refinement_levels";

  /**
   * max_paths_per_row slots per TX row, after the tiles. prepare discovers the candidate
   * set at the anchors (SbrSolver::discover) and refuses more candidates than slots; slot
   * k then holds candidate k for the whole run (sorted by bounce order, then face
   * sequence), and slots beyond the candidates stay unused. compute evaluates every
   * candidate at each TX row on the GPU into one device [maximum_rows, slots] buffer,
   * which the carrier writer reads. An unused slot, and a candidate without a path at a
   * row, hold tile 0's centroid, inside the checked bounding sphere, with amplitude
   * exactly 0. A slot's label is its candidate's bounce order (0 when unused).
   *
   * Declared memory (add_allocations), all on the device: the path rows and labels, the
   * solver's mesh and trace arrays, the evaluation scratch for max_paths_per_row
   * candidates, and the row radars.
   */
  class SbrPathSlots {
   public:
    // The private allocations for slot_count slots on a mesh of the given size.
    static void add_allocations(const SolverSettings& solver,
                                const TriangleMesh& mesh,
                                std::vector<AllocationScale>& allocations);

    // Starts the solver on mesh (tracer built from it), discovers at anchors and fills
    // the unused rows of up to maximum_rows TX rows. unused_slot_m is the mesh-frame
    // point of an unused slot. work_limit when there are more candidates than slots.
    Status prepare(const MeshModel& mesh,
                   const SolverSettings& solver,
                   Tracer& tracer,
                   const std::vector<SbrGeometry>& anchors,
                   double anchor_coverage_rad,
                   std::int32_t maximum_rows,
                   const curf::Vec3& unused_slot_m) noexcept;

    std::size_t slot_count() const noexcept { return slot_count_; }
    std::int32_t row_capacity() const noexcept { return maximum_rows_; }
    std::size_t candidate_count() const noexcept { return solver_.candidate_count(); }
    const SbrDiscoveryReport& discovery_report() const noexcept { return report_; }
    // A TX row's path count and total path-length range, from the last compute.
    const SbrRowSummary& summary(int tx_row) const noexcept {
      return summaries_[static_cast<std::size_t>(tx_row)];
    }

    // Every candidate at TX rows 0 .. row_count - 1 (<= row_capacity()) from their poses
    // (radar in the mesh frame, carrier frequency), with H/V axes from each row's scene
    // vertical. Waits for previous_block (the last block's carrier writes, which read the
    // rows) before overwriting them, and for the evaluation before returning.
    // invalid_argument when a row's look direction from the mesh center lies farther from
    // every anchor's than the anchors' coverage plus 1 mrad (a timeline or platform that
    // differs from the pulses); solver errors are passed on.
    Status compute(const MeshRowPose* poses, int row_count, cudaEvent_t previous_block) noexcept;

    // Queue the carrier rows of the computed paths on stream: slot k of a row is column
    // first_column + k of the [T, carrier_count] arrays.
    Status enqueue(const CarrierArrays& arrays,
                   std::size_t row_count,
                   const MeshRowPose* device_poses,
                   std::size_t first_column,
                   std::size_t carrier_count,
                   const ScenePoint& reference_anchor_m,
                   std::int64_t instance_id,
                   cudaStream_t stream) noexcept;

   private:
    std::size_t slot_count_ = 0;
    std::int32_t maximum_rows_ = 0;
    SbrEvaluationControls evaluation_{};
    SbrSolver solver_;
    SbrDiscoveryReport report_;
    curf::Vec3 unused_slot_m_{};
    // Unit directions from the mesh center to the anchors, and the widest angle (rad) a
    // row may lie from its nearest anchor.
    std::vector<Vec3> anchor_directions_;
    Vec3 mesh_center_m_{};
    double anchor_tolerance_rad_ = 0.0;
    std::vector<SbrRowSummary> summaries_;  // [maximum_rows]
    std::vector<SbrRow> host_rows_;         // [maximum_rows]
    CudaStream stream_;
    internal::DeviceBuffer device_rows_, device_path_rows_, device_slot_orders_;
  };

}  // namespace curf::complex_scene
