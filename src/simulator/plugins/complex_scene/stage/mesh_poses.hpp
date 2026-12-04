// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Per-TX-row poses of a mesh, shared by the PO/SBR carriers and the scatterer-table
 *        carriers. It needs no ray tracing, so builds without the OptiX headers have it too.
 */
#pragma once

#include <curf/contracts/data.hpp>
#include <curf/core/status.hpp>

#include "carriers/mesh_rows.hpp"
#include "stage/models.hpp"

namespace curf::complex_scene {

  // Fill poses[0 .. tx_count) of a block from the mesh's kinematics at each TX row's time: the
  // mesh origin o(t), the mesh-to-scene rotation Q(t), the body motion, the radar in the mesh
  // frame Q^T (TxPos - o(t)), the scene vertical Q^T z and the carrier frequency. scratch
  // holds at least tx_count rows. invalid_argument for a non-finite pose, radar or carrier.
  Status pose_tx_rows(const MeshModel& mesh,
                      const PulseBlock& pulse,
                      MeshRowPose* poses,
                      PoseScratch& scratch) noexcept;

}  // namespace curf::complex_scene
