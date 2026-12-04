// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Per-TX-row mesh poses: the mesh's kinematics at each row and the radar in its frame.
 */
#include "stage/mesh_poses.hpp"

#include <cmath>

namespace curf::complex_scene {

  Status pose_tx_rows(const MeshModel& mesh,
                      const PulseBlock& pulse,
                      MeshRowPose* poses,
                      PoseScratch& scratch) noexcept {
    const auto* tx_times_s = static_cast<const double*>(pulse.tx.TxTime.data);
    const auto* tx_positions_m = static_cast<const double*>(pulse.tx.TxPos.data);
    const auto* carrier_hz = static_cast<const double*>(pulse.tx.carrier_hz.data);
    const Status status = mesh.row_poses(pulse.header.epoch,
                                         tx_times_s,
                                         static_cast<std::size_t>(pulse.header.tx_count),
                                         poses,
                                         scratch);
    if (!is_ok(status)) return status;
    for (int tx_row = 0; tx_row < pulse.header.tx_count; ++tx_row) {
      MeshRowPose& row_pose = poses[tx_row];
      double offset_m[3];
      for (int j = 0; j < 3; ++j)
        offset_m[j] = tx_positions_m[3 * tx_row + j] - row_pose.origin_m[j];
      double radar_local_m[3];
      for (int i = 0; i < 3; ++i)
        radar_local_m[i] = row_pose.rotation[0][i] * offset_m[0] +
                           row_pose.rotation[1][i] * offset_m[1] +
                           row_pose.rotation[2][i] * offset_m[2];
      row_pose.radar_local_m = {radar_local_m[0], radar_local_m[1], radar_local_m[2]};
      row_pose.carrier_hz = carrier_hz[tx_row];

      if (!std::isfinite(row_pose.carrier_hz) || !(row_pose.carrier_hz > 0))
        return invalid("complex scene mesh carriers need a finite positive carrier frequency");
      for (int j = 0; j < 3; ++j)
        if (!std::isfinite(row_pose.origin_m[j]) || !std::isfinite(radar_local_m[j]))
          return invalid("complex scene mesh pose or radar position is not finite");
    }
    return success();
  }

}  // namespace curf::complex_scene
