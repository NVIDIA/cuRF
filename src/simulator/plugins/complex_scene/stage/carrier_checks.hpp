// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Host checks the complex-scene mechanisms run on a block before writing carriers:
 *        the FD SAR scalars and support, and the representability and legs of tile
 *        spheres and monostatic SBR equivalent points.
 */
#pragma once

#include <curf/contracts/data.hpp>
#include <curf/core/status.hpp>
#include <curf/simulation/sar/fd_sar_support.hpp>

#include "carriers/equivalent_points.hpp"
#include "sbr/sbr.hpp"

namespace curf::complex_scene {

  // A block with receive history carries look-back sources: more TX rows than windows,
  // or a window whose nominal TX (host NominalTx, a physical ID; -1 for receive-only) is
  // not the TX row of the same index.
  bool has_receive_history(const PulseBlock& pulse) noexcept;

  // Only for blocks accepted by has_receive_history's zero-halo check.
  inline int receive_window_for_emission(const PulseBlock& pulse, int tx_row) noexcept {
    return tx_row / static_cast<int>(transmitters_per_ramp(pulse));
  }

  // One FD row's geometry from the host PulseBlock rows. SAR blocks pair TX row i with
  // window i, as the point scatter path requires.
  fd_sar::Row sar_row(const PulseBlock& pulse, int tx_row) noexcept;

  double sar_scalar(const TensorView& view, int tx_row) noexcept;

  // Checks a SAR block row's scalars (ideal vacuum and the SRP Doppler) and, for an empty
  // scene, its zero support; sets the row geometry and its support [lower_s, upper_s].
  Status check_sar_row(const PulseBlock& pulse,
                       int tx_row,
                       bool empty_scene,
                       fd_sar::Row& row,
                       double& lower_s,
                       double& upper_s) noexcept;

  double distance_m(const double* a_m, const double* b_m) noexcept;

  // Distance (m) from a pose's body origin to a scene point.
  double body_lever_m(const MeshRowPose& pose, const ScenePoint& point_m) noexcept;

  // An upper bound (m/s) of the speed of every point of a rigid pose within lever_m of
  // its body origin: |v| + |w| lever_m.
  double rigid_speed_bound_m_s(const MeshRowPose& pose, double lever_m) noexcept;

  // Radius (m) of the checked sphere around posed tile centroids: the mesh-frame radius
  // plus a 1e-12 relative slack for the rounding of the posing.
  double checked_radius_m(const ScenePoint& center_m, double radius_m) noexcept;

  /**
   * The SAR support of a row's monostatic SBR equivalent points. Such a point e lies at
   * |e - tx| = L/2 from the TX, so the row's points fill a shell of TX ranges [shortest,
   * longest] / 2, and |e - rx| differs from |e - tx| by at most d = |rx - tx|. A point c on
   * the line from the TX toward toward_m at the shell's middle range stands for them all:
   * each leg of each point is within (half-width + d) of c's, so validate_sphere with that
   * radius (plus a 1e-9 relative slack) bounds every point's delay. It does not contain
   * the points.
   */
  Status check_path_support(const fd_sar::Row& row,
                            const ScenePoint& toward_m,
                            const SbrRowSummary& summary,
                            double lower_s,
                            double upper_s) noexcept;

  // A row's SBR equivalent points as carriers: within f32 range of the anchor (each lies
  // within longest / 2 of the TX), and with positive legs (the TX leg is L/2, the RX leg
  // at least shortest / 2 - |rx - tx|).
  Status check_path_points(const double* tx_m,
                           const double* rx_m,
                           const SbrRowSummary& summary,
                           const ScenePoint& reference_anchor_m) noexcept;

  // A carrier position the f64 entry_pos and its legs can carry: finite, within f32 range
  // of the anchor, and farther than reach_m from the TX and RX positions.
  Status check_mesh_point(const ScenePoint& position_m,
                          double reach_m,
                          const double* tx_m,
                          const double* rx_m,
                          const ScenePoint& reference_anchor_m) noexcept;

}  // namespace curf::complex_scene
