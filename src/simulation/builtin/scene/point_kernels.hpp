// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Device evaluation behind IPointScene::evaluate and the device
 *        IRcsModel::sample_device of the built-in point scene, Swerling and
 *        forward-scatter models.
 *
 * point_kernels.cu is compiled without FMA contraction, so the states equal the
 * host snapshot bit for bit; trajectory rows share trajectory_state with the host. The Swerling
 * draws use the device logarithm, which may differ from the host's by one ulp; the forward-scatter
 * law's atan2, cosine and sine may differ by a few ulp (its arithmetic, sqrt and division round as
 * on the host).
 */
#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <curf/core/types.hpp>

#include "radio/knot_hermite.hpp"

namespace curf::scene::detail {
  // One scene row: frame-local position m and velocity m/s at the scene
  // anchor, and the body index (-1 for the scene frame).
  struct DevicePointRow {
    double position[3], velocity[3];
    std::int32_t body;
  };

  // One body pose at one query time: scene position m, velocity m/s, angular
  // velocity rad/s and the normalized body-to-scene quaternion [w, x, y, z].
  struct DevicePose {
    double position[3], velocity[3], angular_velocity[3], attitude[4];
  };

  // state[t, i] = {position, velocity} of rows[i] at elapsed_s[t] s after the
  // scene anchor, with poses[t * bodies + b] the pose of body b at that time:
  // x = x0 + elapsed u in the row's frame; on a body p + R x and v + w x (R x) + R u.
  Status launch_point_states(const DevicePointRow* rows,
                             std::size_t count,
                             const double* elapsed_s,
                             const DevicePose* poses,
                             std::size_t bodies,
                             std::size_t times,
                             double* state,
                             cudaStream_t stream) noexcept;

  // Where one query time falls on a trajectory scene's shared knot grid: exactly at knot
  // `knot` (exact nonzero), or on the interval from knot `knot` to `knot + 1` of
  // interval_s seconds at `fraction` in [0, 1] (locate_knot's values).
  struct DeviceKnotTime {
    double fraction, interval_s;
    std::int32_t knot, exact;
  };

  // A trajectory row's knots: target i's knot k has its position (m) at
  // knots[i * 2 * stride + k] and its velocity (m/s) at knots[i * 2 * stride + stride + k],
  // with stride the reserved knots per target.
  using DeviceKnot = std::array<double, 3>;

  // One trajectory row's state at one located time, as point_scene.cpp's host snapshot and
  // the kernel both compute it: the knot row exactly at a knot, else hermite_knot.
  CURF_KNOT_HD inline void trajectory_state(const DeviceKnot* row,
                                            std::size_t stride,
                                            const DeviceKnotTime& at,
                                            double* position,
                                            double* velocity) noexcept {
    const DeviceKnot* positions = row;
    const DeviceKnot* velocities = row + stride;
    const auto k = static_cast<std::size_t>(at.knot);
    if (at.exact) {
      for (int d = 0; d < 3; ++d) {
        position[d] = positions[k][d];
        velocity[d] = velocities[k][d];
      }
      return;
    }
    hermite_knot(positions[k].data(),
                 velocities[k].data(),
                 positions[k + 1].data(),
                 velocities[k + 1].data(),
                 at.fraction,
                 at.interval_s,
                 position,
                 velocity);
  }

  // state[t, i] = {position, velocity} of trajectory row i at times[t] (trajectory_state),
  // for `count` rows of 2 * stride knots each in device memory.
  Status launch_trajectory_states(const DeviceKnot* knots,
                                  std::size_t stride,
                                  std::size_t count,
                                  const DeviceKnotTime* times,
                                  std::size_t time_count,
                                  double* state,
                                  cudaStream_t stream) noexcept;

  // One target's draw inputs: its Swerling stream key, model (0 to 4) and
  // nominal RCS m^2. Model 0 or a zero nominal RCS gives the nominal RCS.
  struct DeviceSwerling {
    RngKey key;
    double nominal_rcs_sqm;
    std::uint32_t model;
  };

  // rcs_sqm[t, i] = realized RCS m^2 of targets[i] at transmissions[t].
  Status launch_swerling(const DeviceSwerling* targets,
                         std::size_t count,
                         const std::int64_t* transmissions,
                         std::size_t times,
                         double* rcs_sqm,
                         cudaStream_t stream) noexcept;

  // One target's forward-scatter inputs: active when the target has a
  // silhouette area A (m^2); its monostatic RCS and the nominal RCS its base
  // draw used (the monostatic RCS, or 1 for a zero one), m^2.
  struct DeviceForwardScatter {
    double area_m2, nominal_rcs_sqm, unit_rcs_sqm;
    std::uint32_t active;
  };

  // In place, for each active targets[i] and transmission t: rcs_sqm[t, i]
  // (the base draw) becomes forward_scatter_rcs(nominal, A, wavelength_m[t],
  // tx_look[t, i], rx_look[t, i]) * rcs_sqm[t, i] / unit_rcs_sqm. Looks are
  // f64 [times, count, 3]. Inactive targets keep the base draw.
  Status launch_forward_scatter(const DeviceForwardScatter* targets,
                                std::size_t count,
                                const double* tx_look,
                                const double* rx_look,
                                const double* wavelength_m,
                                std::size_t times,
                                double* rcs_sqm,
                                cudaStream_t stream) noexcept;

  // Round up to the 256-byte CUDA view alignment.
  constexpr std::size_t align_device_bytes(std::size_t bytes) noexcept {
    return (bytes + 255) / 256 * 256;
  }
}  // namespace curf::scene::detail
