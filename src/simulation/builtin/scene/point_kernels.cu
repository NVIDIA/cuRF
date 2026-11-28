// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Point-scene state, Swerling and forward-scatter RCS kernels (see point_kernels.hpp).
 *
 * Built with --fmad=false: every f64 operation rounds as on the host, so the
 * states repeat the host snapshot's arithmetic exactly.
 */
#include <curf/core/status.hpp>
#include <curf/simulation/scene/forward_scatter.hpp>
#include <curf/simulation/scene/swerling.hpp>

#include "radio/rigid_motion.hpp"
#include "scene/point_kernels.hpp"

namespace curf::scene::detail {
  namespace {
    constexpr int kThreads = 256;

    std::size_t blocks_for(std::size_t work) noexcept { return (work + kThreads - 1) / kThreads; }

    // One thread per (time, row): the host snapshot's placement at that time.
    __global__ void states_kernel(const DevicePointRow* rows,
                                  std::size_t count,
                                  const double* elapsed_s,
                                  const DevicePose* poses,
                                  std::size_t bodies,
                                  std::size_t total,
                                  double* state) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= total) return;
      const std::size_t t = index / count, i = index % count;
      const DevicePointRow& row = rows[i];
      const double elapsed = elapsed_s[t];
      rigid::Vec3 position{}, velocity{};
      for (int d = 0; d < 3; ++d) {
        position[d] = row.position[d] + elapsed * row.velocity[d];
        velocity[d] = row.velocity[d];
      }
      if (row.body >= 0) {
        const DevicePose& pose = poses[t * bodies + std::size_t(row.body)];
        const rigid::Quat attitude{pose.attitude[0],
                                   pose.attitude[1],
                                   pose.attitude[2],
                                   pose.attitude[3]};
        const rigid::Vec3 lever = rigid::rotate(attitude, position);
        const rigid::Vec3 carried = rigid::rotate(attitude, velocity);
        const rigid::Vec3 rate{pose.angular_velocity[0],
                               pose.angular_velocity[1],
                               pose.angular_velocity[2]};
        const rigid::Vec3 spin = rigid::cross(rate, lever);
        for (int d = 0; d < 3; ++d) {
          position[d] = pose.position[d] + lever[d];
          velocity[d] = pose.velocity[d] + spin[d] + carried[d];
        }
      }
      double* out = state + 6 * index;
      for (int d = 0; d < 3; ++d) {
        out[d] = position[d];
        out[3 + d] = velocity[d];
      }
    }

    // One thread per (time, row): the host snapshot's trajectory_state at that time.
    __global__ void trajectory_kernel(const DeviceKnot* knots,
                                      std::size_t stride,
                                      std::size_t count,
                                      const DeviceKnotTime* times,
                                      std::size_t total,
                                      double* state) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= total) return;
      const std::size_t t = index / count, i = index % count;
      double* out = state + 6 * index;
      trajectory_state(knots + 2 * stride * i, stride, times[t], out, out + 3);
    }

    // One thread per (transmission, target).
    __global__ void swerling_kernel(const DeviceSwerling* targets,
                                    std::size_t count,
                                    const std::int64_t* transmissions,
                                    std::size_t total,
                                    double* rcs_sqm) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= total) return;
      const DeviceSwerling& target = targets[index % count];
      rcs_sqm[index] =
          target.model == 0 || target.nominal_rcs_sqm == 0
              ? target.nominal_rcs_sqm
              : target.nominal_rcs_sqm *
                    swerling_draw(target.key, target.model, transmissions[index / count]);
    }

    // One thread per (transmission, target); inactive targets keep the base draw.
    __global__ void forward_scatter_kernel(const DeviceForwardScatter* targets,
                                           std::size_t count,
                                           const double* tx_look,
                                           const double* rx_look,
                                           const double* wavelength_m,
                                           std::size_t total,
                                           double* rcs_sqm) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= total) return;
      const DeviceForwardScatter& target = targets[index % count];
      if (!target.active) return;
      const double mean = forward_scatter_rcs(target.nominal_rcs_sqm,
                                              target.area_m2,
                                              wavelength_m[index / count],
                                              tx_look + 3 * index,
                                              rx_look + 3 * index);
      rcs_sqm[index] = mean * (rcs_sqm[index] / target.unit_rcs_sqm);
    }
  }  // namespace

  Status launch_point_states(const DevicePointRow* rows,
                             std::size_t count,
                             const double* elapsed_s,
                             const DevicePose* poses,
                             std::size_t bodies,
                             std::size_t times,
                             double* state,
                             cudaStream_t stream) noexcept {
    const std::size_t total = count * times;
    if (!total) return {StatusCode::ok, nullptr};
    states_kernel<<<blocks_for(total), kThreads, 0, stream>>>(rows,
                                                              count,
                                                              elapsed_s,
                                                              poses,
                                                              bodies,
                                                              total,
                                                              state);
    return launch_status();
  }

  Status launch_trajectory_states(const DeviceKnot* knots,
                                  std::size_t stride,
                                  std::size_t count,
                                  const DeviceKnotTime* times,
                                  std::size_t time_count,
                                  double* state,
                                  cudaStream_t stream) noexcept {
    const std::size_t total = count * time_count;
    if (!total) return {StatusCode::ok, nullptr};
    trajectory_kernel<<<blocks_for(total), kThreads, 0, stream>>>(knots,
                                                                  stride,
                                                                  count,
                                                                  times,
                                                                  total,
                                                                  state);
    return launch_status();
  }

  Status launch_swerling(const DeviceSwerling* targets,
                         std::size_t count,
                         const std::int64_t* transmissions,
                         std::size_t times,
                         double* rcs_sqm,
                         cudaStream_t stream) noexcept {
    const std::size_t total = count * times;
    if (!total) return {StatusCode::ok, nullptr};
    swerling_kernel<<<blocks_for(total), kThreads, 0, stream>>>(targets,
                                                                count,
                                                                transmissions,
                                                                total,
                                                                rcs_sqm);
    return launch_status();
  }

  Status launch_forward_scatter(const DeviceForwardScatter* targets,
                                std::size_t count,
                                const double* tx_look,
                                const double* rx_look,
                                const double* wavelength_m,
                                std::size_t times,
                                double* rcs_sqm,
                                cudaStream_t stream) noexcept {
    const std::size_t total = count * times;
    if (!total) return {StatusCode::ok, nullptr};
    forward_scatter_kernel<<<blocks_for(total), kThreads, 0, stream>>>(targets,
                                                                       count,
                                                                       tx_look,
                                                                       rx_look,
                                                                       wavelength_m,
                                                                       total,
                                                                       rcs_sqm);
    return launch_status();
  }
}  // namespace curf::scene::detail
