// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The fields of an explicit sum of linear deep-water waves on the GPU
 * (curf.ocean_surface.components): sample(), grid() and the band moments.
 *
 * Wave j has amplitude a, direction (ux, uy), angular frequency omega, k = omega^2 / g and
 * phase chi = k (ux x + uy y) - omega t + phi. Each point forms chi and sums every field in
 * FP64 and rounds the sums once to f32. The fields are those of the linear Eulerian surface:
 * elevation mean + sum a cos chi, slope -sum a k (ux, uy) sin chi, orbital velocity
 * (sum a omega cos chi (ux, uy), sum a omega sin chi), divergence -sum a omega k sin chi,
 * displacement 0 and Jacobian 1.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/simulation/interfaces.hpp>

namespace curf::ocean_surface {

  // One wave of the list, FP64, as uploaded to the device.
  struct WaveRow {
    double amplitude_m;
    double direction_x;  // cos of the direction of travel
    double direction_y;  // sin of the direction of travel
    double omega_rad_s;
    double k_rad_m;  // omega^2 / g
    double phase_rad;
  };

  // The device list: count rows (data may be null when count is 0) and the mean level.
  struct WaveList {
    const WaveRow* rows;
    std::int64_t count;
    double mean_level_m;
  };

  // The six provided fields, the EnvField bits of the model.
  inline constexpr std::uint32_t kWaveSumFields = kEnvElevation | kEnvSlope | kEnvOrbitalVelocity |
                                                  kEnvDisplacement | kEnvJacobian |
                                                  kEnvVelocityDivergence;

  // Columns of a mask of provided fields: the sum of their k in ascending bit order.
  int wave_sum_columns(std::uint32_t fields) noexcept;

  // out [N, columns]: the fields of `fields` (a nonzero mask of kWaveSumFields) at
  // positions_xy_m [N, 2] and absolute_times_s[time_index[p]] (seconds since the wave
  // epoch), from the waves with k < k_max_rad_m. A row whose position or time is nonfinite,
  // or whose time index is >= time_count, is NaN in every column. Asynchronous on stream.
  Status launch_wave_sample(const WaveList& waves,
                            std::uint32_t fields,
                            const double* positions_xy_m,
                            const double* absolute_times_s,
                            const std::uint32_t* time_index,
                            std::int64_t point_count,
                            std::int32_t time_count,
                            double k_max_rad_m,
                            float* out,
                            cudaStream_t stream);

  // out f32 [ny, nx, k]: one field (a single bit of kWaveSumFields) on the grid at t_s
  // seconds since the wave epoch, nodes formed in FP64. Asynchronous on stream.
  Status launch_wave_grid(const WaveList& waves,
                          EnvField field,
                          const GridSpec& grid,
                          double t_s,
                          float* out,
                          cudaStream_t stream);

  // out f64 [6]: the SpectralMoment sums of a^2 / 2 times k^2 cos^2, k^2 sin^2,
  // omega^2 cos^2, omega^2 sin^2, omega^2 and 1, over the waves with
  // k_lo <= k < k_hi, with the angle measured from the unit vector reference. One block
  // with a fixed reduction order on stream.
  Status launch_wave_moments(const WaveList& waves,
                             const double (&reference)[2],
                             double k_lo_rad_m,
                             double k_hi_rad_m,
                             double* out,
                             cudaStream_t stream);

}  // namespace curf::ocean_surface
