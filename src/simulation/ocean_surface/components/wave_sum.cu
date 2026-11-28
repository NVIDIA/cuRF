// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The explicit wave sum on the GPU (wave_sum.hpp): one thread per point or grid node
 * that loops over the waves in list order, and a single-block moment reduction.
 */
#include <math_constants.h>

#include <algorithm>

#include "components/wave_sum.hpp"
#include "spectrum/spectral_moments.hpp"

namespace curf::ocean_surface {
  namespace {

    constexpr int kThreadsPerBlock = 256;
    constexpr std::int64_t kMaxBlocks = 65535;  // grid-stride loops cover the rest

    unsigned int block_count(std::int64_t thread_count) {
      return static_cast<unsigned int>(
          std::min((thread_count + kThreadsPerBlock - 1) / kThreadsPerBlock, kMaxBlocks));
    }

    __device__ std::int64_t grid_stride() {
      return static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    }

    __device__ std::int64_t thread_slot() {
      return static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    }

    // The FP64 sums of every field at one point: elevation (with the mean level), slope x and
    // y, u, v, w and the velocity divergence.
    struct FieldSums {
      double value[7];
    };

    __device__ FieldSums
    field_sums(const WaveList& waves, double x_m, double y_m, double t_s, double k_max_rad_m) {
      FieldSums sums{};
      for (std::int64_t j = 0; j < waves.count; ++j) {
        const WaveRow wave = waves.rows[j];
        if (!(wave.k_rad_m < k_max_rad_m)) continue;
        const double kx_rad_m = wave.k_rad_m * wave.direction_x;
        const double ky_rad_m = wave.k_rad_m * wave.direction_y;
        const double phase_rad =
            kx_rad_m * x_m + ky_rad_m * y_m - wave.omega_rad_s * t_s + wave.phase_rad;
        double sine = 0.0;
        double cosine = 0.0;
        sincos(phase_rad, &sine, &cosine);
        const double speed_mps = wave.amplitude_m * wave.omega_rad_s;
        sums.value[0] += wave.amplitude_m * cosine;
        sums.value[1] -= wave.amplitude_m * kx_rad_m * sine;
        sums.value[2] -= wave.amplitude_m * ky_rad_m * sine;
        sums.value[3] += speed_mps * cosine * wave.direction_x;
        sums.value[4] += speed_mps * cosine * wave.direction_y;
        sums.value[5] += speed_mps * sine;
        sums.value[6] -= speed_mps * wave.k_rad_m * sine;
      }
      sums.value[0] = waves.mean_level_m + sums.value[0];
      return sums;
    }

    // The columns of the fields of `fields` (ascending bit order) from the sums.
    __device__ void write_columns(const FieldSums& sums, std::uint32_t fields, float* row) {
      int column = 0;
      if (fields & kEnvElevation) row[column++] = static_cast<float>(sums.value[0]);
      if (fields & kEnvSlope) {
        row[column++] = static_cast<float>(sums.value[1]);
        row[column++] = static_cast<float>(sums.value[2]);
      }
      if (fields & kEnvOrbitalVelocity) {
        row[column++] = static_cast<float>(sums.value[3]);
        row[column++] = static_cast<float>(sums.value[4]);
        row[column++] = static_cast<float>(sums.value[5]);
      }
      if (fields & kEnvDisplacement) {
        row[column++] = 0.0f;
        row[column++] = 0.0f;
      }
      if (fields & kEnvJacobian) row[column++] = 1.0f;
      if (fields & kEnvVelocityDivergence) row[column++] = static_cast<float>(sums.value[6]);
    }

    __global__ void sample_kernel(WaveList waves,
                                  std::uint32_t fields,
                                  int columns,
                                  const double* positions_xy_m,
                                  const double* absolute_times_s,
                                  const std::uint32_t* time_index,
                                  std::int64_t point_count,
                                  std::int32_t time_count,
                                  double k_max_rad_m,
                                  float* out) {
      for (std::int64_t point = thread_slot(); point < point_count; point += grid_stride()) {
        float* row = out + point * columns;
        const double x_m = positions_xy_m[2 * point];
        const double y_m = positions_xy_m[2 * point + 1];
        const std::uint32_t index = time_index[point];
        const bool valid = ::isfinite(x_m) && ::isfinite(y_m) &&
                           index < static_cast<std::uint32_t>(time_count) &&
                           ::isfinite(absolute_times_s[index]);
        if (!valid) {
          for (int column = 0; column < columns; ++column) row[column] = CUDART_NAN_F;
          continue;
        }
        write_columns(field_sums(waves, x_m, y_m, absolute_times_s[index], k_max_rad_m),
                      fields,
                      row);
      }
    }

    __global__ void grid_kernel(WaveList waves,
                                std::uint32_t field,
                                int columns,
                                GridSpec grid,
                                double t_s,
                                float* out) {
      const std::int64_t node_count = static_cast<std::int64_t>(grid.nx) * grid.ny;
      for (std::int64_t node = thread_slot(); node < node_count; node += grid_stride()) {
        const std::int64_t ix = node % grid.nx;
        const std::int64_t iy = node / grid.nx;
        const double x_m = grid.origin[0] + static_cast<double>(ix) * grid.spacing[0];
        const double y_m = grid.origin[1] + static_cast<double>(iy) * grid.spacing[1];
        write_columns(field_sums(waves, x_m, y_m, t_s, CUDART_INF), field, out + node * columns);
      }
    }

    __global__ void moments_kernel(WaveList waves,
                                   double reference_x,
                                   double reference_y,
                                   double k_lo_rad_m,
                                   double k_hi_rad_m,
                                   double* out) {
      __shared__ double partial[kSpectralMomentCount][kThreadsPerBlock];
      double sums[kSpectralMomentCount] = {};
      for (std::int64_t j = threadIdx.x; j < waves.count; j += kThreadsPerBlock) {
        const WaveRow wave = waves.rows[j];
        if (!(wave.k_rad_m >= k_lo_rad_m && wave.k_rad_m < k_hi_rad_m)) continue;
        const double variance_m2 = 0.5 * wave.amplitude_m * wave.amplitude_m;
        const double along = wave.direction_x * reference_x + wave.direction_y * reference_y;
        const double across = reference_x * wave.direction_y - reference_y * wave.direction_x;
        const double k_squared = wave.k_rad_m * wave.k_rad_m;
        const double omega_squared = wave.omega_rad_s * wave.omega_rad_s;
        sums[0] += variance_m2 * k_squared * along * along;
        sums[1] += variance_m2 * k_squared * across * across;
        sums[2] += variance_m2 * omega_squared * along * along;
        sums[3] += variance_m2 * omega_squared * across * across;
        sums[4] += variance_m2 * omega_squared;
        sums[5] += variance_m2;
      }
      for (int moment = 0; moment < kSpectralMomentCount; ++moment)
        partial[moment][threadIdx.x] = sums[moment];
      __syncthreads();
      for (int width = kThreadsPerBlock / 2; width > 0; width /= 2) {
        if (static_cast<int>(threadIdx.x) < width)
          for (int moment = 0; moment < kSpectralMomentCount; ++moment)
            partial[moment][threadIdx.x] += partial[moment][threadIdx.x + width];
        __syncthreads();
      }
      if (threadIdx.x < kSpectralMomentCount) out[threadIdx.x] = partial[threadIdx.x][0];
    }

    int field_columns(std::uint32_t field) noexcept {
      switch (field) {
        case kEnvElevation:
        case kEnvJacobian:
        case kEnvVelocityDivergence:
          return 1;
        case kEnvSlope:
        case kEnvDisplacement:
          return 2;
        case kEnvOrbitalVelocity:
          return 3;
        default:
          return 0;
      }
    }

  }  // namespace

  int wave_sum_columns(std::uint32_t fields) noexcept {
    int columns = 0;
    for (std::uint32_t bit = 1; bit != 0 && bit <= kWaveSumFields; bit <<= 1)
      if (fields & bit) columns += field_columns(bit);
    return columns;
  }

  Status launch_wave_sample(const WaveList& waves,
                            std::uint32_t fields,
                            const double* positions_xy_m,
                            const double* absolute_times_s,
                            const std::uint32_t* time_index,
                            std::int64_t point_count,
                            std::int32_t time_count,
                            double k_max_rad_m,
                            float* out,
                            cudaStream_t stream) {
    if (point_count > 0)
      sample_kernel<<<block_count(point_count), kThreadsPerBlock, 0, stream>>>(
          waves,
          fields,
          wave_sum_columns(fields),
          positions_xy_m,
          absolute_times_s,
          time_index,
          point_count,
          time_count,
          k_max_rad_m,
          out);
    return cuda_status(cudaGetLastError());
  }

  Status launch_wave_grid(const WaveList& waves,
                          EnvField field,
                          const GridSpec& grid,
                          double t_s,
                          float* out,
                          cudaStream_t stream) {
    const std::int64_t node_count = static_cast<std::int64_t>(grid.nx) * grid.ny;
    const std::uint32_t bit = static_cast<std::uint32_t>(field);
    if (node_count > 0)
      grid_kernel<<<block_count(node_count), kThreadsPerBlock, 0, stream>>>(waves,
                                                                            bit,
                                                                            field_columns(bit),
                                                                            grid,
                                                                            t_s,
                                                                            out);
    return cuda_status(cudaGetLastError());
  }

  Status launch_wave_moments(const WaveList& waves,
                             const double (&reference)[2],
                             double k_lo_rad_m,
                             double k_hi_rad_m,
                             double* out,
                             cudaStream_t stream) {
    moments_kernel<<<1, kThreadsPerBlock, 0, stream>>>(waves,
                                                       reference[0],
                                                       reference[1],
                                                       k_lo_rad_m,
                                                       k_hi_rad_m,
                                                       out);
    return cuda_status(cudaGetLastError());
  }

}  // namespace curf::ocean_surface
