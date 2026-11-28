// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The terrain's radar materials at points (ISurfaceReflectivity): one FP64 kernel, every
 * layer read from the nearest cell, so each layer cell has one material.
 */
#include <algorithm>
#include <cstddef>

#include "model/surface_sampling.hpp"
#include "physics/surface_models.cuh"
#include "physics/terrain_ids.hpp"

namespace curf::terrain {
  namespace {
    constexpr int kThreads = 256;
    constexpr std::int64_t kMaximumBlocks = 65535;

    // Dry asphalt on roads: ITU-R P.2040 a = 5.0, b = 0, c = 0.0534 S/m, d = 0.
    constexpr double kAsphaltPermittivity = 5.0;
    constexpr double kAsphaltConductivity_s_per_m = 0.0534;
    // Fresh water's sub-grid rms height, an SDK design value.
    constexpr double kWaterRmsHeight_m = 0.001;

    // The cell holding position s (in cells from the rectangle's edge, in [0, n]), as
    // sample()'s nearest-cell reads.
    __device__ int nearest_cell(double s, int n) {
      return min(max(static_cast<int>(floor(s)), 0), n - 1);
    }

    __global__ void reflectivity_kernel(LayerViews layers,
                                        const float* points,
                                        const double* anchor,
                                        std::int64_t count,
                                        double frequency_hz,
                                        double* out) {
      const bool anchor_finite = isfinite(anchor[0]) && isfinite(anchor[1]) && isfinite(anchor[2]);
      const LayerGrid& grid = layers.grid;
      const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      for (std::int64_t point = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           point < count;
           point += stride) {
        double* row = out + 3 * point;
        row[0] = row[1] = row[2] = __longlong_as_double(0x7ff8000000000000LL);
        const float* relative = points + 3 * point;
        if (!anchor_finite || !isfinite(relative[0]) || !isfinite(relative[1]) ||
            !isfinite(relative[2]))
          continue;
        // The anchor first, then the offset: the order of sample().
        const double x_m = (anchor[0]) + static_cast<double>(relative[0]);
        const double y_m = (anchor[1]) + static_cast<double>(relative[1]);
        const double x0_m = grid.origin_m[0], y0_m = grid.origin_m[1];
        if (!(x_m >= x0_m && x_m <= x0_m + grid.nx * grid.spacing_m && y_m >= y0_m &&
              y_m <= y0_m + grid.ny * grid.spacing_m))
          continue;
        const std::size_t cell =
            static_cast<std::size_t>(nearest_cell((y_m - y0_m) / grid.spacing_m, grid.ny)) *
                static_cast<std::size_t>(grid.nx) +
            static_cast<std::size_t>(nearest_cell((x_m - x0_m) / grid.spacing_m, grid.nx));
        const std::uint8_t land = layers.land_cover[cell];
        const double rms_m = static_cast<double>(layers.soil_rms_height[cell]);
        if (land == id_of(LandClass::water)) {
          const models::Complex64 eps = models::debye_water_permittivity(frequency_hz);
          row[0] = eps.re;
          row[1] = -eps.im;
          row[2] = kWaterRmsHeight_m;
        } else if (land == id_of(LandClass::road)) {
          row[0] = kAsphaltPermittivity;
          row[1] = -(kAsphaltConductivity_s_per_m /
                     (2.0 * kPi * models::kVacuumPermittivity_f_per_m * frequency_hz));
          row[2] = rms_m;
        } else if (land < id_of(LandClass::water)) {
          // Bare soil, grass, crop, shrub and forest (the soil under a crown).
          const models::Complex64 eps =
              models::dobson_permittivity(static_cast<double>(layers.soil_moisture[cell]),
                                          frequency_hz);
          row[0] = eps.re;
          row[1] = -eps.im;
          row[2] = rms_m;
        }
      }
    }
  }  // namespace

  Status launch_reflectivity(const LayerViews& layers,
                             const float* points,
                             const double* anchor,
                             std::int64_t point_count,
                             double frequency_hz,
                             double* out,
                             cudaStream_t stream) noexcept {
    const int blocks = static_cast<int>(
        std::min<std::int64_t>((point_count + kThreads - 1) / kThreads, kMaximumBlocks));
    reflectivity_kernel<<<blocks, kThreads, 0, stream>>>(layers,
                                                         points,
                                                         anchor,
                                                         point_count,
                                                         frequency_hz,
                                                         out);
    return cuda_status(cudaGetLastError());
  }
}  // namespace curf::terrain
