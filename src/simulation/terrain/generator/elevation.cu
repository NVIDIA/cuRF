// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The spectral height field scaled to the exact elevation range.
 */
#include "generator/elevation.hpp"
#include "generator/raster_ops.cuh"
#include "generator/spectral_field.hpp"

namespace curf::terrain {
  namespace {
    constexpr std::uint64_t kElevationStage = 0x610eb34c01415a9aULL;

    // Exact minimum and maximum of the field as order-preserving keys (order-independent).
    __global__ void range_kernel(const float* field,
                                 std::int32_t nx,
                                 std::int32_t ny,
                                 std::int64_t stride,
                                 unsigned long long* range) {
      __shared__ unsigned int low;
      __shared__ unsigned int high;
      if (threadIdx.x == 0) {
        low = 0xffffffffu;
        high = 0u;
      }
      __syncthreads();
      const std::size_t cells = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
      unsigned int local_low = 0xffffffffu;
      unsigned int local_high = 0u;
      for (std::size_t cell = raster::first_index(); cell < cells; cell += raster::index_stride()) {
        const std::size_t j = cell / static_cast<std::size_t>(nx);
        const std::size_t i = cell - j * static_cast<std::size_t>(nx);
        const unsigned int key =
            raster::ordered_bits(field[j * static_cast<std::size_t>(stride) + i]);
        local_low = key < local_low ? key : local_low;
        local_high = key > local_high ? key : local_high;
      }
      atomicMin(&low, local_low);
      atomicMax(&high, local_high);
      __syncthreads();
      if (threadIdx.x == 0) {
        atomicMin(&range[0], static_cast<unsigned long long>(low));
        atomicMax(&range[1], static_cast<unsigned long long>(high));
      }
    }

    // h = R (v - min) / (max - min) - R/2 in FP64: the extremes map to -R/2 and R/2 exactly.
    __global__ void scale_kernel(const float* field,
                                 std::int32_t nx,
                                 std::int32_t ny,
                                 std::int64_t stride,
                                 double low,
                                 double high,
                                 double range_m,
                                 float* elevation) {
      const std::size_t cells = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
      const double span = high - low;
      for (std::size_t cell = raster::first_index(); cell < cells; cell += raster::index_stride()) {
        const std::size_t j = cell / static_cast<std::size_t>(nx);
        const std::size_t i = cell - j * static_cast<std::size_t>(nx);
        const double value = field[j * static_cast<std::size_t>(stride) + i];
        const double t = span > 0.0 ? (value - low) / span : 0.5;
        elevation[cell] = static_cast<float>(range_m * t - 0.5 * range_m);
      }
    }
  }  // namespace

  Status generate_elevation(const SurfaceParams& params,
                            LayerSet& layers,
                            const GenerationContext& context) noexcept {
    if (layers.layer_imported(LayerId::elevation)) return success();
    const LayerGrid& grid = layers.grid();
    SpectralField field(context);
    Status status = field.create(grid);
    if (is_ok(status))
      status = field.synthesize_power_law(raster::stage_key(params.seed, kElevationStage),
                                          params.terrain.roughness,
                                          params.terrain.rolloff_length_m);
    raster::Workspace workspace(context);
    if (is_ok(status)) status = workspace.allocate();
    if (!is_ok(status)) return status;

    unsigned long long* range = workspace.histogram();
    const unsigned long long initial[2] = {0xffffffffull, 0ull};
    status = cuda_status(
        cudaMemcpyAsync(range, initial, sizeof(initial), cudaMemcpyHostToDevice, context.stream));
    if (is_ok(status)) {
      range_kernel<<<raster::blocks_for(grid.cell_count()), raster::kThreads, 0, context.stream>>>(
          field.data(),
          grid.nx,
          grid.ny,
          field.stride(),
          range);
      status = launch_status();
    }
    unsigned long long host[2] = {0, 0};
    if (is_ok(status))
      status = cuda_status(
          cudaMemcpyAsync(host, range, sizeof(host), cudaMemcpyDeviceToHost, context.stream));
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(context.stream));
    if (!is_ok(status)) return status;
    const double low = raster::from_ordered_bits(static_cast<std::uint32_t>(host[0]));
    const double high = raster::from_ordered_bits(static_cast<std::uint32_t>(host[1]));
    scale_kernel<<<raster::blocks_for(grid.cell_count()), raster::kThreads, 0, context.stream>>>(
        field.data(),
        grid.nx,
        grid.ny,
        field.stride(),
        low,
        high,
        params.terrain.elevation_range_m,
        layers.f32(LayerId::elevation));
    return launch_status();
  }
}  // namespace curf::terrain
