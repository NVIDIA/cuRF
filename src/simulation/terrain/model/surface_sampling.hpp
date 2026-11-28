// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Device evaluation of the terrain fields at points (sample) and on regular grids
 * (grid). One kernel per call, no allocation or host copy, so sample() can be captured in a
 * CUDA graph. The callers check every argument's metadata first.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/simulation/interfaces.hpp>

#include "layers/layer_views.hpp"

namespace curf::terrain {
  // The fields the terrain provides, each with its column count k.
  inline constexpr std::uint32_t kTerrainFields = kEnvElevation | kEnvSlope | kEnvWetness |
                                                  kEnvLandCover | kEnvCanopy | kEnvSoilRoughness |
                                                  kEnvRowDirection;

  // k of one provided field bit; 0 for any other value.
  constexpr int field_components(std::uint32_t field) noexcept {
    switch (field) {
      case kEnvSlope:
      case kEnvSoilRoughness:
        return 2;
      case kEnvCanopy:
        return 4;
      case kEnvElevation:
      case kEnvWetness:
      case kEnvLandCover:
      case kEnvRowDirection:
        return 1;
      default:
        return 0;
    }
  }

  // K of a mask of provided fields: the sum of their k.
  constexpr int column_count(std::uint32_t fields) noexcept {
    int columns = 0;
    for (int bit = 0; bit < 32; ++bit) columns += field_components(fields & (1u << bit));
    return columns;
  }

  struct SampleInputs {
    const float* points;              // [N, 3], relative to the anchor; z unused but finite
    const double* anchor;             // [3]
    const double* times_s;            // [M]
    const std::uint32_t* time_index;  // [N]
    std::int64_t point_count;         // N > 0
    std::int64_t time_count;          // M > 0
  };

  /**
   * out [N, K] row-major, K = column_count(fields), the fields in ascending bit order. A row is
   * NaN when the point is outside the closed layer rectangle, a point coordinate or an anchor
   * part is nonfinite, its time index is >= M or its time is nonfinite; the time never
   * changes a value (the terrain is static).
   */
  Status launch_sample(const LayerViews& layers,
                       const SampleInputs& inputs,
                       std::uint32_t fields,
                       float* out,
                       cudaStream_t stream) noexcept;

  // The materials of N points at frequency_hz into out [N, 3] (FP64: Re eps, Im eps,
  // sigma_h_m), every layer read from the nearest cell (model/surface_reflectivity.cu,
  // TerrainSurfaceModel::reflectivity). The callers check the metadata first; N > 0.
  Status launch_reflectivity(const LayerViews& layers,
                             const float* points,
                             const double* anchor,
                             std::int64_t point_count,
                             double frequency_hz,
                             double* out,
                             cudaStream_t stream) noexcept;

  // out [ny, nx, k] for one provided field at origin + (i spacing[0], j spacing[1]).
  Status launch_grid(const LayerViews& layers,
                     const GridSpec& grid_spec,
                     std::uint32_t field,
                     float* out,
                     cudaStream_t stream) noexcept;
}  // namespace curf::terrain
