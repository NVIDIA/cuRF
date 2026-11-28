// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Terrain field kernels. Positions and weights are
 * FP64, so a point at a cell center returns the stored value exactly. Bilinear reads clamp the
 * stencil to the grid (the edge value extends over the half-cell border band); slope is the
 * bilinear interpolation of the cell-centered central differences, one-sided on border cells.
 */
#include <algorithm>
#include <cstddef>

#include "model/surface_sampling.hpp"

namespace curf::terrain {
  namespace {
    constexpr int kThreads = 256;
    constexpr std::int64_t kMaximumBlocks = 65535;

    __device__ float quiet_nan() { return __int_as_float(0x7fc00000); }

    // Bilinear stencil cells (i0, i1) x (j0, j1) with weights tx, ty, and the nearest cell.
    struct Stencil {
      int i0, i1, j0, j1;
      double tx, ty;
      int nearest_i, nearest_j;
    };

    // s is the position in cells from the rectangle's edge, in [0, n].
    __device__ void axis_stencil(double s, int n, int& low, int& high, double& t, int& nearest) {
      const double u = fmin(fmax(s - 0.5, 0.0), static_cast<double>(n - 1));
      low = min(static_cast<int>(floor(u)), max(n - 2, 0));
      high = min(low + 1, n - 1);
      t = u - static_cast<double>(low);
      nearest = min(max(static_cast<int>(floor(s)), 0), n - 1);
    }

    __device__ std::size_t cell(const LayerGrid& grid, int i, int j) {
      return static_cast<std::size_t>(j) * static_cast<std::size_t>(grid.nx) +
             static_cast<std::size_t>(i);
    }

    __device__ double lerp2(double v00, double v10, double v01, double v11, double tx, double ty) {
      return (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11);
    }

    __device__ float bilinear(const float* layer, const LayerGrid& grid, const Stencil& s) {
      return static_cast<float>(lerp2(layer[cell(grid, s.i0, s.j0)],
                                      layer[cell(grid, s.i1, s.j0)],
                                      layer[cell(grid, s.i0, s.j1)],
                                      layer[cell(grid, s.i1, s.j1)],
                                      s.tx,
                                      s.ty));
    }

    // Central difference of the elevation at cell (i, j) along x (axis 0) or y (axis 1),
    // one-sided on the border; 0 along an axis of one cell.
    __device__ double cell_gradient(const float* elevation,
                                    const LayerGrid& grid,
                                    int i,
                                    int j,
                                    int axis) {
      if (axis == 0) {
        const int low = max(i - 1, 0);
        const int high = min(i + 1, grid.nx - 1);
        if (high == low) return 0.0;
        return (static_cast<double>(elevation[cell(grid, high, j)]) -
                static_cast<double>(elevation[cell(grid, low, j)])) /
               (static_cast<double>(high - low) * grid.spacing_m);
      }
      const int low = max(j - 1, 0);
      const int high = min(j + 1, grid.ny - 1);
      if (high == low) return 0.0;
      return (static_cast<double>(elevation[cell(grid, i, high)]) -
              static_cast<double>(elevation[cell(grid, i, low)])) /
             (static_cast<double>(high - low) * grid.spacing_m);
    }

    __device__ float slope(const LayerViews& layers, const Stencil& s, int axis) {
      const LayerGrid& grid = layers.grid;
      const float* elevation = layers.elevation;
      return static_cast<float>(lerp2(cell_gradient(elevation, grid, s.i0, s.j0, axis),
                                      cell_gradient(elevation, grid, s.i1, s.j0, axis),
                                      cell_gradient(elevation, grid, s.i0, s.j1, axis),
                                      cell_gradient(elevation, grid, s.i1, s.j1, axis),
                                      s.tx,
                                      s.ty));
    }

    __device__ void fill_nan(float* row, int columns) {
      for (int column = 0; column < columns; ++column) row[column] = quiet_nan();
    }

    // The requested fields at scene position (x_m, y_m) into row[0, columns).
    __device__ void evaluate(const LayerViews& layers,
                             double x_m,
                             double y_m,
                             std::uint32_t fields,
                             int columns,
                             float* row) {
      const LayerGrid& grid = layers.grid;
      const double x0_m = grid.origin_m[0];
      const double y0_m = grid.origin_m[1];
      const bool inside = x_m >= x0_m && x_m <= x0_m + grid.nx * grid.spacing_m && y_m >= y0_m &&
                          y_m <= y0_m + grid.ny * grid.spacing_m;
      if (!inside) {
        fill_nan(row, columns);
        return;
      }

      Stencil s{};
      axis_stencil((x_m - x0_m) / grid.spacing_m, grid.nx, s.i0, s.i1, s.tx, s.nearest_i);
      axis_stencil((y_m - y0_m) / grid.spacing_m, grid.ny, s.j0, s.j1, s.ty, s.nearest_j);
      const std::size_t nearest = cell(grid, s.nearest_i, s.nearest_j);

      int column = 0;
      if ((fields & kEnvElevation) != 0) row[column++] = bilinear(layers.elevation, grid, s);
      if ((fields & kEnvSlope) != 0) {
        row[column++] = slope(layers, s, 0);
        row[column++] = slope(layers, s, 1);
      }
      if ((fields & kEnvWetness) != 0) row[column++] = bilinear(layers.soil_moisture, grid, s);
      if ((fields & kEnvLandCover) != 0)
        row[column++] = static_cast<float>(layers.land_cover[nearest]);
      if ((fields & kEnvCanopy) != 0) {
        // Top and base interpolate only within one template, else take the nearest cell.
        const std::uint8_t* templates = layers.canopy_template;
        const std::uint8_t first = templates[cell(grid, s.i0, s.j0)];
        const bool one_template = templates[cell(grid, s.i1, s.j0)] == first &&
                                  templates[cell(grid, s.i0, s.j1)] == first &&
                                  templates[cell(grid, s.i1, s.j1)] == first;
        row[column++] =
            one_template ? bilinear(layers.canopy_top, grid, s) : layers.canopy_top[nearest];
        row[column++] =
            one_template ? bilinear(layers.canopy_base, grid, s) : layers.canopy_base[nearest];
        row[column++] = bilinear(layers.canopy_density, grid, s);
        const std::uint8_t id = templates[nearest];
        row[column++] = id == kNoTemplate ? -1.0f : static_cast<float>(id);
      }
      if ((fields & kEnvSoilRoughness) != 0) {
        row[column++] = bilinear(layers.soil_rms_height, grid, s);
        row[column++] = bilinear(layers.soil_correlation_length, grid, s);
      }
      if ((fields & kEnvRowDirection) != 0) row[column++] = layers.row_direction[nearest];
    }

    __global__ void sample_kernel(LayerViews layers,
                                  SampleInputs inputs,
                                  std::uint32_t fields,
                                  int columns,
                                  float* out) {
      const double* anchor = inputs.anchor;
      const bool anchor_finite = isfinite(anchor[0]) && isfinite(anchor[1]) && isfinite(anchor[2]);
      const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      for (std::int64_t point = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           point < inputs.point_count;
           point += stride) {
        float* row = out + point * columns;
        const float* relative = inputs.points + 3 * point;
        const std::uint32_t time_index = inputs.time_index[point];
        const bool valid = anchor_finite && isfinite(relative[0]) && isfinite(relative[1]) &&
                           isfinite(relative[2]) && time_index < inputs.time_count &&
                           isfinite(inputs.times_s[time_index]);
        if (!valid) {
          fill_nan(row, columns);
          continue;
        }
        // The anchor first, then the offset: the order of the FP64 reference.
        const double x_m = (anchor[0]) + static_cast<double>(relative[0]);
        const double y_m = (anchor[1]) + static_cast<double>(relative[1]);
        evaluate(layers, x_m, y_m, fields, columns, row);
      }
    }

    __global__ void grid_kernel(LayerViews layers,
                                GridSpec spec,
                                std::uint32_t field,
                                int columns,
                                float* out) {
      const std::int64_t node_count = static_cast<std::int64_t>(spec.nx) * spec.ny;
      const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      for (std::int64_t node = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           node < node_count;
           node += stride) {
        const int i = static_cast<int>(node % spec.nx);
        const int j = static_cast<int>(node / spec.nx);
        const double x_m = spec.origin[0] + i * spec.spacing[0];
        const double y_m = spec.origin[1] + j * spec.spacing[1];
        evaluate(layers, x_m, y_m, field, columns, out + node * columns);
      }
    }

    int block_count(std::int64_t items) {
      return static_cast<int>(
          std::clamp<std::int64_t>((items + kThreads - 1) / kThreads, 1, kMaximumBlocks));
    }
  }  // namespace

  Status launch_sample(const LayerViews& layers,
                       const SampleInputs& inputs,
                       std::uint32_t fields,
                       float* out,
                       cudaStream_t stream) noexcept {
    const int blocks = block_count(inputs.point_count);
    const int columns = column_count(fields);
    sample_kernel<<<blocks, kThreads, 0, stream>>>(layers, inputs, fields, columns, out);
    return cuda_status(cudaGetLastError());
  }

  Status launch_grid(const LayerViews& layers,
                     const GridSpec& grid_spec,
                     std::uint32_t field,
                     float* out,
                     cudaStream_t stream) noexcept {
    grid_kernel<<<block_count(static_cast<std::int64_t>(grid_spec.nx) * grid_spec.ny),
                  kThreads,
                  0,
                  stream>>>(layers, grid_spec, field, field_components(field), out);
    return cuda_status(cudaGetLastError());
  }
}  // namespace curf::terrain
