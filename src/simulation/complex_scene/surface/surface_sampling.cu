// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Device kernels of the surface patches (see surface_sampling.hpp).
 */
#include <algorithm>
#include <cstddef>

#include "surface/surface_sampling.hpp"

namespace curf::complex_scene {
  namespace {
    constexpr unsigned kThreads = 256;

    unsigned blocks_for(unsigned long long count) {
      return static_cast<unsigned>((count + kThreads - 1) / kThreads);
    }

    __device__ double label_offset_m(std::int32_t first,
                                     std::uint32_t step,
                                     std::int32_t center,
                                     double spacing_m) {
      return double(first + std::int32_t(step) - center) * spacing_m;
    }

    __global__ void sample_points_kernel(PatchLattice patch,
                                         unsigned long long vertex_count,
                                         std::uint32_t key_count,
                                         float* points,
                                         std::uint32_t* time_index) {
      const unsigned long long index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= vertex_count * key_count) return;
      const unsigned long long vertex = index % vertex_count;
      const std::uint32_t a = static_cast<std::uint32_t>(vertex % (patch.nx + 1ull));
      const std::uint32_t b = static_cast<std::uint32_t>(vertex / (patch.nx + 1ull));
      points[3 * index] =
          static_cast<float>(label_offset_m(patch.i0, a, patch.center_i, patch.spacing_m));
      points[3 * index + 1] =
          static_cast<float>(label_offset_m(patch.j0, b, patch.center_j, patch.spacing_m));
      points[3 * index + 2] = 0.0f;
      time_index[index] = static_cast<std::uint32_t>(index / vertex_count);
    }

    __device__ double interpolated(const float* first,
                                   const float* second,
                                   int column,
                                   double weight) {
      return (1.0 - weight) * double(first[column]) + weight * double(second[column]);
    }

    __global__ void row_vertices_kernel(PatchLattice patch,
                                        unsigned long long vertex_count,
                                        const float* samples,
                                        SurfaceSampleColumns columns,
                                        std::uint32_t first_key,
                                        std::uint32_t second_key,
                                        double weight,
                                        double* vertices_m,
                                        float* velocities_m_s,
                                        float* films) {
      const unsigned long long vertex = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (vertex >= vertex_count) return;
      const float* first = samples + (first_key * vertex_count + vertex) * columns.width;
      const float* second = samples + (second_key * vertex_count + vertex) * columns.width;
      const std::uint32_t a = static_cast<std::uint32_t>(vertex % (patch.nx + 1ull));
      const std::uint32_t b = static_cast<std::uint32_t>(vertex / (patch.nx + 1ull));
      double x_m = label_offset_m(patch.i0, a, patch.center_i, patch.spacing_m);
      double y_m = label_offset_m(patch.j0, b, patch.center_j, patch.spacing_m);
      if (columns.displacement >= 0) {
        x_m += interpolated(first, second, columns.displacement, weight);
        y_m += interpolated(first, second, columns.displacement + 1, weight);
      }
      vertices_m[3 * vertex] = x_m;
      vertices_m[3 * vertex + 1] = y_m;
      // Relative to the patch's reference height (x - 0.0 is x for a spectral surface).
      vertices_m[3 * vertex + 2] = interpolated(first, second, 0, weight) - patch.reference_m;
      for (int axis = 0; axis < 3; ++axis)
        velocities_m_s[3 * vertex + axis] =
            columns.velocity >= 0
                ? static_cast<float>(interpolated(first, second, columns.velocity + axis, weight))
                : 0.0f;
      if (films == nullptr) return;
      const std::int32_t film_columns[3] = {columns.elasticity,
                                            columns.bubble_fraction,
                                            columns.foam_coverage};
      for (int field = 0; field < 3; ++field)
        films[3 * vertex + field] =
            film_columns[field] < 0
                ? 0.0f
                : static_cast<float>(interpolated(first, second, film_columns[field], weight));
    }

    // A vertex of one key's samples: its label offset plus displacement, absolute elevation.
    __device__ void sampled_vertex(const PatchLattice& patch,
                                   const float* samples,
                                   const SurfaceSampleColumns& columns,
                                   std::uint32_t a,
                                   std::uint32_t b,
                                   double (&vertex_m)[3]) {
      const float* sample = samples + (std::size_t(b) * (patch.nx + 1ull) + a) * columns.width;
      vertex_m[0] = label_offset_m(patch.i0, a, patch.center_i, patch.spacing_m);
      vertex_m[1] = label_offset_m(patch.j0, b, patch.center_j, patch.spacing_m);
      if (columns.displacement >= 0) {
        vertex_m[0] += double(sample[columns.displacement]);
        vertex_m[1] += double(sample[columns.displacement + 1]);
      }
      vertex_m[2] = double(sample[0]);
    }

    // The gradient magnitude of the plane through three points: |n_xy| / |n_z|, n the normal.
    __device__ double plane_slope(const double (&p0)[3],
                                  const double (&p1)[3],
                                  const double (&p2)[3]) {
      const double u[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
      const double v[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
      const double nx = u[1] * v[2] - u[2] * v[1];
      const double ny = u[2] * v[0] - u[0] * v[2];
      const double nz = u[0] * v[1] - u[1] * v[0];
      return sqrt(nx * nx + ny * ny) / fabs(nz);
    }

    // The gradient (dz/dx, dz/dy) of the plane through three points: -(n_x, n_y) / n_z.
    __device__ void plane_gradient(const double (&p0)[3],
                                   const double (&p1)[3],
                                   const double (&p2)[3],
                                   double& gradient_x,
                                   double& gradient_y) {
      const double u[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
      const double v[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
      const double nx = u[1] * v[2] - u[2] * v[1];
      const double ny = u[2] * v[0] - u[0] * v[2];
      const double nz = u[0] * v[1] - u[1] * v[0];
      gradient_x = -nx / nz;
      gradient_y = -ny / nz;
    }

    // A vertex's label offset from the lattice rectangle's center: (2 a - nx) spacing / 2.
    __device__ double centered_m(std::uint32_t step, std::uint32_t count, double spacing_m) {
      return double(2 * std::int64_t(step) - std::int64_t(count)) * (0.5 * spacing_m);
    }

    // A fixed-order tree reduction of one value per thread (op: 0 min, 1 max, 2 sum) into
    // values[0].
    __device__ void reduce(double* values, int op) {
      const unsigned thread = threadIdx.x;
      __syncthreads();
      for (unsigned half = kThreads / 2; half > 0; half /= 2) {
        if (thread < half) {
          const double other = values[thread + half];
          values[thread] = op == 0   ? fmin(values[thread], other)
                           : op == 1 ? fmax(values[thread], other)
                                     : values[thread] + other;
        }
        __syncthreads();
      }
    }

    // One block: every thread strides over the vertices (range, nonfinite count, the plane's
    // sums) and the cells (slopes of both triangles, trace/surface_grid.hpp), then over both
    // again for the distances from the fitted plane, each followed by a fixed-order tree
    // reduction, so the result does not depend on scheduling. The plane is the exact least
    // squares on the full lattice: the label offsets sum to 0, so a = sum(dx z) / sum(dx^2)
    // and b likewise, sum(dx^2) = (ny + 1) (spacing / 2)^2 nx (nx + 1) (nx + 2) / 3.
    __global__ void patch_extent_kernel(PatchLattice patch,
                                        const float* samples,
                                        SurfaceSampleColumns columns,
                                        PatchExtent* out) {
      __shared__ double lowest[kThreads], highest[kThreads], slope[kThreads], nonfinite[kThreads];
      __shared__ double sum_z[kThreads], sum_xz[kThreads], sum_yz[kThreads];
      __shared__ double fit[3];
      const unsigned thread = threadIdx.x;
      double low = INFINITY, high = -INFINITY, steepest = 0.0, bad = 0.0;
      double z_sum = 0.0, xz_sum = 0.0, yz_sum = 0.0;
      const unsigned long long row = patch.nx + 1ull;
      const unsigned long long vertex_count = row * (patch.ny + 1ull);
      for (unsigned long long vertex = thread; vertex < vertex_count; vertex += kThreads) {
        const std::uint32_t a = static_cast<std::uint32_t>(vertex % row);
        const std::uint32_t b = static_cast<std::uint32_t>(vertex / row);
        double vertex_m[3];
        sampled_vertex(patch, samples, columns, a, b, vertex_m);
        if (!isfinite(vertex_m[0]) || !isfinite(vertex_m[1]) || !isfinite(vertex_m[2])) {
          bad += 1.0;
          continue;
        }
        low = fmin(low, vertex_m[2]);
        high = fmax(high, vertex_m[2]);
        z_sum += vertex_m[2];
        xz_sum += centered_m(a, patch.nx, patch.spacing_m) * vertex_m[2];
        yz_sum += centered_m(b, patch.ny, patch.spacing_m) * vertex_m[2];
      }
      const unsigned long long cell_count = std::size_t(patch.nx) * patch.ny;
      for (unsigned long long cell = thread; cell < cell_count; cell += kThreads) {
        const std::uint32_t i = static_cast<std::uint32_t>(cell % patch.nx);
        const std::uint32_t j = static_cast<std::uint32_t>(cell / patch.nx);
        double v00[3], v10[3], v11[3], v01[3];
        sampled_vertex(patch, samples, columns, i, j, v00);
        sampled_vertex(patch, samples, columns, i + 1, j, v10);
        sampled_vertex(patch, samples, columns, i + 1, j + 1, v11);
        sampled_vertex(patch, samples, columns, i, j + 1, v01);
        // fmax ignores the NaN of a cell with a nonfinite vertex (counted above).
        steepest = fmax(steepest, plane_slope(v00, v10, v11));
        steepest = fmax(steepest, plane_slope(v00, v11, v01));
      }
      lowest[thread] = low;
      highest[thread] = high;
      slope[thread] = steepest;
      nonfinite[thread] = bad;
      sum_z[thread] = z_sum;
      sum_xz[thread] = xz_sum;
      sum_yz[thread] = yz_sum;
      reduce(lowest, 0);
      reduce(highest, 1);
      reduce(slope, 1);
      reduce(nonfinite, 2);
      reduce(sum_z, 2);
      reduce(sum_xz, 2);
      reduce(sum_yz, 2);
      if (thread == 0) {
        const double nx = patch.nx, ny = patch.ny;
        const double quarter_m2 = 0.25 * patch.spacing_m * patch.spacing_m;
        const double xx_m2 = (ny + 1.0) * quarter_m2 * (nx * (nx + 1.0) * (nx + 2.0) / 3.0);
        const double yy_m2 = (nx + 1.0) * quarter_m2 * (ny * (ny + 1.0) * (ny + 2.0) / 3.0);
        fit[0] = sum_z[0] / (double(vertex_count) - nonfinite[0]);
        fit[1] = sum_xz[0] / xx_m2;
        fit[2] = sum_yz[0] / yy_m2;
      }
      __syncthreads();

      // The distances from the plane, at the vertices' positions (with displacement).
      const double mean_m = fit[0], a = fit[1], b = fit[2];
      double residual = 0.0, residual_slope = 0.0;
      for (unsigned long long vertex = thread; vertex < vertex_count; vertex += kThreads) {
        const std::uint32_t i = static_cast<std::uint32_t>(vertex % row);
        const std::uint32_t j = static_cast<std::uint32_t>(vertex / row);
        double vertex_m[3];
        sampled_vertex(patch, samples, columns, i, j, vertex_m);
        double dx = centered_m(i, patch.nx, patch.spacing_m);
        double dy = centered_m(j, patch.ny, patch.spacing_m);
        if (columns.displacement >= 0) {
          const float* sample = samples + (std::size_t(j) * row + i) * columns.width;
          dx += double(sample[columns.displacement]);
          dy += double(sample[columns.displacement + 1]);
        }
        residual = fmax(residual, fabs(vertex_m[2] - (mean_m + a * dx + b * dy)));
      }
      for (unsigned long long cell = thread; cell < cell_count; cell += kThreads) {
        const std::uint32_t i = static_cast<std::uint32_t>(cell % patch.nx);
        const std::uint32_t j = static_cast<std::uint32_t>(cell / patch.nx);
        double v00[3], v10[3], v11[3], v01[3];
        sampled_vertex(patch, samples, columns, i, j, v00);
        sampled_vertex(patch, samples, columns, i + 1, j, v10);
        sampled_vertex(patch, samples, columns, i + 1, j + 1, v11);
        sampled_vertex(patch, samples, columns, i, j + 1, v01);
        double gradient_x, gradient_y;
        plane_gradient(v00, v10, v11, gradient_x, gradient_y);
        residual_slope = fmax(residual_slope, hypot(gradient_x - a, gradient_y - b));
        plane_gradient(v00, v11, v01, gradient_x, gradient_y);
        residual_slope = fmax(residual_slope, hypot(gradient_x - a, gradient_y - b));
      }
      sum_z[thread] = residual;
      sum_xz[thread] = residual_slope;
      reduce(sum_z, 1);
      reduce(sum_xz, 1);
      if (thread == 0)
        *out = {lowest[0], highest[0], slope[0], nonfinite[0], mean_m, a, b, sum_z[0], sum_xz[0]};
    }

    // The horizon search's start point s (relative to the footprint's center).
    __device__ void horizon_start(const HorizonLine& line,
                                  std::uint64_t start,
                                  double& x_m,
                                  double& y_m) {
      const auto along = [](double low, double high, std::uint64_t step, std::uint32_t count) {
        return count > 1 ? low + (high - low) * (double(step) / double(count - 1)) : low;
      };
      const std::uint64_t edge_x = line.edge_points_x, edge_y = line.edge_points_y;
      if (start < 2 * edge_x) {
        x_m = along(line.x0, line.x1, start % edge_x, line.edge_points_x);
        y_m = start < edge_x ? line.y0 : line.y1;
      } else {
        const std::uint64_t index = start - 2 * edge_x;
        x_m = index < edge_y ? line.x0 : line.x1;
        y_m = along(line.y0, line.y1, index % edge_y, line.edge_points_y);
      }
    }

    // The chunk's point count: [first, first + count) clipped to the search (count 0: the rest).
    unsigned long long chunk_points(const HorizonLine& line) {
      const unsigned long long total =
          (2ull * line.edge_points_x + 2ull * line.edge_points_y) * line.steps;
      if (line.first >= total) return 0;
      const unsigned long long rest = total - line.first;
      return line.count == 0 ? rest : std::min<unsigned long long>(rest, line.count);
    }

    __global__ void horizon_points_kernel(HorizonLine line,
                                          unsigned long long count,
                                          float* points,
                                          std::uint32_t* time_index) {
      const unsigned long long index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      const unsigned long long point = line.first + index;
      double x_m, y_m;
      horizon_start(line, point / line.steps, x_m, y_m);
      const double d_m = double(point % line.steps + 1) * line.spacing_m;
      points[3 * index] = static_cast<float>(x_m + d_m * line.toward_x);
      points[3 * index + 1] = static_cast<float>(y_m + d_m * line.toward_y);
      points[3 * index + 2] = 0.0f;
      time_index[index] = 0;
    }

    // Floats as signed integers in the same order (finite values), for atomic min and max.
    __device__ int ordered_key(float value) {
      const int bits = __float_as_int(value);
      return bits >= 0 ? bits : bits ^ 0x7fffffff;
    }
    __device__ float ordered_value(int key) {
      return __int_as_float(key >= 0 ? key : key ^ 0x7fffffff);
    }

    __global__ void horizon_bounds_reset_kernel(int* keys) {
      keys[0] = keys[1] = 0x7fffffff;
      keys[2] = keys[3] = static_cast<int>(0x80000000u);
      keys[4] = 0;
    }

    __global__ void horizon_bounds_kernel(unsigned long long count,
                                          const float* points,
                                          const float* samples,
                                          std::uint32_t width,
                                          int* keys) {
      const unsigned long long index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      if (!isfinite(samples[index * width])) {
        keys[4] = 1;
        return;
      }
      atomicMin(&keys[0], ordered_key(points[3 * index]));
      atomicMin(&keys[1], ordered_key(points[3 * index + 1]));
      atomicMax(&keys[2], ordered_key(points[3 * index]));
      atomicMax(&keys[3], ordered_key(points[3 * index + 1]));
    }

    // The keys in place as HorizonBounds; an empty rectangle has x0 = +inf, x1 = -inf.
    __global__ void horizon_bounds_finish_kernel(int* keys) {
      const bool empty = keys[0] == 0x7fffffff;
      HorizonBounds bounds{};
      bounds.x0 = empty ? INFINITY : ordered_value(keys[0]);
      bounds.y0 = empty ? INFINITY : ordered_value(keys[1]);
      bounds.x1 = empty ? -INFINITY : ordered_value(keys[2]);
      bounds.y1 = empty ? -INFINITY : ordered_value(keys[3]);
      bounds.nonfinite = static_cast<std::uint32_t>(keys[4]);
      *reinterpret_cast<HorizonBounds*>(keys) = bounds;
    }

    __global__ void horizon_reach_kernel(HorizonLine line,
                                         unsigned long long count,
                                         const float* samples,
                                         std::uint32_t width,
                                         std::uint32_t* largest) {
      const unsigned long long index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      const std::uint32_t step = static_cast<std::uint32_t>((line.first + index) % line.steps + 1);
      const double d_m = double(step) * line.spacing_m;
      const double z_m = double(samples[index * width]);
      // Comparisons with NaN are false: a sample outside the surface never blocks.
      if (z_m > line.ground_m && z_m >= line.z_low_m + d_m * line.tan_grazing - line.step_rise_m)
        atomicMax(largest, step);
    }

    __global__ void cell_points_kernel(const std::uint32_t* cells,
                                       std::uint32_t count,
                                       std::int32_t box_i0,
                                       std::int32_t box_j0,
                                       std::uint32_t box_nx,
                                       std::int32_t center_i,
                                       std::int32_t center_j,
                                       double spacing_m,
                                       float* points) {
      const unsigned long long index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      const std::uint32_t cell = cells[index];
      const std::int32_t i = box_i0 + static_cast<std::int32_t>(cell % box_nx);
      const std::int32_t j = box_j0 + static_cast<std::int32_t>(cell / box_nx);
      points[3 * index] = static_cast<float>((double(i - center_i) + 0.5) * spacing_m);
      points[3 * index + 1] = static_cast<float>((double(j - center_j) + 0.5) * spacing_m);
      points[3 * index + 2] = 0.0f;
    }
  }  // namespace

  Status launch_surface_sample_points(const PatchLattice& patch,
                                      std::uint32_t key_count,
                                      float* points,
                                      std::uint32_t* time_index,
                                      cudaStream_t stream) noexcept {
    const unsigned long long vertex_count = (patch.nx + 1ull) * (patch.ny + 1ull);
    if (vertex_count * key_count == 0) return success();
    sample_points_kernel<<<blocks_for(vertex_count * key_count), kThreads, 0, stream>>>(
        patch,
        vertex_count,
        key_count,
        points,
        time_index);
    return launch_status();
  }

  Status launch_surface_row_vertices(const PatchLattice& patch,
                                     const float* samples,
                                     SurfaceSampleColumns columns,
                                     std::uint32_t first_key,
                                     std::uint32_t second_key,
                                     double weight,
                                     double* vertices_m,
                                     float* velocities_m_s,
                                     float* films,
                                     cudaStream_t stream) noexcept {
    const unsigned long long vertex_count = (patch.nx + 1ull) * (patch.ny + 1ull);
    if (vertex_count == 0) return success();
    row_vertices_kernel<<<blocks_for(vertex_count), kThreads, 0, stream>>>(patch,
                                                                           vertex_count,
                                                                           samples,
                                                                           columns,
                                                                           first_key,
                                                                           second_key,
                                                                           weight,
                                                                           vertices_m,
                                                                           velocities_m_s,
                                                                           films);
    return launch_status();
  }

  Status launch_surface_row_vertices(const PatchLattice& patch,
                                     const float* samples,
                                     SurfaceSampleColumns columns,
                                     std::uint32_t first_key,
                                     std::uint32_t second_key,
                                     double weight,
                                     double* vertices_m,
                                     float* velocities_m_s,
                                     cudaStream_t stream) noexcept {
    return launch_surface_row_vertices(patch,
                                       samples,
                                       columns,
                                       first_key,
                                       second_key,
                                       weight,
                                       vertices_m,
                                       velocities_m_s,
                                       nullptr,
                                       stream);
  }

  Status launch_surface_patch_extent(const PatchLattice& patch,
                                     const float* samples,
                                     SurfaceSampleColumns columns,
                                     PatchExtent* out,
                                     cudaStream_t stream) noexcept {
    patch_extent_kernel<<<1, kThreads, 0, stream>>>(patch, samples, columns, out);
    return launch_status();
  }

  Status launch_surface_horizon_points(const HorizonLine& line,
                                       float* points,
                                       std::uint32_t* time_index,
                                       cudaStream_t stream) noexcept {
    const unsigned long long count = chunk_points(line);
    if (count == 0) return success();
    horizon_points_kernel<<<blocks_for(count), kThreads, 0, stream>>>(line,
                                                                      count,
                                                                      points,
                                                                      time_index);
    return launch_status();
  }

  Status launch_surface_horizon_reach(const HorizonLine& line,
                                      const float* samples,
                                      std::uint32_t width,
                                      std::uint32_t* largest,
                                      cudaStream_t stream) noexcept {
    Status status = cuda_status(cudaMemsetAsync(largest, 0, sizeof(std::uint32_t), stream));
    const unsigned long long count = chunk_points(line);
    if (!is_ok(status) || count == 0) return status;
    horizon_reach_kernel<<<blocks_for(count), kThreads, 0, stream>>>(line,
                                                                     count,
                                                                     samples,
                                                                     width,
                                                                     largest);
    return launch_status();
  }

  Status launch_surface_horizon_bounds(const HorizonLine& line,
                                       const float* points,
                                       const float* samples,
                                       std::uint32_t width,
                                       HorizonBounds* bounds,
                                       cudaStream_t stream) noexcept {
    static_assert(sizeof(HorizonBounds) == 5 * sizeof(int));
    int* keys = reinterpret_cast<int*>(bounds);
    horizon_bounds_reset_kernel<<<1, 1, 0, stream>>>(keys);
    Status status = launch_status();
    const unsigned long long count = chunk_points(line);
    if (is_ok(status) && count > 0) {
      horizon_bounds_kernel<<<blocks_for(count), kThreads, 0, stream>>>(count,
                                                                        points,
                                                                        samples,
                                                                        width,
                                                                        keys);
      status = launch_status();
    }
    if (is_ok(status)) {
      horizon_bounds_finish_kernel<<<1, 1, 0, stream>>>(keys);
      status = launch_status();
    }
    return status;
  }

  Status launch_surface_cell_points(const std::uint32_t* cells,
                                    std::uint32_t count,
                                    std::int32_t box_i0,
                                    std::int32_t box_j0,
                                    std::uint32_t box_nx,
                                    std::int32_t center_i,
                                    std::int32_t center_j,
                                    double spacing_m,
                                    float* points,
                                    cudaStream_t stream) noexcept {
    if (count == 0) return success();
    cell_points_kernel<<<blocks_for(count), kThreads, 0, stream>>>(cells,
                                                                   count,
                                                                   box_i0,
                                                                   box_j0,
                                                                   box_nx,
                                                                   center_i,
                                                                   center_j,
                                                                   spacing_m,
                                                                   points);
    return launch_status();
  }

}  // namespace curf::complex_scene
