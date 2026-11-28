// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Device kernels of the placement fit: the exact minimum of the bilinear elevation over
 * a footprint (nodes inside, boundary pieces) and the lattice plane sums. Every value is FP64
 * from the stored FP32 nodes, by the layers' bilinear stencil. The minimum is order independent
 * and the sums run in a fixed order, so the result never depends on scheduling.
 */
#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <curf_internal/device_scope.hpp>

#include "placement/terrain_fit.hpp"

namespace curf::terrain {
  namespace {
    constexpr int kThreads = 256;
    constexpr std::int64_t kMaximumBlocks = 65535;
    constexpr unsigned long long kSignBit = 0x8000000000000000ull;
    // ordered_key(+infinity): no candidate yet.
    constexpr unsigned long long kNoMinimum = 0x7ff0000000000000ull | kSignBit;

    // A double mapped to an unsigned key of the same order, so atomicMin keeps the lowest
    // elevation whatever the order of the threads.
    __device__ unsigned long long ordered_key(double value) {
      const auto bits = static_cast<unsigned long long>(__double_as_longlong(value));
      return (bits & kSignBit) != 0 ? ~bits : bits | kSignBit;
    }

    double from_ordered_key(unsigned long long key) {
      return std::bit_cast<double>((key & kSignBit) != 0 ? key & ~kSignBit : ~key);
    }

    __device__ std::size_t cell(const LayerGrid& grid, int i, int j) {
      return static_cast<std::size_t>(j) * static_cast<std::size_t>(grid.nx) +
             static_cast<std::size_t>(i);
    }

    // s is the position in cells from the rectangle's edge; the stencil clamps to the grid, so
    // the edge value extends over the half-cell border band.
    __device__ void axis_stencil(double s, int n, int& low, int& high, double& t) {
      const double u = fmin(fmax(s - 0.5, 0.0), static_cast<double>(n - 1));
      low = min(static_cast<int>(floor(u)), max(n - 2, 0));
      high = min(low + 1, n - 1);
      t = u - static_cast<double>(low);
    }

    // The bilinear elevation at a scene point inside the layer rectangle.
    __device__ double elevation_at(const LayerViews& layers, double x_m, double y_m) {
      const LayerGrid& grid = layers.grid;
      int i0 = 0, i1 = 0, j0 = 0, j1 = 0;
      double tx = 0.0, ty = 0.0;
      axis_stencil((x_m - grid.origin_m[0]) / grid.spacing_m, grid.nx, i0, i1, tx);
      axis_stencil((y_m - grid.origin_m[1]) / grid.spacing_m, grid.ny, j0, j1, ty);
      const double h00 = layers.elevation[cell(grid, i0, j0)];
      const double h10 = layers.elevation[cell(grid, i1, j0)];
      const double h01 = layers.elevation[cell(grid, i0, j1)];
      const double h11 = layers.elevation[cell(grid, i1, j1)];
      return (1.0 - ty) * ((1.0 - tx) * h00 + tx * h10) + ty * ((1.0 - tx) * h01 + tx * h11);
    }

    __host__ __device__ double center_line(double origin_m, double spacing_m, int k) {
      return origin_m + (k + 0.5) * spacing_m;
    }

    // ---- Nodes inside the footprint ----

    // Cells [i_first, i_first + i_count) x [j_first, j_first + j_count).
    struct CellBox {
      int i_first;
      int i_count;
      int j_first;
      int j_count;
    };

    __global__ void node_minimum_kernel(LayerViews layers,
                                        Footprint footprint,
                                        CellBox box,
                                        unsigned long long* minimum) {
      const LayerGrid& grid = layers.grid;
      const std::int64_t total = static_cast<std::int64_t>(box.i_count) * box.j_count;
      const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           index < total;
           index += stride) {
        const int i = box.i_first + static_cast<int>(index % box.i_count);
        const int j = box.j_first + static_cast<int>(index / box.i_count);
        const double x_m = center_line(grid.origin_m[0], grid.spacing_m, i);
        const double y_m = center_line(grid.origin_m[1], grid.spacing_m, j);
        if (footprint_contains(footprint, x_m, y_m))
          atomicMin(minimum, ordered_key(static_cast<double>(layers.elevation[cell(grid, i, j)])));
      }
    }

    // ---- The boundary, piece by piece ----

    // One footprint edge and its candidate cuts: the start (t = 0), then the crossings of the
    // cell-center lines x_k, k in [x_first, x_first + x_count), then of y_m likewise. A
    // candidate outside (0, 1) is skipped; the ranges carry a line of margin on each side.
    struct EdgeCuts {
      ScenePoint start;
      ScenePoint end;
      int x_first;
      int x_count;
      int y_first;
      int y_count;
      std::int64_t first_candidate;
    };

    struct Boundary {
      EdgeCuts edges[4];
      std::int64_t candidate_count;
    };

    // Edge parameter of the crossing of a cell-center line (start_m != end_m).
    __device__ double crossing(double line_m, double start_m, double end_m) {
      return (line_m - start_m) / (end_m - start_m);
    }

    // The smallest crossing parameter above t among the lines [first, first + count) along one
    // axis, or 1. The crossings are monotone in k (rising when the edge runs toward +axis), so
    // a binary search over them in increasing t finds it.
    __device__ double next_crossing(double origin_m,
                                    double spacing_m,
                                    int first,
                                    int count,
                                    double start_m,
                                    double end_m,
                                    double t) {
      if (start_m == end_m || count == 0) return 1.0;
      const bool rising = end_m > start_m;
      const auto line_at = [&](int order) {
        return center_line(origin_m, spacing_m, rising ? first + order : first + count - 1 - order);
      };
      int low = 0;
      int high = count;
      while (low < high) {
        const int middle = low + (high - low) / 2;
        if (crossing(line_at(middle), start_m, end_m) > t)
          high = middle;
        else
          low = middle + 1;
      }
      return low == count ? 1.0 : fmin(crossing(line_at(low), start_m, end_m), 1.0);
    }

    __device__ double edge_elevation(const LayerViews& layers, const EdgeCuts& edge, double t) {
      return elevation_at(layers,
                          edge.start.x_m + t * (edge.end.x_m - edge.start.x_m),
                          edge.start.y_m + t * (edge.end.y_m - edge.start.y_m));
    }

    // One thread per candidate cut t0: the piece [t0, t1] to the next cut lies in one bilinear
    // patch, where the elevation is a quadratic in t.
    __global__ void boundary_minimum_kernel(LayerViews layers,
                                            Boundary boundary,
                                            unsigned long long* minimum) {
      const LayerGrid& grid = layers.grid;
      const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           index < boundary.candidate_count;
           index += stride) {
        int e = 0;
        while (e < 3 && index >= boundary.edges[e + 1].first_candidate) ++e;
        const EdgeCuts& edge = boundary.edges[e];
        const std::int64_t candidate = index - edge.first_candidate;
        double t0 = 0.0;
        if (candidate > 0) {
          if (candidate <= edge.x_count) {
            if (edge.start.x_m == edge.end.x_m) continue;
            const int k = edge.x_first + static_cast<int>(candidate - 1);
            t0 = crossing(center_line(grid.origin_m[0], grid.spacing_m, k),
                          edge.start.x_m,
                          edge.end.x_m);
          } else {
            if (edge.start.y_m == edge.end.y_m) continue;
            const int k = edge.y_first + static_cast<int>(candidate - 1 - edge.x_count);
            t0 = crossing(center_line(grid.origin_m[1], grid.spacing_m, k),
                          edge.start.y_m,
                          edge.end.y_m);
          }
          if (!(t0 > 0.0 && t0 < 1.0)) continue;
        }
        const double t1 = fmin(next_crossing(grid.origin_m[0],
                                             grid.spacing_m,
                                             edge.x_first,
                                             edge.x_count,
                                             edge.start.x_m,
                                             edge.end.x_m,
                                             t0),
                               next_crossing(grid.origin_m[1],
                                             grid.spacing_m,
                                             edge.y_first,
                                             edge.y_count,
                                             edge.start.y_m,
                                             edge.end.y_m,
                                             t0));
        if (!(t1 > t0)) continue;
        const double f0 = edge_elevation(layers, edge, t0);
        const double f1 = edge_elevation(layers, edge, t1);
        const double middle = edge_elevation(layers, edge, 0.5 * (t0 + t1));
        double lowest = fmin(f0, f1);
        // f(s) = f0 + p s + q s^2 on s in [0, 1] through the ends and the middle; its
        // stationary point is a minimum when q > 0.
        const double q = 2.0 * (f0 + f1 - 2.0 * middle);
        const double p = f1 - f0 - q;
        if (q > 0.0) {
          const double s = -p / (2.0 * q);
          if (s > 0.0 && s < 1.0)
            lowest = fmin(lowest, edge_elevation(layers, edge, t0 + s * (t1 - t0)));
        }
        atomicMin(minimum, ordered_key(lowest));
      }
    }

    // ---- The lattice plane ----

    struct PlaneSums {
      double z;
      double uz;
      double vz;
      double uu;
      double vv;
    };

    __device__ double lattice_offset(double side_m, int count, int k) {
      return -0.5 * side_m + (k + 0.5) * side_m / count;
    }

    // One block of kThreads threads: thread r sums the columns r, r + kThreads, ... in order,
    // then thread 0 adds the partial sums in thread order.
    __global__ void plane_sums_kernel(LayerViews layers,
                                      Footprint footprint,
                                      int along_count,
                                      int across_count,
                                      PlaneSums* sums) {
      __shared__ double partial[5][kThreads];
      PlaneSums own{0.0, 0.0, 0.0, 0.0, 0.0};
      for (int k = threadIdx.x; k < along_count; k += kThreads) {
        const double u_m = lattice_offset(footprint.length_m, along_count, k);
        for (int m = 0; m < across_count; ++m) {
          const double v_m = lattice_offset(footprint.width_m, across_count, m);
          const ScenePoint point = footprint_point(footprint, u_m, v_m);
          const double z_m = elevation_at(layers, point.x_m, point.y_m);
          own.z += z_m;
          own.uz += u_m * z_m;
          own.vz += v_m * z_m;
          own.uu += u_m * u_m;
          own.vv += v_m * v_m;
        }
      }
      partial[0][threadIdx.x] = own.z;
      partial[1][threadIdx.x] = own.uz;
      partial[2][threadIdx.x] = own.vz;
      partial[3][threadIdx.x] = own.uu;
      partial[4][threadIdx.x] = own.vv;
      __syncthreads();
      if (threadIdx.x != 0) return;
      PlaneSums total{0.0, 0.0, 0.0, 0.0, 0.0};
      for (int r = 0; r < kThreads; ++r) {
        total.z += partial[0][r];
        total.uz += partial[1][r];
        total.vz += partial[2][r];
        total.uu += partial[3][r];
        total.vv += partial[4][r];
      }
      *sums = total;
    }

    // ---- Host side ----

    int block_count(std::int64_t items) {
      return static_cast<int>(
          std::clamp<std::int64_t>((items + kThreads - 1) / kThreads, 1, kMaximumBlocks));
    }

    // The cell-center lines between two coordinates along one axis, with a line of margin on
    // each side, clamped to the grid.
    void line_range(double low_m,
                    double high_m,
                    double origin_m,
                    double spacing_m,
                    int line_count,
                    int& first,
                    int& count) {
      const double low = std::max(std::floor((low_m - origin_m) / spacing_m - 0.5) - 1.0, 0.0);
      const double high = std::min(std::ceil((high_m - origin_m) / spacing_m - 0.5) + 1.0,
                                   static_cast<double>(line_count - 1));
      first = static_cast<int>(low);
      count = high >= low ? static_cast<int>(high - low) + 1 : 0;
    }

    /**
     * Copies `bytes` of `result` to the device, runs `enqueue(stream, device_result)` (which
     * launches its kernels and returns the status of each launch) on a private stream of
     * `device`, copies the result back and waits for it. On failure `result` may hold the
     * initial value.
     */
    template <class Enqueue>
    Status run_and_read_back(std::int32_t device,
                             void* result,
                             std::size_t bytes,
                             Enqueue&& enqueue) noexcept {
      internal::DeviceScope scope;
      Status status = scope.enter(device);
      if (!is_ok(status)) return status;
      cudaStream_t stream = nullptr;
      status = cuda_status(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      if (!is_ok(status)) return status;
      void* device_result = nullptr;
      status = cuda_status(cudaMalloc(&device_result, bytes));
      if (is_ok(status))
        status = cuda_status(
            cudaMemcpyAsync(device_result, result, bytes, cudaMemcpyHostToDevice, stream));
      if (is_ok(status)) status = enqueue(stream, device_result);
      if (is_ok(status))
        status = cuda_status(
            cudaMemcpyAsync(result, device_result, bytes, cudaMemcpyDeviceToHost, stream));
      const Status synchronized = cuda_status(cudaStreamSynchronize(stream));
      if (is_ok(status)) status = synchronized;
      if (device_result != nullptr) {
        const Status freed = cuda_status(cudaFree(device_result));
        if (is_ok(status)) status = freed;
      }
      const Status destroyed = cuda_status(cudaStreamDestroy(stream));
      return is_ok(status) ? destroyed : status;
    }
  }  // namespace

  std::int32_t lattice_count(double side_m, double spacing_m) noexcept {
    return std::max(2, static_cast<int>(std::ceil(side_m / spacing_m - 1e-9)));
  }

  Status terrain_minimum(const LayerViews& layers,
                         const Footprint& footprint,
                         double& minimum_m) noexcept {
    const LayerGrid& grid = layers.grid;
    const std::array<ScenePoint, 4> corners = footprint_corners(footprint);
    double x_low_m = corners[0].x_m, x_high_m = corners[0].x_m;
    double y_low_m = corners[0].y_m, y_high_m = corners[0].y_m;
    for (const ScenePoint& corner : corners) {
      x_low_m = std::min(x_low_m, corner.x_m);
      x_high_m = std::max(x_high_m, corner.x_m);
      y_low_m = std::min(y_low_m, corner.y_m);
      y_high_m = std::max(y_high_m, corner.y_m);
    }
    // Layer nodes are the crossings of the cell-center lines.
    CellBox nodes{};
    line_range(x_low_m,
               x_high_m,
               grid.origin_m[0],
               grid.spacing_m,
               grid.nx,
               nodes.i_first,
               nodes.i_count);
    line_range(y_low_m,
               y_high_m,
               grid.origin_m[1],
               grid.spacing_m,
               grid.ny,
               nodes.j_first,
               nodes.j_count);

    Boundary boundary{};
    std::int64_t candidates = 0;
    for (int e = 0; e < 4; ++e) {
      EdgeCuts& edge = boundary.edges[e];
      edge.start = corners[e];
      edge.end = corners[(e + 1) % 4];
      line_range(std::min(edge.start.x_m, edge.end.x_m),
                 std::max(edge.start.x_m, edge.end.x_m),
                 grid.origin_m[0],
                 grid.spacing_m,
                 grid.nx,
                 edge.x_first,
                 edge.x_count);
      line_range(std::min(edge.start.y_m, edge.end.y_m),
                 std::max(edge.start.y_m, edge.end.y_m),
                 grid.origin_m[1],
                 grid.spacing_m,
                 grid.ny,
                 edge.y_first,
                 edge.y_count);
      edge.first_candidate = candidates;
      candidates += 1 + edge.x_count + edge.y_count;
    }
    boundary.candidate_count = candidates;

    unsigned long long key = kNoMinimum;
    const std::int64_t node_count = static_cast<std::int64_t>(nodes.i_count) * nodes.j_count;
    const Status status = run_and_read_back(
        layers.device,
        &key,
        sizeof(key),
        [&](cudaStream_t stream, void* device_result) {
          auto* minimum = static_cast<unsigned long long*>(device_result);
          if (node_count > 0) {
            node_minimum_kernel<<<block_count(node_count), kThreads, 0, stream>>>(layers,
                                                                                  footprint,
                                                                                  nodes,
                                                                                  minimum);
            const Status launched = cuda_status(cudaGetLastError());
            if (!is_ok(launched)) return launched;
          }
          boundary_minimum_kernel<<<block_count(candidates), kThreads, 0, stream>>>(layers,
                                                                                    boundary,
                                                                                    minimum);
          return cuda_status(cudaGetLastError());
        });
    if (!is_ok(status)) return status;
    if (key == kNoMinimum)
      return failure(StatusCode::internal, "placement found no terrain under the footprint");
    minimum_m = from_ordered_key(key);
    return success();
  }

  Status terrain_plane(const LayerViews& layers,
                       const Footprint& footprint,
                       TerrainPlane& plane) noexcept {
    const std::int32_t along_count = lattice_count(footprint.length_m, layers.grid.spacing_m);
    const std::int32_t across_count = lattice_count(footprint.width_m, layers.grid.spacing_m);
    PlaneSums sums{0.0, 0.0, 0.0, 0.0, 0.0};
    const Status status = run_and_read_back(layers.device,
                                            &sums,
                                            sizeof(sums),
                                            [&](cudaStream_t stream, void* device_result) {
                                              plane_sums_kernel<<<1, kThreads, 0, stream>>>(
                                                  layers,
                                                  footprint,
                                                  along_count,
                                                  across_count,
                                                  static_cast<PlaneSums*>(device_result));
                                              return cuda_status(cudaGetLastError());
                                            });
    if (!is_ok(status)) return status;
    const double samples = static_cast<double>(along_count) * static_cast<double>(across_count);
    plane = {sums.z / samples, sums.uz / sums.uu, sums.vz / sums.vv};
    return success();
  }
}  // namespace curf::terrain
