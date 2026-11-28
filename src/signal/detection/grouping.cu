// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cmath>

#include "common/processing/c_api_guard.hpp"
#include "curf/signal/grouping.h"
#include "segmented.cuh"

namespace curf::detail::detection {
  namespace {
    constexpr int max_features = 64;

    struct PointLayout {
      RuntimeLayout values;
      Shape batch, rows;
      std::int64_t items, capacity;
      int features, bits;
    };

    PointLayout point_layout(const DLTensor* points, bool execution) {
      const int bits = real_bits(points);
      auto values = runtime_layout(points, kDLFloat, bits, execution);
      if (values.shape.size() < 2 || values.shape.back() == 0)
        throw std::invalid_argument("Points require a nonempty trailing feature axis");
      if (values.shape.back() > max_features) unsupported("Grouping supports up to 64 features");
      Shape rows(values.shape.begin(), values.shape.end() - 1);
      Shape batch(rows.begin(), rows.end() - 1);
      const auto items = elements(batch);
      const auto capacity = rows.back();
      const auto features = static_cast<int>(values.shape.back());
      return {std::move(values),
              std::move(batch),
              std::move(rows),
              items,
              capacity,
              features,
              bits};
    }

    struct Clustering {
      RuntimeIndex points, valid_rows, upstream, labels, count, status, sizes, overflow;
      std::int64_t items, capacity, min_points, size_capacity;
      int features;
      double radii[max_features];
      bool rank_by_size, manhattan, all_axes_ignored;
      RuntimeIndex core_mask;
    };

    template <typename T>
    __device__ bool neighbors(const Clustering& op, std::int64_t left, std::int64_t right) {
      if (left == right) return true;
      double squared = 0;
      for (int f = 0; f < op.features; ++f) {
        if (op.radii[f] == 0) continue;
        const double a = read<T>(op.points, left * op.features + f);
        const double b = read<T>(op.points, right * op.features + f);
        const double delta = (a - b) / op.radii[f];
        squared += op.manhattan ? fabs(delta) : delta * delta;
        if (squared > 1) return false;
      }
      return true;
    }

    __global__ void cluster_status(Clustering op) {
      for (std::int64_t item = blockIdx.x * blockDim.x + threadIdx.x; item < op.items;
           item += gridDim.x * blockDim.x) {
        const auto valid = active_count(op.valid_rows, item, op.capacity);
        const auto upstream = op.upstream.data ? read<std::uint32_t>(op.upstream, item) : 0;
        write<std::uint32_t>(
            op.status,
            item,
            upstream | (valid < 0 || valid > op.capacity ? CURF_SPARSE_INVALID_COUNT : 0));
      }
    }

    struct NeighborIndex {
      const double* keys;
      const std::int64_t* rows;
      const int* features;
    };

    struct NeighborRange {
      std::int64_t first, last;
    };

    __device__ std::int64_t range_end(const double* keys,
                                      std::int64_t count,
                                      double center,
                                      double radius,
                                      bool upper) {
      std::int64_t first = 0, last = count;
      while (first < last) {
        const std::int64_t mid = first + (last - first) / 2;
        const double delta = (center - keys[mid]) / radius;
        const bool before = upper ? delta <= 1 : delta < -1;
        if (before)
          first = mid + 1;
        else
          last = mid;
      }
      return first;
    }

    template <typename T>
    __device__ NeighborRange candidate_range(const Clustering& op,
                                             NeighborIndex sorted,
                                             std::int64_t index,
                                             std::int64_t item,
                                             std::int64_t base) {
      if (op.all_axes_ignored) return {0, active_count(op.valid_rows, item, op.capacity)};
      const auto* keys = sorted.keys + base;
      const int feature = sorted.features[item];
      const double center = read<T>(op.points, index * op.features + feature);
      const double radius = op.radii[feature];
      return {range_end(keys, op.capacity, center, radius, false),
              range_end(keys, op.capacity, center, radius, true)};
    }

    template <typename T>
    __global__ void validate_points(Clustering op, std::int64_t rows, std::uint8_t* eligible) {
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < rows;
           index += gridDim.x * blockDim.x) {
        const auto item = index / op.capacity;
        const auto row = index % op.capacity;
        const auto count = active_count(op.valid_rows, item, op.capacity);
        bool valid = row < count && count <= op.capacity;
        if (valid) {
          for (int f = 0; f < op.features; ++f) {
            if (op.radii[f] > 0 && !isfinite(read<T>(op.points, index * op.features + f))) {
              flag(op.status, item, CURF_SPARSE_INVALID_VALUE);
              valid = false;
              break;
            }
          }
        }
        eligible[index] = valid;
      }
    }

    template <typename T>
    __global__ void choose_sweep_features(Clustering op, const std::uint8_t* eligible, int* axes) {
      constexpr int warp_size = 32;
      const int lane = threadIdx.x % warp_size;
      const int warp = threadIdx.x / warp_size;
      __shared__ double spans[max_features];
      for (std::int64_t item = blockIdx.x; item < op.items; item += gridDim.x) {
        const std::int64_t base = item * op.capacity;
        for (int feature = warp; feature < op.features; feature += blockDim.x / warp_size) {
          const double radius = op.radii[feature];
          double lower = CUDART_INF, upper = -CUDART_INF;
          if (radius > 0) {
            for (std::int64_t row = lane; row < op.capacity; row += warp_size) {
              if (!eligible[base + row]) continue;
              const double value = read<T>(op.points, (base + row) * op.features + feature);
              lower = fmin(lower, value);
              upper = fmax(upper, value);
            }
            for (int offset = warp_size / 2; offset; offset /= 2) {
              lower = fmin(lower, __shfl_down_sync(0xffffffffU, lower, offset));
              upper = fmax(upper, __shfl_down_sync(0xffffffffU, upper, offset));
            }
          }
          if (lane == 0) {
            const double span = upper >= lower ? upper - lower : 0;
            spans[feature] = radius == 0 ? -1 : span / radius;
          }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
          int best = 0;
          for (int feature = 1; feature < op.features; ++feature)
            if (spans[feature] > spans[best]) best = feature;
          axes[item] = best;
        }
        __syncthreads();
      }
    }

    template <typename T>
    __global__ void sweep_keys(Clustering op,
                               std::int64_t rows,
                               const std::uint8_t* eligible,
                               const int* axes,
                               double* keys,
                               std::int64_t* indices) {
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < rows;
           index += gridDim.x * blockDim.x) {
        const std::int64_t item = index / op.capacity;
        keys[index] =
            eligible[index]
                ? (op.all_axes_ignored
                       ? 0.0
                       : static_cast<double>(read<T>(op.points, index * op.features + axes[item])))
                : -CUDART_INF;
        indices[index] = index % op.capacity;
      }
    }

    template <typename T>
    __global__ void make_cores(Clustering op,
                               std::int64_t rows,
                               const std::uint8_t* eligible,
                               long long* parents,
                               NeighborIndex sorted) {
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < rows;
           index += gridDim.x * blockDim.x) {
        const auto item = index / op.capacity;
        const auto count = active_count(op.valid_rows, item, op.capacity);
        const auto base = item * op.capacity;
        long long parent = CURF_DBSCAN_INACTIVE;
        if (eligible[index]) {
          parent = CURF_DBSCAN_NOISE;
          std::int64_t neighbor_count = 0;
          if (op.min_points <= count) {
            const auto range = candidate_range<T>(op, sorted, index, item, base);
            for (std::int64_t j = range.first; j < range.last; ++j) {
              const std::int64_t other = sorted.rows[base + j];
              if (!neighbors<T>(op, index, base + other)) continue;
              if (++neighbor_count >= op.min_points) {
                parent = index - base;
                break;
              }
            }
          }
        }
        parents[index] = parent;
      }
    }

    __device__ long long load_parent(long long* parents, long long row) {
      return static_cast<long long>(
          atomicCAS(reinterpret_cast<unsigned long long*>(parents + row), 0, 0));
    }

    __device__ long long root(long long* parents, long long row) {
      for (;;) {
        const long long parent = load_parent(parents, row);
        if (parent == row) return row;
        const long long grandparent = load_parent(parents, parent);
        if (grandparent == parent) return parent;
        // Every update moves toward a smaller row in the same component.
        atomicCAS(reinterpret_cast<unsigned long long*>(parents + row), parent, grandparent);
        row = grandparent;
      }
    }

    __device__ void join(long long* parents, long long left, long long right) {
      for (;;) {
        const auto a = root(parents, left);
        const auto b = root(parents, right);
        if (a == b) return;
        const auto high = max(a, b);
        const auto low = min(a, b);
        if (atomicCAS(reinterpret_cast<unsigned long long*>(parents + high), high, low) == high)
          return;
      }
    }

    __global__ void mark_cores(std::int64_t rows,
                               const long long* parents,
                               std::uint8_t* core,
                               RuntimeIndex output) {
      for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rows;
           i += gridDim.x * blockDim.x) {
        core[i] = parents[i] >= 0;
        if (output.data) write<std::uint8_t>(output, i, core[i]);
      }
    }

    template <typename T>
    __global__ void connect(Clustering op,
                            std::int64_t rows,
                            long long* parents,
                            const std::uint8_t* core,
                            NeighborIndex sorted) {
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < rows;
           index += gridDim.x * blockDim.x) {
        const auto item = index / op.capacity;
        const auto row = index % op.capacity;
        const auto base = item * op.capacity;
        auto* item_parents = parents + base;
        if (!core[index]) continue;
        const auto range = candidate_range<T>(op, sorted, index, item, base);
        for (std::int64_t j = range.first; j < range.last; ++j) {
          const std::int64_t other = sorted.rows[base + j];
          if (other > row && core[base + other] && neighbors<T>(op, index, base + other))
            join(item_parents, row, other);
        }
      }
    }

    template <typename T>
    __global__ void assign_roots(Clustering op,
                                 std::int64_t rows,
                                 long long* parents,
                                 long long* assignment,
                                 NeighborIndex sorted) {
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < rows;
           index += gridDim.x * blockDim.x) {
        const auto item = index / op.capacity;
        const auto row = index % op.capacity;
        const auto base = item * op.capacity;
        auto* item_parents = parents + base;
        long long assigned = load_parent(item_parents, row);
        if (assigned >= 0) {
          assigned = root(item_parents, row);
        } else if (assigned == CURF_DBSCAN_NOISE) {
          const auto range = candidate_range<T>(op, sorted, index, item, base);
          for (std::int64_t j = range.first; j < range.last; ++j) {
            const std::int64_t other = sorted.rows[base + j];
            if (load_parent(item_parents, other) < 0 || !neighbors<T>(op, index, base + other))
              continue;
            const auto candidate = root(item_parents, other);
            if (assigned < 0 || candidate < assigned) assigned = candidate;
          }
        }
        assignment[index] = assigned;
      }
    }

    __global__ void count_members(Clustering op,
                                  std::int64_t rows,
                                  const long long* assigned,
                                  int* histogram) {
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < rows;
           index += gridDim.x * blockDim.x) {
        const long long root = assigned[index];
        if (root >= 0) atomicAdd(histogram + (index / op.capacity) * op.capacity + root, 1);
      }
    }

    __global__ void cluster_keys(Clustering op,
                                 std::int64_t rows,
                                 const long long* roots,
                                 const int* histogram,
                                 int* keys,
                                 std::int64_t* indices) {
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < rows;
           index += gridDim.x * blockDim.x) {
        const std::int64_t row = index % op.capacity;
        keys[index] = roots[index] == row ? (op.rank_by_size ? histogram[index] : 1) : 0;
        indices[index] = row;
      }
    }

    __global__ void number_clusters(Clustering op,
                                    std::int64_t rows,
                                    long long* roots,
                                    const int* sorted_keys,
                                    const std::int64_t* sorted_rows,
                                    const int* histogram) {
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < rows;
           index += gridDim.x * blockDim.x) {
        if (!sorted_keys[index]) continue;
        const std::int64_t item = index / op.capacity;
        const std::int64_t rank = index % op.capacity;
        const std::int64_t root = item * op.capacity + sorted_rows[index];
        roots[root] = rank;
        if (op.sizes.data && rank < op.size_capacity)
          write<std::int64_t>(op.sizes, item * op.size_capacity + rank, histogram[root]);
      }
    }

    __global__ void finish_cluster_counts(Clustering op, const int* sorted_keys) {
      for (std::int64_t item = blockIdx.x * blockDim.x + threadIdx.x; item < op.items;
           item += gridDim.x * blockDim.x) {
        const std::int64_t base = item * op.capacity;
        std::int64_t first = 0, last = op.capacity;
        while (first < last) {
          const std::int64_t middle = first + (last - first) / 2;
          if (sorted_keys[base + middle])
            first = middle + 1;
          else
            last = middle;
        }
        write<std::int64_t>(op.count, item, first);
        if (op.overflow.data) write<std::uint8_t>(op.overflow, item, first > op.size_capacity);
      }
    }

    __global__ void clear_cluster_padding(Clustering op, std::int64_t rows) {
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < rows;
           index += gridDim.x * blockDim.x) {
        if (index % op.size_capacity >= read<std::int64_t>(op.count, index / op.size_capacity))
          write<std::int64_t>(op.sizes, index, 0);
      }
    }

    __global__ void cluster_labels(Clustering op,
                                   std::int64_t rows,
                                   const long long* roots,
                                   const long long* assignment) {
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < rows;
           index += gridDim.x * blockDim.x) {
        const auto root = assignment[index];
        const auto base = (index / op.capacity) * op.capacity;
        write<std::int64_t>(op.labels, index, root < 0 ? root : roots[base + root]);
      }
    }

    struct ClusterScratch {
      Scratch eligibility, parents, assignments, histogram, keys, sorted_keys, indices, sorted_rows;

      ClusterScratch(std::uint64_t rows,
                     bool histogram_needed,
                     cudaStream_t stream,
                     ScratchArena* arena)
          : eligibility(rows, stream, arena),
            parents(checked_span_multiply(rows, sizeof(long long)), stream, arena),
            assignments(checked_span_multiply(rows, sizeof(long long)), stream, arena),
            histogram(histogram_needed ? checked_span_multiply(rows, sizeof(int)) : 0,
                      stream,
                      arena),
            keys(checked_span_multiply(rows, sizeof(int)), stream, arena),
            sorted_keys(checked_span_multiply(rows, sizeof(int)), stream, arena),
            indices(checked_span_multiply(rows, sizeof(std::int64_t)), stream, arena),
            sorted_rows(checked_span_multiply(rows, sizeof(std::int64_t)), stream, arena) {}
    };

    struct SweepScratch {
      Scratch features, axis_keys, sorted_axis, axis_indices, sorted_axis_indices;

      SweepScratch(std::uint64_t items,
                   std::uint64_t rows,
                   cudaStream_t stream,
                   ScratchArena* arena)
          : features(checked_span_multiply(items, sizeof(int)), stream, arena),
            axis_keys(checked_span_multiply(rows, sizeof(double)), stream, arena),
            sorted_axis(checked_span_multiply(rows, sizeof(double)), stream, arena),
            axis_indices(checked_span_multiply(rows, sizeof(std::int64_t)), stream, arena),
            sorted_axis_indices(checked_span_multiply(rows, sizeof(std::int64_t)), stream, arena) {}
    };

    std::uint64_t dbscan_workspace_size(std::int64_t items,
                                        std::int64_t capacity,
                                        bool histogram,
                                        cudaStream_t stream) {
      if (!items || !capacity) return 0;
      check_segmented_sort_size(items, capacity);
      const std::int64_t rows = items * capacity;
      ScratchArena arena;
      ClusterScratch cluster(rows, histogram, stream, &arena);
      SweepScratch sweep(items, rows, stream, &arena);
      arena.take(segmented_sort_bytes<double>(items, capacity, stream));
      arena.take(segmented_sort_bytes<int>(items, capacity, stream));
      return arena.used();
    }

    template <typename T>
    void cluster(Clustering args,
                 std::int64_t rows,
                 bool sizes,
                 cudaStream_t stream,
                 ScratchArena* arena) {
      if (!args.items) return;
      const auto key_bytes = checked_span_multiply(rows, sizeof(int));
      ClusterScratch work(rows, sizes || args.rank_by_size, stream, arena);
      auto& [eligibility,
             parents,
             assignments,
             histogram,
             keys,
             sorted_keys,
             indices,
             sorted_rows] = work;

      cluster_status<<<blocks(args.items), threads, 0, stream>>>(args);
      cuda_check(cudaGetLastError());
      if (rows) {
        const auto grid = blocks(rows);
        SweepScratch sweep(args.items, rows, stream, arena);
        auto& [features, axis_keys, sorted_axis, axis_indices, sorted_axis_indices] = sweep;
        const NeighborIndex sorted{sorted_axis.as<double>(),
                                   sorted_axis_indices.as<std::int64_t>(),
                                   features.as<int>()};
        validate_points<T>
            <<<grid, threads, 0, stream>>>(args, rows, eligibility.as<std::uint8_t>());
        cuda_check(cudaGetLastError());
        const auto sweep_blocks = static_cast<unsigned>(std::min<std::int64_t>(args.items, 65535));
        choose_sweep_features<T>
            <<<sweep_blocks, threads, 0, stream>>>(args,
                                                   eligibility.as<std::uint8_t>(),
                                                   features.as<int>());
        cuda_check(cudaGetLastError());
        sweep_keys<T><<<grid, threads, 0, stream>>>(args,
                                                    rows,
                                                    eligibility.as<std::uint8_t>(),
                                                    features.as<int>(),
                                                    axis_keys.as<double>(),
                                                    axis_indices.as<std::int64_t>());
        cuda_check(cudaGetLastError());
        stable_segmented_sort_descending(axis_keys.as<double>(),
                                         sorted_axis.as<double>(),
                                         axis_indices.as<std::int64_t>(),
                                         sorted_axis_indices.as<std::int64_t>(),
                                         args.items,
                                         args.capacity,
                                         stream,
                                         arena);
        make_cores<T><<<grid, threads, 0, stream>>>(args,
                                                    rows,
                                                    eligibility.as<std::uint8_t>(),
                                                    parents.as<long long>(),
                                                    sorted);
        cuda_check(cudaGetLastError());
        mark_cores<<<grid, threads, 0, stream>>>(rows,
                                                 parents.as<long long>(),
                                                 eligibility.as<std::uint8_t>(),
                                                 args.core_mask);
        cuda_check(cudaGetLastError());
        connect<T><<<grid, threads, 0, stream>>>(args,
                                                 rows,
                                                 parents.as<long long>(),
                                                 eligibility.as<std::uint8_t>(),
                                                 sorted);
        cuda_check(cudaGetLastError());
        assign_roots<T><<<grid, threads, 0, stream>>>(args,
                                                      rows,
                                                      parents.as<long long>(),
                                                      assignments.as<long long>(),
                                                      sorted);
        cuda_check(cudaGetLastError());
        sorted_axis_indices.close();
        axis_indices.close();
        sorted_axis.close();
        axis_keys.close();
        features.close();
      }
      if (rows) {
        const unsigned grid = blocks(rows);
        if (histogram.as<int>()) {
          cuda_check(cudaMemsetAsync(histogram.as<int>(), 0, key_bytes, stream));
          count_members<<<grid, threads, 0, stream>>>(args,
                                                      rows,
                                                      assignments.as<long long>(),
                                                      histogram.as<int>());
          cuda_check(cudaGetLastError());
        }
        cluster_keys<<<grid, threads, 0, stream>>>(args,
                                                   rows,
                                                   parents.as<long long>(),
                                                   histogram.as<int>(),
                                                   keys.as<int>(),
                                                   indices.as<std::int64_t>());
        cuda_check(cudaGetLastError());
        stable_segmented_sort_descending(keys.as<int>(),
                                         sorted_keys.as<int>(),
                                         indices.as<std::int64_t>(),
                                         sorted_rows.as<std::int64_t>(),
                                         args.items,
                                         args.capacity,
                                         stream,
                                         arena);
        number_clusters<<<grid, threads, 0, stream>>>(args,
                                                      rows,
                                                      parents.as<long long>(),
                                                      sorted_keys.as<int>(),
                                                      sorted_rows.as<std::int64_t>(),
                                                      histogram.as<int>());
        cuda_check(cudaGetLastError());
      }
      finish_cluster_counts<<<blocks(args.items), threads, 0, stream>>>(args,
                                                                        sorted_keys.as<int>());
      cuda_check(cudaGetLastError());
      const std::int64_t size_rows = args.sizes.data ? args.items * args.size_capacity : 0;
      if (size_rows) {
        clear_cluster_padding<<<blocks(size_rows), threads, 0, stream>>>(args, size_rows);
        cuda_check(cudaGetLastError());
      }
      if (rows) {
        cluster_labels<<<blocks(rows), threads, 0, stream>>>(args,
                                                             rows,
                                                             parents.as<long long>(),
                                                             assignments.as<long long>());
        cuda_check(cudaGetLastError());
      }
      sorted_rows.close();
      indices.close();
      sorted_keys.close();
      keys.close();
      histogram.close();
      assignments.close();
      parents.close();
      eligibility.close();
    }

    struct Reduction {
      RuntimeIndex labels, valid_rows, group_counts, upstream, points, weights, supplied,
          representatives, centers, group_status, status;
      std::int64_t items, rows, groups, capacity;
      std::uint32_t operation;
      int features;
    };

    __device__ std::int64_t groups_for(const Reduction& op, std::int64_t item) {
      return active_count(op.group_counts, item, op.groups);
    }

    __global__ void initialize_group_status(Reduction op) {
      for (std::int64_t item = blockIdx.x * blockDim.x + threadIdx.x; item < op.items;
           item += gridDim.x * blockDim.x) {
        const std::int64_t count = active_count(op.valid_rows, item, op.rows);
        const std::int64_t groups = groups_for(op, item);
        std::uint32_t status = op.upstream.data ? read<std::uint32_t>(op.upstream, item) : 0;
        if (groups < 0 || groups > op.capacity) status |= CURF_GROUP_INVALID_COUNT;
        if (count < 0 || count > op.rows) status |= CURF_SPARSE_INVALID_COUNT;
        write<std::uint32_t>(op.status, item, status);
      }
    }

    __global__ void check_labels(Reduction op,
                                 std::int64_t rows,
                                 std::int64_t* keys,
                                 std::int64_t* indices) {
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < rows;
           index += gridDim.x * blockDim.x) {
        const std::int64_t item = index / op.rows;
        const std::int64_t count = active_count(op.valid_rows, item, op.rows);
        const std::int64_t groups = groups_for(op, item);
        std::int64_t key = -1;
        if (index % op.rows < count && count <= op.rows && groups >= 0 && groups <= op.capacity) {
          const std::int64_t label = read<std::int64_t>(op.labels, index);
          if (label < CURF_DBSCAN_INACTIVE || label >= groups)
            flag(op.status, item, CURF_GROUP_INVALID_LABEL);
          else if (label >= 0)
            key = INT64_MAX - label;
        }
        if (keys) {
          keys[index] = key;
          indices[index] = index % op.rows;
        }
      }
    }

    template <typename T>
    __device__ std::uint32_t reduce_group(const Reduction& op,
                                          std::int64_t base,
                                          const std::int64_t* rows,
                                          std::int64_t first,
                                          std::int64_t last,
                                          std::int64_t index,
                                          double* center,
                                          std::int64_t& selected) {
      const bool supplied = op.operation == CURF_GROUP_NEAREST_MEMBER;
      const bool nearest = supplied || op.operation == CURF_GROUP_NEAREST_CENTROID_MEMBER;
      const bool score = op.operation == CURF_GROUP_ARGMAX;
      const bool means =
          op.operation == CURF_GROUP_CENTROID || op.operation == CURF_GROUP_NEAREST_CENTROID_MEMBER;
      double score_max = 0;
      double sum = 0;
      double magnitude = 0;
      std::uint32_t status = 0;
      for (std::int64_t i = first; i < last; ++i) {
        const std::int64_t row = rows[i];
        if (op.operation == CURF_GROUP_FIRST) {
          selected = row;
          return 0;
        }
        if (score) {
          const double value = read<T>(op.weights, base + row);
          if (!isfinite(value)) return CURF_SPARSE_INVALID_VALUE;
          if (selected < 0 || value > score_max) {
            selected = row;
            score_max = value;
          }
          continue;
        }

        selected = row;
        const double weight = op.weights.data ? read<T>(op.weights, base + row) : 1;
        const double next = sum + weight;
        if (!isfinite(weight) || weight < 0 || !isfinite(next)) return CURF_GROUP_INVALID_WEIGHT;
        const double fraction = next > 0 ? weight / next : 0;
        for (int feature = 0; feature < op.features; ++feature) {
          const double value = read<T>(op.points, (base + row) * op.features + feature);
          if (!isfinite(value)) return CURF_SPARSE_INVALID_VALUE;
          if (nearest) magnitude = fmax(magnitude, fabs(value));
          if (means) {
            double& mean = center[feature];
            if (signbit(mean) == signbit(value))
              mean += (value - mean) * fraction;
            else
              mean = mean * (1 - fraction) + value * fraction;
          }
        }
        sum = next;
      }
      if (selected < 0) return CURF_GROUP_EMPTY;
      if (means && sum <= 0) return CURF_GROUP_INVALID_WEIGHT;
      if (!nearest) return status;

      if (supplied) {
        for (int feature = 0; feature < op.features; ++feature) {
          center[feature] = read<T>(op.supplied, index * op.features + feature);
          if (!isfinite(center[feature])) return CURF_SPARSE_INVALID_VALUE;
          magnitude = fmax(magnitude, fabs(center[feature]));
        }
      } else {
        // Round the computed center to the output precision before comparing
        // distances, so reuse of a published center reproduces the selection.
        for (int feature = 0; feature < op.features; ++feature)
          center[feature] = static_cast<T>(center[feature]);
      }
      const int scale_exponent = magnitude > 0 ? -ilogb(magnitude) : 0;
      selected = -1;
      double least = 0;
      for (std::int64_t i = first; i < last; ++i) {
        const std::int64_t row = rows[i];
        double distance = 0;
        for (int feature = 0; feature < op.features; ++feature) {
          const double value = read<T>(op.points, (base + row) * op.features + feature);
          const double scaled = scalbn(value, scale_exponent);
          const double center_scaled = scalbn(center[feature], scale_exponent);
          distance = hypot(distance, scaled - center_scaled);
        }
        if (selected < 0 || distance < least) {
          selected = row;
          least = distance;
        }
      }
      return status;
    }

    __device__ std::int64_t bucket_start(const std::int64_t* keys,
                                         std::int64_t count,
                                         std::int64_t target) {
      std::int64_t first = 0, last = count;
      while (first < last) {
        const std::int64_t middle = first + (last - first) / 2;
        if (keys[middle] > target)
          first = middle + 1;
        else
          last = middle;
      }
      return first;
    }

    template <typename T>
    __global__ void reduce_groups(Reduction op,
                                  std::int64_t total,
                                  const std::int64_t* keys,
                                  const std::int64_t* rows) {
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < total;
           index += gridDim.x * blockDim.x) {
        const std::int64_t item = index / op.capacity;
        const std::int64_t group = index % op.capacity;
        const std::int64_t count = active_count(op.valid_rows, item, op.rows);
        const std::int64_t groups = groups_for(op, item);
        const bool active =
            group < groups && groups <= op.capacity && count >= 0 && count <= op.rows;
        std::int64_t selected = -1;
        double center[max_features]{};
        std::uint32_t status = 0;
        if (active) {
          const std::int64_t base = item * op.rows;
          const std::int64_t key = INT64_MAX - group;
          const auto* local_keys = keys ? keys + base : nullptr;
          const std::int64_t first = bucket_start(local_keys, op.rows, key);
          const std::int64_t last = bucket_start(local_keys, op.rows, key - 1);
          status = reduce_group<T>(op,
                                   base,
                                   rows ? rows + base : nullptr,
                                   first,
                                   last,
                                   index,
                                   center,
                                   selected);
        }
        if (op.centers.data) {
          for (int f = 0; f < op.features; ++f)
            write<T>(op.centers,
                     index * op.features + f,
                     active && !status ? static_cast<T>(center[f]) : static_cast<T>(CUDART_NAN));
        }
        if (op.representatives.data)
          write<std::int64_t>(op.representatives, index, status ? -1 : selected);
        if (op.group_status.data) write<std::uint32_t>(op.group_status, index, status);
        flag(op.status, item, status);
      }
    }
  }  // namespace
}  // namespace curf::detail::detection

using namespace curf::detail;
using namespace curf::detail::detection;

static curf_status dbscan(const char* operation,
                          bool require_positive_radius,
                          const DLTensor* points,
                          const DLTensor* valid_rows,
                          const DLTensor* upstream_status,
                          const double* radii,
                          std::uint64_t radius_count,
                          std::int64_t min_points,
                          std::uint32_t ordering,
                          const DLTensor* labels,
                          const DLTensor* cluster_count,
                          const DLTensor* status,
                          const DLTensor* sizes,
                          const DLTensor* sizes_overflow,
                          std::uint32_t metric,
                          const DLTensor* core_mask,
                          const DLTensor* workspace,
                          cudaStream_t stream,
                          curf_error* error) {
  return guard_call(operation, error, [&] {
    const PointLayout input = point_layout(points, true);
    if (input.capacity > CURF_DBSCAN_MAX_ROWS)
      unsupported("DBSCAN supports up to 16384 rows per batch");
    const bool ordered = ordering == CURF_DBSCAN_SIZE_DESCENDING;
    if ((metric != CURF_DBSCAN_EUCLIDEAN && metric != CURF_DBSCAN_MANHATTAN) || !radii ||
        (radius_count != 1 && radius_count != static_cast<std::uint64_t>(input.features)) ||
        min_points < 1 || (!ordered && ordering != CURF_DBSCAN_COMPONENT_ORDER) ||
        ((sizes != nullptr) != (sizes_overflow != nullptr)))
      throw std::invalid_argument("Invalid DBSCAN radii, min_points, ordering or size outputs");
    const RuntimeLayout valid = optional(valid_rows, kDLInt, 64, input.batch);
    const RuntimeLayout prior = optional(upstream_status, kDLUInt, 32, input.batch);
    const RuntimeLayout out = role(labels, kDLInt, 64, input.rows);
    const RuntimeLayout count = role(cluster_count, kDLInt, 64, input.batch);
    const RuntimeLayout flags = role(status, kDLUInt, 32, input.batch);
    const RuntimeLayout over = optional(sizes_overflow, kDLUInt, 8, input.batch);
    const RuntimeLayout size = sizes ? runtime_layout(sizes, kDLInt, 64) : RuntimeLayout{};
    if (sizes && (size.shape.size() != input.batch.size() + 1 ||
                  !std::equal(input.batch.begin(), input.batch.end(), size.shape.begin())))
      throw std::invalid_argument("DBSCAN sizes shape disagrees with points");
    const RuntimeLayout core = optional(core_mask, kDLUInt, 8, input.rows);
    const RuntimeLayout scratch =
        workspace ? runtime_layout(workspace, kDLUInt, 8) : RuntimeLayout{};
    disjoint({&input.values, &valid, &prior},
             {&out, &count, &flags, &size, &over, &core, &scratch});
    Clustering args{runtime_index(input.values),
                    runtime_index(valid),
                    runtime_index(prior),
                    runtime_index(out),
                    runtime_index(count),
                    runtime_index(flags),
                    runtime_index(size),
                    runtime_index(over),
                    input.items,
                    input.capacity,
                    min_points,
                    sizes ? size.shape.back() : 0,
                    input.features,
                    {},
                    ordered,
                    metric == CURF_DBSCAN_MANHATTAN,
                    false,
                    runtime_index(core)};
    bool active = false;
    for (int f = 0; f < input.features; ++f) {
      const double radius = radii[radius_count == 1 ? 0 : f];
      if (!std::isfinite(radius) || radius < 0)
        throw std::invalid_argument("Invalid DBSCAN radius");
      args.radii[f] = radius;
      active |= radius > 0;
    }
    if (!active && require_positive_radius)
      throw std::invalid_argument("DBSCAN requires a positive radius");
    args.all_axes_ignored = !active;
    const std::int64_t rows = elements(input.rows);
    if (rows) check_segmented_sort_size(input.items, input.capacity);
    check_stream_context(stream);
    ScratchArena arena;
    if (workspace) {
      arena = ScratchArena(scratch);
      arena.require(dbscan_workspace_size(input.items, input.capacity, sizes || ordered, stream));
    }
    if (input.bits == 32)
      cluster<float>(args, rows, sizes, stream, workspace ? &arena : nullptr);
    else
      cluster<double>(args, rows, sizes, stream, workspace ? &arena : nullptr);
  });
}

extern "C" curf_status curf_dbscan(const DLTensor* points,
                                   const DLTensor* valid_rows,
                                   const DLTensor* upstream_status,
                                   const double* radii,
                                   std::uint64_t radius_count,
                                   std::int64_t min_points,
                                   std::uint32_t ordering,
                                   const DLTensor* labels,
                                   const DLTensor* cluster_count,
                                   const DLTensor* status,
                                   const DLTensor* sizes,
                                   const DLTensor* sizes_overflow,
                                   cudaStream_t stream,
                                   curf_error* error) {
  return dbscan("curf_dbscan",
                true,
                points,
                valid_rows,
                upstream_status,
                radii,
                radius_count,
                min_points,
                ordering,
                labels,
                cluster_count,
                status,
                sizes,
                sizes_overflow,
                CURF_DBSCAN_EUCLIDEAN,
                nullptr,
                nullptr,
                stream,
                error);
}

extern "C" curf_status curf_dbscan_ex(const DLTensor* points,
                                      const DLTensor* valid_rows,
                                      const DLTensor* upstream_status,
                                      const double* radii,
                                      std::uint64_t radius_count,
                                      std::int64_t min_points,
                                      std::uint32_t ordering,
                                      const DLTensor* labels,
                                      const DLTensor* cluster_count,
                                      const DLTensor* status,
                                      const DLTensor* sizes,
                                      const DLTensor* sizes_overflow,
                                      std::uint32_t metric,
                                      const DLTensor* core_mask,
                                      cudaStream_t stream,
                                      curf_error* error) {
  return dbscan("curf_dbscan_ex",
                false,
                points,
                valid_rows,
                upstream_status,
                radii,
                radius_count,
                min_points,
                ordering,
                labels,
                cluster_count,
                status,
                sizes,
                sizes_overflow,
                metric,
                core_mask,
                nullptr,
                stream,
                error);
}

extern "C" curf_status curf_dbscan_workspace_size(std::int64_t collections,
                                                  std::int64_t capacity,
                                                  std::uint8_t histogram,
                                                  std::uint64_t* bytes,
                                                  cudaStream_t stream,
                                                  curf_error* error) {
  return guard_call("curf_dbscan_workspace_size", error, [&] {
    if (collections < 0 || capacity < 0 || histogram > 1 || !bytes)
      throw std::invalid_argument("Invalid DBSCAN workspace size query");
    if (capacity > CURF_DBSCAN_MAX_ROWS) unsupported("DBSCAN supports up to 16384 rows per batch");
    check_stream_context(stream);
    *bytes = dbscan_workspace_size(collections, capacity, histogram != 0, stream);
  });
}

extern "C" curf_status curf_dbscan_with_workspace(const DLTensor* points,
                                                  const DLTensor* valid_rows,
                                                  const DLTensor* upstream_status,
                                                  const double* radii,
                                                  std::uint64_t radius_count,
                                                  std::int64_t min_points,
                                                  std::uint32_t ordering,
                                                  const DLTensor* labels,
                                                  const DLTensor* cluster_count,
                                                  const DLTensor* status,
                                                  const DLTensor* sizes,
                                                  const DLTensor* sizes_overflow,
                                                  std::uint32_t metric,
                                                  const DLTensor* core_mask,
                                                  const DLTensor* workspace,
                                                  cudaStream_t stream,
                                                  curf_error* error) {
  if (!workspace)
    return guard_call("curf_dbscan_with_workspace", error, [] {
      throw std::invalid_argument("DBSCAN workspace is required");
    });
  return dbscan("curf_dbscan_with_workspace",
                false,
                points,
                valid_rows,
                upstream_status,
                radii,
                radius_count,
                min_points,
                ordering,
                labels,
                cluster_count,
                status,
                sizes,
                sizes_overflow,
                metric,
                core_mask,
                workspace,
                stream,
                error);
}

extern "C" curf_status curf_dbscan_requirements_query(const DLTensor* points,
                                                      std::int64_t capacity,
                                                      curf_dbscan_requirements* output,
                                                      std::int64_t* shapes,
                                                      std::uint64_t shape_capacity,
                                                      curf_error* error) {
  return guard_call("curf_dbscan_requirements_query", error, [&] {
    const auto input = point_layout(points, false);
    if (input.capacity > CURF_DBSCAN_MAX_ROWS)
      unsupported("DBSCAN supports up to 16384 rows per batch");
    Shape sizes = input.batch;
    sizes.push_back(capacity);
    const curf_dbscan_requirements result{requirement(input.rows, kDLInt, 64),
                                          requirement(input.batch, kDLInt, 64),
                                          requirement(input.batch, kDLUInt, 32),
                                          requirement(sizes, kDLInt, 64),
                                          requirement(input.batch, kDLUInt, 8)};
    publish_shapes(output,
                   sizeof(result),
                   points,
                   {&input.rows, &input.batch, &sizes},
                   shapes,
                   shape_capacity);
    *output = result;
  });
}

extern "C" curf_status curf_group_reduce(std::uint32_t op,
                                         const DLTensor* labels,
                                         const DLTensor* valid_rows,
                                         std::int64_t host_groups,
                                         const DLTensor* device_groups,
                                         const DLTensor* upstream_status,
                                         const DLTensor* points,
                                         const DLTensor* scores_or_weights,
                                         const DLTensor* supplied_centers,
                                         const DLTensor* representatives,
                                         const DLTensor* centers,
                                         const DLTensor* group_status,
                                         const DLTensor* status,
                                         cudaStream_t stream,
                                         curf_error* error) {
  return guard_call("curf_group_reduce", error, [&] {
    const bool score = op == CURF_GROUP_ARGMAX;
    const bool first = op == CURF_GROUP_FIRST;
    const bool centroid = op == CURF_GROUP_CENTROID;
    const bool supplied = op == CURF_GROUP_NEAREST_MEMBER;
    const bool combined = op == CURF_GROUP_NEAREST_CENTROID_MEMBER;
    if (!score && !first && !centroid && !supplied && !combined)
      throw std::invalid_argument("Unknown group reduction operation");
    if (host_groups < 0 || (device_groups && host_groups != 0))
      throw std::invalid_argument("Group count must be nonnegative and use one source");
    if ((first || score) == (points != nullptr))
      throw std::invalid_argument(
          "Points are required for centroid and nearest-member reductions only");
    if (supplied != (supplied_centers != nullptr))
      throw std::invalid_argument(
          "Supplied centers are required for nearest-member reduction only");
    if ((score && !scores_or_weights) || ((first || supplied) && scores_or_weights))
      throw std::invalid_argument(
          "Argmax requires scores; weights are optional for centroid-based reductions only");
    if (centroid == (representatives != nullptr))
      throw std::invalid_argument(
          "Representatives are required for every reduction except centroid");
    if ((centroid && !centers) || (centers && !centroid && !combined))
      throw std::invalid_argument(
          "Center output is required for centroid and optional for nearest-centroid-member");

    const RuntimeLayout ids = runtime_layout(labels, kDLInt, 64);
    if (ids.shape.empty()) throw std::invalid_argument("Group labels must have a row axis");
    const Shape batch(ids.shape.begin(), ids.shape.end() - 1);
    const PointLayout input = points ? point_layout(points, true) : PointLayout{};
    if (points && input.rows != ids.shape)
      throw std::invalid_argument("Group labels and point rows disagree");
    const int bits = points ? input.bits : score ? real_bits(scores_or_weights) : 32;
    const RuntimeLayout valid = optional(valid_rows, kDLInt, 64, batch);
    const RuntimeLayout prior = optional(upstream_status, kDLUInt, 32, batch);
    const RuntimeLayout groups = optional(device_groups, kDLInt, 64, batch);
    const RuntimeLayout weights = optional(scores_or_weights, kDLFloat, bits, ids.shape);
    const RuntimeLayout flags = role(status, kDLUInt, 32, batch);
    const RuntimeLayout selected =
        representatives ? runtime_layout(representatives, kDLInt, 64) : RuntimeLayout{};
    const RuntimeLayout center =
        centers ? runtime_layout(centers, kDLFloat, bits) : RuntimeLayout{};

    if (centroid && center.shape.empty())
      throw std::invalid_argument("Group centers must have a feature axis");
    Shape group_shape =
        centroid ? Shape(center.shape.begin(), center.shape.end() - 1) : selected.shape;
    if (group_shape.size() != batch.size() + 1 ||
        !std::equal(batch.begin(), batch.end(), group_shape.begin()))
      throw std::invalid_argument("Group output batch shape disagrees with labels");
    const auto capacity = group_shape.back();
    Shape center_shape = group_shape;
    center_shape.push_back(input.features);
    if (centers && center.shape != center_shape)
      throw std::invalid_argument("Group center shape disagrees with points or capacity");
    const RuntimeLayout src_centers = optional(supplied_centers, kDLFloat, bits, center_shape);
    const RuntimeLayout group_flags = optional(group_status, kDLUInt, 32, group_shape);
    disjoint({&ids, &input.values, &valid, &prior, &groups, &weights, &src_centers},
             {&selected, &center, &group_flags, &flags});

    check_stream_context(stream);
    const auto items = elements(batch);
    if (!items) return;
    const Reduction args{runtime_index(ids),
                         runtime_index(valid),
                         runtime_index(groups),
                         runtime_index(prior),
                         runtime_index(input.values),
                         runtime_index(weights),
                         runtime_index(src_centers),
                         runtime_index(selected),
                         runtime_index(center),
                         runtime_index(group_flags),
                         runtime_index(flags),
                         items,
                         ids.shape.back(),
                         host_groups,
                         capacity,
                         op,
                         input.features};
    const std::int64_t total = elements(group_shape);
    if (total && ids.count) check_segmented_sort_size(items, args.rows);
    initialize_group_status<<<blocks(items), threads, 0, stream>>>(args);
    cuda_check(cudaGetLastError());
    const std::uint64_t bytes = total ? checked_span_multiply(ids.count, sizeof(std::int64_t)) : 0;
    Scratch keys(bytes, stream), sorted_keys(bytes, stream);
    Scratch rows(bytes, stream), sorted_rows(bytes, stream);
    if (ids.count) {
      check_labels<<<blocks(ids.count), threads, 0, stream>>>(args,
                                                              ids.count,
                                                              keys.as<std::int64_t>(),
                                                              rows.as<std::int64_t>());
      cuda_check(cudaGetLastError());
      if (total)
        stable_segmented_sort_descending(keys.as<std::int64_t>(),
                                         sorted_keys.as<std::int64_t>(),
                                         rows.as<std::int64_t>(),
                                         sorted_rows.as<std::int64_t>(),
                                         items,
                                         args.rows,
                                         stream);
    }
    if (total) {
      if (bits == 32)
        reduce_groups<float><<<blocks(total), threads, 0, stream>>>(args,
                                                                    total,
                                                                    sorted_keys.as<std::int64_t>(),
                                                                    sorted_rows.as<std::int64_t>());
      else
        reduce_groups<double>
            <<<blocks(total), threads, 0, stream>>>(args,
                                                    total,
                                                    sorted_keys.as<std::int64_t>(),
                                                    sorted_rows.as<std::int64_t>());
      cuda_check(cudaGetLastError());
    }
    sorted_rows.close();
    rows.close();
    sorted_keys.close();
    keys.close();
  });
}

extern "C" curf_status curf_group_requirements_query(const DLTensor* labels,
                                                     const DLTensor* points,
                                                     std::int64_t capacity,
                                                     curf_group_requirements* output,
                                                     std::int64_t* shapes,
                                                     std::uint64_t shape_capacity,
                                                     curf_error* error) {
  return guard_call("curf_group_requirements_query", error, [&] {
    const RuntimeLayout ids = runtime_layout(labels, kDLInt, 64, false);
    if (ids.shape.empty()) throw std::invalid_argument("Group labels must have a row axis");
    const auto input = points ? point_layout(points, false) : PointLayout{};
    if (points && input.rows != ids.shape)
      throw std::invalid_argument("Group labels and point rows disagree");
    const Shape batch(ids.shape.begin(), ids.shape.end() - 1);
    Shape rows = batch;
    rows.push_back(capacity);
    Shape centers;
    curf_tensor_requirements center{};
    if (points) {
      centers = rows;
      centers.push_back(input.features);
      center = requirement(centers, kDLFloat, input.bits);
    }
    const curf_group_requirements result{requirement(rows, kDLInt, 64),
                                         center,
                                         requirement(rows, kDLUInt, 32),
                                         requirement(batch, kDLUInt, 32)};
    publish_shapes(output,
                   sizeof(result),
                   labels,
                   {&rows, &centers, &batch},
                   shapes,
                   shape_capacity,
                   points);
    *output = result;
  });
}
