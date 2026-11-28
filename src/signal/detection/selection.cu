// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cub/device/device_scan.cuh>

#include "common/processing/c_api_guard.hpp"
#include "segmented.cuh"
#include "selection.cuh"

namespace curf::detail::detection {
  namespace {
    __global__ void clear_status(RuntimeIndex status, std::int64_t items) {
      for (std::int64_t item = blockIdx.x * blockDim.x + threadIdx.x; item < items;
           item += blockDim.x * gridDim.x)
        write<std::uint32_t>(status, item, 0);
    }

    template <typename T>
    __device__ bool peak_at(std::int64_t index,
                            T cut,
                            const RuntimeIndex& values,
                            const RuntimeIndex& candidates,
                            const Neighborhood& window) {
      std::int64_t cursor[62]{}, widths[62]{};
      std::int64_t neighbor = index;
      for (int axis = 0; axis < window.rank; ++axis) {
        const std::int64_t stride = window.strides[axis];
        const std::int64_t radius = window.radii[axis];
        const std::int64_t coordinate = (index / stride) % window.extents[axis];
        const std::int64_t below = min(radius, coordinate);
        const std::int64_t above = min(radius, window.extents[axis] - 1 - coordinate);
        neighbor -= below * stride;
        widths[axis] = below + above;
      }

      for (;;) {
        if (neighbor != index && (!candidates.data || read<std::uint8_t>(candidates, neighbor))) {
          const T other = read<T>(values, neighbor);
          if (isfinite(other) && (other > cut || (other == cut && neighbor < index))) return false;
        }
        int axis = window.rank - 1;
        while (axis >= 0 && cursor[axis] == widths[axis]) {
          neighbor -= cursor[axis] * window.strides[axis];
          cursor[axis--] = 0;
        }
        if (axis < 0) return true;
        ++cursor[axis];
        neighbor += window.strides[axis];
      }
    }

    template <typename T>
    __global__ void peak_kernel(RuntimeIndex values,
                                RuntimeIndex mask,
                                RuntimeIndex output,
                                std::int64_t count,
                                Neighborhood window) {
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
           index += gridDim.x * blockDim.x) {
        bool peak = false;
        if (!mask.data || read<std::uint8_t>(mask, index)) {
          const T cut = read<T>(values, index);
          peak = isfinite(cut) && peak_at(index, cut, values, mask, window);
        }
        write<std::uint8_t>(output, index, peak);
      }
    }

    struct Selection {
      RuntimeIndex mask, values, coordinates, written, overflow, status;
      std::int64_t items, cells, capacity;
      int grid_rank;
      std::int64_t shape[62];
    };

    template <typename T, bool Ranked>
    __global__ void classify(Selection op,
                             std::int64_t total,
                             std::int64_t* prefix,
                             T* keys,
                             std::int64_t* indices) {
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < total;
           index += gridDim.x * blockDim.x) {
        bool valid = read<std::uint8_t>(op.mask, index) != 0;
        if constexpr (Ranked) {
          T value = valid ? read<T>(op.values, index) : -static_cast<T>(CUDART_INF);
          if (valid && !isfinite(value)) {
            flag(op.status, index / op.cells, CURF_SPARSE_INVALID_VALUE);
            valid = false;
          }
          // Normalize signed zero. Stable radix sorting then preserves logical ties.
          if (keys) {
            keys[index] = valid ? (value == 0 ? T{0} : value) : -static_cast<T>(CUDART_INF);
            indices[index] = index;
          }
        }
        if (prefix) prefix[index] = valid;
      }
    }

    template <typename T>
    __global__ void finish_selection(Selection op,
                                     const std::int64_t* prefix,
                                     const T* sorted_keys,
                                     std::uint32_t partial) {
      for (std::int64_t item = blockIdx.x * blockDim.x + threadIdx.x; item < op.items;
           item += gridDim.x * blockDim.x) {
        std::int64_t eligible = 0;
        if (op.cells) {
          const std::int64_t begin = item * op.cells;
          if (sorted_keys) {
            std::int64_t first = 0, last = op.cells;
            while (first < last) {
              const std::int64_t mid = first + (last - first) / 2;
              if (isfinite(sorted_keys[begin + mid]))
                first = mid + 1;
              else
                last = mid;
            }
            eligible = first;
          } else {
            eligible = prefix[begin + op.cells - 1] - (begin ? prefix[begin - 1] : 0);
          }
        }
        const bool overflow = eligible > op.capacity;
        write<std::int64_t>(op.written, item, min(eligible, op.capacity));
        write<std::uint8_t>(op.overflow, item, overflow);
        if (overflow && partial == CURF_REQUIRE_COMPLETE)
          flag(op.status, item, CURF_SPARSE_INCOMPLETE);
      }
    }

    __device__ void emit(const Selection& op, std::int64_t row, std::int64_t cell) {
      for (int axis = op.grid_rank - 1; axis >= 0; --axis) {
        const std::int64_t coordinate = cell < 0 ? -1 : cell % op.shape[axis];
        write<std::int64_t>(op.coordinates, row * op.grid_rank + axis, coordinate);
        if (cell >= 0) cell /= op.shape[axis];
      }
    }

    __global__ void emit_rows(Selection op, std::int64_t rows, const std::int64_t* ranked) {
      for (std::int64_t row = blockIdx.x * blockDim.x + threadIdx.x; row < rows;
           row += gridDim.x * blockDim.x) {
        const std::int64_t item = row / op.capacity;
        const std::int64_t position = row % op.capacity;
        const std::int64_t written = read<std::int64_t>(op.written, item);
        if (position >= written)
          emit(op, row, -1);
        else if (ranked) {
          const std::int64_t base = item * op.cells;
          emit(op, row, ranked[base + position] - base);
        }
      }
    }

    __global__ void scatter_scan(Selection op, std::int64_t total, const std::int64_t* prefix) {
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < total;
           index += gridDim.x * blockDim.x) {
        const std::int64_t before = index ? prefix[index - 1] : 0;
        if (prefix[index] == before) continue;
        const std::int64_t item = index / op.cells;
        const std::int64_t base = item * op.cells;
        const std::int64_t row = before - (base ? prefix[base - 1] : 0);
        if (row < op.capacity) emit(op, item * op.capacity + row, index - base);
      }
    }

    std::size_t scan_bytes(std::int64_t total, cudaStream_t stream) {
      if (!total) return 0;
      std::int64_t* prefix = nullptr;
      std::size_t bytes = 0;
      cuda_check(cub::DeviceScan::InclusiveSum(nullptr, bytes, prefix, prefix, total, stream));
      return bytes;
    }

    std::uint64_t scan_workspace_size(std::int64_t total, cudaStream_t stream) {
      ScratchArena arena;
      arena.take(checked_span_multiply(total, sizeof(std::int64_t)));
      arena.take(scan_bytes(total, stream));
      return arena.used();
    }

    template <typename T>
    void select(const Selection& op,
                std::int64_t total,
                std::int64_t rows,
                bool ranked,
                std::uint32_t partial,
                cudaStream_t stream,
                ScratchArena* arena) {
      const bool sort = ranked && total && op.capacity;
      const std::uint64_t index_bytes = checked_span_multiply(total, sizeof(std::int64_t));
      const std::uint64_t key_bytes = checked_span_multiply(total, sizeof(T));
      Scratch prefix(sort ? 0 : index_bytes, stream, arena);
      Scratch keys(sort ? key_bytes : 0, stream), sorted_keys(sort ? key_bytes : 0, stream);
      Scratch indices(sort ? index_bytes : 0, stream),
          sorted_indices(sort ? index_bytes : 0, stream);
      if (total) {
        if (ranked)
          classify<T, true><<<blocks(total), threads, 0, stream>>>(op,
                                                                   total,
                                                                   prefix.as<std::int64_t>(),
                                                                   keys.as<T>(),
                                                                   indices.as<std::int64_t>());
        else
          classify<T, false><<<blocks(total), threads, 0, stream>>>(op,
                                                                    total,
                                                                    prefix.as<std::int64_t>(),
                                                                    nullptr,
                                                                    nullptr);
        cuda_check(cudaGetLastError());
        if (!sort) {
          std::size_t bytes = scan_bytes(total, stream);
          auto* sums = prefix.as<std::int64_t>();
          Scratch scan(bytes, stream, arena);
          cuda_check(
              cub::DeviceScan::InclusiveSum(scan.as<void>(), bytes, sums, sums, total, stream));
          scan.close();
        }
        if (sort) {
          stable_segmented_sort_descending(keys.as<T>(),
                                           sorted_keys.as<T>(),
                                           indices.as<std::int64_t>(),
                                           sorted_indices.as<std::int64_t>(),
                                           op.items,
                                           op.cells,
                                           stream);
        }
      }
      finish_selection<T><<<blocks(op.items), threads, 0, stream>>>(op,
                                                                    prefix.as<std::int64_t>(),
                                                                    sorted_keys.as<T>(),
                                                                    partial);
      cuda_check(cudaGetLastError());
      if (rows) {
        emit_rows<<<blocks(rows), threads, 0, stream>>>(op,
                                                        rows,
                                                        sorted_indices.as<std::int64_t>());
        cuda_check(cudaGetLastError());
        if (!ranked && total) {
          scatter_scan<<<blocks(total), threads, 0, stream>>>(op, total, prefix.as<std::int64_t>());
          cuda_check(cudaGetLastError());
        }
      }
      sorted_indices.close();
      indices.close();
      sorted_keys.close();
      keys.close();
      prefix.close();
    }
  }  // namespace

  void check_ranked_selection(const Grid& grid, const Coordinates& output, std::uint32_t ordering) {
    if (ordering == CURF_DETECTION_POWER_DESCENDING && output.capacity && grid.cells)
      check_segmented_sort_size(grid.items, grid.cells);
  }

  void initialize_status(RuntimeIndex status, std::int64_t items, cudaStream_t stream) {
    if (!status.data || !items) return;
    clear_status<<<blocks(items), threads, 0, stream>>>(status, items);
    cuda_check(cudaGetLastError());
  }

  void peaks(int bits,
             RuntimeIndex values,
             RuntimeIndex mask,
             RuntimeIndex output,
             std::int64_t count,
             const Neighborhood& neighborhood,
             cudaStream_t stream) {
    if (!count) return;
    if (bits == 32)
      peak_kernel<float>
          <<<blocks(count), threads, 0, stream>>>(values, mask, output, count, neighborhood);
    else
      peak_kernel<double>
          <<<blocks(count), threads, 0, stream>>>(values, mask, output, count, neighborhood);
    cuda_check(cudaGetLastError());
  }

  void compact(int bits,
               RuntimeIndex mask,
               RuntimeIndex values,
               const Grid& grid,
               const Coordinates& output,
               std::uint32_t ordering,
               std::uint32_t partial,
               cudaStream_t stream,
               ScratchArena* arena) {
    if (!grid.items) return;
    const bool ranked = ordering == CURF_DETECTION_POWER_DESCENDING;
    const std::int64_t total = grid.items * grid.cells;
    const std::int64_t rows = grid.items * output.capacity;
    Selection args{mask,
                   values,
                   runtime_index(output.coordinates),
                   runtime_index(output.count),
                   runtime_index(output.overflow),
                   runtime_index(output.status),
                   grid.items,
                   grid.cells,
                   output.capacity,
                   static_cast<int>(grid.extents.size()),
                   {}};
    std::copy(grid.extents.begin(), grid.extents.end(), args.shape);
    if (bits == 32)
      select<float>(args, total, rows, ranked, partial, stream, arena);
    else
      select<double>(args, total, rows, ranked, partial, stream, arena);
  }
}  // namespace curf::detail::detection

using namespace curf::detail;
using namespace curf::detail::detection;

extern "C" curf_status curf_local_maxima(const DLTensor* values,
                                         const DLTensor* candidates,
                                         const std::int32_t* axes,
                                         const std::int64_t* radii,
                                         std::uint32_t axis_count,
                                         const DLTensor* maxima,
                                         cudaStream_t stream,
                                         curf_error* error) {
  return guard_call("curf_local_maxima", error, [&] {
    const int bits = real_bits(values);
    auto input = runtime_layout(values, kDLFloat, bits);
    auto mask = optional(candidates, kDLUInt, 8, input.shape);
    auto output = role(maxima, kDLUInt, 8, input.shape);
    disjoint({&input, &mask}, {&output});
    const auto window = neighborhood(input.shape, axes, radii, axis_count);
    check_stream_context(stream);
    peaks(bits,
          runtime_index(input),
          runtime_index(mask),
          runtime_index(output),
          input.count,
          window,
          stream);
  });
}

extern "C" curf_status curf_local_maxima_requirements(const DLTensor* values,
                                                      const std::int32_t* axes,
                                                      const std::int64_t* radii,
                                                      std::uint32_t axis_count,
                                                      curf_tensor_requirements* output,
                                                      std::int64_t* shapes,
                                                      std::uint64_t shape_capacity,
                                                      curf_error* error) {
  return guard_call("curf_local_maxima_requirements", error, [&] {
    const auto input = runtime_layout(values, kDLFloat, real_bits(values), false);
    static_cast<void>(neighborhood(input.shape, axes, radii, axis_count));
    const auto result = requirement(input.shape, kDLUInt, 8);
    publish_shapes(output,
                   sizeof(result),
                   values,
                   {&input.shape},
                   shapes,
                   shape_capacity,
                   nullptr,
                   {metadata_region_for(std::span(axes, axis_count)),
                    metadata_region_for(std::span(radii, axis_count))});
    *output = result;
  });
}

static curf_status compact_detections(const DLTensor* mask,
                                      const DLTensor* values,
                                      std::uint32_t grid_rank,
                                      const DLTensor* coords,
                                      const DLTensor* written_count,
                                      const DLTensor* overflow,
                                      const DLTensor* status,
                                      std::uint32_t ordering,
                                      std::uint32_t partial,
                                      const DLTensor* workspace,
                                      cudaStream_t stream,
                                      curf_error* error) {
  const auto* operation =
      workspace ? "curf_compact_detections_scan_with_workspace" : "curf_compact_detections";
  return guard_call(operation, error, [&] {
    check_selection(ordering, partial);
    const auto candidates = runtime_layout(mask, kDLUInt, 8);
    const bool ranked = ordering == CURF_DETECTION_POWER_DESCENDING;
    const int bits = values || ranked ? real_bits(values) : 32;
    const auto power = optional(values, kDLFloat, bits, candidates.shape);
    const auto layout = grid(candidates.shape, grid_rank);
    const auto output = coordinates(layout, coords, written_count, overflow, status);
    check_ranked_selection(layout, output, ordering);
    const RuntimeLayout scratch =
        workspace ? runtime_layout(workspace, kDLUInt, 8) : RuntimeLayout{};
    disjoint({&candidates, &power},
             {&output.coordinates, &output.count, &output.overflow, &output.status, &scratch});
    check_stream_context(stream);
    ScratchArena arena;
    if (workspace) {
      arena = ScratchArena(scratch);
      arena.require(scan_workspace_size(candidates.count, stream));
    }
    initialize_status(runtime_index(output.status), layout.items, stream);
    compact(bits,
            runtime_index(candidates),
            runtime_index(power),
            layout,
            output,
            ordering,
            partial,
            stream,
            workspace ? &arena : nullptr);
  });
}

extern "C" curf_status curf_compact_detections(const DLTensor* mask,
                                               const DLTensor* values,
                                               std::uint32_t grid_rank,
                                               const DLTensor* coords,
                                               const DLTensor* written_count,
                                               const DLTensor* overflow,
                                               const DLTensor* status,
                                               std::uint32_t ordering,
                                               std::uint32_t partial,
                                               cudaStream_t stream,
                                               curf_error* error) {
  return compact_detections(mask,
                            values,
                            grid_rank,
                            coords,
                            written_count,
                            overflow,
                            status,
                            ordering,
                            partial,
                            nullptr,
                            stream,
                            error);
}

extern "C" curf_status curf_compact_detections_scan_workspace_size(std::int64_t cells,
                                                                   std::uint64_t* bytes,
                                                                   cudaStream_t stream,
                                                                   curf_error* error) {
  return guard_call("curf_compact_detections_scan_workspace_size", error, [&] {
    if (cells < 0 || !bytes) throw std::invalid_argument("Invalid scan workspace size query");
    check_stream_context(stream);
    *bytes = scan_workspace_size(cells, stream);
  });
}

extern "C" curf_status curf_compact_detections_scan_with_workspace(const DLTensor* mask,
                                                                   std::uint32_t grid_rank,
                                                                   const DLTensor* coordinates,
                                                                   const DLTensor* written_count,
                                                                   const DLTensor* overflow,
                                                                   const DLTensor* status,
                                                                   std::uint32_t partial,
                                                                   const DLTensor* workspace,
                                                                   cudaStream_t stream,
                                                                   curf_error* error) {
  if (!workspace)
    return guard_call("curf_compact_detections_scan_with_workspace", error, [] {
      throw std::invalid_argument("Scan workspace is required");
    });
  return compact_detections(mask,
                            nullptr,
                            grid_rank,
                            coordinates,
                            written_count,
                            overflow,
                            status,
                            CURF_DETECTION_SCAN_ORDER,
                            partial,
                            workspace,
                            stream,
                            error);
}

extern "C" curf_status curf_compact_detections_requirements(const DLTensor* mask,
                                                            std::uint32_t grid_rank,
                                                            std::int64_t capacity,
                                                            curf_sparse_requirements* output,
                                                            std::int64_t* shapes,
                                                            std::uint64_t shape_capacity,
                                                            curf_error* error) {
  return guard_call("curf_compact_detections_requirements", error, [&] {
    const auto candidates = runtime_layout(mask, kDLUInt, 8, false);
    const auto layout = grid(candidates.shape, grid_rank);
    Shape coords = layout.batch;
    coords.insert(coords.end(), {capacity, grid_rank});
    const curf_sparse_requirements result{requirement(coords, kDLInt, 64),
                                          requirement(layout.batch, kDLInt, 64),
                                          requirement(layout.batch, kDLUInt, 8),
                                          requirement(layout.batch, kDLUInt, 32)};
    publish_shapes(output, sizeof(result), mask, {&coords, &layout.batch}, shapes, shape_capacity);
    *output = result;
  });
}
