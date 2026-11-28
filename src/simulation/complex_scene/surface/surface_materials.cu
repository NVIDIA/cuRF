// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The device side of a static surface's materials (see surface_materials.hpp): a stable
 *        least-significant-word-first radix sort of the rows' bits (three passes over the
 *        64-bit words), the run boundaries, an inclusive scan and a scatter.
 */
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cub/util_type.cuh>

#include "surface/surface_materials.hpp"

namespace curf::complex_scene {
  namespace {
    constexpr unsigned kThreads = 256;
    constexpr std::size_t kAlignment = 256;

    unsigned blocks_for(unsigned long long count) {
      return static_cast<unsigned>((count + kThreads - 1) / kThreads);
    }

    std::size_t aligned(std::size_t bytes) {
      return (bytes + kAlignment - 1) / kAlignment * kAlignment;
    }

    // The scratch layout of the table build for `count` rows: two key and two permutation
    // buffers, the flags and the scan, then the CUB storage.
    struct TableLayout {
      std::size_t keys_a, keys_b, perm_a, perm_b, flags, ids, storage, end;

      explicit TableLayout(std::size_t count) {
        keys_a = 0;
        keys_b = keys_a + aligned(count * sizeof(std::uint64_t));
        perm_a = keys_b + aligned(count * sizeof(std::uint64_t));
        perm_b = perm_a + aligned(count * sizeof(std::uint32_t));
        flags = perm_b + aligned(count * sizeof(std::uint32_t));
        ids = flags + aligned(count * sizeof(std::uint32_t));
        storage = ids + aligned(count * sizeof(std::uint32_t));
        std::size_t sort_bytes = 0, scan_bytes = 0;
        const int items = static_cast<int>(std::max<std::size_t>(count, 1));
        cub::DeviceRadixSort::SortPairs(nullptr,
                                        sort_bytes,
                                        static_cast<const std::uint64_t*>(nullptr),
                                        static_cast<std::uint64_t*>(nullptr),
                                        static_cast<const std::uint32_t*>(nullptr),
                                        static_cast<std::uint32_t*>(nullptr),
                                        items);
        cub::DeviceScan::InclusiveSum(nullptr,
                                      scan_bytes,
                                      static_cast<const std::uint32_t*>(nullptr),
                                      static_cast<std::uint32_t*>(nullptr),
                                      items);
        end = storage + aligned(std::max(sort_bytes, scan_bytes));
      }
    };

    std::size_t select_bytes(std::size_t box_cells) {
      std::size_t bytes = 0;
      cub::DeviceSelect::Flagged(nullptr,
                                 bytes,
                                 thrust::counting_iterator<std::uint32_t>(0),
                                 static_cast<const std::uint32_t*>(nullptr),
                                 static_cast<std::uint32_t*>(nullptr),
                                 static_cast<std::uint32_t*>(nullptr),
                                 static_cast<int>(std::max<std::size_t>(box_cells, 1)));
      return bytes;
    }

    template <class T>
    T* at(void* scratch, std::size_t offset) {
      return reinterpret_cast<T*>(static_cast<unsigned char*>(scratch) + offset);
    }

    __global__ void mark_kernel(BoxPatch patch, std::uint32_t box_nx, std::uint32_t* index) {
      const unsigned long long cell = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (cell >= std::size_t(patch.nx) * patch.ny) return;
      const std::uint32_t a = static_cast<std::uint32_t>(cell % patch.nx);
      const std::uint32_t b = static_cast<std::uint32_t>(cell / patch.nx);
      index[std::size_t(patch.j0 + b) * box_nx + (patch.i0 + a)] = 1u;
    }

    __device__ std::uint64_t word(const double* rows, std::uint32_t row, int column) {
      return static_cast<std::uint64_t>(__double_as_longlong(rows[3 * std::size_t(row) + column]));
    }

    __global__ void iota_kernel(std::uint32_t count, std::uint32_t* permutation) {
      const std::uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
      if (k < count) permutation[k] = k;
    }

    __global__ void gather_kernel(const double* rows,
                                  std::uint32_t count,
                                  const std::uint32_t* permutation,
                                  int column,
                                  std::uint64_t* keys) {
      const std::uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
      if (k < count) keys[k] = word(rows, permutation[k], column);
    }

    __global__ void refusal_kernel(const double* rows,
                                   std::uint32_t count,
                                   SurfaceMaterialSummary* summary) {
      const std::uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
      if (k >= count) return;
      const double* row = rows + 3 * std::size_t(k);
      const bool refused = !isfinite(row[0]) || !isfinite(row[1]) || !isfinite(row[2]) ||
                           row[1] > 0.0 || row[2] < 0.0;
      if (refused) atomicMin(&summary->first_refused, k);
    }

    __global__ void boundary_kernel(const double* rows,
                                    std::uint32_t count,
                                    const std::uint32_t* permutation,
                                    std::uint32_t* flags) {
      const std::uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
      if (k >= count) return;
      bool first = k == 0;
      for (int column = 0; column < 3 && !first; ++column)
        first = word(rows, permutation[k], column) != word(rows, permutation[k - 1], column);
      flags[k] = first ? 1u : 0u;
    }

    __global__ void scatter_kernel(const double* rows,
                                   std::uint32_t count,
                                   const std::uint32_t* cells,
                                   const std::uint32_t* permutation,
                                   const std::uint32_t* flags,
                                   const std::uint32_t* ids,
                                   PoSurface prototype,
                                   std::uint32_t* index,
                                   PoSurface* table,
                                   SurfaceMaterialSummary* summary) {
      const std::uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
      if (k >= count) return;
      const std::uint32_t row = permutation[k];
      const std::uint32_t entry = ids[k] - 1;
      index[cells[row]] = entry;
      if (flags[k] != 0) {
        PoSurface material = prototype;
        const double* values = rows + 3 * std::size_t(row);
        material.relative_permittivity = c128(values[0], values[1]);
        material.roughness_sigma_h_m = values[2];
        table[entry] = material;
      }
      if (k == count - 1) summary->entries = ids[k];
    }
  }  // namespace

  std::size_t surface_material_scratch_bytes(std::size_t box_cells, std::size_t covered) noexcept {
    return std::max(aligned(select_bytes(box_cells)), TableLayout(covered).end);
  }

  Status launch_surface_covered_cells(const std::vector<BoxPatch>& patches,
                                      std::uint32_t box_nx,
                                      std::size_t box_cells,
                                      std::uint32_t* index,
                                      std::uint32_t* cells,
                                      std::uint32_t* count,
                                      void* scratch,
                                      std::size_t scratch_bytes,
                                      cudaStream_t stream) noexcept {
    Status status =
        cuda_status(cudaMemsetAsync(index, 0, box_cells * sizeof(std::uint32_t), stream));
    if (is_ok(status)) status = cuda_status(cudaMemsetAsync(count, 0, sizeof(*count), stream));
    for (const BoxPatch& patch : patches) {
      const unsigned long long patch_cells = std::size_t(patch.nx) * patch.ny;
      if (!is_ok(status) || patch_cells == 0) continue;
      mark_kernel<<<blocks_for(patch_cells), kThreads, 0, stream>>>(patch, box_nx, index);
      status = launch_status();
    }
    if (!is_ok(status) || box_cells == 0) return status;
    std::size_t bytes = scratch_bytes;
    return cuda_status(cub::DeviceSelect::Flagged(scratch,
                                                  bytes,
                                                  thrust::counting_iterator<std::uint32_t>(0),
                                                  index,
                                                  cells,
                                                  count,
                                                  static_cast<int>(box_cells),
                                                  stream));
  }

  Status launch_surface_material_table(const double* rows,
                                       std::uint32_t count,
                                       const std::uint32_t* cells,
                                       const PoSurface& prototype,
                                       std::uint32_t* index,
                                       PoSurface* table,
                                       SurfaceMaterialSummary* summary,
                                       void* scratch,
                                       std::size_t scratch_bytes,
                                       cudaStream_t stream) noexcept {
    Status status = cuda_status(cudaMemsetAsync(summary, 0xff, sizeof(*summary), stream));
    if (is_ok(status))
      status = cuda_status(cudaMemsetAsync(&summary->entries, 0, sizeof(std::uint32_t), stream));
    if (!is_ok(status) || count == 0) return status;
    const TableLayout layout(count);
    if (layout.end > scratch_bytes)
      return failure(StatusCode::internal, "complex scene surface material scratch is too small");
    std::uint64_t* keys_a = at<std::uint64_t>(scratch, layout.keys_a);
    std::uint64_t* keys_b = at<std::uint64_t>(scratch, layout.keys_b);
    std::uint32_t* perm_a = at<std::uint32_t>(scratch, layout.perm_a);
    std::uint32_t* perm_b = at<std::uint32_t>(scratch, layout.perm_b);
    std::uint32_t* flags = at<std::uint32_t>(scratch, layout.flags);
    std::uint32_t* ids = at<std::uint32_t>(scratch, layout.ids);
    void* storage = at<void>(scratch, layout.storage);
    const std::size_t storage_bytes = scratch_bytes - layout.storage;
    const unsigned blocks = blocks_for(count);

    refusal_kernel<<<blocks, kThreads, 0, stream>>>(rows, count, summary);
    iota_kernel<<<blocks, kThreads, 0, stream>>>(count, perm_a);
    status = launch_status();
    // Stable passes from the least significant word (sigma_h) to the most (Re eps): the
    // permutation ends sorted by (Re, Im, sigma_h) bits, ties in cell order.
    for (int column = 2; column >= 0 && is_ok(status); --column) {
      gather_kernel<<<blocks, kThreads, 0, stream>>>(rows, count, perm_a, column, keys_a);
      std::size_t bytes = storage_bytes;
      status = launch_status();
      if (is_ok(status))
        status = cuda_status(cub::DeviceRadixSort::SortPairs(storage,
                                                             bytes,
                                                             keys_a,
                                                             keys_b,
                                                             perm_a,
                                                             perm_b,
                                                             static_cast<int>(count),
                                                             0,
                                                             64,
                                                             stream));
      std::swap(perm_a, perm_b);
    }
    if (!is_ok(status)) return status;
    boundary_kernel<<<blocks, kThreads, 0, stream>>>(rows, count, perm_a, flags);
    status = launch_status();
    std::size_t bytes = storage_bytes;
    if (is_ok(status))
      status = cuda_status(cub::DeviceScan::InclusiveSum(storage,
                                                         bytes,
                                                         flags,
                                                         ids,
                                                         static_cast<int>(count),
                                                         stream));
    if (!is_ok(status)) return status;
    scatter_kernel<<<blocks, kThreads, 0, stream>>>(rows,
                                                    count,
                                                    cells,
                                                    perm_a,
                                                    flags,
                                                    ids,
                                                    prototype,
                                                    index,
                                                    table,
                                                    summary);
    return launch_status();
  }

}  // namespace curf::complex_scene
