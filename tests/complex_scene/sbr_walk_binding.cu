// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The count and list harnesses mirror how count_kernel and select_kernel (sbr/evaluate.cu)
// call stage_entries and walk_entries: an entry at level 0 has one cell, taken by its own
// thread; the entries above level 0 are walked by their warp, kSlots at a time.

#include <algorithm>
#include <cstddef>
#include <curf_internal/device_buffer.hpp>

#include "sbr/walk.cuh"
#include "sbr_walk_binding.hpp"

namespace complex_scene_test {

  namespace {

    namespace detail = curf::complex_scene::sbr_detail;
    using curf::internal::DeviceBuffer;

    constexpr unsigned kThreadsPerBlock = 128;
    constexpr unsigned kAllLanes = 0xffffffffu;

    unsigned block_count(std::size_t count) {
      return static_cast<unsigned>((count + kThreadsPerBlock - 1) / kThreadsPerBlock);
    }

    template <int MaxOrder>
    __global__ void count_walk_kernel(const WalkEntry* entries,
                                      std::size_t count,
                                      double margin_m,
                                      std::uint64_t* counts) {
      using Stage = detail::WalkStage<MaxOrder, kThreadsPerBlock>;
      __shared__ Stage stage;
      const std::size_t entry = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      const unsigned lane = threadIdx.x % 32;
      const unsigned warp = threadIdx.x / 32;
      if (entry - lane >= count) return;
      const WalkEntry item = entry < count ? entries[entry] : WalkEntry{};
      std::uint64_t kept = item.level == 0 ? 1 : 0;
      for (unsigned pending = __ballot_sync(kAllLanes, item.level > 0); pending != 0;) {
        const unsigned batch = detail::lowest_bits(pending, Stage::kSlots);
        pending &= ~batch;
        detail::stage_entries(stage,
                              batch,
                              item.exit_m,
                              item.half_spaces,
                              item.half_space_count,
                              item.level,
                              0u,
                              0,
                              0,
                              0);
        detail::walk_entries(stage, margin_m, 0, nullptr, nullptr);
        if ((batch >> lane) & 1u) kept = stage.walked[warp][__popc(batch & ((1u << lane) - 1u))];
        __syncwarp();
      }
      if (entry < count) counts[entry] = kept;
    }

    template <int MaxOrder>
    __global__ void list_walk_kernel(const WalkEntry* entries,
                                     const std::uint64_t* entry_ends,
                                     std::size_t count,
                                     double margin_m,
                                     std::uint64_t first_cell,
                                     std::uint64_t window,
                                     std::uint32_t* cell_entries,
                                     std::uint32_t* cell_indices) {
      using Stage = detail::WalkStage<MaxOrder, kThreadsPerBlock>;
      __shared__ Stage stage;
      const std::size_t entry = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      const unsigned lane = threadIdx.x % 32;
      if (entry - lane >= count) return;
      const WalkEntry item = entry < count ? entries[entry] : WalkEntry{};
      const std::uint64_t window_end = first_cell + window;
      std::uint64_t entry_begin = 0, begin = 0, end = 0;
      bool listed = false;
      if (entry < count) {
        entry_begin = entry > 0 ? entry_ends[entry - 1] : 0;
        listed = entry_begin < entry_ends[entry] && entry_begin < window_end &&
                 entry_ends[entry] > first_cell;
        begin = entry_begin > first_cell ? entry_begin : first_cell;
        end = entry_ends[entry] < window_end ? entry_ends[entry] : window_end;
      }
      if (listed && item.level == 0 && entry_begin >= begin) {
        cell_entries[std::size_t(entry_begin - first_cell)] = std::uint32_t(entry);
        cell_indices[std::size_t(entry_begin - first_cell)] = 0;
      }
      for (unsigned pending = __ballot_sync(kAllLanes, listed && item.level > 0); pending != 0;) {
        const unsigned batch = detail::lowest_bits(pending, Stage::kSlots);
        pending &= ~batch;
        detail::stage_entries(stage,
                              batch,
                              item.exit_m,
                              item.half_spaces,
                              item.half_space_count,
                              item.level,
                              std::uint32_t(entry),
                              entry_begin,
                              begin,
                              end);
        detail::walk_entries(stage, margin_m, first_cell, cell_entries, cell_indices);
        __syncwarp();
      }
    }

    template <int MaxOrder>
    curf::Status walk(const std::vector<WalkEntry>& entries,
                      double margin_m,
                      std::uint64_t window,
                      std::vector<std::uint64_t>& counts,
                      std::vector<std::uint32_t>& cell_entries,
                      std::vector<std::uint32_t>& cell_indices) {
      const std::size_t count = entries.size();
      counts.assign(count, 0);
      cell_entries.clear();
      cell_indices.clear();
      if (count == 0) return curf::success();
      DeviceBuffer device_entries, device_counts, device_list_entries, device_list_indices;
      curf::Status status = queue_upload(entries, device_entries, nullptr);
      if (curf::is_ok(status)) status = device_counts.reserve(count * sizeof(std::uint64_t));
      if (!curf::is_ok(status)) return status;
      auto* counted = static_cast<std::uint64_t*>(device_counts.data());
      count_walk_kernel<MaxOrder><<<block_count(count), kThreadsPerBlock>>>(
          static_cast<const WalkEntry*>(device_entries.data()),
          count,
          margin_m,
          counted);
      status = curf::launch_status();
      if (curf::is_ok(status))
        status = curf::cuda_status(cudaMemcpy(counts.data(),
                                              counted,
                                              count * sizeof(std::uint64_t),
                                              cudaMemcpyDeviceToHost));
      if (!curf::is_ok(status)) return status;

      // The listing reads the inclusive sum of the counts, as select_kernel reads entry_ends.
      std::vector<std::uint64_t> ends(count);
      std::uint64_t total = 0;
      for (std::size_t entry = 0; entry < count; ++entry) ends[entry] = total += counts[entry];
      status = queue_upload(ends, device_counts, nullptr);
      if (curf::is_ok(status)) status = device_list_entries.reserve(window * sizeof(std::uint32_t));
      if (curf::is_ok(status)) status = device_list_indices.reserve(window * sizeof(std::uint32_t));
      if (!curf::is_ok(status)) return status;
      auto* list_entries = static_cast<std::uint32_t*>(device_list_entries.data());
      auto* list_indices = static_cast<std::uint32_t*>(device_list_indices.data());
      cell_entries.resize(total);
      cell_indices.resize(total);
      for (std::uint64_t first = 0; curf::is_ok(status) && first < total; first += window) {
        const std::size_t listed = static_cast<std::size_t>(std::min(window, total - first));
        // Unlisted positions read back as all ones.
        status = curf::cuda_status(cudaMemset(list_entries, 0xff, window * sizeof(std::uint32_t)));
        if (curf::is_ok(status))
          status =
              curf::cuda_status(cudaMemset(list_indices, 0xff, window * sizeof(std::uint32_t)));
        if (!curf::is_ok(status)) break;
        list_walk_kernel<MaxOrder><<<block_count(count), kThreadsPerBlock>>>(
            static_cast<const WalkEntry*>(device_entries.data()),
            static_cast<const std::uint64_t*>(device_counts.data()),
            count,
            margin_m,
            first,
            window,
            list_entries,
            list_indices);
        status = curf::launch_status();
        if (curf::is_ok(status))
          status = curf::cuda_status(cudaMemcpy(cell_entries.data() + first,
                                                list_entries,
                                                listed * sizeof(std::uint32_t),
                                                cudaMemcpyDeviceToHost));
        if (curf::is_ok(status))
          status = curf::cuda_status(cudaMemcpy(cell_indices.data() + first,
                                                list_indices,
                                                listed * sizeof(std::uint32_t),
                                                cudaMemcpyDeviceToHost));
      }
      return status;
    }

  }  // namespace

  curf::Status walk_on_device(const std::vector<WalkEntry>& entries,
                              int max_order,
                              double margin_m,
                              std::uint64_t window,
                              std::vector<std::uint64_t>& counts,
                              std::vector<std::uint32_t>& cell_entries,
                              std::vector<std::uint32_t>& cell_indices) {
    if (window == 0)
      return curf::failure(curf::StatusCode::invalid_argument, "walk: window is zero");
    for (const WalkEntry& entry : entries)
      if (entry.half_space_count < 0 ||
          entry.half_space_count > sbr_math::kHalfSpacesPerFace * (max_order - 1) ||
          entry.level > sbr_math::kMaximumPhaseLevel)
        return curf::failure(curf::StatusCode::invalid_argument, "walk: entry out of range");
    if (max_order == 2)
      return walk<2>(entries, margin_m, window, counts, cell_entries, cell_indices);
    if (max_order == 3)
      return walk<3>(entries, margin_m, window, counts, cell_entries, cell_indices);
    if (max_order == curf::complex_scene::kMaxBounces)
      return walk<curf::complex_scene::kMaxBounces>(entries,
                                                    margin_m,
                                                    window,
                                                    counts,
                                                    cell_entries,
                                                    cell_indices);
    return curf::failure(curf::StatusCode::invalid_argument, "walk: unsupported max_order");
  }

}  // namespace complex_scene_test
