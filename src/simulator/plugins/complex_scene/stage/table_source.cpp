// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Process-wide caches of scattering-center tables: one host copy per file and one device copy
// per host copy, each kept only while something holds it.

#include "stage/table_source.hpp"

#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <map>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

namespace curf::complex_scene {
  namespace {
    std::mutex& cache_mutex() {
      static std::mutex mutex;
      return mutex;
    }

    std::map<std::string, std::weak_ptr<const LoadedTable>>& host_cache() {
      static std::map<std::string, std::weak_ptr<const LoadedTable>> cache;
      return cache;
    }

    std::map<const LoadedTable*, std::weak_ptr<const DeviceTable>>& device_cache() {
      static std::map<const LoadedTable*, std::weak_ptr<const DeviceTable>> cache;
      return cache;
    }

    std::atomic<std::uint64_t>& upload_count() {
      static std::atomic<std::uint64_t> count{0};
      return count;
    }

    // The absolute, normal path and, when the file can be stat'ed, its size, modification time
    // and inode: a file replaced or rewritten under the same path is read again rather than
    // served from a copy something still holds.
    std::string cache_key(const std::string& path, std::string& absolute_path) {
      std::error_code error;
      const std::filesystem::path absolute = std::filesystem::absolute(path, error);
      absolute_path = error ? path : absolute.lexically_normal().string();
      struct stat status {};
      if (::stat(absolute_path.c_str(), &status) != 0) return absolute_path;
      return absolute_path + '\n' + std::to_string(status.st_size) + '\n' +
             std::to_string(status.st_mtim.tv_sec) + '.' + std::to_string(status.st_mtim.tv_nsec) +
             '\n' + std::to_string(status.st_ino);
    }

    // The largest bin and a sphere around every center and the mesh origin.
    void derive(LoadedTable& loaded) {
      const scatterer_table::Table& table = loaded.table;
      for (std::size_t bin = 0; bin + 1 < table.bin_offsets.size(); ++bin)
        loaded.max_bin_centers =
            std::max<std::size_t>(loaded.max_bin_centers,
                                  table.bin_offsets[bin + 1] - table.bin_offsets[bin]);
      double lowest[3] = {0, 0, 0}, highest[3] = {0, 0, 0};
      for (const std::array<float, 3>& p : table.positions)
        for (int j = 0; j < 3; ++j) {
          lowest[j] = std::min(lowest[j], static_cast<double>(p[j]));
          highest[j] = std::max(highest[j], static_cast<double>(p[j]));
        }
      loaded.center_m = {0.5 * (lowest[0] + highest[0]),
                         0.5 * (lowest[1] + highest[1]),
                         0.5 * (lowest[2] + highest[2])};
      const auto distance = [&loaded](double x, double y, double z) {
        return std::hypot(x - loaded.center_m.x, y - loaded.center_m.y, z - loaded.center_m.z);
      };
      loaded.radius_m = distance(0, 0, 0);
      for (const std::array<float, 3>& p : table.positions)
        loaded.radius_m = std::max(loaded.radius_m, distance(p[0], p[1], p[2]));
    }
  }  // namespace

  std::shared_ptr<const LoadedTable> load_scatterer_table(const std::string& path,
                                                          std::string& error) {
    std::string absolute;
    const std::string key = cache_key(path, absolute);
    const std::lock_guard<std::mutex> lock(cache_mutex());
    if (std::shared_ptr<const LoadedTable> held = host_cache()[key].lock()) return held;
    auto loaded = std::make_shared<LoadedTable>();
    loaded->path = absolute;
    if (!scatterer_table::read_table(absolute, loaded->table, error)) return nullptr;
    derive(*loaded);
    std::shared_ptr<const LoadedTable> result = std::move(loaded);
    host_cache()[key] = result;
    return result;
  }

  Status device_scatterer_table(const std::shared_ptr<const LoadedTable>& table,
                                std::shared_ptr<const DeviceTable>& out) noexcept {
    try {
      if (!table) return invalid("complex scene table is not loaded");
      const std::lock_guard<std::mutex> lock(cache_mutex());
      if (std::shared_ptr<const DeviceTable> held = device_cache()[table.get()].lock()) {
        out = std::move(held);
        return success();
      }
      const scatterer_table::Table& host = table->table;
      const std::size_t centers = host.positions.size();
      auto device = std::make_shared<DeviceTable>();
      Status status = device->positions_m.reserve(centers * sizeof(std::array<float, 3>));
      if (is_ok(status))
        status = device->scattering.reserve(centers * sizeof(scatterer_table::Scattering));
      if (is_ok(status)) status = device->bounce_orders.reserve(centers);
      if (is_ok(status) && centers > 0)
        status = cuda_status(cudaMemcpy(device->positions_m.data(),
                                        host.positions.data(),
                                        centers * sizeof(std::array<float, 3>),
                                        cudaMemcpyHostToDevice));
      if (is_ok(status) && centers > 0)
        status = cuda_status(cudaMemcpy(device->scattering.data(),
                                        host.scattering.data(),
                                        centers * sizeof(scatterer_table::Scattering),
                                        cudaMemcpyHostToDevice));
      if (is_ok(status) && centers > 0)
        status = cuda_status(cudaMemcpy(device->bounce_orders.data(),
                                        host.bounce_order.data(),
                                        centers,
                                        cudaMemcpyHostToDevice));
      if (!is_ok(status)) return status;
      upload_count().fetch_add(1, std::memory_order_relaxed);
      std::shared_ptr<const DeviceTable> result = std::move(device);
      device_cache()[table.get()] = result;
      out = std::move(result);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene table upload allocation failed");
    }
  }

  std::uint64_t scatterer_table_uploads() noexcept {
    return upload_count().load(std::memory_order_relaxed);
  }
}  // namespace curf::complex_scene
