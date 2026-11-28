// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Farthest-point selection of SBR discovery anchors over look directions.
 *
 * One thread per look direction and frame forms the unit direction once; then after each
 * new anchor one thread per look lowers its distance to the nearest anchor, the largest
 * of its angles to that anchor over the frames. cub::DeviceReduce::ArgMax
 * finds the farthest direction, the first one among equals. The loop reads one value and
 * index back per anchor; it runs once, before the first block.
 */
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cub/device/device_reduce.cuh>
#include <curf_internal/device_buffer.hpp>
#include <limits>

#include "sbr/anchor_coverage.hpp"

namespace curf::complex_scene {
  namespace {
    constexpr int kThreads = 256;

    // One thread per (frame, look): points_m and directions hold frame f's looks at
    // f * count .. f * count + count - 1.
    __global__ void directions_kernel(const double* points_m,
                                      const double* centers_m,
                                      std::int64_t count,
                                      std::int64_t frame_count,
                                      double* directions,
                                      double* nearest_rad,
                                      int* degenerate) {
      const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= count * frame_count) return;
      const double* center_m = centers_m + 3 * (i / count);
      const double cx = center_m[0], cy = center_m[1], cz = center_m[2];
      const double x = points_m[3 * i] - cx, y = points_m[3 * i + 1] - cy,
                   z = points_m[3 * i + 2] - cz;
      const double length = sqrt(x * x + y * y + z * z);
      if (!(length > 0.0) || !isfinite(length)) atomicExch(degenerate, 1);
      const double scale = 1.0 / length;
      directions[3 * i] = x * scale;
      directions[3 * i + 1] = y * scale;
      directions[3 * i + 2] = z * scale;
      if (i < count) nearest_rad[i] = CUDART_INF;
    }

    __device__ double look_angle(const double* directions, std::int64_t a, std::int64_t b) {
      const double ax = directions[3 * a], ay = directions[3 * a + 1], az = directions[3 * a + 2];
      const double bx = directions[3 * b], by = directions[3 * b + 1], bz = directions[3 * b + 2];
      const double cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
      return atan2(sqrt(cx * cx + cy * cy + cz * cz), ax * bx + ay * by + az * bz);
    }

    // Lower each direction's angle to its nearest anchor by the new anchor's. A chosen
    // anchor gets -1, so it is never the farthest again (duplicates of it get 0).
    __global__ void nearest_kernel(const double* directions,
                                   std::int64_t anchor,
                                   std::int64_t count,
                                   std::int64_t frame_count,
                                   double* nearest_rad) {
      const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= count) return;
      double angle = look_angle(directions, anchor, i);
      for (std::int64_t frame = 1; frame < frame_count; ++frame)
        angle = fmax(angle, look_angle(directions, frame * count + anchor, frame * count + i));
      nearest_rad[i] = i == anchor ? -1.0 : fmin(nearest_rad[i], angle);
    }
  }  // namespace

  Status cover_look_directions(const std::vector<std::array<double, 3>>& points_m,
                               const std::array<double, 3>& center_m,
                               std::int64_t max_count,
                               double coverage_rad,
                               std::vector<std::int64_t>& picked,
                               double& radius_rad) noexcept {
    try {
      return cover_look_directions(std::vector<LookFrame>{LookFrame{points_m, center_m}},
                                   max_count,
                                   coverage_rad,
                                   picked,
                                   radius_rad);
    } catch (const std::bad_alloc&) {
      return {StatusCode::out_of_memory, "anchor coverage allocation failed"};
    }
  }

  Status cover_look_directions(const std::vector<LookFrame>& frames,
                               std::int64_t max_count,
                               double coverage_rad,
                               std::vector<std::int64_t>& picked,
                               double& radius_rad) noexcept {
    picked.clear();
    radius_rad = 0.0;
    const std::int64_t count =
        frames.empty() ? 0 : static_cast<std::int64_t>(frames.front().points_m.size());
    const std::int64_t frame_count = static_cast<std::int64_t>(frames.size());
    if (count == 0) return {StatusCode::invalid_argument, "anchor coverage needs points"};
    for (const LookFrame& frame : frames)
      if (static_cast<std::int64_t>(frame.points_m.size()) != count)
        return {StatusCode::invalid_argument, "anchor coverage frames differ in point count"};
    if (max_count <= 0 && !(coverage_rad > 0.0))
      return {StatusCode::invalid_argument, "anchor coverage needs a count or a positive angle"};
    try {
      const std::int64_t limit = max_count > 0 ? std::min(max_count, count) : count;
      // Every point: nothing to choose, and no O(N^2) loop.
      if (max_count > 0 && limit == count) {
        for (std::int64_t index = 0; index < count; ++index) picked.push_back(index);
        return Status{};
      }
      const std::size_t look_count = std::size_t(count) * std::size_t(frame_count);
      internal::DeviceBuffer points, centers, directions, nearest, best_value, best_index, flag,
          temporary;
      Status status = points.reserve(sizeof(double) * 3 * look_count);
      if (is_ok(status)) status = centers.reserve(sizeof(double) * 3 * std::size_t(frame_count));
      if (is_ok(status)) status = directions.reserve(sizeof(double) * 3 * look_count);
      if (is_ok(status)) status = nearest.reserve(sizeof(double) * std::size_t(count));
      if (is_ok(status)) status = best_value.reserve(sizeof(double));
      if (is_ok(status)) status = best_index.reserve(sizeof(std::int64_t));
      if (is_ok(status)) status = flag.reserve(sizeof(int));
      std::size_t temporary_bytes = 0;
      if (is_ok(status))
        status =
            cuda_status(cub::DeviceReduce::ArgMax(nullptr,
                                                  temporary_bytes,
                                                  static_cast<const double*>(nearest.data()),
                                                  static_cast<double*>(best_value.data()),
                                                  static_cast<std::int64_t*>(best_index.data()),
                                                  count));
      if (is_ok(status)) status = temporary.reserve(std::max<std::size_t>(temporary_bytes, 1));
      if (!is_ok(status)) return status;

      std::vector<std::array<double, 3>> frame_centers_m;
      for (std::int64_t frame = 0; frame < frame_count && is_ok(status); ++frame) {
        frame_centers_m.push_back(frames[std::size_t(frame)].center_m);
        status = cuda_status(cudaMemcpy(static_cast<double*>(points.data()) + 3 * frame * count,
                                        frames[std::size_t(frame)].points_m.data(),
                                        sizeof(double) * 3 * std::size_t(count),
                                        cudaMemcpyHostToDevice));
      }
      if (is_ok(status))
        status = cuda_status(cudaMemcpy(centers.data(),
                                        frame_centers_m.data(),
                                        sizeof(double) * 3 * std::size_t(frame_count),
                                        cudaMemcpyHostToDevice));
      if (is_ok(status)) status = cuda_status(cudaMemset(flag.data(), 0, sizeof(int)));
      if (!is_ok(status)) return status;
      const unsigned blocks = static_cast<unsigned>((count + kThreads - 1) / kThreads);
      const unsigned look_blocks =
          static_cast<unsigned>((std::int64_t(look_count) + kThreads - 1) / kThreads);
      double* nearest_rad = static_cast<double*>(nearest.data());
      const double* unit = static_cast<const double*>(directions.data());
      directions_kernel<<<look_blocks, kThreads>>>(static_cast<const double*>(points.data()),
                                                   static_cast<const double*>(centers.data()),
                                                   count,
                                                   frame_count,
                                                   static_cast<double*>(directions.data()),
                                                   nearest_rad,
                                                   static_cast<int*>(flag.data()));
      int degenerate = 0;
      status = launch_status();
      if (is_ok(status))
        status =
            cuda_status(cudaMemcpy(&degenerate, flag.data(), sizeof(int), cudaMemcpyDeviceToHost));
      if (!is_ok(status)) return status;
      if (degenerate)
        return {StatusCode::invalid_argument, "an anchor look direction is undefined"};

      const auto add = [&](std::int64_t index) {
        picked.push_back(index);
        nearest_kernel<<<blocks, kThreads>>>(unit, index, count, frame_count, nearest_rad);
        return launch_status();
      };
      status = add(0);
      if (is_ok(status) && count > 1 && limit > 1) status = add(count - 1);
      while (is_ok(status)) {
        double farthest_rad = 0.0;
        std::int64_t farthest = 0;
        status =
            cuda_status(cub::DeviceReduce::ArgMax(temporary.data(),
                                                  temporary_bytes,
                                                  static_cast<const double*>(nearest_rad),
                                                  static_cast<double*>(best_value.data()),
                                                  static_cast<std::int64_t*>(best_index.data()),
                                                  count));
        if (is_ok(status))
          status = cuda_status(
              cudaMemcpy(&farthest_rad, best_value.data(), sizeof(double), cudaMemcpyDeviceToHost));
        if (is_ok(status))
          status = cuda_status(cudaMemcpy(&farthest,
                                          best_index.data(),
                                          sizeof(std::int64_t),
                                          cudaMemcpyDeviceToHost));
        if (!is_ok(status)) return status;
        if (!std::isfinite(farthest_rad))
          return {StatusCode::internal, "anchor coverage angle is not finite"};
        // Below zero every point is chosen; at zero the rest repeat chosen directions.
        radius_rad = std::max(farthest_rad, 0.0);
        const bool full = static_cast<std::int64_t>(picked.size()) >= limit;
        if (full || farthest_rad <= 0.0 || (max_count <= 0 && farthest_rad <= coverage_rad)) break;
        status = add(farthest);
      }
      if (!is_ok(status)) return status;
      std::sort(picked.begin(), picked.end());
      return Status{};
    } catch (const std::bad_alloc&) {
      return {StatusCode::out_of_memory, "anchor coverage allocation failed"};
    }
  }

}  // namespace curf::complex_scene
