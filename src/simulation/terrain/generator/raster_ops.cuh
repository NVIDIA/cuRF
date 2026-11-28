// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Device building blocks of the raster generator stages: keyed Philox draws,
 * order-preserving float keys, exact rank selection and marking, counts, a fixed-order moment
 * reduction and an exact capped Euclidean distance transform. Every result is a pure function
 * of the inputs: integer atomics only, fixed reduction shapes, keys that are unique or tie-free
 * by construction, so no result depends on launch order or block scheduling. CUDA translation
 * units only; the scratch and launch helpers are in generator/device_buffer.hpp.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <curf/core/rng.hpp>
#include <curf/core/status.hpp>
#include <limits>

#include "generator/device_buffer.hpp"
#include "generator/generator.hpp"

namespace curf::terrain::raster {
  // Land-cover value of a cell the stages have not classified yet.
  inline constexpr std::uint8_t kUnassigned = 255;

  __device__ inline std::size_t first_index() noexcept {
    return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  }

  __device__ inline std::size_t index_stride() noexcept {
    return static_cast<std::size_t>(gridDim.x) * blockDim.x;
  }

  __device__ inline double clamp_to(double value, double low, double high) {
    return value < low ? low : (value > high ? high : value);
  }

  // The cells no stage has classified yet.
  struct IsUnassigned {
    const std::uint8_t* land_cover;
    __device__ bool operator()(std::size_t cell) const { return land_cover[cell] == kUnassigned; }
  };

  // ---- Keyed draws (Philox keyed by seed, stage and cell or candidate index) ----

  inline RngKey stage_key(std::uint64_t seed, std::uint64_t stage) noexcept {
    return rng::make_key(seed, stage, 0);
  }

  // Draw `draw` (< 2^34) of candidate or cell `index` (< 2^32) of a stage.
  __device__ inline std::uint32_t raw_draw(RngKey key, std::uint64_t index, std::uint64_t draw) {
    std::uint32_t word = 0;
    rng::raw(key, {0, static_cast<std::uint32_t>(index), draw}, word);
    return word;
  }

  __device__ inline float uniform_draw(RngKey key, std::uint64_t index, std::uint64_t draw) {
    return rng::uniform_from_word(raw_draw(key, index, draw));
  }

  __device__ inline float normal_draw(RngKey key, std::uint64_t index, std::uint64_t draw) {
    float value = 0.0f;
    rng::normal(key, {0, static_cast<std::uint32_t>(index), draw}, value);
    return value;
  }

  // ---- Order-preserving float keys ----

  __host__ __device__ inline std::uint32_t ordered_bits(float value) noexcept {
    std::uint32_t bits = 0;
#if defined(__CUDA_ARCH__)
    bits = __float_as_uint(value);
#else
    std::memcpy(&bits, &value, sizeof(bits));
#endif
    return (bits & 0x80000000u) != 0 ? ~bits : (bits | 0x80000000u);
  }

  __host__ __device__ inline float from_ordered_bits(std::uint32_t key) noexcept {
    const std::uint32_t bits = (key & 0x80000000u) != 0 ? (key & 0x7fffffffu) : ~key;
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
#endif
  }

  // A 64-bit selection key: the ordered value, ties broken by the cell index (unique keys).
  __host__ __device__ inline std::uint64_t cell_key(float value, std::size_t cell) noexcept {
    return (static_cast<std::uint64_t>(ordered_bits(value)) << 32) |
           static_cast<std::uint64_t>(cell & 0xffffffffu);
  }

  // ---- Small device workspace shared by the reductions of one stage ----

  inline constexpr int kHistogramBins = 256;
  inline constexpr int kReduceBlocks = 512;

  class Workspace {
   public:
    explicit Workspace(const GenerationContext& context) noexcept
        : context_(context), buffer_(context) {}

    Status allocate() noexcept {
      return buffer_.allocate(kHistogramBins * sizeof(unsigned long long) +
                              (3 * kReduceBlocks + 3) * sizeof(double));
    }

    const GenerationContext& context() const noexcept { return context_; }
    cudaStream_t stream() const noexcept { return context_.stream; }
    unsigned long long* histogram() const noexcept { return buffer_.as<unsigned long long>(); }
    double* partials() const noexcept {
      return reinterpret_cast<double*>(histogram() + kHistogramBins);
    }
    double* moments() const noexcept { return partials() + 3 * kReduceBlocks; }

   private:
    const GenerationContext& context_;
    DeviceBuffer buffer_;
  };

  // ---- Counting ----

  // Predicate: __device__ bool operator()(std::size_t cell) const.
  template <class Predicate>
  __global__ void count_kernel(Predicate predicate, std::size_t count, unsigned long long* total) {
    unsigned long long local = 0;
    // Block-uniform trip count so every thread reaches __syncthreads_count.
    for (std::size_t base = static_cast<std::size_t>(blockIdx.x) * blockDim.x; base < count;
         base += index_stride()) {
      const std::size_t cell = base + threadIdx.x;
      local += static_cast<unsigned long long>(
          __syncthreads_count(cell < count && predicate(cell) ? 1 : 0));
    }
    if (threadIdx.x == 0 && local != 0) atomicAdd(total, local);
  }

  // Number of cells in [0, count) for which `predicate` holds (exact).
  template <class Predicate>
  Status count_cells(const Workspace& workspace,
                     const Predicate& predicate,
                     std::size_t count,
                     std::uint64_t& total) noexcept {
    total = 0;
    unsigned long long* device_total = workspace.histogram();
    Status status = cuda_status(
        cudaMemsetAsync(device_total, 0, sizeof(unsigned long long), workspace.stream()));
    if (!is_ok(status)) return status;
    count_kernel<<<blocks_for(count), kThreads, 0, workspace.stream()>>>(predicate,
                                                                         count,
                                                                         device_total);
    status = launch_status();
    unsigned long long host_total = 0;
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(&host_total,
                                           device_total,
                                           sizeof(host_total),
                                           cudaMemcpyDeviceToHost,
                                           workspace.stream()));
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(workspace.stream()));
    total = host_total;
    return status;
  }

  // ---- Exact rank selection (radix select over 64-bit keys) ----

  // Source: __device__ bool operator()(std::size_t cell, std::uint64_t& key) const; false
  // leaves the cell out.
  template <class Source>
  __global__ void radix_histogram_kernel(Source source,
                                         std::size_t count,
                                         std::uint64_t prefix,
                                         std::uint64_t prefix_mask,
                                         int shift,
                                         unsigned long long* histogram) {
    __shared__ unsigned int bins[kHistogramBins];
    for (int bin = threadIdx.x; bin < kHistogramBins; bin += blockDim.x) bins[bin] = 0;
    __syncthreads();
    for (std::size_t cell = first_index(); cell < count; cell += index_stride()) {
      std::uint64_t key = 0;
      if (source(cell, key) && (key & prefix_mask) == prefix)
        atomicAdd(&bins[(key >> shift) & 0xffu], 1u);
    }
    __syncthreads();
    for (int bin = threadIdx.x; bin < kHistogramBins; bin += blockDim.x)
      if (bins[bin] != 0) atomicAdd(&histogram[bin], static_cast<unsigned long long>(bins[bin]));
  }

  /**
   * The key of rank `rank` (0-based, ascending) among the keys `source` gives on [0, count):
   * eight exact 8-bit histogram passes. With unique keys exactly rank + 1 keys are <= the
   * result. invalid_argument when fewer than rank + 1 keys exist.
   */
  template <class Source>
  Status select_key(const Workspace& workspace,
                    const Source& source,
                    std::size_t count,
                    std::uint64_t rank,
                    std::uint64_t& key) noexcept {
    std::uint64_t prefix = 0;
    std::uint64_t prefix_mask = 0;
    unsigned long long host[kHistogramBins];
    for (int shift = 56; shift >= 0; shift -= 8) {
      Status status = cuda_status(cudaMemsetAsync(workspace.histogram(),
                                                  0,
                                                  kHistogramBins * sizeof(unsigned long long),
                                                  workspace.stream()));
      if (!is_ok(status)) return status;
      radix_histogram_kernel<<<blocks_for(count), kThreads, 0, workspace.stream()>>>(
          source,
          count,
          prefix,
          prefix_mask,
          shift,
          workspace.histogram());
      status = launch_status();
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(host,
                                             workspace.histogram(),
                                             sizeof(host),
                                             cudaMemcpyDeviceToHost,
                                             workspace.stream()));
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(workspace.stream()));
      if (!is_ok(status)) return status;
      std::uint64_t below = 0;
      int digit = 0;
      for (; digit < kHistogramBins; ++digit) {
        if (rank < below + host[digit]) break;
        below += host[digit];
      }
      if (digit == kHistogramBins)
        return failure(StatusCode::invalid_argument, "terrain generator rank beyond its cells");
      rank -= below;
      prefix |= static_cast<std::uint64_t>(digit) << shift;
      prefix_mask |= std::uint64_t{0xff} << shift;
    }
    key = prefix;
    return success();
  }

  // Cells whose key (from `source`) is at most `threshold` become `value`. Each thread reads
  // and writes only its own cell.
  template <class Source>
  __global__ void mark_selected_kernel(Source source,
                                       std::size_t cells,
                                       std::uint64_t threshold,
                                       std::uint8_t value,
                                       std::uint8_t* land_cover) {
    for (std::size_t cell = first_index(); cell < cells; cell += index_stride()) {
      std::uint64_t key = 0;
      if (source(cell, key) && key <= threshold) land_cover[cell] = value;
    }
  }

  // Launches mark_selected_kernel on the workspace's stream.
  template <class Source>
  Status mark_selected(const Workspace& workspace,
                       const Source& source,
                       std::size_t cells,
                       std::uint64_t threshold,
                       std::uint8_t value,
                       std::uint8_t* land_cover) noexcept {
    mark_selected_kernel<<<blocks_for(cells), kThreads, 0, workspace.stream()>>>(source,
                                                                                 cells,
                                                                                 threshold,
                                                                                 value,
                                                                                 land_cover);
    return launch_status();
  }

  // ---- Fixed-order moments (count, sum, sum of squares) ----

  // Value: __device__ bool operator()(std::size_t cell, double& value) const.
  template <class Value>
  __global__ void moments_partial_kernel(Value value, std::size_t count, double* partials) {
    __shared__ double sums[3][kThreads];
    const std::size_t chunk = (count + gridDim.x - 1) / gridDim.x;
    const std::size_t begin = static_cast<std::size_t>(blockIdx.x) * chunk;
    const std::size_t end = begin + chunk < count ? begin + chunk : count;
    double included = 0.0;
    double sum = 0.0;
    double squares = 0.0;
    for (std::size_t cell = begin + threadIdx.x; cell < end; cell += blockDim.x) {
      double cell_value = 0.0;
      if (value(cell, cell_value)) {
        included += 1.0;
        sum += cell_value;
        squares += cell_value * cell_value;
      }
    }
    sums[0][threadIdx.x] = included;
    sums[1][threadIdx.x] = sum;
    sums[2][threadIdx.x] = squares;
    __syncthreads();
    for (int half = kThreads / 2; half > 0; half /= 2) {
      if (static_cast<int>(threadIdx.x) < half)
        for (int m = 0; m < 3; ++m) sums[m][threadIdx.x] += sums[m][threadIdx.x + half];
      __syncthreads();
    }
    if (threadIdx.x == 0)
      for (int m = 0; m < 3; ++m) partials[3 * blockIdx.x + m] = sums[m][0];
  }

  // One block of kThreads: the partials of kReduceBlocks blocks in a fixed order.
  template <int Blocks>
  __global__ void moments_final_kernel(const double* partials, double* moments) {
    __shared__ double sums[3][kThreads];
    for (int m = 0; m < 3; ++m) {
      double sum = 0.0;
      for (int block = threadIdx.x; block < Blocks; block += kThreads)
        sum += partials[3 * block + m];
      sums[m][threadIdx.x] = sum;
    }
    __syncthreads();
    for (int half = kThreads / 2; half > 0; half /= 2) {
      if (static_cast<int>(threadIdx.x) < half)
        for (int m = 0; m < 3; ++m) sums[m][threadIdx.x] += sums[m][threadIdx.x + half];
      __syncthreads();
    }
    if (threadIdx.x == 0)
      for (int m = 0; m < 3; ++m) moments[m] = sums[m][0];
  }

  struct Moments {
    double count;
    double mean;
    double standard_deviation;  // population
  };

  /**
   * Count, mean and population standard deviation of the values `value` gives, reduced in a
   * fixed order (fixed grid, fixed tree), so the result is bit-identical between runs.
   */
  template <class Value>
  Status reduce_moments(const Workspace& workspace,
                        const Value& value,
                        std::size_t count,
                        Moments& out) noexcept {
    out = {0.0, 0.0, 0.0};
    moments_partial_kernel<<<kReduceBlocks, kThreads, 0, workspace.stream()>>>(
        value,
        count,
        workspace.partials());
    Status status = launch_status();
    if (!is_ok(status)) return status;
    moments_final_kernel<kReduceBlocks>
        <<<1, kThreads, 0, workspace.stream()>>>(workspace.partials(), workspace.moments());
    status = launch_status();
    double host[3] = {0.0, 0.0, 0.0};
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(host,
                                           workspace.moments(),
                                           sizeof(host),
                                           cudaMemcpyDeviceToHost,
                                           workspace.stream()));
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(workspace.stream()));
    if (!is_ok(status) || host[0] <= 0.0) return status;
    const double mean = host[1] / host[0];
    const double variance = std::max(0.0, host[2] / host[0] - mean * mean);
    out = {host[0], mean, std::sqrt(variance)};
    return success();
  }

  // ---- Exact Euclidean distance transform, capped (Felzenszwalb and Huttenlocher) ----

  // Target: __device__ bool operator()(std::size_t cell) const. One thread per row: the
  // distance in cells along x to the nearest target cell of the row, capped at cap + 1.
  template <class Target>
  __global__ void row_distance_kernel(Target target,
                                      std::int32_t nx,
                                      std::int32_t ny,
                                      std::int32_t cap,
                                      std::uint16_t* distance) {
    const std::int64_t j = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= ny) return;
    const std::size_t row = static_cast<std::size_t>(j) * static_cast<std::size_t>(nx);
    const std::int32_t far = cap + 1;
    std::int32_t since = far;
    for (std::int32_t i = 0; i < nx; ++i) {
      since = target(row + i) ? 0 : (since < far ? since + 1 : far);
      distance[row + i] = static_cast<std::uint16_t>(since);
    }
    since = far;
    for (std::int32_t i = nx - 1; i >= 0; --i) {
      since = target(row + i) ? 0 : (since < far ? since + 1 : far);
      if (since < distance[row + i]) distance[row + i] = static_cast<std::uint16_t>(since);
    }
  }

  // Output: __device__ void operator()(std::size_t cell, float distance_m) const. One thread
  // per column of [first_column, first_column + columns): the lower envelope of the parabolas
  // (j - q)^2 + g(q)^2 over the rows q, in exact integer arithmetic. `envelope` holds
  // ny * columns indices, column-interleaved.
  template <class Output>
  __global__ void column_envelope_kernel(Output output,
                                         const std::uint16_t* row_distance,
                                         std::int32_t nx,
                                         std::int32_t ny,
                                         std::int32_t first_column,
                                         std::int32_t columns,
                                         double spacing_m,
                                         double cap_m,
                                         std::int32_t* envelope) {
    const std::int32_t lane =
        static_cast<std::int32_t>(blockIdx.x) * blockDim.x + static_cast<std::int32_t>(threadIdx.x);
    if (lane >= columns) return;
    const std::int32_t column = first_column + lane;
    // The parabola of row `row` is (j - row)^2 + g(row)^2, g the row distance along x.
    const auto offset_squared = [&](std::int64_t row) {
      const std::int64_t along_x = row_distance[static_cast<std::size_t>(row) * nx + column];
      return along_x * along_x;
    };
    const auto lifted = [&](std::int64_t row) { return offset_squared(row) + row * row; };
    const auto vertex = [&](std::int32_t index) -> std::int32_t& {
      return envelope[static_cast<std::size_t>(index) * columns + lane];
    };
    std::int32_t top = 0;  // the last parabola of the lower envelope
    vertex(0) = 0;
    for (std::int32_t row = 1; row < ny; ++row) {
      const std::int64_t lifted_row = lifted(row);
      while (top > 0) {
        const std::int64_t last = vertex(top);
        const std::int64_t before = vertex(top - 1);
        const std::int64_t lifted_last = lifted(last);
        // Drop `last` while its intersection with `row` lies at or before the one with `before`.
        if ((lifted_row - lifted_last) * (last - before) <=
            (lifted_last - lifted(before)) * (row - last)) {
          --top;
        } else {
          break;
        }
      }
      ++top;
      vertex(top) = row;
    }
    const std::int32_t envelope_end = top;
    std::int32_t current = 0;
    for (std::int32_t row = 0; row < ny; ++row) {
      while (current < envelope_end) {
        const std::int64_t here = vertex(current);
        const std::int64_t next = vertex(current + 1);
        if (lifted(next) - lifted(here) < 2 * static_cast<std::int64_t>(row) * (next - here)) {
          ++current;
        } else {
          break;
        }
      }
      const std::int64_t nearest = vertex(current);
      const std::int64_t rows_apart = row - nearest;
      const double distance =
          ::sqrt(static_cast<double>(rows_apart * rows_apart + offset_squared(nearest))) *
          spacing_m;
      output(static_cast<std::size_t>(row) * nx + column,
             static_cast<float>(distance < cap_m ? distance : cap_m));
    }
  }

  /**
   * For every cell of the [ny, nx] grid, output(cell, d) with d the distance in m between its
   * center and the nearest cell center where `target` holds (0 on targets), exact up to cap_m
   * and cap_m beyond (also when there is no target).
   */
  template <class Target, class Output>
  Status distance_transform(const GenerationContext& context,
                            const Target& target,
                            const Output& output,
                            std::int32_t nx,
                            std::int32_t ny,
                            double spacing_m,
                            double cap_m) noexcept {
    const double cap_cells_real = std::ceil(cap_m / spacing_m);
    if (!(cap_cells_real >= 0.0) || cap_cells_real > 60000.0)
      return failure(StatusCode::invalid_argument, "terrain distance cap out of range");
    const std::int32_t cap_cells = static_cast<std::int32_t>(cap_cells_real);
    const std::size_t cells = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    DeviceBuffer row_distance(context);
    Status status = row_distance.allocate(cells * sizeof(std::uint16_t));
    if (!is_ok(status)) return status;
    row_distance_kernel<<<(ny + kThreads - 1) / kThreads, kThreads, 0, context.stream>>>(
        target,
        nx,
        ny,
        cap_cells,
        row_distance.as<std::uint16_t>());
    status = launch_status();
    if (!is_ok(status)) return status;
    const std::int32_t columns = std::min<std::int32_t>(nx, 1024);
    DeviceBuffer envelope(context);
    status = envelope.allocate(static_cast<std::size_t>(columns) * ny * sizeof(std::int32_t));
    for (std::int32_t first = 0; is_ok(status) && first < nx; first += columns) {
      const std::int32_t width = std::min(columns, nx - first);
      column_envelope_kernel<<<(width + kThreads - 1) / kThreads, kThreads, 0, context.stream>>>(
          output,
          row_distance.as<std::uint16_t>(),
          nx,
          ny,
          first,
          width,
          spacing_m,
          cap_m,
          envelope.as<std::int32_t>());
      status = launch_status();
    }
    return status;
  }

  // Float bounds inside a real interval: the smallest float >= low and the largest <= high.
  inline float float_at_least(double low) noexcept {
    float value = static_cast<float>(low);
    if (static_cast<double>(value) < low)
      value = std::nextafter(value, std::numeric_limits<float>::infinity());
    return value;
  }

  inline float float_at_most(double high) noexcept {
    float value = static_cast<float>(high);
    if (static_cast<double>(value) > high)
      value = std::nextafter(value, -std::numeric_limits<float>::infinity());
    return value;
  }
}  // namespace curf::terrain::raster
