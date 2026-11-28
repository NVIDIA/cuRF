// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cub/block/block_reduce.cuh>
#include <cuda/std/limits>
#include <mutex>

#include "common/processing/resources.hpp"
#include "signal/pulse_doppler/pulse_compression_internal.hpp"
#include "signal/window/host.hpp"

namespace curf::detail {
  namespace {
    struct DesignGrid {
      RuntimeIndex reference, weights, reference_rows, weight_rows;
      std::int64_t samples, reference_trailing, weight_trailing;
      std::int64_t grid, first_bin, band_bins;
      bool centered;
    };

    template <typename T>
    __global__ void pack_design_reference(DesignGrid layout,
                                          Complex<double>* spectrum,
                                          std::int64_t count,
                                          std::int64_t row_offset,
                                          std::int64_t active_rows) {
      const auto* reference = static_cast<const Complex<T>*>(layout.reference.data);
      for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
           i += gridDim.x * blockDim.x) {
        const auto bin = i % layout.grid;
        Complex<double> value{};
        const auto local_row = i / layout.grid;
        if (local_row < active_rows && bin < layout.samples) {
          const auto row = layout.reference_rows.offset(row_offset + local_row);
          const auto v = reference[layout.reference.offset(
              logical_element(row, bin, layout.samples, layout.reference_trailing))];
          value = {v.real(), v.imag()};
        }
        spectrum[i] = value;
      }
    }

    template <typename T>
    __global__ void weight_design_spectrum(DesignGrid layout,
                                           Complex<double>* spectrum,
                                           const Complex<double>* shared_spectrum,
                                           const double* generated,
                                           std::int64_t count,
                                           std::int64_t row_offset,
                                           std::int64_t active_rows) {
      const auto* weights = static_cast<const T*>(layout.weights.data);
      for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
           i += gridDim.x * blockDim.x) {
        const auto bin = i % layout.grid;
        const auto local_row = i / layout.grid;
        if (local_row >= active_rows) {
          spectrum[i] = {};
          continue;
        }
        double weight = 0;
        if (weights) {
          const auto row = layout.weight_rows.offset(row_offset + local_row);
          const auto index = layout.centered ? (bin + layout.grid / 2) % layout.grid : bin;
          weight = weights[layout.weights.offset(
              logical_element(row, index, layout.grid, layout.weight_trailing))];
        } else {
          const auto k = bin <= (layout.grid - 1) / 2 ? bin : bin - layout.grid;
          const auto n = k - layout.first_bin;
          if (n >= 0 && n < layout.band_bins) weight = generated ? generated[n] : 1;
        }
        spectrum[i] =
            cuda::std::conj(shared_spectrum ? shared_spectrum[bin] : spectrum[i]) * weight;
      }
    }

    __device__ double maximum_component(Complex<double> value) {
      if (!isfinite(value.real()) || !isfinite(value.imag()))
        return cuda::std::numeric_limits<double>::infinity();
      return fmax(fabs(value.real()), fabs(value.imag()));
    }

    struct Maximum {
      __device__ double operator()(double a, double b) const { return fmax(a, b); }
    };

    template <typename T>
    __global__ void retain_design(DesignGrid layout,
                                  const Complex<double>* design,
                                  RuntimeIndex status,
                                  Complex<T>* coefficients,
                                  std::int64_t rows,
                                  std::int64_t row_offset,
                                  std::int64_t first,
                                  std::int64_t taps,
                                  curf_compression_normalization normalization) {
      using Max = cub::BlockReduce<double, threads>;
      using Sum = cub::BlockReduce<Complex<double>, threads>;
      __shared__ typename Max::TempStorage max_scratch;
      __shared__ typename Sum::TempStorage sum_scratch;
      __shared__ double filter_scale, reference_scale, result_max;
      __shared__ double gain_real, gain_imag;
      const auto* references = static_cast<const Complex<T>*>(layout.reference.data);
      auto* flags = static_cast<std::uint32_t*>(status.data);
      for (std::int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const auto global_row = row_offset + row;
        const auto reference_row = layout.reference_rows.offset(global_row);
        const auto tap = [&](std::int64_t i) {
          const auto k = (first + i + layout.grid) % layout.grid;
          return design[row * layout.grid + k] / static_cast<double>(layout.grid);
        };
        const auto reference_sample = [&](std::int64_t i) {
          const auto k =
              logical_element(reference_row, i, layout.samples, layout.reference_trailing);
          const auto value = references[layout.reference.offset(k)];
          return Complex<double>{value.real(), value.imag()};
        };
        double filter_max = 0, reference_max = 0;
        for (std::int64_t i = threadIdx.x; i < taps; i += blockDim.x)
          filter_max = fmax(filter_max, maximum_component(tap(i)));
        for (std::int64_t i = threadIdx.x; i < layout.samples; i += blockDim.x)
          reference_max = fmax(reference_max, maximum_component(reference_sample(i)));
        const double f = Max(max_scratch).Reduce(filter_max, Maximum{});
        if (threadIdx.x == 0) filter_scale = f;
        __syncthreads();
        const double v = Max(max_scratch).Reduce(reference_max, Maximum{});
        if (threadIdx.x == 0) reference_scale = v;
        __syncthreads();
        std::uint32_t flag = CURF_REFERENCE_SUCCESS;
        Complex<double> gain{1, 0};
        if (!isfinite(filter_scale) || !isfinite(reference_scale)) {
          flag = CURF_REFERENCE_NONFINITE;
        } else if (normalization != CURF_COMPRESSION_NONE &&
                   (filter_scale == 0 || reference_scale == 0)) {
          flag = CURF_REFERENCE_INVALID_NORMALIZATION;
        } else if (normalization != CURF_COMPRESSION_NONE) {
          Complex<double> sum{};
          for (std::int64_t i = threadIdx.x; i < taps; i += blockDim.x) {
            const auto value = tap(i) / filter_scale;
            const auto reference_index = -(first + i);
            if (normalization == CURF_COMPRESSION_UNIT_ENERGY)
              sum += Complex<double>{cuda::std::norm(value), 0};
            else if (reference_index >= 0 && reference_index < layout.samples)
              sum += value * (reference_sample(reference_index) / reference_scale);
          }
          const auto total = Sum(sum_scratch).Sum(sum);
          if (threadIdx.x == 0) {
            gain_real =
                normalization == CURF_COMPRESSION_UNIT_ENERGY ? sqrt(total.real()) : total.real();
            gain_imag = total.imag();
          }
          __syncthreads();
          gain = {gain_real, gain_imag};
          if (gain == Complex<double>{} || !isfinite(maximum_component(gain)))
            flag = CURF_REFERENCE_INVALID_NORMALIZATION;
        }
        double local_max = 0;
        for (std::int64_t i = threadIdx.x; i < taps; i += blockDim.x) {
          Complex<double> value{};
          if (flag == CURF_REFERENCE_SUCCESS) {
            value = tap(i);
            if (normalization != CURF_COMPRESSION_NONE) value = (value / filter_scale) / gain;
            if (normalization == CURF_COMPRESSION_UNIT_PEAK) value /= reference_scale;
          }
          const double magnitude = maximum_component(value);
          local_max = fmax(local_max, magnitude);
          const bool representable = magnitude <= cuda::std::numeric_limits<T>::max();
          coefficients[global_row * taps + i] =
              representable ? Complex<T>{static_cast<T>(value.real()), static_cast<T>(value.imag())}
                            : Complex<T>{};
        }
        const double largest = Max(max_scratch).Reduce(local_max, Maximum{});
        if (threadIdx.x == 0) result_max = largest;
        __syncthreads();
        if (flag == CURF_REFERENCE_SUCCESS && (result_max > cuda::std::numeric_limits<T>::max() ||
                                               (normalization == CURF_COMPRESSION_UNIT_PEAK &&
                                                result_max < cuda::std::numeric_limits<T>::min())))
          flag = CURF_REFERENCE_INVALID_NORMALIZATION;
        if (flag != CURF_REFERENCE_SUCCESS)
          for (std::int64_t i = threadIdx.x; i < taps; i += blockDim.x)
            coefficients[global_row * taps + i] = {};
        if (threadIdx.x == 0) flags[status.offset(global_row)] = flag;
        __syncthreads();
      }
    }

  }  // namespace

  template <typename T>
  std::unique_ptr<AsyncMemory> design_filter(const WeightedShape& shape,
                                             RuntimeIndex status,
                                             curf_compression_normalization normalization,
                                             cudaStream_t stream) {
    const auto rows = shape.compression.references;
    if (!rows) return {};
    auto& device = resource_cache().device();
    std::lock_guard lock(device.mutex);
    device.prepare(false);
    // Bound the design batch independently of the total number of weighted filters.
    // Always admit one row, even when its grid alone exceeds the target.
    constexpr std::int64_t target_cells = (8 * 1024 * 1024) / sizeof(Complex<double>);
    const auto batch_rows =
        std::min({rows, std::int64_t{32}, std::max(std::int64_t{1}, target_cells / shape.grid)});
    const auto grid = static_cast<int>(shape.grid);
    const bool shared = rows > 1 && shape.compression.reference.count == shape.reference_samples;
    auto& plan = device.plan({grid, static_cast<int>(batch_rows), CUFFT_Z2Z}, stream);
    PlanEntry* shared_plan = nullptr;
    if (shared)
      shared_plan = batch_rows == 1 ? &plan : &device.plan({grid, 1, CUFFT_Z2Z}, stream, {}, &plan);
    ResourceUse use{&plan.done, nullptr, stream};
    ResourceUse shared_use{shared_plan && shared_plan != &plan ? &shared_plan->done : nullptr,
                           nullptr,
                           stream};
    const double* generated = nullptr;
    if (shape.window && shape.window->type != CURF_WINDOW_NONE) {
      auto& window =
          device.window<double>(window_key(shape.window, shape.band_bins, 64), stream, [&] {
            return host_window<double>(shape.window, shape.band_bins);
          });
      generated = static_cast<const double*>(window.device);
      use.window = &window.done;
    }
    const auto cells = batch_rows * shape.grid;
    const auto scratch_cells = cells + (shared ? shape.grid : 0);
    const auto bytes = checked_span_multiply(scratch_cells, sizeof(Complex<double>));
    const auto work_offset = checked_span_multiply(checked_span_add(bytes, 255) / 256, 256);
    const auto work_bytes =
        shared_plan ? std::max(plan.work_bytes, shared_plan->work_bytes) : plan.work_bytes;
    AsyncMemory scratch(checked_span_add(work_offset, work_bytes), device.pool, stream);
    auto coefficients = std::make_unique<AsyncMemory>(
        checked_span_multiply(rows * shape.compression.taps, sizeof(Complex<T>)),
        device.pool,
        stream);
    auto* spectrum = static_cast<Complex<double>*>(scratch.data);
    auto* shared_spectrum = shared ? spectrum + cells : nullptr;
    auto* work = static_cast<char*>(scratch.data) + work_offset;
    const DesignGrid layout{runtime_index(shape.compression.reference),
                            runtime_index(shape.weights),
                            shape.reference_rows,
                            shape.weight_rows,
                            shape.reference_samples,
                            shape.reference_trailing,
                            shape.weight_trailing,
                            shape.grid,
                            shape.first_bin,
                            shape.band_bins,
                            shape.centered};
    if (shared_plan) {
      pack_design_reference<T>
          <<<blocks(grid), threads, 0, stream>>>(layout, shared_spectrum, grid, 0, 1);
      cuda_check(cudaGetLastError());
      shared_plan->execute(shared_spectrum, work, CUFFT_FORWARD, stream);
      shared_use.finish();
    }
    for (std::int64_t row_offset = 0; row_offset < rows; row_offset += batch_rows) {
      const auto active_rows = std::min(batch_rows, rows - row_offset);
      if (!shared) {
        pack_design_reference<T><<<blocks(cells), threads, 0, stream>>>(layout,
                                                                        spectrum,
                                                                        cells,
                                                                        row_offset,
                                                                        active_rows);
        cuda_check(cudaGetLastError());
        plan.execute(spectrum, work, CUFFT_FORWARD, stream);
      }
      weight_design_spectrum<T><<<blocks(cells), threads, 0, stream>>>(layout,
                                                                       spectrum,
                                                                       shared_spectrum,
                                                                       generated,
                                                                       cells,
                                                                       row_offset,
                                                                       active_rows);
      cuda_check(cudaGetLastError());
      plan.execute(spectrum, work, CUFFT_INVERSE, stream);
      retain_design<T>
          <<<active_rows, threads, 0, stream>>>(layout,
                                                spectrum,
                                                status,
                                                static_cast<Complex<T>*>(coefficients->data),
                                                active_rows,
                                                row_offset,
                                                shape.first,
                                                shape.compression.taps,
                                                normalization);
      cuda_check(cudaGetLastError());
    }
    scratch.release();
    use.finish();
    return coefficients;
  }

  template std::unique_ptr<AsyncMemory> design_filter<float>(const WeightedShape&,
                                                             RuntimeIndex,
                                                             curf_compression_normalization,
                                                             cudaStream_t);
  template std::unique_ptr<AsyncMemory> design_filter<double>(const WeightedShape&,
                                                              RuntimeIndex,
                                                              curf_compression_normalization,
                                                              cudaStream_t);
}  // namespace curf::detail
