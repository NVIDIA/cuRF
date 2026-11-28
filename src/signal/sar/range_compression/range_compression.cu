// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda/std/complex>
#include <curf_internal/range_compression_kernels.cuh>
#include <limits>
#include <mutex>
#include <new>
#include <numbers>
#include <stdexcept>
#include <type_traits>

#include "common/processing/cuda_layout.hpp"
#include "common/processing/cuda_tensor.hpp"
#include "common/processing/resources.hpp"
#include "common/processing/scalar_controls.hpp"
#include "curf/error.hpp"
#include "signal/sar/range_compression/range_compression.hpp"
#include "signal/window/host.hpp"

namespace curf::detail {
  namespace {
    template <typename T>
    __global__ void prepare_half_bin_weights(cuda::std::complex<T>* phase,
                                             const T* taps,
                                             std::int64_t stride,
                                             std::int64_t samples,
                                             T radians_per_bin) {
      const std::int64_t step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
      for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           i < samples;
           i += step) {
        const T radians = static_cast<T>(i - samples / 2) * radians_per_bin;
        const T weight = taps ? taps[i * stride] : T{1};
        phase[i] = {cos(radians) * weight, sin(radians) * weight};
      }
    }

    bool compact_matrix(const TensorLayout& layout) {
      return layout.rank == 2 && layout.strides[1] == 1 &&
             (layout.shape[0] == 1 || layout.strides[0] == layout.shape[1]);
    }

    struct RangeRows {
      void* data;
      std::int64_t extents[kMaximumProcessingRank]{};
      std::int64_t strides[kMaximumProcessingRank]{};
      int rank;

      explicit RangeRows(const TensorLayout& layout) : data(layout.data), rank(layout.rank) {
        for (int axis = 0; axis < rank; ++axis) {
          extents[axis] = layout.shape[axis];
          strides[axis] = layout.strides[axis];
        }
      }

      __device__ std::int64_t offset(std::int64_t row, std::int64_t sample) const {
        if (rank == 2) return row * strides[0] + sample * strides[1];
        std::int64_t result = sample * strides[rank - 1];
        for (int axis = rank - 2; axis > 0; --axis) {
          result += (row % extents[axis]) * strides[axis];
          row /= extents[axis];
        }
        return result + row * strides[0];
      }
    };

    template <typename T>
    struct CheckedRangeHistory {
      using Complex = cuda::std::complex<T>;
      RangeRows source;
      const Complex* phase;
      const T* taps;
      std::int64_t tap_stride;
      T scale;
      bool center_before_fft;

      __device__ Complex operator()(std::int64_t row, std::int64_t stored, std::int64_t bin) const {
        Complex value = static_cast<const Complex*>(source.data)[source.offset(row, stored)];
        if (phase)
          value *= phase[stored];
        else if (taps)
          value *= taps[stored * tap_stride];
        if (center_before_fft) value *= (bin & 1) ? -scale : scale;
        return value;
      }
    };

    template <typename T>
    struct CheckedRangeProfiles {
      using Complex = cuda::std::complex<T>;
      RangeRows destination;
      T scale;

      __device__ void operator()(std::int64_t row, std::int64_t bin, Complex value) const {
        auto* output = static_cast<Complex*>(destination.data);
        output[destination.offset(row, bin)] = value * scale;
      }
    };

  }  // namespace

  /// @brief Validate the compression roles and enqueue packing, inverse FFT and output scaling.
  template <typename T>
  void range_compress(const DLTensor* input,
                      const DLTensor* taps,
                      const DLTensor* output,
                      const curf_window_spec* spec,
                      std::int64_t length,
                      curf_fft_normalization normalization,
                      cudaStream_t stream) {
    const auto recording = curf::detail::capture_info(stream);
    const auto in = device_layout(input, kDLComplex, sizeof(T) * 16);
    const auto out = device_layout(output, kDLComplex, sizeof(T) * 16);
    curf::detail::check_stream_context(stream);
    if (in.rank < 2 || out.rank != in.rank)
      throw std::invalid_argument(
          "Compression requires matching rank-two through rank-eight roles");
    const auto n = in.shape[in.rank - 1];
    const auto k = length == 0 ? n : length;
    if (n < 1 || k < n || out.shape[out.rank - 1] != k || normalization < 1 || normalization > 3)
      throw std::invalid_argument("FFT shapes, length or normalization mismatch");
    for (int axis = 0; axis < in.rank - 1; ++axis)
      if (in.shape[axis] != out.shape[axis])
        throw std::invalid_argument("Compression pulse-group extents differ");
    const auto rows = in.count / n;
    if (k > std::numeric_limits<int>::max() || rows > std::numeric_limits<int>::max())
      unsupported("FFT length/batch exceeds initial cuFFT profile");
    if (metadata_regions_overlap(in.region, out.region))
      throw std::invalid_argument("Compression input/output storage overlaps");
    TensorView window;
    if (spec) {
      curf_error error = CURF_ERROR_INIT;
      const auto status = curf_window_spec_validate(spec, &error);
      if (status != CURF_SUCCESS) {
        throw curf::Error(status, error);
      }
    }
    if (taps) {
      if (spec && spec->type != CURF_WINDOW_NONE) {
        throw std::invalid_argument("Supplied and generated windows conflict");
      }
      window = tensor_view(taps, 1, kDLFloat, sizeof(T) * 8);
      if (window.n0 != n) {
        throw std::invalid_argument("Window length differs from frequency extent");
      }
      if (metadata_regions_overlap(window.region, out.region))
        throw std::invalid_argument("Compression output overlaps supplied taps");
    }
    if (recording.active() && !taps && spec && spec->type != CURF_WINDOW_NONE)
      unsupported("Generate taps into caller storage before capture and supply that tensor");
    if (rows == 0) {
      return;
    }
    const auto count = curf::detail::checked_span_multiply(rows, k);
    const auto bytes = curf::detail::checked_span_multiply(count, sizeof(cuda::std::complex<T>));
    const double scale = normalization == CURF_FFT_BACKWARD ? 1.0 / static_cast<double>(k)
                         : normalization == CURF_FFT_ORTHO ? 1.0 / std::sqrt(static_cast<double>(k))
                                                           : 1.0;
    const T rounded = curf::detail::convert_control<T>(scale, [](double x) { return x > 0; });

    // Eager calls record completion; captured calls retain the prepared lane through retirement.
    auto& cache = curf::detail::resource_cache();
    auto& device = cache.device();
    std::lock_guard lock(device.mutex);
    device.prepare(recording.active());
    constexpr auto transform_type = std::is_same_v<T, float> ? CUFFT_C2C : CUFFT_Z2Z;
    auto& plan = device.plan({static_cast<int>(k), static_cast<int>(rows), transform_type},
                             stream,
                             recording);
    curf::detail::ResourceUse use{&plan.done, nullptr, stream, recording.active()};
    if (!taps && spec && spec->type != CURF_WINDOW_NONE) {
      auto& entry = device.window<T>(curf::detail::window_key(spec, n, sizeof(T) * 8), stream, [&] {
        return curf::detail::host_window<T>(spec, n);
      });
      window.data = entry.device;
      window.n0 = n;
      window.s0 = 1;
      use.window = &entry.done;
    }

    // Keep the packed spectrum, optional per-frequency weights and aligned
    // cuFFT work area in one stream-ordered allocation.
    const CompressionLayout layout{n, k};
    constexpr CompressionOrigin origin = CompressionOrigin::geometric_center;
    const bool half_bin = needs_half_bin_phase(origin, layout);
    const auto phase_bytes = half_bin ? checked_span_multiply(n, sizeof(cuda::std::complex<T>)) : 0;
    const auto scratch_bytes = checked_span_add(bytes, phase_bytes);
    const auto work_offset = checked_span_multiply(checked_span_add(scratch_bytes, 255) / 256, 256);
    if (work_offset > std::numeric_limits<std::size_t>::max() - plan.work_bytes) {
      throw std::bad_alloc();
    }
    curf::detail::AsyncMemory memory(work_offset + plan.work_bytes, device.pool, stream);
    auto* scratch = static_cast<cuda::std::complex<T>*>(memory.data);
    auto* workspace = static_cast<char*>(memory.data) + work_offset;
    auto* phase = half_bin ? scratch + count : nullptr;
    const auto fft_length = static_cast<std::uint64_t>(k);
    const bool center_before_fft =
        k > 1 && std::has_single_bit(fft_length) && compact_matrix(in) && compact_matrix(out);
    const CheckedRangeHistory<T> source{RangeRows(in),
                                        phase,
                                        static_cast<const T*>(window.data),
                                        window.s0,
                                        rounded,
                                        center_before_fft};
    const auto check = [] {
      cuda_check(cudaGetLastError());
      return true;
    };
    const bool submitted = submit_range_compression(
        layout,
        origin,
        rows,
        rows,
        scratch,
        center_before_fft,
        stream,
        source,
        CheckedRangeProfiles<T>{RangeRows(out), rounded},
        [&] {
          const unsigned blocks =
              static_cast<unsigned>(std::min<std::int64_t>(1 + (n - 1) / 256, 65535));
          prepare_half_bin_weights<<<blocks, 256, 0, stream>>>(
              phase,
              source.taps,
              source.tap_stride,
              n,
              std::numbers::pi_v<T> / static_cast<T>(k));
          return check();
        },
        [&] {
          plan.execute_to(scratch,
                          center_before_fft ? out.data : scratch,
                          workspace,
                          CUFFT_INVERSE,
                          stream);
          return true;
        },
        check);
    if (!submitted) throw std::invalid_argument("Invalid SAR range compression layout");
    memory.release();
    use.finish();
    if (!recording.active()) plan.prepared = true;
  }

  template void range_compress<float>(const DLTensor*,
                                      const DLTensor*,
                                      const DLTensor*,
                                      const curf_window_spec*,
                                      std::int64_t,
                                      curf_fft_normalization,
                                      cudaStream_t);
  template void range_compress<double>(const DLTensor*,
                                       const DLTensor*,
                                       const DLTensor*,
                                       const curf_window_spec*,
                                       std::int64_t,
                                       curf_fft_normalization,
                                       cudaStream_t);
}  // namespace curf::detail
