// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <climits>
#include <cmath>
#include <cuda/std/complex>
#include <curf_internal/spectrum_output.cuh>
#include <curf_internal/spectrum_pack.cuh>
#include <mutex>
#include <type_traits>
#include <vector>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/requirements.hpp"
#include "common/processing/resources.hpp"
#include "common/processing/runtime_layout.hpp"
#include "curf/signal/spectral.h"
#include "signal/window/host.hpp"

namespace curf::detail {
  namespace {
    struct SpectrumShape {
      RuntimeLayout input;
      std::vector<std::int64_t> output;
      int axis;
      std::int64_t samples, length, bins, trailing = 1, rows;
      int component_bits;
      bool real;
    };

    SpectrumShape spectrum_shape(const DLTensor* input,
                                 const DLTensor* taps,
                                 int axis,
                                 std::int64_t length,
                                 const curf_window_spec* window,
                                 curf_fft_normalization normalization,
                                 curf_spectrum_ordering ordering,
                                 bool execution) {
      if (!input || (input->dtype.code != kDLFloat && input->dtype.code != kDLComplex))
        throw std::invalid_argument("Spectrum requires real or complex float/double input");
      const bool real = input->dtype.code == kDLFloat;
      const int bits = real ? input->dtype.bits : input->dtype.bits / 2;
      if ((bits != 32 && bits != 64) || input->dtype.bits != bits * (real ? 1 : 2))
        throw std::invalid_argument("Spectrum component precision is unsupported");
      if (normalization < CURF_FFT_BACKWARD || normalization > CURF_FFT_FORWARD ||
          (ordering != CURF_SPECTRUM_UNCENTERED && ordering != CURF_SPECTRUM_CENTERED) ||
          (real && ordering == CURF_SPECTRUM_CENTERED))
        throw std::invalid_argument("Spectrum normalization or ordering is invalid");
      auto in = runtime_layout(input, input->dtype.code, input->dtype.bits, execution);
      if (axis < 0) axis += input->ndim;
      if (axis < 0 || axis >= input->ndim) throw std::invalid_argument("Spectrum axis is invalid");
      const auto samples = in.shape[axis];
      if (!length) length = samples;
      if (samples < 1 || length < samples || length > INT_MAX)
        throw std::invalid_argument(
            "Spectrum FFT length must cover the nonempty sample axis and fit INT_MAX");
      if (window) {
        curf_error error = CURF_ERROR_INIT;
        const auto status = curf_window_spec_validate(window, &error);
        if (status != CURF_SUCCESS) throw Error(status, error);
      }
      if (taps) {
        const auto coefficients = runtime_layout(taps, kDLFloat, bits, execution);
        if (coefficients.shape.size() != 1 || coefficients.shape[0] != samples ||
            (window && window->type != CURF_WINDOW_NONE))
          throw std::invalid_argument(
              "Spectrum supplied window length or generated-window conflict");
      }
      SpectrumShape result{std::move(in),
                           {},
                           axis,
                           samples,
                           length,
                           real ? length / 2 + 1 : length,
                           1,
                           0,
                           bits,
                           real};
      result.output = result.input.shape;
      result.output[axis] = result.bins;
      result.rows = result.input.count / samples;
      if (result.rows > INT_MAX) throw std::invalid_argument("Spectrum batch exceeds INT_MAX");
      if (result.rows)
        for (std::size_t i = axis + 1; i < result.output.size(); ++i)
          result.trailing *= result.output[i];
      return result;
    }

    template <typename T, typename Value>
    struct SpectrumInput {
      RuntimeIndex input;
      const T* taps;
      std::int64_t tap_stride, samples, trailing;

      __device__ Value operator()(std::int64_t row, std::int64_t sample) const {
        const auto logical =
            (row / trailing) * samples * trailing + row % trailing + sample * trailing;
        Value value = static_cast<const Value*>(input.data)[input.offset(logical)];
        if (taps) value *= taps[sample * tap_stride];
        return value;
      }
    };

    unsigned spectrum_blocks(std::int64_t count) {
      return static_cast<unsigned>(std::min<std::int64_t>(1 + (count - 1) / 256, 65535));
    }

    template <typename T, bool Real>
    void execute_spectrum(const SpectrumShape& shape,
                          const DLTensor* taps,
                          const DLTensor* output,
                          const curf_window_spec* window,
                          curf_fft_normalization normalization,
                          curf_spectrum_ordering ordering,
                          cudaStream_t stream) {
      const auto out = runtime_layout(output, kDLComplex, sizeof(T) * 16);
      if (out.shape != shape.output) throw std::invalid_argument("Spectrum output shape differs");
      if (metadata_regions_overlap(shape.input.region, out.region))
        throw std::invalid_argument("Spectrum output overlaps samples");
      TensorView coefficients;
      if (taps) {
        coefficients = tensor_view(taps, 1, kDLFloat, sizeof(T) * 8);
        if (metadata_regions_overlap(coefficients.region, out.region))
          throw std::invalid_argument("Spectrum output overlaps supplied taps");
      }
      check_stream_context(stream);
      const auto recording = capture_info(stream);
      if (recording.active() && window && window->type != CURF_WINDOW_NONE && !taps)
        unsupported("Generate the analysis window before capture and supply device taps");
      if (!shape.rows) return;
      const auto in_count = checked_span_multiply(shape.rows, shape.length);
      const auto out_count = checked_span_multiply(shape.rows, shape.bins);
      if (in_count > INT64_MAX || out_count > INT64_MAX)
        throw std::invalid_argument("Spectrum packed indexing exceeds INT64_MAX");
      const auto in_bytes = checked_span_multiply(in_count, sizeof(T) * (Real ? 1 : 2));
      const auto out_bytes = checked_span_multiply(out_count, sizeof(T) * 2);
      const auto align = [](std::uint64_t n) {
        return checked_span_multiply(checked_span_add(n, 255) / 256, 256);
      };
      const auto output_offset = align(in_bytes);
      const auto work_offset = align(checked_span_add(output_offset, out_bytes));
      auto& device = resource_cache().device();
      std::lock_guard lock(device.mutex);
      device.prepare(recording.active());
      constexpr cufftType type = Real ? (sizeof(T) == 4 ? CUFFT_R2C : CUFFT_D2Z)
                                      : (sizeof(T) == 4 ? CUFFT_C2C : CUFFT_Z2Z);
      auto& plan = device.plan({static_cast<int>(shape.length), static_cast<int>(shape.rows), type},
                               stream,
                               recording);
      ResourceUse use{&plan.done, nullptr, stream, recording.active()};
      if (!taps && window && window->type != CURF_WINDOW_NONE) {
        auto& entry = device.window<T>(window_key(window, shape.samples, sizeof(T) * 8),
                                       stream,
                                       [&] { return host_window<T>(window, shape.samples); });
        coefficients.data = entry.device;
        coefficients.s0 = 1;
        use.window = &entry.done;
      }
      AsyncMemory memory(checked_span_add(work_offset, plan.work_bytes), device.pool, stream);
      auto* transformed =
          reinterpret_cast<cuda::std::complex<T>*>(static_cast<char*>(memory.data) + output_offset);
      auto* workspace = static_cast<char*>(memory.data) + work_offset;
      using Value = std::conditional_t<Real, T, cuda::std::complex<T>>;
      const SpectrumInput<T, Value> reader{runtime_index(shape.input),
                                           static_cast<const T*>(coefficients.data),
                                           coefficients.s0,
                                           shape.samples,
                                           shape.trailing};
      pack_spectrum_rows<<<spectrum_blocks(in_count), 256, 0, stream>>>(
          static_cast<Value*>(memory.data),
          reader,
          shape.samples,
          shape.length,
          in_count);
      cuda_check(cudaGetLastError());
      plan.execute_to(memory.data, transformed, workspace, CUFFT_FORWARD, stream);
      const double scale = normalization == CURF_FFT_FORWARD ? 1.0 / shape.length
                           : normalization == CURF_FFT_ORTHO
                               ? 1.0 / std::sqrt(static_cast<double>(shape.length))
                               : 1;
      launch_spectrum_output<T>(
          transformed,
          MappedSpectrumOutput<RuntimeIndex>{runtime_index(out), shape.bins, shape.trailing},
          shape.bins,
          out_count,
          ordering == CURF_SPECTRUM_CENTERED,
          static_cast<T>(scale),
          stream);
      cuda_check(cudaGetLastError());
      memory.release();
      use.finish();
      if (!recording.active()) plan.prepared = true;
    }

    void spectrum(const DLTensor* input,
                  const DLTensor* taps,
                  const DLTensor* output,
                  int axis,
                  std::int64_t length,
                  const curf_window_spec* window,
                  curf_fft_normalization normalization,
                  curf_spectrum_ordering ordering,
                  cudaStream_t stream) {
      const auto shape =
          spectrum_shape(input, taps, axis, length, window, normalization, ordering, true);
      if (shape.component_bits == 32) {
        if (shape.real)
          execute_spectrum<float, true>(shape,
                                        taps,
                                        output,
                                        window,
                                        normalization,
                                        ordering,
                                        stream);
        else
          execute_spectrum<float, false>(shape,
                                         taps,
                                         output,
                                         window,
                                         normalization,
                                         ordering,
                                         stream);
      } else {
        if (shape.real)
          execute_spectrum<double, true>(shape,
                                         taps,
                                         output,
                                         window,
                                         normalization,
                                         ordering,
                                         stream);
        else
          execute_spectrum<double, false>(shape,
                                          taps,
                                          output,
                                          window,
                                          normalization,
                                          ordering,
                                          stream);
      }
    }

    void spectrum_requirements(const DLTensor* input,
                               const DLTensor* taps,
                               curf_tensor_requirements* output,
                               std::int64_t* shape_storage,
                               std::uint64_t capacity,
                               int axis,
                               std::int64_t length,
                               const curf_window_spec* window,
                               curf_fft_normalization normalization,
                               curf_spectrum_ordering ordering) {
      const auto shape =
          spectrum_shape(input, taps, axis, length, window, normalization, ordering, false);
      std::vector<MetadataRegion> borrowed;
      for (const auto* tensor : {input, taps}) {
        if (!tensor) continue;
        borrowed.push_back(metadata_region_for(std::span(tensor, 1)));
        borrowed.push_back(metadata_region_for(std::span(tensor->shape, tensor->ndim)));
        if (tensor->strides)
          borrowed.push_back(metadata_region_for(std::span(tensor->strides, tensor->ndim)));
      }
      if (window) borrowed.push_back(metadata_region_for(std::span(window, 1)));
      const DLDataType dtype{kDLComplex, static_cast<std::uint8_t>(shape.component_bits * 2), 1};
      auto staged = prepare_tensor_requirements(dtype,
                                                shape.output,
                                                shape.component_bits / 4,
                                                shape.component_bits / 4,
                                                output,
                                                shape_storage,
                                                capacity,
                                                borrowed);
      staged.publish();
    }
  }  // namespace
}  // namespace curf::detail

extern "C" curf_status curf_windowed_spectrum(const DLTensor* input,
                                              const DLTensor* taps,
                                              const DLTensor* output,
                                              int32_t axis,
                                              int64_t fft_length,
                                              const curf_window_spec* window,
                                              curf_fft_normalization normalization,
                                              curf_spectrum_ordering ordering,
                                              cudaStream_t stream,
                                              curf_error* error) {
  return curf::detail::guard_call("curf_windowed_spectrum", error, [=] {
    curf::detail::spectrum(input,
                           taps,
                           output,
                           axis,
                           fft_length,
                           window,
                           normalization,
                           ordering,
                           stream);
  });
}

extern "C" curf_status curf_windowed_spectrum_requirements(const DLTensor* input,
                                                           const DLTensor* taps,
                                                           curf_tensor_requirements* output,
                                                           int64_t* shape_storage,
                                                           uint64_t shape_capacity,
                                                           int32_t axis,
                                                           int64_t fft_length,
                                                           const curf_window_spec* window,
                                                           curf_fft_normalization normalization,
                                                           curf_spectrum_ordering ordering,
                                                           curf_error* error) {
  return curf::detail::guard_call("curf_windowed_spectrum_requirements", error, [=] {
    curf::detail::spectrum_requirements(input,
                                        taps,
                                        output,
                                        shape_storage,
                                        shape_capacity,
                                        axis,
                                        fft_length,
                                        window,
                                        normalization,
                                        ordering);
  });
}

extern "C" curf_status curf_range_fft(const DLTensor* input,
                                      const DLTensor* taps,
                                      const DLTensor* output,
                                      int64_t fft_length,
                                      const curf_window_spec* window,
                                      curf_fft_normalization normalization,
                                      cudaStream_t stream,
                                      curf_error* error) {
  return curf::detail::guard_call("curf_range_fft", error, [=] {
    curf::detail::spectrum(input,
                           taps,
                           output,
                           -1,
                           fft_length,
                           window,
                           normalization,
                           CURF_SPECTRUM_UNCENTERED,
                           stream);
  });
}

extern "C" curf_status curf_range_fft_requirements(const DLTensor* input,
                                                   const DLTensor* taps,
                                                   curf_tensor_requirements* output,
                                                   int64_t* shape_storage,
                                                   uint64_t shape_capacity,
                                                   int64_t fft_length,
                                                   const curf_window_spec* window,
                                                   curf_fft_normalization normalization,
                                                   curf_error* error) {
  return curf::detail::guard_call("curf_range_fft_requirements", error, [=] {
    curf::detail::spectrum_requirements(input,
                                        taps,
                                        output,
                                        shape_storage,
                                        shape_capacity,
                                        -1,
                                        fft_length,
                                        window,
                                        normalization,
                                        CURF_SPECTRUM_UNCENTERED);
  });
}

extern "C" curf_status curf_doppler_fft(const DLTensor* input,
                                        const DLTensor* taps,
                                        const DLTensor* output,
                                        int32_t axis,
                                        int64_t fft_length,
                                        const curf_window_spec* window,
                                        curf_fft_normalization normalization,
                                        curf_spectrum_ordering ordering,
                                        cudaStream_t stream,
                                        curf_error* error) {
  return curf::detail::guard_call("curf_doppler_fft", error, [=] {
    if (!input || input->dtype.code != kDLComplex)
      throw std::invalid_argument("Doppler FFT requires complex samples");
    curf::detail::spectrum(input,
                           taps,
                           output,
                           axis,
                           fft_length,
                           window,
                           normalization,
                           ordering,
                           stream);
  });
}

extern "C" curf_status curf_doppler_fft_requirements(const DLTensor* input,
                                                     const DLTensor* taps,
                                                     curf_tensor_requirements* output,
                                                     int64_t* shape_storage,
                                                     uint64_t shape_capacity,
                                                     int32_t axis,
                                                     int64_t fft_length,
                                                     const curf_window_spec* window,
                                                     curf_fft_normalization normalization,
                                                     curf_spectrum_ordering ordering,
                                                     curf_error* error) {
  return curf::detail::guard_call("curf_doppler_fft_requirements", error, [=] {
    if (!input || input->dtype.code != kDLComplex)
      throw std::invalid_argument("Doppler FFT requires complex samples");
    curf::detail::spectrum_requirements(input,
                                        taps,
                                        output,
                                        shape_storage,
                                        shape_capacity,
                                        axis,
                                        fft_length,
                                        window,
                                        normalization,
                                        ordering);
  });
}
