// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <matx.h>

#include <cmath>
#include <cstdint>
#include <cuda/std/array>
#include <cuda/std/cmath>
#include <cuda/std/complex>
#include <cuda/std/limits>
#include <stdexcept>
#include <type_traits>

#include "common/processing/matx_guard.hpp"
#include "common/processing/matx_views.hpp"
#include "curf/signal/conditioning.h"
#include "signal/conditioning/conditioning.hpp"

namespace curf::detail {
  namespace {

    /// @brief Retain the existing phase-correction stage's sincos and complex multiplication
    /// formula.
    template <typename T>
    struct PhaseValue {
      int sign;

      __host__ __device__ cuda::std::complex<T> operator()(cuda::std::complex<T> value,
                                                           T phase) const {
        T sine{}, cosine{};
        if constexpr (std::is_same_v<T, float>)
          sincosf(static_cast<T>(sign) * phase, &sine, &cosine);
        else
          sincos(static_cast<T>(sign) * phase, &sine, &cosine);
        return {value.real() * cosine - value.imag() * sine,
                value.real() * sine + value.imag() * cosine};
      }
    };

    /// @brief Fuse broadcasting and arithmetic into MatX's executor without materialized
    /// intermediates.
    template <typename Value, typename T, int Rank, bool Phase>
    void assign(const TensorLayout& input,
                const TensorLayout& coefficients,
                const TensorLayout& output,
                int axis,
                int sign,
                cudaStream_t stream) {
      auto destination = curf::detail::matx_view<Value, Rank>(output);
      const auto samples = curf::detail::matx_view<Value, Rank>(input);
      const auto taps = curf::detail::matx_view<T, 1>(coefficients);
      cuda::std::array<matx::index_t, Rank> broadcast{};
      for (int i = 0; i < Rank; ++i) broadcast[i] = input.shape[i];
      broadcast[axis] = matx::matxKeepDim;
      const auto expanded = matx::clone<Rank>(taps, broadcast);
      if constexpr (Phase)
        (destination = matx::apply(PhaseValue<T>{sign}, samples, expanded)).run(stream);
      else
        (destination = samples * expanded).run(stream);
    }

    /// @brief Select a static-rank MatX view while retaining a small checked runtime C interface.
    template <typename Value, typename T, bool Phase, int Rank = 1>
    void dispatch_rank(const TensorLayout& input,
                       const TensorLayout& coefficients,
                       const TensorLayout& output,
                       int axis,
                       int sign,
                       cudaStream_t stream) {
      if (input.rank == Rank) {
        assign<Value, T, Rank, Phase>(input, coefficients, output, axis, sign, stream);
      } else if constexpr (Rank < curf::detail::kMaximumProcessingRank) {
        dispatch_rank<Value, T, Phase, Rank + 1>(input, coefficients, output, axis, sign, stream);
      }
    }

    /// @brief Preflight complete roles/aliasing before any output write or backend submission.
    template <typename Value, typename T, bool Phase>
    void apply(const DLTensor* input,
               const DLTensor* coefficients,
               const DLTensor* output,
               int axis,
               int sign,
               cudaStream_t stream) {
      constexpr int code = std::is_same_v<Value, T> ? kDLFloat : kDLComplex;
      constexpr int bits = sizeof(Value) * 8;
      const auto in = curf::detail::device_layout(input, code, bits);
      const auto out = curf::detail::device_layout(output, code, bits);
      const auto taps = curf::detail::device_layout(coefficients, kDLFloat, sizeof(T) * 8);
      if (axis < 0) axis += in.rank;
      if (axis < 0 || axis >= in.rank || taps.rank != 1 || out.rank != in.rank ||
          taps.shape[0] != in.shape[axis])
        throw std::invalid_argument("Conditioning axis or coefficient/output shape mismatch");
      for (int i = 0; i < in.rank; ++i)
        if (in.shape[i] != out.shape[i])
          throw std::invalid_argument("Conditioning output shape differs from the input");
      curf::detail::primary_alias(in, out);
      if (curf::detail::metadata_regions_overlap(taps.region, out.region))
        throw std::invalid_argument("Conditioning output overlaps its coefficient/phase vector");
      curf::detail::check_stream_context(stream);
      if (!in.count) return;
      curf::detail::invoke_matx(
          [&] { dispatch_rank<Value, T, Phase>(in, taps, out, axis, sign, stream); });
      curf::detail::cuda_check(cudaGetLastError());
    }

    /// @brief Dispatch documented DLPack component precision; C++ retains its own explicit checks.
    template <bool Phase>
    void dispatch(const DLTensor* input,
                  const DLTensor* coefficients,
                  const DLTensor* output,
                  int axis,
                  int sign,
                  cudaStream_t stream) {
      if (!input) throw std::invalid_argument("Conditioning input is null");
      if (input->dtype.code == kDLComplex && input->dtype.bits == 64)
        apply<cuda::std::complex<float>, float, Phase>(input,
                                                       coefficients,
                                                       output,
                                                       axis,
                                                       sign,
                                                       stream);
      else if (input->dtype.code == kDLComplex && input->dtype.bits == 128)
        apply<cuda::std::complex<double>, double, Phase>(input,
                                                         coefficients,
                                                         output,
                                                         axis,
                                                         sign,
                                                         stream);
      else if constexpr (!Phase) {
        if (input->dtype.code == kDLFloat && input->dtype.bits == 32)
          apply<float, float, false>(input, coefficients, output, axis, sign, stream);
        else if (input->dtype.code == kDLFloat && input->dtype.bits == 64)
          apply<double, double, false>(input, coefficients, output, axis, sign, stream);
        else
          throw std::invalid_argument("Conditioning samples require real/complex float32/64");
      } else {
        throw std::invalid_argument("Phase application requires complex64/128 samples");
      }
    }
  }  // namespace

  void apply_window(const DLTensor* input,
                    const DLTensor* coefficients,
                    const DLTensor* output,
                    std::int32_t axis,
                    cudaStream_t stream) {
    dispatch<false>(input, coefficients, output, axis, 1, stream);
  }

  void apply_phase(const DLTensor* input,
                   const DLTensor* phase,
                   const DLTensor* output,
                   std::int32_t axis,
                   curf_phase_sign sign,
                   cudaStream_t stream) {
    if (sign != CURF_PHASE_ADD && sign != CURF_PHASE_SUBTRACT)
      throw std::invalid_argument("Unknown phase sign; select explicit add or subtract");
    dispatch<true>(input, phase, output, axis, sign, stream);
  }

  namespace {
    /// @brief Convert a checked reduction into flags without a host readback or shared status
    /// cache.
    struct DenominatorStatus {
      __host__ __device__ std::uint32_t operator()(double sum) const {
        if (!cuda::std::isfinite(sum)) return CURF_WINDOW_STATUS_NONFINITE_DENOMINATOR;
        return sum == 0 ? CURF_WINDOW_STATUS_ZERO_DENOMINATOR : CURF_WINDOW_STATUS_SUCCESS;
      }
    };

    /// @brief Compute in double, retaining a nonzero sum when dividing it by L would underflow.
    struct NormalizedWide {
      std::int64_t count;

      __host__ __device__ double operator()(double value, double sum) const {
        if (!cuda::std::isfinite(sum) || sum == 0) return 0;
        const double mean = sum / static_cast<double>(count);
        return mean != 0 ? value / mean : (value / sum) * static_cast<double>(count);
      }
    };

    /// @brief Detect output range failure before narrowing a finite double to sample precision.
    template <typename T>
    struct OutputStatus {
      __host__ __device__ std::uint32_t operator()(double value) const {
        return !cuda::std::isfinite(value) || fabs(value) > cuda::std::numeric_limits<T>::max()
                   ? CURF_WINDOW_STATUS_OUTPUT_OVERFLOW
                   : 0;
      }
    };

    struct MergeStatus {
      __host__ __device__ std::uint32_t operator()(double sum, std::uint32_t range) const {
        const DenominatorStatus denominator;
        return denominator(sum) | range;
      }
    };

    template <typename T>
    struct NormalizedValue {
      __host__ __device__ T operator()(double value, std::uint32_t flags) const {
        return flags ? T{0} : static_cast<T>(value);
      }
    };

    /// @brief Keep value errors on the GPU, using MatX reduction, guarded application and storage.
    template <typename T>
    void normalize(const DLTensor* coefficients,
                   const DLTensor* output,
                   const DLTensor* device_status,
                   curf_window_normalization mode,
                   cudaStream_t stream) {
      const auto input = curf::detail::device_layout(coefficients, kDLFloat, sizeof(T) * 8);
      const auto destination = curf::detail::device_layout(output, kDLFloat, sizeof(T) * 8);
      if (input.rank != 1 || destination.rank != 1 || input.shape[0] < 1 ||
          destination.shape[0] != input.shape[0])
        throw std::invalid_argument("Normalization requires positive matching vectors");
      curf::detail::primary_alias(input, destination);
      curf::detail::TensorView status{};
      if (device_status) {
        status = curf::detail::device_scalar(device_status, kDLUInt, 32);
        if (curf::detail::metadata_regions_overlap(status.region, input.region) ||
            curf::detail::metadata_regions_overlap(status.region, destination.region))
          throw std::invalid_argument("Normalization status overlaps numerical storage");
      }
      curf::detail::check_stream_context(stream);
      curf::detail::invoke_matx([&] {
        auto source = curf::detail::matx_view<T, 1>(input);
        auto out = curf::detail::matx_view<T, 1>(destination);
        if (mode == CURF_WINDOW_NORMALIZATION_NONE) {
          matx::copy(out, source, matx::cudaExecutor{stream});
          if (device_status) {
            auto flag = matx::detail::tensor_impl_t<std::uint32_t, 1>(
                static_cast<std::uint32_t*>(status.data),
                cuda::std::array<matx::index_t, 1>{1});
            (flag = CURF_WINDOW_STATUS_SUCCESS).run(stream);
          }
          return;
        }
        auto sum = matx::make_tensor<double>({}, matx::MATX_ASYNC_DEVICE_MEMORY, stream);
        auto flag = matx::make_tensor<std::uint32_t>({}, matx::MATX_ASYNC_DEVICE_MEMORY, stream);
        (sum = matx::sum(matx::as_type<double>(source))).run(stream);
        const auto expanded_sum = matx::clone<1>(sum, {input.shape[0]});
        const auto normalized = matx::apply(NormalizedWide{input.shape[0]},
                                            matx::as_type<double>(source),
                                            expanded_sum);
        (flag = matx::max(matx::apply(OutputStatus<T>{}, normalized))).run(stream);
        (flag = matx::apply(MergeStatus{}, sum, flag)).run(stream);
        (out =
             matx::apply(NormalizedValue<T>{}, normalized, matx::clone<1>(flag, {input.shape[0]})))
            .run(stream);
        if (device_status) {
          auto destination_flag = matx::detail::tensor_impl_t<std::uint32_t, 0>(
              static_cast<std::uint32_t*>(status.data),
              cuda::std::array<matx::index_t, 0>{});
          (destination_flag = flag).run(stream);
        }
      });
      curf::detail::cuda_check(cudaGetLastError());
    }
  }  // namespace

  void normalize_window(const DLTensor* coefficients,
                        const DLTensor* output,
                        const DLTensor* device_status,
                        curf_window_normalization mode,
                        cudaStream_t stream) {
    if (!coefficients ||
        (mode != CURF_WINDOW_NORMALIZATION_NONE && mode != CURF_WINDOW_NORMALIZATION_COHERENT_GAIN))
      throw std::invalid_argument(
          "Normalization requires coefficient metadata and an explicit mode");
    if (coefficients->dtype.bits == 32)
      normalize<float>(coefficients, output, device_status, mode, stream);
    else if (coefficients->dtype.bits == 64)
      normalize<double>(coefficients, output, device_status, mode, stream);
    else
      throw std::invalid_argument("Normalization requires real float32/64 coefficients");
  }

}  // namespace curf::detail
