// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <matx.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda/std/array>
#include <cuda/std/limits>
#include <cuda/std/tuple>
#include <span>
#include <stdexcept>
#include <type_traits>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/matx_guard.hpp"
#include "common/processing/matx_views.hpp"
#include "coordinates/processing/transform.hpp"
#include "curf/coordinates/transform_device.h"
#include "curf/error.hpp"

namespace {
  /** @brief One MatX iteration evaluates and publishes one complete point, without scratch. */
  template <typename TOutput, typename InputView, typename OutputView, typename Transform>
  struct TransformPoint {
    Transform transform;
    InputView input;
    OutputView output;
    std::uint32_t* status;
    bool inverse, vector;

    template <std::size_t PointRank>
    __device__ int operator()(cuda::std::array<matx::index_t, PointRank> point, auto) const {
      constexpr int Rank = InputView::Rank();
      cuda::std::array<matx::index_t, Rank> index{};
      if constexpr (Rank > 1) {
        for (int i = 0; i < Rank - 1; ++i) index[i] = point[i];
      }
      double source[3], result[3];
      std::uint32_t failure = 0;
      for (int j = 0; j < 3; ++j) {
        index[Rank - 1] = j;
        source[j] = static_cast<double>(
            cuda::std::apply([&] __device__(auto... indices) { return input(indices...); }, index));
        if (!::isfinite(source[j])) failure |= CURF_TRANSFORM_STATUS_NONFINITE;
      }
      curf::detail::transform_triple(transform, source, result, inverse, vector);
      for (int j = 0; j < 3; ++j) {
        if (!::isfinite(result[j]))
          failure |= CURF_TRANSFORM_STATUS_NONFINITE;
        else if (::fabs(result[j]) > static_cast<double>(cuda::std::numeric_limits<TOutput>::max()))
          failure |= CURF_TRANSFORM_STATUS_OVERFLOW;
      }
      if (failure) atomicOr(status, failure);
      for (int j = 0; j < 3; ++j) {
        index[Rank - 1] = j;
        const TOutput value = failure ? TOutput{0} : static_cast<TOutput>(result[j]);
        cuda::std::apply([&] __device__(auto... indices) { output(indices...) = value; }, index);
      }
      // MatX executes this index expression for its stores; no result tensor is allocated.
      return 0;
    }
  };

  /** @brief Dispatch ranks into MatX views, preserving positive strides and byte offsets. */
  template <typename TInput, typename TOutput, int Rank = 1, typename Transform>
  void launch(const Transform& t,
              const curf::detail::TensorLayout& input,
              const curf::detail::TensorLayout& output,
              std::uint32_t* status,
              bool inverse,
              bool vector,
              cudaStream_t stream) {
    if (input.rank == Rank) {
      const auto in = curf::detail::matx_view<TInput, Rank>(input);
      auto out = curf::detail::matx_view<TOutput, Rank>(output);
      constexpr int PointRank = Rank == 1 ? 1 : Rank - 1;
      cuda::std::array<matx::index_t, PointRank> shape{};
      if constexpr (Rank == 1) {
        shape[0] = 1;
      } else {
        for (int i = 0; i < PointRank; ++i) shape[i] = input.shape[i];
      }
      // zeros supplies only a lazy point-index domain. MatX owns launch geometry and execution.
      auto points =
          matx::apply_idx(TransformPoint<TOutput, decltype(in), decltype(out), Transform>{t,
                                                                                          in,
                                                                                          out,
                                                                                          status,
                                                                                          inverse,
                                                                                          vector},
                          matx::zeros<int>(shape));
      points.run(stream);
    } else if constexpr (Rank < curf::detail::kMaximumProcessingRank) {
      launch<TInput, TOutput, Rank + 1>(t, input, output, status, inverse, vector, stream);
    }
  }

  /** @brief Validate every role before clearing status or submitting numerical work. */
  template <typename Transform>
  void apply(const Transform* t,
             const DLTensor* input,
             const DLTensor* output,
             const DLTensor* numerical_status,
             curf_transform_direction direction,
             bool vector,
             cudaStream_t stream) {
    namespace d = curf::detail;
    curf_error error = CURF_ERROR_INIT;
    const auto valid = [&] {
      if constexpr (std::is_same_v<Transform, curf_ecef_enu_transform>)
        return curf_ecef_enu_transform_validate(t, &error);
      else
        return curf_cartesian_transform_validate(t, &error);
    }();
    if (valid != CURF_SUCCESS) throw curf::Error(valid, error);
    if (!input || !output ||
        (direction != CURF_TRANSFORM_ECEF_TO_ENU && direction != CURF_TRANSFORM_ENU_TO_ECEF))
      throw std::invalid_argument("Invalid transform descriptor or direction");
    const auto input_bits = input->dtype.bits, output_bits = output->dtype.bits;
    if ((input_bits != 32 && input_bits != 64) || (output_bits != 32 && output_bits != 64))
      throw std::invalid_argument("Transform requires float32/64 tensors");
    const auto in = d::device_layout(input, kDLFloat, input_bits);
    const auto out = d::device_layout(output, kDLFloat, output_bits);
    const auto flag = d::device_scalar(numerical_status, kDLUInt, 32);
    if (in.rank != out.rank || in.shape[in.rank - 1] != 3)
      throw std::invalid_argument("Transform expects matching [...,3] arrays and uint32 scalar");
    for (int i = 0; i < in.rank; ++i)
      if (in.shape[i] != out.shape[i]) throw std::invalid_argument("Transform shapes differ");
    d::require_disjoint_metadata(in.region, out.region);
    d::require_disjoint_metadata(in.region, flag.region);
    d::require_disjoint_metadata(out.region, flag.region);
    const auto metadata = d::metadata_region_for(std::span(t, 1));
    for (auto region : {in.region, out.region, flag.region})
      d::require_disjoint_metadata(region, metadata);
    d::check_stream_context(stream);
    d::invoke_matx([&] {
      auto* status = static_cast<std::uint32_t*>(flag.data);
      auto scalar = matx::make_tensor<std::uint32_t>(status, {});
      (scalar = 0U).run(stream);
      if (in.count == 0) return;
      const bool inverse = direction == CURF_TRANSFORM_ENU_TO_ECEF;
      if (input_bits == 32 && output_bits == 32)
        launch<float, float>(d::execution_controls(*t), in, out, status, inverse, vector, stream);
      else if (input_bits == 32)
        launch<float, double>(d::execution_controls(*t), in, out, status, inverse, vector, stream);
      else if (output_bits == 32)
        launch<double, float>(d::execution_controls(*t), in, out, status, inverse, vector, stream);
      else
        launch<double, double>(d::execution_controls(*t), in, out, status, inverse, vector, stream);
    });
    d::cuda_check(cudaGetLastError());
  }
}  // namespace

extern "C" curf_status curf_transform_positions(const curf_ecef_enu_transform* t,
                                                const DLTensor* input,
                                                const DLTensor* output,
                                                const DLTensor* status,
                                                curf_transform_direction direction,
                                                cudaStream_t stream,
                                                curf_error* error) {
  return curf::detail::guard_call("curf_transform_positions", error, [=] {
    apply(t, input, output, status, direction, false, stream);
  });
}

extern "C" curf_status curf_transform_vectors(const curf_ecef_enu_transform* t,
                                              const DLTensor* input,
                                              const DLTensor* output,
                                              const DLTensor* status,
                                              curf_transform_direction direction,
                                              cudaStream_t stream,
                                              curf_error* error) {
  return curf::detail::guard_call("curf_transform_vectors", error, [=] {
    apply(t, input, output, status, direction, true, stream);
  });
}

extern "C" curf_status curf_cartesian_transform_positions(const curf_cartesian_transform* t,
                                                          const DLTensor* input,
                                                          const DLTensor* output,
                                                          const DLTensor* status,
                                                          cudaStream_t stream,
                                                          curf_error* error) {
  return curf::detail::guard_call("curf_cartesian_transform_positions", error, [=] {
    apply(t, input, output, status, CURF_TRANSFORM_ECEF_TO_ENU, false, stream);
  });
}

extern "C" curf_status curf_cartesian_transform_vectors(const curf_cartesian_transform* t,
                                                        const DLTensor* input,
                                                        const DLTensor* output,
                                                        const DLTensor* status,
                                                        cudaStream_t stream,
                                                        curf_error* error) {
  return curf::detail::guard_call("curf_cartesian_transform_vectors", error, [=] {
    apply(t, input, output, status, CURF_TRANSFORM_ECEF_TO_ENU, true, stream);
  });
}
