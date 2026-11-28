// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Shared-tensor C++ entry points for ECEF/ENU GPU transforms.
 */
#ifndef CURF_INCLUDE_CURF_COORDINATES_TRANSFORM_DEVICE_HPP_
#define CURF_INCLUDE_CURF_COORDINATES_TRANSFORM_DEVICE_HPP_
#include "curf/coordinates/transform.hpp"
#include "curf/coordinates/transform_device.h"
#include "curf/detail/numeric_precision.hpp"
#include "curf/tensor_argument.hpp"

namespace curf::coordinates {
  /** @brief Transform positions; explicit template types check actual input/output precision.
   * @details No implicit copies/synchronization. Check numerical status after completion.
   */
  template <typename TInput, typename TOutput>
  void transform_positions(const EcefEnuTransform& transform,
                           const TensorInput& input,
                           const TensorOutput& output,
                           const TensorOutput& numerical_status,
                           TransformDirection direction,
                           cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& in = input.tensor();
    const auto& out = output.tensor();
    const auto& flag = numerical_status.tensor();
    curf::detail::check_real_type<TInput>(in);
    curf::detail::check_real_type<TOutput>(out);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_transform_positions(&transform.c_record(),
                                                 &in,
                                                 &out,
                                                 &flag,
                                                 static_cast<curf_transform_direction>(direction),
                                                 stream,
                                                 &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  /** @brief Rotate vectors without translation; precision and lifetime rules match positions. */
  template <typename TInput, typename TOutput>
  void transform_vectors(const EcefEnuTransform& transform,
                         const TensorInput& input,
                         const TensorOutput& output,
                         const TensorOutput& numerical_status,
                         TransformDirection direction,
                         cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& in = input.tensor();
    const auto& out = output.tensor();
    const auto& flag = numerical_status.tensor();
    curf::detail::check_real_type<TInput>(in);
    curf::detail::check_real_type<TOutput>(out);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_transform_vectors(&transform.c_record(),
                                               &in,
                                               &out,
                                               &flag,
                                               static_cast<curf_transform_direction>(direction),
                                               stream,
                                               &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  /** @brief Apply a complete Cartesian relationship; precision, status and lifetimes are explicit.
   */
  template <typename TInput, typename TOutput>
  void transform_positions(const CartesianTransform& transform,
                           const TensorInput& input,
                           const TensorOutput& output,
                           const TensorOutput& numerical_status,
                           cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& in = input.tensor();
    const auto& out = output.tensor();
    const auto& flag = numerical_status.tensor();
    curf::detail::check_real_type<TInput>(in);
    curf::detail::check_real_type<TOutput>(out);
    curf_error error = CURF_ERROR_INIT;
    const auto status =
        curf_cartesian_transform_positions(&transform.c_record(), &in, &out, &flag, stream, &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  /** @brief Apply a complete Cartesian relationship; precision, status and lifetimes are explicit.
   */
  template <typename TInput, typename TOutput>
  void transform_vectors(const CartesianTransform& transform,
                         const TensorInput& input,
                         const TensorOutput& output,
                         const TensorOutput& numerical_status,
                         cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& in = input.tensor();
    const auto& out = output.tensor();
    const auto& flag = numerical_status.tensor();
    curf::detail::check_real_type<TInput>(in);
    curf::detail::check_real_type<TOutput>(out);
    curf_error error = CURF_ERROR_INIT;
    const auto status =
        curf_cartesian_transform_vectors(&transform.c_record(), &in, &out, &flag, stream, &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

}  // namespace curf::coordinates
#endif  // CURF_INCLUDE_CURF_COORDINATES_TRANSFORM_DEVICE_HPP_
