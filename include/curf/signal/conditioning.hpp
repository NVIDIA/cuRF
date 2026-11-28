// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Checked C++ axis-local window and phase primitives.
 */
#ifndef CURF_INCLUDE_CURF_SIGNAL_CONDITIONING_HPP_
#define CURF_INCLUDE_CURF_SIGNAL_CONDITIONING_HPP_

#include <concepts>
#include <cstdint>
#include <span>
#include <vector>

#include "curf/abi.hpp"
#include "curf/detail/generated_requirements.hpp"
#include "curf/detail/signal_precision.hpp"
#include "curf/error.hpp"
#include "curf/requirements.hpp"
#include "curf/signal/conditioning.h"
#include "curf/signal/window.hpp"
#include "curf/tensor_argument.hpp"

namespace curf::signal {
  /// @brief Choose addition/subtraction of a supplied phase; no sign is inferred from the data.
  enum class PhaseSign : std::int32_t { add = CURF_PHASE_ADD, subtract = CURF_PHASE_SUBTRACT };

  /// @brief Independent numerical flags; nonzero status invalidates the normalized coefficients.
  enum class WindowStatus : std::uint32_t {
    success = CURF_WINDOW_STATUS_SUCCESS,
    nonfinite_denominator = CURF_WINDOW_STATUS_NONFINITE_DENOMINATOR,
    zero_denominator = CURF_WINDOW_STATUS_ZERO_DENOMINATOR,
    output_overflow = CURF_WINDOW_STATUS_OUTPUT_OVERFLOW
  };

  /** @brief Describe normalized-tap storage and available validation status, without CUDA. */
  template <typename T>
  ProcessingRequirements normalize_window_requirements(const TensorInput& coefficients,
                                                       WindowNormalization normalization) {
    check_contract();
    const auto& coefficients_tensor = coefficients.tensor();
    detail::check_real_type<T>(coefficients_tensor);
    curf_processing_requirements record{};
    curf_error error = CURF_ERROR_INIT;
    auto status =
        curf_normalize_window_requirements(&coefficients_tensor,
                                           &record,
                                           nullptr,
                                           0,
                                           static_cast<curf_window_normalization>(normalization),
                                           &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    ProcessingRequirements result{{record.output.dtype,
                                   std::vector<std::int64_t>(record.output.ndim),
                                   record.output.minimum_alignment,
                                   record.output.storage_bytes},
                                  {}};
    status =
        curf_normalize_window_requirements(&coefficients_tensor,
                                           &record,
                                           result.output.shape.data(),
                                           result.output.shape.size(),
                                           static_cast<curf_window_normalization>(normalization),
                                           &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    if (record.flags & CURF_REQUIREMENTS_HAS_VALIDATION_STATUS)
      result.validation_status = TensorRequirements{record.validation_status.dtype,
                                                    {},
                                                    record.validation_status.minimum_alignment,
                                                    record.validation_status.storage_bytes};
    return result;
  }

  /** @brief Normalize existing taps; numerical denominator failures are reported on the device. */
  template <typename T>
  void normalize_window(const TensorInput& coefficients,
                        const TensorOutput& output,
                        const TensorOutput& device_status,
                        WindowNormalization normalization,
                        cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& coefficients_tensor = coefficients.tensor();
    const auto& output_tensor = output.tensor();
    const auto& device_status_tensor = device_status.tensor();
    detail::check_real_type<T>(coefficients_tensor);
    detail::check_real_type<T>(output_tensor);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_normalize_window(&coefficients_tensor,
                                              &output_tensor,
                                              &device_status_tensor,
                                              static_cast<curf_window_normalization>(normalization),
                                              stream,
                                              &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  /** @brief Normalize or copy without status; request the full overload to inspect numerical flags.
   */
  template <typename T>
  void normalize_window(const TensorInput& coefficients,
                        const TensorOutput& output,
                        WindowNormalization normalization,
                        cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& coefficients_tensor = coefficients.tensor();
    const auto& output_tensor = output.tensor();
    detail::check_real_type<T>(coefficients_tensor);
    detail::check_real_type<T>(output_tensor);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_normalize_window(&coefficients_tensor,
                                              &output_tensor,
                                              nullptr,
                                              static_cast<curf_window_normalization>(normalization),
                                              stream,
                                              &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  /** @brief Multiply by supplied taps without changing their scale; T is component precision. */
  template <typename T>
  void apply_window(const TensorInput& input,
                    const TensorInput& coefficients,
                    const TensorOutput& output,
                    int axis,
                    cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& input_tensor = input.tensor();
    const auto& coefficients_tensor = coefficients.tensor();
    const auto& output_tensor = output.tensor();
    if (input_tensor.dtype.code == kDLComplex) {
      detail::check_complex_type<T>(input_tensor);
      detail::check_complex_type<T>(output_tensor);
    } else {
      detail::check_real_type<T>(input_tensor);
      detail::check_real_type<T>(output_tensor);
    }
    detail::check_real_type<T>(coefficients_tensor);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_apply_window(&input_tensor,
                                          &coefficients_tensor,
                                          &output_tensor,
                                          axis,
                                          stream,
                                          &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  /** @brief Apply known per-axis radians; retains explicit precision and sign checks. */
  template <typename T>
  void apply_phase(const TensorInput& input,
                   const TensorInput& phase,
                   const TensorOutput& output,
                   int axis,
                   PhaseSign sign,
                   cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& input_tensor = input.tensor();
    const auto& phase_tensor = phase.tensor();
    const auto& output_tensor = output.tensor();
    detail::check_complex_type<T>(input_tensor);
    detail::check_complex_type<T>(output_tensor);
    detail::check_real_type<T>(phase_tensor);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_apply_phase(&input_tensor,
                                         &phase_tensor,
                                         &output_tensor,
                                         axis,
                                         static_cast<curf_phase_sign>(sign),
                                         stream,
                                         &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }
  /** @brief Checked complex conjugate with caller-owned output. */
  template <typename T>
  void conjugate(const TensorInput& input,
                 const TensorOutput& output,
                 cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& in = input.tensor();
    const auto& out = output.tensor();
    detail::check_complex_type<T>(in);
    detail::check_complex_type<T>(out);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_conjugate(&in, &out, stream, &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  /** @brief Checked complex dechirp with caller-owned output. */
  template <typename T>
  void dechirp(const TensorInput& input,
               const TensorInput& coefficients,
               const TensorOutput& output,
               int axis,
               cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& in = input.tensor();
    const auto& out = output.tensor();
    detail::check_complex_type<T>(in);
    detail::check_complex_type<T>(out);
    const auto& values = coefficients.tensor();
    detail::check_complex_type<T>(values);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_dechirp(&in, &values, &out, axis, stream, &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  /** @brief Checked complex apply channel gains with caller-owned output. */
  template <typename T>
  void apply_channel_gains(const TensorInput& input,
                           const TensorInput& coefficients,
                           const TensorOutput& output,
                           int axis,
                           cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& in = input.tensor();
    const auto& out = output.tensor();
    detail::check_complex_type<T>(in);
    detail::check_complex_type<T>(out);
    const auto& values = coefficients.tensor();
    detail::check_complex_type<T>(values);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_apply_channel_gains(&in, &values, &out, axis, stream, &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  /// @brief Guard count-aware channel correction before inactive/invalid sample access.
  template <typename T>
  void apply_channel_gains(const TensorInput& input,
                           const TensorInput& gains,
                           const TensorInput& valid_rows,
                           const TensorOutput& output,
                           const TensorOutput& status,
                           int channel_axis,
                           int row_axis,
                           cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& in = input.tensor();
    const auto& coefficients = gains.tensor();
    const auto& counts = valid_rows.tensor();
    const auto& out = output.tensor();
    const auto& flags = status.tensor();
    curf::detail::check_complex_type<T>(in);
    curf::detail::check_complex_type<T>(coefficients);
    curf::detail::check_complex_type<T>(out);
    curf_error error = CURF_ERROR_INIT;
    const auto result = curf_apply_channel_gains_counted(&in,
                                                         &coefficients,
                                                         &counts,
                                                         &out,
                                                         &flags,
                                                         channel_axis,
                                                         row_axis,
                                                         stream,
                                                         &error);
    if (result != CURF_SUCCESS) throw Error(result, error);
  }

  template <typename T>
  TensorRequirements power_requirements(const TensorInput& input,
                                        std::span<const std::int32_t> axes = {}) {
    check_contract();
    const auto& tensor = input.tensor();
    curf::detail::check_complex_type<T>(tensor);
    return curf::detail::generated_query([&](curf_tensor_requirements* output,
                                             std::int64_t* shape,
                                             std::uint64_t capacity,
                                             curf_error* error) {
      return curf_power_requirements(&tensor,
                                     axes.data(),
                                     axes.size(),
                                     output,
                                     shape,
                                     capacity,
                                     error);
    });
  }

  /// @brief Explicit reduction axes; span deduction keeps zero/braces stream calls unambiguous.
  template <typename T, typename Axis, std::size_t Extent>
    requires std::same_as<std::remove_const_t<Axis>, std::int32_t>
  void power(const TensorInput& input,
             const TensorOutput& output,
             std::span<Axis, Extent> axes,
             cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& in = input.tensor();
    const auto& out = output.tensor();
    curf::detail::check_complex_type<T>(in);
    curf::detail::check_real_type<T>(out);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_power(&in, &out, axes.data(), axes.size(), stream, &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  /// @brief Shape-preserving squared magnitude without implicit integration or averaging.
  template <typename T>
  void power(const TensorInput& input,
             const TensorOutput& output,
             cudaStream_t stream = cudaStreamPerThread) {
    power<T>(input, output, std::span<const std::int32_t>{}, stream);
  }

  enum class ClutterMethod : std::uint32_t {
    none = CURF_CLUTTER_NONE,
    mean_subtraction = CURF_CLUTTER_MEAN_SUBTRACTION,
    single_delay = CURF_CLUTTER_SINGLE_DELAY,
    double_delay = CURF_CLUTTER_DOUBLE_DELAY,
    double_delay_preserve_length = CURF_CLUTTER_DOUBLE_DELAY_PRESERVE_LENGTH
  };

  template <typename T>
  ProcessingRequirements suppress_clutter_requirements(const TensorInput& input,
                                                       const TensorInput* weights,
                                                       int axis,
                                                       ClutterMethod method) {
    check_contract();
    const auto& in = input.tensor();
    if (in.dtype.code == kDLComplex)
      curf::detail::check_complex_type<T>(in);
    else
      curf::detail::check_real_type<T>(in);
    const DLTensor* coefficients = weights ? &weights->tensor() : nullptr;
    if (coefficients) curf::detail::check_real_type<T>(*coefficients);
    curf_processing_requirements record{};
    curf_error error = CURF_ERROR_INIT;
    auto status = curf_suppress_clutter_requirements(&in,
                                                     coefficients,
                                                     &record,
                                                     nullptr,
                                                     0,
                                                     axis,
                                                     static_cast<curf_clutter_method>(method),
                                                     &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    ProcessingRequirements result{{record.output.dtype,
                                   std::vector<std::int64_t>(record.output.ndim),
                                   record.output.minimum_alignment,
                                   record.output.storage_bytes},
                                  {}};
    status = curf_suppress_clutter_requirements(&in,
                                                coefficients,
                                                &record,
                                                result.output.shape.data(),
                                                result.output.shape.size(),
                                                axis,
                                                static_cast<curf_clutter_method>(method),
                                                &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    if (record.flags & CURF_REQUIREMENTS_HAS_VALIDATION_STATUS)
      result.validation_status = TensorRequirements{record.validation_status.dtype,
                                                    {},
                                                    record.validation_status.minimum_alignment,
                                                    record.validation_status.storage_bytes};
    return result;
  }

  template <typename T>
  ProcessingRequirements suppress_clutter_requirements(const TensorInput& input,
                                                       int axis,
                                                       ClutterMethod method) {
    return suppress_clutter_requirements<T>(input, nullptr, axis, method);
  }

  template <typename T>
  void suppress_clutter(const TensorInput& input,
                        const TensorInput* weights,
                        const TensorOutput& output,
                        const TensorOutput* device_status,
                        int axis,
                        ClutterMethod method,
                        cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& in = input.tensor();
    const auto& out = output.tensor();
    if (in.dtype.code == kDLComplex) {
      curf::detail::check_complex_type<T>(in);
      curf::detail::check_complex_type<T>(out);
    } else {
      curf::detail::check_real_type<T>(in);
      curf::detail::check_real_type<T>(out);
    }
    const DLTensor* coefficients = weights ? &weights->tensor() : nullptr;
    const DLTensor* flags = device_status ? &device_status->tensor() : nullptr;
    if (coefficients) curf::detail::check_real_type<T>(*coefficients);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_suppress_clutter(&in,
                                              coefficients,
                                              &out,
                                              flags,
                                              axis,
                                              static_cast<curf_clutter_method>(method),
                                              stream,
                                              &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  template <typename T>
  void suppress_clutter(const TensorInput& input,
                        const TensorOutput& output,
                        int axis,
                        ClutterMethod method,
                        cudaStream_t stream = cudaStreamPerThread) {
    suppress_clutter<T>(input, nullptr, output, nullptr, axis, method, stream);
  }

}  // namespace curf::signal
#endif  // CURF_INCLUDE_CURF_SIGNAL_CONDITIONING_HPP_
