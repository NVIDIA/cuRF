// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef CURF_SIGNAL_NOTCH_HPP_
#define CURF_SIGNAL_NOTCH_HPP_
#include <vector>

#include "curf/abi.hpp"
#include "curf/detail/signal_precision.hpp"
#include "curf/error.hpp"
#include "curf/requirements.hpp"
#include "curf/signal/fft.hpp"
#include "curf/signal/notch.h"
#include "curf/tensor_argument.hpp"

namespace curf::signal {
  enum class NotchStatus : std::uint32_t {
    success = CURF_NOTCH_STATUS_SUCCESS,
    nonfinite_axis = CURF_NOTCH_STATUS_NONFINITE_AXIS,
    nonmonotonic_axis = CURF_NOTCH_STATUS_NONMONOTONIC_AXIS,
    nonuniform_axis = CURF_NOTCH_STATUS_NONUNIFORM_AXIS,
    invalid_spacing = CURF_NOTCH_STATUS_INVALID_SPACING
  };

  template <typename T>
  ProcessingRequirements velocity_notch_requirements(
      const TensorInput& input,
      const TensorInput& velocity_axis,
      double center = 0,
      double stop = 0,
      double transition = 0,
      bool cyclic = true,
      SpectrumOrdering ordering = SpectrumOrdering::centered) {
    check_contract();
    const auto& in = input.tensor();
    const auto& axis = velocity_axis.tensor();
    detail::check_complex_type<T>(in);
    detail::check_real_type<T>(axis);
    curf_processing_requirements record{};
    curf_error error = CURF_ERROR_INIT;
    auto status = curf_velocity_notch_requirements(&in,
                                                   &axis,
                                                   &record,
                                                   nullptr,
                                                   0,
                                                   center,
                                                   stop,
                                                   transition,
                                                   cyclic ? 1 : 0,
                                                   static_cast<curf_spectrum_ordering>(ordering),
                                                   &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    ProcessingRequirements result{{record.output.dtype,
                                   std::vector<std::int64_t>(record.output.ndim),
                                   record.output.minimum_alignment,
                                   record.output.storage_bytes},
                                  {}};
    status = curf_velocity_notch_requirements(&in,
                                              &axis,
                                              &record,
                                              result.output.shape.data(),
                                              result.output.shape.size(),
                                              center,
                                              stop,
                                              transition,
                                              cyclic ? 1 : 0,
                                              static_cast<curf_spectrum_ordering>(ordering),
                                              &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    result.validation_status = TensorRequirements{
        record.validation_status.dtype,
        std::vector<std::int64_t>(result.output.shape.begin(),
                                  result.output.shape.begin() + record.validation_status.ndim),
        record.validation_status.minimum_alignment,
        record.validation_status.storage_bytes};
    return result;
  }

  template <typename T>
  void velocity_notch(const TensorInput& input,
                      const TensorInput& velocity_axis,
                      const TensorOutput& output,
                      const TensorOutput& device_status,
                      double center,
                      double stop,
                      double transition,
                      bool cyclic,
                      SpectrumOrdering ordering,
                      cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& in = input.tensor();
    const auto& axis = velocity_axis.tensor();
    const auto& out = output.tensor();
    const auto& flags = device_status.tensor();
    detail::check_complex_type<T>(in);
    detail::check_complex_type<T>(out);
    detail::check_real_type<T>(axis);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_velocity_notch(&in,
                                            &axis,
                                            &out,
                                            &flags,
                                            center,
                                            stop,
                                            transition,
                                            cyclic ? 1 : 0,
                                            static_cast<curf_spectrum_ordering>(ordering),
                                            stream,
                                            &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  template <typename T>
  void velocity_notch(const TensorInput& input,
                      const TensorInput& velocity_axis,
                      const TensorOutput& output,
                      const TensorOutput& status,
                      double center,
                      double stop,
                      double transition,
                      bool cyclic,
                      cudaStream_t stream = cudaStreamPerThread) {
    velocity_notch<T>(input,
                      velocity_axis,
                      output,
                      status,
                      center,
                      stop,
                      transition,
                      cyclic,
                      SpectrumOrdering::centered,
                      stream);
  }

  template <typename T>
  void velocity_notch(const TensorInput& input,
                      const TensorInput& velocity_axis,
                      const TensorOutput& output,
                      const TensorOutput& status,
                      cudaStream_t stream = cudaStreamPerThread) {
    velocity_notch<
        T>(input, velocity_axis, output, status, 0, 0, 0, true, SpectrumOrdering::centered, stream);
  }
}  // namespace curf::signal
#endif
