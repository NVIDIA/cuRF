// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_COORDINATES_PULSED_AXES_HPP_
#define CURF_COORDINATES_PULSED_AXES_HPP_

#include <concepts>

#include "curf/constants.h"
#include "curf/coordinates/pulsed_axes.h"
#include "curf/detail/generated_requirements.hpp"
#include "curf/detail/numeric_precision.hpp"
#include "curf/signal/fft.hpp"
#include "curf/tensor_argument.hpp"

namespace curf::coordinates {
  template <typename T>
  TensorRequirements generate_doppler_frequency_axis_requirements(
      std::int64_t bins,
      double pulse_interval_s,
      signal::SpectrumOrdering ordering = signal::SpectrumOrdering::centered) {
    return curf::detail::generated_query([=](curf_tensor_requirements* output,
                                             std::int64_t* shape,
                                             std::uint64_t capacity,
                                             curf_error* error) {
      return curf_generate_doppler_frequency_axis_requirements(
          bins,
          pulse_interval_s,
          static_cast<curf_spectrum_ordering>(ordering),
          curf::detail::generated_precision<T>(),
          output,
          shape,
          capacity,
          error);
    });
  }

  template <typename T>
  void generate_doppler_frequency_axis(const TensorOutput& output,
                                       double pulse_interval_s,
                                       signal::SpectrumOrdering ordering,
                                       cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& tensor = output.tensor();
    curf::detail::check_real_type<T>(tensor);
    curf_error error = CURF_ERROR_INIT;
    const auto status =
        curf_generate_doppler_frequency_axis(&tensor,
                                             pulse_interval_s,
                                             static_cast<curf_spectrum_ordering>(ordering),
                                             stream,
                                             &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  template <typename T>
  void generate_doppler_frequency_axis(const TensorOutput& output,
                                       double pulse_interval_s,
                                       cudaStream_t stream = cudaStreamPerThread) {
    generate_doppler_frequency_axis<T>(output,
                                       pulse_interval_s,
                                       signal::SpectrumOrdering::centered,
                                       stream);
  }

  template <typename T>
  TensorRequirements generate_pulsed_range_axis_requirements(
      std::int64_t bins,
      double sample_rate_hz,
      double first_delay_s = 0.0,
      double propagation_speed_m_per_s = CURF_SPEED_OF_LIGHT_M_PER_S) {
    return curf::detail::generated_query([=](curf_tensor_requirements* output,
                                             std::int64_t* shape,
                                             std::uint64_t capacity,
                                             curf_error* error) {
      return curf_generate_pulsed_range_axis_requirements(bins,
                                                          sample_rate_hz,
                                                          first_delay_s,
                                                          propagation_speed_m_per_s,
                                                          curf::detail::generated_precision<T>(),
                                                          output,
                                                          shape,
                                                          capacity,
                                                          error);
    });
  }

  template <typename T>
  void generate_pulsed_range_axis(const TensorOutput& output,
                                  double sample_rate_hz,
                                  double first_delay_s,
                                  double propagation_speed_m_per_s,
                                  cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& tensor = output.tensor();
    curf::detail::check_real_type<T>(tensor);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_generate_pulsed_range_axis(&tensor,
                                                        sample_rate_hz,
                                                        first_delay_s,
                                                        propagation_speed_m_per_s,
                                                        stream,
                                                        &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  template <typename T, std::floating_point Delay>
  void generate_pulsed_range_axis(const TensorOutput& output,
                                  double sample_rate_hz,
                                  Delay first_delay_s,
                                  cudaStream_t stream = cudaStreamPerThread) {
    generate_pulsed_range_axis<T>(output,
                                  sample_rate_hz,
                                  static_cast<double>(first_delay_s),
                                  CURF_SPEED_OF_LIGHT_M_PER_S,
                                  stream);
  }

  template <typename T>
  void generate_pulsed_range_axis(const TensorOutput& output,
                                  double sample_rate_hz,
                                  cudaStream_t stream = cudaStreamPerThread) {
    generate_pulsed_range_axis<T>(output, sample_rate_hz, 0.0, CURF_SPEED_OF_LIGHT_M_PER_S, stream);
  }

}  // namespace curf::coordinates
#endif
