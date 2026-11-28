// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_COORDINATES_FMCW_AXES_HPP_
#define CURF_COORDINATES_FMCW_AXES_HPP_
#include <concepts>

#include "curf/constants.h"
#include "curf/coordinates/fmcw_axes.h"
#include "curf/detail/generated_requirements.hpp"
#include "curf/detail/numeric_precision.hpp"
#include "curf/signal/fft.hpp"
#include "curf/tensor_argument.hpp"

namespace curf::coordinates {
  enum class FmcwRangeSpectrum : std::uint32_t {
    complex_full = CURF_FMCW_COMPLEX_FULL,
    real_half = CURF_FMCW_REAL_HALF
  };

  template <typename T>
  TensorRequirements generate_fmcw_range_axis_requirements(
      std::int64_t length,
      double rate,
      double slope,
      FmcwRangeSpectrum spectrum,
      double speed = CURF_SPEED_OF_LIGHT_M_PER_S) {
    return curf::detail::generated_query([=](curf_tensor_requirements* output,
                                             std::int64_t* shape,
                                             std::uint64_t capacity,
                                             curf_error* error) {
      return curf_generate_fmcw_range_axis_requirements(
          length,
          rate,
          slope,
          static_cast<curf_fmcw_range_spectrum>(spectrum),
          speed,
          curf::detail::generated_precision<T>(),
          output,
          shape,
          capacity,
          error);
    });
  }

  template <typename T, std::floating_point Speed>
  void generate_fmcw_range_axis(const TensorOutput& output,
                                std::int64_t length,
                                double rate,
                                double slope,
                                FmcwRangeSpectrum spectrum,
                                Speed speed,
                                cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& tensor = output.tensor();
    curf::detail::check_real_type<T>(tensor);
    curf_error error = CURF_ERROR_INIT;
    const auto status =
        curf_generate_fmcw_range_axis(&tensor,
                                      length,
                                      rate,
                                      slope,
                                      static_cast<curf_fmcw_range_spectrum>(spectrum),
                                      static_cast<double>(speed),
                                      stream,
                                      &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  template <typename T>
  void generate_fmcw_range_axis(const TensorOutput& output,
                                std::int64_t length,
                                double rate,
                                double slope,
                                FmcwRangeSpectrum spectrum,
                                cudaStream_t stream = cudaStreamPerThread) {
    generate_fmcw_range_axis<T>(output,
                                length,
                                rate,
                                slope,
                                spectrum,
                                CURF_SPEED_OF_LIGHT_M_PER_S,
                                stream);
  }

  template <typename T>
  TensorRequirements generate_velocity_axis_requirements(
      std::int64_t bins,
      double carrier,
      double interval,
      signal::SpectrumOrdering ordering = signal::SpectrumOrdering::centered,
      double speed = CURF_SPEED_OF_LIGHT_M_PER_S) {
    return curf::detail::generated_query([=](curf_tensor_requirements* output,
                                             std::int64_t* shape,
                                             std::uint64_t capacity,
                                             curf_error* error) {
      return curf_generate_velocity_axis_requirements(bins,
                                                      carrier,
                                                      interval,
                                                      static_cast<curf_spectrum_ordering>(ordering),
                                                      speed,
                                                      curf::detail::generated_precision<T>(),
                                                      output,
                                                      shape,
                                                      capacity,
                                                      error);
    });
  }

  template <typename T, std::floating_point Speed>
  void generate_velocity_axis(const TensorOutput& output,
                              double carrier,
                              double interval,
                              signal::SpectrumOrdering ordering,
                              Speed speed,
                              cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& tensor = output.tensor();
    curf::detail::check_real_type<T>(tensor);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_generate_velocity_axis(&tensor,
                                                    carrier,
                                                    interval,
                                                    static_cast<curf_spectrum_ordering>(ordering),
                                                    static_cast<double>(speed),
                                                    stream,
                                                    &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  template <typename T>
  void generate_velocity_axis(const TensorOutput& output,
                              double carrier,
                              double interval,
                              signal::SpectrumOrdering ordering,
                              cudaStream_t stream = cudaStreamPerThread) {
    generate_velocity_axis<T>(output,
                              carrier,
                              interval,
                              ordering,
                              CURF_SPEED_OF_LIGHT_M_PER_S,
                              stream);
  }

  template <typename T>
  void generate_velocity_axis(const TensorOutput& output,
                              double carrier,
                              double interval,
                              cudaStream_t stream = cudaStreamPerThread) {
    generate_velocity_axis<T>(output,
                              carrier,
                              interval,
                              signal::SpectrumOrdering::centered,
                              stream);
  }
}  // namespace curf::coordinates
#endif
