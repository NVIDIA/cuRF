// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/coordinates/fmcw_axes.h"

#include "common/processing/c_api_guard.hpp"
#include "common/processing/generated_vector.hpp"
#include "coordinates/processing/spectral_axis.hpp"

namespace {
  using curf::detail::axis_output_length;
  using curf::detail::signed_spectrum_bin;

  std::int64_t range_controls(std::int64_t length,
                              double rate,
                              double slope,
                              curf_fmcw_range_spectrum spectrum,
                              double speed) {
    curf::detail::chirp_controls(slope, rate);
    curf::detail::positive_generation_control(speed);
    if (length < 1 || (spectrum != CURF_FMCW_COMPLEX_FULL && spectrum != CURF_FMCW_REAL_HALF))
      throw std::invalid_argument("Range FFT length or spectrum interpretation is invalid");
    return spectrum == CURF_FMCW_REAL_HALF ? length / 2 + 1 : length;
  }

  void velocity_controls(double carrier,
                         double interval,
                         curf_spectrum_ordering ordering,
                         double speed) {
    curf::detail::positive_generation_control(carrier);
    curf::detail::positive_generation_control(interval);
    curf::detail::positive_generation_control(speed);
    if (ordering != CURF_SPECTRUM_UNCENTERED && ordering != CURF_SPECTRUM_CENTERED)
      throw std::invalid_argument("Velocity spectrum ordering is invalid");
  }

  template <typename T>
  void range_axis(const DLTensor* output,
                  std::int64_t length,
                  double rate,
                  double slope,
                  curf_fmcw_range_spectrum spectrum,
                  double speed,
                  cudaStream_t stream) {
    curf::detail::generated_vector<T, kDLFloat>(
        output,
        false,
        stream,
        [=](std::int64_t i, std::int64_t) {
          const bool real = spectrum == CURF_FMCW_REAL_HALF;
          const auto bin = real ? i : signed_spectrum_bin(i, length);
          const long double frequency = static_cast<long double>(rate) * bin / length;
          const long double denominator = 2.L * (real ? std::abs(slope) : slope);
          return curf::detail::generated_real<T>((real ? speed : -speed) * frequency / denominator);
        });
  }

  template <typename T>
  void velocity_axis(const DLTensor* output,
                     double carrier,
                     double interval,
                     curf_spectrum_ordering ordering,
                     double speed,
                     cudaStream_t stream) {
    curf::detail::generated_vector<T, kDLFloat>(
        output,
        false,
        stream,
        [=](std::int64_t i, std::int64_t length) {
          const auto bin =
              ordering == CURF_SPECTRUM_CENTERED ? i - length / 2 : signed_spectrum_bin(i, length);
          const long double denominator = 2.L * carrier * interval * length;
          return curf::detail::generated_real<T>(-static_cast<long double>(speed) * bin /
                                                 denominator);
        });
  }
}  // namespace

extern "C" curf_status curf_generate_fmcw_range_axis(const DLTensor* output,
                                                     int64_t length,
                                                     double rate,
                                                     double slope,
                                                     curf_fmcw_range_spectrum spectrum,
                                                     double speed,
                                                     cudaStream_t stream,
                                                     curf_error* error) {
  return curf::detail::guard_call("curf_generate_fmcw_range_axis", error, [=] {
    if (axis_output_length(output) != range_controls(length, rate, slope, spectrum, speed))
      throw std::invalid_argument("Range axis extent differs from the explicit FFT/spectrum shape");
    if (output->dtype.bits == 32)
      range_axis<float>(output, length, rate, slope, spectrum, speed, stream);
    else
      range_axis<double>(output, length, rate, slope, spectrum, speed, stream);
  });
}
extern "C" curf_status curf_generate_fmcw_range_axis_requirements(int64_t length,
                                                                  double rate,
                                                                  double slope,
                                                                  curf_fmcw_range_spectrum spectrum,
                                                                  double speed,
                                                                  curf_precision precision,
                                                                  curf_tensor_requirements* output,
                                                                  int64_t* shape,
                                                                  uint64_t capacity,
                                                                  curf_error* error) {
  return curf::detail::guard_call("curf_generate_fmcw_range_axis_requirements", error, [=] {
    const auto bins = range_controls(length, rate, slope, spectrum, speed);
    curf::detail::generated_requirements(bins, precision, false, output, shape, capacity);
  });
}
extern "C" curf_status curf_generate_velocity_axis(const DLTensor* output,
                                                   double carrier,
                                                   double interval,
                                                   curf_spectrum_ordering ordering,
                                                   double speed,
                                                   cudaStream_t stream,
                                                   curf_error* error) {
  return curf::detail::guard_call("curf_generate_velocity_axis", error, [=] {
    axis_output_length(output);
    velocity_controls(carrier, interval, ordering, speed);
    if (output->dtype.bits == 32)
      velocity_axis<float>(output, carrier, interval, ordering, speed, stream);
    else
      velocity_axis<double>(output, carrier, interval, ordering, speed, stream);
  });
}
extern "C" curf_status curf_generate_velocity_axis_requirements(int64_t bins,
                                                                double carrier,
                                                                double interval,
                                                                curf_spectrum_ordering ordering,
                                                                double speed,
                                                                curf_precision precision,
                                                                curf_tensor_requirements* output,
                                                                int64_t* shape,
                                                                uint64_t capacity,
                                                                curf_error* error) {
  return curf::detail::guard_call("curf_generate_velocity_axis_requirements", error, [=] {
    velocity_controls(carrier, interval, ordering, speed);
    curf::detail::generated_requirements(bins, precision, false, output, shape, capacity);
  });
}
