// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/coordinates/pulsed_axes.h"

#include "common/processing/c_api_guard.hpp"
#include "common/processing/generated_vector.hpp"
#include "coordinates/processing/spectral_axis.hpp"

namespace {
  using curf::detail::axis_output_length;
  using curf::detail::signed_spectrum_bin;

  template <typename T, typename Value>
  void write_pulsed_axis_typed(const DLTensor* output, cudaStream_t stream, const Value& value) {
    curf::detail::generated_vector<T, kDLFloat>(
        output,
        false,
        stream,
        [&](std::int64_t i, std::int64_t bins) {
          return curf::detail::generated_real<T>(value(i, bins));
        });
  }

  template <typename Value>
  void write_pulsed_axis(const DLTensor* output, cudaStream_t stream, const Value& value) {
    if (output->dtype.bits == 32)
      write_pulsed_axis_typed<float>(output, stream, value);
    else
      write_pulsed_axis_typed<double>(output, stream, value);
  }

  void doppler_frequency_controls(double pulse_interval_s, curf_spectrum_ordering ordering) {
    curf::detail::positive_generation_control(pulse_interval_s);
    if (ordering != CURF_SPECTRUM_CENTERED && ordering != CURF_SPECTRUM_UNCENTERED)
      throw std::invalid_argument("Doppler spectrum ordering is invalid");
  }

  void pulsed_range_controls(double sample_rate_hz,
                             double first_delay_s,
                             double propagation_speed_m_per_s) {
    curf::detail::positive_generation_control(sample_rate_hz);
    curf::detail::positive_generation_control(propagation_speed_m_per_s);
    if (!std::isfinite(first_delay_s)) throw std::invalid_argument("First delay must be finite");
  }
}  // namespace

extern "C" curf_status curf_generate_doppler_frequency_axis(const DLTensor* output,
                                                            double pulse_interval_s,
                                                            curf_spectrum_ordering ordering,
                                                            cudaStream_t stream,
                                                            curf_error* error) {
  return curf::detail::guard_call("curf_generate_doppler_frequency_axis", error, [=] {
    axis_output_length(output);
    doppler_frequency_controls(pulse_interval_s, ordering);
    const auto value = [=](std::int64_t i, std::int64_t bins) {
      return (ordering == CURF_SPECTRUM_CENTERED ? i - bins / 2 : signed_spectrum_bin(i, bins)) /
             (static_cast<long double>(pulse_interval_s) * bins);
    };
    write_pulsed_axis(output, stream, value);
  });
}

extern "C" curf_status curf_generate_doppler_frequency_axis_requirements(
    int64_t bins,
    double pulse_interval_s,
    curf_spectrum_ordering ordering,
    curf_precision precision,
    curf_tensor_requirements* output,
    int64_t* shape,
    uint64_t capacity,
    curf_error* error) {
  return curf::detail::guard_call("curf_generate_doppler_frequency_axis_requirements", error, [=] {
    doppler_frequency_controls(pulse_interval_s, ordering);
    curf::detail::generated_requirements(bins, precision, false, output, shape, capacity);
  });
}

extern "C" curf_status curf_generate_pulsed_range_axis(const DLTensor* output,
                                                       double sample_rate_hz,
                                                       double first_delay_s,
                                                       double propagation_speed_m_per_s,
                                                       cudaStream_t stream,
                                                       curf_error* error) {
  return curf::detail::guard_call("curf_generate_pulsed_range_axis", error, [=] {
    axis_output_length(output);
    pulsed_range_controls(sample_rate_hz, first_delay_s, propagation_speed_m_per_s);
    const auto value = [=](std::int64_t i, std::int64_t) {
      return (static_cast<long double>(first_delay_s) +
              i / static_cast<long double>(sample_rate_hz)) *
             propagation_speed_m_per_s / 2;
    };
    write_pulsed_axis(output, stream, value);
  });
}

extern "C" curf_status curf_generate_pulsed_range_axis_requirements(
    int64_t bins,
    double sample_rate_hz,
    double first_delay_s,
    double propagation_speed_m_per_s,
    curf_precision precision,
    curf_tensor_requirements* output,
    int64_t* shape,
    uint64_t capacity,
    curf_error* error) {
  return curf::detail::guard_call("curf_generate_pulsed_range_axis_requirements", error, [=] {
    pulsed_range_controls(sample_rate_hz, first_delay_s, propagation_speed_m_per_s);
    curf::detail::generated_requirements(bins, precision, false, output, shape, capacity);
  });
}
