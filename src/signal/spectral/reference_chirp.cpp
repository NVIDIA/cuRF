// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/signal/reference_chirp.h"

#include <numbers>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/generated_vector.hpp"

namespace {
  template <typename T>
  void chirp(const DLTensor* output, double slope, double rate, bool host, cudaStream_t stream) {
    curf::detail::generated_vector<std::complex<T>, kDLComplex>(
        output,
        host,
        stream,
        [=](std::int64_t sample, std::int64_t) {
          const long double time = static_cast<long double>(sample) / rate;
          const long double phase = std::numbers::pi_v<long double> * slope * time * time;
          return std::complex<T>{curf::detail::generated_real<T>(std::cos(phase)),
                                 curf::detail::generated_real<T>(std::sin(phase))};
        });
  }

  void generate(const DLTensor* output, double slope, double rate, bool host, cudaStream_t stream) {
    curf::detail::chirp_controls(slope, rate);
    if (!output || output->dtype.code != kDLComplex || output->dtype.lanes != 1)
      throw std::invalid_argument("Reference chirp output must be complex float/double");
    if (output->dtype.bits == 64)
      chirp<float>(output, slope, rate, host, stream);
    else if (output->dtype.bits == 128)
      chirp<double>(output, slope, rate, host, stream);
    else
      throw std::invalid_argument("Reference chirp precision is unsupported");
  }
}  // namespace

extern "C" curf_status curf_generate_reference_chirp(const DLTensor* output,
                                                     double slope,
                                                     double rate,
                                                     cudaStream_t stream,
                                                     curf_error* error) {
  return curf::detail::guard_call("curf_generate_reference_chirp", error, [=] {
    generate(output, slope, rate, false, stream);
  });
}
extern "C" curf_status curf_generate_reference_chirp_host(const DLTensor* output,
                                                          double slope,
                                                          double rate,
                                                          curf_error* error) {
  return curf::detail::guard_call("curf_generate_reference_chirp_host", error, [=] {
    generate(output, slope, rate, true, nullptr);
  });
}
extern "C" curf_status curf_generate_reference_chirp_requirements(int64_t samples,
                                                                  double slope,
                                                                  double rate,
                                                                  curf_precision precision,
                                                                  curf_tensor_requirements* output,
                                                                  int64_t* shape,
                                                                  uint64_t capacity,
                                                                  curf_error* error) {
  return curf::detail::guard_call("curf_generate_reference_chirp_requirements", error, [=] {
    curf::detail::chirp_controls(slope, rate);
    curf::detail::generated_requirements(samples, precision, true, output, shape, capacity);
  });
}
