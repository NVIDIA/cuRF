// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SIGNAL_REFERENCE_CHIRP_HPP_
#define CURF_SIGNAL_REFERENCE_CHIRP_HPP_
#include <concepts>

#include "curf/detail/generated_requirements.hpp"
#include "curf/detail/signal_precision.hpp"
#include "curf/signal/reference_chirp.h"
#include "curf/signal/window.hpp"

namespace curf::signal {
  template <typename T>
  TensorRequirements generate_reference_chirp_requirements(std::int64_t samples,
                                                           double slope,
                                                           double rate) {
    return curf::detail::generated_query([=](curf_tensor_requirements* output,
                                             std::int64_t* shape,
                                             std::uint64_t capacity,
                                             curf_error* error) {
      return curf_generate_reference_chirp_requirements(samples,
                                                        slope,
                                                        rate,
                                                        curf::detail::generated_precision<T>(),
                                                        output,
                                                        shape,
                                                        capacity,
                                                        error);
    });
  }

  template <typename T>
  void generate_reference_chirp(const TensorOutput& output,
                                double slope,
                                double rate,
                                cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& tensor = output.tensor();
    curf::detail::check_complex_type<T>(tensor);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_generate_reference_chirp(&tensor, slope, rate, stream, &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  /// @brief Explicit host tag is deduced so an empty brace stream is unambiguous.
  template <typename T, typename Host>
    requires std::same_as<Host, host_execution>
  void generate_reference_chirp(const TensorOutput& output, double slope, double rate, Host) {
    check_contract();
    const auto& tensor = output.tensor();
    curf::detail::check_complex_type<T>(tensor);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_generate_reference_chirp_host(&tensor, slope, rate, &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }
}  // namespace curf::signal
#endif
