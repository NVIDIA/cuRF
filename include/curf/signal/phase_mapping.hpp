// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Checked uniform-coordinate phase transfer with explicit physical sampling.
 */
#ifndef CURF_INCLUDE_CURF_SIGNAL_PHASE_MAPPING_HPP_
#define CURF_INCLUDE_CURF_SIGNAL_PHASE_MAPPING_HPP_

#include "curf/abi.hpp"
#include "curf/detail/numeric_precision.hpp"
#include "curf/error.hpp"
#include "curf/signal/phase_mapping.h"
#include "curf/tensor_argument.hpp"

namespace curf::signal {
  /**
   * @brief Linearly transfer real T phase errors to explicit pulse coordinates.
   * @tparam T Phase storage precision, float or double.
   * @details All physical coordinate controls and interpolation arithmetic are double; output is
   * rounded to T. Establish Fourier conjugacy/order independently. No wrapping, unwrapping,
   * extrapolation or automatic length-based policy is introduced. Output is disjoint from input.
   * @see curf_map_pga_phase for complete shape, support, layout and lifetime rules.
   * @throws Error On invalid metadata/controls/support or observed backend/CUDA failures.
   */
  template <typename T>
  void map_pga_phase(const TensorInput& phase_error,
                     const TensorOutput& pulse_phase_error,
                     double source_origin,
                     double source_step,
                     double pulse_origin,
                     double pulse_step,
                     cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& phase_error_tensor = phase_error.tensor();
    const auto& pulse_phase_error_tensor = pulse_phase_error.tensor();
    curf::detail::check_real_type<T>(phase_error_tensor);
    curf::detail::check_real_type<T>(pulse_phase_error_tensor);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_map_pga_phase(&phase_error_tensor,
                                           &pulse_phase_error_tensor,
                                           source_origin,
                                           source_step,
                                           pulse_origin,
                                           pulse_step,
                                           stream,
                                           &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }
}  // namespace curf::signal
#endif  // CURF_INCLUDE_CURF_SIGNAL_PHASE_MAPPING_HPP_
