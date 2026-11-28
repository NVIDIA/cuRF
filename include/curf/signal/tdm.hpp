// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** @file
 * @brief Checked C++ scheduled TDM layouts and compensation.
 */
#ifndef CURF_SIGNAL_TDM_HPP_
#define CURF_SIGNAL_TDM_HPP_

#include <numeric>
#include <span>
#include <vector>

#include "curf/abi.hpp"
#include "curf/detail/generated_requirements.hpp"
#include "curf/detail/signal_precision.hpp"
#include "curf/error.hpp"
#include "curf/requirements.hpp"
#include "curf/signal/fft.hpp"
#include "curf/signal/tdm.h"
#include "curf/tensor_argument.hpp"

namespace curf::signal {
  struct PrincipalInterval {};
  inline constexpr PrincipalInterval assume_principal_interval{};

  class TxSchedule {
   public:
    explicit TxSchedule(std::span<const std::int64_t> order) : order_(order.begin(), order.end()) {
      if (order_.empty()) throw std::invalid_argument("TDM schedule must be nonempty");
      std::vector<bool> seen(order_.size());
      for (const auto tx : order_) {
        if (tx < 0 || static_cast<std::uint64_t>(tx) >= order_.size() || seen[tx])
          throw std::invalid_argument("TDM firing order must be a permutation");
        seen[tx] = true;
      }
    }

    static TxSchedule round_robin(std::size_t transmitters) {
      if (transmitters > INT64_MAX) throw std::invalid_argument("TDM schedule is too large");
      std::vector<std::int64_t> order(transmitters);
      std::iota(order.begin(), order.end(), std::int64_t{0});
      return TxSchedule(order);
    }

    std::span<const std::int64_t> firing_order() const noexcept { return order_; }
    curf_tdm_schedule c_schedule() const noexcept { return {order_.data(), order_.size()}; }

   private:
    std::vector<std::int64_t> order_;
  };

  template <typename T>
  TensorRequirements deinterleave_tdm_requirements(const TensorInput& input,
                                                   const TxSchedule& schedule,
                                                   int slow_time_axis,
                                                   int tx_output_axis) {
    check_contract();
    const auto& in = input.tensor();
    if (in.dtype.code == kDLComplex)
      detail::check_complex_type<T>(in);
    else
      detail::check_real_type<T>(in);
    return curf::detail::generated_query([&](curf_tensor_requirements* record,
                                             std::int64_t* shape,
                                             std::uint64_t capacity,
                                             curf_error* error) {
      return curf_deinterleave_tdm_requirements(&in,
                                                record,
                                                shape,
                                                capacity,
                                                schedule.c_schedule(),
                                                slow_time_axis,
                                                tx_output_axis,
                                                error);
    });
  }

  template <typename T>
  void deinterleave_tdm(const TensorInput& input,
                        const TensorOutput& output,
                        const TxSchedule& schedule,
                        int slow_time_axis,
                        int tx_output_axis,
                        cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& in = input.tensor();
    if (in.dtype.code == kDLComplex) {
      detail::check_complex_type<T>(in);
      detail::check_complex_type<T>(output.tensor());
    } else {
      detail::check_real_type<T>(in);
      detail::check_real_type<T>(output.tensor());
    }
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_deinterleave_tdm(&in,
                                              &output.tensor(),
                                              schedule.c_schedule(),
                                              slow_time_axis,
                                              tx_output_axis,
                                              stream,
                                              &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  template <typename T>
  TensorRequirements interleave_tdm_requirements(const TensorInput& input,
                                                 const TxSchedule& schedule,
                                                 int tx_axis,
                                                 int slow_time_axis) {
    check_contract();
    const auto& in = input.tensor();
    if (in.dtype.code == kDLComplex)
      detail::check_complex_type<T>(in);
    else
      detail::check_real_type<T>(in);
    return curf::detail::generated_query([&](curf_tensor_requirements* record,
                                             std::int64_t* shape,
                                             std::uint64_t capacity,
                                             curf_error* error) {
      return curf_interleave_tdm_requirements(&in,
                                              record,
                                              shape,
                                              capacity,
                                              schedule.c_schedule(),
                                              tx_axis,
                                              slow_time_axis,
                                              error);
    });
  }

  template <typename T>
  void interleave_tdm(const TensorInput& input,
                      const TensorOutput& output,
                      const TxSchedule& schedule,
                      int tx_axis,
                      int slow_time_axis,
                      cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& in = input.tensor();
    if (in.dtype.code == kDLComplex) {
      detail::check_complex_type<T>(in);
      detail::check_complex_type<T>(output.tensor());
    } else {
      detail::check_real_type<T>(in);
      detail::check_real_type<T>(output.tensor());
    }
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_interleave_tdm(&in,
                                            &output.tensor(),
                                            schedule.c_schedule(),
                                            tx_axis,
                                            slow_time_axis,
                                            stream,
                                            &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  template <typename T>
  TensorRequirements compensate_tdm_requirements(
      const TensorInput& input,
      const TxSchedule& schedule,
      PrincipalInterval,
      int tx_axis,
      int doppler_axis,
      SpectrumOrdering ordering = SpectrumOrdering::centered) {
    check_contract();
    const auto& in = input.tensor();
    detail::check_complex_type<T>(in);
    return curf::detail::generated_query([&](curf_tensor_requirements* record,
                                             std::int64_t* shape,
                                             std::uint64_t capacity,
                                             curf_error* error) {
      return curf_compensate_tdm_requirements(&in,
                                              record,
                                              shape,
                                              capacity,
                                              schedule.c_schedule(),
                                              CURF_ASSUME_PRINCIPAL_INTERVAL,
                                              tx_axis,
                                              doppler_axis,
                                              static_cast<curf_spectrum_ordering>(ordering),
                                              error);
    });
  }

  template <typename T>
  void compensate_tdm(const TensorInput& input,
                      const TensorOutput& output,
                      const TxSchedule& schedule,
                      PrincipalInterval,
                      int tx_axis,
                      int doppler_axis,
                      SpectrumOrdering ordering = SpectrumOrdering::centered,
                      cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& in = input.tensor();
    detail::check_complex_type<T>(in);
    detail::check_complex_type<T>(output.tensor());
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_compensate_tdm(&in,
                                            &output.tensor(),
                                            schedule.c_schedule(),
                                            CURF_ASSUME_PRINCIPAL_INTERVAL,
                                            tx_axis,
                                            doppler_axis,
                                            static_cast<curf_spectrum_ordering>(ordering),
                                            stream,
                                            &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }
}  // namespace curf::signal

#endif
