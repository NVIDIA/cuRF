// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Validated C++ window values and precision-checked execution overloads.
 */

#ifndef CURF_INCLUDE_CURF_SIGNAL_WINDOW_HPP_
#define CURF_INCLUDE_CURF_SIGNAL_WINDOW_HPP_

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <type_traits>

#include "curf/abi.hpp"
#include "curf/detail/signal_precision.hpp"
#include "curf/error.hpp"
#include "curf/signal/window.h"
#include "curf/tensor_argument.hpp"

namespace curf::signal {

  /// @brief C++ window-family selectors matching the C constants.
  enum class WindowType : std::uint32_t {
    none = 1,
    hann = 2,
    hamming = 3,
    blackman = 4,
    blackman_harris = 5,
    kaiser = 6,
    chebyshev = 7,
    taylor = 8,
    flat_top = 9,
    tukey = 10
  };

  /// @brief Raw or unit-coherent-gain coefficients; values match the C boundary.
  enum class WindowNormalization : std::uint32_t { none = 1, coherent_gain = 2 };

  /// @brief Explicit tag selecting synchronous CPU coefficient generation.
  struct host_execution {};

  /// @brief Own validated generated-window controls; coefficients are stored separately.
  class WindowSpec {
   public:
    /**
     * @brief Validate and copy family-specific controls without generating coefficients.
     * @param type Symmetric window family.
     * @param attenuation_db Positive attenuation for active Kaiser/Chebyshev/Taylor controls.
     * @param beta Optional nonnegative Kaiser beta, overriding attenuation when present.
     * @param nbar Positive Taylor near-constant-sidelobe count.
     * @param alpha Tukey taper fraction in [0,1].
     * @param normalization Raw coefficients or unit mean.
     * @throws Error On invalid active controls; std::runtime_error on contract mismatch.
     */
    explicit WindowSpec(WindowType type = WindowType::none,
                        double attenuation_db = 30,
                        std::optional<double> beta = std::nullopt,
                        std::int32_t nbar = 4,
                        double alpha = 0.5,
                        WindowNormalization normalization = WindowNormalization::coherent_gain)
        : spec_{static_cast<curf_window_type>(type),
                static_cast<curf_window_normalization>(normalization),
                beta.has_value() ? 1u : 0u,
                attenuation_db,
                beta.value_or(0),
                nbar,
                alpha} {
      check_contract();
      curf_error error = CURF_ERROR_INIT;
      const auto status = curf_window_spec_validate(&spec_, &error);
      if (status != CURF_SUCCESS) {
        throw Error(status, error);
      }
    }

    /// @brief Validate and copy an existing C record; invalid active controls throw Error.
    explicit WindowSpec(const curf_window_spec& spec) {
      check_contract();
      spec_ = spec;
      curf_error error = CURF_ERROR_INIT;
      const auto status = curf_window_spec_validate(&spec_, &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
    }

    /// @brief Return the selected symmetric family.
    WindowType type() const noexcept { return static_cast<WindowType>(spec_.type); }

    /// @brief Return the coefficient normalization policy.
    WindowNormalization normalization() const noexcept {
      return static_cast<WindowNormalization>(spec_.normalization);
    }

    /// @brief Return stored attenuation in decibels; family determines use.
    double sidelobe_attenuation_db() const noexcept { return spec_.sidelobe_attenuation_db; }

    /// @brief Copy the optional explicit Kaiser beta.
    std::optional<double> kaiser_beta() const noexcept {
      return spec_.has_kaiser_beta ? std::optional<double>(spec_.kaiser_beta) : std::nullopt;
    }

    /// @brief Return the stored Taylor near-constant-sidelobe count.
    std::int32_t taylor_nbar() const noexcept { return spec_.taylor_nbar; }

    /// @brief Return the stored Tukey taper fraction.
    double tukey_alpha() const noexcept { return spec_.tukey_alpha; }

    /// @brief Borrow the validated C controls for this value's lifetime.
    const curf_window_spec& c_record() const noexcept { return spec_; }

   private:
    curf_window_spec spec_;
  };

  /**
   * @brief Enqueue coefficient generation on a CUDA stream with explicit precision checking.
   * @tparam T Real output component type, float or double.
   * @throws Error On dtype/validation/submission failure; std::runtime_error on contract mismatch.
   * @see curf_generate_window
   */
  template <typename T>
  void generate_window(const TensorOutput& output,
                       const WindowSpec& spec,
                       cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& output_tensor = output.tensor();
    detail::check_real_type<T>(output_tensor);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_generate_window(&output_tensor, &spec.c_record(), stream, &error);
    if (status != CURF_SUCCESS) {
      throw Error(status, error);
    }
  }

  /**
   * @brief Generate CPU coefficients synchronously using the explicit host-execution tag.
   * @tparam T Real output component type, float or double.
   * @throws Error On invalid output/controls; std::runtime_error on contract mismatch.
   * @see curf_generate_window_host
   */
  template <typename T>
  void generate_window(const TensorOutput& output, const WindowSpec& spec, host_execution) {
    check_contract();
    const auto& output_tensor = output.tensor();
    detail::check_real_type<T>(output_tensor);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_generate_window_host(&output_tensor, &spec.c_record(), &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

}  // namespace curf::signal
#endif  // CURF_INCLUDE_CURF_SIGNAL_WINDOW_HPP_
