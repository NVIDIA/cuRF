// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Checked header-only forwarding for selective phase-gradient autofocus.
 */
#ifndef CURF_INCLUDE_CURF_SIGNAL_AUTOFOCUS_HPP_
#define CURF_INCLUDE_CURF_SIGNAL_AUTOFOCUS_HPP_

#include <array>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "curf/abi.hpp"
#include "curf/detail/signal_precision.hpp"
#include "curf/error.hpp"
#include "curf/requirements.hpp"
#include "curf/signal/autofocus.h"
#include "curf/tensor_argument.hpp"

namespace curf::signal {
  /** @brief Numerical termination, separate from library exceptions and CUDA completion. */
  enum class PgaTermination : std::int32_t {
    converged = CURF_PGA_CONVERGED,
    budget_exhausted = CURF_PGA_BUDGET_EXHAUSTED,
    refused_sharpness = CURF_PGA_REFUSED_SHARPNESS,
    refused_scatterers = CURF_PGA_REFUSED_SCATTERERS,
    refused_max_correction = CURF_PGA_REFUSED_MAX_CORRECTION,
    stopped_scatterers = CURF_PGA_STOPPED_SCATTERERS
  };

  /** @brief Independent owning allocation guidance for every selective PGA output. */
  struct PgaRequirements {
    TensorRequirements corrected_image;      ///< Same complex dtype/shape as input.
    TensorRequirements phase_error;          ///< Real azimuth-length vector.
    TensorRequirements sharpness;            ///< Double trace with one extra initial entry.
    TensorRequirements termination;          ///< Int32 scalar.
    TensorRequirements accepted_iterations;  ///< Int32 scalar.
  };

  /** @brief Query metadata-only compact output sizes; throws Error on invalid shape/axis/budget. */
  template <typename T>
  PgaRequirements pga_autofocus_requirements(const TensorInput& image,
                                             int azimuth_axis,
                                             std::int64_t max_iterations = 8) {
    check_contract();
    const auto& image_tensor = image.tensor();
    detail::check_complex_type<T>(image_tensor);
    curf_pga_requirements result{};
    std::array<std::int64_t, 4> shapes{};
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_pga_autofocus_requirements(&image_tensor,
                                                        &result,
                                                        shapes.data(),
                                                        shapes.size(),
                                                        azimuth_axis,
                                                        max_iterations,
                                                        &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    const auto own = [](const curf_tensor_requirements& record, std::vector<std::int64_t> shape) {
      return TensorRequirements{record.dtype,
                                std::move(shape),
                                record.minimum_alignment,
                                record.storage_bytes};
    };
    return {own(result.corrected_image, {shapes[0], shapes[1]}),
            own(result.phase_error, {shapes[2]}),
            own(result.sharpness, {shapes[3]}),
            own(result.termination, {}),
            own(result.accepted_iterations, {})};
  }

  /**
   * @brief Estimate phase error with explicit tuning and selective caller-owned outputs.
   * @tparam T Complex component type, float or double; real phase output must match.
   * @see curf_pga_autofocus for sampling, ambiguity, layout and synchronization rules.
   * @throws Error On invalid roles, preparation or observed CUDA/backend failures.
   */
  template <typename T>
  void pga_autofocus(const TensorInput& image,
                     const TensorOutput& corrected_image,
                     const TensorOutput& phase_error,
                     const TensorOutput& sharpness,
                     const TensorOutput& termination,
                     const TensorOutput& accepted_iterations,
                     int azimuth_axis,
                     std::int64_t max_iterations,
                     double window_fraction,
                     std::int64_t num_scatterers,
                     double max_phase_span_rad,
                     cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& image_tensor = image.tensor();
    const auto* corrected_image_tensor = corrected_image.get();
    const auto* phase_error_tensor = phase_error.get();
    const auto* sharpness_tensor = sharpness.get();
    const auto* termination_tensor = termination.get();
    const auto* accepted_iterations_tensor = accepted_iterations.get();
    detail::check_complex_type<T>(image_tensor);
    if (corrected_image_tensor) detail::check_complex_type<T>(*corrected_image_tensor);
    if (phase_error_tensor) detail::check_real_type<T>(*phase_error_tensor);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_pga_autofocus(&image_tensor,
                                           corrected_image_tensor,
                                           phase_error_tensor,
                                           sharpness_tensor,
                                           termination_tensor,
                                           accepted_iterations_tensor,
                                           azimuth_axis,
                                           max_iterations,
                                           window_fraction,
                                           num_scatterers,
                                           max_phase_span_rad,
                                           stream,
                                           &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  /**
   * @brief Use source-compatible provisional controls: eight steps, half width, sixteen rows.
   * @details No finite phase ceiling; unsuitable scenes may refuse. Review/tune for the collection.
   */
  template <typename T>
  void pga_autofocus(const TensorInput& image,
                     const TensorOutput& corrected_image,
                     const TensorOutput& phase_error,
                     int azimuth_axis,
                     cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& image_tensor = image.tensor();
    const auto* corrected_image_tensor = corrected_image.get();
    const auto* phase_error_tensor = phase_error.get();
    pga_autofocus<T>(image_tensor,
                     corrected_image_tensor,
                     phase_error_tensor,
                     nullptr,
                     nullptr,
                     nullptr,
                     azimuth_axis,
                     8,
                     0.5,
                     16,
                     std::numeric_limits<double>::infinity(),
                     stream);
  }
}  // namespace curf::signal
#endif  // CURF_INCLUDE_CURF_SIGNAL_AUTOFOCUS_HPP_
