// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Thin checked C++ conveniences over the composable SAR host setup.
 */
#ifndef CURF_INCLUDE_CURF_SIGNAL_SAR_SETUP_HPP_
#define CURF_INCLUDE_CURF_SIGNAL_SAR_SETUP_HPP_
#include <cstdint>
#include <iostream>

#include "curf/abi.hpp"
#include "curf/error.hpp"
#include "curf/signal/sar_processing.hpp"
#include "curf/signal/sar_setup.h"
#include "curf/tensor_argument.hpp"

namespace curf::signal {
  /** @brief Borrowed native views, with no owned payload or file lifetime. */
  struct SarApertureInputs {
    TensorInput transmit_position_m;
    TensorInput receive_position_m;
    TensorInput reference_position_m;
    TensorInput frequency_origin_hz;
    TensorInput frequency_step_hz;
    std::int64_t frequency_samples;
    std::int64_t fft_length;

    /** @brief Resolve associated input descriptors after compatibility validation. */
    curf_sar_aperture_inputs native() const {
      check_contract();
      return {transmit_position_m.get(),
              receive_position_m.get(),
              reference_position_m.get(),
              frequency_origin_hz.get(),
              frequency_step_hz.get(),
              frequency_samples,
              fft_length};
    }
  };

  /** @brief Common sampling and effective-aperture metadata. */
  using SarApertureGeometry = curf_sar_aperture_geometry;
  /** @brief Explicit image intent and overridable model controls. */
  using SarImageRequest = curf_sar_image_request;
  /** @brief Combined convenience result; owns values only. */
  using SarImageSetup = curf_sar_image_setup;
  /** @brief Approximation measurements and numerical refusal flags. */
  using SarSetupDiagnostics = curf_sar_setup_diagnostics;
  /** @brief Overridable model acceptance controls, independent of total image error. */
  using SarSetupLimits = curf_sar_setup_limits;
  /** @brief Polar sampling and physical phase-transfer coordinates. */
  using UniformPgaSetup = curf_uniform_pga_setup;

  /** @brief Assess both path models at affine-grid setup and emit the selected model's warning. */
  inline curf_backprojection_assessment assess_affine_backprojection(
      const TensorInput& transmit,
      const TensorInput& receive,
      const TensorInput& references,
      const curf_image_grid& grid,
      double maximum_frequency_hz,
      double range_spacing_m,
      curf_backprojection_model model,
      double phase_limit_rad = CURF_SAR_SETUP_DEFAULT_PHASE_LIMIT_RAD,
      std::ostream& warnings = std::clog) {
    check_contract();
    curf_backprojection_assessment result{};
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_assess_affine_backprojection(transmit.get(),
                                                          receive.get(),
                                                          references.get(),
                                                          &grid,
                                                          maximum_frequency_hz,
                                                          range_spacing_m,
                                                          phase_limit_rad,
                                                          model,
                                                          &result,
                                                          &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    if (result.advisory == CURF_BACKPROJECTION_ADVISORY_MIDPOINT_ACCURACY)
      warnings << "Warning: midpoint backprojection accuracy may be degraded. "
                  "Consider the slower explicit Tx/Rx model.";
    else if (result.advisory == CURF_BACKPROJECTION_ADVISORY_EXPLICIT_TX_RX_COST)
      warnings << "Warning: explicit Tx/Rx backprojection is likely unnecessary for this "
                  "phase tolerance. Consider the faster midpoint model.";
    if (result.advisory != CURF_BACKPROJECTION_ADVISORY_NONE)
      warnings << " Midpoint bound " << result.midpoint_phase_bound_rad << " rad, "
               << result.midpoint_bin_bound << " range bins (phase limit " << phase_limit_rad
               << " rad).\n";
    return result;
  }

  /** @brief Construct default image intent without selecting an aperture or executing processing.
   */
  inline SarImageRequest make_sar_image_request(std::int64_t rows,
                                                std::int64_t columns,
                                                double row_spacing_m,
                                                double column_spacing_m) {
    check_contract();
    SarImageRequest result{};
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_sar_image_request_default(&result,
                                                       rows,
                                                       columns,
                                                       row_spacing_m,
                                                       column_spacing_m,
                                                       &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    return result;
  }

  /** @brief Populate caller midpoint storage after complete native-input validation. */
  inline SarApertureGeometry prepare_midpoint_sar_aperture(const SarApertureInputs& inputs,
                                                           const TensorOutput& positions) {
    check_contract();
    const auto native_inputs = inputs.native();
    const auto& positions_tensor = positions.tensor();
    SarApertureGeometry result{};
    curf_error error = CURF_ERROR_INIT;
    const auto status =
        curf_prepare_midpoint_sar_aperture(&native_inputs, &positions_tensor, &result, &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    return result;
  }

  /** @brief Derive only the auxiliary numerical setup, without assessment or formation. */
  inline UniformPgaSetup derive_uniform_pga_setup(const TensorInput& positions,
                                                  const curf_wgs84_surface& surface,
                                                  double frequency,
                                                  std::int64_t rows,
                                                  double radial_spacing_m) {
    check_contract();
    const auto& positions_tensor = positions.tensor();
    UniformPgaSetup result{};
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_derive_uniform_pga_setup(&positions_tensor,
                                                      &surface,
                                                      &result,
                                                      frequency,
                                                      rows,
                                                      radial_spacing_m,
                                                      &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    return result;
  }

  /** @brief Return measured/bounded suitability, including refusals, without executing processing.
   */
  inline SarSetupDiagnostics assess_sar_setup(const SarApertureInputs& inputs,
                                              const curf_wgs84_surface& surface,
                                              const UniformPgaSetup& autofocus,
                                              const SarSetupLimits& limits) {
    check_contract();
    const auto native_inputs = inputs.native();
    SarSetupDiagnostics result{};
    curf_error error = CURF_ERROR_INIT;
    const auto status =
        curf_assess_sar_setup(&native_inputs, &surface, &autofocus, &result, &limits, &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    return result;
  }

  using SarProductRequest = curf_sar_product_request;
  using SarProductSetup = curf_sar_product_setup;

  /** @brief Initialize a product request with the default phase budget. */
  inline SarProductRequest make_sar_product_request(std::int64_t rows,
                                                    std::int64_t columns,
                                                    double row_spacing_m,
                                                    double column_spacing_m) {
    check_contract();
    SarProductRequest request{};
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_sar_product_request_default(&request,
                                                         rows,
                                                         columns,
                                                         row_spacing_m,
                                                         column_spacing_m,
                                                         &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    return request;
  }

  /** @brief Derive product geometry and sampling independently of autofocus. */
  inline SarProductSetup derive_sar_product_setup(
      const SarApertureInputs& inputs,
      const SarProductRequest& request,
      BackprojectionModel model,
      SarSetupDiagnostics* diagnostics = nullptr,
      const TensorOutput& effective_positions = nullptr) {
    check_contract();
    const auto native_inputs = inputs.native();
    SarProductSetup result{};
    SarSetupDiagnostics report{};
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_derive_sar_product_setup(&native_inputs,
                                                      effective_positions.get(),
                                                      &result,
                                                      &report,
                                                      &request,
                                                      static_cast<curf_backprojection_model>(model),
                                                      &error);
    if (diagnostics && (status == CURF_SUCCESS || status == CURF_ERROR_NOT_SUPPORTED))
      *diagnostics = report;
    if (status != CURF_SUCCESS) throw Error(status, error);
    return result;
  }

  /**
   * @brief Compose setup or throw Error before publishing effective positions.
   * @details Pass refusal_diagnostics to retain numerical reasons when an unsupported setup throws.
   * Without it the exception still names exceeded measurements; memory remains caller-owned.
   * If supplied, refusal_diagnostics must be disjoint from inputs and midpoint payload/metadata.
   */
  inline SarImageSetup derive_sar_image_setup(const SarApertureInputs& inputs,
                                              const TensorOutput& positions,
                                              const SarImageRequest& request,
                                              SarSetupDiagnostics* refusal_diagnostics = nullptr) {
    check_contract();
    const auto native_inputs = inputs.native();
    const auto& positions_tensor = positions.tensor();
    SarImageSetup result{};
    SarSetupDiagnostics report{};
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_derive_sar_image_setup(&native_inputs,
                                                    &positions_tensor,
                                                    &result,
                                                    &report,
                                                    &request,
                                                    &error);
    if (refusal_diagnostics && (status == CURF_SUCCESS || status == CURF_ERROR_NOT_SUPPORTED))
      *refusal_diagnostics = report;
    if (status != CURF_SUCCESS) throw Error(status, error);
    return result;
  }
}  // namespace curf::signal
#endif  // CURF_INCLUDE_CURF_SIGNAL_SAR_SETUP_HPP_
