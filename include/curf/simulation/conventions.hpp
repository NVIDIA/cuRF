// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Declares the shared phase-reference and polarization conventions.
 *
 * Host helpers compute oscillator and mixer phase fractions from run-level
 * clock references, and build, rotate and project BSA polarization bases,
 * Jones vectors and scattering matrices.
 */
#pragma once

#include <curf/contracts/export.hpp>
#include <curf/coordinates/math.hpp>
#include <curf/coordinates/time.hpp>
#include <curf/simulation/interfaces.hpp>

namespace curf {

  /** Backscatter-alignment unit basis: H, V and the look direction. */
  struct BsaBasis {
    Vec3 h, v, look;
  };

  /** Polarization state as complex H and V components. */
  struct JonesVector {
    c64 h, v;
  };

  /** 2x2 polarimetric scattering matrix; the first letter is the receive channel. */
  struct ScatteringMatrix {
    c64 hh, hv, vh, vv;
  };

  /** Circular polarization handedness. */
  enum class CircularSense : std::uint8_t { right, left };

  /**
   * Builds a BSA basis. look points from the scatterer to the sensor on each
   * leg, and H = V x look; vertical_hint selects V by projection. Returns
   * invalid_argument for nonfinite, zero or collinear inputs.
   */
  CURF_CONTRACTS_EXPORT Status make_bsa_basis(Vec3 look,
                                              Vec3 vertical_hint,
                                              BsaBasis& out) noexcept;
  /**
   * Circular pattern vector. Pattern vectors are reciprocal antenna vectors:
   * for exp(+j*omega*t), right = (H + jV)/sqrt(2) and left = (H - jV)/sqrt(2) on the BSA
   * basis (look toward the sensor): the IEEE Std 145 senses of the transmitted wave. On an
   * antenna's pattern basis (outgoing direction) the same states are (H - jV) and (H + jV).
   * Receive projection uses the transpose.
   */
  CURF_CONTRACTS_EXPORT JonesVector circular_jones(CircularSense sense) noexcept;
  /** Rotates a Jones vector by roll_rad about the look direction. */
  CURF_CONTRACTS_EXPORT JonesVector rotate_jones(JonesVector vector, double roll_rad) noexcept;
  /** Rotates a scattering matrix by roll_rad: R S R^T. */
  CURF_CONTRACTS_EXPORT ScatteringMatrix rotate_scattering(ScatteringMatrix matrix,
                                                           double roll_rad) noexcept;
  /** Received voltage rx^T * S * tx. */
  CURF_CONTRACTS_EXPORT c64 project(ScatteringMatrix matrix,
                                    JonesVector tx,
                                    JonesVector rx) noexcept;
  /**
   * Expands AmpForm's 1-4 compact coefficients into a full scattering matrix.
   * Returns invalid_argument for AmpForm::projected, null coefficients or a
   * count that does not match the form.
   */
  CURF_CONTRACTS_EXPORT Status expand_matrix(AmpForm form,
                                             const c64* coefficients,
                                             std::int32_t count,
                                             ScatteringMatrix& out) noexcept;
  /**
   * Projects one compact coefficient (all others zero) through tx and rx.
   * Returns invalid_argument for a component index outside the form.
   */
  CURF_CONTRACTS_EXPORT Status project_component(AmpForm form,
                                                 std::int32_t component,
                                                 c64 coefficient,
                                                 JonesVector tx,
                                                 JonesVector rx,
                                                 c64& out) noexcept;

}  // namespace curf
