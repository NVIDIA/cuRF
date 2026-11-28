// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Implements the phase-reference and polarization conventions.
 *
 * Oscillator phase is reduced to fractional cycles with exact integer epoch
 * arithmetic so GPS-scale times keep sub-cycle precision. The polarization
 * helpers build BSA bases and rotate and project Jones vectors and scattering
 * matrices in single precision.
 */
#include <cmath>
#include <curf/core/status.hpp>
#include <curf/simulation/conventions.hpp>

namespace curf {
  namespace {
    bool finite(Vec3 vector) noexcept {
      return std::isfinite(vector.x) && std::isfinite(vector.y) && std::isfinite(vector.z);
    }

    bool unit(Vec3 vector, Vec3& out) noexcept {
      const double length = std::hypot(vector.x, vector.y, vector.z);
      if (!std::isfinite(length) || length == 0.0) return false;

      out = {vector.x / length, vector.y / length, vector.z / length};
      return finite(out);
    }

    // Number of coefficients of a compact scattering form; 0 for `projected`.
    int compact_coefficient_count(AmpForm form) noexcept {
      return form == AmpForm::scalar_identity ? 1
             : form == AmpForm::diagonal      ? 2
             : form == AmpForm::symmetric     ? 3
             : form == AmpForm::full          ? 4
                                              : 0;
    }
  }  // namespace

  Status make_bsa_basis(Vec3 look, Vec3 vertical_hint, BsaBasis& out) noexcept {
    if (!finite(look) || !finite(vertical_hint))
      return failure(StatusCode::invalid_argument, "nonfinite BSA direction");

    Vec3 look_unit{}, vertical{};
    if (!unit(look, look_unit) || !unit(vertical_hint, vertical))
      return failure(StatusCode::invalid_argument, "zero BSA direction");

    Vec3 horizontal{};
    if (!unit(cross(vertical, look_unit), horizontal))
      return failure(StatusCode::invalid_argument, "collinear BSA vertical hint");

    out = {horizontal, cross(look_unit, horizontal), look_unit};
    return success();
  }

  JonesVector circular_jones(CircularSense sense) noexcept {
    constexpr float inverse_sqrt_two = 0.7071067811865475244f;
    return {{inverse_sqrt_two, 0.0f},
            {0.0f, sense == CircularSense::right ? inverse_sqrt_two : -inverse_sqrt_two}};
  }

  JonesVector rotate_jones(JonesVector vector, double roll_rad) noexcept {
    const auto cos_roll = static_cast<float>(std::cos(roll_rad));
    const auto sin_roll = static_cast<float>(std::sin(roll_rad));
    return {cos_roll * vector.h - sin_roll * vector.v, sin_roll * vector.h + cos_roll * vector.v};
  }

  // S' = R S R^T with R = [[cos, -sin], [sin, cos]]; the rs_* values are R S.
  ScatteringMatrix rotate_scattering(ScatteringMatrix matrix, double roll_rad) noexcept {
    const auto cos_roll = static_cast<float>(std::cos(roll_rad));
    const auto sin_roll = static_cast<float>(std::sin(roll_rad));
    const c64 rs_hh = cos_roll * matrix.hh - sin_roll * matrix.vh;
    const c64 rs_hv = cos_roll * matrix.hv - sin_roll * matrix.vv;
    const c64 rs_vh = sin_roll * matrix.hh + cos_roll * matrix.vh;
    const c64 rs_vv = sin_roll * matrix.hv + cos_roll * matrix.vv;
    return {cos_roll * rs_hh - sin_roll * rs_hv,
            sin_roll * rs_hh + cos_roll * rs_hv,
            cos_roll * rs_vh - sin_roll * rs_vv,
            sin_roll * rs_vh + cos_roll * rs_vv};
  }

  c64 project(ScatteringMatrix matrix, JonesVector tx, JonesVector rx) noexcept {
    return rx.h * (matrix.hh * tx.h + matrix.hv * tx.v) +
           rx.v * (matrix.vh * tx.h + matrix.vv * tx.v);
  }

  Status expand_matrix(AmpForm form,
                       const c64* coefficients,
                       std::int32_t count,
                       ScatteringMatrix& out) noexcept {
    const int required = compact_coefficient_count(form);
    if (required == 0 || coefficients == nullptr || count != required)
      return failure(StatusCode::invalid_argument, "invalid compact scattering matrix");

    ScatteringMatrix result{};
    result.hh = coefficients[0];
    if (form == AmpForm::scalar_identity) result.vv = coefficients[0];
    if (form == AmpForm::diagonal) result.vv = coefficients[1];
    if (form == AmpForm::symmetric) {
      result.hv = result.vh = coefficients[1];
      result.vv = coefficients[2];
    }
    if (form == AmpForm::full) {
      result.hv = coefficients[1];
      result.vh = coefficients[2];
      result.vv = coefficients[3];
    }
    out = result;
    return success();
  }

  Status project_component(AmpForm form,
                           std::int32_t component,
                           c64 coefficient,
                           JonesVector tx,
                           JonesVector rx,
                           c64& out) noexcept {
    const int count = compact_coefficient_count(form);
    if (component < 0 || component >= count)
      return failure(StatusCode::invalid_argument, "invalid matrix spectral component");

    c64 coefficients[4]{};
    coefficients[component] = coefficient;
    ScatteringMatrix matrix{};
    const Status status = expand_matrix(form, coefficients, count, matrix);
    if (!is_ok(status)) return status;

    out = project(matrix, tx, rx);
    return success();
  }
}  // namespace curf
