// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Immutable checked ECEF/ENU values without CUDA or tensor dependencies.
 */
#ifndef CURF_INCLUDE_CURF_COORDINATES_TRANSFORM_HPP_
#define CURF_INCLUDE_CURF_COORDINATES_TRANSFORM_HPP_
#include <array>
#include <cstdint>
#include <optional>

#include "curf/abi.hpp"
#include "curf/coordinates/frame.hpp"
#include "curf/coordinates/transform.h"
#include "curf/error.hpp"

namespace curf::coordinates {
  /** @brief Direction within one anchored Earth-fixed coordinate relationship. */
  enum class TransformDirection : std::uint32_t {
    ecef_to_enu = CURF_TRANSFORM_ECEF_TO_ENU,
    enu_to_ecef = CURF_TRANSFORM_ENU_TO_ECEF
  };

  /** @brief Immutable cached origin/rotation; no resource lifetime or CUDA dependency. */
  class EcefEnuTransform {
   public:
    /** @brief Construct from a WGS84 geodetic anchor; preserve optional epoch without conversion.
     */
    explicit EcefEnuTransform(const GeodeticAnchor& anchor,
                              const std::optional<FrameEpoch>& epoch = std::nullopt) {
      check_contract();
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(
          curf_ecef_enu_from_anchor(&value_, &anchor, epoch ? &*epoch : nullptr, &error),
          error);
    }

    /** @brief Construct at a double ECEF origin; axial origins use longitude zero. */
    explicit EcefEnuTransform(const std::array<double, 3>& origin,
                              const std::optional<FrameEpoch>& epoch = std::nullopt) {
      check_contract();
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(
          curf_ecef_enu_from_ecef(&value_, origin.data(), epoch ? &*epoch : nullptr, &error),
          error);
    }

    /** @brief Validate before copying a caller C record, including its active frame metadata. */
    explicit EcefEnuTransform(const curf_ecef_enu_transform& value) {
      check_contract();
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_ecef_enu_transform_validate(&value, &error), error);
      value_.frame = CoordinateFrame(value.frame).c_record();
      for (int i = 0; i < 3; ++i) value_.origin_m[i] = value.origin_m[i];
      for (int i = 0; i < 9; ++i) value_.rotation[i] = value.rotation[i];
    }

    /** @brief Transform a host position, including origin translation. */
    std::array<double, 3> position(const std::array<double, 3>& input,
                                   TransformDirection direction) const {
      check_contract();
      std::array<double, 3> output{};
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(
          curf_transform_position(&value_,
                                  input.data(),
                                  output.data(),
                                  static_cast<curf_transform_direction>(direction),
                                  &error),
          error);
      return output;
    }

    /** @brief Rotate a host vector/displacement without translating its origin. */
    std::array<double, 3> vector(const std::array<double, 3>& input,
                                 TransformDirection direction) const {
      check_contract();
      std::array<double, 3> output{};
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_transform_vector(&value_,
                                                  input.data(),
                                                  output.data(),
                                                  static_cast<curf_transform_direction>(direction),
                                                  &error),
                            error);
      return output;
    }

    /** @brief Return the validated ENU frame with its geographic anchor. */
    CoordinateFrame frame() const { return CoordinateFrame(value_.frame); }

    /** @brief Borrow immutable C metadata; payloads are never owned by this value. */
    const curf_ecef_enu_transform& c_record() const noexcept { return value_; }

   private:
    curf_ecef_enu_transform value_{};
  };

  /** @brief Complete immutable Cartesian geometry, with no CUDA or payload ownership. */
  class CartesianFrame {
   public:
    /** @brief Construct the standard ECEF basis; epoch is a label, not a conversion. */
    static CartesianFrame ecef(const std::optional<FrameEpoch>& epoch = std::nullopt) {
      check_contract();
      curf_cartesian_frame value{};
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_cartesian_frame_from_anchor(&value,
                                                             CURF_COORDINATE_FRAME_ECEF,
                                                             nullptr,
                                                             epoch ? &*epoch : nullptr,
                                                             &error),
                            error);
      return CartesianFrame(value);
    }

    /** @brief Construct anchored ENU or NED; other family selectors fail validation. */
    CartesianFrame(CoordinateFrameType family,
                   const GeodeticAnchor& anchor,
                   const std::optional<FrameEpoch>& epoch = std::nullopt) {
      check_contract();
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(
          curf_cartesian_frame_from_anchor(&value_,
                                           static_cast<curf_coordinate_frame_type>(family),
                                           &anchor,
                                           epoch ? &*epoch : nullptr,
                                           &error),
          error);
    }

    /** @brief Construct ENU/NED at an ECEF origin in the qualified near-surface domain. */
    CartesianFrame(CoordinateFrameType family,
                   const std::array<double, 3>& origin,
                   const std::optional<FrameEpoch>& epoch = std::nullopt) {
      check_contract();
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(
          curf_cartesian_frame_from_ecef(&value_,
                                         static_cast<curf_coordinate_frame_type>(family),
                                         origin.data(),
                                         epoch ? &*epoch : nullptr,
                                         &error),
          error);
    }

    /** @brief Construct explicit scene axes: rows are local unit axes expressed in ECEF. */
    CartesianFrame(const std::array<double, 3>& origin,
                   const std::array<double, 9>& axes,
                   const std::optional<FrameEpoch>& epoch = std::nullopt) {
      check_contract();
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_cartesian_frame_from_axes(&value_,
                                                           origin.data(),
                                                           axes.data(),
                                                           epoch ? &*epoch : nullptr,
                                                           &error),
                            error);
    }

    /** @brief Check compatibility before touching a supplied C record; copy active metadata. */
    explicit CartesianFrame(const curf_cartesian_frame& value) {
      check_contract();
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_cartesian_frame_validate(&value, &error), error);
      value_.frame = CoordinateFrame(value.frame).c_record();
      for (int i = 0; i < 3; ++i) value_.origin_m[i] = value.origin_m[i];
      for (int i = 0; i < 9; ++i) value_.rotation[i] = value.rotation[i];
    }

    /** @brief Return descriptive family metadata, distinct from this complete definition. */
    CoordinateFrame frame() const { return CoordinateFrame(value_.frame); }

    /** @brief Borrow the immutable self-contained C definition. */
    const curf_cartesian_frame& c_record() const noexcept { return value_; }

   private:
    curf_cartesian_frame value_{};
  };

  /** @brief Immutable conditioned source-to-destination relationship; no retained resources. */
  class CartesianTransform {
   public:
    /** @brief Construct between complete frames; callers ensure compatible datum and instant. */
    CartesianTransform(const CartesianFrame& source, const CartesianFrame& destination) {
      check_contract();
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_cartesian_transform_create(&value_,
                                                            &source.c_record(),
                                                            &destination.c_record(),
                                                            &error),
                            error);
    }

    /** @brief Validate compatibility before reading a C record, then copy only active metadata. */
    explicit CartesianTransform(const curf_cartesian_transform& value) {
      check_contract();
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_cartesian_transform_validate(&value, &error), error);
      value_.source = CartesianFrame(value.source).c_record();
      value_.destination = CartesianFrame(value.destination).c_record();
      for (int i = 0; i < 9; ++i) value_.rotation[i] = value.rotation[i];
      for (int i = 0; i < 3; ++i) {
        value_.input_origin_m[i] = value.input_origin_m[i];
        value_.output_origin_m[i] = value.output_origin_m[i];
      }
    }

    /** @brief Apply translation and rotation to a double host position, in metres. */
    std::array<double, 3> position(const std::array<double, 3>& input) const {
      check_contract();
      std::array<double, 3> output{};
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(
          curf_cartesian_transform_position(&value_, input.data(), output.data(), &error),
          error);
      return output;
    }

    /** @brief Rotate a double host vector without translation, preserving its units. */
    std::array<double, 3> vector(const std::array<double, 3>& input) const {
      check_contract();
      std::array<double, 3> output{};
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(
          curf_cartesian_transform_vector(&value_, input.data(), output.data(), &error),
          error);
      return output;
    }

    /** @brief Return a separately validated inverse relationship. */
    CartesianTransform inverse() const {
      check_contract();
      curf_cartesian_transform output{};
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_cartesian_transform_inverse(&output, &value_, &error), error);
      return CartesianTransform(output);
    }

    /** @brief Compose this operation then next; intermediate numerical frames must match. */
    CartesianTransform then(const CartesianTransform& next) const {
      check_contract();
      curf_cartesian_transform output{};
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(
          curf_cartesian_transform_compose(&output, &value_, &next.value_, &error),
          error);
      return CartesianTransform(output);
    }

    /** @brief Return the complete source definition. */
    CartesianFrame source() const {
      check_contract();
      return CartesianFrame(value_.source);
    }

    /** @brief Return the complete destination definition. */
    CartesianFrame destination() const {
      check_contract();
      return CartesianFrame(value_.destination);
    }

    /** @brief Borrow immutable controls; caller-owned tensors are never retained here. */
    const curf_cartesian_transform& c_record() const noexcept { return value_; }

   private:
    curf_cartesian_transform value_{};
  };
}  // namespace curf::coordinates
#endif  // CURF_INCLUDE_CURF_COORDINATES_TRANSFORM_HPP_
