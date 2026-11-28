// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Validated owning C++ Cartesian frame metadata.
 */

#ifndef CURF_INCLUDE_CURF_COORDINATES_FRAME_HPP_
#define CURF_INCLUDE_CURF_COORDINATES_FRAME_HPP_

#include <cstdint>
#include <optional>

#include "curf/abi.hpp"
#include "curf/coordinates/anchor.hpp"
#include "curf/coordinates/frame.h"
#include "curf/coordinates/frame_epoch.hpp"
#include "curf/error.hpp"

namespace curf::coordinates {

  /**
   * @brief C++ selectors for the declared Cartesian family; values match the C boundary.
   *
   * Matching scoped selectors; no frame construction or coordinate conversion is implied.
   */
  enum class CoordinateFrameType : std::uint32_t {
    ecef = CURF_COORDINATE_FRAME_ECEF,
    enu = CURF_COORDINATE_FRAME_ENU,
    ned = CURF_COORDINATE_FRAME_NED,
    scene_local = CURF_COORDINATE_FRAME_SCENE_LOCAL
  };

  /// @brief Reference ellipsoid selector; no coordinate conversion is implied.
  enum class Ellipsoid : std::uint32_t { wgs84 = CURF_ELLIPSOID_WGS84 };

  /**
   * @brief Own validated Cartesian metadata without performing coordinate conversion.
   *
   * Values are self-contained and validated; there is no default-invalid or mutable record surface.
   */
  class CoordinateFrame {
   public:
    CoordinateFrame() = delete;

    /**
     * @brief Validate and copy frame selectors plus optional anchor/epoch values.
     * @throws Error On invalid fields; std::runtime_error on C contract mismatch.
     */
    CoordinateFrame(CoordinateFrameType type,
                    Ellipsoid ellipsoid,
                    const std::optional<GeodeticAnchor>& anchor = std::nullopt,
                    const std::optional<FrameEpoch>& epoch = std::nullopt)
        : frame_(make(type, ellipsoid, anchor, epoch)) {}

    /**
     * @brief Validate/copy a C record, ignoring inactive optional payloads.
     * @throws Error On invalid fields; std::runtime_error on C contract mismatch.
     */
    explicit CoordinateFrame(const curf_coordinate_frame& frame) : frame_(checked(frame)) {}

    CoordinateFrame(const CoordinateFrame&) noexcept = default;
    CoordinateFrame& operator=(const CoordinateFrame&) noexcept = default;
    CoordinateFrame(CoordinateFrame&&) noexcept = default;
    CoordinateFrame& operator=(CoordinateFrame&&) noexcept = default;
    ~CoordinateFrame() = default;

    /// @brief Return the declared Cartesian family.
    CoordinateFrameType type() const noexcept {
      return static_cast<CoordinateFrameType>(frame_.frame_type);
    }

    /// @brief Return the declared reference ellipsoid.
    Ellipsoid ellipsoid() const noexcept { return static_cast<Ellipsoid>(frame_.ellipsoid); }

    /// @brief Copy the optional geodetic anchor when present.
    std::optional<GeodeticAnchor> anchor() const noexcept {
      return frame_.flags & CURF_COORDINATE_FRAME_HAS_ANCHOR
                 ? std::optional<GeodeticAnchor>(frame_.anchor)
                 : std::nullopt;
    }

    /// @brief Copy the optional structural epoch when present.
    std::optional<FrameEpoch> epoch() const noexcept {
      return frame_.flags & CURF_COORDINATE_FRAME_HAS_EPOCH
                 ? std::optional<FrameEpoch>(frame_.epoch)
                 : std::nullopt;
    }

    /// @brief Borrow the validated C record for this value's lifetime.
    const curf_coordinate_frame& c_record() const noexcept { return frame_; }

   private:
    static curf_coordinate_frame checked(const curf_coordinate_frame& source) {
      check_contract();
      curf_error error = CURF_ERROR_INIT;
      const auto status = curf_coordinate_frame_validate(&source, &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
      curf_coordinate_frame result{};
      result.frame_type = source.frame_type;
      result.ellipsoid = source.ellipsoid;
      result.flags = source.flags;
      if (source.flags & CURF_COORDINATE_FRAME_HAS_ANCHOR) result.anchor = source.anchor;
      if (source.flags & CURF_COORDINATE_FRAME_HAS_EPOCH) result.epoch = source.epoch;
      return result;
    }

    static curf_coordinate_frame make(CoordinateFrameType type,
                                      Ellipsoid ellipsoid,
                                      const std::optional<GeodeticAnchor>& anchor,
                                      const std::optional<FrameEpoch>& epoch) {
      check_contract();
      curf_coordinate_frame result{};
      result.frame_type = static_cast<curf_coordinate_frame_type>(type);
      result.ellipsoid = static_cast<curf_ellipsoid>(ellipsoid);
      if (anchor) {
        result.flags |= CURF_COORDINATE_FRAME_HAS_ANCHOR;
        result.anchor = *anchor;
      }
      if (epoch) {
        result.flags |= CURF_COORDINATE_FRAME_HAS_EPOCH;
        result.epoch = *epoch;
      }
      return checked(result);
    }

    curf_coordinate_frame frame_;
  };

}  // namespace curf::coordinates

#endif  // CURF_INCLUDE_CURF_COORDINATES_FRAME_HPP_
