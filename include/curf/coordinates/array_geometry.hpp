// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_COORDINATES_ARRAY_GEOMETRY_HPP_
#define CURF_COORDINATES_ARRAY_GEOMETRY_HPP_

#include <array>

#include "curf/coordinates/array_geometry.h"
#include "curf/coordinates/virtual_array.hpp"

namespace curf::coordinates {
  using Direction = curf_direction;
  enum class AnglePreset : std::uint32_t {
    radar_boresight = CURF_ANGLE_RADAR_BORESIGHT,
    ros_rep103 = CURF_ANGLE_ROS_REP103,
    iso8855_flu = CURF_ANGLE_ISO8855_FLU,
    aerospace_ned = CURF_ANGLE_AEROSPACE_NED,
    physics_spherical = CURF_ANGLE_PHYSICS_SPHERICAL,
    geodetic_enu = CURF_ANGLE_GEODETIC_ENU,
    geodetic_ned = CURF_ANGLE_GEODETIC_NED,
    direction_cosine = CURF_ANGLE_DIRECTION_COSINE,
    custom = CURF_ANGLE_CUSTOM
  };

  enum class ApertureKind : std::uint32_t {
    irregular = CURF_APERTURE_IRREGULAR,
    ula = CURF_APERTURE_ULA,
    ura = CURF_APERTURE_URA
  };

  struct Aperture {
    ApertureKind kind;
    std::uint64_t first_count, second_count;
    Position first_step_m, second_step_m;
    bool canonical_order;
  };

  inline curf_array_view array_view(const ArrayGeometry& array) noexcept {
    return {array.positions.data(), array.positions.size(), array.wavelength_m};
  }

  namespace geometry_detail {
    template <typename Call>
    void call_checked(Call call) {
      check_contract();
      curf_error error = CURF_ERROR_INIT;
      const auto status = call(&error);
      if (status != CURF_SUCCESS) throw Error(status, error);
    }

    template <typename Call>
    ArrayGeometry geometry(double wavelength, Call call) {
      std::uint64_t count = 0;
      call_checked([&](auto* error) { return call(nullptr, 0, &count, error); });
      ArrayGeometry result{std::vector<Position>(count), wavelength};
      call_checked([&](auto* error) {
        return call(result.positions.data(), result.positions.size(), &count, error);
      });
      return result;
    }
  }  // namespace geometry_detail

  class AngleConvention {
   public:
    constexpr AngleConvention() noexcept = default;
    explicit AngleConvention(AnglePreset preset,
                             std::int32_t boresight_axis = 1,
                             std::int32_t azimuth_axis = 2,
                             std::int32_t elevation_axis = 3,
                             bool zenith = false)
        : AngleConvention(curf_angle_convention{static_cast<curf_angle_preset>(preset),
                                                boresight_axis,
                                                azimuth_axis,
                                                elevation_axis,
                                                zenith}) {}

    explicit AngleConvention(curf_angle_convention convention) : record_(convention) {
      geometry_detail::call_checked(
          [&](auto* error) { return curf_angle_convention_validate(record_, error); });
    }

    const curf_angle_convention& c_record() const noexcept { return record_; }

   private:
    curf_angle_convention record_ = CURF_ANGLE_DEFAULTS;
  };

  inline constexpr AngleConvention radar_boresight{};

  inline ArrayGeometry uniform_linear(std::uint64_t channels,
                                      double spacing_m,
                                      Direction axis,
                                      Position origin,
                                      double wavelength_m) {
    return geometry_detail::geometry(wavelength_m,
                                     [&](Position* out, auto capacity, auto* count, auto* error) {
                                       return curf_uniform_linear(channels,
                                                                  spacing_m,
                                                                  axis,
                                                                  origin,
                                                                  wavelength_m,
                                                                  out,
                                                                  capacity,
                                                                  count,
                                                                  error);
                                     });
  }

  inline ArrayGeometry uniform_linear(std::uint64_t channels,
                                      double spacing_m,
                                      Direction axis,
                                      double wavelength_m) {
    return uniform_linear(channels, spacing_m, axis, Position{}, wavelength_m);
  }

  inline ArrayGeometry uniform_rectangular(std::uint64_t ny,
                                           std::uint64_t nz,
                                           double dy_m,
                                           double dz_m,
                                           double wavelength_m,
                                           Position origin = {}) {
    return geometry_detail::geometry(wavelength_m,
                                     [&](Position* out, auto capacity, auto* count, auto* error) {
                                       return curf_uniform_rectangular(ny,
                                                                       nz,
                                                                       dy_m,
                                                                       dz_m,
                                                                       origin,
                                                                       wavelength_m,
                                                                       out,
                                                                       capacity,
                                                                       count,
                                                                       error);
                                     });
  }

  inline ArrayGeometry center_array(const ArrayGeometry& array) {
    return geometry_detail::geometry(
        array.wavelength_m,
        [&](Position* out, auto capacity, auto* count, auto* error) {
          return curf_center_array(array_view(array), out, capacity, count, error);
        });
  }

  struct SubarraySelection {
    std::vector<std::int64_t> indices;
    ArrayGeometry geometry;
  };

  inline SubarraySelection select_uniform_subarray(const ArrayGeometry& array,
                                                   std::span<const std::int64_t> indices,
                                                   std::uint64_t minimum) {
    std::uint64_t count = 0;
    const auto query = [&](std::int64_t* selected, Position* positions, std::uint64_t capacity) {
      geometry_detail::call_checked([&](auto* error) {
        return curf_select_uniform_subarray(array_view(array),
                                            indices.empty() ? nullptr : indices.data(),
                                            indices.size(),
                                            minimum,
                                            selected,
                                            positions,
                                            capacity,
                                            &count,
                                            error);
      });
    };
    query(nullptr, nullptr, 0);
    SubarraySelection result{std::vector<std::int64_t>(count),
                             {std::vector<Position>(count), array.wavelength_m}};
    query(result.indices.data(), result.geometry.positions.data(), count);
    return result;
  }

  inline SubarraySelection select_uniform_subarray(const ArrayGeometry& array,
                                                   std::uint64_t minimum) {
    return select_uniform_subarray(array, {}, minimum);
  }

  inline Aperture classify_aperture(const ArrayGeometry& array) {
    curf_aperture result{};
    geometry_detail::call_checked(
        [&](auto* error) { return curf_classify_aperture(array_view(array), &result, error); });
    return {static_cast<ApertureKind>(result.kind),
            result.first_count,
            result.second_count,
            result.first_step_m,
            result.second_step_m,
            result.canonical_order != 0};
  }

  inline Position validate_array_shift(const ArrayGeometry& array,
                                       std::span<const std::int64_t> reference,
                                       std::span<const std::int64_t> shifted) {
    if (reference.size() != shifted.size())
      throw std::invalid_argument("Correspondence sizes differ");
    Position result{};
    geometry_detail::call_checked([&](auto* error) {
      return curf_validate_array_shift(array_view(array),
                                       reference.data(),
                                       shifted.data(),
                                       reference.size(),
                                       &result,
                                       error);
    });
    return result;
  }

  inline Direction angles_to_direction(double first,
                                       double second,
                                       AngleConvention convention = radar_boresight) {
    Direction result{};
    geometry_detail::call_checked([&](auto* error) {
      return curf_angles_to_direction(first, second, convention.c_record(), &result, error);
    });
    return result;
  }

  inline std::array<double, 2> direction_to_angles(Direction direction,
                                                   AngleConvention convention = radar_boresight) {
    std::array<double, 2> result{};
    geometry_detail::call_checked([&](auto* error) {
      return curf_direction_to_angles(direction,
                                      convention.c_record(),
                                      &result[0],
                                      &result[1],
                                      error);
    });
    return result;
  }

  struct ScanDirections {
    std::vector<Direction> directions;
    std::vector<std::uint8_t> validity;
  };

  inline ScanDirections scan_directions(std::span<const double> azimuth,
                                        std::span<const double> elevation,
                                        AngleConvention convention = radar_boresight) {
    std::uint64_t count = 0;
    const auto query = [&](Direction* directions, std::uint8_t* validity, std::uint64_t capacity) {
      geometry_detail::call_checked([&](auto* error) {
        return curf_scan_directions(azimuth.data(),
                                    azimuth.size(),
                                    elevation.data(),
                                    elevation.size(),
                                    convention.c_record(),
                                    directions,
                                    validity,
                                    capacity,
                                    &count,
                                    error);
      });
    };
    query(nullptr, nullptr, 0);
    ScanDirections result{std::vector<Direction>(count), std::vector<std::uint8_t>(count)};
    query(result.directions.data(), result.validity.data(), count);
    return result;
  }
}  // namespace curf::coordinates
#endif
