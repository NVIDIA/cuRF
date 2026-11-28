// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/coordinates/transform.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>

extern "C" int curf_test_transform_c(void);

namespace {
  using V = std::array<double, 3>;
  using curf::coordinates::EcefEnuTransform;
  using curf::coordinates::TransformDirection;

  void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
  }

  /** @brief Independent extended-precision ellipsoid and ENU basis, not production helpers. */
  void oracle(double lat_deg, double lon_deg, double height) {
    constexpr long double pi = std::numbers::pi_v<long double>;
    const long double lat = lat_deg * pi / 180, lon = lon_deg * pi / 180;
    constexpr long double a = 6378137, f = 1.L / 298.257223563L, e2 = f * (2 - f);
    const auto sl = std::sin(lat), cl = std::cos(lat), so = std::sin(lon), co = std::cos(lon);
    const auto n = a / std::sqrt(1 - e2 * sl * sl);
    const std::array<long double, 3> origin{(n + height) * cl * co,
                                            (n + height) * cl * so,
                                            (n * (1 - e2) + height) * sl};
    const std::array<long double, 9> r{-so, co, 0, -sl * co, -sl * so, cl, cl * co, cl * so, sl};
    const EcefEnuTransform t(curf::coordinates::GeodeticAnchor{lat_deg, lon_deg, height});
    for (int j = 0; j < 3; ++j)
      require(std::abs(origin[j] - t.c_record().origin_m[j]) < 3e-9L, "Independent origin");
    for (V delta : {V{0.001, -0.002, 0.003}, V{300000, -800000, 1200000}}) {
      V point{};
      for (int j = 0; j < 3; ++j) point[j] = t.c_record().origin_m[j] + delta[j];
      const auto local = t.position(point, TransformDirection::ecef_to_enu);
      const auto back = t.position(local, TransformDirection::enu_to_ecef);
      const auto vector = t.vector(delta, TransformDirection::ecef_to_enu);
      const auto restored_vector = t.vector(vector, TransformDirection::enu_to_ecef);
      for (int i = 0; i < 3; ++i) {
        long double expected = 0;
        for (int j = 0; j < 3; ++j)
          expected +=
              r[i * 3 + j] * (static_cast<long double>(point[j]) - t.c_record().origin_m[j]);
        require(std::abs(expected - local[i]) < 2e-8L, "Independent position rotation");
        require(std::abs(back[i] - point[i]) < 4e-9, "Position round trip");
        require(std::abs(restored_vector[i] - delta[i]) < 2e-9, "Vector round trip");
      }
    }
    V center{};
    std::copy_n(t.c_record().origin_m, 3, center.begin());
    const EcefEnuTransform inverse(center);
    require(inverse.c_record().frame.frame_type == CURF_COORDINATE_FRAME_ENU,
            "ECEF origin yields ENU frame");
  }

  /** @brief Independently evaluate two frame definitions with extended-precision ECEF
   * intermediates.
   */
  void cartesian_checks() {
    namespace c = curf::coordinates;
    const std::array<double, 9> axes{.36, .48, -.8, -.8, .6, 0, .48, .64, .6};
    for (const c::GeodeticAnchor anchor : {c::GeodeticAnchor{0, 0, 0},
                                           c::GeodeticAnchor{90, 121, 10},
                                           c::GeodeticAnchor{-90, -180, -100},
                                           c::GeodeticAnchor{37, 180, 1000}}) {
      const c::EcefEnuTransform enu(anchor);
      V shifted{};
      for (int i = 0; i < 3; ++i) shifted[i] = enu.c_record().origin_m[i] + (i + 1) * .001;
      const std::array<c::CartesianFrame, 4> frames{
          c::CartesianFrame::ecef(),
          c::CartesianFrame(c::CoordinateFrameType::enu, anchor),
          c::CartesianFrame(c::CoordinateFrameType::ned, V{shifted}),
          c::CartesianFrame(shifted, axes)};
      for (const auto& source : frames)
        for (const auto& destination : frames) {
          const c::CartesianTransform t(source, destination);
          const auto composed = t.then(t.inverse());
          const auto chained = t.then(c::CartesianTransform(destination, frames[3]));
          const c::CartesianTransform direct(source, frames[3]);
          const V probe{123.25, -456.5, 789.75};
          const auto chained_point = chained.position(probe), direct_point = direct.position(probe);
          for (int j = 0; j < 3; ++j)
            require(chained_point[j] == direct_point[j], "Ordered non-inverse composition");
          for (V input : {V{.001, -.002, .003},
                          V{1000000, -2000000, 3000000},
                          V{6378137.001, -1234567.002, 2345678.003}})
            for (bool vector : {false, true}) {
              const auto actual = vector ? t.vector(input) : t.position(input);
              const auto restored =
                  vector ? t.inverse().vector(actual) : t.inverse().position(actual);
              const auto& a = source.c_record();
              const auto& b = destination.c_record();
              std::array<long double, 3> earth{};
              for (int i = 0; i < 3; ++i) {
                earth[i] = vector ? 0 : static_cast<long double>(a.origin_m[i]) - b.origin_m[i];
                for (int j = 0; j < 3; ++j)
                  earth[i] += static_cast<long double>(a.rotation[3 * j + i]) * input[j];
              }
              for (int i = 0; i < 3; ++i) {
                long double expected = 0;
                for (int j = 0; j < 3; ++j)
                  expected += static_cast<long double>(b.rotation[3 * i + j]) * earth[j];
                // Budget covers rotation composition and subtraction at Earth-scale coordinates.
                const long double budget = 5e-9L + 32 * std::numeric_limits<double>::epsilon() *
                                                       (std::abs(expected) + std::abs(input[0]) +
                                                        std::abs(input[1]) + std::abs(input[2]));
                require(std::abs(actual[i] - expected) <= budget, "Cartesian independent truth");
                require(std::abs(restored[i] - input[i]) <= 4 * budget, "Cartesian inverse");
                require(std::abs(composed.position(input)[i] - input[i]) <= 4 * budget,
                        "Cartesian composition");
              }
            }
        }
      const c::CartesianTransform ned(frames[1],
                                      c::CartesianFrame(c::CoordinateFrameType::ned, anchor));
      const auto ned_point = ned.position({1, 2, 3});
      const V expected_ned{2, 1, -3};
      for (int j = 0; j < 3; ++j)
        require(std::abs(ned_point[j] - expected_ned[j]) < 1e-12, "NED axis convention");
    }
    const auto earth = c::CartesianFrame::ecef();
    const c::CartesianFrame local(V{6378137, 0, 0}, axes);
    const c::CartesianTransform t(earth, local);
    curf_cartesian_transform output = t.c_record();
    const auto saved = output;
    require(curf_cartesian_transform_compose(&output, &t.c_record(), &t.c_record(), nullptr) ==
                    CURF_ERROR_INVALID_ARGUMENT &&
                std::memcmp(&output, &saved, sizeof output) == 0,
            "Composition mismatch preserves output");
    auto edited = saved;
    edited.rotation[0] += 1;
    require(curf_cartesian_transform_validate(&edited, nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Reject edited Cartesian controls");
    V inplace{6378137.001, 2, 3};
    const auto expected = t.position(inplace);
    require(curf_cartesian_transform_position(&saved, inplace.data(), inplace.data(), nullptr) ==
                    CURF_SUCCESS &&
                inplace == expected,
            "Host in-place Cartesian point");
    V invalid{std::numeric_limits<double>::infinity(), 2, 3}, result{7, 8, 9};
    require(curf_cartesian_transform_position(&saved, invalid.data(), result.data(), nullptr) ==
                    CURF_ERROR_INVALID_ARGUMENT &&
                result == V{7, 8, 9},
            "Host numerical rollback");
    auto record = local.c_record();
    const auto before = record;
    for (int defect = 0; defect < 5; ++defect) {
      auto bad = axes;
      if (defect == 0) {
        for (int j = 0; j < 3; ++j) bad[j] = -bad[j];
      }
      if (defect == 1) bad[0] *= 2;
      if (defect == 2) bad[1] += .1;
      if (defect == 3) bad.fill(0);
      if (defect == 4) bad[0] = std::numeric_limits<double>::quiet_NaN();
      require(
          curf_cartesian_frame_from_axes(&record, before.origin_m, bad.data(), nullptr, nullptr) ==
                  CURF_ERROR_INVALID_ARGUMENT &&
              std::memcmp(&record, &before, sizeof record) == 0,
          "Invalid axes preserve output");
    }
    const std::array<double, 9> identity_axes{1, 0, 0, 0, 1, 0, 0, 0, 1};
    auto boundary = identity_axes;
    boundary[1] = 5e-13;
    const c::CartesianFrame accepted(V{0, 0, 0}, boundary);
    boundary[1] = 2e-12;
    require(curf_cartesian_frame_from_axes(&record,
                                           before.origin_m,
                                           boundary.data(),
                                           nullptr,
                                           nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Basis tolerance boundary");
    const c::CartesianFrame nearby_a(V{6378137, 0, 0}, identity_axes);
    const c::CartesianFrame nearby_b(V{6378137.001, 0, 0}, identity_axes);
    const c::CartesianTransform nearby(nearby_a, nearby_b);
    const V tiny{1e-10, 2e-10, -3e-10};
    const auto precise = nearby.position(tiny);
    require(std::abs((precise[0] - (6378137.0 - 6378137.001)) - tiny[0]) < 1e-18,
            "Local-to-local retains tiny displacement without Earth-scale intermediate");
    const c::CartesianFrame space(V{1e8, 0, 0}, identity_axes);
    require(space.c_record().origin_m[0] == 1e8, "Explicit scene origins need no inverse geodesy");
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    require(curf_test_transform_c() == 0, "Strict C consumer");
    cartesian_checks();
    if (argc == 2) {
      std::ifstream reference(argv[1]);
      require(reference.good(), "Independent SARkit fixture opens");
      double lat, lon, height;
      int rows = 0;
      while (reference >> lat >> lon >> height) {
        const EcefEnuTransform t(curf::coordinates::GeodeticAnchor{lat, lon, height});
        for (double actual : t.c_record().origin_m) {
          double expected = 0;
          require(static_cast<bool>(reference >> expected) && std::abs(actual - expected) < 3e-9,
                  "SARkit ECEF reference");
        }
        for (double actual : t.c_record().rotation) {
          double expected = 0;
          require(static_cast<bool>(reference >> expected) && std::abs(actual - expected) < 2e-15,
                  "SARkit ENU axes");
        }
        ++rows;
      }
      require(rows == 4, "Complete SARkit fixture");
    }
    for (double lat : {-90., -89.999, -45., 0., 37., 89.999, 90.})
      for (double lon : {-180., -73., 0., 121., 180.})
        for (double height : {-1000., 0., 100000.}) oracle(lat, lon, height);
    const EcefEnuTransform equator(curf::coordinates::GeodeticAnchor{0, 0, 0});
    const auto up = equator.vector({1, 0, 0}, TransformDirection::ecef_to_enu);
    require(up == V{0, 0, 1}, "Equator analytic axes");
    const V precise{6378137.001, 0, 0};
    const V narrowed{static_cast<float>(precise[0]), 0, 0};
    const auto local_precise = equator.position(precise, TransformDirection::ecef_to_enu);
    const auto local_narrowed = equator.position(narrowed, TransformDirection::ecef_to_enu);
    require(std::abs(local_precise[2] - local_narrowed[2]) > .0009,
            "Narrowing ECEF before subtraction loses millimetres");
    const auto pole = EcefEnuTransform(V{0, 0, 6356752.314245179});
    require(pole.c_record().frame.anchor.longitude_deg == 0, "Axial longitude rule");
    curf_ecef_enu_transform output = equator.c_record();
    const auto before = output;
    const curf_geodetic_anchor bad{91, 0, 0};
    require(
        curf_ecef_enu_from_anchor(&output, &bad, nullptr, nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
            std::memcmp(&before, &output, sizeof output) == 0,
        "Failed constructor preserves record");
    output.rotation[0] = 2;
    require(curf_ecef_enu_transform_validate(&output, nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Reject modified coefficients");
    V result{4, 5, 6}, source{std::numeric_limits<double>::infinity(), 0, 0};
    require(curf_transform_position(&before,
                                    source.data(),
                                    result.data(),
                                    CURF_TRANSFORM_ECEF_TO_ENU,
                                    nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                result == V{4, 5, 6},
            "Failed host transform preserves result");
    std::cout << "Independent ECEF/ENU host checks pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
