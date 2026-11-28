// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <sys/mman.h>
#include <unistd.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

#include "curf/coordinates/frame.hpp"
#include "curf/coordinates/image_grid.hpp"
#include "curf/coordinates/polar.hpp"
#include "curf/coordinates/transform.hpp"
#include "curf/error.hpp"

extern "C" int curf_test_coordinates_c(void);

namespace {
  void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
  }
}  // namespace

int main() {
  try {
    using curf::coordinates::CoordinateFrame;
    using curf::coordinates::CoordinateFrameType;
    using curf::coordinates::Ellipsoid;
    using curf::coordinates::FrameEpoch;
    using curf::coordinates::GeodeticAnchor;
    using curf::coordinates::ImageGrid;
    static_assert(!std::is_default_constructible_v<CoordinateFrame>);
    static_assert(std::is_nothrow_move_constructible_v<CoordinateFrame>);
#ifdef CURF_EXPECT_MISMATCH
    const auto size = sysconf(_SC_PAGESIZE);
    require(size > 0, "Page size");
    void* page = mmap(nullptr,
                      static_cast<std::size_t>(size),
                      PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS,
                      -1,
                      0);
    require(page != MAP_FAILED, "Mapping failed");
    auto* record = std::construct_at(static_cast<curf_coordinate_frame*>(page));
    require(mprotect(page, static_cast<std::size_t>(size), PROT_NONE) == 0, "Protection failed");
    bool refused = false;
    try {
      CoordinateFrame rejected(*record);
    } catch (const std::runtime_error& error) {
      refused = std::string_view(error.what()).starts_with("cuRF C contract mismatch");
    }
    require(refused, "Frame read before mismatch refusal");
    for (int kind = 0; kind < 5; ++kind) {
      refused = false;
      try {
        if (kind == 0) {
          ImageGrid rejected(*static_cast<const curf_image_grid*>(page));
        } else if (kind == 3) {
          curf::coordinates::CartesianFrame rejected(
              *static_cast<const curf_cartesian_frame*>(page));
        } else if (kind == 4) {
          curf::coordinates::CartesianTransform rejected(
              *static_cast<const curf_cartesian_transform*>(page));
        } else if (kind == 2) {
          curf::coordinates::EcefEnuTransform rejected(
              *static_cast<const curf_ecef_enu_transform*>(page));
        } else {
          curf::coordinates::PolarAuxiliaryGrid rejected(
              *static_cast<const curf_polar_auxiliary_grid*>(page));
        }
      } catch (const std::runtime_error& error) {
        refused = std::string_view(error.what()).starts_with("cuRF C contract mismatch");
      }
      require(refused, "Grid record read before mismatch refusal");
    }
    static_cast<void>(munmap(page, static_cast<std::size_t>(size)));
#else
    require(curf_test_coordinates_c() != 0, "C coordinate checks failed");
    for (int kind = 1; kind <= 4; ++kind)
      for (int flags = 0; flags < 4; ++flags) {
        const GeodeticAnchor anchor{37.25, -122.5, -0.0};
        const FrameEpoch epoch{CURF_TIME_SCALE_UTC, 2026, 11, 11, 1, 2, 3, 0.125, 0x1p-40};
        CoordinateFrame frame(static_cast<CoordinateFrameType>(kind),
                              Ellipsoid::wgs84,
                              flags & 1 ? std::optional(anchor) : std::nullopt,
                              flags & 2 ? std::optional(epoch) : std::nullopt);
        auto moved = std::move(frame);
        require(moved.type() == frame.type() &&
                    moved.anchor().has_value() == static_cast<bool>(flags & 1) &&
                    moved.epoch().has_value() == static_cast<bool>(flags & 2),
                "Frame copy/move presence changed");
        if (flags & 1)
          require(std::signbit(moved.anchor()->ellipsoid_height_m), "Signed zero lost");
        if (flags & 2) require(moved.epoch()->elapsed_seconds == 0x1p-40, "Epoch offset lost");
      }
    curf_coordinate_frame raw{};
    raw.frame_type = 4;
    raw.ellipsoid = 1;
    raw.anchor.latitude_deg = std::numeric_limits<double>::quiet_NaN();
    raw.epoch.elapsed_seconds = std::numeric_limits<double>::infinity();
    CoordinateFrame frame(raw);
    require(
        frame.c_record().anchor.latitude_deg == 0 && frame.c_record().epoch.elapsed_seconds == 0,
        "Inactive storage was not cleared in owning value");
    ImageGrid grid(frame, {2, 3, 4}, {0, 2, 0}, {1, 0.25, 0}, 3, 5);
    require(grid.position(2, 4) == std::array<double, 3>{6, 8, 4}, "Nonorthogonal grid location");
    const ImageGrid copied(grid.c_record());
    require(copied.origin_m() == std::array<double, 3>{2, 3, 4} &&
                copied.row_step_m() == std::array<double, 3>{0, 2, 0} &&
                copied.column_step_m() == std::array<double, 3>{1, 0.25, 0},
            "C grid record round trip changed geometry");
    auto inactive = grid.c_record();
    inactive.frame.anchor.latitude_deg = std::numeric_limits<double>::quiet_NaN();
    inactive.frame.epoch.elapsed_seconds = std::numeric_limits<double>::infinity();
    const ImageGrid normalized(inactive);
    require(normalized.c_record().frame.anchor.latitude_deg == 0 &&
                normalized.c_record().frame.epoch.elapsed_seconds == 0,
            "Grid copied inactive frame storage");
    curf::coordinates::PolarAuxiliaryGrid
        polar(frame, {0, -100, 0}, {0, 1, 0}, {1, 0, 0}, 100, 1, .001, 2, 3);
    auto inactive_polar = polar.c_record();
    inactive_polar.frame = inactive.frame;
    const curf::coordinates::PolarAuxiliaryGrid normalized_polar(inactive_polar);
    require(normalized_polar.c_record().frame.anchor.latitude_deg == 0 &&
                normalized_polar.c_record().frame.epoch.elapsed_seconds == 0,
            "Polar grid copied inactive frame storage");
    bool refused = false;
    try {
      ImageGrid invalid(frame, {0, 0, 0}, {0, 0, 0}, {1, 0, 0}, 2, 2);
    } catch (const curf::Error&) {
      refused = true;
    }
    require(refused, "Degenerate grid accepted");
#endif
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
