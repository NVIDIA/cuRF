// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>

#include "curf/coordinates/placement.hpp"

namespace {
  void require(bool condition, const char* text) {
    if (!condition) throw std::runtime_error(text);
  }

  /// @brief Independently construct known integer placements on sheared and rotated ECEF lattices.
  void lattices() {
    const curf::coordinates::CoordinateFrame frame(curf::coordinates::CoordinateFrameType::ecef,
                                                   curf::coordinates::Ellipsoid::wgs84);
    for (int orientation = 0; orientation < 3; ++orientation) {
      for (int shear = -8; shear <= 8; ++shear) {
        for (int offset = 0; offset < 17; ++offset) {
          std::array<double, 3> origin{6378137, 0, 0}, row{}, column{}, tile_origin{};
          row[orientation] = .5;
          column[orientation] = shear * .125;
          column[(orientation + 1) % 3] = .25;
          for (int i = 0; i < 3; ++i)
            tile_origin[i] = origin[i] + offset * row[i] + (offset + 3) * column[i];
          const curf::coordinates::ImageGrid parent(frame, origin, row, column, 64, 64);
          const curf::coordinates::ImageGrid tile(frame, tile_origin, row, column, 7, 11);
          const auto placed = curf::coordinates::tile_offset(parent, tile, 1e-9);
          require(placed.row == offset && placed.column == offset + 3,
                  "Nonorthogonal placement differs from independently constructed offsets");
          curf_tile_offset c_result{-1, -1};
          require(curf_tile_offset_compute(&parent.c_record(),
                                           &tile.c_record(),
                                           &c_result,
                                           1e-9,
                                           nullptr) == CURF_SUCCESS &&
                      c_result.row == offset && c_result.column == offset + 3,
                  "C and C++ placement disagree");
        }
      }
    }
  }

  /// @brief Reject fractional, out-of-plane, incompatible and out-of-bounds tiles without mutation.
  void refusals() {
    const curf::coordinates::CoordinateFrame frame(
        curf::coordinates::CoordinateFrameType::scene_local,
        curf::coordinates::Ellipsoid::wgs84);
    const curf::coordinates::ImageGrid parent(frame, {0, 0, 0}, {1, 0, 0}, {.5, 1, 0}, 32, 32);
    auto tile = parent.c_record();
    tile.rows = 8;
    tile.columns = 8;
    const auto refuse = [&](const curf_image_grid& candidate, double tolerance) {
      curf_tile_offset sentinel{123, 456};
      require(
          curf_tile_offset_compute(&parent.c_record(), &candidate, &sentinel, tolerance, nullptr) ==
              CURF_ERROR_INVALID_ARGUMENT,
          "Invalid placement was admitted");
      require(sentinel.row == 123 && sentinel.column == 456, "Failed placement changed output");
    };
    tile.origin_m[0] = 5 + .1;
    tile.origin_m[1] = 4 - .1;
    const auto near =
        curf::coordinates::tile_offset(parent, curf::coordinates::ImageGrid(tile), .2);
    require(near.row == 3 && near.column == 4, "Sub-tolerance placement perturbation was rejected");
    tile.origin_m[1] = 0;
    tile.origin_m[0] = .5;
    refuse(tile, .25);
    tile.origin_m[0] = -1;
    refuse(tile, .25);
    tile.origin_m[0] = 30;
    refuse(tile, .25);
    tile.origin_m[0] = 0;
    tile.origin_m[2] = .5;
    refuse(tile, .25);
    tile.origin_m[2] = 0;
    tile.row_step_m[0] = 1.05;
    refuse(tile, .25);  // Accumulated seven-row drift exceeds tolerance.
    tile.row_step_m[0] = 1;
    tile.frame.frame_type = CURF_COORDINATE_FRAME_ECEF;
    refuse(tile, .25);
    tile.frame = parent.c_record().frame;
    refuse(tile, .5);
    refuse(tile, -1);
    require(curf::coordinates::tile_offset(parent, curf::coordinates::ImageGrid(tile), 0).row == 0,
            "Exact zero-tolerance placement failed");
  }
}  // namespace

int main() {
  try {
    lattices();
    refusals();
    std::puts("867 independent sheared/rotated placements and refusal checks passed");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
