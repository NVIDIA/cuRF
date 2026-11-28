// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <vector>

#include "curf/coordinates/lattice.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using curf_test::Buffer;
  using curf_test::check;
  using curf_test::L;
  using curf_test::require;
  using curf_test::Stream;

  /// @brief Check both lattice expressions against independent extended-precision geometry.
  template <typename G>
  void points(cudaStream_t stream, bool ecef, int rows, int columns) {
    namespace coordinates = curf::coordinates;
    const coordinates::CoordinateFrame frame(ecef ? coordinates::CoordinateFrameType::ecef
                                                  : coordinates::CoordinateFrameType::scene_local,
                                             coordinates::Ellipsoid::wgs84);
    const std::array<double, 3> apex{ecef ? 6378137.0 : 13.0, -37, 5};
    const coordinates::PolarAuxiliaryGrid
        polar(frame, apex, {0, 1, 0}, {1, 0, 0}, 10000, 0.75, 0.000375, rows, columns);
    const coordinates::ImageGrid regular(frame,
                                         apex,
                                         {0.125, 0.5, 0},
                                         {0, -0.25, 2},
                                         rows,
                                         columns);
    Buffer<G> storage(2 * rows * columns * 3 + 2);
    const std::array<std::int64_t, 3> shape{rows, columns, 3};
    const std::array<std::int64_t, 3> strides{2, 2 * rows * 3, 2 * rows};
    auto output = curf::make_tensor_descriptor(storage.data,
                                               shape,
                                               strides,
                                               DLDevice{kDLCUDAManaged, 0},
                                               sizeof(G));
    const auto sizing = coordinates::sample_points_requirements<G>(rows, columns);
    require(sizing.shape == std::vector<std::int64_t>{rows, columns, 3} &&
                sizing.storage_bytes == static_cast<std::uint64_t>(rows * columns * 3 * sizeof(G)),
            "Point allocation query changed shape/precision");
    for (bool curved : {false, true}) {
      for (std::size_t i = 0; i < storage.size; ++i) storage[i] = G{42};
      if (curved)
        coordinates::generate_sample_points<G>(polar, output.dl_tensor(), stream);
      else
        coordinates::generate_sample_points<G>(regular, output.dl_tensor(), stream);
      check(cudaStreamSynchronize(stream));
      std::vector<bool> written(storage.size, false);
      for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < columns; ++col) {
          const L radius = 10000 + static_cast<L>(row - rows / 2) * 0.75L;
          const L theta = static_cast<L>(col - columns / 2) * static_cast<L>(0.000375);
          std::array<L, 3> expected{};
          if (curved) {
            expected = {static_cast<L>(apex[0]) + radius * std::sin(theta),
                        static_cast<L>(apex[1]) + radius * std::cos(theta),
                        apex[2]};
          } else {
            expected = {static_cast<L>(apex[0]) + row * 0.125L,
                        static_cast<L>(apex[1]) + row * 0.5L - col * 0.25L,
                        static_cast<L>(apex[2]) + col * 2.0L};
          }
          const auto host = curved ? polar.position(row, col) : regular.position(row, col);
          for (int axis = 0; axis < 3; ++axis) {
            const auto index = 1 + row * strides[0] + col * strides[1] + axis * strides[2];
            written[index] = true;
            const L magnitude = std::max<L>(1, std::abs(apex[axis]) + 10000);
            const L budget = 4 * std::numeric_limits<G>::epsilon() * magnitude;
            require(std::abs(static_cast<L>(storage[index]) - expected[axis]) <= budget,
                    "GPU point disagreed with independent geometry");
            require(std::abs(static_cast<L>(host[axis]) - expected[axis]) <=
                        8 * std::numeric_limits<double>::epsilon() * magnitude,
                    "Host lattice disagreed with independent geometry");
          }
        }
      }
      for (std::size_t i = 0; i < storage.size; ++i)
        require(written[i] || storage[i] == G{42}, "Point generation wrote layout padding");
    }
  }

  /// @brief Verify a known slant-plane derivation and admission failures without reading files.
  void derivation() {
    namespace coordinates = curf::coordinates;
    const auto frame = curf_test::frame();
    const coordinates::ImageGrid product(frame, {-10, 9995, 0}, {0, 1, 0}, {1, 0, 0}, 11, 21);
    const auto polar = coordinates::derive_pga_auxiliary_grid({-20, 0, 0},
                                                              {20, 0, 0},
                                                              {0, 0, 0},
                                                              {0, 10000, 0},
                                                              product,
                                                              299792458.0 / 0.03,
                                                              0.75,
                                                              7,
                                                              8);
    const auto& record = polar.c_record();
    require(record.range_center_m == 10000 && std::abs(record.bearing_step_rad - 0.000375) < 1e-18,
            "Inherited polar aperture/resolution formula changed");
    require(polar.position(3, 4) == std::array<double, 3>{0, 10000, 0},
            "Polar centre was not the requested product centre");
    auto invalid = record;
    invalid.cross_direction[1] = 0.1;
    require(curf_polar_auxiliary_grid_validate(&invalid, nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Nonorthogonal polar directions accepted");
    invalid = record;
    invalid.range_step_m = 10000;
    require(curf_polar_auxiliary_grid_validate(&invalid, nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Nonpositive polar radii accepted");
    auto preserved = record;
    const double same[3]{0, 0, 0}, reference[3]{0, 10000, 0};
    require(curf_derive_pga_auxiliary_grid(same,
                                           same,
                                           same,
                                           reference,
                                           &product.c_record(),
                                           &preserved,
                                           1e9,
                                           0.75,
                                           7,
                                           8,
                                           nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                preserved.range_center_m == record.range_center_m && preserved.rows == record.rows,
            "Degenerate trajectory changed output");
    curf_tensor_requirements sizing{};
    std::array<std::int64_t, 3> shape{42, 42, 42};
    require(curf_sample_points_requirements(&sizing, shape.data(), 3, 7, 8, 24, nullptr) ==
                    CURF_ERROR_INVALID_ARGUMENT &&
                shape[0] == 42,
            "Unknown point precision was accepted/published");
  }
}  // namespace

int main() {
  try {
    derivation();
    Stream stream;
    for (bool ecef : {false, true})
      for (auto shape : {std::array{7, 8}, std::array{8, 9}, std::array{1, 2}}) {
        points<float>(stream.value, ecef, shape[0], shape[1]);
        points<double>(stream.value, ecef, shape[0], shape[1]);
      }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
