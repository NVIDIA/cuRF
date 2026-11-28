// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <numbers>

#include "curf/coordinates/lattice.hpp"
#include "curf/coordinates/surface.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using curf_test::Buffer;
  using curf_test::check;
  using curf_test::require;
  using curf_test::Stream;
  using V = std::array<double, 3>;

  /** @brief Independent parametric ellipsoid centre, evaluated in extended precision. */
  V center(long double latitude, long double longitude) {
    constexpr long double a = 6378137.L, f = 1.L / 298.257223563L;
    const auto sine = std::sin(latitude), n = a / std::sqrt(1 - f * (2 - f) * sine * sine);
    return {static_cast<double>(n * std::cos(latitude) * std::cos(longitude)),
            static_cast<double>(n * std::cos(latitude) * std::sin(longitude)),
            static_cast<double>(n * (1 - f * (2 - f)) * sine)};
  }

  /** @brief Solve the h=0 ellipsoid intersection independently as a long-double quadratic. */
  void compare(const curf_wgs84_surface& s, const double* output) {
    constexpr long double a = 6378137.L, b = a * (1 - 1.L / 298.257223563L);
    const V up{
        s.column_direction[1] * s.row_direction[2] - s.column_direction[2] * s.row_direction[1],
        s.column_direction[2] * s.row_direction[0] - s.column_direction[0] * s.row_direction[2],
        s.column_direction[0] * s.row_direction[1] - s.column_direction[1] * s.row_direction[0]};
    for (int row = 0; row < s.rows; ++row)
      for (int col = 0; col < s.columns; ++col) {
        long double q[3], aa = 0, bb = 0, cc = -1;
        for (int j = 0; j < 3; ++j) {
          q[j] = s.center_m[j] +
                 (row - (s.rows - 1) * 0.5L) * s.row_spacing_m * s.row_direction[j] +
                 (col - (s.columns - 1) * 0.5L) * s.column_spacing_m * s.column_direction[j];
          const long double axis = j == 2 ? b : a;
          aa += up[j] * up[j] / (axis * axis);
          bb += 2 * q[j] * up[j] / (axis * axis);
          cc += q[j] * q[j] / (axis * axis);
        }
        const auto t = -2 * cc / (bb + std::sqrt(bb * bb - 4 * aa * cc));
        for (int j = 0; j < 3; ++j)
          require(std::abs(output[(row * s.columns + col) * 3 + j] - (q[j] + t * up[j])) < 3e-8L,
                  "Surface differs from independent quadratic intersection");
      }
  }

  /** @brief Exercise latitude, dateline, polar, odd/even and full local-chart support. */
  void surfaces(cudaStream_t stream) {
    for (double latitude : {-90., -45., 0., 45., 90.})
      for (double longitude : {0., 179.99, -179.99}) {
        const auto lat = latitude * std::numbers::pi / 180,
                   lon = longitude * std::numbers::pi / 180;
        for (int rows : {4, 5}) {
          auto surface = curf::coordinates::derive_wgs84_surface(center(lat, lon),
                                                                 {-std::sin(lon), std::cos(lon), 0},
                                                                 rows,
                                                                 7,
                                                                 20000,
                                                                 20000,
                                                                 0);
          Buffer<double> points(rows * 7 * 3);
          Buffer<std::uint32_t> status(1);
          auto output = curf::make_tensor_descriptor(points.data,
                                                     std::array<std::int64_t, 3>{rows, 7, 3},
                                                     DLDevice{kDLCUDAManaged, 0});
          auto flag = curf::make_tensor_descriptor(status.data,
                                                   std::array<std::int64_t, 1>{1},
                                                   DLDevice{kDLCUDAManaged, 0});
          curf::coordinates::generate_sample_points(surface,
                                                    output.dl_tensor(),
                                                    flag.dl_tensor(),
                                                    stream);
          check(cudaStreamSynchronize(stream));
          require(status[0] == 0, "Surface generator failed numerical validation");
          compare(surface, points.data);
        }
      }
  }

  /** @brief Check a nonzero-height circle, cloned capture and per-replay status initialization. */
  void height_and_capture(cudaStream_t stream) {
    auto surface =
        curf::coordinates::derive_wgs84_surface({6378137, 0, 0}, {0, 1, 0}, 1, 5, 1, 1000, 1234);
    Buffer<double> points(15);
    Buffer<std::uint32_t> status(1);
    auto output = curf::make_tensor_descriptor(points.data,
                                               std::array<std::int64_t, 3>{1, 5, 3},
                                               DLDevice{kDLCUDAManaged, 0});
    auto flag = curf::make_tensor_descriptor(status.data,
                                             std::array<std::int64_t, 1>{1},
                                             DLDevice{kDLCUDAManaged, 0});
    cudaGraph_t graph{}, clone{};
    cudaGraphExec_t executable{};
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    curf::coordinates::generate_sample_points(surface,
                                              output.dl_tensor(),
                                              flag.dl_tensor(),
                                              stream);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphClone(&clone, graph));
    check(cudaGraphInstantiate(&executable, clone, 0));
    for (int replay = 0; replay < 3; ++replay) {
      status[0] = 99;
      points[0] = -1;
      check(cudaGraphLaunch(executable, stream));
      check(cudaStreamSynchronize(stream));
      require(status[0] == 0, "Replay failed to overwrite status");
      for (int col = 0; col < 5; ++col) {
        const long double y = (col - 2) * 1000.L, radius = 6378137.L + 1234;
        require(std::abs(points[col * 3] - std::sqrt(radius * radius - y * y)) < 3e-8,
                "Constant-height equatorial circle is wrong");
      }
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(clone));
    check(cudaGraphDestroy(graph));
  }
}  // namespace

int main() {
  try {
    curf_error error = CURF_ERROR_INIT;
    auto s = curf::coordinates::derive_wgs84_surface({6378137, 0, 0}, {0, 1, 0}, 3, 3, 1, 1);
    const auto original = s;
    require(curf_derive_wgs84_surface(nullptr, nullptr, &s, 3, 3, 1, 1, nullptr, &error) ==
                    CURF_ERROR_INVALID_ARGUMENT &&
                std::memcmp(&s, &original, sizeof(s)) == 0,
            "Failed derivation modified output");
    s.row_spacing_m = 200000;
    require(curf_wgs84_surface_validate(&s, &error) == CURF_ERROR_INVALID_ARGUMENT,
            "Unsupported chart admitted");
    Stream stream;
    surfaces(stream.value);
    height_and_capture(stream.value);
    std::cout << "WGS84 surface oracle and capture checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
