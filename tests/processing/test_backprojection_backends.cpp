// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string_view>
#include <type_traits>

#include "curf/features.h"
#include "curf/signal/accumulator.h"
#include "curf/signal/sar_processing.hpp"
#include "tests/processing/backprojection_c_driver.h"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using namespace curf_test;  // NOLINT(build/namespaces)
  using Backend = curf::signal::BackprojectionBackend;
  constexpr bool experimental_backend(Backend backend) {
    return backend == Backend::block_taylor_expanded_fused ||
           backend == Backend::block_taylor_expanded_fused_phase_lut_vectorized;
  }

  struct BackendCase {
    std::string_view name;
    Backend backend;
  };

  constexpr std::array backends{
      BackendCase{"direct_fp64", Backend::direct_fp64},
      BackendCase{"direct_mixed", Backend::direct_mixed},
      BackendCase{"direct_fp64_phase_lut", Backend::direct_fp64_phase_lut},
      BackendCase{"direct_mixed_phase_lut", Backend::direct_mixed_phase_lut},
      BackendCase{"direct_fp32", Backend::direct_fp32},
      BackendCase{"direct_fp32_phase_lut", Backend::direct_fp32_phase_lut},
      BackendCase{"direct_compensated_phase_lut", Backend::direct_compensated_phase_lut},
      BackendCase{"block_taylor_fast", Backend::block_taylor_fast},
#if CURF_HAS_EXPERIMENTAL_BACKPROJECTION
      BackendCase{"block_taylor_expanded_fused", Backend::block_taylor_expanded_fused},
      BackendCase{"block_taylor_expanded_fused_phase_lut_vectorized",
                  Backend::block_taylor_expanded_fused_phase_lut_vectorized},
#endif
  };

  /// @brief Compare physical range, interpolated amplitude and carrier phase to long-double truth.
  /// Binary-exact local grid coordinates isolate backend arithmetic from input quantization.
  template <typename T, typename G>
  void numerical_profile(Backend backend,
                         bool strided,
                         bool weighted,
                         std::int64_t pulses,
                         bool ecef = false) {
    constexpr std::int64_t k = 65, rows = 3, columns = 4;
    const std::int64_t bin_stride = strided ? pulses + 1 : 1;
    const std::int64_t pulse_stride = strided ? 1 : k + 2;
    const std::int64_t coordinate_stride = strided ? pulses + 1 : 1;
    const std::int64_t geometry_stride = strided ? 1 : 5;
    const auto extent = [](std::int64_t n, std::int64_t m, std::int64_t s0, std::int64_t s1) {
      return static_cast<std::size_t>((n - 1) * s0 + (m - 1) * s1 + 2);
    };
    Buffer<std::complex<T>> samples(extent(pulses, k, pulse_stride, bin_stride));
    Buffer<G> positions(extent(pulses, 3, geometry_stride, coordinate_stride));
    Buffer<G> references(positions.size);
    Buffer<T> weights(static_cast<std::size_t>(pulses));
    Buffer<std::complex<T>> output(40), c_output(40);
    const bool reference = backend == Backend::direct_fp64 || backend == Backend::direct_mixed;
    const double frequency = reference ? 9.6e9 : 1e6;
    const double base = ecef ? 6378137 : 0;
    for (std::int64_t p = 0; p < pulses; ++p) {
      const G antenna[3]{static_cast<G>(base - 24 + (p % 67) * .5),
                         static_cast<G>(reference ? 10000 : 100),
                         static_cast<G>(reference ? 5000 : 50)};
      const G reference[3]{static_cast<G>(base), G{0}, G{0}};
      for (int axis = 0; axis < 3; ++axis) {
        positions[p * geometry_stride + axis * coordinate_stride] = antenna[axis];
        references[p * geometry_stride + axis * coordinate_stride] = reference[axis];
      }
      weights[p] = static_cast<T>(.75 + (p % 5) * .0625);
      for (std::int64_t bin = 0; bin < k; ++bin) {
        // Independent input field with changing phase/amplitude; never all-zero timing payloads.
        const L amplitude = 1 + .1L * std::cos(.17L * bin + .03L * p);
        const auto value = amplitude * polar(.08L * bin + .013L * p);
        samples[p * pulse_stride + bin * bin_stride] = {static_cast<T>(value.real()),
                                                        static_cast<T>(value.imag())};
      }
    }
    const auto in = matrix(samples, pulses, k, pulse_stride, bin_stride);
    const auto pos = matrix(positions, pulses, 3, geometry_stride, coordinate_stride);
    const auto ref = matrix(references, pulses, 3, geometry_stride, coordinate_stride);
    const auto w = vector_view(weights, pulses);
    const auto out = matrix(output, rows, columns, 11, 2, 1);
    const auto c_out = matrix(c_output, rows, columns, 11, 2, 1);
    const curf::coordinates::CoordinateFrame coordinate_frame(
        ecef ? curf::coordinates::CoordinateFrameType::ecef
             : curf::coordinates::CoordinateFrameType::scene_local,
        curf::coordinates::Ellipsoid::wgs84);
    const curf::coordinates::ImageGrid grid(coordinate_frame,
                                            {base - .5, -.5, .25},
                                            {.125, .25, .125},
                                            {.25, -.125, 0},
                                            rows,
                                            columns);
    Stream stream, c_stream;
    if (weighted) {
      curf::signal::backproject<T, G>(in.dl_tensor(),
                                      pos.dl_tensor(),
                                      ref.dl_tensor(),
                                      w.dl_tensor(),
                                      grid,
                                      out.dl_tensor(),
                                      1,
                                      -32,
                                      frequency,
                                      backend,
                                      stream.value);
    } else {
      curf::signal::backproject<T, G>(in.dl_tensor(),
                                      pos.dl_tensor(),
                                      ref.dl_tensor(),
                                      grid,
                                      out.dl_tensor(),
                                      1,
                                      -32,
                                      frequency,
                                      backend,
                                      stream.value);
    }
    curf_error error = CURF_ERROR_INIT;
    Buffer<G> points_data(rows * columns * 3);
    if (experimental_backend(backend)) {
      for (std::int64_t row = 0; row < rows; ++row) {
        for (std::int64_t col = 0; col < columns; ++col) {
          const auto point = grid.position(row, col);
          for (int axis = 0; axis < 3; ++axis) {
            points_data[3 * (row * columns + col) + axis] = static_cast<G>(point[axis]);
          }
        }
      }
      std::int64_t shape[]{rows, columns, 3};
      const DLTensor points{points_data.data,
                            {kDLCUDAManaged, 0},
                            3,
                            {kDLFloat, sizeof(G) * 8, 1},
                            shape,
                            nullptr,
                            0};
      c_success(curf_backproject_points(&in.dl_tensor(),
                                        &pos.dl_tensor(),
                                        &ref.dl_tensor(),
                                        weighted ? &w.dl_tensor() : nullptr,
                                        &points,
                                        &coordinate_frame.c_record(),
                                        &c_out.dl_tensor(),
                                        1,
                                        -32,
                                        frequency,
                                        static_cast<curf_backprojection_backend>(backend),
                                        c_stream.value,
                                        &error),
                error);
    } else {
      c_success(backprojection_c_driver(&in.dl_tensor(),
                                        &pos.dl_tensor(),
                                        &ref.dl_tensor(),
                                        weighted ? &w.dl_tensor() : nullptr,
                                        &grid.c_record(),
                                        &c_out.dl_tensor(),
                                        1,
                                        -32,
                                        frequency,
                                        static_cast<curf_backprojection_backend>(backend),
                                        c_stream.value,
                                        &error),
                error);
    }
    check(cudaStreamSynchronize(stream.value));
    check(cudaStreamSynchronize(c_stream.value));
    L largest = 0;
    for (std::int64_t row = 0; row < rows; ++row) {
      for (std::int64_t col = 0; col < columns; ++col) {
        std::array<L, 3> point{};
        for (int axis = 0; axis < 3; ++axis) {
          point[axis] =
              static_cast<G>(grid.c_record().origin_m[axis] +
                             static_cast<double>(row) * grid.c_record().row_step_m[axis] +
                             static_cast<double>(col) * grid.c_record().column_step_m[axis]);
          // MatX Mixed stores pixel coordinates as float before its double range calculation.
          if (backend == Backend::direct_mixed) point[axis] = static_cast<float>(point[axis]);
        }
        Z expected{};
        L absolute_sum = 0;
        for (std::int64_t p = 0; p < pulses; ++p) {
          std::array<L, 3> antenna{}, reference{};
          for (int axis = 0; axis < 3; ++axis) {
            antenna[axis] = positions[p * geometry_stride + axis * coordinate_stride];
            reference[axis] = references[p * geometry_stride + axis * coordinate_stride];
          }
          const L delta = distance(antenna, point) - distance(antenna, reference);
          const L u = delta + 32;
          const auto lo = static_cast<std::int64_t>(std::floor(u));
          if (lo < 0 || lo >= k - 1) {
            continue;
          }
          auto a = samples[p * pulse_stride + lo * bin_stride];
          auto b = samples[p * pulse_stride + (lo + 1) * bin_stride];
          if (weighted) {
            // The source weights each stored sample before interpolation, in sample precision.
            a *= weights[p];
            b *= weights[p];
          }
          const Z interpolated = wide(a) + (wide(b) - wide(a)) * (u - lo);
          expected += interpolated * polar(4 * pi * static_cast<L>(frequency) * delta / speed);
          absolute_sum += std::abs(interpolated);
        }
        const auto index = static_cast<std::size_t>(1 + row * 11 + col * 2);
        require(output[index] == c_output[index], "C/C++ backend forwarding disagrees");
        const L normalized = std::abs(wide(output[index]) - expected) / absolute_sum;
        largest = std::max(largest, normalized);
        // Fixed before measurements: normalized by L1 signal to handle coherent cancellation.
        const L budget = !reference                         ? 5e-5L
                         : backend == Backend::direct_mixed ? 2e-5L
                         : std::is_same_v<T, float>         ? 3e-7L
                                                            : 2e-8L;
        require(normalized < budget, "Native backend exceeds independent phase/amplitude budget");
      }
    }
    std::printf(
        "backend=%u sample=%zu geometry=%zu P=%jd strided=%d weighted=%d ecef=%d "
        "L1_error=%.9Lg\n",
        static_cast<unsigned>(backend),
        sizeof(T),
        sizeof(G),
        static_cast<std::intmax_t>(pulses),
        strided,
        weighted,
        ecef,
        largest);
  }

  /// @brief Pin native endpoint semantics, pre-submission refusals, empty apertures and reuse.
  void boundaries(Backend backend) {
    Buffer<std::complex<double>> samples(5), output(1);
    Buffer<double> positions(3), references(3);
    for (int bin = 0; bin < 5; ++bin) {
      samples[bin] = {2, 0};
    }
    positions[0] = 10;
    const auto in = matrix(samples, 1, 5, 5, 1);
    const auto pos = matrix(positions, 1, 3, 3, 1);
    const auto ref = matrix(references, 1, 3, 3, 1);
    const auto out = matrix(output, 1, 1, 1, 1);
    Stream stream;
    auto grid = curf::coordinates::ImageGrid(frame(), {2, 0, 0}, {0, 1, 0}, {1, 0, 0}, 1, 1);
    curf::signal::backproject<double>(in.dl_tensor(),
                                      pos.dl_tensor(),
                                      ref.dl_tensor(),
                                      grid,
                                      out.dl_tensor(),
                                      1,
                                      -2,
                                      speed / 2,
                                      backend,
                                      stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(std::abs(output[0] - std::complex<double>(2, 0)) < 1e-5,
            "Native exact first bin must contribute");
    grid = curf::coordinates::ImageGrid(frame(), {-2, 0, 0}, {0, 1, 0}, {1, 0, 0}, 1, 1);
    curf::signal::backproject<double>(in.dl_tensor(),
                                      pos.dl_tensor(),
                                      ref.dl_tensor(),
                                      grid,
                                      out.dl_tensor(),
                                      1,
                                      -2,
                                      speed / 2,
                                      backend,
                                      stream.value);
    check(cudaStreamSynchronize(stream.value));
    // Approximate range paths can round an exact mathematical edge to the adjacent interval.
    // Their edge values are pinned separately against the unmodified source kernel.
    if (backend == Backend::direct_fp64 || backend == Backend::direct_mixed ||
        backend == Backend::direct_fp64_phase_lut || backend == Backend::direct_mixed_phase_lut ||
        backend == Backend::direct_fp32 || backend == Backend::direct_fp32_phase_lut ||
        backend == Backend::block_taylor_fast) {
      require(output[0] == std::complex<double>{}, "Native exact final bin is excluded");
    }
    const auto even = matrix(samples, 1, 4, 4, 1);
    const curf::coordinates::ImageGrid cropped_grid(frame(),
                                                    {-1.125, 0, 0},
                                                    {0, 1, 0},
                                                    {1, 0, 0},
                                                    1,
                                                    1);
    curf::signal::backproject<double>(even.dl_tensor(),
                                      pos.dl_tensor(),
                                      ref.dl_tensor(),
                                      cropped_grid,
                                      out.dl_tensor(),
                                      1,
                                      .25,
                                      speed / 2,
                                      backend,
                                      stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(std::abs(output[0] - std::polar(2.0, static_cast<double>(pi / 4))) < 1e-5,
            "Cropped even profile lost its absolute carrier phase");
    const auto single = matrix(samples, 1, 1, 1, 1);
    // Every original route admits even and singleton lengths; singleton has no interpolation pair.
    for (const DLTensor* admitted : {&even.dl_tensor(), &single.dl_tensor()}) {
      curf_error error = CURF_ERROR_INIT;
      c_success(backprojection_c_driver(admitted,
                                        &pos.dl_tensor(),
                                        &ref.dl_tensor(),
                                        nullptr,
                                        &grid.c_record(),
                                        &out.dl_tensor(),
                                        1,
                                        -static_cast<double>(admitted->shape[1] / 2),
                                        9.6e9,
                                        static_cast<curf_backprojection_backend>(backend),
                                        stream.value,
                                        &error),
                error);
    }
    check(cudaStreamSynchronize(stream.value));
    require(output[0] == std::complex<double>{}, "Singleton profile must form zero");
    output[0] = {123, -456};
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    curf_error captured_error = CURF_ERROR_INIT;
    const auto capture_status =
        backprojection_c_driver(&in.dl_tensor(),
                                &pos.dl_tensor(),
                                &ref.dl_tensor(),
                                nullptr,
                                &grid.c_record(),
                                &out.dl_tensor(),
                                1,
                                -2,
                                9.6e9,
                                static_cast<curf_backprojection_backend>(backend),
                                stream.value,
                                &captured_error);
    if (experimental_backend(backend)) {
      require(capture_status == CURF_ERROR_NOT_SUPPORTED, "Experimental capture was admitted");

    } else {
      c_success(capture_status, captured_error);
    }
    cudaGraph_t graph{};
    check(cudaStreamEndCapture(stream.value, &graph));
    std::size_t nodes = 0;
    check(cudaGraphGetNodes(graph, nullptr, &nodes));
    require(experimental_backend(backend) ? nodes == 0 : nodes > 0,
            "Formation capture recorded an unexpected number of nodes");
    check(cudaGraphDestroy(graph));
    if (experimental_backend(backend)) {
      curf_backprojection_accumulator* owner = nullptr;
      require(
          curf_backprojection_accumulator_create(&grid.c_record(),
                                                 &owner,
                                                 64,
                                                 64,
                                                 static_cast<curf_backprojection_backend>(backend),
                                                 stream.value,
                                                 nullptr) == CURF_ERROR_NOT_SUPPORTED &&
              !owner,
          "Experimental retained creation was admitted");
    }
    check(cudaStreamSynchronize(stream.value));
    require(output[0] == std::complex<double>(123, -456), "Capture executed formation");
    Buffer<std::complex<double>> empty(0);
    Buffer<double> no_geometry(0);
    const auto e = matrix(empty, 0, 5, 5, 1);
    const auto g = matrix(no_geometry, 0, 3, 3, 1);
    curf::signal::backproject<double>(e.dl_tensor(),
                                      g.dl_tensor(),
                                      g.dl_tensor(),
                                      grid,
                                      out.dl_tensor(),
                                      1,
                                      -2,
                                      9.6e9,
                                      backend,
                                      stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(output[0] == std::complex<double>{}, "Empty aperture must overwrite with zero");
    if (backend == Backend::direct_mixed || backend == Backend::block_taylor_fast) {
      const auto too_many_bins = matrix(empty, 0, (1 << 24) + 1, (1 << 24) + 1, 1);
      curf_error error = CURF_ERROR_INIT;
      require(backprojection_c_driver(&too_many_bins.dl_tensor(),
                                      &g.dl_tensor(),
                                      &g.dl_tensor(),
                                      nullptr,
                                      &grid.c_record(),
                                      &out.dl_tensor(),
                                      1,
                                      -(1 << 23),
                                      9.6e9,
                                      static_cast<curf_backprojection_backend>(backend),
                                      stream.value,
                                      &error) == CURF_ERROR_NOT_SUPPORTED,
              "MatX float-bin capacity must fail before preparation");
    }
  }
  void selector_options() {
    Stream stream;
    curf_error error = CURF_ERROR_INIT;
    const auto reject_midpoint = [&](curf_backprojection_backend backend, const char* message) {
      require(curf_backproject(nullptr,
                               nullptr,
                               nullptr,
                               nullptr,
                               nullptr,
                               nullptr,
                               1,
                               0,
                               1,
                               backend,
                               stream.value,
                               &error) == CURF_ERROR_NOT_SUPPORTED,
              message);
    };
    reject_midpoint(0, "Midpoint accepted the unset backend value");
    reject_midpoint(CURF_BACKPROJECTION_BLOCK_TAYLOR_FAST + 1,
                    "Midpoint accepted the first selector above the compact range");
    reject_midpoint(28, "Midpoint accepted the retired selector 28");
    reject_midpoint(UINT32_MAX, "Midpoint accepted an out-of-range selector");
    reject_midpoint(CURF_BACKPROJECTION_BLOCK_TAYLOR_TWO_LEG_FP64,
                    "Midpoint accepted an explicit Tx/Rx backend");
#if !CURF_HAS_EXPERIMENTAL_BACKPROJECTION
    reject_midpoint(CURF_BACKPROJECTION_BLOCK_TAYLOR_EXPANDED_FUSED,
                    "Midpoint accepted the disabled experimental fused backend");
    reject_midpoint(CURF_BACKPROJECTION_BLOCK_TAYLOR_EXPANDED_FUSED_PHASE_LUT_VECTORIZED,
                    "Midpoint accepted the disabled experimental vectorized backend");
#endif
    for (const auto backend :
         {curf_backprojection_backend{0}, CURF_BACKPROJECTION_BLOCK_TAYLOR_FAST}) {
      const curf_backprojection_config config{CURF_BACKPROJECTION_EXPLICIT_TX_RX, backend, 0};
      require(curf_backproject_configured(nullptr,
                                          nullptr,
                                          nullptr,
                                          nullptr,
                                          nullptr,
                                          nullptr,
                                          nullptr,
                                          1,
                                          0,
                                          1,
                                          &config,
                                          stream.value,
                                          &error) == CURF_ERROR_NOT_SUPPORTED,
              "Explicit Tx/Rx accepted an unset or midpoint-only backend");
    }
    curf_midpoint_options options{CURF_MIDPOINT_TAYLOR_FAST, 0, 0, 0};
    require(curf_backproject_with_midpoint_options(nullptr,
                                                   nullptr,
                                                   nullptr,
                                                   nullptr,
                                                   nullptr,
                                                   nullptr,
                                                   1,
                                                   0,
                                                   1,
                                                   &options,
                                                   stream.value,
                                                   &error) == CURF_ERROR_NOT_SUPPORTED,
            "TaylorFast accepted a disabled LUT");
    options = {CURF_MIDPOINT_DOUBLE, 0, CURF_MIDPOINT_TAYLOR_THIRD_ORDER, 0};
    require(curf_backproject_with_midpoint_options(nullptr,
                                                   nullptr,
                                                   nullptr,
                                                   nullptr,
                                                   nullptr,
                                                   nullptr,
                                                   1,
                                                   0,
                                                   1,
                                                   &options,
                                                   stream.value,
                                                   &error) == CURF_ERROR_NOT_SUPPORTED,
            "Double accepted the TaylorFast third-order option");
  }

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string_view selected;
    int selected_case = -1;
    if (argc > 1) {
      require((argc == 3 || argc == 5) && std::string_view(argv[1]) == "--backend",
              "Invalid backend test selector");
      if (argc == 5) {
        require(std::string_view(argv[3]) == "--case", "Invalid case test selector");
        selected_case = std::atoi(argv[4]);
        require(selected_case >= 0 && selected_case <= 6, "Test case is outside 0..6");
      }
      selected = argv[2];
      require(std::any_of(backends.begin(),
                          backends.end(),
                          [selected](const BackendCase& entry) { return entry.name == selected; }),
              "Unknown effective-centre backend test selector");
    }
    selector_options();
    for (const auto& [name, backend] : backends) {
      if (!selected.empty() && name != selected) continue;
      if (selected_case < 0 || selected_case == 0) boundaries(backend);
      if (selected_case < 0 || selected_case == 1)
        numerical_profile<float, float>(backend, false, false, 31);
      if (selected_case < 0 || selected_case == 2)
        numerical_profile<float, double>(backend, false, false, 1025);
      if (selected_case < 0 || selected_case == 3)
        numerical_profile<double, double>(backend, false, false, 2049);
      if (selected_case < 0 || selected_case == 4)
        numerical_profile<float, float>(backend, true, true, 1025);
      if (selected_case < 0 || selected_case == 5)
        numerical_profile<float, double>(backend, true, false, 1025);
      if (selected_case < 0 || selected_case == 6)
        numerical_profile<double, double>(backend, true, true, 1025);
      if (backend == Backend::direct_fp64 || backend == Backend::direct_mixed)
        numerical_profile<double, double>(backend, false, true, 37, true);
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
