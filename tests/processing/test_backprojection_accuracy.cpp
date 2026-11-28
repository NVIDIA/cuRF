// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>

#include "curf/features.h"
#include "curf/signal/accumulator.hpp"
#include "curf/signal/sar_processing.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using namespace curf_test;  // NOLINT(build/namespaces)

  using Backend = curf::signal::BackprojectionBackend;

  struct Scene {
    const char* name;
    double standoff, pixel_step, frequency, aperture_step, squint;
    int bins;
    bool ecef = false;
    bool cropped = false;
    bool lifted_points = false;
  };

  struct Budget {
    L complex_error = 0, amplitude_error = 0, phase_rad = 0;
  };

  template <typename Sample = float, typename Geometry = double>
  void characterize(Backend backend,
                    const Scene& scene,
                    bool third_order,
                    Budget budget,
                    cudaStream_t stream,
                    bool retained = false) {
    constexpr int pulses = 31, rows = 17, columns = 19;
    constexpr double spacing = .25;
    const auto& [name,
                 standoff,
                 pixel_step,
                 frequency,
                 aperture_step,
                 squint,
                 bins,
                 ecef,
                 cropped,
                 lifted_points] = scene;
    const double base = ecef ? 6378137 : 0;
    const double origin = cropped ? -7.125 : -(bins - 1) * spacing / 2;
    Buffer<std::complex<Sample>> samples(pulses * bins), image(rows * columns);
    Buffer<Geometry> positions(pulses * 3), references(pulses * 3);
    for (int pulse = 0; pulse < pulses; ++pulse) {
      positions[pulse * 3] = base + standoff + (pulse % 3) * .125;
      positions[pulse * 3 + 1] = squint - 4 + pulse * aperture_step;
      positions[pulse * 3 + 2] = standoff / 2;
      references[pulse * 3] = base;
      references[pulse * 3 + 1] = references[pulse * 3 + 2] = 0;
      for (int bin = 0; bin < bins; ++bin) {
        const Z value =
            (1 + .1L * std::cos(.13L * bin + .17L * pulse)) * polar(.08L * bin + .013L * pulse);
        samples[pulse * bins + bin] = {static_cast<Sample>(value.real()),
                                       static_cast<Sample>(value.imag())};
      }
    }
    const auto profiles = matrix(samples, pulses, bins, bins, 1);
    const auto antenna = matrix(positions, pulses, 3, 3, 1);
    const auto reference = matrix(references, pulses, 3, 3, 1);
    const auto output = matrix(image, rows, columns, columns, 1);
    const curf::coordinates::CoordinateFrame frame(
        ecef ? curf::coordinates::CoordinateFrameType::ecef
             : curf::coordinates::CoordinateFrameType::scene_local,
        curf::coordinates::Ellipsoid::wgs84);
    const curf::coordinates::ImageGrid grid(frame,
                                            {base - 9 * pixel_step, -8 * pixel_step, 0},
                                            {0, pixel_step, 0},
                                            {pixel_step, 0, 0},
                                            rows,
                                            columns);
    const auto point_at = [&](int row, int column) {
      auto pixel = grid.position(row, column);
      if (lifted_points) pixel[2] = .5 + .125 * ((row + 2 * column) % 5);
      return pixel;
    };
    const auto form = [&](auto selection, const auto& geometry, const auto&... arguments) {
      curf::signal::backproject<Sample, Geometry>(profiles.dl_tensor(),
                                                  antenna.dl_tensor(),
                                                  reference.dl_tensor(),
                                                  geometry,
                                                  arguments...,
                                                  output.dl_tensor(),
                                                  spacing,
                                                  origin,
                                                  frequency,
                                                  selection,
                                                  stream);
    };
    const curf::signal::MidpointOptions third_order_options{CURF_MIDPOINT_TAYLOR_FAST,
                                                            CURF_MIDPOINT_PHASE_LUT,
                                                            CURF_MIDPOINT_TAYLOR_THIRD_ORDER,
                                                            CURF_MIDPOINT_HEIGHT_VARIABLE};
    Buffer<Geometry> coordinates(lifted_points ? rows * columns * 3 : 0);
    if (lifted_points) {
      for (int row = 0; row < rows; ++row)
        for (int column = 0; column < columns; ++column) {
          const auto pixel = point_at(row, column);
          std::copy(pixel.begin(), pixel.end(), coordinates.data + 3 * (row * columns + column));
        }
      const std::array<std::int64_t, 3> shape{rows, columns, 3};
      const auto points =
          curf::make_tensor_descriptor(coordinates.data, shape, DLDevice{kDLCUDAManaged, 0});
      if (third_order) {
        form(third_order_options, points.dl_tensor(), frame);
        auto height_zero = third_order_options;
        height_zero.height_mode = CURF_MIDPOINT_HEIGHT_ZERO;
        curf_error error = CURF_ERROR_INIT;
        require(
            curf_backproject_points_with_midpoint_options(&profiles.dl_tensor(),
                                                          &antenna.dl_tensor(),
                                                          &reference.dl_tensor(),
                                                          nullptr,
                                                          &points.dl_tensor(),
                                                          &frame.c_record(),
                                                          &output.dl_tensor(),
                                                          spacing,
                                                          origin,
                                                          frequency,
                                                          &height_zero,
                                                          stream,
                                                          &error) == CURF_ERROR_INVALID_ARGUMENT,
            "HEIGHT_ZERO accepted explicitly nonplanar points");
      } else {
        form(backend, points.dl_tensor(), frame);
      }
    } else if (!retained) {
      if (third_order)
        form(third_order_options, grid);
      else
        form(backend, grid);
    }

    Buffer<Sample> weights(retained ? pulses : 0);
    Buffer<std::complex<Sample>> reversed(retained ? rows * columns : 0),
        residual(retained ? rows * columns : 0);
    if (retained) {
      for (int p = 0; p < pulses; ++p) weights[p] = static_cast<Sample>(.5 + .125 * (p % 7));
      curf::signal::BackprojectionAccumulator<Sample, Geometry> owner(grid, backend, stream);
      const auto update = [&](int offset, int count, bool subtract) {
        const auto input = matrix(samples, count, bins, bins, 1, offset * bins);
        const auto pos = matrix(positions, count, 3, 3, 1, offset * 3);
        const auto ref = matrix(references, count, 3, 3, 1, offset * 3);
        const auto weight =
            curf::make_tensor_descriptor(weights.data,
                                         std::array<std::int64_t, 1>{count},
                                         DLDevice{kDLCUDAManaged, 0},
                                         static_cast<std::uint64_t>(offset) * sizeof(Sample));
        if (subtract)
          owner.subtract_pulses(input.dl_tensor(),
                                pos.dl_tensor(),
                                ref.dl_tensor(),
                                spacing,
                                origin,
                                frequency,
                                weight.dl_tensor(),
                                stream);
        else
          owner.add_pulses(input.dl_tensor(),
                           pos.dl_tensor(),
                           ref.dl_tensor(),
                           spacing,
                           origin,
                           frequency,
                           weight.dl_tensor(),
                           stream);
      };
      const auto snapshot = [&](auto& buffer) {
        const auto destination = matrix(buffer, rows, columns, columns, 1);
        owner.copy_image(destination.dl_tensor(), stream);
      };
      constexpr int first_split = 7, second_split = 18;
      update(0, first_split, false);
      update(first_split, second_split - first_split, false);
      update(second_split, pulses - second_split, false);
      snapshot(image);
      owner.reset(stream);
      update(second_split, pulses - second_split, false);
      update(first_split, second_split - first_split, false);
      update(0, first_split, false);
      snapshot(reversed);
      update(0, pulses, true);
      snapshot(residual);
      check(cudaStreamSynchronize(stream));
      owner.close();
    }
    check(cudaStreamSynchronize(stream));
    L worst = 0, squared = 0, max_phase = 0, max_amplitude = 0;
    for (int row = 0; row < rows; ++row) {
      for (int column = 0; column < columns; ++column) {
        auto pixel = grid.position(row, column);
        if (lifted_points)
          std::copy_n(coordinates.data + 3 * (row * columns + column), 3, pixel.begin());
        Z expected{};
        L mass = 0;
        for (int pulse = 0; pulse < pulses; ++pulse) {
          L target2 = 0, reference2 = 0;
          for (int axis = 0; axis < 3; ++axis) {
            const L target_delta = static_cast<L>(positions[3 * pulse + axis]) - pixel[axis];
            const L reference_delta =
                static_cast<L>(positions[3 * pulse + axis]) - references[3 * pulse + axis];
            target2 += target_delta * target_delta;
            reference2 += reference_delta * reference_delta;
          }
          const L differential = std::sqrt(target2) - std::sqrt(reference2);
          const L index = (differential - origin) / spacing;
          Z contribution{};
          if (index >= 0 && index < bins - 1) {
            const int low = static_cast<int>(std::floor(index));
            const L fraction = index - low;
            contribution = ((1 - fraction) * wide(samples[pulse * bins + low]) +
                            fraction * wide(samples[pulse * bins + low + 1])) *
                           polar(4 * pi * frequency * differential / speed);
          }
          if (retained) contribution *= static_cast<L>(weights[pulse]);
          expected += contribution;
          mass += std::abs(contribution);
        }
        const auto actual = image[row * columns + column];
        require(std::isfinite(actual.real()) && std::isfinite(actual.imag()),
                "X-band characterization produced nonfinite output");
        const L scale = std::max<L>(1, mass);
        if (retained) {
          // These bounds isolate retained order/cancellation from absolute scene accuracy.
          require(
              std::abs(wide(actual) - wide(reversed[row * columns + column])) <= 2e-6L * scale,
              "Reversing retained chunks changed the weighted image beyond the rounding budget");
          require(std::abs(wide(residual[row * columns + column])) <= 2e-6L * scale,
                  "Weighted retained subtraction exceeded the cancellation budget");
        }
        const L error = std::abs(wide(actual) - expected) / scale;
        worst = std::max(worst, error);
        squared += error * error;
        max_amplitude =
            std::max(max_amplitude,
                     std::abs(std::abs(wide(actual)) - std::abs(expected)) / std::max<L>(1, mass));
        // Near cancellation the phase of either sum is poorly conditioned.
        if (mass > 0 && std::abs(expected) >= mass / 4 && std::abs(wide(actual)) > 0)
          max_phase = std::max(max_phase, std::abs(std::arg(wide(actual) * std::conj(expected))));
      }
    }
    std::cout << "ACCURACY " << name << ' ' << static_cast<int>(backend) << ' '
              << (retained      ? "retained"
                  : third_order ? "third_order"
                                : "preset")
              << ' ' << sizeof(Sample) * 8 << ' ' << sizeof(Geometry) * 8 << ' '
              << std::setprecision(10) << worst << ' ' << std::sqrt(squared / (rows * columns))
              << ' ' << max_amplitude << ' ' << max_phase << '\n';
    if (budget.complex_error > 0) {
      require(worst <= budget.complex_error, "Exceeded the fixture's complex error budget");
      require(max_amplitude <= budget.amplitude_error, "Exceeded the fixture's amplitude budget");
      require(max_phase <= budget.phase_rad, "Exceeded the fixture's coherent phase budget");
    }
  }

  void profile_endpoints(cudaStream_t stream) {
    Buffer<std::complex<double>> samples(2), image(1);
    Buffer<double> antenna_values(3), reference_values(3);
    samples[0] = {2, 0};
    samples[1] = {2, 0};
    antenna_values[0] = 10;
    const auto input = matrix(samples, 1, 2, 2, 1);
    const auto output = matrix(image, 1, 1, 1, 1);
    const auto antenna = matrix(antenna_values, 1, 3, 3, 1);
    const auto reference = matrix(reference_values, 1, 3, 3, 1);
    const curf::coordinates::ImageGrid grid(frame(), {0, 0, 0}, {0, 1, 0}, {1, 0, 0}, 1, 1);
    const curf_backprojection_config config{CURF_BACKPROJECTION_EXPLICIT_TX_RX,
                                            CURF_BACKPROJECTION_DIRECT_FP64,
                                            0};
    struct Case {
      double spacing, origin, expected;
    };
    constexpr Case cases[]{
        {.1, .001, 0},
        {.1, 0, 2},
        {.1, -.001, 2},
        {.2, -.199, 2},
        {.2, -.2, 0},
        {.2, -.201, 0},
    };
    for (const auto& [spacing, origin, expected] : cases) {
      curf_error error = CURF_ERROR_INIT;
      const auto status = curf_backproject_configured(&input.dl_tensor(),
                                                      &antenna.dl_tensor(),
                                                      &antenna.dl_tensor(),
                                                      &reference.dl_tensor(),
                                                      nullptr,
                                                      &grid.c_record(),
                                                      &output.dl_tensor(),
                                                      spacing,
                                                      origin,
                                                      9.6e9,
                                                      &config,
                                                      stream,
                                                      &error);
      c_success(status, error);
      check(cudaStreamSynchronize(stream));
      require(std::abs(wide(image[0]) - Z(expected, 0)) < 1e-12L,
              "Explicit Tx/Rx violated physical endpoint membership");
      curf::signal::backproject<double, double>(input.dl_tensor(),
                                                antenna.dl_tensor(),
                                                reference.dl_tensor(),
                                                grid,
                                                output.dl_tensor(),
                                                spacing,
                                                origin,
                                                9.6e9,
                                                Backend::direct_fp64,
                                                stream);
      check(cudaStreamSynchronize(stream));
      require(std::isfinite(std::abs(image[0])), "Nonfinite shifted-origin midpoint result");
      // Shifting the MatX reference introduces rounding at the endpoints.
      std::cout << "SHIFTED_ORIGIN " << spacing << ' ' << origin << ' ' << expected << ' '
                << image[0] << '\n';
    }
  }
}  // namespace

int main() {
  try {
    Stream stream;
    constexpr std::array backends{
        Backend::direct_fp64,
        Backend::direct_mixed,
        Backend::direct_fp64_phase_lut,
        Backend::direct_mixed_phase_lut,
        Backend::direct_fp32,
        Backend::direct_fp32_phase_lut,
        Backend::direct_compensated_phase_lut,
        Backend::block_taylor_fast,
        Backend::block_taylor_fast,  // Third-order options.
    };
    using Budgets = std::array<Budget, backends.size()>;
    constexpr Budget observe{};
    // Error is normalized by the contribution magnitudes. Phase is measured only
    // for coherent pixels at or above a quarter of that sum. The far-range Float
    // budget allows millimetre-scale range quantization. The near Taylor budget
    // allows the third-order remainder on the 100 m fixture, leaving the wider
    // tiles as characterization cases.
    constexpr Budget precise{1e-5L, 1e-5L, 5e-5L};
    constexpr Budget lut{1e-4L, 2e-5L, 5e-4L};
    constexpr Budget far_float{.125L, .05L, .5L};
    constexpr Budget near_taylor{8e-4L, 2e-4L, .004L};
    constexpr Budgets
        far_local{precise, precise, precise, lut, far_float, far_float, lut, lut, lut};
    constexpr Budgets
        far_ecef{precise, observe, precise, observe, observe, observe, observe, lut, lut};
    constexpr Budgets
        near{precise, precise, precise, lut, observe, observe, lut, observe, near_taylor};
    constexpr Budgets wide{precise, precise, precise, lut, observe, observe, lut, observe, observe};
    struct Case {
      Scene scene;
      Budgets budgets;
    };
    constexpr Case cases[]{
        {{"xband_local", 10000, .25, 9.6e9, .25, 0, 65}, far_local},
        {{"xband_ecef", 10000, .25, 9.6e9, .25, 0, 65, true}, far_ecef},
        {{"cropped_local", 10000, .25, 9.6e9, .25, 0, 65, false, true}, far_local},
        {{"cropped_ecef", 10000, .25, 9.6e9, .25, 0, 65, true, true}, far_ecef},
        {{"near_even", 100, .25, 9.6e9, .75, 30, 64}, near},
        {{"near_wide", 50, .75, 9.6e9, 1.5, 15, 128}, wide},
        {{"sband_wide", 50, .75, 3e9, 1.5, 15, 128}, wide},
        {{"ecef_sub_float_spacing", 10000, .0625, 9.6e9, .25, 0, 64, true}, far_ecef},
    };
    constexpr Scene lifted{"nonplanar_points", 10000, .25, 9.6e9, .25, 0, 65, false, false, true};
    std::cout << "ACCURACY scene backend options sample_bits geometry_bits max_complex rms_complex "
                 "max_amplitude max_phase_rad\n";
    for (const auto& [scene, budgets] : cases)
      for (std::size_t index = 0; index < backends.size(); ++index)
        characterize(backends[index],
                     scene,
                     index == backends.size() - 1,
                     budgets[index],
                     stream.value);

    for (Backend backend : {Backend::direct_fp64, Backend::block_taylor_fast}) {
      const Budget budget = backend == Backend::direct_fp64 ? precise : lut;
      characterize<float, float>(backend, cases[0].scene, false, budget, stream.value);
      characterize<double, double>(backend, cases[0].scene, false, budget, stream.value);
      // Float geometry cannot encode sub-float-spacing ECEF pixels. Keep
      // this input callable and record the loss without a qualification claim.
      characterize<float, float>(backend, cases[7].scene, false, observe, stream.value);
      characterize<double, double>(backend, cases[7].scene, false, budget, stream.value);
      characterize<float, float>(backend, lifted, false, budget, stream.value);
    }
    for (std::size_t index = 0; index < backends.size(); ++index) {
      const auto backend = backends[index];
      const bool third_order = index == backends.size() - 1;
      characterize(backend, lifted, third_order, far_local[index], stream.value);
      if (!third_order) {
        auto retained = cases[2].scene;
        retained.name = "retained_cropped_local";
        characterize(backend, retained, false, far_local[index], stream.value, true);
      }
    }
#if CURF_HAS_EXPERIMENTAL_BACKPROJECTION
    for (Backend backend : {Backend::block_taylor_expanded_fused,
                            Backend::block_taylor_expanded_fused_phase_lut_vectorized}) {
      for (const auto& [scene, budgets] : cases)
        characterize(backend, scene, false, scene.standoff >= 10000 ? lut : observe, stream.value);
      characterize(backend, lifted, false, lut, stream.value);
    }
#endif
    profile_endpoints(stream.value);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
