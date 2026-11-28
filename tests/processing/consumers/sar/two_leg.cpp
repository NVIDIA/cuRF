// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <curf/signal/accumulator.hpp>
#include <curf/tensor.hpp>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

#include "common/cuda.hpp"

namespace {
  using curf::coordinates::CoordinateFrame;
  using curf::coordinates::CoordinateFrameType;
  using curf::coordinates::Ellipsoid;
  using curf::coordinates::ImageGrid;
  using curf::signal::backproject;
  using curf::signal::BackprojectionAccumulator;
  using curf::signal::BackprojectionBackend;
  using curf::signal::BackprojectionConfig;
  using curf::signal::BackprojectionModel;
  using curf_example::Buffer;
  using curf_example::check;
  using Wide = std::complex<long double>;
  using Point = std::array<double, 3>;
  constexpr double speed = 299792458;
  constexpr auto pi = std::numbers::pi_v<long double>;

  void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
  }

  long double distance(Point a, Point b) {
    return std::hypot(static_cast<long double>(a[0]) - b[0],
                      static_cast<long double>(a[1]) - b[1],
                      static_cast<long double>(a[2]) - b[2]);
  }

  template <typename T>
  void run(double altitude, bool ecef, bool coincident, cudaStream_t stream) {
    constexpr int pulses = 259, bins = 48, height = 17, width = 19;
    constexpr int frequencies = 13;
    constexpr double carrier = 9.6e9;
    const int fft_length = coincident ? bins : (ecef ? 52 : 51);
    const int crop_start = (fft_length - bins) / 2;
    const std::int64_t profile_stride = 2 * fft_length + 1;
    constexpr std::int64_t geometry_stride = 4;
    const double step = speed / (2 * fft_length * .25);
    const double first_frequency = carrier - (frequencies / 2) * step;
    const auto sampling = curf::coordinates::derive_sar_range_sampling(first_frequency,
                                                                       step,
                                                                       frequencies,
                                                                       fft_length);
    const double spacing = sampling.range_spacing_m;
    const double origin = sampling.range_origin_m + crop_start * spacing;
    using Complex = std::complex<T>;
    Buffer<Complex> history(pulses * frequencies, stream);
    Buffer<Complex> profiles(1 + pulses * profile_stride, stream);
    std::array<Wide, pulses * bins> dft;
    Buffer<Complex> image(1 + height * (width + 1), stream);
    Buffer<double> tx(1 + pulses * geometry_stride, stream),
        rx(1 + pulses * geometry_stride, stream), references(1 + pulses * geometry_stride, stream);
    Buffer<T> weights(pulses, stream);
    const double base = ecef ? 6378137 : 0;
    const CoordinateFrame frame(ecef ? CoordinateFrameType::ecef : CoordinateFrameType::scene_local,
                                Ellipsoid::wgs84);
    const ImageGrid grid(frame,
                         {base - 2, -2, 0},
                         {.03125, .25, 0},
                         {.25, 0, .03125},
                         height,
                         width);
    for (int p = 0; p < pulses; ++p) {
      const double track = (p % 17) * .125;
      const Point transmit{base - .5 * altitude, track, altitude};
      const Point receive = coincident ? transmit : Point{base + .5 * altitude, -track, altitude};
      const Point reference{base, (p % 5) * .0625, 0};
      for (int axis = 0; axis < 3; ++axis) {
        const auto i = 1 + p * geometry_stride + axis;
        tx[i] = transmit[axis];
        rx[i] = receive[axis];
        references[i] = reference[axis];
      }
      weights[p] = static_cast<T>((p % 7 - 2) * .125);
      const Point target{base + .375, -.1875, .03125};
      const long double path = distance(transmit, target) - distance(transmit, reference) +
                               distance(receive, target) - distance(receive, reference);
      for (int f = 0; f < frequencies; ++f) {
        const long double frequency = first_frequency + static_cast<long double>(f) * step;
        const auto value = Wide(.7L, -.2L) * std::polar(1.0L, -2 * pi * frequency * path / speed);
        history[p * frequencies + f] = {static_cast<T>(value.real()), static_cast<T>(value.imag())};
      }
      for (int b = 0; b < bins; ++b) {
        Wide value{};
        const long double offset = crop_start + b - (fft_length - 1) / 2.0L;
        for (int f = 0; f < frequencies; ++f) {
          const auto sample = history[p * frequencies + f];
          const long double angle = 2 * pi * (f - frequencies / 2) * offset / fft_length;
          value += Wide(sample.real(), sample.imag()) * std::polar(1.0L, angle);
        }
        dft[p * bins + b] = value / static_cast<long double>(fft_length);
      }
    }
    const DLDevice device{kDLCUDAManaged, 0};
    const std::array<std::int64_t, 2> geometry_shape{pulses, 3},
        geometry_strides{geometry_stride, 1};
    const auto transmit = curf::make_tensor_descriptor(tx.data(),
                                                       geometry_shape,
                                                       geometry_strides,
                                                       device,
                                                       sizeof(double));
    const auto receive = curf::make_tensor_descriptor(rx.data(),
                                                      geometry_shape,
                                                      geometry_strides,
                                                      device,
                                                      sizeof(double));
    const auto reference = curf::make_tensor_descriptor(references.data(),
                                                        geometry_shape,
                                                        geometry_strides,
                                                        device,
                                                        sizeof(double));
    const auto input =
        curf::make_tensor_descriptor(history.data(),
                                     std::array<std::int64_t, 2>{pulses, frequencies},
                                     device);
    const auto compressed =
        curf::make_tensor_descriptor(profiles.data(),
                                     std::array<std::int64_t, 2>{pulses, fft_length},
                                     std::array<std::int64_t, 2>{profile_stride, 2},
                                     device,
                                     sizeof(Complex));
    curf::signal::sar_range_compress<T>(input.dl_tensor(),
                                        compressed.dl_tensor(),
                                        curf::signal::WindowSpec{},
                                        fft_length,
                                        curf::signal::FftNormalization::backward,
                                        stream);
    const auto profile =
        curf::make_tensor_descriptor(profiles.data(),
                                     std::array<std::int64_t, 2>{pulses, bins},
                                     std::array<std::int64_t, 2>{profile_stride, 2},
                                     device,
                                     (1 + 2 * crop_start) * sizeof(Complex));
    const auto output = curf::make_tensor_descriptor(image.data(),
                                                     std::array<std::int64_t, 2>{height, width},
                                                     std::array<std::int64_t, 2>{width + 1, 1},
                                                     device,
                                                     sizeof(Complex));
    const auto weight =
        curf::make_tensor_descriptor(weights.data(), std::array<std::int64_t, 1>{pulses}, device);

    const long double expected_spacing = speed / (2 * fft_length * static_cast<long double>(step));
    const long double expected_origin = (crop_start - (fft_length - 1) / 2.0L) * expected_spacing;
    std::array<Wide, height * width> oracle;
    std::array<long double, height * width> masses;
    const auto compute_oracle = [&](const auto& point_at) {
      for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
          const Point pixel = point_at(y, x);
          Wide expected{};
          long double mass = 0;
          for (int p = 0; p < pulses; ++p) {
            const auto range = [&](const Buffer<double>& sensor) {
              const auto* row = sensor.data() + 1 + p * geometry_stride;
              const auto* srp = references.data() + 1 + p * geometry_stride;
              return distance({row[0], row[1], row[2]}, pixel) -
                     distance({row[0], row[1], row[2]}, {srp[0], srp[1], srp[2]});
            };
            const long double path = range(tx) + range(rx);
            const long double bin = (path / 2 - expected_origin) / expected_spacing;
            if (bin < 0 || bin >= bins - 1) continue;
            const auto low = static_cast<int>(bin);
            const auto a = dft[p * bins + low];
            const auto b = dft[p * bins + low + 1];
            const auto coefficient = (1 + low - bin) * a + (bin - low) * b;
            const auto weighted = coefficient * static_cast<long double>(weights[p]);
            expected += weighted * std::polar(1.0L, 2 * pi * carrier * path / speed);
            mass += std::abs(weighted);
          }
          oracle[y * width + x] = expected;
          masses[y * width + x] = std::max(1.0L, mass);
        }
      }
    };
    compute_oracle([&](int y, int x) { return grid.position(y, x); });

    const auto observe = [&](long double budget) {
      long double worst = 0;
      for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
          const auto value = image[1 + y * (width + 1) + x];
          const auto i = y * width + x;
          const long double error =
              std::abs(Wide(value.real(), value.imag()) - oracle[i]) / masses[i];
          require(error <= budget, "Tx/Rx image exceeded the independent complex error budget");
          worst = std::max(worst, error);
        }
      return worst;
    };
    const auto submit = [&](BackprojectionBackend backend,
                            double minimum_range,
                            bool weighted = true) {
      const curf::TensorInput aperture =
          weighted ? curf::TensorInput(weight.dl_tensor()) : curf::TensorInput(nullptr);
      curf::signal::backproject<T>(profile.dl_tensor(),
                                   transmit.dl_tensor(),
                                   receive.dl_tensor(),
                                   reference.dl_tensor(),
                                   grid,
                                   output.dl_tensor(),
                                   spacing,
                                   origin,
                                   sampling.phase_reference_frequency_hz,
                                   {BackprojectionModel::explicit_tx_rx, backend, minimum_range},
                                   aperture,
                                   stream);
    };
    const auto check_retained = [&](BackprojectionBackend backend, double minimum_range) {
      using namespace curf::signal;
      const BackprojectionConfig config{BackprojectionModel::explicit_tx_rx,
                                        backend,
                                        minimum_range};
      BackprojectionAccumulator<T, double> original(grid, config, stream);
      auto owner = std::move(original);
      const auto info = owner.info();
      require(info.model == CURF_BACKPROJECTION_EXPLICIT_TX_RX &&
                  info.backend == static_cast<curf_backprojection_backend>(backend) &&
                  info.minimum_leg_range_m == minimum_range,
              "Retained configuration changed");
      curf_example::Stream other;
      constexpr std::int64_t split = 115;
      const auto slice = [](DLTensor value, std::int64_t first, std::int64_t* shape) {
        value.byte_offset +=
            first * (value.strides ? value.strides[0] : 1) * (value.dtype.bits / 8);
        value.shape = shape;
        return value;
      };
      const auto update_batch = [&](std::int64_t first,
                                    std::int64_t count,
                                    bool subtract,
                                    bool weighted,
                                    std::int64_t profile_bins,
                                    cudaStream_t queue) {
        std::int64_t profile_shape[]{count, profile_bins}, leg_shape[]{count, 3};
        const auto profiles_slice = slice(profile.dl_tensor(), first, profile_shape);
        const auto tx_slice = slice(transmit.dl_tensor(), first, leg_shape);
        const auto rx_slice = slice(receive.dl_tensor(), first, leg_shape);
        const auto ref_slice = slice(reference.dl_tensor(), first, leg_shape);
        const auto weight_slice = slice(weight.dl_tensor(), first, &count);
        using Owner = BackprojectionAccumulator<T, double>;
        using WeightedUpdate = void (Owner::*)(const curf::TensorInput&,
                                               const curf::TensorInput&,
                                               const curf::TensorInput&,
                                               const curf::TensorInput&,
                                               double,
                                               double,
                                               double,
                                               const curf::TensorInput&,
                                               cudaStream_t);
        const auto operation = subtract ? static_cast<WeightedUpdate>(&Owner::subtract_pulses)
                                        : static_cast<WeightedUpdate>(&Owner::add_pulses);
        const curf::TensorInput aperture =
            weighted ? curf::TensorInput(weight_slice) : curf::TensorInput(nullptr);
        (owner.*operation)(profiles_slice,
                           tx_slice,
                           rx_slice,
                           ref_slice,
                           spacing,
                           origin,
                           sampling.phase_reference_frequency_hz,
                           aperture,
                           queue);
      };
      std::array<Complex, height * width> finite;
      for (int y = 0; y < height; ++y)
        std::copy_n(image.data() + 1 + y * (width + 1), width, finite.data() + y * width);
      const auto snapshot = [&] {
        owner.copy_image(output.dl_tensor(), other.value);
        check(cudaStreamSynchronize(other.value));
      };
      const auto compare = [&](const auto& expected, const char* error) {
        long double worst = 0;
        for (int y = 0; y < height; ++y)
          for (int x = 0; x < width; ++x) {
            const int i = y * width + x;
            const auto pixel = image[1 + y * (width + 1) + x];
            worst = std::max(worst,
                             static_cast<long double>(std::abs(pixel - expected[i])) / masses[i]);
          }
        require(worst <= 32 * std::numeric_limits<T>::epsilon(), error);
        return worst;
      };

      update_batch(0, split, false, true, bins, stream);
      update_batch(split, pulses - split, false, true, bins, other.value);
      update_batch(0, 0, false, true, bins, stream);
      update_batch(0, pulses, true, false, 1, stream);
      snapshot();
      const auto chunk_error =
          compare(finite, "Chunked retained Tx/Rx differs from finite formation");
      const auto physical_error = observe(minimum_range ? 7e-5L : (sizeof(T) == 4 ? 3e-7L : 5e-8L));

      const auto remove = [&](const DLTensor* rx, double bin_spacing, cudaStream_t queue) {
        return curf_backprojection_accumulator_subtract(owner.native_handle(),
                                                        &profile.dl_tensor(),
                                                        &transmit.dl_tensor(),
                                                        rx,
                                                        &reference.dl_tensor(),
                                                        &weight.dl_tensor(),
                                                        bin_spacing,
                                                        origin,
                                                        sampling.phase_reference_frequency_hz,
                                                        queue,
                                                        nullptr);
      };
      require(remove(nullptr, spacing, stream) == CURF_ERROR_INVALID_ARGUMENT,
              "Retained Tx/Rx accepted missing receiver");
      if (minimum_range)
        require(remove(&receive.dl_tensor(), 1e-9, stream) == CURF_ERROR_NOT_SUPPORTED,
                "Retained Taylor accepted sampling outside its error bound");
      if (minimum_range)
        require(
            curf_backprojection_accumulator_replace_grid(owner.native_handle(),
                                                         &grid.c_record(),
                                                         stream,
                                                         nullptr) == CURF_ERROR_NOT_SUPPORTED &&
                curf_backprojection_accumulator_scroll_rows(owner.native_handle(),
                                                            1,
                                                            stream,
                                                            nullptr) == CURF_ERROR_NOT_SUPPORTED,
            "Retained Tx/Rx accepted a grid transition");
      curf_midpoint_options midpoint{};
      require(
          curf_backprojection_accumulator_get_midpoint_options(owner.native_handle(),
                                                               &midpoint,
                                                               nullptr) == CURF_ERROR_NOT_SUPPORTED,
          "Retained Tx/Rx exposed midpoint controls");
      require(curf_backprojection_accumulator_replace_points(owner.native_handle(),
                                                             nullptr,
                                                             &grid.c_record().frame,
                                                             stream,
                                                             nullptr) ==
                  (minimum_range ? CURF_ERROR_NOT_SUPPORTED : CURF_ERROR_INVALID_ARGUMENT),
              "Retained Tx/Rx accepted an unsupported or invalid point replacement");
      snapshot();
      compare(finite, "Rejected retained Tx/Rx update changed the image");

      update_batch(0, split, true, true, bins, stream);
      std::int64_t count = pulses - split;
      std::int64_t tail_profile_shape[]{count, bins}, tail_leg_shape[]{count, 3};
      const auto tail_profile = slice(profile.dl_tensor(), split, tail_profile_shape);
      const auto tail_tx = slice(transmit.dl_tensor(), split, tail_leg_shape);
      const auto tail_rx = slice(receive.dl_tensor(), split, tail_leg_shape);
      const auto tail_ref = slice(reference.dl_tensor(), split, tail_leg_shape);
      const auto tail_weight = slice(weight.dl_tensor(), split, &count);
      backproject<T>(tail_profile,
                     tail_tx,
                     tail_rx,
                     tail_ref,
                     grid,
                     output.dl_tensor(),
                     spacing,
                     origin,
                     sampling.phase_reference_frequency_hz,
                     config,
                     tail_weight,
                     stream);
      check(cudaStreamSynchronize(stream));
      for (int y = 0; y < height; ++y)
        std::copy_n(image.data() + 1 + y * (width + 1), width, finite.data() + y * width);
      snapshot();
      const auto remove_error = compare(finite, "Retained Tx/Rx removal differs from fresh tail");
      update_batch(split, pulses - split, true, true, bins, stream);
      snapshot();
      finite.fill({});
      const auto residual = compare(finite, "Removing all original pulses left excess residual");
      owner.reset(other.value);
      snapshot();
      compare(finite, "Reset retained a stale pulse contribution");
      submit(backend, minimum_range, false);
      check(cudaStreamSynchronize(stream));
      for (int y = 0; y < height; ++y)
        std::copy_n(image.data() + 1 + y * (width + 1), width, finite.data() + y * width);
      update_batch(0, pulses, false, false, bins, stream);
      snapshot();
      compare(finite, "Unweighted update differs from finite formation");
      update_batch(0, pulses, true, false, bins, other.value);
      snapshot();
      finite.fill({});
      compare(finite, "Unweighted updates failed to cancel after reset");
      owner.close();
      std::printf("Retained Tx/Rx %s c%zu chunk=%.3Lg remove=%.3Lg residual=%.3Lg oracle=%.3Lg\n",
                  minimum_range ? "Taylor" : "direct",
                  sizeof(Complex) * 8,
                  chunk_error,
                  remove_error,
                  residual,
                  physical_error);
    };

    // Warm and time only the formation submission, excluding managed-memory migration and I/O.
    cudaEvent_t start{}, finish{};
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&finish));
    try {
      for (const auto backend :
           {BackprojectionBackend::direct_fp64, BackprojectionBackend::block_taylor_two_leg_fp64}) {
        const bool anchored = backend == BackprojectionBackend::block_taylor_two_leg_fp64;
        if (anchored && altitude < 100) continue;
        submit(backend, anchored ? altitude - 5 : 0);
        check(cudaStreamSynchronize(stream));
        check(cudaEventRecord(start, stream));
        constexpr int iterations = 20;
        for (int iteration = 0; iteration < iterations; ++iteration)
          submit(backend, anchored ? altitude - 5 : 0);
        check(cudaEventRecord(finish, stream));
        check(cudaEventSynchronize(finish));
        float elapsed = 0;
        check(cudaEventElapsedTime(&elapsed, start, finish));
        const auto error = observe(anchored ? 7e-5L : (sizeof(T) == 4 ? 3e-7L : 5e-8L));
        std::printf("Tx/Rx %s c%zu %s %s altitude=%.0f %.3f us error=%.3Lg\n",
                    anchored ? "Taylor" : "direct",
                    sizeof(Complex) * 8,
                    ecef ? "ECEF" : "local",
                    coincident ? "coincident" : "separate",
                    altitude,
                    elapsed * 1000 / iterations,
                    error);
        check_retained(backend, anchored ? altitude - 5 : 0);
      }
    } catch (...) {
      static_cast<void>(cudaEventDestroy(start));
      static_cast<void>(cudaEventDestroy(finish));
      throw;
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(finish));

    // Test points with offset and gaps on all three axes, including a curved height profile.
    constexpr int point_stride = 8;
    Buffer<double> xyz(1 + height * width * point_stride, stream);
    const auto points = curf::make_tensor_descriptor(
        xyz.data(),
        std::array<std::int64_t, 3>{height, width, 3},
        std::array<std::int64_t, 3>{width * point_stride, point_stride, 2},
        device,
        sizeof(double));
    const auto set_points = [&](const auto& point_at) {
      for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
          const auto point = point_at(y, x);
          auto* coordinates = xyz.data() + 1 + (y * width + x) * point_stride;
          for (int axis = 0; axis < 3; ++axis) coordinates[2 * axis] = point[axis];
        }
    };
    const BackprojectionConfig point_config{BackprojectionModel::explicit_tx_rx,
                                            BackprojectionBackend::direct_fp64,
                                            0};
    const auto fresh_points = [&] {
      backproject<T>(profile.dl_tensor(),
                     transmit.dl_tensor(),
                     receive.dl_tensor(),
                     reference.dl_tensor(),
                     points.dl_tensor(),
                     grid.frame(),
                     output.dl_tensor(),
                     spacing,
                     origin,
                     sampling.phase_reference_frequency_hz,
                     point_config,
                     weight.dl_tensor(),
                     stream);
      check(cudaStreamSynchronize(stream));
    };
    const long double budget = sizeof(T) == 4 ? 3e-7L : 5e-8L;
    set_points([&](int y, int x) { return grid.position(y, x); });
    fresh_points();
    observe(budget);
    const curf_backprojection_config anchored_points{CURF_BACKPROJECTION_EXPLICIT_TX_RX,
                                                     CURF_BACKPROJECTION_BLOCK_TAYLOR_TWO_LEG_FP64,
                                                     altitude};
    require(curf_backproject_points_configured(&profile.dl_tensor(),
                                               &transmit.dl_tensor(),
                                               &receive.dl_tensor(),
                                               &reference.dl_tensor(),
                                               &weight.dl_tensor(),
                                               &points.dl_tensor(),
                                               &frame.c_record(),
                                               &output.dl_tensor(),
                                               spacing,
                                               origin,
                                               sampling.phase_reference_frequency_hz,
                                               &anchored_points,
                                               stream,
                                               nullptr) == CURF_ERROR_NOT_SUPPORTED,
            "Anchored Tx/Rx accepted an explicit point grid");
    observe(budget);
    const auto curved = [&](int y, int x) {
      Point point = grid.position(y, x);
      point[ecef ? 0 : 2] += 0.001 * (x * x + y * y);
      return point;
    };
    set_points(curved);
    compute_oracle(curved);
    fresh_points();
    observe(budget);

    using Owner = BackprojectionAccumulator<T, double>;
    Owner retained_points(points.dl_tensor(), grid.frame(), point_config, stream);
    Owner transitions(grid, point_config, stream);
    curf_example::Stream other;
    const auto add = [&](Owner& owner) {
      owner.add_pulses(profile.dl_tensor(),
                       transmit.dl_tensor(),
                       receive.dl_tensor(),
                       reference.dl_tensor(),
                       spacing,
                       origin,
                       sampling.phase_reference_frequency_hz,
                       weight.dl_tensor(),
                       stream);
    };
    const auto take = [&](Owner& owner) {
      owner.copy_image(output.dl_tensor(), other.value);
      check(cudaStreamSynchronize(other.value));
    };
    const auto zero = [&] {
      for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
          require(image[1 + y * (width + 1) + x] == Complex{}, "Expected an empty retained image");
    };
    check(cudaStreamSynchronize(stream));
    set_points([&](int y, int x) { return grid.position(y, x); });
    add(retained_points);
    take(retained_points);
    observe(budget);
    retained_points.subtract_pulses(profile.dl_tensor(),
                                    transmit.dl_tensor(),
                                    receive.dl_tensor(),
                                    reference.dl_tensor(),
                                    spacing,
                                    origin,
                                    sampling.phase_reference_frequency_hz,
                                    weight.dl_tensor(),
                                    stream);
    take(retained_points);
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x)
        require(std::abs(image[1 + y * (width + 1) + x]) <=
                    32 * std::numeric_limits<T>::epsilon() * masses[y * width + x],
                "Removing the original explicit-point batch left excess residual");

    add(transitions);
    set_points(curved);
    transitions.replace_grid(points.dl_tensor(), grid.frame(), other.value);
    take(transitions);
    zero();
    set_points([&](int y, int x) { return grid.position(y, x); });
    add(transitions);
    take(transitions);
    observe(budget);
    transitions.replace_grid(grid, other.value);
    take(transitions);
    zero();
    add(transitions);
    take(transitions);
    std::array<Complex, height * width> before_scroll;
    for (int y = 0; y < height; ++y)
      std::copy_n(image.data() + 1 + y * (width + 1), width, before_scroll.data() + y * width);
    auto invalid_grid = grid.c_record();
    invalid_grid.rows = 0;
    auto invalid_points = points.dl_tensor();
    invalid_points.dtype.bits = 32;
    require(curf_backprojection_accumulator_replace_grid(transitions.native_handle(),
                                                         &invalid_grid,
                                                         other.value,
                                                         nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Invalid replacement grid was accepted");
    require(curf_backprojection_accumulator_replace_points(transitions.native_handle(),
                                                           &invalid_points,
                                                           &frame.c_record(),
                                                           other.value,
                                                           nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Invalid point replacement was accepted");
    require(curf_backprojection_accumulator_scroll_rows(transitions.native_handle(),
                                                        height,
                                                        other.value,
                                                        nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Out-of-range scroll was accepted");
    require(transitions.grid().position(0, 0) == grid.position(0, 0) &&
                transitions.grid().position(height - 1, width - 1) ==
                    grid.position(height - 1, width - 1),
            "A rejected transition changed the physical grid");
    take(transitions);
    for (int y = 0; y < height; ++y)
      require(std::equal(before_scroll.data() + y * width,
                         before_scroll.data() + (y + 1) * width,
                         image.data() + 1 + y * (width + 1)),
              "A rejected transition changed the accumulated image");
    transitions.scroll_rows(1, other.value);
    take(transitions);
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x) {
        const Complex expected = y + 1 == height ? Complex{} : before_scroll[(y + 1) * width + x];
        require(image[1 + y * (width + 1) + x] == expected,
                "Tx/Rx scroll changed physical overlap");
      }
    require(curf_backprojection_accumulator_subtract(transitions.native_handle(),
                                                     &profile.dl_tensor(),
                                                     &transmit.dl_tensor(),
                                                     &receive.dl_tensor(),
                                                     &reference.dl_tensor(),
                                                     &weight.dl_tensor(),
                                                     spacing,
                                                     origin,
                                                     sampling.phase_reference_frequency_hz,
                                                     stream,
                                                     nullptr) == CURF_ERROR_NOT_SUPPORTED,
            "Tx/Rx subtraction should be blocked after scrolling");
    auto advanced = grid.c_record();
    for (int axis = 0; axis < 3; ++axis) advanced.origin_m[axis] += advanced.row_step_m[axis];
    const ImageGrid advanced_grid(advanced);
    compute_oracle([&](int y, int x) { return advanced_grid.position(y, x); });
    transitions.reset(stream);
    add(transitions);
    take(transitions);
    observe(budget);
    retained_points.close();
    transitions.close();
    compute_oracle([&](int y, int x) { return grid.position(y, x); });

    const Complex sentinel{42, -17};
    const auto image_size = 1 + height * (width + 1);
    std::fill_n(image.data(), image_size, sentinel);
    const auto c_submit = [&](const DLTensor* receiver_view,
                              const curf_backprojection_config& config) {
      return curf_backproject_configured(&profile.dl_tensor(),
                                         &transmit.dl_tensor(),
                                         receiver_view,
                                         &reference.dl_tensor(),
                                         &weight.dl_tensor(),
                                         &grid.c_record(),
                                         &output.dl_tensor(),
                                         spacing,
                                         origin,
                                         sampling.phase_reference_frequency_hz,
                                         &config,
                                         stream,
                                         nullptr);
    };
    const curf_backprojection_config direct{CURF_BACKPROJECTION_EXPLICIT_TX_RX,
                                            CURF_BACKPROJECTION_DIRECT_FP64,
                                            0};
    auto invalid_rx = receive.dl_tensor();
    invalid_rx.dtype.bits = 32;
    require(c_submit(&invalid_rx, direct) == CURF_ERROR_INVALID_ARGUMENT, "Rx dtype accepted");
    invalid_rx = receive.dl_tensor();
    invalid_rx.data = image.data();
    require(c_submit(&invalid_rx, direct) == CURF_ERROR_INVALID_ARGUMENT, "Rx aliases output");
    const curf_backprojection_config unsupported{CURF_BACKPROJECTION_EXPLICIT_TX_RX,
                                                 CURF_BACKPROJECTION_DIRECT_MIXED,
                                                 0};
    require(c_submit(nullptr, unsupported) == CURF_ERROR_NOT_SUPPORTED,
            "Unsupported backend did not fail before inspecting geometry");
    const curf_backprojection_config bad_taylor{CURF_BACKPROJECTION_EXPLICIT_TX_RX,
                                                CURF_BACKPROJECTION_BLOCK_TAYLOR_TWO_LEG_FP64,
                                                1};
    require(c_submit(&receive.dl_tensor(), bad_taylor) == CURF_ERROR_INVALID_ARGUMENT,
            "Taylor locality violation accepted");
    auto coarse_taylor = bad_taylor;
    coarse_taylor.minimum_leg_range_m = 21;
    require(c_submit(&receive.dl_tensor(), coarse_taylor) == CURF_ERROR_NOT_SUPPORTED,
            "Taylor phase bound violation accepted");
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    const auto capture_status = c_submit(&receive.dl_tensor(), unsupported);
    cudaGraph_t graph{};
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphDestroy(graph));
    require(capture_status == CURF_ERROR_NOT_SUPPORTED,
            "Incompatible Tx/Rx backend accepted during capture");

    check(cudaStreamSynchronize(stream));
    require(std::all_of(image.data(),
                        image.data() + image_size,
                        [&](const Complex& sample) { return sample == sentinel; }),
            "Rejected Tx/Rx submissions modified the image");

    if (coincident) {
      curf::signal::backproject<T>(
          profile.dl_tensor(),
          transmit.dl_tensor(),
          nullptr,
          reference.dl_tensor(),
          grid,
          output.dl_tensor(),
          spacing,
          origin,
          sampling.phase_reference_frequency_hz,
          {BackprojectionModel::effective_center, BackprojectionBackend::direct_fp64},
          weight.dl_tensor(),
          stream);
      check(cudaStreamSynchronize(stream));
      observe(2e-6L);
    }
  }
}  // namespace

int main() {
  try {
    curf_example::Stream stream;
    run<float>(20, false, false, stream.value);
    run<float>(10000, true, false, stream.value);
    run<double>(10000, false, true, stream.value);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
