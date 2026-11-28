// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "curf/coordinates/image_grid.hpp"
#include "curf/error.hpp"
#include "curf/signal/accumulator.hpp"
#include "curf/signal/autofocus.hpp"
#include "curf/signal/conditioning.hpp"
#include "curf/signal/sar_processing.hpp"
#include "curf/signal/window.hpp"
#include "curf/tensor.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using curf_test::Buffer;
  using curf_test::c_success;
  using curf_test::central_bin_spectrum;
  using curf_test::check;
  using curf_test::distance;
  using curf_test::frame;
  using curf_test::L;
  using curf_test::matrix;
  using curf_test::pi;
  using curf_test::polar;
  using curf_test::require;
  using curf_test::speed;
  using curf_test::Stream;
  using curf_test::vector_view;
  using curf_test::wide;
  using curf_test::Z;

  template <typename T>
  void slant_plane_conditioning(cudaStream_t stream, bool capture) {
    using Complex = std::complex<T>;
    const Complex input{2, -3};
    Buffer<Complex> pixels(29);
    std::fill_n(pixels.data, pixels.size, input);
    auto image = matrix(pixels, 3, 4, 10, 2, 1);

    Buffer<std::int64_t> bounds(14);
    auto intervals = matrix(bounds, 3, 2, 5, 2, 1);
    bounds[1] = 1;
    bounds[3] = 3;
    bounds[6] = -2;
    bounds[8] = 9;
    bounds[11] = 2;
    bounds[13] = 1;
    curf_error error = CURF_ERROR_INIT;
    auto wrong_size = matrix(bounds, 2, 2, 5, 2, 1);
    require(curf_sar_mask_fx(&image.dl_tensor(), &wrong_size.dl_tensor(), stream, &error) ==
                CURF_ERROR_INVALID_ARGUMENT,
            "SAR FX mask accepted a mismatched interval count");
    require(curf_sar_center_spatial_carrier(&image.dl_tensor(),
                                            1,
                                            2,
                                            std::numeric_limits<double>::quiet_NaN(),
                                            0,
                                            stream,
                                            &error) == CURF_ERROR_INVALID_ARGUMENT,
            "SAR centring accepted a nonfinite carrier");
    require(std::all_of(pixels.data,
                        pixels.data + pixels.size,
                        [&](Complex value) { return value == input; }),
            "Invalid conditioning changed the image");
    const auto submit = [&] {
      curf::signal::mask_sar_fx(image.dl_tensor(), intervals.dl_tensor(), stream);
      curf::signal::center_sar_spatial_carrier(image.dl_tensor(), 1, 2, .125, -.25, stream);
    };
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t replay = nullptr;
    if (capture) {
      check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      submit();
      check(cudaStreamEndCapture(stream, &graph));
      check(cudaGraphInstantiateWithFlags(&replay, graph, 0));
    }
    for (int iteration = 0; iteration < 2; ++iteration) {
      std::fill_n(pixels.data, pixels.size, input);
      if (capture)
        check(cudaGraphLaunch(replay, stream));
      else
        submit();
      check(cudaStreamSynchronize(stream));
      for (int p = 0; p < 3; ++p) {
        for (int s = 0; s < 4; ++s) {
          const bool valid = p == 1 || (p == 0 && s >= 1 && s < 3);
          const Z expected =
              valid ? wide(input) * polar(-2 * pi * (.125L * (p - 1) - .25L * (s - 2))) : Z{};
          require(std::abs(wide(pixels[1 + 10 * p + 2 * s]) - expected) < 5e-7L,
                  "SAR conditioning changed a kept FX sample or used the wrong phase");
          require(pixels[10 * p + 2 * s] == input, "SAR conditioning changed stride padding");
        }
      }
    }
    if (capture) {
      check(cudaGraphExecDestroy(replay));
      check(cudaGraphDestroy(graph));
    }
  }

  // Compare complex samples with a direct long-double DFT over lengths, taps and layouts.
  template <typename T>
  void compression_cases(cudaStream_t stream) {
    L worst = 0;
    for (const int n : {1, 3, 4, 7, 8}) {
      for (const int extra : {0, 1, 4, 5}) {
        for (const int layout : {0, 1, 2}) {
          for (int norm = 1; norm <= 3; ++norm) {
            for (int taper = 0; taper < 3; ++taper) {
              const int p = 3, k = n + extra;
              Buffer<std::complex<T>> input(3 + n * (p + 2)), output(2 + (p + 2) * (k + 2));
              Buffer<T> taps(1 + 2 * n);
              const std::complex<T> sentinel{T{42}, T{-17}};
              for (std::size_t i = 0; i < output.size; ++i) output[i] = sentinel;
              const auto input_row_stride = layout == 0 ? n : 1;
              const auto input_column_stride = layout == 0 ? 1 : p + 2;
              const auto in = matrix(input, p, n, input_row_stride, input_column_stride, 3);
              const auto row_stride = layout == 0 ? k : layout == 1 ? k + 2 : 1;
              const auto column_stride = layout == 2 ? p + 2 : 1;
              const auto out = matrix(output, p, k, row_stride, column_stride, 2);
              const auto w = curf::make_tensor_descriptor(taps.data,
                                                          std::array<std::int64_t, 1>{n},
                                                          std::array<std::int64_t, 1>{2},
                                                          DLDevice{kDLCUDAManaged, 0},
                                                          sizeof(T));
              for (int pulse = 0; pulse < p; ++pulse) {
                for (int j = 0; j < n; ++j) {
                  input[3 + pulse * input_row_stride + j * input_column_stride] = {
                      static_cast<T>((pulse + 1) * (j - 2) / 7.0),
                      static_cast<T>((j * j - 1) / 11.0)};
                }
              }
              for (int j = 0; j < n; ++j) {
                taps[1 + 2 * j] = static_cast<T>(j == 0 ? -0.25 : 0.2 + 0.3 * j);
              }
              const curf::signal::WindowSpec hann(curf::signal::WindowType::hann);
              const auto submit = [&] {
                if (taper == 1) {
                  curf::signal::sar_range_compress<T>(
                      in.dl_tensor(),
                      w.dl_tensor(),
                      out.dl_tensor(),
                      k,
                      static_cast<curf::signal::FftNormalization>(norm),
                      stream);
                } else if (taper == 2) {
                  curf::signal::sar_range_compress<T>(
                      in.dl_tensor(),
                      out.dl_tensor(),
                      hann,
                      k,
                      static_cast<curf::signal::FftNormalization>(norm),
                      stream);
                } else {
                  curf_error error = CURF_ERROR_INIT;
                  c_success(curf_sar_range_compress(&in.dl_tensor(),
                                                    nullptr,
                                                    &out.dl_tensor(),
                                                    nullptr,
                                                    k,
                                                    norm,
                                                    stream,
                                                    &error),
                            error);
                }
              };
              submit();
              check(cudaStreamSynchronize(stream));
              if (layout == 0 && n == 3 && k == 8 && taper == 1) {
                // Replay an optimized, padded transform with caller-owned strided taps.
                for (std::size_t i = 0; i < output.size; ++i) output[i] = sentinel;
                cudaGraph_t graph{};
                cudaGraphExec_t executable{};
                check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                submit();
                check(cudaStreamEndCapture(stream, &graph));
                require(output[2] == sentinel, "Compact compression capture executed eagerly");
                check(cudaGraphInstantiateWithFlags(&executable, graph, 0));
                input[3] += std::complex<T>{1.5, -0.25};
                check(cudaGraphLaunch(executable, stream));
                check(cudaStreamSynchronize(stream));
                check(cudaGraphExecDestroy(executable));
                check(cudaGraphDestroy(graph));
              }
              std::vector<L> weights(n, 1);
              if (taper == 1) {
                for (int j = 0; j < n; ++j) {
                  weights[j] = taps[1 + 2 * j];
                }
              }
              if (taper == 2 && n > 1) {
                L sum = 0;
                for (int j = 0; j < n; ++j) {
                  weights[j] = (1 - std::cos(2 * pi * j / (n - 1))) / 2;
                  sum += weights[j];
                }
                for (auto& weight : weights) {
                  weight *= n / sum;
                }
              }
              const L scale = norm == 1   ? 1.0L / k
                              : norm == 2 ? 1.0L / std::sqrt(static_cast<L>(k))
                                          : 1.0L;
              for (int pulse = 0; pulse < p; ++pulse) {
                for (int bin = 0; bin < k; ++bin) {
                  Z expected{};
                  L mass = 0;
                  for (int j = 0; j < n; ++j) {
                    const Z sample =
                        wide(input[3 + pulse * input_row_stride + j * input_column_stride]) *
                        weights[j];
                    expected += sample * polar(2 * pi * (j - n / 2) * (bin - (k - 1) / 2.0L) / k);
                    mass += std::abs(sample);
                  }
                  expected *= scale;
                  const L error = std::abs(
                      wide(output[2 + pulse * row_stride + bin * column_stride]) - expected);
                  const L budget =
                      128 * std::numeric_limits<T>::epsilon() * n * std::max<L>(1, mass * scale);
                  require(error <= budget,
                          "Complex range FFT disagreed with independent long-double DFT");
                  worst = std::max(worst, error);
                }
              }
              for (std::size_t i = 0; i < output.size; ++i) {
                bool logical = false;
                for (int pulse = 0; pulse < p; ++pulse)
                  for (int bin = 0; bin < k; ++bin)
                    logical |=
                        i == static_cast<std::size_t>(2 + pulse * row_stride + bin * column_stride);
                require(logical || output[i] == sentinel, "Compression wrote output view padding");
              }
            }
          }
        }
      }
    }
    std::cout << "DFT sample bytes=" << sizeof(T) << " max complex error=" << worst << '\n';
  }

  // Check independent DFT truth for every supported batch rank, including permuted logical axes.
  template <typename T>
  void batched_compression(cudaStream_t stream) {
    for (int rank = 2; rank <= 8; ++rank) {
      for (int n : {3, 4, 7}) {
        const int k = n + 4;
        std::vector<std::int64_t> shape(rank, 1), output_shape;
        shape[rank - 2] = 3;
        if (rank > 2) shape[0] = 2;
        shape.back() = n;
        output_shape = shape;
        output_shape.back() = k;
        const int rows = rank == 2 ? 3 : 6;
        std::vector<std::int64_t> strides(rank), output_strides(rank);
        // Axis zero is contiguous: flattening must follow logical order, not physical row order.
        std::int64_t span = 2, output_span = 3;
        for (int axis = 0; axis < rank; ++axis) {
          strides[axis] = span;
          output_strides[axis] = output_span;
          span *= shape[axis];
          output_span *= output_shape[axis];
        }
        Buffer<std::complex<T>> input(span + 2), output(output_span + 2);
        Buffer<T> taps(n);
        const std::complex<T> sentinel{42, -17};
        for (std::size_t i = 0; i < output.size; ++i) output[i] = sentinel;
        auto address = [rank](int row, int bin, const auto& extents, const auto& steps) {
          std::int64_t offset = 1 + bin * steps.back();
          for (int axis = rank - 2; axis >= 0; --axis) {
            offset += (row % extents[axis]) * steps[axis];
            row /= extents[axis];
          }
          return offset;
        };
        for (int row = 0; row < rows; ++row)
          for (int bin = 0; bin < n; ++bin)
            input[address(row, bin, shape, strides)] = {static_cast<T>((row + 1) * (bin - 2) / 7.0),
                                                        static_cast<T>((bin - row) / 9.0)};
        for (int bin = 0; bin < n; ++bin) taps[bin] = static_cast<T>(0.25 + 0.1 * bin);
        auto in = curf::make_tensor_descriptor(input.data,
                                               shape,
                                               strides,
                                               DLDevice{kDLCUDAManaged, 0},
                                               sizeof(T) * 2);
        auto out = curf::make_tensor_descriptor(output.data,
                                                output_shape,
                                                output_strides,
                                                DLDevice{kDLCUDAManaged, 0},
                                                sizeof(T) * 2);
        const auto window = vector_view(taps, n);
        const auto sizing = curf::signal::sar_range_compress_requirements<T>(in.dl_tensor(), k);
        require(sizing.shape == output_shape && sizing.storage_bytes == rows * k * sizeof(T) * 2,
                "Batched compression sizing lost pulse groups");
        std::vector<bool> written(output.size, false);
        for (int normalization = 1; normalization <= 3; ++normalization) {
          curf::signal::sar_range_compress<T>(
              in.dl_tensor(),
              window.dl_tensor(),
              out.dl_tensor(),
              k,
              static_cast<curf::signal::FftNormalization>(normalization),
              stream);
          check(cudaStreamSynchronize(stream));
          // Reuse the completed signature on its recording stream; each rank/normalization must
          // replay the logical view rather than retaining an eager packing result.
          for (std::size_t i = 0; i < output.size; ++i) output[i] = sentinel;
          cudaGraph_t graph{};
          cudaGraphExec_t executable{};
          check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
          curf::signal::sar_range_compress<T>(
              in.dl_tensor(),
              window.dl_tensor(),
              out.dl_tensor(),
              k,
              static_cast<curf::signal::FftNormalization>(normalization),
              stream);
          check(cudaStreamEndCapture(stream, &graph));
          require(output[1] == sentinel, "Batched compression capture executed eagerly");
          check(cudaGraphInstantiateWithFlags(&executable, graph, 0));
          check(cudaGraphLaunch(executable, stream));
          check(cudaStreamSynchronize(stream));
          check(cudaGraphExecDestroy(executable));
          check(cudaGraphDestroy(graph));
          const L scale = normalization == 1   ? 1.0L / k
                          : normalization == 2 ? 1.0L / std::sqrt(static_cast<L>(k))
                                               : 1;
          for (int row = 0; row < rows; ++row) {
            for (int bin = 0; bin < k; ++bin) {
              Z expected{};
              L mass = 0;
              for (int sample = 0; sample < n; ++sample) {
                const auto value = wide(input[address(row, sample, shape, strides)]) *
                                   static_cast<L>(taps[sample]);
                expected += value * polar(2 * pi * (sample - n / 2) * (bin - (k - 1) / 2.0L) / k);
                mass += std::abs(value);
              }
              const auto location = address(row, bin, output_shape, output_strides);
              written[location] = true;
              require(
                  std::abs(wide(output[location]) - expected * scale) <=
                      128 * std::numeric_limits<T>::epsilon() * n * std::max<L>(1, mass * scale),
                  "Batched compression disagreed with independent DFT");
            }
          }
        }
        for (std::size_t i = 0; i < output.size; ++i)
          require(written[i] || output[i] == sentinel, "Batched compression wrote view padding");
      }
    }
  }

  /// @brief Reject component-aligned complex views before launch, but admit injective holey rows.
  template <typename T>
  void complex_admission(cudaStream_t stream) {
    Buffer<std::complex<T>> samples(8), compressed(4), image(2);
    Buffer<double> positions(6), references(6);
    Buffer<T> phases(2);
    for (int i = 0; i < 8; ++i) samples[i] = {1, 0};
    for (int i = 0; i < 6; ++i) {
      positions[i] = i % 3 == 1 ? 100 : 0;
      references[i] = 0;
    }
    auto input = matrix(samples, 2, 2, 3, 2);
    auto output = matrix(compressed, 2, 2, 2, 1);
    auto pixel = matrix(image, 1, 1, 1, 1);
    const auto pos = matrix(positions, 2, 3, 3, 1), ref = matrix(references, 2, 3, 3, 1);
    const auto phase = vector_view(phases, 2);
    const curf::coordinates::ImageGrid grid(frame(), {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, 1, 1);
    auto bad = input.dl_tensor();
    bad.byte_offset = sizeof(T);
    curf_error error = CURF_ERROR_INIT;
    require(curf_sar_range_compress(&bad,
                                    nullptr,
                                    &output.dl_tensor(),
                                    nullptr,
                                    2,
                                    CURF_FFT_BACKWARD,
                                    stream,
                                    &error) == CURF_ERROR_INVALID_ARGUMENT,
            "Compression accepted component-only complex alignment");
    require(curf_apply_phase(&bad,
                             &phase.dl_tensor(),
                             &output.dl_tensor(),
                             0,
                             CURF_PHASE_ADD,
                             stream,
                             &error) == CURF_ERROR_INVALID_ARGUMENT,
            "Phase application accepted component-only complex alignment");
    require(curf_pga_autofocus(&bad,
                               &output.dl_tensor(),
                               nullptr,
                               nullptr,
                               nullptr,
                               nullptr,
                               1,
                               1,
                               .5,
                               1,
                               10,
                               stream,
                               &error) == CURF_ERROR_INVALID_ARGUMENT,
            "PGA accepted component-only complex alignment");
    require(curf_backproject(&bad,
                             &pos.dl_tensor(),
                             &ref.dl_tensor(),
                             nullptr,
                             &grid.c_record(),
                             &pixel.dl_tensor(),
                             1,
                             -1,
                             1e6,
                             CURF_BACKPROJECTION_BLOCK_TAYLOR_FAST,
                             stream,
                             &error) == CURF_ERROR_INVALID_ARGUMENT,
            "Vectorized formation accepted component-only complex alignment");
    auto bad_pixel = pixel.dl_tensor();
    bad_pixel.byte_offset = sizeof(T);
    curf::signal::BackprojectionAccumulator<T> owner(
        grid,
        curf::signal::BackprojectionBackend::direct_fp64,
        stream);
    require(curf_backprojection_accumulator_copy_image(owner.native_handle(),
                                                       &bad_pixel,
                                                       stream,
                                                       &error) == CURF_ERROR_INVALID_ARGUMENT,
            "Snapshot accepted component-only complex alignment");
    curf::signal::sar_range_compress<T>(input.dl_tensor(), output.dl_tensor(), stream);
    curf::signal::backproject<T, double>(input.dl_tensor(),
                                         pos.dl_tensor(),
                                         ref.dl_tensor(),
                                         grid,
                                         pixel.dl_tensor(),
                                         1,
                                         -.75,
                                         1e6,
                                         curf::signal::BackprojectionBackend::direct_fp64,
                                         stream);
    check(cudaStreamSynchronize(stream));
    require(std::abs(image[0] - std::complex<T>(2, 0)) < 1e-6,
            "Valid injective holey view failed formation");
    require(owner.image_requirements().minimum_alignment == 2 * sizeof(T),
            "Snapshot requirements understate complex alignment");
    const auto sizing = curf::signal::sar_range_compress_requirements<T>(input.dl_tensor());
    require(sizing.minimum_alignment == 2 * sizeof(T),
            "Compression requirements understate complex alignment");
  }

  template <typename T, typename G>
  void exact_target(cudaStream_t stream, int n, int k) {
    constexpr int pulses = 3;
    Buffer<std::complex<T>> raw(pulses * n), profiles(pulses * k), image(7);
    Buffer<G> positions(pulses * 3), references(pulses * 3);
    const double step = static_cast<double>(speed / (2 * k));
    const double first = static_cast<double>(speed / 8);
    for (int p = 0; p < pulses; ++p) {
      positions[p * 3] = 100;
      positions[p * 3 + 1] = 0;
      positions[p * 3 + 2] = 0;
      for (int j = 0; j < n; ++j) {
        const Z value =
            Z(0.7L, -0.2L) * polar(-4 * pi * (first + j * static_cast<L>(step)) / speed);
        raw[p * n + j] = {static_cast<T>(value.real()), static_cast<T>(value.imag())};
      }
    }
    const auto input = matrix(raw, pulses, n, n, 1), compressed = matrix(profiles, pulses, k, k, 1);
    const auto pos = matrix(positions, pulses, 3, 3, 1), ref = matrix(references, pulses, 3, 3, 1);
    const auto out = matrix(image, 1, 7, 7, 1);
    const auto sampling = curf::coordinates::derive_sar_range_sampling(first, step, n, k);
    curf::signal::sar_range_compress<T>(input.dl_tensor(),
                                        compressed.dl_tensor(),
                                        curf::signal::WindowSpec{},
                                        k,
                                        curf::signal::FftNormalization::backward,
                                        stream);
    const curf::coordinates::ImageGrid grid(frame(), {-3, 0, 0}, {0, 1, 0}, {1, 0, 0}, 1, 7);
    curf::signal::backproject<T, G>(compressed.dl_tensor(),
                                    pos.dl_tensor(),
                                    ref.dl_tensor(),
                                    grid,
                                    out.dl_tensor(),
                                    sampling.range_spacing_m,
                                    sampling.range_origin_m,
                                    sampling.phase_reference_frequency_hz,
                                    curf::signal::BackprojectionBackend::direct_fp64,
                                    stream);
    check(cudaStreamSynchronize(stream));
    require(sampling.range_origin_m == -(0.5 * (k - 1) * sampling.range_spacing_m),
            "Derived origin does not center the MatX profile");
    // For even K, linear interpolation averages the responses half a bin
    // either side of the target. For odd K, it lands directly on the target.
    L gain = 0;
    for (int j = 0; j < n; ++j) gain += k % 2 ? 1 : std::cos(pi * (j - n / 2) / k);
    const Z expected = Z(0.7L, -0.2L) * (pulses * gain / k);
    const L error = std::abs(wide(image[2]) - expected);
    const L budget = std::is_same_v<T, double> ? 1e-11L : 2e-5L;
    require(error < budget, "Off-center analytic point target lost complex phase/amplitude");
    require(std::abs(image[2]) > std::abs(image[4]) + 0.2,
            "Input phase sign focused on wrong side");
  }

  template <typename T, typename G>
  void scene_case(cudaStream_t stream, bool ecef) {
    constexpr int pulses = 5, n = 9, k = 17, rows = 4, columns = 5;
    const std::array<double, 3> world =
        ecef ? std::array<double, 3>{6378137, -12345, 54321} : std::array<double, 3>{0, 0, 0};
    Buffer<std::complex<T>> raw(pulses * n), profiles(pulses * k), image(1 + rows * (columns + 2));
    Buffer<G> positions(pulses * 3), references(pulses * 3);
    Buffer<T> weights(pulses);
    const double first = 1.25e9, step = 20e6;
    for (int p = 0; p < pulses; ++p) {
      for (int i = 0; i < 3; ++i) {
        const double local_position = i == 0 ? -20 + 10 * p : i == 1 ? -120 : 90 + 3 * p;
        const double local_reference = i == 0 ? 0.13 * p : i == 1 ? -0.07 * p : 0.02 * p;
        positions[p * 3 + i] = static_cast<G>(world[i] + local_position);
        references[p * 3 + i] = static_cast<G>(world[i] + local_reference);
      }
      weights[p] = static_cast<T>(0.5 + 0.2 * p);
      const std::array<L, 3> pos{positions[p * 3], positions[p * 3 + 1], positions[p * 3 + 2]};
      const std::array<L, 3> ref{references[p * 3], references[p * 3 + 1], references[p * 3 + 2]};
      for (int j = 0; j < n; ++j) {
        Z value{};
        const std::array<std::array<L, 3>, 2> targets{
            {{world[0] + 0.4L, world[1] - 0.2L, world[2] + 0.1L},
             {world[0] - 0.7L, world[1] + 0.4L, world[2]}}};
        for (int target = 0; target < 2; ++target) {
          const L delta = distance(pos, targets[target]) - distance(pos, ref);
          value += (target == 0 ? Z(1, 0.3L) : Z(0.2L, -0.15L)) *
                   polar(-4 * pi * (first + j * static_cast<L>(step)) * delta / speed);
        }
        raw[p * n + j] = {static_cast<T>(value.real()), static_cast<T>(value.imag())};
      }
    }
    auto in = matrix(raw, pulses, n, n, 1), profile = matrix(profiles, pulses, k, k, 1);
    Buffer<std::complex<T>> padded_profiles(2 + pulses * (k + 3));
    Buffer<G> transposed_positions(2 + 3 * (pulses + 1)),
        transposed_references(2 + 3 * (pulses + 1));
    Buffer<T> spaced_weights(1 + 2 * pulses);
    for (int p = 0; p < pulses; ++p) {
      spaced_weights[1 + 2 * p] = weights[p];
      for (int axis = 0; axis < 3; ++axis) {
        transposed_positions[2 + p + axis * (pulses + 1)] = positions[p * 3 + axis];
        transposed_references[2 + p + axis * (pulses + 1)] = references[p * 3 + axis];
      }
    }
    auto pos = matrix(transposed_positions, pulses, 3, 1, pulses + 1, 2);
    auto ref = matrix(transposed_references, pulses, 3, 1, pulses + 1, 2);
    auto out = matrix(image, rows, columns, columns + 2, 1, 1);
    auto w = curf::make_tensor_descriptor(spaced_weights.data,
                                          std::array<std::int64_t, 1>{pulses},
                                          std::array<std::int64_t, 1>{2},
                                          DLDevice{kDLCUDAManaged, 0},
                                          sizeof(T));
    const curf::coordinates::CoordinateFrame declared(
        ecef ? curf::coordinates::CoordinateFrameType::ecef
             : curf::coordinates::CoordinateFrameType::scene_local,
        curf::coordinates::Ellipsoid::wgs84);
    const curf::coordinates::ImageGrid grid(declared,
                                            {world[0] - 1.1, world[1] - 0.9, world[2]},
                                            {0.1, 0.4, 0.01},
                                            {0.45, 0.03, -0.02},
                                            rows,
                                            columns);
    const auto sampling = curf::coordinates::derive_sar_range_sampling(first, step, n, k);
    curf::signal::sar_range_compress<T>(in.dl_tensor(),
                                        profile.dl_tensor(),
                                        curf::signal::WindowSpec{},
                                        k,
                                        curf::signal::FftNormalization::backward,
                                        stream);
    check(cudaStreamSynchronize(stream));
    for (int p = 0; p < pulses; ++p) {
      for (int bin = 0; bin < k; ++bin) {
        padded_profiles[2 + p * (k + 3) + bin] = profiles[p * k + bin];
      }
    }
    const auto strided_profile = matrix(padded_profiles, pulses, k, k + 3, 1, 2);
    auto form = [&] {
      curf::signal::backproject<T, G>(strided_profile.dl_tensor(),
                                      pos.dl_tensor(),
                                      ref.dl_tensor(),
                                      w.dl_tensor(),
                                      grid,
                                      out.dl_tensor(),
                                      sampling.range_spacing_m,
                                      sampling.range_origin_m,
                                      sampling.phase_reference_frequency_hz,
                                      curf::signal::BackprojectionBackend::direct_fp64,
                                      stream);
    };
    form();
    check(cudaStreamSynchronize(stream));
    std::vector<std::complex<T>> eager;
    for (std::size_t i = 0; i < image.size; ++i) {
      eager.push_back(image[i]);
    }
    // Independent DFT, physical forward model and long-double geometric reference.
    std::vector<Z> truth(pulses * k);
    for (int p = 0; p < pulses; ++p) {
      for (int b = 0; b < k; ++b) {
        for (int j = 0; j < n; ++j) {
          truth[p * k + b] += wide(raw[p * n + j]) *
                              polar(2 * pi * (j - n / 2) * (b - (k - 1) / 2.0L) / k) /
                              static_cast<L>(k);
        }
      }
    }
    L worst = 0, worst_budget = 0;
    for (int row = 0; row < rows; ++row) {
      for (int col = 0; col < columns; ++col) {
        std::array<L, 3> point{};
        for (int i = 0; i < 3; ++i) {
          point[i] =
              static_cast<G>(grid.c_record().origin_m[i] + row * grid.c_record().row_step_m[i] +
                             col * grid.c_record().column_step_m[i]);
        }
        Z expected{};
        L budget = 0;
        for (int p = 0; p < pulses; ++p) {
          const std::array<L, 3> antenna{positions[p * 3],
                                         positions[p * 3 + 1],
                                         positions[p * 3 + 2]};
          const std::array<L, 3> reference{references[p * 3],
                                           references[p * 3 + 1],
                                           references[p * 3 + 2]};
          const L delta = distance(antenna, point) - distance(antenna, reference);
          const L u = (delta - sampling.range_origin_m) / sampling.range_spacing_m;
          if (u < 0 || u >= k - 1) {
            continue;
          }
          const int lo = static_cast<int>(std::floor(u)), hi = lo + 1;
          const L a = u - lo;
          expected += static_cast<L>(weights[p]) *
                      ((1 - a) * truth[p * k + lo] + a * truth[p * k + hi]) *
                      polar(4 * pi * sampling.phase_reference_frequency_hz * delta / speed);
          L amplitude = 0, gradient = 0, scale = 1;
          for (int b = 0; b < k; ++b) {
            amplitude = std::max(amplitude, std::abs(truth[p * k + b]));
            if (b + 1 < k) {
              gradient = std::max(gradient, std::abs(truth[p * k + b + 1] - truth[p * k + b]));
            }
          }
          for (int i = 0; i < 3; ++i) {
            scale =
                std::max({scale, std::abs(antenna[i]), std::abs(point[i]), std::abs(reference[i])});
          }
          const L range_error = 64 * std::numeric_limits<G>::epsilon() *
                                (scale + distance(antenna, point) + distance(antenna, reference));
          budget +=
              std::abs(static_cast<L>(weights[p])) *
              (range_error * (gradient / sampling.range_spacing_m +
                              amplitude * 4 * pi * sampling.phase_reference_frequency_hz / speed) +
               128 * n * std::numeric_limits<T>::epsilon() * std::max<L>(1, amplitude));
        }
        const L error = std::abs(wide(image[1 + row * (columns + 2) + col]) - expected);
        require(error <= budget, "SAR image disagreed with independent phase/amplitude reference");
        const L fixture_budget = std::is_same_v<G, float>   ? 1.5e-3L
                                 : std::is_same_v<T, float> ? 2e-6L
                                 : ecef                     ? 2e-8L
                                                            : 1e-11L;
        require(error <= fixture_budget, "SAR fixture exceeded its absolute complex-error budget");
        worst = std::max(worst, error);
        worst_budget = std::max(worst_budget, budget);
      }
    }
    std::cout << "Image sample/geometry bytes=" << sizeof(T) << '/' << sizeof(G) << " ECEF=" << ecef
              << " max complex error=" << worst << " conservative roundoff budget=" << worst_budget
              << '\n';
  }

  template <typename T, typename G>
  void realistic_phase(cudaStream_t stream, bool enforce = true) {
    Buffer<std::complex<T>> profiles(9), image(1);
    Buffer<G> positions(3), references(3);
    for (std::size_t i = 0; i < profiles.size; ++i) {
      profiles[i] = {1, 0};
    }
    const auto in = matrix(profiles, 1, 9, 9, 1), out = matrix(image, 1, 1, 1, 1);
    const auto pos = matrix(positions, 1, 3, 3, 1), ref = matrix(references, 1, 3, 3, 1);
    for (const double standoff : {150., 1000., 10000., 50000.}) {
      L worst = 0;
      for (int trial = 0; trial < 32; ++trial) {
        positions[0] = static_cast<G>(standoff * (0.1 + 0.003 * trial));
        positions[1] = static_cast<G>(standoff);
        positions[2] = static_cast<G>(standoff * 0.5);
        const std::array<double, 3> target{1.234 + trial * 0.37, -2.345 + trial * 0.11, 0.123};
        const curf::coordinates::ImageGrid grid(frame(), target, {0, 1, 0}, {1, 0, 0}, 1, 1);
        curf::signal::backproject<T, G>(in.dl_tensor(),
                                        pos.dl_tensor(),
                                        ref.dl_tensor(),
                                        grid,
                                        out.dl_tensor(),
                                        64,
                                        -256,
                                        9.6e9,
                                        curf::signal::BackprojectionBackend::direct_fp64,
                                        stream);
        check(cudaStreamSynchronize(stream));
        const std::array<L, 3> antenna{positions[0], positions[1], positions[2]}, zero{0, 0, 0};
        const std::array<L, 3> point{static_cast<G>(target[0]),
                                     static_cast<G>(target[1]),
                                     static_cast<G>(target[2])};
        const L delta = distance(antenna, point) - distance(antenna, zero);
        const Z expected = polar(4 * pi * 9.6e9L * delta / speed);
        const L phase_error = std::abs(std::arg(wide(image[0]) * std::conj(expected)));
        require(std::abs(std::abs(wide(image[0])) - 1) < 1e-6L,
                "Carrier restoration changed amplitude");
        require(!enforce || phase_error < (std::is_same_v<G, float>   ? 0.01L
                                           : std::is_same_v<T, float> ? 1e-6L
                                                                      : 2e-8L),
                "Realistic X-band phase budget exceeded");
        worst = std::max(worst, phase_error);
      }
      std::cout << "X-band sample/geometry=" << sizeof(T) << '/' << sizeof(G)
                << " standoff_m=" << standoff << " max_phase_rad=" << worst << '\n';
    }
  }

  // An unset configuration cannot select a backend. Capture must defer execution.
  void endpoints_and_capture(cudaStream_t stream) {
    curf_error error = CURF_ERROR_INIT;
    const curf_backprojection_config empty{};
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
                                        &empty,
                                        stream,
                                        &error) == CURF_ERROR_NOT_SUPPORTED,
            "A zero-initialized formation configuration must be rejected");
    Buffer<std::complex<double>> data(3), image(1);
    Buffer<double> geometry(3);
    const auto input = matrix(data, 1, 3, 3, 1), output = matrix(image, 1, 1, 1, 1);
    const auto points = matrix(geometry, 1, 3, 3, 1);
    const curf::coordinates::ImageGrid grid(frame(), {0, 0, 0}, {0, 1, 0}, {1, 0, 0}, 1, 1);
    c_success(curf_backproject(&input.dl_tensor(),
                               &points.dl_tensor(),
                               &points.dl_tensor(),
                               nullptr,
                               &grid.c_record(),
                               &output.dl_tensor(),
                               1,
                               -1,
                               1,
                               CURF_BACKPROJECTION_DIRECT_FP64,
                               stream,
                               &error),
              error);
    check(cudaStreamSynchronize(stream));
    image[0] = {42, 0};
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    c_success(curf_backproject(&input.dl_tensor(),
                               &points.dl_tensor(),
                               &points.dl_tensor(),
                               nullptr,
                               &grid.c_record(),
                               &output.dl_tensor(),
                               1,
                               -1,
                               1,
                               CURF_BACKPROJECTION_DIRECT_FP64,
                               stream,
                               &error),
              error);
    cudaGraph_t graph{};
    check(cudaStreamEndCapture(stream, &graph));
    std::size_t nodes = 0;
    check(cudaGraphGetNodes(graph, nullptr, &nodes));
    require(nodes > 0 && image[0] == std::complex<double>(42, 0), "Capture executed formation");
    check(cudaGraphDestroy(graph));
  }

  void device_allocations(cudaStream_t stream) {
    struct Allocation {
      void* data = nullptr;

      Allocation() { check(cudaMalloc(&data, 160)); }

      ~Allocation() {
        if (cudaDeviceSynchronize() == cudaSuccess) {
          static_cast<void>(cudaFree(data));
        }
      }
    } allocation;

    auto* samples = static_cast<std::complex<double>*>(allocation.data);
    auto* positions = reinterpret_cast<double*>(samples + 3);
    auto* references = positions + 3;
    auto* pixels = reinterpret_cast<std::complex<double>*>(references + 3);
    const std::array<std::complex<double>, 3> host_samples{{{1, 0}, {3, 0}, {7, 0}}};
    const std::array<double, 3> host_positions{10, 0, 0}, host_references{0, 0, 0};
    check(cudaMemcpyAsync(samples, host_samples.data(), 48, cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(positions, host_positions.data(), 24, cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(references, host_references.data(), 24, cudaMemcpyHostToDevice, stream));
    int ordinal = 0;
    check(cudaGetDevice(&ordinal));
    const DLDevice device{kDLCUDA, ordinal};
    const auto in =
        curf::make_tensor_descriptor(samples, std::array<std::int64_t, 2>{1, 3}, device);
    const auto pos =
        curf::make_tensor_descriptor(positions, std::array<std::int64_t, 2>{1, 3}, device);
    const auto ref =
        curf::make_tensor_descriptor(references, std::array<std::int64_t, 2>{1, 3}, device);
    const auto out =
        curf::make_tensor_descriptor(pixels, std::array<std::int64_t, 2>{1, 4}, device);
    const curf::coordinates::ImageGrid grid(frame(), {0, 0, 0}, {0, 1, 0}, {-1, 0, 0}, 1, 4);
    curf::signal::backproject<double>(in.dl_tensor(),
                                      pos.dl_tensor(),
                                      ref.dl_tensor(),
                                      grid,
                                      out.dl_tensor(),
                                      1,
                                      -1,
                                      static_cast<double>(speed / 4),
                                      curf::signal::BackprojectionBackend::direct_fp64,
                                      stream);
    std::array<std::complex<double>, 4> result{};
    check(cudaMemcpyAsync(result.data(), pixels, 64, cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    for (int i = 0; i < 4; ++i) {
      require(std::abs(result[i] - std::complex<double>(i == 0 ? 3 : 0, 0)) < 1e-12,
              "CUDA allocation differs from native final-bin behavior");
    }
  }

  void stream_contract(cudaStream_t stream, bool inject_capture_error = true) {
    float* pinned = nullptr;
    check(cudaMallocHost(reinterpret_cast<void**>(&pinned), 4 * sizeof(float)));
    for (int i = 0; i < 4; ++i) {
      pinned[i] = 42;
    }
    const auto output = curf::make_tensor_descriptor(pinned,
                                                     std::array<std::int64_t, 1>{4},
                                                     DLDevice{kDLCUDAHost, 0});
    curf_error error = CURF_ERROR_INIT;
    const auto result = curf_generate_window(&output.dl_tensor(), nullptr, stream, &error);
    bool unchanged = true;
    for (int i = 0; i < 4; ++i) {
      unchanged &= pinned[i] == 42;
    }
    check(cudaFreeHost(pinned));
    require(result == CURF_ERROR_NOT_SUPPORTED && unchanged,
            "Pinned window output was written outside stream ordering");
    Buffer<std::complex<double>> data(3), image(1);
    Buffer<double> points(3);
    data[1] = {1, 0};
    const auto in = matrix(data, 1, 3, 3, 1), out = matrix(image, 1, 1, 1, 1),
               pos = matrix(points, 1, 3, 3, 1);
    const curf::coordinates::ImageGrid grid(frame(), {0, 0, 0}, {0, 1, 0}, {1, 0, 0}, 1, 1);
    if (inject_capture_error) {
      // An implicit legacy launch is forbidden while another stream is being captured.
      check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal));
      const auto status = curf_backproject(&in.dl_tensor(),
                                           &pos.dl_tensor(),
                                           &pos.dl_tensor(),
                                           nullptr,
                                           &grid.c_record(),
                                           &out.dl_tensor(),
                                           1,
                                           -1,
                                           1,
                                           CURF_BACKPROJECTION_DIRECT_FP64,
                                           nullptr,
                                           &error);
      cudaGraph_t graph{};
      const auto end = cudaStreamEndCapture(cudaStreamPerThread, &graph);
      if (graph) {
        check(cudaGraphDestroy(graph));
      }
      require(status == CURF_ERROR_CUDA && end != cudaSuccess,
              "Explicit stream zero lost legacy semantics");
      static_cast<void>(cudaGetLastError());
    }
    curf::signal::backproject<double>(in.dl_tensor(),
                                      pos.dl_tensor(),
                                      pos.dl_tensor(),
                                      grid,
                                      out.dl_tensor(),
                                      1,
                                      -1,
                                      1,
                                      curf::signal::BackprojectionBackend::direct_fp64,
                                      nullptr);
    check(cudaStreamSynchronize(nullptr));
    require(std::abs(image[0] - 1.0) < 1e-12, "Legacy stream result");
  }

  struct StreamGate {
    std::atomic<bool> released{false};
  };

  void CUDART_CB await_release(void* pointer) {
    auto& gate = *static_cast<StreamGate*>(pointer);
    while (!gate.released.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
  }

  template <typename Function>
  void require_async(cudaStream_t stream, Function call, bool warmed = true) {
    StreamGate gate;
    std::mutex mutex;
    std::condition_variable changed;
    bool returned = false;
    std::exception_ptr failure;
    check(cudaLaunchHostFunc(stream, await_release, &gate));
    std::thread worker([&] {
      try {
        call();
      } catch (...) {
        failure = std::current_exception();
      }
      {
        std::lock_guard lock(mutex);
        returned = true;
      }
      changed.notify_one();
    });
    bool enqueued = false;
    {
      std::unique_lock lock(mutex);
      enqueued = changed.wait_for(lock, std::chrono::seconds(2), [&] { return returned; });
    }
    gate.released.store(true, std::memory_order_release);
    worker.join();
    check(cudaStreamSynchronize(stream));
    if (failure) {
      std::rethrow_exception(failure);
    }
    if (warmed) require(enqueued, "Warm submission waited for completion on the host");
  }

  void pipelined_resources(cudaStream_t stream, bool enforce_async) {
    struct Job {
      int n;
      Buffer<std::complex<float>> input, output;
      Buffer<float> coefficients;

      explicit Job(int length) : n(length), input(2 * n), output(2 * n), coefficients(n) {
        for (int i = 0; i < 2 * n; ++i) input[i] = central_bin_spectrum(i % n, n, 2);
      }
    };

    std::vector<std::unique_ptr<Job>> jobs;
    for (int n = 8; n < 32; ++n) jobs.push_back(std::make_unique<Job>(n));
    const curf::signal::WindowSpec spec(curf::signal::WindowType::hann);
    auto windows = [&] {
      for (auto& job : jobs) {
        const auto w = vector_view(job->coefficients, job->n);
        curf::signal::generate_window<float>(w.dl_tensor(), spec, stream);
      }
    };
    const auto warm = vector_view(jobs.front()->coefficients, jobs.front()->n);
    curf::signal::generate_window<float>(warm.dl_tensor(), spec, stream);
    check(cudaStreamSynchronize(stream));
    if (enforce_async)
      require_async(stream, windows);
    else
      windows();
    Stream consumer;
    cudaEvent_t ready{};
    check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    check(cudaEventRecord(ready, stream));
    check(cudaStreamWaitEvent(consumer.value, ready, 0));
    for (int i = 0; i < 16; ++i) {
      auto& job = *jobs[i];
      const auto a = matrix(job.input, 2, job.n, job.n, 1),
                 b = matrix(job.output, 2, job.n, job.n, 1),
                 w = vector_view(job.coefficients, job.n);
      curf::signal::sar_range_compress<float>(a.dl_tensor(),
                                              w.dl_tensor(),
                                              b.dl_tensor(),
                                              job.n,
                                              curf::signal::FftNormalization::backward,
                                              consumer.value);
      check(cudaStreamSynchronize(consumer.value));
    }
    // First-use backend planning may wait internally; admission must still succeed
    // when every retained signature is pending behind the gate.
    auto fft_jobs = [&] {
      for (auto& job : jobs) {
        const auto a = matrix(job->input, 2, job->n, job->n, 1),
                   b = matrix(job->output, 2, job->n, job->n, 1),
                   w = vector_view(job->coefficients, job->n);
        curf::signal::sar_range_compress<float>(a.dl_tensor(),
                                                w.dl_tensor(),
                                                b.dl_tensor(),
                                                job->n,
                                                curf::signal::FftNormalization::backward,
                                                consumer.value);
      }
    };
    if (enforce_async)
      require_async(consumer.value, fft_jobs, false);
    else
      fft_jobs();
    check(cudaStreamSynchronize(consumer.value));
    check(cudaEventDestroy(ready));
    for (auto& job : jobs) {
      double sum = 0;
      for (int i = 0; i < job->n; ++i) sum += job->coefficients[i];
      require(std::abs(sum - job->n) < 1e-5 &&
                  std::abs(job->output[job->n / 2] - std::complex<float>{2, 0}) < 1e-5F,
              "Pipelined window/FFT signatures changed values");
    }
  }

  void cached_resources(cudaStream_t stream, bool enforce_async = true) {
    Buffer<std::complex<float>> input(64), output(64);
    Buffer<float> taps(16);
    const auto in = matrix(input, 4, 16, 16, 1), out = matrix(output, 4, 16, 16, 1),
               win = vector_view(taps, 16);
    const curf::signal::WindowSpec spec(curf::signal::WindowType::hann);
    for (int i = 0; i < 64; ++i) input[i] = central_bin_spectrum(i % 16, 16, 1);
    auto compress = [&] {
      curf::signal::sar_range_compress<float>(in.dl_tensor(), out.dl_tensor(), stream);
    };
    auto window = [&] { curf::signal::generate_window<float>(win.dl_tensor(), spec, stream); };
    compress();
    window();
    check(cudaStreamSynchronize(stream));
    if (enforce_async) {
      require_async(stream, compress);
      require_async(stream, window);
    }
    for (int p = 0; p < 4; ++p) {
      require(std::abs(output[p * 16 + 8] - std::complex<float>(1, 0)) < 1e-6f,
              "Cached compression result");
    }
    // More signatures than retained slots exercise completed eviction and plan rebuilding.
    for (int n = 3; n < 24; ++n) {
      Buffer<std::complex<float>> values(2 * n), result(2 * n);
      Buffer<float> coefficients(n);
      const auto a = matrix(values, 2, n, n, 1), b = matrix(result, 2, n, n, 1),
                 w = vector_view(coefficients, n);
      for (int i = 0; i < 2 * n; ++i) values[i] = central_bin_spectrum(i % n, n, 2);
      curf::signal::sar_range_compress<float>(a.dl_tensor(),
                                              b.dl_tensor(),
                                              spec,
                                              n,
                                              curf::signal::FftNormalization::backward,
                                              stream);
      curf::signal::generate_window<float>(w.dl_tensor(), spec, stream);
      check(cudaStreamSynchronize(stream));
      require(std::abs(result[n / 2] - std::complex<float>(2, 0)) < 1e-5f,
              "Evicted FFT/window signature changed scale");
    }

    struct ConcurrentCase {
      Stream stream;
      Buffer<std::complex<float>> input{5 * 3 * 17}, output{3 * 17}, image{4};
      Buffer<double> geometry{9};

      explicit ConcurrentCase(int owner) {
        for (std::size_t i = 0; i < input.size; ++i)
          input[i] = {static_cast<float>(owner + 1 + i / (3 * 17)), 0};
      }
    };

    std::array<std::unique_ptr<ConcurrentCase>, 4> cases;
    for (int t = 0; t < 4; ++t) cases[t] = std::make_unique<ConcurrentCase>(t);
    std::array<std::exception_ptr, 4> failures{};
    std::array<std::thread, 4> workers;
    for (int t = 0; t < 4; ++t)
      workers[t] = std::thread([&, t] {
        try {
          auto& value = *cases[t];
          const auto b = matrix(value.output, 3, 17, 17, 1), g = matrix(value.geometry, 3, 3, 3, 1),
                     o = matrix(value.image, 2, 2, 2, 1);
          const curf::coordinates::ImageGrid grid(frame(), {0, 0, 0}, {0, 1, 0}, {1, 0, 0}, 2, 2);
          for (int iteration = 0; iteration < 5; ++iteration) {
            const auto a = matrix(value.input, 3, 17, 17, 1, iteration * 3 * 17);
            curf::signal::sar_range_compress<float>(a.dl_tensor(),
                                                    b.dl_tensor(),
                                                    spec,
                                                    17,
                                                    curf::signal::FftNormalization::backward,
                                                    value.stream.value);
            curf::signal::backproject<float, double>(
                b.dl_tensor(),
                g.dl_tensor(),
                g.dl_tensor(),
                grid,
                o.dl_tensor(),
                1,
                -8,
                1,
                curf::signal::BackprojectionBackend::direct_fp64,
                value.stream.value);
          }
          check(cudaStreamSynchronize(value.stream.value));
        } catch (...) {
          failures[t] = std::current_exception();
        }
      });
    for (auto& worker : workers) worker.join();
    for (auto& failure : failures)
      if (failure) std::rethrow_exception(failure);
    for (int t = 0; t < 4; ++t) {
      const float amplitude = static_cast<float>(t + 5);
      require(std::abs(cases[t]->output[8] - std::complex<float>(amplitude, 0)) < 1e-5f,
              "Concurrent FFT corrupted a plan/work area");
      require(std::abs(cases[t]->image[0] - std::complex<float>(3 * amplitude, 0)) < 1e-4f,
              "Concurrent formation changed image");
    }
  }

  void rejected_inputs(cudaStream_t stream) {
    Buffer<std::complex<float>> raw(6), output(6);
    Buffer<float> geometry(6);
    auto input = matrix(raw, 2, 3, 3, 1), out = matrix(output, 2, 3, 3, 1),
         g = matrix(geometry, 2, 3, 3, 1);
    const curf::coordinates::ImageGrid grid(frame(), {0, 0, 0}, {0, 1, 0}, {1, 0, 0}, 2, 3);
    curf_error error = CURF_ERROR_INIT;
    for (std::size_t i = 0; i < output.size; ++i) {
      output[i] = {42, 0};
    }
    DLTensor bad = input.dl_tensor();
    bad.dtype.bits = 128;
    require(
        curf_sar_range_compress(&bad, nullptr, &out.dl_tensor(), nullptr, 0, 1, stream, &error) ==
            CURF_ERROR_INVALID_ARGUMENT,
        "Mixed sample dtypes accepted");
    require(curf_backproject(&bad,
                             &g.dl_tensor(),
                             &g.dl_tensor(),
                             nullptr,
                             &grid.c_record(),
                             &out.dl_tensor(),
                             1,
                             0,
                             1,
                             CURF_BACKPROJECTION_DIRECT_FP64,
                             stream,
                             &error) == CURF_ERROR_INVALID_ARGUMENT,
            "Double sample / float geometry accepted");
    bool refused = false;
    try {
      curf::signal::sar_range_compress<double>(input.dl_tensor(), out.dl_tensor(), stream);
    } catch (const curf::Error& failure) {
      refused = failure.status() == CURF_ERROR_INVALID_ARGUMENT &&
                failure.diagnostic().message[0] != '\0';
    }
    require(refused, "C++ explicit precision check missing");
    DLTensor reverse = input.dl_tensor();
    std::int64_t strides[]{3, -1};
    reverse.strides = strides;
    require(curf_sar_range_compress(&reverse,
                                    nullptr,
                                    &out.dl_tensor(),
                                    nullptr,
                                    0,
                                    1,
                                    stream,
                                    &error) == CURF_ERROR_INVALID_ARGUMENT,
            "Negative execution strides accepted");
    require(curf_sar_range_compress(&input.dl_tensor(),
                                    nullptr,
                                    &out.dl_tensor(),
                                    nullptr,
                                    0,
                                    99,
                                    stream,
                                    &error) == CURF_ERROR_INVALID_ARGUMENT,
            "Unknown normalization accepted");
    require(curf_backproject(&input.dl_tensor(),
                             &g.dl_tensor(),
                             &g.dl_tensor(),
                             nullptr,
                             &grid.c_record(),
                             &out.dl_tensor(),
                             1e-320,
                             0,
                             1,
                             CURF_BACKPROJECTION_DIRECT_FP64,
                             stream,
                             &error) == CURF_ERROR_INVALID_ARGUMENT,
            "Native reciprocal spacing overflow was accepted");
    check(cudaStreamSynchronize(stream));
    for (std::size_t i = 0; i < output.size; ++i) {
      require(output[i] == std::complex<float>(42, 0), "Rejected input changed image");
    }
  }

  // Check public sizing and coefficient behavior before numerical composition.
  void requirements_and_windows() {
    std::int64_t input_shape[]{3, 7};
    DLTensor metadata{};
    metadata.ndim = 2;
    metadata.shape = input_shape;
    metadata.dtype = {kDLComplex, 64, 1};
    curf_tensor_requirements requirements{};
    curf_error error = CURF_ERROR_INIT;
    c_success(
        curf_sar_range_compress_requirements(&metadata, &requirements, nullptr, 0, 11, &error),
        error);
    require(requirements.ndim == 2 && requirements.storage_bytes == 3 * 11 * 8 &&
                requirements.minimum_alignment == 8,
            "Compression requirements");
    std::int64_t shape[3]{-1, -1, 99};
    c_success(curf_sar_range_compress_requirements(&metadata, &requirements, shape, 3, 11, &error),
              error);
    require(shape[0] == 3 && shape[1] == 11 && shape[2] == 99, "Two-pass shape query");
    std::int64_t point_shape[3]{2, 3, 3};
    DLTensor points{};
    points.ndim = 3;
    points.shape = point_shape;
    points.dtype = {kDLFloat, 64, 1};
    const auto point_image = curf::signal::backproject_requirements<float, double>(points);
    require(point_image.shape == std::vector<std::int64_t>{2, 3} &&
                point_image.storage_bytes == 48 && point_image.minimum_alignment == 8,
            "Explicit-point image requirements are missing or misaligned");
    point_shape[2] = 2;
    const auto before = requirements;
    require(curf_backproject_points_requirements(&points,
                                                 &requirements,
                                                 nullptr,
                                                 0,
                                                 CURF_PRECISION_FLOAT32,
                                                 &error) == CURF_ERROR_INVALID_ARGUMENT &&
                std::memcmp(&before, &requirements, sizeof(before)) == 0,
            "Invalid point metadata published partial image requirements");
    const auto owned = curf::signal::sar_range_compress_requirements<float>(metadata, 11);
    require(owned.shape == std::vector<std::int64_t>{3, 11} && owned.storage_bytes == 264,
            "C++ requirements query");
    const curf::coordinates::ImageGrid image_grid(frame(), {0, 0, 0}, {0, 1, 0}, {1, 0, 0}, 3, 4);
    const auto image_size = curf::signal::backproject_requirements<double>(image_grid);
    require(image_size.shape == std::vector<std::int64_t>{3, 4} &&
                image_size.storage_bytes == 192 && image_size.dtype.bits == 128,
            "C++ image requirements query");
    const auto previous = requirements;
    require(curf_sar_range_compress_requirements(&metadata, &requirements, shape, 3, 2, &error) ==
                    CURF_ERROR_INVALID_ARGUMENT &&
                requirements.storage_bytes == previous.storage_bytes && shape[0] == 3,
            "Invalid query changed outputs");
    for (std::uint32_t family = 1; family <= 10; ++family) {
      std::array<double, 17> data{};
      const std::array<std::int64_t, 1> axes{17};
      auto output = curf::make_tensor_descriptor(data.data(), axes, DLDevice{kDLCPU, 0});
      const curf::signal::WindowSpec window(static_cast<curf::signal::WindowType>(family));
      curf::signal::generate_window<double>(output.dl_tensor(),
                                            window,
                                            curf::signal::host_execution{});
      double sum = 0;
      for (int i = 0; i < 17; ++i) {
        require(std::isfinite(data[i]) && std::abs(data[i] - data[16 - i]) < 1e-12,
                "Window symmetry");
        sum += data[i];
      }
      require(std::abs(sum - 17) < 1e-11, "Generated coherent window scale");
    }
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    std::cout << std::unitbuf;
    int devices = 0;
    check(cudaGetDeviceCount(&devices));
    require(devices > 0, "GPU required");
    Stream stream;
    if (argc == 2 && std::string_view(argv[1]) == "--accuracy-report") {
      realistic_phase<float, float>(stream.value, false);
      realistic_phase<float, double>(stream.value, false);
      realistic_phase<double, double>(stream.value, false);
      return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--range-compression-only") {
      compression_cases<float>(stream.value);
      compression_cases<double>(stream.value);
      return 0;
    }
    requirements_and_windows();
    const bool capture = !(argc == 2 && std::string_view(argv[1]) == "--memory-tools");
    slant_plane_conditioning<float>(stream.value, capture);
    slant_plane_conditioning<double>(stream.value, capture);
    rejected_inputs(stream.value);
    stream_contract(stream.value, !(argc == 2 && std::string_view(argv[1]) == "--memory-tools"));
    pipelined_resources(stream.value,
                        !(argc == 2 && std::string_view(argv[1]) == "--memory-tools"));
    cached_resources(stream.value, !(argc == 2 && std::string_view(argv[1]) == "--memory-tools"));
    std::cout << "Resource cache numerical/concurrency checks passed\n";
    compression_cases<float>(stream.value);
    compression_cases<double>(stream.value);
    complex_admission<float>(stream.value);
    complex_admission<double>(stream.value);
    batched_compression<float>(stream.value);
    batched_compression<double>(stream.value);
    for (auto [n, k] : {std::pair{8, 9}, std::pair{7, 17}, std::pair{8, 16}, std::pair{7, 18}}) {
      exact_target<float, float>(stream.value, n, k);
      exact_target<float, double>(stream.value, n, k);
      exact_target<double, double>(stream.value, n, k);
    }
    scene_case<float, float>(stream.value, false);
    scene_case<float, double>(stream.value, false);
    scene_case<double, double>(stream.value, false);
    scene_case<float, double>(stream.value, true);
    scene_case<double, double>(stream.value, true);
    realistic_phase<float, float>(stream.value);
    realistic_phase<float, double>(stream.value);
    realistic_phase<double, double>(stream.value);
    endpoints_and_capture(stream.value);
    device_allocations(stream.value);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
