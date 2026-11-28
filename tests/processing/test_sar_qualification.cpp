// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <optional>
#include <string_view>
#include <type_traits>
#include <vector>

#include "curf/curf.hpp"
#include "tests/processing/sar_test_support.hpp"
#include "tests/processing/window_reference.hpp"

namespace {
  using curf_test::Buffer;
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

  struct DriverContexts {
    std::array<CUcontext, 2> values{};

    DriverContexts() {
      CUcontext previous = nullptr;
      require(cuCtxGetCurrent(&previous) == CUDA_SUCCESS, "Cannot query current context");
      CUdevice device = 0;
      require(cuCtxGetDevice(&device) == CUDA_SUCCESS, "Cannot query CUDA device");
      for (auto& context : values)
        require(cuCtxCreate(&context, nullptr, 0, device) == CUDA_SUCCESS,
                "Cannot create test context");
      require(cuCtxSetCurrent(previous) == CUDA_SUCCESS, "Cannot restore CUDA context");
    }

    ~DriverContexts() {
      for (auto context : values) static_cast<void>(cuCtxDestroy(context));
    }
  };

  // Exercise the same window/FFT signatures in distinct CUDA contexts on one device.
  void context_isolation(const DriverContexts& contexts) {
    for (auto context : contexts.values) {
      require(cuCtxPushCurrent(context) == CUDA_SUCCESS, "Cannot enter test context");
      {
        Stream stream;
        Buffer<std::complex<float>> input(8), output(8);
        Buffer<float> coefficients(8);
        for (int i = 0; i < 8; ++i) input[i] = curf_test::central_bin_spectrum(i, 8, 2);
        const auto a = matrix(input, 1, 8, 8, 1), b = matrix(output, 1, 8, 8, 1),
                   w = vector_view(coefficients, 8);
        for (const auto family :
             {curf::signal::WindowType::chebyshev, curf::signal::WindowType::hann}) {
          const curf::signal::WindowSpec spec(family, 60);
          curf::signal::generate_window<float>(w.dl_tensor(), spec, stream.value);
          curf::signal::sar_range_compress<float>(a.dl_tensor(),
                                                  w.dl_tensor(),
                                                  b.dl_tensor(),
                                                  8,
                                                  curf::signal::FftNormalization::backward,
                                                  stream.value);
          check(cudaStreamSynchronize(stream.value));
          require(std::abs(output[4] - std::complex<float>{2, 0}) < 1e-5F,
                  "FFT/window state crossed CUDA contexts");
        }
      }
      CUcontext popped = nullptr;
      require(cuCtxPopCurrent(&popped) == CUDA_SUCCESS, "Cannot restore parent context");
    }
  }

  void window_control_boundaries(cudaStream_t stream) {
    std::array<double, 17> actual{}, expected{};
    Buffer<double> device(actual.size());
    std::int64_t length = actual.size();
    const DLTensor cpu{actual.data(), {kDLCPU, 0}, 1, {kDLFloat, 64, 1}, &length, nullptr, 0};
    const DLTensor
        reference{expected.data(), {kDLCPU, 0}, 1, {kDLFloat, 64, 1}, &length, nullptr, 0};
    const DLTensor gpu{device.data, {kDLCUDAManaged, 0}, 1, {kDLFloat, 64, 1}, &length, nullptr, 0};
    curf_window_spec raw = CURF_WINDOW_DEFAULTS;
    raw.type = CURF_WINDOW_KAISER;
    raw.normalization = CURF_WINDOW_NORMALIZATION_NONE;
    constexpr std::array attenuations{21.0, 35.0, 50.0, 80.0};
    const std::array beta{0.0,
                          0.5842 * std::pow(14.0, 0.4) + 0.07886 * 14.0,
                          0.5842 * std::pow(29.0, 0.4) + 0.07886 * 29.0,
                          0.1102 * (80.0 - 8.7)};
    for (std::size_t i = 0; i < attenuations.size(); ++i) {
      raw.sidelobe_attenuation_db = attenuations[i];
      curf_window_spec explicit_beta = raw;
      explicit_beta.has_kaiser_beta = 1;
      explicit_beta.kaiser_beta = beta[i];
      require(curf_generate_window_host(&reference, &explicit_beta, nullptr) == CURF_SUCCESS &&
                  curf_generate_window_host(&cpu, &raw, nullptr) == CURF_SUCCESS &&
                  curf_generate_window(&gpu, &raw, stream, nullptr) == CURF_SUCCESS,
              "Kaiser attenuation mode failed");
      check(cudaStreamSynchronize(stream));
      for (std::size_t j = 0; j < actual.size(); ++j)
        require(std::abs(actual[j] - expected[j]) <= 3e-12 &&
                    std::abs(device.data[j] - expected[j]) <= 3e-12,
                "Kaiser attenuation branch differs from explicit beta");
    }

    for (length = 3; length <= 6; ++length) {
      curf_window_spec raw_cosine = CURF_WINDOW_DEFAULTS;
      raw_cosine.type = CURF_WINDOW_FLAT_TOP;
      raw_cosine.normalization = CURF_WINDOW_NORMALIZATION_NONE;
      require(curf_generate_window_host(&reference, &raw_cosine, nullptr) == CURF_SUCCESS,
              "Raw cosine window generation failed");
      double sum = 0;
      for (std::int64_t i = 0; i < length; ++i) sum += expected[i];
      raw_cosine.normalization = CURF_WINDOW_NORMALIZATION_COHERENT_GAIN;
      require(curf_generate_window_host(&cpu, &raw_cosine, nullptr) == CURF_SUCCESS &&
                  curf_generate_window(&gpu, &raw_cosine, stream, nullptr) == CURF_SUCCESS,
              "Short cosine window normalization failed");
      check(cudaStreamSynchronize(stream));
      for (std::int64_t i = 0; i < length; ++i) {
        const double normalized = expected[i] / (sum / length);
        require(std::abs(actual[i] - normalized) < 3e-12 &&
                    std::abs(device.data[i] - normalized) < 3e-12,
                "Short cosine coherent gain differs from the direct sum");
      }
    }

    const auto reject = [&](const curf_window_spec& spec) {
      require(curf_generate_window_host(&cpu, &spec, nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                  curf_generate_window(&gpu, &spec, stream, nullptr) == CURF_ERROR_INVALID_ARGUMENT,
              "Host or CUDA window accepted an invalid control");
    };
    for (const double control :
         {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
      curf_window_spec spec = raw;
      spec.sidelobe_attenuation_db = control;
      reject(spec);
      spec.has_kaiser_beta = 1;
      spec.kaiser_beta = control;
      reject(spec);
      spec.type = CURF_WINDOW_TUKEY;
      spec.tukey_alpha = control;
      reject(spec);
    }

    length = 2;
    curf_window_spec zero_mean = CURF_WINDOW_DEFAULTS;
    zero_mean.normalization = CURF_WINDOW_NORMALIZATION_COHERENT_GAIN;
    zero_mean.type = CURF_WINDOW_HANN;
    reject(zero_mean);
    zero_mean.type = CURF_WINDOW_TUKEY;
    zero_mean.tukey_alpha = 1;
    reject(zero_mean);
  }

  // Compare every host window family with independently generated coefficients.
  void window_values() {
    for (int family = 1; family <= 10; ++family) {
      std::array<double, 17> output{};
      const auto view = curf::make_tensor_descriptor(output.data(),
                                                     std::array<std::int64_t, 1>{17},
                                                     DLDevice{kDLCPU, 0});
      const curf::signal::WindowSpec spec(static_cast<curf::signal::WindowType>(family),
                                          family == 7 ? 60 : 40,
                                          family == 6 ? std::optional<double>(6) : std::nullopt,
                                          4,
                                          0.5);
      curf::signal::generate_window<double>(view.dl_tensor(), spec, curf::signal::host_execution{});
      for (int i = 0; i < 17; ++i) {
        require(std::abs(output[i] - curf_test::window_reference[family - 1][i]) < 2e-12,
                "Window coefficients disagree with independent SciPy values");
      }
    }
  }

  // Check raw/normalized CPU and strided GPU windows over independent parameter fixtures.
  template <typename T>
  void window_domains(cudaStream_t stream) {
    for (const auto& fixture : curf_test::window_domain_reference) {
      const curf::signal::WindowSpec original(static_cast<curf::signal::WindowType>(fixture.family),
                                              fixture.attenuation,
                                              fixture.beta,
                                              fixture.nbar,
                                              fixture.alpha,
                                              fixture.normalized
                                                  ? curf::signal::WindowNormalization::coherent_gain
                                                  : curf::signal::WindowNormalization::none);
      const curf::signal::WindowSpec spec(original.c_record());
      require(spec.type() == original.type() && spec.normalization() == original.normalization() &&
                  spec.kaiser_beta() == original.kaiser_beta() &&
                  spec.taylor_nbar() == original.taylor_nbar() &&
                  spec.tukey_alpha() == original.tukey_alpha(),
              "Window C record round trip changed controls");
      std::array<T, 17> host{};
      Buffer<T> device(3 * fixture.length);
      const auto cpu = curf::make_tensor_descriptor(host.data(),
                                                    std::array<std::int64_t, 1>{fixture.length},
                                                    DLDevice{kDLCPU, 0});
      const auto gpu = curf::make_tensor_descriptor(device.data,
                                                    std::array<std::int64_t, 1>{fixture.length},
                                                    std::array<std::int64_t, 1>{3},
                                                    DLDevice{kDLCUDAManaged, 0});
      curf::signal::generate_window<T>(cpu.dl_tensor(), spec, curf::signal::host_execution{});
      curf::signal::generate_window<T>(gpu.dl_tensor(), spec, stream);
      check(cudaStreamSynchronize(stream));
      for (int i = 0; i < fixture.length; ++i) {
        const auto expected = static_cast<T>(fixture.values[i]);
        const double relative = std::is_same_v<T, float> ? 3e-6 : 3e-12;
        const double absolute = fixture.family == 6 ? 0 : relative / 10;
        const double budget = absolute + relative * std::abs(static_cast<double>(expected)) +
                              8 * static_cast<double>(std::numeric_limits<T>::denorm_min());
        if (!std::isfinite(host[i]) || !std::isfinite(device[3 * i]) ||
            std::abs(static_cast<double>(host[i]) - expected) > budget ||
            std::abs(static_cast<double>(device[3 * i]) - expected) > budget) {
          std::cerr << "Window domain family=" << fixture.family << " N=" << fixture.length
                    << " beta=" << fixture.beta << " normalized=" << fixture.normalized
                    << " index=" << i << " actual=" << host[i] << " expected=" << expected << '\n';
          require(false, "Window domain differs from independent reference");
        }
        require(device[3 * i + 1] == T{} && device[3 * i + 2] == T{},
                "Strided window touched padding");
      }
    }
  }

  // Compare an off-grid point target with independent physical aperture and resolution theory.
  void aperture_focus(cudaStream_t stream, bool hann, curf::signal::BackprojectionBackend backend) {
    constexpr int pulses = 256, n = 128, k = 2049, side = 129;
    constexpr double range = 10000, aperture = 400, frequency = 9.6e9, bandwidth = 200e6;
    const double step = bandwidth / (n - 1), first = frequency - (n / 2) * step;
    const double range_resolution = static_cast<double>(speed) / (2 * bandwidth);
    const double azimuth_resolution =
        static_cast<double>(speed) * range / (2 * frequency * aperture);
    const double dx = azimuth_resolution / 8, dy = range_resolution / 8;
    const std::array<L, 3> target{0.111L, 0.137L, 0};
    const Z amplitude(0.7L, -0.2L);
    Buffer<std::complex<float>> raw(pulses * n), profiles(pulses * k), image(side * side);
    Buffer<double> positions(pulses * 3), references(pulses * 3);
    Buffer<float> weights(pulses);
    std::vector<L> azimuth_taps(pulses, 1), range_taps(n, 1);
    if (hann) {
      for (int p = 0; p < pulses; ++p) {
        azimuth_taps[p] = (1 - std::cos(2 * pi * p / (pulses - 1))) * pulses / (pulses - 1);
      }
      for (int j = 0; j < n; ++j) {
        range_taps[j] = (1 - std::cos(2 * pi * j / (n - 1))) * n / (n - 1);
      }
    }
    for (int p = 0; p < pulses; ++p) {
      positions[p * 3] = -aperture / 2 + aperture * p / (pulses - 1);
      positions[p * 3 + 1] = range;
      weights[p] = static_cast<float>(azimuth_taps[p]);
      const std::array<L, 3> antenna{positions[p * 3], positions[p * 3 + 1], 0}, zero{0, 0, 0};
      const L delta = distance(antenna, target) - distance(antenna, zero);
      for (int j = 0; j < n; ++j) {
        const Z value =
            amplitude * polar(-4 * pi * (first + static_cast<L>(j) * step) * delta / speed);
        raw[p * n + j] = {static_cast<float>(value.real()), static_cast<float>(value.imag())};
      }
    }
    const auto a = matrix(raw, pulses, n, n, 1), b = matrix(profiles, pulses, k, k, 1);
    const auto pos = matrix(positions, pulses, 3, 3, 1), ref = matrix(references, pulses, 3, 3, 1);
    const auto out = matrix(image, side, side, side, 1), w = vector_view(weights, pulses);
    const curf::coordinates::ImageGrid grid(frame(),
                                            {-64 * dx, -64 * dy, 0},
                                            {0, dy, 0},
                                            {dx, 0, 0},
                                            side,
                                            side);
    const auto sampling = curf::coordinates::derive_sar_range_sampling(first, step, n, k);
    const curf::signal::WindowSpec window(hann ? curf::signal::WindowType::hann
                                               : curf::signal::WindowType::none);
    curf::signal::sar_range_compress<float>(a.dl_tensor(),
                                            b.dl_tensor(),
                                            window,
                                            k,
                                            curf::signal::FftNormalization::backward,
                                            stream);
    curf::signal::backproject<float, double>(b.dl_tensor(),
                                             pos.dl_tensor(),
                                             ref.dl_tensor(),
                                             w.dl_tensor(),
                                             grid,
                                             out.dl_tensor(),
                                             sampling.range_spacing_m,
                                             sampling.range_origin_m,
                                             sampling.phase_reference_frequency_hz,
                                             backend,
                                             stream);
    check(cudaStreamSynchronize(stream));
    int peak = 0;
    for (int i = 1; i < side * side; ++i) {
      if (std::norm(image[i]) > std::norm(image[peak])) {
        peak = i;
      }
    }
    const int row = peak / side, column = peak % side;
    const auto location = grid.position(row, column);
    require(std::abs(location[0] - static_cast<double>(target[0])) <= dx &&
                std::abs(location[1] - static_cast<double>(target[1])) <= dy,
            "Diverse aperture did not focus the known off-grid target");
    // Compare with a direct physical frequency-domain matched-filter sum at the peak.
    Z expected{};
    const std::array<L, 3> point{location[0], location[1], location[2]};
    for (int p = 0; p < pulses; ++p) {
      const std::array<L, 3> antenna{positions[p * 3], positions[p * 3 + 1], 0};
      const L delta = distance(antenna, point) - distance(antenna, target);
      for (int j = 0; j < n; ++j) {
        expected += amplitude * azimuth_taps[p] * range_taps[j] *
                    polar(4 * pi * (first + static_cast<L>(j) * step) * delta / speed) /
                    static_cast<L>(k);
      }
    }
    require(std::abs(std::arg(wide(image[peak]) * std::conj(expected))) < 0.02L,
            "Focused complex peak phase disagrees with physical model");
    require(std::abs(wide(image[peak]) - expected) / std::abs(expected) < 0.02L,
            "Focused peak amplitude disagrees with physical model");
    const char* backend_name =
        backend == curf::signal::BackprojectionBackend::block_taylor_fast ? "TaylorFast" : "Double";
    std::cout << backend_name << ' ' << (hann ? "Hann" : "Rectangular")
              << " peak_x_m=" << location[0] << " peak_y_m=" << location[1]
              << " phase_error_rad=" << std::abs(std::arg(wide(image[peak]) * std::conj(expected)))
              << " complex_relative_error="
              << std::abs(wide(image[peak]) - expected) / std::abs(expected) << '\n';
    auto cut = [&](bool azimuth) {
      std::vector<double> value(side);
      for (int i = 0; i < side; ++i) {
        value[i] = std::abs(image[azimuth ? row * side + i : i * side + column]);
      }
      const int centre = azimuth ? column : row;
      int left = centre - 1, right = centre + 1;
      while (left > 0 && value[left - 1] < value[left]) {
        --left;
      }
      while (right + 1 < side && value[right + 1] < value[right]) {
        ++right;
      }
      const double measured = (right - left) * (azimuth ? dx : dy) / 2;
      const double theory = (azimuth ? azimuth_resolution : range_resolution) * (hann ? 2 : 1);
      require(std::abs(measured / theory - 1) < 0.16,
              "Range/azimuth resolution disagrees with aperture/bandwidth theory");
      double side_peak = 0;
      for (int i = 0; i < side; ++i) {
        if (i < left || i > right) {
          side_peak = std::max(side_peak, value[i]);
        }
      }
      const double sidelobes = -20 * std::log10(side_peak / value[centre]);
      require(sidelobes > (hann ? 28 : 11) && sidelobes < (hann ? 36 : 16),
              "Aperture/window sidelobe level disagrees with theory");
      std::cout << (hann ? "Hann" : "Rectangular") << (azimuth ? " azimuth" : " range")
                << " resolution_m=" << measured << " theory_m=" << theory
                << " sidelobes_db=" << sidelobes << '\n';
    };
    cut(false);
    cut(true);
  }

  // Exercise a wide image and partial edge tiles with analytic expected values.
  void large_image(cudaStream_t stream) {
    constexpr int side = 4097;
    const std::size_t count = static_cast<std::size_t>(side) * side;
    Buffer<std::complex<float>> profiles(2), image(count);
    Buffer<float> geometry(3);
    profiles[0] = profiles[1] = {1, 0};
    for (std::size_t i = 0; i < count; ++i) {
      image[i] = {42, 0};
    }
    const auto in = matrix(profiles, 1, 2, 2, 1), out = matrix(image, side, side, side, 1),
               g = matrix(geometry, 1, 3, 3, 1);
    const curf::coordinates::ImageGrid grid(frame(), {0, 0, 0}, {0, 1, 0}, {1, 0, 0}, side, side);
    curf::signal::backproject<float, float>(in.dl_tensor(),
                                            g.dl_tensor(),
                                            g.dl_tensor(),
                                            grid,
                                            out.dl_tensor(),
                                            1e9,
                                            -5e8,
                                            1e-9,
                                            curf::signal::BackprojectionBackend::direct_fp64,
                                            stream);
    check(cudaStreamSynchronize(stream));
    for (std::size_t i = 0; i < count; ++i) {
      require(std::abs(image[i] - std::complex<float>(1, 0)) < 1e-6f,
              "Native tiled image missed a pixel");
    }
  }

  // Exercise FFT batch boundaries with a nontrivial transform length and bounded memory.
  void large_batches(cudaStream_t stream) {
    for (const int pulses : {65535, 65536, 65537}) {
      Buffer<std::complex<float>> input(pulses * 3), output(pulses * 3);
      for (int p = 0; p < pulses; ++p) {
        for (int j = 0; j < 3; ++j) {
          input[p * 3 + j] = {static_cast<float>(1 + p % 5), 0};
        }
      }
      const auto a = matrix(input, pulses, 3, 3, 1), b = matrix(output, pulses, 3, 3, 1);
      curf::signal::sar_range_compress<float>(a.dl_tensor(), b.dl_tensor(), stream);
      check(cudaStreamSynchronize(stream));
      for (int p = 0; p < pulses; ++p) {
        require(std::abs(output[p * 3 + 1] - input[p * 3]) < 1e-5f,
                "Large FFT batch changed centre amplitude");
      }
    }
    std::int64_t shape[2]{std::numeric_limits<int>::max(), 1};
    DLTensor input{};
    input.ndim = 2;
    input.shape = shape;
    input.dtype = {kDLComplex, 64, 1};
    curf_tensor_requirements requirements{};
    curf_error error = CURF_ERROR_INIT;
    require(curf_sar_range_compress_requirements(&input, &requirements, nullptr, 0, 1, &error) ==
                    CURF_SUCCESS &&
                requirements.storage_bytes == static_cast<std::uint64_t>(shape[0]) * 8,
            "Maximum batch metadata overflow");
    ++shape[0];
    require(curf_sar_range_compress_requirements(&input, &requirements, nullptr, 0, 1, &error) ==
                CURF_ERROR_NOT_SUPPORTED,
            "Batch beyond cuFFT int range accepted");
  }

  // Protect admitted float/ECEF input without claiming its phase accuracy is qualified.
  void float_ecef_admission(cudaStream_t stream) {
    Buffer<std::complex<float>> profile(3), image(1);
    Buffer<float> positions(3), references(3);
    profile[1] = {0.75F, -0.25F};
    positions[0] = 6388137;
    references[0] = 6378137;
    const auto input = matrix(profile, 1, 3, 3, 1), output = matrix(image, 1, 1, 1, 1);
    const auto pos = matrix(positions, 1, 3, 3, 1), ref = matrix(references, 1, 3, 3, 1);
    const curf::coordinates::CoordinateFrame ecef(curf::coordinates::CoordinateFrameType::ecef,
                                                  curf::coordinates::Ellipsoid::wgs84);
    const curf::coordinates::ImageGrid grid(ecef, {6378137, 0, 0}, {0, 1, 0}, {0, 0, 1}, 1, 1);
    curf::signal::backproject<float, float>(input.dl_tensor(),
                                            pos.dl_tensor(),
                                            ref.dl_tensor(),
                                            grid,
                                            output.dl_tensor(),
                                            1,
                                            -1,
                                            9.6e9,
                                            curf::signal::BackprojectionBackend::direct_fp64,
                                            stream);
    check(cudaStreamSynchronize(stream));
    require(image[0] == profile[1], "Float ECEF admission changed at the phase reference point");
  }

  // Check capture without eager writes, replay and clones against independent coefficients.
  template <typename T>
  void window_replay(cudaStream_t stream) {
    Buffer<T> output(48);
    const auto view = curf::make_tensor_descriptor(output.data,
                                                   std::array<std::int64_t, 1>{16},
                                                   std::array<std::int64_t, 1>{3},
                                                   DLDevice{kDLCUDAManaged, 0});
    for (const auto& fixture : curf_test::window_domain_reference) {
      if (fixture.length != 16 || fixture.family == 7 || fixture.family == 8) continue;
      const curf::signal::WindowSpec spec(static_cast<curf::signal::WindowType>(fixture.family),
                                          fixture.attenuation,
                                          fixture.beta,
                                          fixture.nbar,
                                          fixture.alpha,
                                          fixture.normalized
                                              ? curf::signal::WindowNormalization::coherent_gain
                                              : curf::signal::WindowNormalization::none);
      // Warm module loading before capture; no coefficient cache or scratch is needed.
      curf::signal::generate_window<T>(view.dl_tensor(), spec, stream);
      check(cudaStreamSynchronize(stream));
      for (int i = 0; i < 48; ++i) output[i] = T{42};
      cudaGraph_t graph{}, clone{};
      cudaGraphExec_t executable{};
      check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      curf::signal::generate_window<T>(view.dl_tensor(), spec, stream);
      check(cudaStreamEndCapture(stream, &graph));
      require(output[0] == T{42} && output[45] == T{42}, "Capture eagerly wrote window output");
      check(cudaGraphClone(&clone, graph));
      check(cudaGraphInstantiate(&executable, clone, 0));
      for (int replay = 0; replay < 2; ++replay) {
        check(cudaGraphLaunch(executable, stream));
        check(cudaStreamSynchronize(stream));
        for (int i = 0; i < 16; ++i) {
          const double expected = fixture.values[i];
          const double budget =
              (std::is_same_v<T, float> ? 3e-6 : 3e-12) * (1 + std::abs(expected));
          require(std::abs(static_cast<double>(output[3 * i]) - expected) < budget &&
                      output[3 * i + 1] == T{42},
                  "Window replay/clone changed values or padding");
          output[3 * i] = T{42};
        }
      }
      check(cudaGraphExecDestroy(executable));
      check(cudaGraphDestroy(clone));
      check(cudaGraphDestroy(graph));
    }
  }

  // Check public dtype/status/layout/capture admission before inspecting numerical output.
  void execution_contracts(cudaStream_t stream) {
    Buffer<std::complex<float>> samples(4), profiles(4), image(1);
    Buffer<float> geometry(3), coefficients(4);
    for (int i = 0; i < 4; ++i) samples[i] = {1, 0};
    auto a = matrix(samples, 1, 4, 4, 1).dl_tensor();
    auto b = matrix(profiles, 1, 4, 4, 1).dl_tensor();
    // Borrow owned metadata for the complete call sequence.
    std::int64_t axes[2]{1, 4}, singleton[2]{0, 1};
    a.shape = b.shape = axes;
    a.strides = nullptr;
    b.strides = singleton;
    curf::signal::sar_range_compress<float>(a, b, stream);
    auto g = matrix(geometry, 1, 3, 3, 1).dl_tensor();
    std::int64_t geometry_axes[2]{1, 3};
    g.shape = geometry_axes;
    g.strides = nullptr;
    auto out = matrix(image, 1, 1, 1, 1).dl_tensor();
    std::int64_t image_axes[2]{1, 1}, zero_strides[2]{0, 0};
    out.shape = image_axes;
    out.strides = zero_strides;
    const curf::coordinates::ImageGrid grid(frame(), {0, 0, 0}, {0, 1, 0}, {1, 0, 0}, 1, 1);
    curf::signal::backproject<float, float>(b,
                                            g,
                                            g,
                                            grid,
                                            out,
                                            1,
                                            -1.5,
                                            9.6e9,
                                            curf::signal::BackprojectionBackend::direct_fp64,
                                            stream);
    auto window = vector_view(coefficients, 4).dl_tensor();
    std::int64_t window_axis[1]{4};
    window.shape = window_axis;
    window.strides = nullptr;
    const curf::signal::WindowSpec spec;
    curf::signal::generate_window<float>(window, spec, stream);
    check(cudaStreamSynchronize(stream));
    // Interpolating the two central samples averages away the odd phase terms.
    const float expected = (1 + std::sqrt(2.0f)) / 4;
    require(std::abs(image[0] - expected) < 1e-6F && coefficients[3] == 1,
            "Even-length formation did not honor the half-bin center or singleton layout");
    curf_error error = CURF_ERROR_INIT;
    curf_tensor_requirements requirements{};
    std::int64_t huge_axes[2]{static_cast<std::int64_t>(std::numeric_limits<int>::max()) + 1, 4};
    a.shape = b.shape = huge_axes;
    b.strides = nullptr;
    const auto query =
        curf_sar_range_compress_requirements(&a, &requirements, nullptr, 0, 4, &error);
    const auto execute = curf_sar_range_compress(&a, nullptr, &b, nullptr, 4, 1, stream, &error);
    require(query == CURF_ERROR_NOT_SUPPORTED && execute == query,
            "FFT sizing and execution disagree on backend limit status");
    std::array<float, 4> host{42, 42, 42, 42};
    const auto cpu = curf::make_tensor_descriptor(host.data(),
                                                  std::array<std::int64_t, 1>{4},
                                                  DLDevice{kDLCPU, 0});
    cudaGraph_t graph{};
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    const auto status = curf_generate_window(&cpu.dl_tensor(), nullptr, stream, &error);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphDestroy(graph));
    require(status == CURF_ERROR_NOT_SUPPORTED && host[0] == 42 && host[3] == 42,
            "CUDA window call eagerly wrote host output during capture");
    require(curf_generate_window(&cpu.dl_tensor(), nullptr, stream, &error) ==
                CURF_ERROR_INVALID_ARGUMENT,
            "CUDA window entry inferred host execution");
  }

  // Run only the explicitly enabled large-memory batch-index qualification.
  void maximum_batch(cudaStream_t stream) {
    const std::int64_t pulses = static_cast<std::int64_t>(std::numeric_limits<int>::max()) - 1;
    const auto bytes = static_cast<std::size_t>(pulses) * sizeof(std::complex<float>);
    std::size_t free = 0, total = 0;
    check(cudaMemGetInfo(&free, &total));
    require(free > 3 * bytes + (64ULL << 20),
            "Maximum-batch stress fixture requires about 52 GB of available GPU memory");

    struct Device {
      void* value = nullptr;

      explicit Device(std::size_t size) { check(cudaMalloc(&value, size)); }

      ~Device() {
        if (cudaDeviceSynchronize() == cudaSuccess) static_cast<void>(cudaFree(value));
      }
    } input(bytes), output(bytes);

    check(cudaMemsetAsync(input.value, 0, bytes, stream));
    check(cudaMemsetAsync(output.value, 0x42, bytes, stream));
    int ordinal = 0;
    check(cudaGetDevice(&ordinal));
    const DLDevice device{kDLCUDA, ordinal};
    const auto a = curf::make_tensor_descriptor(static_cast<std::complex<float>*>(input.value),
                                                std::array<std::int64_t, 2>{pulses, 1},
                                                device);
    const auto b = curf::make_tensor_descriptor(static_cast<std::complex<float>*>(output.value),
                                                std::array<std::int64_t, 2>{pulses, 1},
                                                device);
    curf::signal::sar_range_compress<float>(a.dl_tensor(), b.dl_tensor(), stream);
    const std::array<std::int64_t, 5> indices{0, 65535, 65535LL * 256, pulses / 2, pulses - 1};
    std::array<std::complex<float>, 5> result{};
    for (std::size_t i = 0; i < indices.size(); ++i)
      check(cudaMemcpyAsync(&result[i],
                            static_cast<std::complex<float>*>(output.value) + indices[i],
                            sizeof(result[i]),
                            cudaMemcpyDeviceToHost,
                            stream));
    check(cudaStreamSynchronize(stream));
    for (auto value : result)
      require(value == std::complex<float>{}, "Near-INT_MAX FFT batch missed output");
    std::cout << "Maximum resident FFT batch=" << pulses
              << " passed, peak payload/scratch bytes=" << 3 * bytes << '\n';
  }

  // Ensure invalid roles, aliases and physical controls fail through the public boundary.
  void rejections(cudaStream_t stream) {
    Buffer<std::complex<float>> input(6), output(6);
    Buffer<float> geometry(6), taps(2);
    Buffer<double> wrong_weights(2);
    const auto a = matrix(input, 2, 3, 3, 1), b = matrix(output, 2, 3, 3, 1),
               g = matrix(geometry, 2, 3, 3, 1);
    const auto t = vector_view(taps, 2), w = vector_view(wrong_weights, 2);
    const curf::coordinates::ImageGrid grid(frame(), {0, 0, 0}, {0, 1, 0}, {1, 0, 0}, 2, 3);
    curf_error error = CURF_ERROR_INIT;
    auto compress = [&](const DLTensor& value,
                        const DLTensor* weights,
                        const curf_window_spec* spec) {
      return curf_sar_range_compress(&value, weights, &b.dl_tensor(), spec, 0, 1, stream, &error);
    };
    auto bad = a.dl_tensor();
    std::int64_t overlapping[]{1, 1};
    bad.strides = overlapping;
    require(compress(bad, nullptr, nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Non-injective layout accepted");
    bad = a.dl_tensor();
    bad.byte_offset = 1;
    require(compress(bad, nullptr, nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Misaligned sample pointer accepted");
    bad = a.dl_tensor();
    int device = 0;
    check(cudaGetDevice(&device));
    bad.device = {kDLCUDA, device + 1};
    require(compress(bad, nullptr, nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Wrong CUDA ordinal accepted");
    std::array<std::complex<float>, 6> host{};
    bad = a.dl_tensor();
    bad.data = host.data();
    bad.device = {kDLCUDA, device};
    require(compress(bad, nullptr, nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Host pointer admitted as device payload");
    void* device_data = nullptr;
    check(cudaMalloc(&device_data, 48));
    bad = a.dl_tensor();
    bad.data = device_data;
    const auto managed_status = compress(bad, nullptr, nullptr);
    check(cudaFree(device_data));
    require(managed_status == CURF_ERROR_INVALID_ARGUMENT,
            "Device allocation admitted as managed payload");
    require(compress(a.dl_tensor(), &t.dl_tensor(), nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Mismatched tap count accepted");
    const curf::signal::WindowSpec spec(curf::signal::WindowType::hann);
    require(
        compress(a.dl_tensor(), &t.dl_tensor(), &spec.c_record()) == CURF_ERROR_INVALID_ARGUMENT,
        "Conflicting windows accepted");
    require(curf_backproject(&a.dl_tensor(),
                             &g.dl_tensor(),
                             &g.dl_tensor(),
                             &w.dl_tensor(),
                             &grid.c_record(),
                             &b.dl_tensor(),
                             1,
                             0,
                             1,
                             CURF_BACKPROJECTION_DIRECT_FP64,
                             stream,
                             &error) == CURF_ERROR_INVALID_ARGUMENT,
            "Wrong weights dtype accepted");
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    Stream stream;
    if (argc == 2 && std::string_view(argv[1]) == "--max-batch") {
      maximum_batch(stream.value);
      return 0;
    }
    // Register context destruction before first cache use, so contexts outlive cached plans.
    static const DriverContexts contexts;
    context_isolation(contexts);
    window_values();
    window_control_boundaries(stream.value);
    window_domains<float>(stream.value);
    window_domains<double>(stream.value);
    window_replay<float>(stream.value);
    window_replay<double>(stream.value);
    using Backend = curf::signal::BackprojectionBackend;
    for (const auto backend : {Backend::block_taylor_fast, Backend::direct_fp64}) {
      aperture_focus(stream.value, false, backend);
      aperture_focus(stream.value, true, backend);
    }
    float_ecef_admission(stream.value);
    execution_contracts(stream.value);
    rejections(stream.value);
    large_batches(stream.value);
    large_image(stream.value);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
