// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <complex>
#include <cstdio>
#include <limits>
#include <numbers>
#include <numeric>
#include <span>

#include "curf/signal/covariance.hpp"
#include "curf/signal/eigensystem.hpp"
#include "curf/signal/subspace.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using namespace curf::signal;
  using namespace curf::coordinates;
  using namespace curf_test;
  using Index = std::int64_t;

  template <class T, std::size_t Rank>
  auto view(Buffer<T>& data, const std::array<Index, Rank>& shape) {
    return curf::make_tensor_descriptor(data.data, shape, DLDevice{kDLCUDAManaged, 0});
  }

  template <class T>
  DLTensor scalar(Buffer<T>& buffer, DLDataType type) {
    return {buffer.data, {kDLCUDAManaged, 0}, 0, type, nullptr, nullptr, 0};
  }

  template <class Submit>
  void refuses_capture(cudaStream_t stream, Submit submit, const char* route) {
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    bool refused = false;
    try {
      submit();
    } catch (const curf::Error& error) {
      refused = error.status() == CURF_ERROR_NOT_SUPPORTED;
    }
    cudaGraph_t graph{};
    check(cudaStreamEndCapture(stream, &graph));
    std::size_t nodes = 0;
    check(cudaGraphGetNodes(graph, nullptr, &nodes));
    check(cudaGraphDestroy(graph));
    require(refused && nodes == 0, route);
  }

  template <class T>
  void linear() {
    using Value = std::complex<T>;
    constexpr Index channels = 5, scans = 7;
    constexpr Index true_index = 4;
    constexpr double phase = .3 * std::numbers::pi;
    Buffer<Value> vectors(2 * channels * channels + 1), steering(scans * channels),
        covariance(channels * channels), snapshots(channels);
    Buffer<T> eigenvalues(channels), power(scans), direction_values(scans * 3), angles(4),
        residual(1);
    Buffer<uint32_t> status(1);
    Buffer<Index> written(1);
    Buffer<uint8_t> overflow(1);
    for (Index c = 0; c < channels; ++c) {
      snapshots[c] = Value(std::polar(1., phase * c));
      for (Index k = 0; k < channels; ++k) {
        const Index mode = (k + 1) % channels;
        vectors[1 + 2 * (k * channels + c)] =
            Value(std::polar(1. / std::sqrt(channels),
                             (phase + 2 * std::numbers::pi * mode / channels) * c));
        covariance[c * channels + k] = Value(std::polar(1., phase * (c - k)));
      }
      eigenvalues[c] = c + 1 == channels ? static_cast<T>(channels) : T{};
    }
    for (Index q = 0; q < scans; ++q) {
      const double projection = .3 + .1 * (q - true_index);
      direction_values[3 * q] = static_cast<T>(std::sqrt(1 - projection * projection));
      direction_values[3 * q + 1] = static_cast<T>(projection);
      for (Index c = 0; c < channels; ++c)
        steering[q * channels + c] = Value(std::polar(1., std::numbers::pi * projection * c));
    }
    const std::array vector_shape{channels, channels}, vector_strides{Index{2}, 2 * channels};
    const auto e = curf::make_tensor_descriptor(vectors.data,
                                                vector_shape,
                                                vector_strides,
                                                DLDevice{kDLCUDAManaged, 0},
                                                sizeof(Value));
    const auto lambda = vector_view(eigenvalues, channels);
    const auto a = view(steering, std::array{scans, channels});
    const auto dirs = view(direction_values, std::array<Index, 2>{scans, 3});
    const auto p = vector_view(power, scans);
    const auto y = view(angles, std::array<Index, 2>{2, 2});
    const auto w = scalar(written, {kDLInt, 64, 1});
    const auto o = scalar(overflow, {kDLUInt, 8, 1});
    const auto st = scalar(status, {kDLUInt, 32, 1});
    const auto r = view(covariance, std::array{channels, channels});
    const auto x = view(snapshots, std::array<Index, 2>{channels, 1});
    const auto array = uniform_linear(channels, .5, {0, 1, 0}, 1.);
    const auto check_spectral_peak = [&] {
      require(status[0] == 0 &&
                  std::max_element(power.data, power.data + scans) == power.data + true_index,
              "MUSIC peak on the independently generated plane wave");
    };
    Stream stream;
    music_spectrum_from_eigendecomposition<T>(lambda.dl_tensor(),
                                              e.dl_tensor(),
                                              a.dl_tensor(),
                                              nullptr,
                                              nullptr,
                                              1,
                                              p.dl_tensor(),
                                              st,
                                              nullptr,
                                              stream.value);
    check(cudaStreamSynchronize(stream.value));
    check_spectral_peak();
    std::array<T, scans> original_power{};
    std::copy_n(power.data, scans, original_power.begin());
    for (Index c = 0; c < channels; ++c) {
      auto& first_noise = vectors[1 + 2 * c];
      auto& second_noise = vectors[1 + 2 * (channels + c)];
      const Value rotated = (first_noise + second_noise) / std::sqrt(T{2});
      second_noise = (first_noise - second_noise) / std::sqrt(T{2});
      first_noise = rotated;
      vectors[1 + 2 * ((channels - 1) * channels + c)] *= Value{0, 1};
    }
    music_spectrum_from_eigendecomposition<T>(lambda.dl_tensor(),
                                              e.dl_tensor(),
                                              a.dl_tensor(),
                                              nullptr,
                                              nullptr,
                                              1,
                                              p.dl_tensor(),
                                              st,
                                              nullptr,
                                              stream.value);
    check(cudaStreamSynchronize(stream.value));
    check_spectral_peak();
    for (Index q = 0; q < scans; ++q)
      if (q != true_index)
        require(std::abs(power[q] / original_power[q] - T{1}) <
                    T{40} * std::numeric_limits<T>::epsilon(),
                "Noise projector power is invariant under a rotated repeated eigenspace");

    const auto covariance_music = [&] {
      music_spectrum_from_covariance<T>(r.dl_tensor(),
                                        a.dl_tensor(),
                                        nullptr,
                                        nullptr,
                                        1,
                                        p.dl_tensor(),
                                        st,
                                        nullptr,
                                        stream.value);
    };
    refuses_capture(stream.value,
                    covariance_music,
                    "Covariance MUSIC refuses capture before submitting work");
    covariance_music();
    check(cudaStreamSynchronize(stream.value));
    check_spectral_peak();
    const auto snapshot_music = [&] {
      music_spectrum_from_snapshots<T>(x.dl_tensor(),
                                       nullptr,
                                       a.dl_tensor(),
                                       nullptr,
                                       nullptr,
                                       1,
                                       p.dl_tensor(),
                                       st,
                                       nullptr,
                                       stream.value);
    };
    refuses_capture(stream.value,
                    snapshot_music,
                    "Snapshot MUSIC refuses capture before submitting work");
    snapshot_music();
    check(cudaStreamSynchronize(stream.value));
    check_spectral_peak();

    const auto check_angles = [&](double precision) {
      require(status[0] == 0 && written[0] == 1 && overflow[0] == 0 &&
                  std::abs(std::sin(angles[0]) - .3) < precision &&
                  std::abs(angles[1]) < precision && std::isnan(angles[2]) && std::isnan(angles[3]),
              "Signed ULA estimate and initialized tail");
    };
    select_list_angles<T>(p.dl_tensor(),
                          dirs.dl_tensor(),
                          nullptr,
                          nullptr,
                          1,
                          y.dl_tensor(),
                          w,
                          o,
                          st,
                          nullptr,
                          0,
                          PartialAngleResults::require_complete,
                          radar_boresight,
                          stream.value);
    check(cudaStreamSynchronize(stream.value));
    check_angles(1e-5);
    const auto music_angles = [&](const curf::TensorOutput& spectrum) {
      estimate_music_from_eigendecomposition<T>(lambda.dl_tensor(),
                                                e.dl_tensor(),
                                                a.dl_tensor(),
                                                dirs.dl_tensor(),
                                                nullptr,
                                                nullptr,
                                                1,
                                                spectrum,
                                                y.dl_tensor(),
                                                w,
                                                o,
                                                st,
                                                nullptr,
                                                0,
                                                PartialAngleResults::require_complete,
                                                radar_boresight,
                                                stream.value);
    };
    refuses_capture(
        stream.value,
        [&] { music_angles(nullptr); },
        "Angle-only MUSIC refuses capture before submitting work");
    music_angles(nullptr);
    check(cudaStreamSynchronize(stream.value));
    check_angles(1e-5);
    cudaGraph_t music_graph{};
    cudaGraphExec_t music_exec{};
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    music_angles(p.dl_tensor());
    check(cudaStreamEndCapture(stream.value, &music_graph));
    check(cudaGraphInstantiate(&music_exec, music_graph, 0));
    check(cudaGraphLaunch(music_exec, stream.value));
    check(cudaStreamSynchronize(stream.value));
    check_angles(1e-5);
    check_spectral_peak();
    check(cudaGraphExecDestroy(music_exec));
    check(cudaGraphDestroy(music_graph));
    estimate_music_from_covariance<T>(r.dl_tensor(),
                                      a.dl_tensor(),
                                      dirs.dl_tensor(),
                                      1,
                                      p.dl_tensor(),
                                      y.dl_tensor(),
                                      w,
                                      o,
                                      st,
                                      0,
                                      PartialAngleResults::require_complete,
                                      radar_boresight,
                                      stream.value);
    check(cudaStreamSynchronize(stream.value));
    check_angles(1e-5);
    estimate_music_from_snapshots<T>(x.dl_tensor(),
                                     a.dl_tensor(),
                                     dirs.dl_tensor(),
                                     1,
                                     p.dl_tensor(),
                                     y.dl_tensor(),
                                     w,
                                     o,
                                     st,
                                     0,
                                     PartialAngleResults::require_complete,
                                     radar_boresight,
                                     stream.value);
    check(cudaStreamSynchronize(stream.value));
    check_angles(1e-5);
    Buffer<T> baseline(2);
    baseline[0] = static_cast<T>(std::asin(.3));
    const auto reference = vector_view(baseline, 2);
    const auto residual_out = scalar(residual, {kDLFloat, static_cast<uint8_t>(sizeof(T) * 8), 1});
    rank_one_residual_from_angles<T>(x.dl_tensor(),
                                     reference.dl_tensor(),
                                     nullptr,
                                     array,
                                     radar_boresight,
                                     nullptr,
                                     residual_out,
                                     st,
                                     nullptr,
                                     stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(status[0] == 0 && std::abs(residual[0]) < 1e-6, "Geometry-derived expected response");

    estimate_root_music_from_eigendecomposition<T>(lambda.dl_tensor(),
                                                   e.dl_tensor(),
                                                   array,
                                                   {1, 0, 0},
                                                   nullptr,
                                                   1,
                                                   y.dl_tensor(),
                                                   w,
                                                   o,
                                                   st,
                                                   nullptr,
                                                   DirectionOrdering::native,
                                                   PartialAngleResults::require_complete,
                                                   radar_boresight,
                                                   stream.value);
    check(cudaStreamSynchronize(stream.value));
    check_angles(sizeof(T) == 4 ? .003 : 1e-6);
    const std::array<Index, 4> left{0, 1, 2, 3}, right{1, 2, 3, 4};
    estimate_esprit_explicit_from_covariance<T>(r.dl_tensor(),
                                                array,
                                                {1, 0, 0},
                                                left,
                                                right,
                                                nullptr,
                                                1,
                                                y.dl_tensor(),
                                                w,
                                                o,
                                                st,
                                                nullptr,
                                                DirectionOrdering::bartlett_power,
                                                PartialAngleResults::require_complete,
                                                radar_boresight,
                                                stream.value);
    check(cudaStreamSynchronize(stream.value));
    check_angles(1e-5);
    const auto standard = [&](auto operation, const auto&... input) {
      operation(input...,
                array,
                curf::coordinates::Direction{1, 0, 0},
                1,
                y.dl_tensor(),
                w,
                o,
                st,
                DirectionOrdering::native,
                PartialAngleResults::require_complete,
                radar_boresight,
                stream.value);
      check(cudaStreamSynchronize(stream.value));
    };
    standard([](const auto&... args) { estimate_root_music_from_covariance<T>(args...); },
             r.dl_tensor());
    check_angles(sizeof(T) == 4 ? .003 : 1e-6);
    standard([](const auto&... args) { estimate_root_music_from_snapshots<T>(args...); },
             x.dl_tensor());
    check_angles(sizeof(T) == 4 ? .003 : 1e-6);
    standard([](const auto&... args) { estimate_esprit_from_eigendecomposition<T>(args...); },
             lambda.dl_tensor(),
             e.dl_tensor());
    check_angles(1e-5);
    standard([](const auto&... args) { estimate_esprit_from_covariance<T>(args...); },
             r.dl_tensor());
    check_angles(1e-5);
    standard([](const auto&... args) { estimate_esprit_from_snapshots<T>(args...); },
             x.dl_tensor());
    check_angles(1e-5);
    const auto with_shifts = [&](auto operation, const auto&... input) {
      operation(input...,
                array,
                curf::coordinates::Direction{1, 0, 0},
                left,
                right,
                1,
                y.dl_tensor(),
                w,
                o,
                st,
                DirectionOrdering::native,
                PartialAngleResults::require_complete,
                radar_boresight,
                stream.value);
      check(cudaStreamSynchronize(stream.value));
      check_angles(1e-5);
    };
    with_shifts(
        [](const auto&... args) { estimate_esprit_explicit_from_eigendecomposition<T>(args...); },
        lambda.dl_tensor(),
        e.dl_tensor());
    with_shifts([](const auto&... args) { estimate_esprit_explicit_from_snapshots<T>(args...); },
                x.dl_tensor());
    const auto response = vector_view(snapshots, channels);
    const auto score = scalar(residual, {kDLFloat, static_cast<uint8_t>(sizeof(T) * 8), 1});
    rank_one_residual<T>(x.dl_tensor(),
                         response.dl_tensor(),
                         nullptr,
                         nullptr,
                         score,
                         st,
                         nullptr,
                         stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(status[0] == 0 && std::abs(residual[0]) < 1e-6,
            "One look aligned with its independent expected response");
    Buffer<Value> mixed(channels);
    for (Index c = 0; c < channels; ++c)
      mixed[c] = snapshots[c] * (Value{1, 0} + static_cast<Value>(polar(2 * pi * c / channels)));
    const auto mixed_snapshot = matrix(mixed, channels, 1, 1, 1);
    rank_one_residual<T>(mixed_snapshot.dl_tensor(),
                         response.dl_tensor(),
                         nullptr,
                         nullptr,
                         score,
                         st,
                         nullptr,
                         stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(
        status[0] == 0 && std::abs(residual[0] - T{0.5}) < T{8} * std::numeric_limits<T>::epsilon(),
        "Equal aligned and orthogonal energies yield a one-half residual");
  }

  void planar() {
    constexpr Index extent = 4, channels = extent * extent;
    using Value = std::complex<double>;
    const auto array = uniform_rectangular(extent, extent, .5, .5, 1.);
    Buffer<Value> eigenvectors(channels * channels);
    Buffer<double> values(channels), angles(4);
    Buffer<Index> written(1);
    Buffer<uint8_t> overflow(1);
    Buffer<uint32_t> status(1);
    // Full independent 2-D Fourier basis. Move the two source modes to the last columns.
    std::vector<Index> modes;
    for (Index k = 0; k < channels; ++k)
      if (k != 1 && k != 12) modes.push_back(k);
    modes.insert(modes.end(), {1, 12});
    for (Index r = 0; r < channels; ++r) {
      for (Index c = 0; c < channels; ++c) {
        const auto k = modes[c];
        const double phase = 2 * std::numbers::pi *
                             ((r % extent) * (k % extent) + (r / extent) * (k / extent)) / extent;
        eigenvectors[r * channels + c] = std::polar(1. / extent, phase);
      }
      values[r] = r < channels - 2 ? 1. : static_cast<double>(r);
    }
    const auto e = view(eigenvectors, std::array{channels, channels});
    const auto v = vector_view(values, channels);
    const auto y = view(angles, std::array<Index, 2>{2, 2});
    const auto w = scalar(written, {kDLInt, 64, 1});
    const auto o = scalar(overflow, {kDLUInt, 8, 1});
    const auto st = scalar(status, {kDLUInt, 32, 1});
    Stream stream;
    const auto verify = [&] {
      check(cudaStreamSynchronize(stream.value));
      require(written[0] == 2 && status[0] == 0 && !overflow[0],
              "Resolve two independent URA modes");
      bool first = false, second = false;
      for (Index j = 0; j < 2; ++j) {
        const auto u = std::sin(angles[2 * j]) * std::cos(angles[2 * j + 1]);
        const auto v = std::sin(angles[2 * j + 1]);
        first |= std::abs(u - .5) < 1e-5 && std::abs(v) < 1e-5;
        second |= std::abs(u) < 1e-5 && std::abs(v + .5) < 1e-5;
      }
      require(first && second, "Preserve the pairing of projected URA directions");
    };
    estimate_root_music_from_eigendecomposition<double>(v.dl_tensor(),
                                                        e.dl_tensor(),
                                                        array,
                                                        {1, 0, 0},
                                                        nullptr,
                                                        2,
                                                        y.dl_tensor(),
                                                        w,
                                                        o,
                                                        st,
                                                        nullptr,
                                                        DirectionOrdering::native,
                                                        PartialAngleResults::require_complete,
                                                        radar_boresight,
                                                        stream.value);
    verify();
    estimate_esprit_from_eigendecomposition<double>(v.dl_tensor(),
                                                    e.dl_tensor(),
                                                    array,
                                                    {1, 0, 0},
                                                    nullptr,
                                                    2,
                                                    y.dl_tensor(),
                                                    w,
                                                    o,
                                                    st,
                                                    nullptr,
                                                    DirectionOrdering::native,
                                                    PartialAngleResults::require_complete,
                                                    radar_boresight,
                                                    stream.value);
    verify();
    std::vector<Index> first, shifted, second, second_shifted;
    for (Index z = 0; z < extent; ++z)
      for (Index y0 = 0; y0 < extent; ++y0) {
        const auto i = z * extent + y0;
        if (y0 + 1 < extent) {
          first.push_back(i);
          shifted.push_back(i + 1);
        }
        if (z + 1 < extent) {
          second.push_back(i);
          second_shifted.push_back(i + extent);
        }
      }
    estimate_esprit_dual_explicit_from_eigendecomposition<double>(
        v.dl_tensor(),
        e.dl_tensor(),
        array,
        {1, 0, 0},
        first,
        shifted,
        second,
        second_shifted,
        nullptr,
        2,
        y.dl_tensor(),
        w,
        o,
        st,
        nullptr,
        DirectionOrdering::native,
        PartialAngleResults::require_complete,
        radar_boresight,
        stream.value);
    verify();
    Buffer<Value> snapshots(channels * 2), matrix(channels * channels);
    for (Index channel = 0; channel < channels; ++channel)
      for (Index source = 0; source < 2; ++source) {
        const auto column = channels - 2 + source;
        snapshots[channel * 2 + source] =
            eigenvectors[channel * channels + column] * std::sqrt(values[column]);
      }
    for (Index row = 0; row < channels; ++row)
      for (Index col = 0; col < channels; ++col)
        for (Index source = 0; source < 2; ++source)
          matrix[row * channels + col] +=
              snapshots[row * 2 + source] * std::conj(snapshots[col * 2 + source]);
    const auto r = view(matrix, std::array{channels, channels});
    const auto x = view(snapshots, std::array{channels, Index{2}});
    const auto dual = [&](auto operation, const auto& input) {
      operation(input,
                array,
                curf::coordinates::Direction{1, 0, 0},
                first,
                shifted,
                second,
                second_shifted,
                2,
                y.dl_tensor(),
                w,
                o,
                st,
                DirectionOrdering::native,
                PartialAngleResults::require_complete,
                radar_boresight,
                stream.value);
      verify();
    };
    dual(
        [](const auto&... args) { estimate_esprit_dual_explicit_from_covariance<double>(args...); },
        r.dl_tensor());
    dual([](const auto&... args) { estimate_esprit_dual_explicit_from_snapshots<double>(args...); },
         x.dl_tensor());
    estimate_root_music_from_covariance<double>(r.dl_tensor(),
                                                array,
                                                {1, 0, 0},
                                                2,
                                                y.dl_tensor(),
                                                w,
                                                o,
                                                st,
                                                DirectionOrdering::native,
                                                PartialAngleResults::require_complete,
                                                radar_boresight,
                                                stream.value);
    verify();
    estimate_root_music_from_snapshots<double>(x.dl_tensor(),
                                               array,
                                               {1, 0, 0},
                                               2,
                                               y.dl_tensor(),
                                               w,
                                               o,
                                               st,
                                               DirectionOrdering::native,
                                               PartialAngleResults::require_complete,
                                               radar_boresight,
                                               stream.value);
    verify();
    const auto truncated = view(angles, std::array<Index, 2>{1, 2});
    for (const auto mode :
         {PartialAngleResults::require_complete, PartialAngleResults::top_results}) {
      estimate_esprit_from_eigendecomposition<double>(v.dl_tensor(),
                                                      e.dl_tensor(),
                                                      array,
                                                      {1, 0, 0},
                                                      nullptr,
                                                      2,
                                                      truncated.dl_tensor(),
                                                      w,
                                                      o,
                                                      st,
                                                      nullptr,
                                                      DirectionOrdering::native,
                                                      mode,
                                                      radar_boresight,
                                                      stream.value);
      check(cudaStreamSynchronize(stream.value));
      require(status[0] == CURF_SUBSPACE_INCOMPLETE && overflow[0] == 1 &&
                  written[0] == (mode == PartialAngleResults::top_results ? 1 : 0) &&
                  std::isfinite(angles[0]) == (written[0] == 1),
              "Reduced output capacity leaves the two-source model intact");
    }
    // Swap a source mode with a noise mode that shares the other source's y projection.
    const auto coincident_projection = std::find(modes.begin(), modes.end(), 5) - modes.begin();
    for (Index row = 0; row < channels; ++row)
      std::swap(eigenvectors[row * channels + channels - 1],
                eigenvectors[row * channels + coincident_projection]);
    estimate_root_music_from_eigendecomposition<double>(v.dl_tensor(),
                                                        e.dl_tensor(),
                                                        array,
                                                        {1, 0, 0},
                                                        nullptr,
                                                        2,
                                                        y.dl_tensor(),
                                                        w,
                                                        o,
                                                        st,
                                                        nullptr,
                                                        DirectionOrdering::native,
                                                        PartialAngleResults::require_complete,
                                                        radar_boresight,
                                                        stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(status[0] == CURF_SUBSPACE_NO_SOLUTION && written[0] == 0,
            "Collapsed reduced-axis signal rank refuses a two-source root estimate");
  }
  template <class T>
  void coincident_esprit_rotations() {
    using Value = std::complex<T>;
    constexpr double pi = std::numbers::pi;
    constexpr Index width = 4, channels = width * width;
    constexpr std::complex<double> weight{.618, .707};
    const double center = std::arg(weight) - pi, separation = .4;
    const double axis_offset = std::asin(std::abs(weight) * std::sin(separation));
    const std::array phases_x{center + axis_offset, center - axis_offset};
    const std::array phases_y{separation, -separation};
    const auto array = uniform_rectangular(width, width, .5, .5, 1.);
    Buffer<Value> snapshots(channels * 2);
    Buffer<T> angles(4);
    Buffer<Index> written(1);
    Buffer<uint8_t> overflow(1);
    Buffer<uint32_t> status(1);
    for (Index channel = 0; channel < channels; ++channel) {
      const Index x = channel % width, y = channel / width;
      for (Index source = 0; source < 2; ++source)
        snapshots[channel * 2 + source] =
            Value(std::polar(source == 0 ? 1. : .8, x * phases_x[source] + y * phases_y[source]));
    }
    const auto input = view(snapshots, std::array{channels, Index{2}});
    const auto result = view(angles, std::array<Index, 2>{2, 2});
    const auto count = scalar(written, {kDLInt, 64, 1});
    const auto extra = scalar(overflow, {kDLUInt, 8, 1});
    const auto outcome = scalar(status, {kDLUInt, 32, 1});
    Stream stream;
    estimate_esprit_from_snapshots<T>(input.dl_tensor(),
                                      array,
                                      {1, 0, 0},
                                      2,
                                      result.dl_tensor(),
                                      count,
                                      extra,
                                      outcome,
                                      DirectionOrdering::native,
                                      PartialAngleResults::require_complete,
                                      radar_boresight,
                                      stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(status[0] == CURF_SUBSPACE_SUCCESS && written[0] == 2 && !overflow[0],
            "Dual ESPRIT resolves both sources when its first rotation mixture collides");
    std::array<bool, 2> found{};
    for (Index slot = 0; slot < 2; ++slot) {
      const double azimuth = angles[slot * 2], elevation = angles[slot * 2 + 1];
      const double u = std::cos(elevation) * std::sin(azimuth), v = std::sin(elevation);
      for (Index source = 0; source < 2; ++source) {
        if (std::abs(u - phases_x[source] / pi) < 2e-4 &&
            std::abs(v - phases_y[source] / pi) < 2e-4)
          found[source] = true;
      }
    }
    require(found[0] && found[1], "Dual ESPRIT preserves the physical rotation pair");
  }

  template <class T>
  void close_coherent_music() {
    using Value = std::complex<T>;
    constexpr Index channels = 12, reduced_channels = 10, scans = 6;
    // The source separation in direction cosines is below 2 / channels.
    constexpr std::array<L, scans - 1> projections{-.36L, -.10L, -.04L, .02L, .28L};
    std::array<std::array<L, 3>, scans> directions{};
    for (Index q = 0; q < scans - 1; ++q) {
      const L y = projections[q];
      directions[q] = {std::sqrt(1 - y * y), y, 0};
    }
    constexpr L z = .4L;
    const L y = directions[1][1];
    directions.back() = {std::sqrt(1 - y * y - z * z), y, z};
    require(directions[1] != directions.back(), "ULA ambiguity requires distinct 3D directions");
    for (const auto& direction : directions)
      require(
          std::abs(std::inner_product(direction.begin(), direction.end(), direction.begin(), 0.L) -
                   1.L) < 1e-15L,
          "MUSIC scan directions have unit length");
    const auto wave = [&](Index direction, Index channel) {
      const std::array<L, 3> position{0, .5L * channel, 0};
      const L distance =
          std::inner_product(position.begin(), position.end(), directions[direction].begin(), 0.L);
      return polar(2 * pi * distance);
    };
    const auto coherent = [&](Index c) { return wave(1, c) + Z{0, 0.7L} * wave(3, c); };
    Buffer<Value> covariance(channels * channels), reduced(reduced_channels * reduced_channels),
        steering(scans * channels), reduced_steering(scans * reduced_channels);
    Buffer<T> power(scans);
    Buffer<uint32_t> status(1);
    const auto full = matrix(covariance, channels, channels, channels, 1);
    const auto smoothed = matrix(reduced, reduced_channels, reduced_channels, reduced_channels, 1);
    const auto a = matrix(steering, scans, channels, channels, 1);
    const auto b = matrix(reduced_steering, scans, reduced_channels, reduced_channels, 1);
    const auto p = vector_view(power, scans);
    const auto flag = scalar(status, {kDLUInt, 32, 1});
    for (Index q = 0; q < scans; ++q)
      for (Index c = 0; c < channels; ++c) {
        steering[q * channels + c] = static_cast<Value>(wave(q, c));
        if (c < reduced_channels)
          reduced_steering[q * reduced_channels + c] = steering[q * channels + c];
      }

    const auto fill = [&](bool correlated) {
      for (Index r = 0; r < channels; ++r)
        for (Index c = 0; c < channels; ++c) {
          const Z signal = correlated ? coherent(r) * std::conj(coherent(c))
                                      : wave(1, r) * std::conj(wave(1, c)) +
                                            0.49L * wave(3, r) * std::conj(wave(3, c));
          covariance[r * channels + c] = static_cast<Value>(signal + (r == c ? 0.05L : 0.L));
        }
    };
    Stream stream;
    const auto scan = [&](const DLTensor& statistic, const DLTensor& responses) {
      music_spectrum_from_covariance<T>(statistic,
                                        responses,
                                        nullptr,
                                        nullptr,
                                        2,
                                        p.dl_tensor(),
                                        flag,
                                        nullptr,
                                        stream.value);
      check(cudaStreamSynchronize(stream.value));
    };
    const auto resolved = [&] {
      require(
          status[0] == CURF_SUBSPACE_SUCCESS &&
              std::min(power[1], power[3]) > T{100} * std::max({power[0], power[2], power[4]}) &&
              std::abs(power[1] - power[5]) <= 8 * std::numeric_limits<T>::epsilon() * power[1],
          "MUSIC resolves the close pair and gives equal power for two directions on one ULA cone");
    };
    fill(false);
    scan(full.dl_tensor(), a.dl_tensor());
    resolved();

    fill(true);
    scan(full.dl_tensor(), a.dl_tensor());
    require(status[0] == CURF_SUBSPACE_NO_SOLUTION &&
                std::all_of(power.data, power.data + scans, [](T x) { return x == T{}; }),
            "A coherent rank-one signal cannot support a two-source model");
    const auto array = uniform_linear(channels, .5, {0, 1, 0}, 1.);
    constexpr std::array<Index, 1> shifts{3};
    spatial_smoothing<T>(full.dl_tensor(),
                         array,
                         smoothed.dl_tensor(),
                         shifts,
                         false,
                         stream.value);
    scan(smoothed.dl_tensor(), b.dl_tensor());
    resolved();
    constexpr L tolerance = sizeof(T) == 4 ? 5e-7L : 1e-14L;
    for (Index r = 0; r < reduced_channels; ++r)
      for (Index c = 0; c < reduced_channels; ++c) {
        Z expected{};
        for (Index shift = 0; shift < 3; ++shift)
          expected += coherent(r + shift) * std::conj(coherent(c + shift));
        expected = expected / 3.L + (r == c ? 0.05L : 0.L);
        require(std::abs(Z(reduced[r * reduced_channels + c]) - expected) < tolerance,
                "Smoothed covariance matches independent translated coherent looks");
      }
  }

  void counted_and_bounded() {
    using Value = std::complex<float>;
    // No row in either replay is eligible to read these device allocations.
    DeviceBuffer<Value> eigenvectors(12);
    DeviceBuffer<float> eigenvalues(6);
    Buffer<Value> steering(4);
    Buffer<float> spectrum(12), directions(6);
    Buffer<int32_t> models(3);
    Buffer<Index> rows(1);
    Buffer<uint32_t> outcomes(3), row_status(1);
    std::fill_n(spectrum.data, spectrum.size, -1.f);
    rows[0] = 2;
    models[0] = 0;
    models[1] = -1;
    models[2] = 1;
    constexpr DLDevice device{kDLCUDA, 0};
    const auto e =
        curf::make_tensor_descriptor(eigenvectors.data, std::array<Index, 3>{3, 2, 2}, device);
    const auto lambda =
        curf::make_tensor_descriptor(eigenvalues.data, std::array<Index, 2>{3, 2}, device);
    const auto d = view(directions, std::array<Index, 2>{2, 3});
    const auto a = view(steering, std::array<Index, 2>{2, 2});
    const auto p = matrix(spectrum, 3, 2, 4, 2, 1);
    const auto sources = vector_view(models, 3);
    const auto status = vector_view(outcomes, 3);
    const auto n = scalar(rows, {kDLInt, 64, 1});
    const auto r = scalar(row_status, {kDLUInt, 32, 1});
    Stream stream;
    const auto requirements =
        music_spectrum_from_eigendecomposition_requirements<float>(lambda.dl_tensor(),
                                                                   e.dl_tensor(),
                                                                   a.dl_tensor(),
                                                                   nullptr,
                                                                   n,
                                                                   sources.dl_tensor());
    require(requirements.output.shape == std::vector<Index>{3, 2} &&
                requirements.row_count_status && requirements.row_count_status->shape.empty(),
            "Count-aware MUSIC requirements");
    const auto sizing =
        estimate_music_from_eigendecomposition_requirements<float>(lambda.dl_tensor(),
                                                                   e.dl_tensor(),
                                                                   a.dl_tensor(),
                                                                   d.dl_tensor(),
                                                                   nullptr,
                                                                   n,
                                                                   sources.dl_tensor(),
                                                                   0)
            .selection;
    require(sizing.angles.shape == std::vector<Index>{3, 0, 2} &&
                sizing.angles.storage_bytes == 0 && sizing.row_count_status &&
                sizing.written_count.storage_bytes == 3 * sizeof(Index),
            "Bounded angle allocation metadata");
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    music_spectrum_from_eigendecomposition<float>(lambda.dl_tensor(),
                                                  e.dl_tensor(),
                                                  a.dl_tensor(),
                                                  nullptr,
                                                  n,
                                                  sources.dl_tensor(),
                                                  p.dl_tensor(),
                                                  status.dl_tensor(),
                                                  r,
                                                  stream.value);
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphLaunch(exec, stream.value));
    check(cudaStreamSynchronize(stream.value));
    require(outcomes[0] == CURF_SUBSPACE_SUCCESS &&
                outcomes[1] == CURF_SUBSPACE_INVALID_SOURCE_COUNT &&
                outcomes[2] == CURF_SUBSPACE_INACTIVE_ROW && row_status[0] == 0,
            "Model and capacity guard uninitialized eigenpairs");
    for (Index i = 0; i < 12; ++i)
      require(spectrum[i] == (i % 2 ? 0.f : -1.f), "Counted spectrum preserves stride gaps");
    rows[0] = -1;
    check(cudaGraphLaunch(exec, stream.value));
    check(cudaStreamSynchronize(stream.value));
    require(row_status[0] == CURF_ROW_COUNT_STATUS_INVALID_COUNT &&
                outcomes[0] == CURF_SUBSPACE_INACTIVE_ROW,
            "Replayed collection count failure");
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
  }

  void music_model_larger_than_scan() {
    Buffer<std::complex<float>> covariance(9), steering(3);
    Buffer<float> directions(3), azimuth_elevation(4), power(1);
    Buffer<int32_t> models(1);
    Buffer<Index> written(1);
    Buffer<uint8_t> overflow(1);
    Buffer<uint32_t> outcomes(1);
    covariance[0] = {1, 0};
    covariance[4] = {2, 0};
    covariance[8] = {3, 0};
    steering[0] = {1, 0};
    directions[0] = 1.f;
    models[0] = 2;
    const auto r = view(covariance, std::array<Index, 2>{3, 3});
    const auto a = view(steering, std::array<Index, 2>{1, 3});
    const auto d = view(directions, std::array<Index, 2>{1, 3});
    const auto angles = view(azimuth_elevation, std::array<Index, 2>{2, 2});
    const auto spectrum = vector_view(power, 1);
    const auto source_count = scalar(models, {kDLInt, 32, 1});
    const auto count = scalar(written, {kDLInt, 64, 1});
    const auto excess = scalar(overflow, {kDLUInt, 8, 1});
    const auto status = scalar(outcomes, {kDLUInt, 32, 1});
    Stream stream;
    const auto estimate = [&](const auto& model) {
      estimate_music_from_covariance<float>(r.dl_tensor(),
                                            a.dl_tensor(),
                                            d.dl_tensor(),
                                            model,
                                            spectrum.dl_tensor(),
                                            angles.dl_tensor(),
                                            count,
                                            excess,
                                            status,
                                            0,
                                            PartialAngleResults::top_results,
                                            radar_boresight,
                                            stream.value);
      check(cudaStreamSynchronize(stream.value));
      require(outcomes[0] == CURF_ANGLE_SELECTION_INCOMPLETE && written[0] == 1 &&
                  overflow[0] == 0 && std::isnan(azimuth_elevation[2]),
              "Combined MUSIC scan smaller than model");
    };
    estimate(2);
    estimate(source_count);

    Buffer<uint8_t> scan_mask(1);
    const auto mask = vector_view(scan_mask, 1);
    estimate_music_from_covariance<float>(r.dl_tensor(),
                                          a.dl_tensor(),
                                          d.dl_tensor(),
                                          mask.dl_tensor(),
                                          nullptr,
                                          2,
                                          spectrum.dl_tensor(),
                                          angles.dl_tensor(),
                                          count,
                                          excess,
                                          status,
                                          nullptr,
                                          0,
                                          PartialAngleResults::top_results,
                                          radar_boresight,
                                          stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(outcomes[0] == CURF_ANGLE_SELECTION_INCOMPLETE && written[0] == 0 && overflow[0] == 0 &&
                std::isnan(azimuth_elevation[0]) && !power[0],
            "Scan-size shortfall takes precedence when every direction is masked");

    std::fill_n(covariance.data, 9, std::complex<float>{NAN, NAN});
    music_spectrum_from_covariance<float>(r.dl_tensor(),
                                          a.dl_tensor(),
                                          0,
                                          spectrum.dl_tensor(),
                                          status,
                                          stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(outcomes[0] == CURF_SUBSPACE_SUCCESS && power[0] == 0.f,
            "Uniform empty MUSIC model ignores covariance payload");
  }

  void selection_controls() {
    Buffer<double> power(4), directions(12), angles(4);
    Buffer<uint8_t> validity(4), overflow(1);
    Buffer<uint32_t> status(1);
    Buffer<Index> written(1);
    constexpr std::array azimuth{-.7, .2, .25, .8};
    for (Index i = 0; i < 4; ++i) {
      power[i] = 5 - i;
      validity[i] = i != 0;
      directions[3 * i] = std::cos(azimuth[i]);
      directions[3 * i + 1] = std::sin(azimuth[i]);
    }
    const auto p = vector_view(power, 4);
    const auto d = view(directions, std::array<Index, 2>{4, 3});
    const auto mask = vector_view(validity, 4);
    const auto result = view(angles, std::array<Index, 2>{2, 2});
    const auto count = scalar(written, {kDLInt, 64, 1});
    const auto excess = scalar(overflow, {kDLUInt, 8, 1});
    const auto outcome = scalar(status, {kDLUInt, 32, 1});
    Stream stream;
    const auto select = [&](double separation) {
      select_list_angles<double>(p.dl_tensor(),
                                 d.dl_tensor(),
                                 mask.dl_tensor(),
                                 nullptr,
                                 2,
                                 result.dl_tensor(),
                                 count,
                                 excess,
                                 outcome,
                                 nullptr,
                                 separation,
                                 PartialAngleResults::require_complete,
                                 radar_boresight,
                                 stream.value);
    };
    select(0);
    check(cudaStreamSynchronize(stream.value));
    require(written[0] == 2 && std::abs(angles[2] - .25) < 1e-12,
            "Zero minimum separation keeps the neighboring peak");
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    select(.1);
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    const auto replay = [&] {
      check(cudaGraphLaunch(executable, stream.value));
      check(cudaStreamSynchronize(stream.value));
    };
    replay();
    require(status[0] == CURF_ANGLE_SELECTION_SUCCESS && written[0] == 2 && !overflow[0] &&
                std::abs(angles[0] - .2) < 1e-12 && std::abs(angles[2] - .8) < 1e-12,
            "Selection masks the highest peak and suppresses its winning neighbor");
    power[1] = power[3] = 5;
    replay();
    require(written[0] == 2 && std::abs(angles[0] - .2) < 1e-12,
            "An exact score tie uses the lower scan index");
    power[3] = std::nextafter(power[1], std::numeric_limits<double>::infinity());
    replay();
    require(written[0] == 2 && std::abs(angles[0] - .8) < 1e-12,
            "Distinct representable supplied scores use their numerical rank");
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
  }

  void residual_batches_and_mask() {
    using Value = std::complex<double>;
    Buffer<Value> samples(6), response(6), steering(3);
    Buffer<double> angles(4), residual(2), spectrum(2);
    Buffer<uint32_t> status(2);
    Buffer<uint8_t> validity(2);
    const auto array = uniform_linear(3, .5, {0, 1, 0}, 1.);
    for (Index item = 0; item < 2; ++item) {
      const double u = .4 * item;
      angles[2 * item] = std::asin(u);
      for (Index channel = 0; channel < 3; ++channel)
        response[item * 3 + channel] = samples[item * 3 + channel] =
            std::polar(1., std::numbers::pi * u * channel);
    }
    std::fill_n(steering.data, 3, Value{1, 0});
    validity[0] = validity[1] = 1;
    const auto x = view(samples, std::array<Index, 3>{2, 3, 1});
    const auto expected = view(response, std::array<Index, 2>{2, 3});
    const auto baseline = view(angles, std::array<Index, 2>{2, 2});
    const auto mask = view(validity, std::array<Index, 2>{2, 1});
    const auto out = vector_view(residual, 2);
    const auto st = vector_view(status, 2);
    const auto a = view(steering, std::array<Index, 2>{1, 3});
    const auto p = view(spectrum, std::array<Index, 2>{2, 1});
    Stream stream;
    const auto direct = [&] {
      rank_one_residual<double>(x.dl_tensor(),
                                expected.dl_tensor(),
                                mask.dl_tensor(),
                                nullptr,
                                out.dl_tensor(),
                                st.dl_tensor(),
                                nullptr,
                                stream.value);
    };
    const auto geometric = [&] {
      rank_one_residual_from_angles<double>(x.dl_tensor(),
                                            baseline.dl_tensor(),
                                            mask.dl_tensor(),
                                            array,
                                            radar_boresight,
                                            nullptr,
                                            out.dl_tensor(),
                                            st.dl_tensor(),
                                            nullptr,
                                            stream.value);
    };
    refuses_capture(stream.value,
                    geometric,
                    "Angle-derived residual refuses capture before submitting work");
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    direct();
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    const auto replay = [&] {
      check(cudaGraphLaunch(executable, stream.value));
      check(cudaStreamSynchronize(stream.value));
    };
    replay();
    require(!status[0] && !status[1] && residual[0] < 1e-12 && residual[1] < 1e-12,
            "Each snapshot uses its own response");
    geometric();
    check(cudaStreamSynchronize(stream.value));
    require(!status[0] && !status[1] && residual[0] < 1e-12 && residual[1] < 1e-12,
            "Each snapshot uses its own baseline angle");
    std::fill_n(response.data, 3, Value{});
    validity[1] = 0;
    replay();
    require(status[0] == CURF_SUBSPACE_INVALID_DATA && std::isnan(residual[0]) &&
                status[1] == CURF_SUBSPACE_NO_VALID_LOOKS && std::isnan(residual[1]),
            "Zero norm and excluded looks produce distinct residual outcomes");
    geometric();
    check(cudaStreamSynchronize(stream.value));
    require(!status[0] && status[1] == CURF_SUBSPACE_NO_VALID_LOOKS && std::isnan(residual[1]),
            "Angle-derived residual publishes no valid looks");
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    validity[0] = 0;
    std::fill_n(samples.data, 6, Value{NAN, NAN});
    music_spectrum_from_snapshots<double>(x.dl_tensor(),
                                          mask.dl_tensor(),
                                          a.dl_tensor(),
                                          nullptr,
                                          nullptr,
                                          1,
                                          p.dl_tensor(),
                                          st.dl_tensor(),
                                          nullptr,
                                          stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(status[0] == CURF_SUBSPACE_NO_VALID_LOOKS &&
                status[1] == CURF_SUBSPACE_NO_VALID_LOOKS && !spectrum[0] && !spectrum[1],
            "Masked snapshot covariance ignores all excluded samples");
    Buffer<Index> valid_rows(2);
    Buffer<uint32_t> row_status(2);
    valid_rows[1] = 1;
    for (Index channel = 0; channel < 3; ++channel) samples[3 + channel] = {1, 0};
    const auto counted_x = view(samples, std::array<Index, 4>{2, 1, 3, 1});
    const auto counted_out = view(residual, std::array<Index, 2>{2, 1});
    const auto counted_status = view(status, std::array<Index, 2>{2, 1});
    const auto rows = vector_view(valid_rows, 2);
    const auto row_flags = vector_view(row_status, 2);
    const auto shared_angle = vector_view(angles, 2);
    rank_one_residual_from_angles<double>(counted_x.dl_tensor(),
                                          shared_angle.dl_tensor(),
                                          nullptr,
                                          array,
                                          radar_boresight,
                                          rows.dl_tensor(),
                                          counted_out.dl_tensor(),
                                          counted_status.dl_tensor(),
                                          row_flags.dl_tensor(),
                                          stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(status[0] == CURF_SUBSPACE_INACTIVE_ROW && std::isnan(residual[0]) && !status[1] &&
                residual[1] < 1e-12 && !row_status[0] && !row_status[1],
            "Shared angle works when only a later collection is active");
  }

  void two_source_linear() {
    using Value = std::complex<double>;
    constexpr Index channels = 8;
    constexpr std::array projections{-.25, .25};
    Buffer<Value> vectors(channels * channels), steering(2 * channels);
    Buffer<double> eigenvalues(channels), directions(6), angles(4);
    Buffer<int32_t> sources(1);
    Buffer<Index> written(1);
    Buffer<uint8_t> overflow(1);
    Buffer<uint32_t> status(1), eft_status(1);
    constexpr std::array<Index, channels> modes{0, 2, 3, 4, 5, 6, 7, 1};
    for (Index channel = 0; channel < channels; ++channel) {
      eigenvalues[channel] = channel < channels - 2 ? 1 : channel == channels - 2 ? 10 : 30;
      for (Index mode = 0; mode < channels; ++mode)
        vectors[channel * channels + mode] =
            std::polar(1. / std::sqrt(channels),
                       2 * std::numbers::pi * channel * modes[mode] / channels);
      for (Index source = 0; source < 2; ++source) {
        const double u = projections[source];
        directions[source * 3] = std::sqrt(1 - u * u);
        directions[source * 3 + 1] = u;
        steering[source * channels + channel] = std::polar(1., std::numbers::pi * u * channel);
      }
    }
    const auto e = view(vectors, std::array{channels, channels});
    const auto values = vector_view(eigenvalues, channels);
    const auto a = view(steering, std::array{Index{2}, channels});
    const auto d = view(directions, std::array<Index, 2>{2, 3});
    const auto result = view(angles, std::array<Index, 2>{2, 2});
    const auto num = scalar(sources, {kDLInt, 32, 1});
    const auto n = scalar(written, {kDLInt, 64, 1});
    const auto o = scalar(overflow, {kDLUInt, 8, 1});
    const auto st = scalar(status, {kDLUInt, 32, 1});
    const auto array = uniform_linear(channels, .5, {0, 1, 0}, 1.);
    Stream stream;
    const auto eft_outcome = scalar(eft_status, {kDLUInt, 32, 1});
    estimate_num_sources_eft<double>(values.dl_tensor(),
                                     std::int64_t{64},
                                     num,
                                     eft_outcome,
                                     stream.value);
    estimate_music_from_eigendecomposition<double>(values.dl_tensor(),
                                                   e.dl_tensor(),
                                                   a.dl_tensor(),
                                                   d.dl_tensor(),
                                                   num,
                                                   nullptr,
                                                   result.dl_tensor(),
                                                   n,
                                                   o,
                                                   st,
                                                   0,
                                                   PartialAngleResults::require_complete,
                                                   radar_boresight,
                                                   stream.value);
    const auto verify = [&](bool ordered) {
      check(cudaStreamSynchronize(stream.value));
      require(eft_status[0] == CURF_EFT_SUCCESS && sources[0] == 2,
              "EFT returns two sources for two separated eigenvalues");
      require(!status[0] && written[0] == 2 && !overflow[0],
              "Two-source ULA estimates are complete");
      const double first = std::sin(angles[0]), second = std::sin(angles[2]);
      require(std::abs(std::min(first, second) - projections[0]) < 1e-5 &&
                  std::abs(std::max(first, second) - projections[1]) < 1e-5 &&
                  (!ordered || first > second),
              "Both ULA directions resolve and Bartlett ranks the stronger source first");
    };
    verify(false);
    for (const auto ordering : {DirectionOrdering::native, DirectionOrdering::bartlett_power}) {
      estimate_root_music_from_eigendecomposition<double>(values.dl_tensor(),
                                                          e.dl_tensor(),
                                                          array,
                                                          {1, 0, 0},
                                                          num,
                                                          result.dl_tensor(),
                                                          n,
                                                          o,
                                                          st,
                                                          ordering,
                                                          PartialAngleResults::require_complete,
                                                          radar_boresight,
                                                          stream.value);
      verify(ordering == DirectionOrdering::bartlett_power);
      estimate_esprit_from_eigendecomposition<double>(values.dl_tensor(),
                                                      e.dl_tensor(),
                                                      array,
                                                      {1, 0, 0},
                                                      num,
                                                      result.dl_tensor(),
                                                      n,
                                                      o,
                                                      st,
                                                      ordering,
                                                      PartialAngleResults::require_complete,
                                                      radar_boresight,
                                                      stream.value);
      verify(ordering == DirectionOrdering::bartlett_power);
    }
    const std::array<Index, 2> left{0, 1}, right{1, 2}, nonuniform{1, 3};
    const auto refuses = [](auto&& operation) {
      try {
        operation();
      } catch (const curf::Error& error) {
        return error.status() == CURF_ERROR_INVALID_ARGUMENT;
      }
      return false;
    };
    auto reordered = array;
    std::swap(reordered.positions[1], reordered.positions[3]);
    require(refuses([&] {
              estimate_esprit_explicit_from_eigendecomposition_requirements<double>(
                  values.dl_tensor(),
                  e.dl_tensor(),
                  reordered,
                  {1, 0, 0},
                  left,
                  right,
                  2,
                  2);
            }),
            "Explicit ESPRIT refuses stale channel pairs after aperture reordering");
    require(refuses([&] {
              estimate_esprit_explicit_from_eigendecomposition_requirements<double>(
                  values.dl_tensor(),
                  e.dl_tensor(),
                  array,
                  {1, 0, 0},
                  left,
                  nonuniform,
                  2,
                  2);
            }),
            "Explicit ESPRIT refuses mismatched translations");
    require(refuses([&] {
              estimate_esprit_dual_explicit_from_eigendecomposition_requirements<double>(
                  values.dl_tensor(),
                  e.dl_tensor(),
                  array,
                  {1, 0, 0},
                  left,
                  right,
                  left,
                  right,
                  2,
                  2);
            }),
            "Dual ESPRIT refuses collinear translations");
  }

  void esprit_ordering() {
    constexpr Index channels = 8;
    constexpr std::array<L, 2> projection{-.25L, .32L}, damping{.96L, .74L};
    const auto mode = [&](Index source, Index c) {
      return std::pow(damping[source], c) * polar(pi * projection[source] * c);
    };
    Buffer<std::complex<double>> covariance(channels * channels);
    Buffer<double> angles(4);
    Buffer<Index> written(1);
    Buffer<uint8_t> overflow(1);
    Buffer<uint32_t> status(1);
    for (Index r = 0; r < channels; ++r)
      for (Index c = 0; c < channels; ++c) {
        const Z entry =
            mode(0, r) * std::conj(mode(0, c)) + 20.L * mode(1, r) * std::conj(mode(1, c));
        covariance[r * channels + c] = static_cast<std::complex<double>>(entry);
      }
    const auto response_power = [&](Index direction) {
      std::array<Z, 2> projection_onto_modes{};
      for (Index source = 0; source < 2; ++source)
        for (Index c = 0; c < channels; ++c)
          projection_onto_modes[source] += polar(-pi * projection[direction] * c) * mode(source, c);
      return std::norm(projection_onto_modes[0]) + 20.L * std::norm(projection_onto_modes[1]);
    };
    require(response_power(1) > response_power(0),
            "The scalar Bartlett reference ranks mode 1 first");
    const auto statistic = matrix(covariance, channels, channels, channels, 1);
    const auto result = matrix(angles, 2, 2, 2, 1);
    const auto array = uniform_linear(channels, .5, {0, 1, 0}, 1.);
    const auto count = scalar(written, {kDLInt, 64, 1});
    const auto excess = scalar(overflow, {kDLUInt, 8, 1});
    const auto outcome = scalar(status, {kDLUInt, 32, 1});
    Stream stream;
    const auto submit = [&](auto estimate, DirectionOrdering ordering) {
      estimate(statistic.dl_tensor(),
               array,
               Direction{1, 0, 0},
               2,
               result.dl_tensor(),
               count,
               excess,
               outcome,
               ordering,
               PartialAngleResults::require_complete,
               radar_boresight,
               stream.value);
    };
    const auto esprit = [](const auto&... arguments) {
      estimate_esprit_from_covariance<double>(arguments...);
    };
    const auto root_music = [](const auto&... arguments) {
      estimate_root_music_from_covariance<double>(arguments...);
    };
    refuses_capture(
        stream.value,
        [&] { submit(esprit, DirectionOrdering::native); },
        "Covariance ESPRIT refuses capture before submitting work");
    refuses_capture(
        stream.value,
        [&] { submit(root_music, DirectionOrdering::native); },
        "Covariance Root-MUSIC refuses capture before submitting work");
    for (const auto ordering : {DirectionOrdering::native, DirectionOrdering::bartlett_power}) {
      submit(esprit, ordering);
      check(cudaStreamSynchronize(stream.value));
      // The first rotation is closer to the unit circle. The second has more Bartlett power.
      const Index first = ordering == DirectionOrdering::native ? 0 : 1;
      require(status[0] == CURF_SUBSPACE_SUCCESS && written[0] == 2 && !overflow[0] &&
                  std::abs(std::sin(angles[0]) - projection[first]) < 1e-8L &&
                  std::abs(std::sin(angles[2]) - projection[1 - first]) < 1e-8L,
              "ESPRIT uses distinct native rotation and Bartlett response orderings");
    }
  }

  void grid_and_overflow() {
    Buffer<double> power(9), angles(2);
    Buffer<Index> counts(1);
    Buffer<uint8_t> overflow(1);
    Buffer<uint32_t> status(1);
    const std::array az{-0.5, 0., 0.5}, el{-0.5, 0., 0.5};
    // Separable parabola peaking between grid samples, with valid negative azimuth.
    for (Index r = 0; r < 3; ++r)
      for (Index c = 0; c < 3; ++c)
        power[3 * r + c] = 1 - std::pow(az[r] + .1, 2) - std::pow(el[c] - .2, 2);
    const auto p = view(power, std::array<Index, 2>{3, 3});
    const auto y = view(angles, std::array<Index, 2>{1, 2});
    auto borrowed_axis = az;
    curf_angle_selection_requirements sizing{};
    curf_error error = CURF_ERROR_INIT;
    const auto alias_status =
        curf_select_grid_angles_requirements(&p.dl_tensor(),
                                             borrowed_axis.data(),
                                             borrowed_axis.size(),
                                             el.data(),
                                             el.size(),
                                             nullptr,
                                             nullptr,
                                             1,
                                             nullptr,
                                             0,
                                             CURF_ANGLE_SELECTION_REQUIRE_COMPLETE,
                                             radar_boresight.c_record(),
                                             0,
                                             1,
                                             &sizing,
                                             reinterpret_cast<Index*>(borrowed_axis.data()),
                                             borrowed_axis.size(),
                                             &error);
    require(alias_status == CURF_ERROR_INVALID_ARGUMENT && borrowed_axis == az,
            "Grid sizing refuses to overwrite a borrowed axis");
    const auto empty = view(angles, std::array<Index, 2>{0, 2});
    const auto w = scalar(counts, {kDLInt, 64, 1});
    const auto o = scalar(overflow, {kDLUInt, 8, 1});
    const auto st = scalar(status, {kDLUInt, 32, 1});
    Stream stream;
    const auto select_grid = [&] {
      select_grid_angles<double>(p.dl_tensor(),
                                 az,
                                 el,
                                 nullptr,
                                 nullptr,
                                 1,
                                 y.dl_tensor(),
                                 w,
                                 o,
                                 st,
                                 nullptr,
                                 0,
                                 PartialAngleResults::require_complete,
                                 radar_boresight,
                                 true,
                                 stream.value);
    };
    refuses_capture(stream.value,
                    select_grid,
                    "Grid selection refuses capture before submitting work");
    select_grid();
    check(cudaStreamSynchronize(stream.value));
    require(status[0] == 0 && counts[0] == 1 && std::abs(angles[0] + .1) < 1e-12 &&
                std::abs(angles[1] - .2) < 1e-12,
            "Sub-grid parabolic refinement");
    select_grid_angles<double>(p.dl_tensor(),
                               az,
                               el,
                               nullptr,
                               nullptr,
                               1,
                               empty.dl_tensor(),
                               w,
                               o,
                               st,
                               nullptr,
                               0,
                               PartialAngleResults::top_results,
                               radar_boresight,
                               false,
                               stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(status[0] == CURF_SUBSPACE_INCOMPLETE && overflow[0] == 1 && counts[0] == 0,
            "Zero angle capacity preserves truncation status");
  }
}  // namespace

int main() {
  try {
    linear<float>();
    linear<double>();
    planar();
    coincident_esprit_rotations<float>();
    coincident_esprit_rotations<double>();
    close_coherent_music<float>();
    close_coherent_music<double>();
    counted_and_bounded();
    grid_and_overflow();
    esprit_ordering();
    selection_controls();
    residual_batches_and_mask();
    two_source_linear();
    music_model_larger_than_scan();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
