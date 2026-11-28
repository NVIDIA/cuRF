// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <future>
#include <limits>
#include <string_view>

#include "curf/signal/eigensystem.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using namespace curf::signal;
  using namespace curf_test;
  using Index = std::int64_t;
  constexpr DLDevice device{kDLCUDAManaged, 0};

  template <class T>
  void eigen() {
    using Complex = std::complex<T>;
    const std::array<Complex, 3> direction{{{1, 0}, {0, 1}, {2, 0}}};
    Buffer<Complex> input(140), vector(140);
    Buffer<T> value(32);
    Buffer<Index> rows(2);
    Buffer<std::uint32_t> status(8), row_status(2);
    const std::array<Index, 4> matrices{2, 3, 3, 3}, strides{66, 20, 1, 5};
    const std::array<Index, 3> spectra{2, 3, 3}, value_strides{16, 5, 1};
    const std::array<Index, 2> items{2, 3};
    const auto x =
        curf::make_tensor_descriptor(input.data, matrices, strides, device, sizeof(Complex));
    const auto v =
        curf::make_tensor_descriptor(vector.data, matrices, strides, device, sizeof(Complex));
    const auto w =
        curf::make_tensor_descriptor(value.data, spectra, value_strides, device, sizeof(T));
    const auto flag = curf::make_tensor_descriptor(status.data, items, device);
    const auto count = vector_view(rows, 2), row_flag = vector_view(row_status, 2);
    rows[0] = 2;
    rows[1] = 4;
    std::fill_n(input.data, input.size, Complex{std::numeric_limits<T>::quiet_NaN(), 0});
    for (Index r = 0; r < 3; ++r)
      for (Index c = 0; c < 3; ++c)
        input[1 + r + c * 5] =
            direction[r] * std::conj(direction[c]) + (r == c ? Complex{2, 0} : Complex{});
    const auto sizing =
        covariance_eigendecompose_requirements<T>(x.dl_tensor(), true, count.dl_tensor());
    require(
        sizing.eigenvectors &&
            sizing.eigenvectors->shape == std::vector<Index>(matrices.begin(), matrices.end()) &&
            sizing.row_count_status && sizing.row_count_status->storage_bytes == 8,
        "Eigenpair query matches execution");
    Stream stream;
    covariance_eigendecompose<T>(x.dl_tensor(),
                                 count.dl_tensor(),
                                 w.dl_tensor(),
                                 v.dl_tensor(),
                                 flag.dl_tensor(),
                                 row_flag.dl_tensor(),
                                 stream.value);
    require(status[0] == CURF_EIGENSYSTEM_SUCCESS && status[1] == CURF_EIGENSYSTEM_INVALID_MATRIX &&
                row_status[0] == CURF_ROW_COUNT_STATUS_SUCCESS &&
                row_status[1] == CURF_ROW_COUNT_STATUS_INVALID_COUNT,
            "Eigenpair outcomes");
    constexpr long double tolerance = sizeof(T) == 4 ? 2e-5L : 2e-13L;
    const std::array<Index, 3> expected{2, 2, 8};
    for (Index c = 0; c < 3; ++c) {
      require(std::abs(static_cast<long double>(value[1 + c]) - expected[c]) < tolerance,
              "Ascending eigenvalues including repeated roots");
      for (Index r = 0; r < 3; ++r) {
        Z residual{};
        Z gram{};
        for (Index k = 0; k < 3; ++k) {
          residual += Z(input[1 + r + 5 * k]) * Z(vector[1 + k + 5 * c]);
          gram += std::conj(Z(vector[1 + k + 5 * r])) * Z(vector[1 + k + 5 * c]);
        }
        require(std::abs(residual - Z(vector[1 + r + 5 * c]) *
                                        static_cast<long double>(value[1 + c])) < tolerance &&
                    std::abs(gram - Z(r == c ? 1 : 0)) < tolerance,
                "Eigenvector columns satisfy residual and orthogonality checks");
      }
    }
    for (Index b = 0; b < 2; ++b)
      for (Index n = 0; n < 3; ++n) {
        if (b == 0 && n == 0) continue;
        if (b || n == 2)
          require(status[b * 3 + n] == CURF_EIGENSYSTEM_INACTIVE, "Inactive outcome");
        for (Index c = 0; c < 3; ++c) {
          require(value[1 + b * 16 + n * 5 + c] == T{}, "Zero non-success eigenvalues");
          for (Index r = 0; r < 3; ++r)
            require(vector[1 + b * 66 + n * 20 + r + c * 5] == Complex{},
                    "Zero non-success vectors");
        }
      }
    // Replace NaN with a finite but non-Hermitian active matrix.
    for (Index r = 0; r < 3; ++r)
      for (Index c = 0; c < 3; ++c) input[21 + r + c * 5] = {r == c ? T{1} : T{}, T{}};
    input[22] = {1, 0};
    covariance_eigendecompose<T>(x.dl_tensor(),
                                 count.dl_tensor(),
                                 w.dl_tensor(),
                                 nullptr,
                                 flag.dl_tensor(),
                                 row_flag.dl_tensor(),
                                 stream.value);
    require(status[1] == CURF_EIGENSYSTEM_INVALID_MATRIX &&
                std::abs(static_cast<long double>(value[3]) - 8) < tolerance,
            "Values-only route");

    const auto zero =
        curf::make_tensor_descriptor(input.data, std::array<Index, 4>{2, 0, 3, 3}, device);
    const auto zero_values =
        curf::make_tensor_descriptor(value.data, std::array<Index, 3>{2, 0, 3}, device);
    const auto zero_flags =
        curf::make_tensor_descriptor(status.data, std::array<Index, 2>{2, 0}, device);
    rows[0] = 0;
    rows[1] = 1;
    covariance_eigendecompose<T>(zero.dl_tensor(),
                                 count.dl_tensor(),
                                 zero_values.dl_tensor(),
                                 nullptr,
                                 zero_flags.dl_tensor(),
                                 row_flag.dl_tensor(),
                                 stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(row_status[0] == 0 && row_status[1] == CURF_ROW_COUNT_STATUS_INVALID_COUNT,
            "Eigensystem publishes status at zero row capacity");

    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeGlobal));
    const auto rejected = curf_covariance_eigendecompose(&x.dl_tensor(),
                                                         &count.dl_tensor(),
                                                         &w.dl_tensor(),
                                                         nullptr,
                                                         &flag.dl_tensor(),
                                                         &row_flag.dl_tensor(),
                                                         stream.value,
                                                         nullptr);
    cudaGraph_t graph = nullptr;
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphDestroy(graph));
    require(rejected == CURF_ERROR_NOT_SUPPORTED, "Eager solver rejects capture");
  }

  template <class T>
  void unrepresentable_eigenvalue() {
    using Complex = std::complex<T>;
    Buffer<Complex> input(8), vectors(8);
    Buffer<T> values(4);
    Buffer<std::uint32_t> status(2);
    const T entry = std::numeric_limits<T>::max() * T{0.75};
    std::fill_n(input.data, 4, Complex{entry, 0});
    input[4] = {2, 0};
    input[7] = {3, 0};
    Stream stream;
    for (const Index items : {1, 2}) {
      const std::array<Index, 3> matrices{items, 2, 2};
      const std::array<Index, 2> spectra{items, 2};
      const auto x = curf::make_tensor_descriptor(input.data, matrices, device);
      const auto v = curf::make_tensor_descriptor(vectors.data, matrices, device);
      const auto w = curf::make_tensor_descriptor(values.data, spectra, device);
      const auto flags = vector_view(status, items);
      for (const bool eigenpairs : {false, true}) {
        std::fill_n(vectors.data, vectors.size, Complex{99, 99});
        std::fill_n(values.data, values.size, T{99});
        std::fill_n(status.data, status.size, 99u);
        covariance_eigendecompose<T>(x.dl_tensor(),
                                     w.dl_tensor(),
                                     eigenpairs ? &v.dl_tensor() : nullptr,
                                     flags.dl_tensor(),
                                     stream.value);
        check(cudaStreamSynchronize(stream.value));
        require(status[0] == CURF_EIGENSYSTEM_BACKEND_ITEM_FAILURE ||
                    status[0] == CURF_EIGENSYSTEM_NO_CONVERGENCE,
                "Finite Hermitian input with an unrepresentable eigenvalue fails in the solver");
        require(values[0] == T{} && values[1] == T{}, "Failed solver item zeros eigenvalues");
        if (eigenpairs)
          require(std::all_of(vectors.data,
                              vectors.data + 4,
                              [](Complex value) { return value == Complex{}; }),
                  "Failed solver item zeros eigenvectors");
        if (items == 1) continue;
        require(status[1] == CURF_EIGENSYSTEM_SUCCESS && values[2] == 2 && values[3] == 3,
                "A reported item failure preserves a valid neighboring solve");
        if (!eigenpairs) continue;
        constexpr T tolerance = 8 * std::numeric_limits<T>::epsilon();
        for (Index col = 0; col < 2; ++col) {
          const Complex top = vectors[4 + col], bottom = vectors[6 + col];
          const T lambda = values[2 + col];
          require(std::abs((T{2} - lambda) * top) < tolerance &&
                      std::abs((T{3} - lambda) * bottom) < tolerance &&
                      std::abs(std::norm(top) + std::norm(bottom) - T{1}) < tolerance,
                  "Neighbor eigenvectors satisfy the diagonal solve and have unit norm");
        }
        require(std::abs(std::conj(vectors[4]) * vectors[5] + std::conj(vectors[6]) * vectors[7]) <
                    tolerance,
                "Neighbor eigenvectors are orthogonal");
      }
    }
  }

  void scalar_eigen() {
    Buffer<std::complex<double>> covariance(1), vectors(1);
    Buffer<double> eigenvalues(1);
    Buffer<std::uint32_t> outcome(1);
    const auto x = matrix(covariance, 1, 1, 3, 7);
    const auto v = matrix(vectors, 1, 1, 2, 8);
    const auto w = vector_view(eigenvalues, 1);
    const DLTensor status{outcome.data, device, 0, {kDLUInt, 32, 1}, nullptr, nullptr, 0};
    covariance[0] = {-3, 0};
    Stream stream;
    covariance_eigendecompose<double>(x.dl_tensor(),
                                      w.dl_tensor(),
                                      v.dl_tensor(),
                                      status,
                                      stream.value);
    require(
        outcome[0] == CURF_EIGENSYSTEM_SUCCESS && eigenvalues[0] == -3 && std::abs(vectors[0]) == 1,
        "One-channel indefinite Hermitian matrix");
    require(curf_covariance_eigendecompose(&x.dl_tensor(),
                                           nullptr,
                                           &w.dl_tensor(),
                                           &x.dl_tensor(),
                                           &status,
                                           nullptr,
                                           stream.value,
                                           nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Alias between covariance and vector output is rejected");
  }

  void eft_contract() {
    Buffer<double> spectrum(40);
    Buffer<Index> looks(8), rows(2);
    Buffer<std::int32_t> counts(8);
    Buffer<std::uint32_t> status(8), row_status(2);
    const std::array<Index, 3> shape{2, 4, 4};
    const std::array<Index, 2> items{2, 4};
    const auto w = curf::make_tensor_descriptor(spectrum.data, shape, device);
    const auto k = curf::make_tensor_descriptor(looks.data, items, device);
    const auto count = curf::make_tensor_descriptor(counts.data, items, device);
    const auto flag = curf::make_tensor_descriptor(status.data, items, device);
    const auto row = vector_view(rows, 2), row_flag = vector_view(row_status, 2);
    std::fill_n(spectrum.data, spectrum.size, std::numeric_limits<double>::quiet_NaN());
    for (Index c = 0; c < 4; ++c) {
      spectrum[c] = 1;
      spectrum[4 + c] = c == 3 ? 100 : 1;
    }
    rows[0] = 3;
    rows[1] = -1;
    looks[0] = looks[1] = 64;
    looks[2] = 3;
    Stream stream;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeGlobal));
    estimate_num_sources_eft<double>(w.dl_tensor(),
                                     k.dl_tensor(),
                                     row.dl_tensor(),
                                     count.dl_tensor(),
                                     flag.dl_tensor(),
                                     row_flag.dl_tensor(),
                                     stream.value);
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    for (int pass = 0; pass < 3; ++pass) {
      looks[2] = pass == 0 ? 3 : pass == 1 ? 0 : -2;
      if (pass == 1)
        for (Index c = 0; c < 8; ++c) spectrum[c] *= 1e-200;
      check(cudaGraphLaunch(executable, stream.value));
      check(cudaStreamSynchronize(stream.value));
      require(counts[0] == 0 && counts[1] == 1 && status[0] == CURF_EFT_SUCCESS &&
                  status[1] == CURF_EFT_SUCCESS,
              "Distinguish no-source success and a detected source");
      const std::array expected{CURF_EFT_INSUFFICIENT_LOOKS,
                                CURF_EFT_NO_VALID_LOOKS,
                                CURF_EFT_INVALID_LOOK_COUNT};
      require(counts[2] == 0 && status[2] == expected[pass], "EFT look-count failure status");
      for (Index i = 3; i < 8; ++i)
        require(counts[i] == 0 && status[i] == CURF_EFT_INACTIVE,
                "EFT never reads inactive ranges");
      require(row_status[0] == 0 && row_status[1] == CURF_ROW_COUNT_STATUS_INVALID_COUNT,
              "EFT keeps collection errors separate");
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    looks[2] = 64;  // NaN spectrum, now eligible for examination.
    estimate_num_sources_eft<double>(w.dl_tensor(),
                                     k.dl_tensor(),
                                     row.dl_tensor(),
                                     count.dl_tensor(),
                                     flag.dl_tensor(),
                                     row_flag.dl_tensor(),
                                     .01,
                                     4,
                                     1,
                                     stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(counts[0] == 1 && counts[2] == 0 && status[2] == CURF_EFT_INVALID_SPECTRUM,
            "The minimum count applies only to successful estimates");
    estimate_num_sources_eft<double>(w.dl_tensor(),
                                     64,
                                     row.dl_tensor(),
                                     count.dl_tensor(),
                                     flag.dl_tensor(),
                                     row_flag.dl_tensor(),
                                     stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(counts[0] == 0 && counts[1] == 1 && status[2] == CURF_EFT_INVALID_SPECTRUM &&
                row_status[1] == CURF_ROW_COUNT_STATUS_INVALID_COUNT,
            "Uniform looks use the same default controls and row-count validation");
    require(curf_estimate_num_sources_eft_uniform(&w.dl_tensor(),
                                                  -1,
                                                  nullptr,
                                                  &count.dl_tensor(),
                                                  &flag.dl_tensor(),
                                                  nullptr,
                                                  .01,
                                                  4,
                                                  0,
                                                  stream.value,
                                                  nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "A negative uniform count fails host validation");
  }

  template <class T>
  void solver_batches() {
    using Complex = std::complex<T>;
    // Independent covariance with clustered roots, formed from explicit complex looks.
    constexpr Index looks = 40;
    for (const Index channels : {1, 2, 3, 4, 8, 16, 32}) {
      const Index items = channels == 3 ? 260 : 3;
      const Index cells = channels * channels;
      Buffer<Complex> samples(items * cells), vectors(items * cells);
      Buffer<T> values(items * channels), second_values(items * channels);
      Buffer<std::uint32_t> status(items), second_status(items);
      const auto x = curf::make_tensor_descriptor(samples.data,
                                                  std::array<Index, 3>{items, channels, channels},
                                                  device);
      const auto v = curf::make_tensor_descriptor(vectors.data,
                                                  std::array<Index, 3>{items, channels, channels},
                                                  device);
      const auto w =
          curf::make_tensor_descriptor(values.data, std::array<Index, 2>{items, channels}, device);
      const auto second_w = curf::make_tensor_descriptor(second_values.data,
                                                         std::array<Index, 2>{items, channels},
                                                         device);
      const auto status_view = vector_view(status, items),
                 second_view = vector_view(second_status, items);
      for (Index b = 0; b < items; ++b)
        for (Index r = 0; r < channels; ++r)
          for (Index c = 0; c < channels; ++c) {
            Z covariance{};
            const auto sample = [&](Index channel, Index k) {
              return Z((channel * 31 + k * 7 + b) % 17 - 8, (channel * 13 + k * 5 + b) % 19 - 9);
            };
            for (Index k = 0; k < looks; ++k) covariance += sample(r, k) * std::conj(sample(c, k));
            covariance = covariance / static_cast<L>(looks) / 4096.L;
            if (r == c) covariance += 2.L;
            samples[b * cells + r * channels + c] = static_cast<Complex>(covariance);
          }
      Stream primary, secondary;
      const auto full = [&] {
        covariance_eigendecompose<T>(x.dl_tensor(),
                                     w.dl_tensor(),
                                     v.dl_tensor(),
                                     status_view.dl_tensor(),
                                     primary.value);
      };
      const auto scalar = [&] {
        covariance_eigendecompose<T>(x.dl_tensor(),
                                     second_w.dl_tensor(),
                                     nullptr,
                                     second_view.dl_tensor(),
                                     secondary.value);
      };
      if (channels == 3) {
        auto worker = std::async(std::launch::async, scalar);
        full();
        worker.get();
      } else {
        full();
        scalar();
      }
      constexpr L tolerance = sizeof(T) == 4 ? 5e-5L : 4e-13L;
      for (Index b = 0; b < items; ++b) {
        require(status[b] == 0 && second_status[b] == 0,
                "Batched cuSOLVER vector and values-only outcomes");
        for (Index c = 0; c < channels; ++c) {
          const Index eigenvalue = b * channels + c;
          require(
              std::abs(static_cast<L>(values[eigenvalue]) - second_values[eigenvalue]) < tolerance,
              "Batched values agree across solver modes");
          for (Index r = 0; r < channels; ++r) {
            Z residual{}, gram{};
            for (Index k = 0; k < channels; ++k) {
              residual += Z(samples[b * cells + r * channels + k]) *
                          Z(vectors[b * cells + k * channels + c]);
              gram += std::conj(Z(vectors[b * cells + k * channels + r])) *
                      Z(vectors[b * cells + k * channels + c]);
            }
            require(std::abs(residual - Z(vectors[b * cells + r * channels + c]) *
                                            static_cast<L>(values[eigenvalue])) < tolerance &&
                        std::abs(gram - Z(r == c ? 1 : 0)) < tolerance,
                    "Clustered eigenpair residual and orthogonality");
          }
        }
      }
    }
  }

  void matrix_scale() {
    Buffer<std::complex<double>> input(4);
    Buffer<double> values(2);
    Buffer<std::uint32_t> status(1);
    const auto x = matrix(input, 2, 2, 2, 1);
    const auto output = vector_view(values, 2);
    const DLTensor flag{status.data, device, 0, {kDLUInt, 32, 1}, nullptr, nullptr, 0};
    input[0] = {10, 0};
    input[3] = {20, 0};
    Stream stream;
    input[1] = {0, 1e-14};
    covariance_eigendecompose<double>(x.dl_tensor(),
                                      output.dl_tensor(),
                                      nullptr,
                                      flag,
                                      stream.value);
    require(status[0] == 0, "Tiny asymmetry is judged at matrix scale");
    input[1] = {0, 1e-11};
    covariance_eigendecompose<double>(x.dl_tensor(),
                                      output.dl_tensor(),
                                      nullptr,
                                      flag,
                                      stream.value);
    require(status[0] == CURF_EIGENSYSTEM_INVALID_MATRIX && values[0] == 0 && values[1] == 0,
            "Asymmetry beyond matrix-scale tolerance is rejected");
  }

  void eft_scalar_profiles() {
    Buffer<double> spectrum(16);
    Buffer<std::int32_t> sources(1);
    Buffer<std::uint32_t> status(1);
    const DLTensor count{sources.data, device, 0, {kDLInt, 32, 1}, nullptr, nullptr, 0};
    const DLTensor flag{status.data, device, 0, {kDLUInt, 32, 1}, nullptr, nullptr, 0};
    Stream stream;
    const auto submit = [&](Index channels, Index looks = 64, int maximum = 4, int minimum = 0) {
      const auto spectrum_view = vector_view(spectrum, channels);
      estimate_num_sources_eft<double>(spectrum_view.dl_tensor(),
                                       looks,
                                       count,
                                       flag,
                                       .01,
                                       maximum,
                                       minimum,
                                       stream.value);
      check(cudaStreamSynchronize(stream.value));
    };
    std::fill_n(spectrum.data, spectrum.size, 1.);
    submit(1);
    require(status[0] == CURF_EFT_UNSUPPORTED_MODEL && sources[0] == 0,
            "One eigenvalue cannot support EFT");
    submit(2, 64, 4, 2);
    require(status[0] == CURF_EFT_UNSUPPORTED_MODEL, "Minimum above noise-subspace capacity");
    submit(2);
    require(status[0] == 0 && sources[0] == 0, "Two-channel fallback noise result");
    spectrum[1] = 100;
    submit(2);
    require(status[0] == 0 && sources[0] == 1, "Two-channel fallback signal result");
    for (double invalid : {0., -1., 101.}) {
      spectrum[0] = invalid;
      submit(2);
      require(status[0] == CURF_EFT_INVALID_SPECTRUM && sources[0] == 0,
              "Nonpositive or descending spectrum is rejected");
    }

    const std::array<double, 4> unconditioned{1, 1, 60, 100};
    std::copy(unconditioned.begin(), unconditioned.end(), spectrum.data);
    submit(4);
    require(status[0] == 0 && sources[0] == 2, "Two strong signal modes");
    submit(4, 64, 1);
    require(status[0] == 0 && sources[0] == 1, "Upper bound applies after model estimation");
    for (Index i = 0; i < 4; ++i) spectrum[i] *= .001;
    submit(4);
    require(status[0] == 0 && sources[0] == 2, "Positive scaling preserves model order");
    constexpr double delta = 1024;
    for (Index i = 0; i < 4; ++i) spectrum[i] = unconditioned[i] + delta;
    submit(4);
    require(status[0] == 0 && sources[0] == 0, "Additive loading can change model order");
    for (Index i = 0; i < 4; ++i) spectrum[i] -= delta;
    submit(4);
    require(status[0] == 0 && sources[0] == 2, "Known-load shift-back restores model order");

    std::fill_n(spectrum.data, spectrum.size, 1.);
    spectrum[15] = 200;
    submit(16, 63);
    require(status[0] == 0 && sources[0] == 1, "Untabulated look extent uses the fallback");
  }

  template <class T>
  T read(std::istream& stream) {
    T value{};
    stream.read(reinterpret_cast<char*>(&value), sizeof(value));
    require(static_cast<bool>(stream), "Truncated statistical fixture");
    return value;
  }

  std::array<double, 2> wilson95(double fraction, double trials) {
    constexpr double z = 1.96;
    const double denominator = 1 + z * z / trials;
    const double center = (fraction + z * z / (2 * trials)) / denominator;
    const double half_width =
        z * std::sqrt((fraction * (1 - fraction) + z * z / (4 * trials)) / trials) / denominator;
    return {center - half_width, center + half_width};
  }

  template <class T>
  void statistical_case(const std::vector<double>& fixture,
                        std::uint32_t channels,
                        std::uint32_t looks,
                        std::uint32_t sources,
                        std::uint32_t trials,
                        cudaStream_t stream) {
    Buffer<T> eigenvalues(fixture.size());
    std::copy(fixture.begin(), fixture.end(), eigenvalues.data);
    Buffer<std::int32_t> estimates(trials);
    Buffer<std::uint32_t> status(trials);
    const auto spectrum = curf::make_tensor_descriptor(eigenvalues.data,
                                                       std::array<Index, 2>{trials, channels},
                                                       device);
    const auto count = vector_view(estimates, trials), flags = vector_view(status, trials);
    for (double pfa : {.01, .05}) {
      const double target = sizeof(T) == 4 ? static_cast<double>(static_cast<float>(pfa)) : pfa;
      estimate_num_sources_eft<T>(spectrum.dl_tensor(),
                                  static_cast<Index>(looks),
                                  count.dl_tensor(),
                                  flags.dl_tensor(),
                                  target,
                                  4,
                                  0,
                                  stream);
      check(cudaStreamSynchronize(stream));
      std::uint32_t alarms = 0, correct = 0;
      for (std::uint32_t i = 0; i < trials; ++i) {
        require(status[i] == CURF_EFT_SUCCESS, "Positive Wishart spectra are eligible");
        alarms += estimates[i] > 0;
        correct += estimates[i] == static_cast<std::int32_t>(sources);
      }
      const double fraction = static_cast<double>(alarms) / trials;
      const double measured = static_cast<double>(correct) / trials;
      if (!sources) {
        const double error = std::sqrt(pfa * (1 - pfa) * (1.0 / trials + 1.0 / 32768));
        require(std::abs(fraction - pfa) < 4 * error, "Held-out noise false-alarm rate");
        const auto interval = wilson95(fraction, trials);
        std::printf(
            "fp%zu C=%u K=%u target=%.2f false alarms=%u/%u (%.5f, Wilson 95%% [%.5f, %.5f])\n",
            sizeof(T) * 8,
            channels,
            looks,
            pfa,
            alarms,
            trials,
            fraction,
            interval[0],
            interval[1]);
      } else {
        const auto interval = wilson95(measured, trials);
        require(interval[0] >= .95, "Strong orthogonal model-count recovery lower bound");
        std::printf(
            "fp%zu C=%u K=%u target=%.2f sources=%u correct=%u/%u (%.5f, Wilson 95%% [%.5f, "
            "%.5f])\n",
            sizeof(T) * 8,
            channels,
            looks,
            pfa,
            sources,
            correct,
            trials,
            measured,
            interval[0],
            interval[1]);
      }
    }
  }

  void calibration(const char* path) {
    std::ifstream stream(path, std::ios::binary);
    const auto cases = read<std::uint32_t>(stream);
    Stream cuda;
    for (std::uint32_t i = 0; i < cases; ++i) {
      const auto channels = read<std::uint32_t>(stream), looks = read<std::uint32_t>(stream);
      const auto sources = read<std::uint32_t>(stream), trials = read<std::uint32_t>(stream);
      std::vector<double> fixture(static_cast<std::size_t>(channels) * trials);
      stream.read(reinterpret_cast<char*>(fixture.data()), fixture.size() * sizeof(double));
      require(static_cast<bool>(stream), "Truncated Wishart spectra");
      statistical_case<float>(fixture, channels, looks, sources, trials, cuda.value);
      statistical_case<double>(fixture, channels, looks, sources, trials, cuda.value);
    }
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::string_view(argv[1]) == "--calibration") {
      calibration(argv[2]);
    } else {
      eigen<float>();
      eigen<double>();
      solver_batches<float>();
      solver_batches<double>();
      unrepresentable_eigenvalue<float>();
      unrepresentable_eigenvalue<double>();
      matrix_scale();
      eft_scalar_profiles();
      scalar_eigen();
      eft_contract();
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
