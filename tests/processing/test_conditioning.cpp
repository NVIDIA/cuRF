// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <type_traits>
#include <vector>

#include "curf/signal/conditioning.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using namespace curf_test;  // NOLINT(build/namespaces)

  /// @brief Give real and complex fixtures a common independent long-double comparison space.
  template <typename V>
  Z widen(V value) {
    if constexpr (std::is_floating_point_v<V>)
      return {static_cast<L>(value), 0};
    else
      return wide(value);
  }

  /// @brief Address a canonical logical element in an independently permuted physical layout.
  std::size_t physical(std::size_t index, int rank, const std::vector<std::int64_t>& strides) {
    std::size_t offset = 1;
    for (int axis = 0; axis < rank; ++axis)
      offset += ((index >> (rank - 1 - axis)) & 1) * strides[axis];
    return offset;
  }

  /// @brief Check every axis/rank, supplied scale, exact alias and known phase against scalar
  /// truth.
  template <typename V, typename T>
  void axes() {
    Stream stream;
    for (int rank = 1; rank <= 8; ++rank) {
      const std::size_t count = std::size_t{1} << rank;
      Buffer<V> input(count + 3), output(count + 3);
      Buffer<T> coefficients(2), phase(2);
      coefficients[0] = .25;
      coefficients[1] = -.5;
      phase[0] = static_cast<T>(.123);
      phase[1] = static_cast<T>(-.61);
      std::vector<std::int64_t> shape(rank, 2), strides(rank), out_strides(rank);
      for (int axis = 0; axis < rank; ++axis) {
        strides[(axis + 1) % rank] = std::int64_t{1} << axis;
        out_strides[axis] = std::int64_t{1} << (rank - 1 - axis);
      }
      const auto in = curf::make_tensor_descriptor(input.data,
                                                   shape,
                                                   strides,
                                                   DLDevice{kDLCUDAManaged, 0},
                                                   sizeof(V));
      const auto out = curf::make_tensor_descriptor(output.data,
                                                    shape,
                                                    out_strides,
                                                    DLDevice{kDLCUDAManaged, 0},
                                                    sizeof(V));
      const auto taps = vector_view(coefficients, 2), angles = vector_view(phase, 2);
      const auto original = [&](std::size_t i) {
        if constexpr (std::is_same_v<V, T>)
          return V{static_cast<T>(.5 + .01 * i)};
        else
          return V{static_cast<T>(.5 + .01 * i), static_cast<T>(-.25 + .02 * i)};
      };
      const L tolerance = std::is_same_v<T, float> ? 1e-6L : 5e-14L;
      for (int axis = 0; axis < rank; ++axis) {
        for (std::size_t i = 0; i < count; ++i) input[physical(i, rank, strides)] = original(i);
        output[0] = V{99};
        output[count + 1] = V{99};
        curf::signal::apply_window<T>(in.dl_tensor(),
                                      taps.dl_tensor(),
                                      out.dl_tensor(),
                                      axis - rank,
                                      stream.value);
        check(cudaStreamSynchronize(stream.value));
        for (std::size_t i = 0; i < count; ++i) {
          const auto k = (i >> (rank - 1 - axis)) & 1;
          const auto expected = widen(original(i)) * static_cast<L>(coefficients[k]);
          require(std::abs(widen(output[physical(i, rank, out_strides)]) - expected) <
                      tolerance * (1 + std::abs(expected)),
                  "Axis window/broadcast/scale mismatch");
        }
        require(output[0] == V{99} && output[count + 1] == V{99},
                "Output offset guard was overwritten");
        curf::signal::apply_window<T>(in.dl_tensor(),
                                      taps.dl_tensor(),
                                      in.dl_tensor(),
                                      axis,
                                      stream.value);
        check(cudaStreamSynchronize(stream.value));
        for (std::size_t i = 0; i < count; ++i) {
          require(widen(input[physical(i, rank, strides)]) ==
                      widen(output[physical(i, rank, out_strides)]),
                  "Exact window alias mismatch");
          input[physical(i, rank, strides)] = original(i);
        }
        if constexpr (!std::is_same_v<V, T>) {
          curf::signal::apply_phase<T>(in.dl_tensor(),
                                       angles.dl_tensor(),
                                       out.dl_tensor(),
                                       axis,
                                       curf::signal::PhaseSign::add,
                                       stream.value);
          check(cudaStreamSynchronize(stream.value));
          for (std::size_t i = 0; i < count; ++i) {
            const auto k = (i >> (rank - 1 - axis)) & 1;
            const auto expected = widen(original(i)) * polar(static_cast<L>(phase[k]));
            require(std::abs(widen(output[physical(i, rank, out_strides)]) - expected) <
                        tolerance * (1 + std::abs(expected)),
                    "Phase sign/order/precision mismatch");
          }
          curf::signal::apply_phase<T>(out.dl_tensor(),
                                       angles.dl_tensor(),
                                       out.dl_tensor(),
                                       axis - rank,
                                       curf::signal::PhaseSign::subtract,
                                       stream.value);
          check(cudaStreamSynchronize(stream.value));
          for (std::size_t i = 0; i < count; ++i)
            require(std::abs(widen(output[physical(i, rank, out_strides)]) - widen(original(i))) <
                        tolerance * (1 + std::abs(widen(original(i)))),
                    "Phase round-trip failed");
        }
      }
      auto partial = in.dl_tensor();
      partial.byte_offset += sizeof(V);
      require(curf_apply_window(&in.dl_tensor(),
                                &taps.dl_tensor(),
                                &partial,
                                0,
                                stream.value,
                                nullptr) == CURF_ERROR_INVALID_ARGUMENT,
              "Partial primary alias was admitted");
      require(curf_apply_window(&in.dl_tensor(),
                                &taps.dl_tensor(),
                                &out.dl_tensor(),
                                rank,
                                stream.value,
                                nullptr) == CURF_ERROR_INVALID_ARGUMENT,
              "Invalid axis was admitted");
    }
  }

  /// @brief Empty logical views are no-ops; scalar/sign/rank errors fail before output submission.
  void empty_and_refusals() {
    Stream stream;
    Buffer<std::complex<float>> empty(0), input(4), output(4);
    Buffer<float> phase(2);
    const auto angles = vector_view(phase, 2);
    const auto zero = curf::make_tensor_descriptor(empty.data,
                                                   std::array<std::int64_t, 3>{2, 0, 2},
                                                   DLDevice{kDLCUDAManaged, 0});
    curf::signal::apply_phase<float>(zero.dl_tensor(),
                                     angles.dl_tensor(),
                                     zero.dl_tensor(),
                                     -1,
                                     curf::signal::PhaseSign::subtract,
                                     stream.value);
    const auto in = matrix(input, 2, 2, 2, 1), out = matrix(output, 2, 2, 2, 1);
    require(curf_apply_phase(&in.dl_tensor(),
                             &angles.dl_tensor(),
                             &out.dl_tensor(),
                             0,
                             0,
                             stream.value,
                             nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Unspecified phase sign admitted");
    auto rank9 = in.dl_tensor();
    std::array<std::int64_t, 9> shape{1, 1, 1, 1, 1, 1, 1, 2, 2};
    rank9.ndim = 9;
    rank9.shape = shape.data();
    rank9.strides = nullptr;
    require(curf_apply_phase(&rank9,
                             &angles.dl_tensor(),
                             &out.dl_tensor(),
                             -1,
                             -1,
                             stream.value,
                             nullptr) == CURF_ERROR_NOT_SUPPORTED,
            "Unqualified rank was admitted");
  }

  /// @brief Independent complex products across every qualified rank, axis and alias form.
  template <typename T>
  void complex_helpers() {
    using V = std::complex<T>;
    Stream stream;
    for (int rank = 1; rank <= 8; ++rank) {
      const std::size_t count = std::size_t{1} << rank;
      Buffer<V> input(count + 3), output(count + 3), coefficients(2);
      coefficients[0] = V{.25, -.5};
      coefficients[1] = V{-2, .75};
      std::vector<std::int64_t> shape(rank, 2), strides(rank), out_strides(rank);
      for (int axis = 0; axis < rank; ++axis) {
        strides[(axis + 1) % rank] = std::int64_t{1} << axis;
        out_strides[axis] = std::int64_t{1} << (rank - 1 - axis);
      }
      const auto in = curf::make_tensor_descriptor(input.data,
                                                   shape,
                                                   strides,
                                                   DLDevice{kDLCUDAManaged, 0},
                                                   sizeof(V));
      const auto out = curf::make_tensor_descriptor(output.data,
                                                    shape,
                                                    out_strides,
                                                    DLDevice{kDLCUDAManaged, 0},
                                                    sizeof(V));
      const auto taps = vector_view(coefficients, 2);
      const auto original = [](std::size_t j) {
        return V{static_cast<T>(.5 + .01 * j), static_cast<T>(-.25 + .02 * j)};
      };
      const L tolerance = std::is_same_v<T, float> ? 5e-7L : 5e-15L;
      for (int axis = 0; axis < rank; ++axis) {
        for (int operation = 0; operation < 3; ++operation) {
          for (bool alias : {false, true}) {
            for (std::size_t j = 0; j < count; ++j) input[physical(j, rank, strides)] = original(j);
            output[0] = V{99};
            output[count + 1] = V{99};
            const DLTensor& destination = alias ? in.dl_tensor() : out.dl_tensor();
            if (operation == 0)
              curf::signal::conjugate<T>(in.dl_tensor(), destination, stream.value);
            else if (operation == 1)
              curf::signal::dechirp<T>(in.dl_tensor(),
                                       taps.dl_tensor(),
                                       destination,
                                       axis - rank,
                                       stream.value);
            else
              curf::signal::apply_channel_gains<T>(in.dl_tensor(),
                                                   taps.dl_tensor(),
                                                   destination,
                                                   axis,
                                                   stream.value);
            check(cudaStreamSynchronize(stream.value));
            for (std::size_t j = 0; j < count; ++j) {
              const auto k = (j >> (rank - 1 - axis)) & 1;
              const Z sample = wide(original(j)), coefficient = wide(coefficients[k]);
              const Z expected =
                  operation == 0 ? std::conj(sample)
                                 : sample * (operation == 1 ? std::conj(coefficient) : coefficient);
              const V actual = alias ? input[physical(j, rank, strides)]
                                     : output[physical(j, rank, out_strides)];
              require(std::abs(wide(actual) - expected) < tolerance * (1 + std::abs(expected)),
                      "Complex helper product/axis/alias mismatch");
            }
            require(output[0] == V{99} && output[count + 1] == V{99},
                    "Complex helper overwrote output guards");
          }
        }
      }
      auto overlapping = in.dl_tensor();
      overlapping.byte_offset += sizeof(V);
      require(curf_conjugate(&in.dl_tensor(), &overlapping, stream.value, nullptr) ==
                  CURF_ERROR_INVALID_ARGUMENT,
              "Conjugate admitted partial overlap");
      auto wrong_precision = taps.dl_tensor();
      wrong_precision.dtype.bits = sizeof(T) == 4 ? 128 : 64;
      require(curf_dechirp(&in.dl_tensor(),
                           &wrong_precision,
                           &out.dl_tensor(),
                           0,
                           stream.value,
                           nullptr) == CURF_ERROR_INVALID_ARGUMENT,
              "Dechirp admitted mixed precision");
      require(curf_dechirp(&in.dl_tensor(),
                           &taps.dl_tensor(),
                           &out.dl_tensor(),
                           rank,
                           stream.value,
                           nullptr) == CURF_ERROR_INVALID_ARGUMENT,
              "Dechirp admitted an invalid axis");
      require(curf_apply_channel_gains(&in.dl_tensor(),
                                       &taps.dl_tensor(),
                                       &in.dl_tensor(),
                                       -rank - 1,
                                       stream.value,
                                       nullptr) == CURF_ERROR_INVALID_ARGUMENT,
              "Gains admitted an invalid axis");
    }

    Buffer<V> samples(2), reference(2), result(2);
    const auto in = vector_view(samples, 2), taps = vector_view(reference, 2);
    const auto out = vector_view(result, 2);
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    curf::signal::dechirp<T>(in.dl_tensor(), taps.dl_tensor(), out.dl_tensor(), 0, stream.value);
    curf::signal::conjugate<T>(out.dl_tensor(), out.dl_tensor(), stream.value);
    curf::signal::apply_channel_gains<T>(out.dl_tensor(),
                                         taps.dl_tensor(),
                                         out.dl_tensor(),
                                         0,
                                         stream.value);
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    for (int iteration = 1; iteration <= 3; ++iteration) {
      for (int j = 0; j < 2; ++j) {
        samples[j] = V{static_cast<T>(iteration), static_cast<T>(j + .5)};
        reference[j] = V{static_cast<T>(iteration * .25), static_cast<T>(-j - .75)};
      }
      check(cudaGraphLaunch(executable, stream.value));
      check(cudaStreamSynchronize(stream.value));
      for (int j = 0; j < 2; ++j) {
        const Z expected = std::conj(wide(samples[j])) * wide(reference[j]) * wide(reference[j]);
        const L tolerance = std::is_same_v<T, float> ? 2e-6L : 2e-14L;
        require(std::abs(wide(result[j]) - expected) < tolerance * (1 + std::abs(expected)),
                "Complex helper replay cached changed coefficient payloads");
      }
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
  }
  /// @brief Check GPU-only denominator status, double reductions, scaling and exact primary alias.
  template <typename T>
  void normalization() {
    Stream stream;
    Buffer<T> coefficients(65537), output(65537);
    Buffer<std::uint32_t> flags(1);
    const auto status = curf::make_tensor_descriptor(flags.data,
                                                     std::array<std::int64_t, 0>{},
                                                     DLDevice{kDLCUDAManaged, 0});
    for (const std::int64_t count : {2, 17, 65537}) {
      L total = 0;
      for (std::int64_t i = 0; i < count; ++i) {
        coefficients[i] = static_cast<T>(.125 * (1 + i % 13));
        total += static_cast<L>(coefficients[i]);
      }
      const auto input = vector_view(coefficients, count), out = vector_view(output, count);
      flags[0] = UINT32_MAX;
      curf::signal::normalize_window<T>(input.dl_tensor(),
                                        out.dl_tensor(),
                                        status.dl_tensor(),
                                        curf::signal::WindowNormalization::coherent_gain,
                                        stream.value);
      check(cudaStreamSynchronize(stream.value));
      require(flags[0] == 0, "Valid normalization left an error status");
      for (std::int64_t i = 0; i < count; ++i) {
        const auto expected = static_cast<L>(coefficients[i]) * count / total;
        const auto budget = std::is_same_v<T, float> ? 2e-7L : 4e-15L;
        require(std::abs(static_cast<L>(output[i]) - expected) <= budget * (1 + std::abs(expected)),
                "Normalized taps differ from independent long-double values");
      }
      curf::signal::normalize_window<T>(input.dl_tensor(),
                                        input.dl_tensor(),
                                        status.dl_tensor(),
                                        curf::signal::WindowNormalization::coherent_gain,
                                        stream.value);
      check(cudaStreamSynchronize(stream.value));
      for (std::int64_t i = 0; i < count; ++i)
        require(coefficients[i] == output[i], "Exact normalization alias changed the result");
      const auto required = curf::signal::normalize_window_requirements<T>(
          input.dl_tensor(),
          curf::signal::WindowNormalization::coherent_gain);
      require(required.output.shape[0] == count &&
                  required.output.storage_bytes == count * sizeof(T) &&
                  required.validation_status && required.validation_status->shape.empty() &&
                  required.validation_status->storage_bytes == 4,
              "Normalization sizing/status contract failed");
    }
    {
      const auto input = vector_view(coefficients, 3), out = vector_view(output, 3);
      const auto one = vector_view(flags, 1);
      coefficients[0] = std::is_same_v<T, float> ? T{1e20} : static_cast<T>(1e300);
      coefficients[1] = -coefficients[0];
      coefficients[2] = static_cast<T>(1e-25);
      curf::signal::normalize_window<T>(input.dl_tensor(),
                                        out.dl_tensor(),
                                        one.dl_tensor(),
                                        curf::signal::WindowNormalization::coherent_gain,
                                        stream.value);
      check(cudaStreamSynchronize(stream.value));
      require(flags[0] != CURF_WINDOW_STATUS_SUCCESS && output[0] == 0 && output[1] == 0 &&
                  output[2] == 0,
              "Unrepresentable normalization reported success or left infinities");
      coefficients[0] = 3;
      coefficients[1] = 6;
      coefficients[2] = 9;
      curf::signal::normalize_window<T>(input.dl_tensor(),
                                        out.dl_tensor(),
                                        curf::signal::WindowNormalization::coherent_gain,
                                        stream.value);
      check(cudaStreamSynchronize(stream.value));
      require(output[0] == T{.5} && output[1] == T{1} && output[2] == T{1.5},
              "Short coherent-gain overload refused valid normalization");
    }
    const auto input = vector_view(coefficients, 2), out = vector_view(output, 2);
    coefficients[0] = 1;
    coefficients[1] = -1;
    curf::signal::normalize_window<T>(input.dl_tensor(),
                                      out.dl_tensor(),
                                      status.dl_tensor(),
                                      curf::signal::WindowNormalization::coherent_gain,
                                      stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(flags[0] == CURF_WINDOW_STATUS_ZERO_DENOMINATOR && output[0] == 0 && output[1] == 0,
            "Zero sum did not produce status and deterministic invalid placeholders");
    coefficients[1] = std::numeric_limits<T>::infinity();
    curf::signal::normalize_window<T>(input.dl_tensor(),
                                      out.dl_tensor(),
                                      status.dl_tensor(),
                                      curf::signal::WindowNormalization::coherent_gain,
                                      stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(flags[0] == CURF_WINDOW_STATUS_NONFINITE_DENOMINATOR,
            "Nonfinite sum did not produce a numerical status");
    coefficients[0] = std::numeric_limits<T>::denorm_min();
    coefficients[1] = 0;
    curf::signal::normalize_window<T>(input.dl_tensor(),
                                      out.dl_tensor(),
                                      status.dl_tensor(),
                                      curf::signal::WindowNormalization::coherent_gain,
                                      stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(flags[0] == 0 && output[0] == 2 && output[1] == 0,
            "Subnormal nonzero denominator was lost");
    flags[0] = 123;
    curf::signal::normalize_window<T>(input.dl_tensor(),
                                      out.dl_tensor(),
                                      status.dl_tensor(),
                                      curf::signal::WindowNormalization::none,
                                      stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(flags[0] == 0 && output[0] == coefficients[0],
            "Copy mode did not reset status/preserve scale");
    curf::signal::normalize_window<T>(input.dl_tensor(),
                                      out.dl_tensor(),
                                      curf::signal::WindowNormalization::none,
                                      stream.value);
    require(curf_normalize_window(&input.dl_tensor(),
                                  &out.dl_tensor(),
                                  nullptr,
                                  CURF_WINDOW_NORMALIZATION_COHERENT_GAIN,
                                  stream.value,
                                  nullptr) == CURF_SUCCESS,
            "Coherent gain refused omitted optional status");
    check(cudaStreamSynchronize(stream.value));
    require(output[0] == 2 && output[1] == 0, "Omitted status changed normalization");
  }

  /// @brief Metadata-only query failures preserve the entire grouped result and shape buffers.
  void requirements_failures() {
    std::int64_t length = 17;
    DLTensor input{};
    input.ndim = 1;
    input.shape = &length;
    input.dtype = {kDLFloat, 64, 1};
    curf_processing_requirements output{};
    std::memset(&output, 0xa5, sizeof(output));
    const auto before = output;
    std::int64_t shape = 123;
    require(curf_normalize_window_requirements(&input,
                                               &output,
                                               &shape,
                                               0,
                                               CURF_WINDOW_NORMALIZATION_COHERENT_GAIN,
                                               nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                shape == 123 && std::memcmp(&before, &output, sizeof(output)) == 0,
            "Failed requirements partially published");
    auto* overlap = reinterpret_cast<std::int64_t*>(&output.validation_status);
    require(curf_normalize_window_requirements(&input,
                                               &output,
                                               overlap,
                                               1,
                                               CURF_WINDOW_NORMALIZATION_COHERENT_GAIN,
                                               nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                std::memcmp(&before, &output, sizeof(output)) == 0,
            "Grouped metadata overlap was admitted");
    const auto copied = curf::signal::normalize_window_requirements<double>(
        input,
        curf::signal::WindowNormalization::none);
    require(!copied.validation_status && copied.output.storage_bytes == 17 * sizeof(double),
            "Copy mode requirements invented a required numerical status");
  }
  /// @brief High logical ranks retain nontrivial selected axes, offset views and replay.
  template <typename T>
  void runtime_complex_helpers() {
    using V = std::complex<T>;
    Stream stream;
    for (int rank : {9, 17, 128, 1024}) {
      Buffer<V> input(12), output(12), coefficients(2);
      std::vector<std::int64_t> shape(rank, 1), strides(rank, 1), out_strides(rank, 1);
      const std::array<int, 3> active{0, rank / 2, rank - 1};
      for (int j = 0; j < 3; ++j) {
        shape[active[j]] = 2;
        strides[active[j]] = std::int64_t{1} << j;
        out_strides[active[j]] = std::int64_t{1} << (2 - j);
      }
      const auto in = curf::make_tensor_descriptor(input.data,
                                                   shape,
                                                   strides,
                                                   DLDevice{kDLCUDAManaged, 0},
                                                   sizeof(V));
      const auto out = curf::make_tensor_descriptor(output.data,
                                                    shape,
                                                    out_strides,
                                                    DLDevice{kDLCUDAManaged, 0},
                                                    sizeof(V));
      const auto taps = vector_view(coefficients, 2);
      cudaGraph_t graph{};
      cudaGraphExec_t executable{};
      check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
      curf::signal::dechirp<T>(in.dl_tensor(),
                               taps.dl_tensor(),
                               out.dl_tensor(),
                               active[1] - rank,
                               stream.value);
      curf::signal::conjugate<T>(out.dl_tensor(), out.dl_tensor(), stream.value);
      curf::signal::apply_channel_gains<T>(out.dl_tensor(),
                                           taps.dl_tensor(),
                                           out.dl_tensor(),
                                           active[1],
                                           stream.value);
      check(cudaStreamEndCapture(stream.value, &graph));
      check(cudaGraphInstantiate(&executable, graph, 0));
      for (int iteration = 1; iteration <= 3; ++iteration) {
        for (int j = 0; j < 8; ++j)
          input[j + 1] = V{static_cast<T>(iteration + .25 * j), static_cast<T>(.5 - j)};
        coefficients[0] = V{static_cast<T>(iteration), -.5};
        coefficients[1] = V{-.25, static_cast<T>(iteration)};
        output[0] = V{99};
        output[9] = V{99};
        check(cudaGraphLaunch(executable, stream.value));
        check(cudaStreamSynchronize(stream.value));
        for (int j = 0; j < 8; ++j) {
          const int reversed = ((j & 1) << 2) | (j & 2) | ((j & 4) >> 2);
          const Z coefficient = wide(coefficients[(j >> 1) & 1]);
          const Z expected = std::conj(wide(input[reversed + 1])) * coefficient * coefficient;
          const L tolerance = std::is_same_v<T, float> ? 2e-6L : 2e-14L;
          require(std::abs(wide(output[j + 1]) - expected) < tolerance * (1 + std::abs(expected)),
                  "Runtime-rank complex helper addressing or replay mismatch");
        }
        require(output[0] == V{99} && output[9] == V{99}, "Runtime-rank output guard changed");
      }
      check(cudaGraphExecDestroy(executable));
      check(cudaGraphDestroy(graph));
    }
  }
  template <typename T>
  void counted_gain_rows(int rank, bool alias) {
    using V = std::complex<T>;
    constexpr int batches = 3, rows = 4, channels = 2, looks = 3,
                  count = batches * rows * channels * looks;
    struct RawSamples {
      V* data = nullptr;
      RawSamples() { check(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(V))); }
      ~RawSamples() {
        if (data) static_cast<void>(cudaFree(data));
      }
    } input;
    Stream stream;
    Buffer<V> output(count + 2), gains(channels);
    Buffer<std::int64_t> counts(batches);
    Buffer<std::uint32_t> flags(batches);
    const int row_axis = rank == 4 ? 1 : 6, channel_axis = rank == 4 ? 2 : 12;
    std::vector<std::int64_t> shape(rank, 1), strides(rank, 1);
    shape[0] = batches;
    shape[row_axis] = rows;
    shape[channel_axis] = channels;
    shape[rank - 1] = looks;
    strides[0] = rows * channels * looks;
    strides[row_axis] = 1;
    strides[channel_axis] = rows;
    strides[rank - 1] = rows * channels;
    const std::vector<std::int64_t> prefix(shape.begin(), shape.begin() + row_axis);
    const auto in = curf::make_tensor_descriptor(input.data, shape, strides, DLDevice{kDLCUDA, 0});
    const auto out =
        curf::make_tensor_descriptor(output.data, shape, DLDevice{kDLCUDAManaged, 0}, sizeof(V));
    const auto active =
        curf::make_tensor_descriptor(counts.data, prefix, DLDevice{kDLCUDAManaged, 0});
    const auto status =
        curf::make_tensor_descriptor(flags.data, prefix, DLDevice{kDLCUDAManaged, 0});
    const auto coefficients = vector_view(gains, channels);
    gains[0] = {.25, -.5};
    gains[1] = {-2, .75};
    const auto& destination = alias ? in.dl_tensor() : out.dl_tensor();
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    curf::signal::apply_channel_gains<T>(in.dl_tensor(),
                                         coefficients.dl_tensor(),
                                         active.dl_tensor(),
                                         destination,
                                         status.dl_tensor(),
                                         channel_axis - rank,
                                         row_axis - rank,
                                         stream.value);
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    std::vector<V> supplied(count), actual(count);
    const std::array<std::array<std::int64_t, batches>, 3> scenarios{
        {{{2, 0, -1}}, {{4, 3, 8}}, {{0, 0, 0}}}};
    for (const auto& scenario : scenarios) {
      for (int batch = 0; batch < batches; ++batch) {
        counts[batch] = scenario[batch];
        flags[batch] = UINT32_MAX;
        if (counts[batch] < 0 || counts[batch] > rows) continue;
        for (int channel = 0; channel < channels; ++channel)
          for (int look = 0; look < looks; ++look) {
            const int start =
                batch * rows * channels * looks + channel * rows + look * rows * channels;
            for (int row = 0; row < counts[batch]; ++row)
              supplied[start + row] =
                  V{static_cast<T>(1 + batch + .25 * row), static_cast<T>(.5 * channel - look)};
            if (counts[batch])
              check(cudaMemcpyAsync(input.data + start,
                                    supplied.data() + start,
                                    counts[batch] * sizeof(V),
                                    cudaMemcpyHostToDevice,
                                    stream.value));
          }
      }
      output[0] = output[count + 1] = {99, 0};
      check(cudaGraphLaunch(executable, stream.value));
      check(cudaStreamSynchronize(stream.value));
      if (alias)
        check(cudaMemcpy(actual.data(), input.data, count * sizeof(V), cudaMemcpyDeviceToHost));
      for (int batch = 0; batch < batches; ++batch) {
        const bool valid = counts[batch] >= 0 && counts[batch] <= rows;
        require(flags[batch] ==
                    (valid ? CURF_ROW_COUNT_STATUS_SUCCESS : CURF_ROW_COUNT_STATUS_INVALID_COUNT),
                "Count-aware gains failed to refresh count status");
        for (int row = 0; row < rows; ++row)
          for (int channel = 0; channel < channels; ++channel)
            for (int look = 0; look < looks; ++look) {
              const int physical =
                  batch * rows * channels * looks + row + channel * rows + look * rows * channels;
              const int logical = ((batch * rows + row) * channels + channel) * looks + look;
              const Z expected = valid && row < counts[batch]
                                     ? wide(supplied[physical]) * wide(gains[channel])
                                     : Z{};
              const Z value = wide(alias ? actual[physical] : output[logical + 1]);
              const L budget = std::is_same_v<T, float> ? 2e-6L : 2e-14L;
              require(std::abs(value - expected) < budget * (1 + std::abs(expected)),
                      "Count-aware gains changed row order or read invalid/inactive values");
            }
      }
      require(output[0] == V{99, 0} && output[count + 1] == V{99, 0},
              "Counted gain output guard changed");
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    require(curf_apply_channel_gains_counted(&in.dl_tensor(),
                                             &coefficients.dl_tensor(),
                                             &active.dl_tensor(),
                                             &destination,
                                             &status.dl_tensor(),
                                             row_axis,
                                             channel_axis,
                                             stream.value,
                                             nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Counted gains admitted reversed row/channel axes");
    auto overlapping_status = status.dl_tensor();
    overlapping_status.data = counts.data;
    require(curf_apply_channel_gains_counted(&in.dl_tensor(),
                                             &coefficients.dl_tensor(),
                                             &active.dl_tensor(),
                                             &destination,
                                             &overlapping_status,
                                             channel_axis,
                                             row_axis,
                                             stream.value,
                                             nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Counted gains admitted count/status overlap");
  }
  void empty_counted_gain_rows() {
    Stream stream;
    Buffer<std::complex<float>> gains(2);
    Buffer<std::int64_t> counts(2);
    Buffer<std::uint32_t> flags(2);
    counts[0] = 0;
    counts[1] = 1;
    flags[0] = flags[1] = UINT32_MAX;
    std::int64_t shape[3]{2, 0, 2};
    DLTensor empty{nullptr, {kDLCUDA, 0}, 3, {kDLComplex, 64, 1}, shape, nullptr, 0};
    const auto coefficients = vector_view(gains, 2), active = vector_view(counts, 2),
               status = vector_view(flags, 2);
    curf::signal::apply_channel_gains<float>(empty,
                                             coefficients.dl_tensor(),
                                             active.dl_tensor(),
                                             empty,
                                             status.dl_tensor(),
                                             2,
                                             1,
                                             stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(flags[0] == 0 && flags[1] == CURF_ROW_COUNT_STATUS_INVALID_COUNT,
            "Zero-capacity counted gains failed to validate and refresh status");
  }
}  // namespace

int main() {
  try {
    empty_counted_gain_rows();
    for (int rank : {4, 17})
      for (bool alias : {false, true}) {
        counted_gain_rows<float>(rank, alias);
        counted_gain_rows<double>(rank, alias);
      }
    runtime_complex_helpers<float>();
    runtime_complex_helpers<double>();
    complex_helpers<float>();
    complex_helpers<double>();
    requirements_failures();
    normalization<float>();
    normalization<double>();
    axes<float, float>();
    axes<double, double>();
    axes<std::complex<float>, float>();
    axes<std::complex<double>, double>();
    empty_and_refusals();
    std::puts("Rank 1-8 window/phase axes, views, aliasing and scalar references passed");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
