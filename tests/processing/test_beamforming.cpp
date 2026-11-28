// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string_view>

#include "curf/signal/beamforming.hpp"
#include "curf/signal/covariance.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using namespace curf::signal;
  using namespace curf_test;
  using Index = std::int64_t;
  constexpr DLDevice device{kDLCUDAManaged, 0};

  template <class T>
  void projection_and_padding() {
    using Sample = std::complex<T>;
    const Sample poison{std::numeric_limits<T>::quiet_NaN(), 0};
    Buffer<Sample> data(64), weights(8), output(32), covariance(16);
    Buffer<T> power(4), from_covariance(4);
    Buffer<Index> rows(2), counts(4);
    Buffer<std::uint8_t> mask(12);
    Buffer<std::uint32_t> status(2);
    std::fill_n(data.data, data.size, poison);
    std::fill_n(weights.data, weights.size, poison);
    const std::array<Index, 4> input_shape{2, 2, 2, 3}, input_stride{32, 12, 1, 3};
    const std::array<Index, 4> weights_shape{2, 2, 1, 2};
    const std::array<Index, 4> output_shape{2, 2, 1, 3}, output_stride{16, 7, 1, 2};
    const auto x =
        curf::make_tensor_descriptor(data.data, input_shape, input_stride, device, sizeof(Sample));
    const auto a = curf::make_tensor_descriptor(weights.data, weights_shape, device);
    const auto y = curf::make_tensor_descriptor(output.data,
                                                output_shape,
                                                output_stride,
                                                device,
                                                sizeof(Sample));
    const auto m = curf::make_tensor_descriptor(mask.data, std::array<Index, 3>{2, 2, 3}, device);
    const auto n = vector_view(rows, 2);
    const auto looks = matrix(counts, 2, 2, 2, 1);
    const auto s = vector_view(status, 2);
    const auto p = curf::make_tensor_descriptor(power.data, std::array<Index, 3>{2, 2, 1}, device);
    const auto p2 =
        curf::make_tensor_descriptor(from_covariance.data, std::array<Index, 3>{2, 2, 1}, device);
    const auto r =
        curf::make_tensor_descriptor(covariance.data, std::array<Index, 4>{2, 2, 2, 2}, device);
    rows[0] = 1;
    rows[1] = -1;
    weights[0] = {1, 1};
    weights[1] = {0, -1};
    const std::array<Sample, 3> plus{{{1, 2}, {4, -2}, {2, 0}}};
    const std::array<Sample, 3> minus{{{2, -1}, {2, 4}, {0, 2}}};
    for (Index k = 0; k < 3; ++k) {
      data[1 + 3 * k] = plus[k];
      data[2 + 3 * k] = minus[k];
    }
    mask[0] = mask[2] = 1;
    Stream stream;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeGlobal));
    beamform<T>(x.dl_tensor(),
                a.dl_tensor(),
                n.dl_tensor(),
                y.dl_tensor(),
                s.dl_tensor(),
                -2,
                stream.value);
    bartlett_spectrum_from_snapshots<T>(x.dl_tensor(),
                                        a.dl_tensor(),
                                        m.dl_tensor(),
                                        nullptr,
                                        n.dl_tensor(),
                                        p.dl_tensor(),
                                        looks.dl_tensor(),
                                        s.dl_tensor(),
                                        stream.value);
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    check(cudaGraphLaunch(executable, stream.value));
    check(cudaStreamSynchronize(stream.value));
    T expected{};
    for (Index k = 0; k < 3; ++k) {
      const auto z = Sample{1, -1} * plus[k] + Sample{0, 1} * minus[k];
      require(output[1 + 2 * k] == z, "Conjugated weights and strided output");
      if (k != 1) expected += std::norm(z) / T{2};
    }
    require(power[0] == expected && counts[0] == 2 && status[0] == 0 &&
                status[1] == CURF_ROW_COUNT_STATUS_INVALID_COUNT,
            "Masked Bartlett and status");
    data[4] = data[5] = poison;
    curf::signal::covariance<T>(x.dl_tensor(),
                                m.dl_tensor(),
                                n.dl_tensor(),
                                r.dl_tensor(),
                                looks.dl_tensor(),
                                s.dl_tensor(),
                                stream.value);
    bartlett_spectrum_from_covariance<T>(r.dl_tensor(),
                                         a.dl_tensor(),
                                         nullptr,
                                         n.dl_tensor(),
                                         p2.dl_tensor(),
                                         s.dl_tensor(),
                                         stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(from_covariance[0] == expected, "Covariance and snapshot Bartlett agree");
    for (Index i = 1; i < 4; ++i) {
      require(power[i] == 0 && counts[i] == 0 && from_covariance[i] == 0,
              "Poisoned inactive and invalid rows are zero");
      require(output[1 + (i / 2) * 16 + (i % 2) * 7] == Sample{},
              "Inactive beamform rows are zero");
    }
    rows[0] = 0;
    rows[1] = 3;
    check(cudaGraphLaunch(executable, stream.value));
    check(cudaStreamSynchronize(stream.value));
    require(power[0] == 0 && counts[0] == 0 && output[1] == Sample{} && status[1] != 0,
            "Graph replay observes changed row counts");
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    const auto wrong =
        curf::make_tensor_descriptor(weights.data, std::array<Index, 4>{1, 2, 1, 2}, device);
    require(curf_beamform(&x.dl_tensor(),
                          &wrong.dl_tensor(),
                          nullptr,
                          &y.dl_tensor(),
                          nullptr,
                          2,
                          stream.value,
                          nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Item-specific weights cannot broadcast a mismatched prefix");
  }

  void single_beam_partition() {
    using Sample = std::complex<float>;
    constexpr Index channels = 4, pulses = 7, samples = 37, split = 3;
    Buffer<Sample> input(channels * pulses * samples), left(channels * split * samples),
        right(channels * (pulses - split) * samples), weights(channels);
    Buffer<Sample> whole(pulses * samples), partitioned(whole.size);
    Stream stream;
    for (Index c = 0; c < channels; ++c) {
      weights[c] = c % 2 ? Sample{-1, 0} : Sample{1, 0};
      for (Index k = 0; k < pulses * samples; ++k) {
        const float residue = static_cast<float>(c * (k % 5)) * 0x1p-23f;
        const Sample x{1 + residue, 1 - residue};
        input[c * pulses * samples + k] = x;
        if (k < split * samples)
          left[c * split * samples + k] = x;
        else
          right[c * (pulses - split) * samples + k - split * samples] = x;
      }
    }
    const auto w = matrix(weights, 1, channels, channels, 1);
    const auto submit = [&](Sample* x, Sample* y, Index n) {
      const auto in =
          curf::make_tensor_descriptor(x, std::array<Index, 3>{channels, n, samples}, device);
      const auto out = curf::make_tensor_descriptor(y, std::array<Index, 3>{1, n, samples}, device);
      beamform<float>(in.dl_tensor(), w.dl_tensor(), out.dl_tensor(), 0, stream.value);
    };
    submit(input.data, whole.data, pulses);
    submit(left.data, partitioned.data, split);
    submit(right.data, partitioned.data + split * samples, pulses - split);
    check(cudaStreamSynchronize(stream.value));
    require(std::memcmp(whole.data, partitioned.data, whole.size * sizeof(Sample)) == 0 &&
                std::abs(whole[4]) > 0 && std::abs(whole[4]) < 1e-5f,
            "Fixed-channel-order beamforming preserves the deep-null residue across partitions");
  }

  template <class T>
  void compact_projection(bool offset = false) {
    using Sample = std::complex<T>;
    constexpr Index items = 2;
    const Index channels = offset ? 16 : 17, beams = offset ? 8 : 9, payload = offset ? 64 : 65;
    const Index first = offset ? 1 : 0;
    const std::uint64_t byte_offset = first * sizeof(Sample);
    constexpr Sample guard{-42, 17};
    Buffer<Sample> samples(items * channels * payload + first), weights(items * beams * channels);
    Buffer<Sample> eager(items * beams * payload + first), captured(eager.size);
    if (offset) samples[0] = eager[0] = captured[0] = guard;
    const std::array<Index, 3> sample_shape{items, channels, payload};
    const std::array<Index, 3> output_shape{items, beams, payload};
    const auto x = curf::make_tensor_descriptor(samples.data, sample_shape, device, byte_offset);
    const auto y = curf::make_tensor_descriptor(eager.data, output_shape, device, byte_offset);
    const auto z = curf::make_tensor_descriptor(captured.data, output_shape, device, byte_offset);
    const auto shared = matrix(weights, beams, channels, channels, 1);
    const auto distinct = curf::make_tensor_descriptor(weights.data,
                                                       std::array<Index, 3>{items, beams, channels},
                                                       device);
    for (Index j = 0; j < items; ++j) {
      for (Index c = 0; c < channels; ++c)
        for (Index k = 0; k < payload; ++k)
          samples[first + (j * channels + c) * payload + k] = {static_cast<T>(c + k),
                                                               static_cast<T>(j + 1)};
      for (Index q = 0; q < beams; ++q)
        weights[(j * beams + q) * channels + q] = {1, static_cast<T>(q + j)};
    }
    Stream stream;
    const curf::TensorInput input{x.dl_tensor()};
    for (const auto* w : {&shared, &distinct}) {
      beamform<T>(input, w->dl_tensor(), y.dl_tensor(), 1, stream.value);
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t executable = nullptr;
      check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeGlobal));
      beamform<T>(input, w->dl_tensor(), z.dl_tensor(), 1, stream.value);
      check(cudaStreamEndCapture(stream.value, &graph));
      check(cudaGraphInstantiate(&executable, graph, 0));
      check(cudaGraphLaunch(executable, stream.value));
      check(cudaStreamSynchronize(stream.value));
      for (Index j = 0; j < items; ++j)
        for (Index q = 0; q < beams; ++q)
          for (Index k = 0; k < payload; ++k) {
            const Index out = (j * beams + q) * payload + k;
            const Index weight_item = w == &shared ? 0 : j;
            const auto expected = std::conj(weights[(weight_item * beams + q) * channels + q]) *
                                  samples[first + (j * channels + q) * payload + k];
            require(eager[first + out] == expected && captured[first + out] == expected,
                    "Compact eager and graph paths agree with complex projection");
          }
      if (offset)
        require(samples[0] == guard && eager[0] == guard && captured[0] == guard,
                "Projection touched the byte-offset guard");
      check(cudaGraphExecDestroy(executable));
      check(cudaGraphDestroy(graph));
    }
    const auto overlap = curf::make_tensor_descriptor(samples.data, output_shape, device);
    require(curf_beamform(&x.dl_tensor(),
                          &shared.dl_tensor(),
                          nullptr,
                          &overlap.dl_tensor(),
                          nullptr,
                          1,
                          stream.value,
                          nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Projection rejects overlapping input and output");
  }

  template <class T>
  void adaptive() {
    using Sample = std::complex<T>;
    Buffer<Sample> covariance(4), steering(6), w(6), prepared_w(6), snapshots(4);
    Buffer<T> power(3), prepared_power(3);
    Buffer<std::uint32_t> status(3), prepared_status(3);
    Buffer<std::uint8_t> valid(3), mask(2);
    const auto r = matrix(covariance, 2, 2, 2, 1), a = matrix(steering, 3, 2, 2, 1);
    const auto x = matrix(snapshots, 2, 2, 2, 1);
    const auto wv = matrix(w, 3, 2, 2, 1), wp = matrix(prepared_w, 3, 2, 2, 1);
    const auto p = vector_view(power, 3), pp = vector_view(prepared_power, 3);
    const auto s = vector_view(status, 3), sp = vector_view(prepared_status, 3);
    const auto v = vector_view(valid, 3), m = vector_view(mask, 2);
    covariance[0] = {4, 0};
    covariance[1] = {1, 1};
    covariance[2] = {1, -1};
    covariance[3] = {3, 0};
    steering[0] = {1, 2};
    steering[1] = {2, -1};
    steering[2] = {1, 0};
    steering[3] = {1, 0};
    valid[0] = valid[2] = 1;
    Stream first, second;
    const auto query = mvdr_from_covariance_requirements<T>(r.dl_tensor(),
                                                            a.dl_tensor(),
                                                            v.dl_tensor(),
                                                            nullptr,
                                                            MvdrOutputs::weights_and_spectrum);
    require(query.weights && query.weights->shape == std::vector<Index>{3, 2} && query.spectrum &&
                query.direction_status.storage_bytes == 12 && !query.row_count_status,
            "Selective MVDR requirements");
    mvdr_from_covariance<T>(r.dl_tensor(),
                            a.dl_tensor(),
                            v.dl_tensor(),
                            nullptr,
                            wv.dl_tensor(),
                            p.dl_tensor(),
                            s.dl_tensor(),
                            nullptr,
                            first.value);
    PreparedMvdr<T> prepared(r.dl_tensor(), first.value);
    prepared.evaluate(a.dl_tensor(),
                      v.dl_tensor(),
                      wp.dl_tensor(),
                      pp.dl_tensor(),
                      sp.dl_tensor(),
                      second.value);
    check(cudaStreamSynchronize(second.value));
    const Z a0(steering[0]), a1(steering[1]);
    const Z b0 = (3.L * a0 - Z{1, 1} * a1) / 10.L;
    const Z b1 = (4.L * a1 - Z{1, -1} * a0) / 10.L;
    const long double expected = 1 / (std::conj(a0) * b0 + std::conj(a1) * b1).real();
    constexpr long double tolerance = sizeof(T) == 4 ? 2e-6L : 5e-14L;
    require(std::abs(power[0] - expected) < tolerance &&
                std::abs(Z(w[0]) - b0 * expected) < tolerance &&
                std::abs(Z(w[1]) - b1 * expected) < tolerance,
            "Capon and complex solve agree with oracle");
    require(std::abs(std::conj(Z(w[0])) * a0 + std::conj(Z(w[1])) * a1 - Z{1, 0}) < tolerance,
            "Distortionless response");
    require(status[0] == 0 && status[1] == CURF_MVDR_INVALID_DIRECTION &&
                status[2] == CURF_MVDR_INVALID_DIRECTION && power[1] == 0 && w[4] == Sample{},
            "Disabled and zero responses are rejected without plausible power");
    require(std::equal(w.data, w.data + 6, prepared_w.data) &&
                std::equal(power.data, power.data + 3, prepared_power.data),
            "Fresh and prepared share the same solve");

    covariance[0] = covariance[1] = covariance[2] = covariance[3] = Sample{};
    steering[0] = {1, 0};
    steering[1] = {0, 0};
    prepared.evaluate(a.dl_tensor(),
                      v.dl_tensor(),
                      nullptr,
                      pp.dl_tensor(),
                      sp.dl_tensor(),
                      second.value);
    mvdr_spectrum_from_covariance<T>(r.dl_tensor(),
                                     a.dl_tensor(),
                                     p.dl_tensor(),
                                     s.dl_tensor(),
                                     first.value);
    check(cudaStreamSynchronize(first.value));
    prepared.close();
    require(status[0] == CURF_MVDR_INVALID_COVARIANCE && power[0] == 0 &&
                prepared_status[0] == CURF_MVDR_SUCCESS &&
                std::abs(prepared_power[0] - 10.L / 3) < tolerance,
            "Prepared factors survive source mutation and accept new steering");

    snapshots[0] = {2, 0};
    snapshots[3] = {2, 0};
    mvdr_spectrum_from_snapshots<T>(x.dl_tensor(),
                                    a.dl_tensor(),
                                    p.dl_tensor(),
                                    s.dl_tensor(),
                                    first.value);
    check(cudaStreamSynchronize(first.value));
    require(status[0] == 0 && std::abs(power[0] - T{2}) < tolerance,
            "Snapshot convenience uses normalized covariance");
    mvdr_from_snapshots<T>(x.dl_tensor(),
                           a.dl_tensor(),
                           m.dl_tensor(),
                           nullptr,
                           nullptr,
                           nullptr,
                           p.dl_tensor(),
                           s.dl_tensor(),
                           nullptr,
                           first.value);
    check(cudaStreamSynchronize(first.value));
    require(status[0] == CURF_MVDR_NO_LOOKS && power[0] == 0,
            "No looks differs from covariance or direction failure");

    mask[0] = 1;
    mvdr_from_snapshots<T>(x.dl_tensor(),
                           a.dl_tensor(),
                           m.dl_tensor(),
                           nullptr,
                           p.dl_tensor(),
                           s.dl_tensor(),
                           first.value);
    check(cudaStreamSynchronize(first.value));
    require(status[0] == CURF_MVDR_INVALID_COVARIANCE && power[0] == 0,
            "One accepted look cannot produce an unconditioned two-channel factor");

    const T weak = static_cast<T>(1e-8);
    covariance[0] = {weak, 0};
    covariance[3] = {1, 0};
    mvdr_weights_from_covariance<T>(r.dl_tensor(),
                                    a.dl_tensor(),
                                    wv.dl_tensor(),
                                    s.dl_tensor(),
                                    first.value);
    check(cudaStreamSynchronize(first.value));
    require(status[0] == 0 && std::abs(w[0] - Sample{1, 0}) < tolerance,
            "Weights-only MVDR solves an ill-conditioned positive covariance");
    covariance[1] = {1, 0};
    mvdr_spectrum_from_covariance<T>(r.dl_tensor(),
                                     a.dl_tensor(),
                                     p.dl_tensor(),
                                     s.dl_tensor(),
                                     first.value);
    check(cudaStreamSynchronize(first.value));
    require(status[0] == CURF_MVDR_INVALID_COVARIANCE && power[0] == 0,
            "Inconsistent covariance triangles are rejected");

    cudaGraph_t graph = nullptr;
    check(cudaStreamBeginCapture(first.value, cudaStreamCaptureModeGlobal));
    const auto refused = curf_mvdr_from_covariance(&r.dl_tensor(),
                                                   &a.dl_tensor(),
                                                   nullptr,
                                                   nullptr,
                                                   nullptr,
                                                   &p.dl_tensor(),
                                                   &s.dl_tensor(),
                                                   nullptr,
                                                   first.value,
                                                   nullptr);
    check(cudaStreamEndCapture(first.value, &graph));
    check(cudaGraphDestroy(graph));
    require(refused == CURF_ERROR_NOT_SUPPORTED, "MVDR rejects capture before submission");
  }

  template <class T>
  void bartlett_array_patterns() {
    using Sample = std::complex<T>;
    constexpr Index arrays = 2, directions = 3, channels = 4;
    Buffer<Sample> snapshots(arrays * channels), steering(arrays * directions * channels);
    Buffer<T> power(arrays * directions);
    Buffer<Index> counts(arrays);
    Buffer<std::uint8_t> valid(directions);
    std::fill_n(snapshots.data, snapshots.size, Sample{1, 0});
    valid[0] = valid[1] = 1;
    // At broadside all channels add coherently. A half-wavelength x phase
    // step cancels in both arrays. A y phase step cancels only in the URA.
    for (Index item = 0; item < arrays; ++item)
      for (Index c = 0; c < channels; ++c) {
        const Index base = item * directions * channels + c;
        steering[base] = {1, 0};
        steering[base + channels] = {c % 2 ? T{-1} : T{1}, 0};
        steering[base + 2 * channels] = {item == 1 && c >= 2 ? T{-1} : T{1}, 0};
      }
    const auto x = curf::make_tensor_descriptor(snapshots.data,
                                                std::array<Index, 3>{arrays, channels, 1},
                                                device);
    const auto a = curf::make_tensor_descriptor(steering.data,
                                                std::array<Index, 3>{arrays, directions, channels},
                                                device);
    const auto p = matrix(power, arrays, directions, directions, 1);
    const auto v = vector_view(valid, directions);
    const auto n = vector_view(counts, arrays);
    Stream stream;
    const auto measure = [&] {
      bartlett_spectrum_from_snapshots<T>(x.dl_tensor(),
                                          a.dl_tensor(),
                                          nullptr,
                                          v.dl_tensor(),
                                          nullptr,
                                          p.dl_tensor(),
                                          n.dl_tensor(),
                                          nullptr,
                                          stream.value);
      check(cudaStreamSynchronize(stream.value));
    };
    measure();
    require(power[0] == 16 && power[1] == 0 && power[2] == 0 && power[3] == 16 && power[4] == 0 &&
                power[5] == 0 && counts[0] == 1 && counts[1] == 1,
            "ULA and URA Bartlett broadside gain, x null, validity and unmasked counts");
    valid[2] = 1;
    measure();
    require(power[2] == 16 && power[5] == 0,
            "A y phase step is orthogonal to the planar array but not the line array");
  }

  template <class T>
  void covariance_rejection_and_null() {
    using Sample = std::complex<T>;
    constexpr Index channels = 3;
    Buffer<Sample> matrix_data(9), response(3), weights(3), samples(6), projected(2);
    Buffer<T> power(1);
    Buffer<std::uint32_t> status(1);
    const auto r = matrix(matrix_data, channels, channels, channels, 1);
    const auto a = matrix(response, 1, channels, channels, 1);
    const auto w = matrix(weights, 1, channels, channels, 1);
    const auto p = vector_view(power, 1);
    const auto s = vector_view(status, 1);
    const auto x = matrix(samples, 2, channels, channels, 1);
    const auto y = matrix(projected, 2, 1, 1, 1);
    Stream stream;
    response[0] = response[1] = {1, 0};
    response[2] = {0, 1};
    constexpr T interference = 100;
    const std::array<Sample, 3> jammer{{{1, 0}, {0, 1}, {1, 0}}};
    for (Index row = 0; row < channels; ++row)
      for (Index col = 0; col < channels; ++col)
        matrix_data[row * channels + col] =
            interference * jammer[row] * std::conj(jammer[col]) + (row == col ? T{1} : T{});

    mvdr_from_covariance<T>(r.dl_tensor(),
                            a.dl_tensor(),
                            nullptr,
                            nullptr,
                            w.dl_tensor(),
                            p.dl_tensor(),
                            s.dl_tensor(),
                            nullptr,
                            stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(status[0] == CURF_MVDR_SUCCESS && power[0] > 0, "Conditioned rank-one jammer");
    for (Index c = 0; c < channels; ++c) {
      samples[c] = response[c];
      samples[channels + c] = jammer[c];
    }
    beamform<T>(x.dl_tensor(), w.dl_tensor(), y.dl_tensor(), -1, stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(std::abs(projected[0] - Sample{1, 0}) < 1e-5 && std::abs(projected[1]) < 0.01,
            "Three-channel weights preserve the look direction and suppress the jammer");

    const auto rejects = [&] {
      mvdr_spectrum_from_covariance<T>(r.dl_tensor(),
                                       a.dl_tensor(),
                                       p.dl_tensor(),
                                       s.dl_tensor(),
                                       stream.value);
      check(cudaStreamSynchronize(stream.value));
      return status[0] == CURF_MVDR_INVALID_COVARIANCE && power[0] == 0;
    };
    for (Index c = 0; c < channels; ++c) matrix_data[c * (channels + 1)] -= T{1};
    require(rejects(), "A Hermitian rank-one covariance fails the relative pivot threshold");
    matrix_data[0] = {-1, 0};
    require(rejects(), "An indefinite covariance is rejected");
    matrix_data[0] = {std::numeric_limits<T>::infinity(), 0};
    require(rejects(), "An infinite covariance is rejected");
    matrix_data[0] = {std::numeric_limits<T>::quiet_NaN(), 0};
    require(rejects(), "A NaN covariance is rejected");
  }

  void bounded_mvdr_scratch() {
    using Sample = std::complex<double>;
    constexpr Index channels = 128, directions = 32769;
    Buffer<Sample> covariance(channels * channels), steering(directions * channels);
    Buffer<double> spectrum(directions);
    Buffer<std::uint32_t> status(directions);
    Buffer<std::uint8_t> validity(directions);
    const auto r = matrix(covariance, channels, channels, channels, 1);
    const auto a = matrix(steering, directions, channels, channels, 1);
    const auto p = vector_view(spectrum, directions);
    const auto s = vector_view(status, directions);
    const auto v = vector_view(validity, directions);
    for (Index c = 0; c < channels; ++c) covariance[c * (channels + 1)] = {1, 0};
    // With 128 complex128 channels the budget allows 32768 lanes. The first
    // and last directions share a lane and have different expected powers.
    validity[0] = validity[directions - 1] = 1;
    steering[0] = {1, 0};
    steering[(directions - 1) * channels + channels - 1] = {2, 0};
    Stream stream;
    PreparedMvdr<double> prepared(r.dl_tensor(), stream.value);
    prepared.evaluate(a.dl_tensor(),
                      v.dl_tensor(),
                      nullptr,
                      p.dl_tensor(),
                      s.dl_tensor(),
                      stream.value);
    prepared.close();
    require(status[0] == CURF_MVDR_SUCCESS && spectrum[0] == 1 &&
                status[directions - 1] == CURF_MVDR_SUCCESS && spectrum[directions - 1] == 0.25 &&
                status[directions - 2] == CURF_MVDR_INVALID_DIRECTION,
            "MVDR reuses bounded scratch across grid-stride passes");
  }

  void counted_mvdr() {
    using Sample = std::complex<float>;
    constexpr Index channels = 2, beams = 2;
    Buffer<Sample> data(48), response(4);
    Buffer<float> spectrum(24);
    Buffer<std::uint32_t> outcomes(12), row_count_status(2);
    Buffer<Index> counts(2);
    std::fill_n(data.data, data.size, Sample{std::numeric_limits<float>::quiet_NaN(), 0});
    const std::array<Index, 4> data_shape{2, 2, channels, channels}, data_strides{24, 10, 1, 3};
    const std::array<Index, 3> output_shape{2, 2, beams}, output_strides{12, 5, 2};
    const auto r =
        curf::make_tensor_descriptor(data.data, data_shape, data_strides, device, sizeof(Sample));
    const auto a = matrix(response, beams, channels, channels, 1);
    const auto p = curf::make_tensor_descriptor(spectrum.data,
                                                output_shape,
                                                output_strides,
                                                device,
                                                sizeof(float));
    const auto s = curf::make_tensor_descriptor(outcomes.data, output_shape, device);
    const auto rows = vector_view(counts, 2);
    const auto rs = vector_view(row_count_status, 2);
    counts[0] = 1;
    counts[1] = 3;
    response[0] = {1, 0};
    response[3] = {1, 0};
    data[1] = {2, 0};
    data[2] = data[4] = Sample{};
    data[5] = {3, 0};
    Stream stream;
    mvdr_from_covariance<float>(r.dl_tensor(),
                                a.dl_tensor(),
                                nullptr,
                                rows.dl_tensor(),
                                nullptr,
                                p.dl_tensor(),
                                s.dl_tensor(),
                                rs.dl_tensor(),
                                stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(std::abs(spectrum[1] - 2.f) < 1e-6f && std::abs(spectrum[3] - 3.f) < 1e-6f &&
                outcomes[0] == 0 && outcomes[1] == 0 && row_count_status[1] != 0,
            "Counted MVDR accepts a strided active matrix");
    for (Index i = 2; i < 8; ++i)
      require(outcomes[i] == CURF_MVDR_INACTIVE &&
                  spectrum[1 + i / 4 * 12 + i / 2 % 2 * 5 + i % 2 * 2] == 0,
              "MVDR does not read inactive covariance");
    Buffer<std::uint8_t> mask(8), direction_validity(8);
    const auto look_mask =
        curf::make_tensor_descriptor(mask.data, std::array<Index, 3>{2, 2, channels}, device);
    auto bool_mask = look_mask.dl_tensor();
    bool_mask.dtype.code = kDLBool;
    const auto valid = curf::make_tensor_descriptor(direction_validity.data, output_shape, device);
    mask[0] = mask[1] = direction_validity[0] = 1;
    mvdr_from_snapshots<float>(r.dl_tensor(),
                               a.dl_tensor(),
                               bool_mask,
                               valid.dl_tensor(),
                               rows.dl_tensor(),
                               nullptr,
                               p.dl_tensor(),
                               s.dl_tensor(),
                               rs.dl_tensor(),
                               stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(std::abs(spectrum[1] - 2.f) < 1e-6f && outcomes[0] == CURF_MVDR_SUCCESS &&
                spectrum[3] == 0 && outcomes[1] == CURF_MVDR_INVALID_DIRECTION &&
                outcomes[2] == CURF_MVDR_INACTIVE && row_count_status[1] != 0,
            "Counted masked MVDR accepts shared steering with item-specific validity");
    const auto empty = curf::make_tensor_descriptor(data.data,
                                                    std::array<Index, 4>{2, 0, channels, channels},
                                                    device);
    const auto empty_p =
        curf::make_tensor_descriptor(spectrum.data, std::array<Index, 3>{2, 0, beams}, device);
    const auto empty_s =
        curf::make_tensor_descriptor(outcomes.data, std::array<Index, 3>{2, 0, beams}, device);
    counts[0] = 0;
    mvdr_from_covariance<float>(empty.dl_tensor(),
                                a.dl_tensor(),
                                nullptr,
                                rows.dl_tensor(),
                                nullptr,
                                empty_p.dl_tensor(),
                                empty_s.dl_tensor(),
                                rs.dl_tensor(),
                                stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(row_count_status[0] == 0 && row_count_status[1] != 0,
            "Zero row capacity publishes status");
  }

  double warm_microseconds(cudaStream_t stream, const auto& call) {
    call();
    check(cudaStreamSynchronize(stream));
    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) call();
    check(cudaStreamSynchronize(stream));
    using Microseconds = std::chrono::duration<double, std::micro>;
    return Microseconds(std::chrono::steady_clock::now() - begin).count() / 20;
  }

  void benchmark_projection(Index channels, Index beams, Index payload) {
    using Sample = std::complex<float>;
    Buffer<Sample> samples(channels * payload), weights(beams * channels);
    Buffer<Sample> padded_weights(beams * (channels + 1)), output(beams * payload);
    std::fill_n(samples.data, samples.size, Sample{1, 2});
    for (Index q = 0; q < beams; ++q) {
      const Index c = q % channels;
      weights[q * channels + c] = {0, 1};
      padded_weights[q * (channels + 1) + c] = {0, 1};
    }
    const auto x = matrix(samples, channels, payload, payload, 1);
    const auto w = matrix(weights, beams, channels, channels, 1);
    const auto padded = matrix(padded_weights, beams, channels, channels + 1, 1);
    const auto y = matrix(output, beams, payload, payload, 1);
    Stream stream;
    struct Timing {
      double first_us;
      double warm_us;
    };
    const auto run = [&](const DLTensor& coefficients) {
      const auto submit = [&] {
        beamform<float>(x.dl_tensor(), coefficients, y.dl_tensor(), 0, stream.value);
      };
      const auto start = std::chrono::steady_clock::now();
      submit();
      check(cudaStreamSynchronize(stream.value));
      const auto first = std::chrono::steady_clock::now() - start;
      const double warm = warm_microseconds(stream.value, submit);
      for (Index i = 0; i < beams * payload; ++i)
        require(output[i] == Sample{2, -1}, "Projection benchmark checks every output");
      using Microseconds = std::chrono::duration<double, std::micro>;
      return Timing{Microseconds(first).count(), warm};
    };
    const Timing compact = run(w.dl_tensor());
    const Timing strided = run(padded.dl_tensor());
    std::printf(
        "Projection C=%ld Q=%ld samples=%ld compact first %.2f warm %.2f us "
        "strided first %.2f warm %.2f us\n",
        channels,
        beams,
        payload,
        compact.first_us,
        compact.warm_us,
        strided.first_us,
        strided.warm_us);
  }

  void benchmark(Index channels, Index beams) {
    using Sample = std::complex<float>;
    Buffer<Sample> cov(channels * channels), response(beams * channels);
    Buffer<float> spectrum(beams);
    Buffer<std::uint32_t> statuses(beams);
    for (Index c = 0; c < channels; ++c) cov[c * (channels + 1)] = {2, 0};
    for (Index q = 0; q < beams; ++q) response[q * channels + q % channels] = {1, 0};
    const auto r = matrix(cov, channels, channels, channels, 1);
    const auto a = matrix(response, beams, channels, channels, 1);
    const auto p = vector_view(spectrum, beams);
    const auto s = vector_view(statuses, beams);
    Stream stream;
    const auto fresh = warm_microseconds(stream.value, [&] {
      mvdr_spectrum_from_covariance<float>(r.dl_tensor(),
                                           a.dl_tensor(),
                                           p.dl_tensor(),
                                           s.dl_tensor(),
                                           stream.value);
    });
    PreparedMvdr<float> prepared(r.dl_tensor(), stream.value);
    const auto reuse = warm_microseconds(stream.value, [&] {
      prepared.spectrum(a.dl_tensor(), p.dl_tensor(), s.dl_tensor(), stream.value);
    });
    prepared.close();
    for (Index q = 0; q < beams; ++q)
      require(statuses[q] == 0 && std::abs(spectrum[q] - 2.f) < 1e-6f,
              "Benchmark checks every output");
    std::printf("C=%ld Q=%ld fresh %.2f us prepared %.2f us\n", channels, beams, fresh, reuse);
  }

  template <class T>
  void bounded_angles() {
    using Sample = std::complex<T>;
    constexpr Index channels = 3, looks = 4, q = 12, target = 8;
    const std::array azimuth{-.41, -.18, .05, .28};
    const std::array elevation{-.24, -.01, .22};
    const auto truth_az = azimuth[target / elevation.size()];
    const auto truth_el = elevation[target % elevation.size()];
    const T tol = std::is_same_v<T, float> ? T{3e-5} : T{1e-12};
    Buffer<Sample> samples(channels * looks), covariance(channels * channels),
        steering(q * (channels + 1) + 1);
    Buffer<T> directions(q * 3), spectrum(q * 2), angles(4);
    Buffer<Index> written(1), look_count(1);
    Buffer<int32_t> request(1);
    Buffer<uint8_t> overflow(1), validity(q), mask(looks);
    Buffer<uint32_t> outcome(1), solve_status(q);
    const auto response = [](long double az, long double el) {
      const auto y = std::sin(az) * std::cos(el), z = std::sin(el);
      const long double pi = std::acos(-1.L);
      return std::array{Sample{1},
                        Sample(std::polar(1.L, pi * y)),
                        Sample(std::polar(1.L, pi * z))};
    };
    const auto truth = response(truth_az, truth_el);
    for (Index i = 0; i < channels; ++i) {
      for (Index j = 0; j < channels; ++j) {
        covariance[i * channels + j] = truth[i] * std::conj(truth[j]) + T(i == j);
        samples[i * looks + j] = T(2 * (i == j));
      }
      samples[i * looks + channels] = T(2) * truth[i];
    }
    for (Index i = 0; i < q; ++i) {
      const auto az = azimuth[i / elevation.size()], el = elevation[i % elevation.size()];
      directions[i * 3] = T(std::cos(az) * std::cos(el));
      directions[i * 3 + 1] = T(std::sin(az) * std::cos(el));
      directions[i * 3 + 2] = T(std::sin(el));
      const auto a = response(az, el);
      std::copy(a.begin(), a.end(), steering.data + 1 + i * (channels + 1));
      validity[i] = 1;
    }
    std::fill_n(mask.data, looks, 1);
    request[0] = 1;
    const auto x = matrix(samples, channels, looks, looks, 1);
    const auto r = matrix(covariance, channels, channels, channels, 1);
    const auto a = curf::make_tensor_descriptor(steering.data,
                                                std::array<Index, 2>{q, channels},
                                                std::array<Index, 2>{channels + 1, 1},
                                                device,
                                                sizeof(Sample));
    const auto d = matrix(directions, q, 3, 3, 1);
    const auto p = curf::make_tensor_descriptor(spectrum.data,
                                                std::array<Index, 1>{q},
                                                std::array<Index, 1>{2},
                                                device);
    const auto m = vector_view(mask, looks), v = vector_view(validity, q);
    const auto s = vector_view(solve_status, q);
    const auto scalar = [](auto& buffer) {
      return curf::make_tensor_descriptor(buffer.data, std::array<Index, 0>{}, device);
    };
    const auto n = scalar(written), o = scalar(overflow), status = scalar(outcome);
    const auto requests = scalar(request), k = scalar(look_count);
    const auto result = matrix(angles, 2, 2, 2, 1);
    const auto empty =
        curf::make_tensor_descriptor(static_cast<T*>(nullptr), std::array<Index, 2>{0, 2}, device);
    Stream first, second;
    const auto check_angle = [&](cudaStream_t stream) {
      check(cudaStreamSynchronize(stream));
      require(outcome[0] == 0 && written[0] == 1 && !overflow[0] &&
                  std::abs(angles[0] - truth_az) < tol && std::abs(angles[1] - truth_el) < tol &&
                  std::isnan(angles[2]) && std::isnan(angles[3]),
              "Independent planar angle recovery and NaN padding");
    };
    const auto convention = curf::coordinates::radar_boresight;
    const auto top = PartialAngleResults::top_results;
    const auto complete = PartialAngleResults::require_complete;
    const auto query = estimate_bartlett_grid_from_snapshots_requirements<T>(x.dl_tensor(),
                                                                             a.dl_tensor(),
                                                                             m.dl_tensor(),
                                                                             azimuth,
                                                                             elevation,
                                                                             v.dl_tensor(),
                                                                             nullptr,
                                                                             requests.dl_tensor(),
                                                                             2,
                                                                             true,
                                                                             true);
    require(query.selection.angles.shape == std::vector<Index>{2, 2} &&
                query.spectrum->shape == std::vector<Index>{q} && query.look_counts->shape.empty(),
            "Grid sizing with scalar look counts");
    estimate_bartlett_grid_from_snapshots<T>(x.dl_tensor(),
                                             a.dl_tensor(),
                                             m.dl_tensor(),
                                             azimuth,
                                             elevation,
                                             v.dl_tensor(),
                                             nullptr,
                                             requests.dl_tensor(),
                                             p.dl_tensor(),
                                             k.dl_tensor(),
                                             result.dl_tensor(),
                                             n.dl_tensor(),
                                             o.dl_tensor(),
                                             status.dl_tensor(),
                                             nullptr,
                                             0,
                                             complete,
                                             convention,
                                             false,
                                             first.value);
    check_angle(first.value);
    require(look_count[0] == looks && std::abs(spectrum[target * 2] - T{12}) < tol,
            "Analytic Bartlett spectrum through a strided destination");
    estimate_bartlett_from_covariance<T>(r.dl_tensor(),
                                         a.dl_tensor(),
                                         d.dl_tensor(),
                                         v.dl_tensor(),
                                         nullptr,
                                         1,
                                         nullptr,
                                         result.dl_tensor(),
                                         n.dl_tensor(),
                                         o.dl_tensor(),
                                         status.dl_tensor(),
                                         nullptr,
                                         0,
                                         complete,
                                         convention,
                                         first.value);
    check_angle(first.value);
    estimate_mvdr_from_snapshots<T>(x.dl_tensor(),
                                    a.dl_tensor(),
                                    m.dl_tensor(),
                                    d.dl_tensor(),
                                    v.dl_tensor(),
                                    nullptr,
                                    1,
                                    p.dl_tensor(),
                                    s.dl_tensor(),
                                    result.dl_tensor(),
                                    n.dl_tensor(),
                                    o.dl_tensor(),
                                    status.dl_tensor(),
                                    nullptr,
                                    0,
                                    complete,
                                    convention,
                                    first.value);
    check_angle(first.value);
    require(std::abs(spectrum[target * 2] - T{4} / T{3}) < tol, "Analytic Capon power");

    PreparedMvdr<T> prepared(r.dl_tensor(), first.value);
    validity[0] = 0;
    for (Index c = 0; c < channels; ++c) steering[1 + (channels + 1) + c] = Sample{};
    const auto evaluate_grid = [&](const auto& output) {
      prepared.estimate_grid_angles(a.dl_tensor(),
                                    azimuth,
                                    elevation,
                                    v.dl_tensor(),
                                    requests.dl_tensor(),
                                    p.dl_tensor(),
                                    s.dl_tensor(),
                                    output.dl_tensor(),
                                    n.dl_tensor(),
                                    o.dl_tensor(),
                                    status.dl_tensor(),
                                    0,
                                    top,
                                    convention,
                                    false,
                                    second.value);
    };
    evaluate_grid(result);
    check_angle(second.value);
    require(solve_status[0] == CURF_MVDR_INVALID_DIRECTION &&
                solve_status[1] == CURF_MVDR_INVALID_DIRECTION &&
                solve_status[target] == CURF_MVDR_SUCCESS,
            "One disabled and one failed solve");
    const auto prepared_power = spectrum[target * 2];
    estimate_mvdr_grid_from_covariance<T>(r.dl_tensor(),
                                          a.dl_tensor(),
                                          azimuth,
                                          elevation,
                                          v.dl_tensor(),
                                          nullptr,
                                          1,
                                          p.dl_tensor(),
                                          s.dl_tensor(),
                                          result.dl_tensor(),
                                          n.dl_tensor(),
                                          o.dl_tensor(),
                                          status.dl_tensor(),
                                          nullptr,
                                          0,
                                          complete,
                                          convention,
                                          false,
                                          first.value);
    check_angle(first.value);
    require(prepared_power == spectrum[target * 2],
            "Fresh and prepared use the same factors and solve");
    evaluate_grid(empty);
    check(cudaStreamSynchronize(second.value));
    require(outcome[0] == CURF_ANGLE_SELECTION_INCOMPLETE && written[0] == 0 && overflow[0],
            "Zero capacity probes for overflow");
    const auto angle_only = prepared.grid_angle_requirements(a.dl_tensor(),
                                                             azimuth,
                                                             elevation,
                                                             v.dl_tensor(),
                                                             1,
                                                             2,
                                                             false,
                                                             false);
    require(!angle_only.spectrum && !angle_only.direction_status,
            "Requirements omit both scan diagnostics");
    prepared.estimate_grid_angles(a.dl_tensor(),
                                  azimuth,
                                  elevation,
                                  requests.dl_tensor(),
                                  result.dl_tensor(),
                                  n.dl_tensor(),
                                  o.dl_tensor(),
                                  status.dl_tensor(),
                                  0,
                                  top,
                                  convention,
                                  true,
                                  second.value);
    check(cudaStreamSynchronize(second.value));
    require(outcome[0] == 0 && written[0] == 1 && !overflow[0] &&
                std::abs(angles[0] - truth_az) <= .115 + tol &&
                std::abs(angles[1] - truth_el) <= .115 + tol,
            "Refined flattened grid uses optional internal MVDR status");
    estimate_bartlett_from_covariance<T>(r.dl_tensor(),
                                         a.dl_tensor(),
                                         d.dl_tensor(),
                                         2,
                                         result.dl_tensor(),
                                         n.dl_tensor(),
                                         o.dl_tensor(),
                                         status.dl_tensor(),
                                         2,
                                         top,
                                         convention,
                                         first.value);
    check(cudaStreamSynchronize(first.value));
    require(outcome[0] == CURF_ANGLE_SELECTION_INCOMPLETE && written[0] == 1 && !overflow[0] &&
                std::abs(angles[0] - truth_az) < tol,
            "Short list overload obeys nonzero spherical separation");

    const auto rejects = [&](auto&& call) {
      try {
        call();
      } catch (const curf::Error& error) {
        return error.status() == CURF_ERROR_INVALID_ARGUMENT;
      }
      return false;
    };
    require(rejects([&] {
              prepared.estimate_grid_angles(a.dl_tensor(),
                                            azimuth,
                                            std::span(elevation).first(2),
                                            1,
                                            result.dl_tensor(),
                                            n.dl_tensor(),
                                            o.dl_tensor(),
                                            status.dl_tensor());
            }),
            "Mismatched axes are refused");
    require(rejects([&] {
              estimate_bartlett_from_snapshots<T>(x.dl_tensor(),
                                                  a.dl_tensor(),
                                                  m.dl_tensor(),
                                                  d.dl_tensor(),
                                                  nullptr,
                                                  nullptr,
                                                  1,
                                                  nullptr,
                                                  nullptr,
                                                  result.dl_tensor(),
                                                  n.dl_tensor(),
                                                  o.dl_tensor(),
                                                  status.dl_tensor(),
                                                  nullptr);
            }),
            "Masked Bartlett requires look counts");
    cudaGraph_t graph = nullptr;
    check(cudaStreamBeginCapture(first.value, cudaStreamCaptureModeGlobal));
    const auto refused =
        curf_estimate_bartlett_from_covariance(&r.dl_tensor(),
                                               &a.dl_tensor(),
                                               &d.dl_tensor(),
                                               nullptr,
                                               nullptr,
                                               1,
                                               nullptr,
                                               nullptr,
                                               &result.dl_tensor(),
                                               &n.dl_tensor(),
                                               &o.dl_tensor(),
                                               &status.dl_tensor(),
                                               nullptr,
                                               0,
                                               CURF_ANGLE_SELECTION_REQUIRE_COMPLETE,
                                               convention.c_record(),
                                               first.value,
                                               nullptr);
    check(cudaStreamEndCapture(first.value, &graph));
    check(cudaGraphDestroy(graph));
    require(refused == CURF_ERROR_NOT_SUPPORTED, "Combined Bartlett refuses capture");
    prepared.close();

    const auto one = matrix(angles, 1, 2, 2, 1);
    const auto truncate = [&](PartialAngleResults partial, Index expected) {
      estimate_bartlett_from_snapshots<T>(x.dl_tensor(),
                                          a.dl_tensor(),
                                          m.dl_tensor(),
                                          d.dl_tensor(),
                                          v.dl_tensor(),
                                          nullptr,
                                          2,
                                          nullptr,
                                          k.dl_tensor(),
                                          one.dl_tensor(),
                                          n.dl_tensor(),
                                          o.dl_tensor(),
                                          status.dl_tensor(),
                                          nullptr,
                                          0,
                                          partial,
                                          convention,
                                          first.value);
      check(cudaStreamSynchronize(first.value));
      require(outcome[0] == CURF_ANGLE_SELECTION_INCOMPLETE && written[0] == expected &&
                  overflow[0] &&
                  (expected ? std::abs(angles[0] - truth_az) < tol : std::isnan(angles[0])),
              "Capacity truncation honors partial policy");
    };
    truncate(top, 1);
    truncate(complete, 0);

    std::fill_n(mask.data, looks, 0);
    estimate_bartlett_grid_from_snapshots<T>(x.dl_tensor(),
                                             a.dl_tensor(),
                                             m.dl_tensor(),
                                             azimuth,
                                             elevation,
                                             v.dl_tensor(),
                                             nullptr,
                                             1,
                                             nullptr,
                                             k.dl_tensor(),
                                             result.dl_tensor(),
                                             n.dl_tensor(),
                                             o.dl_tensor(),
                                             status.dl_tensor(),
                                             nullptr,
                                             0,
                                             top,
                                             convention,
                                             false,
                                             first.value);
    check(cudaStreamSynchronize(first.value));
    require(outcome[0] == CURF_ANGLE_SELECTION_NO_VALID_LOOKS && !written[0] && !overflow[0] &&
                look_count[0] == 0 && std::isnan(angles[0]),
            "Masked Bartlett no looks");
    estimate_mvdr_grid_from_snapshots<T>(x.dl_tensor(),
                                         a.dl_tensor(),
                                         m.dl_tensor(),
                                         azimuth,
                                         elevation,
                                         v.dl_tensor(),
                                         nullptr,
                                         1,
                                         nullptr,
                                         s.dl_tensor(),
                                         result.dl_tensor(),
                                         n.dl_tensor(),
                                         o.dl_tensor(),
                                         status.dl_tensor(),
                                         nullptr,
                                         0,
                                         top,
                                         convention,
                                         false,
                                         first.value);
    check(cudaStreamSynchronize(first.value));
    require(outcome[0] == CURF_ANGLE_SELECTION_NO_VALID_LOOKS && !written[0] && !overflow[0] &&
                solve_status[0] == CURF_MVDR_NO_LOOKS,
            "No looks survive angle composition");

    covariance[0] = Sample{};
    estimate_mvdr_from_covariance<T>(r.dl_tensor(),
                                     a.dl_tensor(),
                                     d.dl_tensor(),
                                     v.dl_tensor(),
                                     nullptr,
                                     requests.dl_tensor(),
                                     nullptr,
                                     s.dl_tensor(),
                                     result.dl_tensor(),
                                     n.dl_tensor(),
                                     o.dl_tensor(),
                                     status.dl_tensor(),
                                     nullptr,
                                     0,
                                     complete,
                                     convention,
                                     first.value);
    check(cudaStreamSynchronize(first.value));
    require(outcome[0] == CURF_ANGLE_SELECTION_INVALID_DATA &&
                solve_status[0] == CURF_MVDR_INVALID_COVARIANCE && !written[0] && !overflow[0] &&
                std::isnan(angles[0]),
            "Covariance failure differs from missing candidates");
    estimate_mvdr_from_covariance<T>(r.dl_tensor(),
                                     a.dl_tensor(),
                                     d.dl_tensor(),
                                     requests.dl_tensor(),
                                     result.dl_tensor(),
                                     n.dl_tensor(),
                                     o.dl_tensor(),
                                     status.dl_tensor(),
                                     0,
                                     complete,
                                     convention,
                                     first.value);
    check(cudaStreamSynchronize(first.value));
    require(outcome[0] == CURF_ANGLE_SELECTION_INVALID_DATA && !written[0] && !overflow[0] &&
                std::isnan(angles[0]),
            "Omitted direction status retains covariance failure");
  }

  void counted_angle_selection() {
    constexpr Index items = 3, q = 4;
    Buffer<std::complex<float>> covariance(items), steering(q);
    Buffer<float> directions(q * 3), angles(items * 4);
    Buffer<uint8_t> validity(items * q), overflow(items);
    Buffer<int32_t> requested(items);
    Buffer<Index> rows(1), written(items);
    Buffer<uint32_t> outcome(items), solve_status(items * q), row_status(1);
    const std::array azimuth{-.4, -.1, .2, .5};
    const std::array elevation{0.};
    for (Index i = 0; i < q; ++i) {
      steering[i] = {1, 0};
      directions[i * 3] = static_cast<float>(std::cos(azimuth[i]));
      directions[i * 3 + 1] = static_cast<float>(std::sin(azimuth[i]));
      directions[i * 3 + 2] = 0;
      validity[i] = i == 0;
      validity[q + i] = i == 2;
    }
    covariance[0] = {1, 0};
    covariance[1] = {1, 0};
    requested[0] = 1;
    requested[1] = 2;
    rows[0] = 2;
    const auto view = [](auto& buffer, const auto& shape) {
      return curf::make_tensor_descriptor(buffer.data, shape, device);
    };
    const auto r = view(covariance, std::array<Index, 3>{items, 1, 1});
    const auto a = matrix(steering, q, 1, 1, 1);
    const auto d = matrix(directions, q, 3, 3, 1);
    const auto m = matrix(validity, items, q, q, 1);
    const auto counts = vector_view(requested, items);
    const auto s = matrix(solve_status, items, q, q, 1);
    const auto out = view(angles, std::array<Index, 3>{items, 2, 2});
    const auto w = vector_view(written, items);
    const auto o = vector_view(overflow, items);
    const auto status = vector_view(outcome, items);
    const auto active = vector_view(rows, 1);
    const auto row_out = vector_view(row_status, 1);
    Stream stream;
    const auto run = [&] {
      estimate_mvdr_grid_from_covariance<float>(r.dl_tensor(),
                                                a.dl_tensor(),
                                                azimuth,
                                                elevation,
                                                m.dl_tensor(),
                                                active.dl_tensor(),
                                                counts.dl_tensor(),
                                                nullptr,
                                                s.dl_tensor(),
                                                out.dl_tensor(),
                                                w.dl_tensor(),
                                                o.dl_tensor(),
                                                status.dl_tensor(),
                                                row_out.dl_tensor(),
                                                0,
                                                PartialAngleResults::top_results,
                                                curf::coordinates::radar_boresight,
                                                false,
                                                stream.value);
      check(cudaStreamSynchronize(stream.value));
    };
    run();
    require(row_status[0] == 0 && outcome[0] == 0 && written[0] == 1 && !overflow[0] &&
                std::abs(angles[0] - azimuth[0]) < 1e-6 &&
                outcome[1] == CURF_ANGLE_SELECTION_INCOMPLETE && written[1] == 1 && !overflow[1] &&
                std::abs(angles[4] - azimuth[2]) < 1e-6 &&
                outcome[2] == CURF_ANGLE_SELECTION_INACTIVE_ROW && !written[2] && !overflow[2] &&
                std::isnan(angles[8]) && solve_status[2 * q] == CURF_MVDR_INACTIVE,
            "Item validity, candidate shortage, and unread inactive tail compose");
    requested[0] = -1;
    requested[1] = 0;
    run();
    require(outcome[0] == CURF_ANGLE_SELECTION_INVALID_REQUESTED_COUNT &&
                outcome[1] == CURF_ANGLE_SELECTION_SUCCESS && !written[1] && !overflow[1],
            "Invalid and zero device requests remain distinct");
    for (Index count : {Index{0}, Index{-1}, items + 1}) {
      rows[0] = count;
      run();
      require((row_status[0] == 0) == (count == 0) &&
                  std::all_of(
                      outcome.data,
                      outcome.data + items,
                      [](uint32_t value) { return value == CURF_ANGLE_SELECTION_INACTIVE_ROW; }),
              "Invalid collections keep the independent row status");
    }
    rows[0] = items;
    covariance[2] = {1, 0};
    requested[0] = requested[1] = requested[2] = 1;
    std::fill_n(validity.data + 2 * q, q, 1);
    run();
    require(
        row_status[0] == 0 &&
            std::all_of(written.data, written.data + items, [](Index value) { return value == 1; }),
        "Full row capacity evaluates every item");

    const auto alias = curf::make_tensor_descriptor(reinterpret_cast<uint32_t*>(written.data),
                                                    std::array<Index, 1>{items},
                                                    device);
    bool rejected = false;
    try {
      estimate_mvdr_from_covariance<float>(r.dl_tensor(),
                                           a.dl_tensor(),
                                           d.dl_tensor(),
                                           m.dl_tensor(),
                                           active.dl_tensor(),
                                           counts.dl_tensor(),
                                           nullptr,
                                           s.dl_tensor(),
                                           out.dl_tensor(),
                                           w.dl_tensor(),
                                           o.dl_tensor(),
                                           alias.dl_tensor(),
                                           row_out.dl_tensor());
    } catch (const curf::Error& error) {
      rejected = error.status() == CURF_ERROR_INVALID_ARGUMENT;
    }
    require(rejected && written[0] == 1,
            "Angle side-output aliases are rejected before submission");

    rows[0] = 1;
    const auto empty_r = view(covariance, std::array<Index, 3>{0, 1, 1});
    const auto empty_s = view(solve_status, std::array<Index, 2>{0, q});
    const auto empty_a = view(angles, std::array<Index, 3>{0, 2, 2});
    const auto empty_w = vector_view(written, 0);
    const auto empty_o = vector_view(overflow, 0);
    const auto empty_status = vector_view(outcome, 0);
    estimate_mvdr_from_covariance<float>(empty_r.dl_tensor(),
                                         a.dl_tensor(),
                                         d.dl_tensor(),
                                         nullptr,
                                         active.dl_tensor(),
                                         1,
                                         nullptr,
                                         empty_s.dl_tensor(),
                                         empty_a.dl_tensor(),
                                         empty_w.dl_tensor(),
                                         empty_o.dl_tensor(),
                                         empty_status.dl_tensor(),
                                         row_out.dl_tensor(),
                                         0,
                                         PartialAngleResults::require_complete,
                                         curf::coordinates::radar_boresight,
                                         stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(row_status[0] != 0, "Zero row capacity still validates collection counts");
  }

  void grid_neighbor_validity() {
    constexpr Index az_count = 3, el_count = 5, q = az_count * el_count;
    const std::array azimuth{-.2, 0., .2};
    const std::array elevation{-.4, -.2, 0., .2, .4};
    Buffer<double> power(2 * q), angles(8);
    Buffer<uint8_t> validity(2 * q), overflow(2);
    Buffer<uint32_t> status(2);
    Buffer<Index> written(2);
    std::fill_n(power.data, 2 * q, 0.);
    std::fill_n(validity.data, 2 * q, 1);
    for (Index item = 0; item < 2; ++item) {
      const auto base = item * q;
      power[base] = 10;
      power[base + 7] = 4;
      power[base + 8] = 8;
      power[base + 9] = item ? 6 : 9;
      power[base + 3] = power[base + 13] = 2;
    }
    validity[9] = 0;
    const std::array<Index, 3> grid_shape{2, az_count, el_count};
    const auto p = curf::make_tensor_descriptor(power.data, grid_shape, device);
    const auto v = curf::make_tensor_descriptor(validity.data, grid_shape, device);
    const auto a = curf::make_tensor_descriptor(angles.data, std::array<Index, 3>{2, 2, 2}, device);
    Stream stream;
    select_grid_angles<double>(p.dl_tensor(),
                               azimuth,
                               elevation,
                               v.dl_tensor(),
                               nullptr,
                               2,
                               a.dl_tensor(),
                               vector_view(written, 2).dl_tensor(),
                               vector_view(overflow, 2).dl_tensor(),
                               vector_view(status, 2).dl_tensor(),
                               nullptr,
                               0,
                               PartialAngleResults::require_complete,
                               curf::coordinates::radar_boresight,
                               true,
                               stream.value);
    check(cudaStreamSynchronize(stream.value));
    const double refined = .2 + .2 * .5 * (4 - 6) / (4 - 2 * 8 + 6);
    require(status[0] == 0 && status[1] == 0 && written[0] == 2 && written[1] == 2 &&
                !overflow[0] && !overflow[1] && std::abs(angles[3] - .2) < 1e-12 &&
                std::abs(angles[7] - refined) < 1e-12,
            "Disabled neighbors cannot block a peak or participate in refinement");
  }

  void host_metadata() {
    std::array<Index, 3> shape{2, 3, 4};
    std::array<Index, 2> weight_shape{5, 3};
    const DLTensor x{nullptr, device, 3, {kDLComplex, 64, 1}, shape.data(), nullptr, 0};
    const DLTensor a{nullptr, device, 2, {kDLComplex, 64, 1}, weight_shape.data(), nullptr, 0};
    const auto size = beamform_requirements<float>(x, a, 1);
    require(size.shape == std::vector<Index>{2, 5, 4} && size.storage_bytes == 320,
            "Driverless channel replacement requirements");
    const auto spectrum =
        bartlett_spectrum_from_snapshots_requirements<float>(x, a, nullptr, nullptr, nullptr, true);
    require(spectrum.spectrum.shape == std::vector<Index>{2, 5} && spectrum.look_counts &&
                spectrum.look_counts->shape == std::vector<Index>{2},
            "Driverless look counts metadata");
    std::array<Index, 2> direction_shape{5, 3};
    const DLTensor d{nullptr, device, 2, {kDLFloat, 32, 1}, direction_shape.data(), nullptr, 0};
    const auto angle = estimate_bartlett_from_snapshots_requirements<
        float>(x, a, nullptr, d, nullptr, nullptr, 1, 0, false, true);
    require(angle.selection.angles.shape == std::vector<Index>{2, 0, 2} &&
                angle.selection.angles.storage_bytes == 0 && !angle.spectrum &&
                angle.look_counts->shape == std::vector<Index>{2},
            "Driverless compact angle sizing separates capacity from request");
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    host_metadata();
    if (argc == 2 && std::string_view(argv[1]) == "--host") return 0;
    if (argc == 2 && std::string_view(argv[1]) == "--benchmark") {
      benchmark_projection(32, 2, 256);
      benchmark_projection(64, 16, 4096);
      benchmark_projection(128, 64, 4096);
      benchmark(32, 257);
      benchmark(64, 4609);
      benchmark(128, 1024);
      benchmark(256, 1024);
      return 0;
    }
    projection_and_padding<float>();
    projection_and_padding<double>();
    single_beam_partition();
    compact_projection<float>();
    compact_projection<float>(true);
    compact_projection<double>();
    adaptive<float>();
    adaptive<double>();
    bartlett_array_patterns<float>();
    bartlett_array_patterns<double>();
    covariance_rejection_and_null<float>();
    covariance_rejection_and_null<double>();
    counted_mvdr();
    bounded_mvdr_scratch();
    bounded_angles<float>();
    bounded_angles<double>();
    counted_angle_selection();
    grid_neighbor_validity();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
