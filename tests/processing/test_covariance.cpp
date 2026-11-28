// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <chrono>
#include <cstdio>
#include <limits>
#include <string_view>

#include "curf/signal/covariance.hpp"
#include "curf/signal/snapshot.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using namespace curf::signal;
  using namespace curf::coordinates;
  using namespace curf_test;
  using Index = std::int64_t;

  template <class T>
  void dense(Index channels, Index looks, Index items, bool timing = false, bool offset = false) {
    using Complex = std::complex<T>;
    const Index first = offset ? 1 : 0;
    const std::size_t in_count = items * channels * looks;
    const std::size_t out_count = items * channels * channels;
    Buffer<Complex> in(in_count + first), out(out_count + first);
    const std::uint64_t byte_offset = first * sizeof(Complex);
    constexpr Complex guard{-42, 17};
    if (offset) in[0] = out[0] = guard;
    Buffer<Index> counts(items);
    const std::array dims{items, channels, looks}, shape{items, channels, channels};
    const auto x =
        curf::make_tensor_descriptor(in.data, dims, DLDevice{kDLCUDAManaged, 0}, byte_offset);
    const auto r =
        curf::make_tensor_descriptor(out.data, shape, DLDevice{kDLCUDAManaged, 0}, byte_offset);
    const auto n = vector_view(counts, items);
    Buffer<Complex> pitched(2 * items * channels * looks);
    const std::array<Index, 3> strides{2 * channels * looks, 2 * looks, 2};
    const auto strided =
        curf::make_tensor_descriptor(pitched.data, dims, strides, DLDevice{kDLCUDAManaged, 0});
    for (Index i = 0; i < items * channels * looks; ++i)
      in[first + i] = {static_cast<T>(i % 17 - 8) / T{8}, static_cast<T>(i % 53 - 26) / T{32}};
    for (std::size_t i = 0; i < in_count; ++i) pitched[2 * i] = in[first + i];
    Stream stream;
    for (const bool general : {false, true}) {
      const auto submit = [&] {
        covariance<T>(general ? strided.dl_tensor() : x.dl_tensor(),
                      nullptr,
                      nullptr,
                      r.dl_tensor(),
                      n.dl_tensor(),
                      nullptr,
                      stream.value);
      };
      const auto start = std::chrono::steady_clock::now();
      submit();
      const auto submitted = std::chrono::steady_clock::now();
      check(cudaStreamSynchronize(stream.value));
      const auto finished = std::chrono::steady_clock::now();
      if (timing) {
        const auto warm = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 30; ++rep) submit();
        check(cudaStreamSynchronize(stream.value));
        const auto end = std::chrono::steady_clock::now();
        using Microseconds = std::chrono::duration<double, std::micro>;
        std::printf("%s %zu-bit C=%ld K=%ld B=%ld submit %.2f first %.2f warm %.2f us\n",
                    general ? "CUDA" : "dense",
                    sizeof(T) * 16,
                    channels,
                    looks,
                    items,
                    Microseconds(submitted - start).count(),
                    Microseconds(finished - start).count(),
                    Microseconds(end - warm).count() / 30);
      }
      for (Index b = 0; b < items; ++b)
        for (Index i = 0; i < channels; ++i)
          for (Index j = 0; j < channels; ++j) {
            Z expected{};
            for (Index k = 0; k < looks; ++k)
              expected += Z(in[first + (b * channels + i) * looks + k]) *
                          std::conj(Z(in[first + (b * channels + j) * looks + k]));
            expected /= looks;
            require(std::abs(Z(out[first + (b * channels + i) * channels + j]) - expected) <
                        (sizeof(T) == 4 ? 2e-6L : 2e-13L),
                    "Complex covariance reference");
          }
      for (Index b = 0; b < items; ++b) require(counts[b] == looks, "Usable look counts");
    }
    if (!timing) {
      Buffer<Complex> other(items * channels * channels);
      const auto second_output =
          curf::make_tensor_descriptor(other.data, shape, DLDevice{kDLCUDAManaged, 0});
      Stream second;
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t executable = nullptr;
      check(cudaStreamBeginCapture(second.value, cudaStreamCaptureModeGlobal));
      covariance<T>(x.dl_tensor(), second_output.dl_tensor(), second.value);
      check(cudaStreamEndCapture(second.value, &graph));
      check(cudaGraphInstantiate(&executable, graph, 0));
      covariance<T>(x.dl_tensor(), r.dl_tensor(), stream.value);
      check(cudaGraphLaunch(executable, second.value));
      check(cudaStreamSynchronize(stream.value));
      check(cudaStreamSynchronize(second.value));
      for (std::size_t i = 0; i < out_count; ++i)
        require(std::abs(Z(out[first + i]) - Z(other[i])) < (sizeof(T) == 4 ? 2e-6L : 2e-13L),
                "Concurrent eager and captured covariance agree");
      if (offset)
        require(in[0] == guard && out[0] == guard, "Covariance touched the byte-offset guard");
      check(cudaGraphExecDestroy(executable));
      check(cudaGraphDestroy(graph));
    }
  }

  void gathered_covariance() {
    using Sample = std::complex<float>;
    constexpr Index batches = 2, rows = 2, channels = 2, bins = 3, looks = 3;
    constexpr DLDevice managed{kDLCUDAManaged, 0};
    constexpr Sample guard{-99, 17};
    constexpr Index entries = batches * rows * channels * channels;
    Buffer<Sample> cube(batches * channels * bins), gathered(batches * rows * channels * looks),
        statistics(2 * entries + 1);
    Buffer<Index> active(batches), usable(batches * rows);
    Buffer<std::uint8_t> mask(batches * rows * looks);
    Buffer<std::uint32_t> gather_status(batches), covariance_status(batches);
    DeviceBuffer<Index> selection(batches * rows * 2);
    const auto sample = [&](Index batch, Index channel, Index bin) -> Sample& {
      return cube[(batch * channels + channel) * bins + bin];
    };
    for (Index batch = 0; batch < batches; ++batch)
      for (Index bin = 0; bin < bins; ++bin) {
        sample(batch, 0, bin) = {1.f + batch + bin, 0};
        sample(batch, 1, bin) = {0, 2.f + bin};
      }
    std::fill_n(statistics.data, statistics.size, guard);

    const auto input = curf::make_tensor_descriptor(cube.data,
                                                    std::array{batches, channels, Index{1}, bins},
                                                    managed);
    const auto selected = curf::make_tensor_descriptor(selection.data,
                                                       std::array{batches, rows, Index{2}},
                                                       DLDevice{kDLCUDA, 0});
    const auto snapshots = curf::make_tensor_descriptor(gathered.data,
                                                        std::array{batches, rows, channels, looks},
                                                        managed);
    const auto mask_view =
        curf::make_tensor_descriptor(mask.data, std::array{batches, rows, looks}, managed);
    const auto result = curf::make_tensor_descriptor(
        statistics.data,
        std::array{batches, rows, channels, channels},
        std::array{rows * channels * channels * 2, channels * channels * 2, channels * 2, Index{2}},
        managed,
        sizeof(Sample));
    const auto usable_view =
        curf::make_tensor_descriptor(usable.data, std::array{batches, rows}, managed);
    const auto counts = vector_view(active, batches);
    const auto gather_flags = vector_view(gather_status, batches);
    const auto covariance_flags = vector_view(covariance_status, batches);

    Stream stream;
    // The last row of batch 1 never activates. Row 1 of batch 0 is initialized only before growth.
    constexpr std::array<Index, 2> first{0, 0}, second{0, 1};
    check(cudaMemcpy(selection.data, first.data(), sizeof(first), cudaMemcpyHostToDevice));
    check(
        cudaMemcpy(selection.data + rows * 2, first.data(), sizeof(first), cudaMemcpyHostToDevice));
    const SnapshotOptions options{0, 1, SnapshotBoundary::wrap, SnapshotBoundary::mask};
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    gather_snapshots<float>(input.dl_tensor(),
                            selected.dl_tensor(),
                            counts.dl_tensor(),
                            snapshots.dl_tensor(),
                            mask_view.dl_tensor(),
                            gather_flags.dl_tensor(),
                            options,
                            stream.value);
    covariance<float>(snapshots.dl_tensor(),
                      mask_view.dl_tensor(),
                      counts.dl_tensor(),
                      result.dl_tensor(),
                      usable_view.dl_tensor(),
                      covariance_flags.dl_tensor(),
                      stream.value);
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    active[1] = 1;
    for (const Index count : {1, 2, 0, 3}) {
      active[0] = count;
      if (count == 2)
        check(cudaMemcpyAsync(selection.data + 2,
                              second.data(),
                              sizeof(second),
                              cudaMemcpyHostToDevice,
                              stream.value));
      check(cudaGraphLaunch(executable, stream.value));
      check(cudaStreamSynchronize(stream.value));
      for (Index batch = 0; batch < batches; ++batch) {
        const bool invalid = active[batch] > rows;
        require(gather_status[batch] == (invalid ? CURF_SNAPSHOT_INVALID_COUNT : 0) &&
                    covariance_status[batch] == (invalid ? CURF_ROW_COUNT_STATUS_INVALID_COUNT : 0),
                "Gather and covariance report invalid counts per collection");
        for (Index row = 0; row < rows; ++row) {
          const bool enabled = !invalid && row < active[batch];
          // The first window is [-1, 0, 1] with one masked look. The second is [0, 1, 2].
          const Index expected_looks = enabled ? 2 + row : 0;
          require(usable[batch * rows + row] == expected_looks, "Replayed usable look count");
          for (Index i = 0; i < channels; ++i)
            for (Index j = 0; j < channels; ++j) {
              Sample expected{};
              for (Index bin = 0; bin < expected_looks; ++bin)
                expected += sample(batch, i, bin) * std::conj(sample(batch, j, bin));
              if (enabled) expected /= static_cast<float>(expected_looks);
              const Index entry = ((batch * rows + row) * channels + i) * channels + j;
              require(std::abs(statistics[2 * entry + 1] - expected) < 2e-6f,
                      "Replayed covariance matches the masked complex outer products");
            }
        }
      }
      for (Index entry = 0; entry <= entries; ++entry)
        require(statistics[2 * entry] == guard, "Replayed covariance preserves stride gaps");
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
  }

  void sparse() {
    using Complex = std::complex<double>;
    Buffer<Complex> in(48), out(64);
    Buffer<Index> rows(2), looks(4);
    Buffer<std::uint8_t> flags(12);
    Buffer<std::uint32_t> status(2);
    constexpr DLDevice device{kDLCUDAManaged, 0};
    const auto x = curf::make_tensor_descriptor(in.data,
                                                std::array<Index, 4>{2, 2, 2, 3},
                                                std::array<Index, 4>{24, 12, 1, 3},
                                                device,
                                                sizeof(Complex));
    const auto r = curf::make_tensor_descriptor(out.data,
                                                std::array<Index, 4>{2, 2, 2, 2},
                                                std::array<Index, 4>{32, 16, 1, 3},
                                                device,
                                                sizeof(Complex));
    auto mask = curf::make_tensor_descriptor(flags.data, std::array<Index, 3>{2, 2, 3}, device);
    auto bool_mask = mask.dl_tensor();
    bool_mask.dtype.code = kDLBool;
    const auto row_view = vector_view(rows, 2);
    const auto count_view =
        curf::make_tensor_descriptor(looks.data, std::array<Index, 2>{2, 2}, device);
    const auto status_view = vector_view(status, 2);
    Stream stream;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeGlobal));
    covariance<double>(x.dl_tensor(),
                       &bool_mask,
                       row_view.dl_tensor(),
                       r.dl_tensor(),
                       count_view.dl_tensor(),
                       status_view.dl_tensor(),
                       stream.value);
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    for (int pass = 0; pass < 3; ++pass) {
      std::fill_n(in.data, in.size, Complex{std::numeric_limits<double>::quiet_NaN(), 0});
      rows[0] = pass == 1 ? 0 : 1;
      rows[1] = pass ? -1 : 3;
      flags[1] = pass != 2;
      in[4] = {1, 2};
      in[5] = {2, -1};
      check(cudaGraphLaunch(executable, stream.value));
      check(cudaStreamSynchronize(stream.value));
      require(status[0] == 0 && status[1] == CURF_ROW_COUNT_STATUS_INVALID_COUNT,
              "Invalid row count reports separately");
      require(looks[0] == (pass ? 0 : 1) && looks[1] == 0 && looks[2] == 0 && looks[3] == 0,
              "Look counts follow active rows");
      require(out[4] == (pass ? Complex{} : Complex{0, 5}) && out[17] == Complex{} &&
                  out[33] == Complex{} && out[49] == Complex{},
              "Sparse graph and padding");
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));

    const auto empty_input =
        curf::make_tensor_descriptor(in.data, std::array<Index, 4>{2, 0, 2, 3}, device);
    const auto empty_output =
        curf::make_tensor_descriptor(out.data, std::array<Index, 4>{2, 0, 2, 2}, device);
    rows[0] = 0;
    rows[1] = 1;
    covariance<double>(empty_input.dl_tensor(),
                       nullptr,
                       row_view.dl_tensor(),
                       empty_output.dl_tensor(),
                       nullptr,
                       status_view.dl_tensor(),
                       stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(status[0] == 0 && status[1] == CURF_ROW_COUNT_STATUS_INVALID_COUNT,
            "Zero rows still validate counts");
  }

  void conditioning() {
    using Complex = std::complex<double>;
    const ArrayGeometry array{{{0, 2, 0}, {0, 0, 0}, {0, 3, 0}, {0, 1, 0}}, 2};
    const std::array<Index, 1> shifts{2}, identity{1};
    const std::array<Index, 4> ordered{1, 3, 0, 2};
    const std::array<Complex, 4> samples{{{1, 2}, {-1, 1}, {2, 0}, {3, 1}}};
    Buffer<Complex> in(16), out(16), reduced(9);
    const auto x = matrix(in, 4, 4, 4, 1);
    const auto r = matrix(out, 4, 4, 4, 1);
    const auto y = matrix(reduced, 3, 3, 3, 1);
    for (Index i = 0; i < 4; ++i)
      for (Index j = 0; j < 4; ++j) in[i * 4 + j] = samples[i] * std::conj(samples[j]);
    const auto sizes = spatial_smoothing_requirements<double>(x.dl_tensor(), array, shifts, true);
    require(sizes.nominal_multiplier == 4 && sizes.geometry.positions.size() == 3 &&
                sizes.geometry.positions[0].y == 0 && sizes.geometry.positions[2].y == 2,
            "Reduced geometry in covariance order");
    Stream stream;
    spatial_smoothing<double>(x.dl_tensor(), array, y.dl_tensor(), shifts, true, stream.value);
    check(cudaStreamSynchronize(stream.value));
    for (Index i = 0; i < 3; ++i)
      for (Index j = 0; j < 3; ++j) {
        Complex expected{};
        for (Index shift = 0; shift < 2; ++shift) {
          expected += samples[ordered[shift + i]] * std::conj(samples[ordered[shift + j]]);
          expected += std::conj(samples[ordered[shift + 2 - i]]) * samples[ordered[shift + 2 - j]];
        }
        require(reduced[i * 3 + j] == expected / 4., "Expanded-look smoothing reference");
      }
    spatial_smoothing<double>(x.dl_tensor(), array, r.dl_tensor(), identity, false, stream.value);
    check(cudaStreamSynchronize(stream.value));
    for (Index i = 0; i < 4; ++i)
      for (Index j = 0; j < 4; ++j)
        require(out[i * 4 + j] == in[ordered[i] * 4 + ordered[j]],
                "Full-aperture smoothing emits canonical order");
    spatial_smoothing<double>(x.dl_tensor(), array, r.dl_tensor(), identity, true, stream.value);
    check(cudaStreamSynchronize(stream.value));
    for (Index i = 0; i < 4; ++i)
      for (Index j = 0; j < 4; ++j)
        require(out[i * 4 + j] == .5 * (in[ordered[i] * 4 + ordered[j]] +
                                        std::conj(in[ordered[3 - i] * 4 + ordered[3 - j]])),
                "Full-aperture ULA smoothing with FBA emits canonical order");

    const ArrayGeometry sparse_array{{{0, 0, 0}, {0, -5, 0}, {0, 5, 0}, {0, 0, 0}}, 1};
    auto symmetric = sparse_array;
    symmetric.positions[0] = {0, -2, 0};
    symmetric.positions[3] = {0, 2, 0};
    forward_backward_average<double>(x.dl_tensor(), symmetric, r.dl_tensor(), stream.value);
    check(cudaStreamSynchronize(stream.value));
    const std::array<Index, 4> flip{3, 2, 1, 0};
    for (Index i = 0; i < 4; ++i)
      for (Index j = 0; j < 4; ++j)
        require(out[i * 4 + j] == .5 * (in[i * 4 + j] + std::conj(in[flip[i] * 4 + flip[j]])),
                "Sparse centrosymmetric FBA");
    require(curf_forward_backward_average(&x.dl_tensor(),
                                          array_view(sparse_array),
                                          nullptr,
                                          &r.dl_tensor(),
                                          nullptr,
                                          stream.value,
                                          nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Reject ambiguous mirror pairing");
    diagonal_load_absolute<double>(x.dl_tensor(), r.dl_tensor(), .25, stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(out[0] == in[0] + .25 && out[1] == in[1], "Absolute diagonal loading");
    diagonal_load_relative<double>(x.dl_tensor(), r.dl_tensor(), .2, stream.value);
    check(cudaStreamSynchronize(stream.value));
    double trace = 0;
    for (Index i = 0; i < 4; ++i) trace += in[i * 5].real();
    require(std::abs(out[5] - in[5] - .2 * trace / 4.) < 1e-13 && out[1] == in[1],
            "Trace-relative diagonal loading");
  }
  void rectangular() {
    using Complex = std::complex<float>;
    const std::array<Index, 6> order{5, 2, 0, 3, 4, 1};
    const auto canonical = uniform_rectangular(3, 2, .25, .5, 1.);
    ArrayGeometry array{{}, 1.};
    for (const auto channel : order) array.positions.push_back(canonical.positions[channel]);
    Buffer<Complex> in(36), out(4);
    const auto input = matrix(in, 6, 6, 6, 1);
    const auto output = matrix(out, 2, 2, 2, 1);
    for (Index i = 0; i < 6; ++i)
      for (Index j = 0; j < 6; ++j) {
        const Complex x{static_cast<float>(order[i]), 1};
        const Complex y{static_cast<float>(order[j]), 1};
        in[i * 6 + j] = x * std::conj(y);
      }
    const std::array<Index, 2> shifts{2, 2};
    const auto size = spatial_smoothing_requirements<float>(input.dl_tensor(), array, shifts);
    require(size.nominal_multiplier == 4 && size.geometry.positions.size() == 2 &&
                size.geometry.positions[1].y == .25,
            "Shuffled URA reduced geometry");
    Stream stream;
    spatial_smoothing<float>(input.dl_tensor(),
                             array,
                             output.dl_tensor(),
                             shifts,
                             false,
                             stream.value);
    check(cudaStreamSynchronize(stream.value));
    Complex expected{};
    for (const float base : {0.f, 1.f, 3.f, 4.f})
      expected += Complex{base, 1} * std::conj(Complex{base + 1, 1});
    require(out[1] == expected / 4.f, "Shuffled URA reference");
    Buffer<Complex> full(36);
    const auto full_output = matrix(full, 6, 6, 6, 1);
    const std::array<Index, 2> all{1, 1};
    for (const bool backward : {false, true}) {
      const auto full_size =
          spatial_smoothing_requirements<float>(input.dl_tensor(), array, all, backward);
      require(full_size.geometry.positions.back().y == canonical.positions.back().y &&
                  full_size.geometry.positions.front().z == 0,
              "Full-aperture URA geometry");
      spatial_smoothing<float>(input.dl_tensor(),
                               array,
                               full_output.dl_tensor(),
                               all,
                               backward,
                               stream.value);
      check(cudaStreamSynchronize(stream.value));
      for (Index i = 0; i < 6; ++i)
        for (Index j = 0; j < 6; ++j) {
          const Complex x{static_cast<float>(i), 1}, y{static_cast<float>(j), 1};
          const Complex a{static_cast<float>(5 - i), 1}, b{static_cast<float>(5 - j), 1};
          const auto forward = x * std::conj(y);
          const auto expected_full = backward ? .5f * (forward + std::conj(a) * b) : forward;
          require(full[i * 6 + j] == expected_full, "Full-aperture URA order");
        }
    }
  }

  void staged_mirror() {
    using Complex = std::complex<float>;
    constexpr Index channels = 257;
    auto array = uniform_linear(channels, .25, {0, 1, 0}, 1.);
    std::swap(array.positions[0], array.positions[1]);
    Buffer<Complex> in(channels * channels), out(channels * channels);
    const auto x = matrix(in, channels, channels, channels, 1);
    const auto y = matrix(out, channels, channels, channels, 1);
    in[0] = {2, 0};
    in[(channels - 2) * (channels + 1)] = {6, 0};
    Stream stream;
    forward_backward_average<float>(x.dl_tensor(), array, y.dl_tensor(), stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(out[0] == Complex{4, 0}, "Large mirror map stages correctly");
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeGlobal));
    const auto status = curf_forward_backward_average(&x.dl_tensor(),
                                                      array_view(array),
                                                      nullptr,
                                                      &y.dl_tensor(),
                                                      nullptr,
                                                      stream.value,
                                                      nullptr);
    cudaGraph_t graph = nullptr;
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphDestroy(graph));
    require(status == CURF_ERROR_NOT_SUPPORTED, "Large mirror map rejects capture cleanly");
    diagonal_load_relative<float>(x.dl_tensor(), y.dl_tensor(), .5f, stream.value);
    check(cudaStreamSynchronize(stream.value));
    const float delta = 4.f / channels;
    for (Index c = 0; c < channels; ++c)
      require(
          std::abs(out[c * (channels + 1)].real() - in[c * (channels + 1)].real() - delta) < 1e-6f,
          "Every diagonal tile uses the same full-matrix trace");
  }

  void counted_conditioning() {
    using Complex = std::complex<float>;
    const ArrayGeometry array = uniform_linear(3, 1., {0, 1, 0}, 1.);
    const std::array<Index, 1> counts{1};
    const Complex poison{std::numeric_limits<float>::quiet_NaN(), 0};
    Buffer<Complex> source(128), target(128);
    Buffer<Index> row_values(2);
    Buffer<std::uint32_t> status_values(2);
    const auto rows = vector_view(row_values, 2);
    const auto status = vector_view(status_values, 2);
    constexpr DLDevice device{kDLCUDAManaged, 0};
    const std::array<Index, 4> shape{2, 2, 3, 3}, empty_shape{2, 0, 3, 3};
    const std::array<Index, 4> strides{64, 24, 1, 5};
    const auto in =
        curf::make_tensor_descriptor(source.data, shape, strides, device, sizeof(Complex));
    const auto out =
        curf::make_tensor_descriptor(target.data, shape, strides, device, sizeof(Complex));
    const auto empty_in = curf::make_tensor_descriptor(source.data, empty_shape, device);
    const auto empty_out = curf::make_tensor_descriptor(target.data, empty_shape, device);
    Stream stream;
    for (int operation = 0; operation < 4; ++operation) {
      const auto submit = [&](const DLTensor& x, const DLTensor& y) {
        switch (operation) {
          case 0:
            spatial_smoothing<float>(x,
                                     array,
                                     rows.dl_tensor(),
                                     y,
                                     status.dl_tensor(),
                                     counts,
                                     false,
                                     stream.value);
            break;
          case 1:
            forward_backward_average<float>(x,
                                            array,
                                            rows.dl_tensor(),
                                            y,
                                            status.dl_tensor(),
                                            stream.value);
            break;
          case 2:
            diagonal_load_absolute<float>(x,
                                          rows.dl_tensor(),
                                          y,
                                          status.dl_tensor(),
                                          .25f,
                                          stream.value);
            break;
          case 3:
            diagonal_load_relative<float>(x,
                                          rows.dl_tensor(),
                                          y,
                                          status.dl_tensor(),
                                          .5f,
                                          stream.value);
            break;
        }
      };
      for (const Index invalid : {-1, 3}) {
        std::fill_n(source.data, source.size, poison);
        std::fill_n(target.data, target.size, poison);
        row_values[0] = 1;
        row_values[1] = invalid;
        for (Index r = 0; r < 3; ++r)
          for (Index c = 0; c < 3; ++c)
            source[1 + r + 5 * c] = r == c ? Complex{static_cast<float>(r + 1), 0} : Complex{};
        submit(in.dl_tensor(), out.dl_tensor());
        check(cudaStreamSynchronize(stream.value));
        require(status_values[0] == 0 && status_values[1] == CURF_ROW_COUNT_STATUS_INVALID_COUNT,
                "Conditioning counts reject each invalid collection");
        for (Index b = 0; b < 2; ++b)
          for (Index n = 0; n < 2; ++n)
            for (Index r = 0; r < 3; ++r)
              for (Index c = 0; c < 3; ++c) {
                float expected = 0;
                if (b == 0 && n == 0 && r == c) {
                  expected = operation == 1 ? 2.f : static_cast<float>(r + 1);
                  if (operation == 2) expected += .25f;
                  if (operation == 3) expected += 1.f;
                }
                require(target[1 + b * 64 + n * 24 + r + c * 5] == Complex{expected, 0},
                        "Strided conditioning pads poisoned rows and computes active rows");
              }
      }
      row_values[0] = 0;
      row_values[1] = 1;
      submit(empty_in.dl_tensor(), empty_out.dl_tensor());
      check(cudaStreamSynchronize(stream.value));
      require(status_values[0] == 0 && status_values[1] == CURF_ROW_COUNT_STATUS_INVALID_COUNT,
              "Conditioning reports status at zero capacity");
    }
  }

  void singleton_and_errors() {
    using Complex = std::complex<float>;
    Buffer<Complex> source(32), target(32);
    const auto x = matrix(source, 1, 1, 9, 7, 1);
    const auto y = matrix(target, 1, 1, 4, 6, 2);
    Stream stream;
    diagonal_load_relative<float>(x.dl_tensor(), y.dl_tensor(), .1f, stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(target[2] == Complex{}, "Zero-power relative loading has no floor");
    for (const double load : {-1.,
                              std::numeric_limits<double>::quiet_NaN(),
                              std::numeric_limits<double>::infinity(),
                              1e100}) {
      require(curf_diagonal_load_absolute(&x.dl_tensor(),
                                          nullptr,
                                          &y.dl_tensor(),
                                          nullptr,
                                          load,
                                          stream.value,
                                          nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                  curf_diagonal_load_relative(&x.dl_tensor(),
                                              nullptr,
                                              &y.dl_tensor(),
                                              nullptr,
                                              load,
                                              stream.value,
                                              nullptr) == CURF_ERROR_INVALID_ARGUMENT,
              "Invalid loading scalars");
    }
    require(curf_covariance(&x.dl_tensor(),
                            nullptr,
                            nullptr,
                            &x.dl_tensor(),
                            nullptr,
                            nullptr,
                            stream.value,
                            nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                curf_diagonal_load_relative(&x.dl_tensor(),
                                            nullptr,
                                            &x.dl_tensor(),
                                            nullptr,
                                            .1,
                                            stream.value,
                                            nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Reject exact input/output alias");
    const auto one = matrix(source, 3, 1, 4, 11, 1);
    const auto output = matrix(target, 3, 3, 1, 5, 2);
    source[1] = {1, 2};
    source[5] = {2, -1};
    source[9] = {-1, 2};
    covariance<float>(one.dl_tensor(), output.dl_tensor(), stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(target[7] == Complex{0, 5}, "Strided K=1 covariance");
    covariance<float>(x.dl_tensor(), y.dl_tensor(), stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(target[2] == Complex{5, 0}, "Strided C=1 K=1 covariance");
  }

}  // namespace

int main(int argc, char** argv) {
  try {
    const bool benchmark = argc == 2 && std::string_view(argv[1]) == "--benchmark";
    if (benchmark) {
      for (const Index c : {16, 32, 64, 128})
        for (const Index k : {32, 64, 256})
          for (const Index b : {1, 8}) {
            dense<float>(c, k, b, true);
            dense<double>(c, k, b, true);
          }
    } else {
      dense<float>(33, 65, 2);
      dense<float>(64, 64, 8, false, true);
      dense<double>(65, 65, 8);
      sparse();
      gathered_covariance();
      conditioning();
      rectangular();
      staged_mirror();
      counted_conditioning();
      singleton_and_errors();
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
