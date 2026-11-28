// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <unistd.h>

#include <algorithm>
#include <array>
#include <complex>
#include <cstdio>
#include <numbers>
#include <string_view>

#include "curf/signal/conditioning.hpp"
#include "curf/signal/ddm.hpp"
#include "curf/signal/snapshot.hpp"
#include "curf/signal/spectral.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using namespace curf::signal;
  using namespace curf_test;

  template <typename T, std::size_t Rank>
  auto tensor(Buffer<T>& buffer, const std::array<std::int64_t, Rank>& shape) {
    return curf::make_tensor_descriptor(buffer.data, shape, DLDevice{kDLCUDAManaged, 0});
  }

  template <typename T>
  void ddm_processing(cudaStream_t stream, std::int64_t d, std::int64_t guards) {
    using Sample = std::complex<T>;
    using Index = std::int64_t;
    const Index width = d / 2 - guards;
    const std::array offsets{0.5, 0.0};
    const DdmBandSpec bands(offsets, guards);
    const std::array<curf::coordinates::Position, 2> tx{{{0, 0, 0}, {0, 2, 0}}};
    const std::array<curf::coordinates::Position, 1> rx{};
    const VirtualGeometry geometry(tx, rx, AssemblyPolicy::keep_all);
    Buffer<Sample> source(d + 1), split(2 * width), codes(2 * d), correlation(2 * d), initial(2),
        samples(4);
    Buffer<T> powers(width);
    Buffer<Index> selection(4), folds(2), count(1);
    Buffer<std::uint8_t> mask(2);
    Buffer<std::uint32_t> status(1);
    for (Index i = 0; i < d; ++i) source[i + 1] = {T(i + 1), T(-i)};
    initial[0] = {0, 1};
    initial[1] = {1, 0};
    for (Index i = 0; i < 2 * d; ++i) codes[i] = {T(i % 3) / 2, T(i % 5) / 3};
    selection[0] = width / 2;
    selection[1] = 0;
    selection[2] = INT64_MIN;
    folds[0] = 1;
    folds[1] = INT64_MIN;
    count[0] = 1;
    samples[2] = {99, 99};
    const auto input = curf::make_tensor_descriptor(source.data,
                                                    std::array<Index, 3>{1, d, 1},
                                                    std::array<Index, 3>{1, 1, 1},
                                                    DLDevice{kDLCUDAManaged, 0},
                                                    sizeof(Sample));
    const auto separated = tensor(split, std::array<Index, 4>{2, 1, width, 1});
    const auto folded = tensor(powers, std::array<Index, 2>{width, 1});
    const auto phases = vector_view(initial, 2);
    const auto code = tensor(codes, std::array<Index, 2>{2, d});
    const auto correlated = tensor(correlation, std::array<Index, 4>{1, d, 1, 2});
    const auto centers = tensor(selection, std::array<Index, 2>{2, 2});
    const auto ambiguity = vector_view(folds, 2);
    const auto active = vector_view(count, 1);
    const auto output = tensor(samples, std::array<Index, 3>{2, 2, 1});
    const auto validity = tensor(mask, std::array<Index, 2>{2, 1});
    const auto flags = vector_view(status, 1);
    const auto req = demultiplex_ddm_bands_requirements<T>(input.dl_tensor(), bands, 1, 0);
    require(req.band_extent == width && req.centered_axis_start == d / 2 - width / 2,
            "DDM usable band metadata");
    require(fold_ddm_power_requirements<T>(input.dl_tensor(), bands, 0, 1).nominal_looks == 2,
            "DDM nominal look count");
    demultiplex_ddm_bands<T>(input.dl_tensor(),
                             phases.dl_tensor(),
                             separated.dl_tensor(),
                             bands,
                             1,
                             0,
                             stream);
    fold_ddm_power<T>(input.dl_tensor(), folded.dl_tensor(), bands, 0, 1, stream);
    correlate_ddm_codes<T>(input.dl_tensor(),
                           code.dl_tensor(),
                           correlated.dl_tensor(),
                           1,
                           3,
                           stream);
    const auto gather = [&] {
      gather_ddm_snapshots<T>(input.dl_tensor(),
                              centers.dl_tensor(),
                              ambiguity.dl_tensor(),
                              bands,
                              geometry,
                              output.dl_tensor(),
                              validity.dl_tensor(),
                              flags.dl_tensor(),
                              {},
                              phases.dl_tensor(),
                              active.dl_tensor(),
                              stream);
      check(cudaStreamSynchronize(stream));
    };
    gather();
    const auto source_bin = [&](Index tx_index, Index bin) {
      return ((1 - tx_index) * (d / 2) + bin - width / 2 + d / 2) % d;
    };
    for (Index bin = 0; bin < width; ++bin) {
      T expected_power = 0;
      for (Index m = 0; m < 2; ++m) {
        const auto value = source[source_bin(m, bin) + 1];
        require(split[m * width + bin] == value * std::conj(initial[m]), "DDM band indexing");
        expected_power += std::norm(value);
      }
      require(powers[bin] == expected_power, "DDM folded power");
    }
    require(status[0] == 0 && mask[0] && samples[2] == Sample(99, 99), "DDM active rows");
    for (Index m = 0; m < 2; ++m)
      require(samples[m] == source[source_bin(1 - m, width / 2) + 1] * std::conj(initial[m]),
              "DDM fold rotates band, not initial code");
    const VirtualChannelAssembly prepared(geometry, stream);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    demultiplex_ddm_bands<T>(input.dl_tensor(),
                             phases.dl_tensor(),
                             separated.dl_tensor(),
                             bands,
                             1,
                             0,
                             stream);
    gather_ddm_snapshots<T>(input.dl_tensor(),
                            centers.dl_tensor(),
                            ambiguity.dl_tensor(),
                            bands,
                            prepared,
                            output.dl_tensor(),
                            validity.dl_tensor(),
                            flags.dl_tensor(),
                            {},
                            phases.dl_tensor(),
                            active.dl_tensor(),
                            stream);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    folds[0] = 0;
    initial[0] = {1, 0};
    check(cudaGraphLaunch(exec, stream));
    check(cudaStreamSynchronize(stream));
    require(status[0] == 0 && mask[0] && samples[0] == source[source_bin(0, width / 2) + 1] &&
                split[0] == source[source_bin(0, 0) + 1],
            "DDM captured paths use current fold and initial code");
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    count[0] = 3;
    gather();
    require(status[0] == CURF_SNAPSHOT_INVALID_COUNT, "DDM guards invalid device count");
    count[0] = 1;
    folds[0] = 2;
    gather();
    require(status[0] == CURF_SNAPSHOT_INVALID_FOLD, "DDM guards out-of-range fold");
    folds[0] = 0;
    selection[0] = -1;
    gather();
    require(status[0] == CURF_SNAPSHOT_INVALID_INDEX, "DDM guards invalid center");
    for (Index m = 0; m < 2; ++m)
      for (Index j = 0; j < d; ++j) {
        std::complex<double> expected{};
        for (Index b = 0; b < d; ++b)
          for (Index k = 0; k < d; ++k)
            expected += std::complex<double>(source[b + 1]) *
                        std::conj(std::complex<double>(codes[m * d + k])) *
                        std::polar(1.0, -2 * std::numbers::pi * (j - b) * k / d);
        expected /= d;
        require(std::abs(std::complex<double>(correlation[j * 2 + m]) - expected) < 2e-4,
                "DDM direct-DFT correlation sign and scale");
      }
  }

  void ddm_odd_and_staged_bands(cudaStream_t stream) {
    using Sample = std::complex<float>;
    using Index = std::int64_t;
    for (const Index tx : {Index{3}, Index{513}}) {
      const Index doppler = tx * 3;
      Buffer<Sample> input(doppler), output(doppler);
      for (Index bin = 0; bin < doppler; ++bin) input[bin] = {static_cast<float>(bin), 0};
      const auto in = tensor(input, std::array<Index, 1>{doppler});
      const auto out = tensor(output, std::array<Index, 2>{tx, 3});
      const DdmBandSpec bands = DdmBandSpec::uniform(tx);
      demultiplex_ddm_bands<float>(in.dl_tensor(), out.dl_tensor(), bands, 0, 0, stream);
      check(cudaStreamSynchronize(stream));
      for (Index m = 0; m < tx; ++m)
        for (Index k = -1; k <= 1; ++k) {
          const Index source = (doppler + doppler / 2 + 3 * m + k) % doppler;
          require(output[3 * m + k + 1] == input[source],
                  "Odd Doppler centered mapping with inline and staged bands");
        }
      if (tx > 512) {
        cudaGraph_t graph = nullptr;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        curf_error error = CURF_ERROR_INIT;
        require(curf_demultiplex_ddm_bands(&in.dl_tensor(),
                                           nullptr,
                                           &out.dl_tensor(),
                                           bands.c_bands(),
                                           0,
                                           0,
                                           stream,
                                           &error) == CURF_ERROR_NOT_SUPPORTED,
                "Staged DDM band upload refuses graph capture");
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphDestroy(graph));
      }
    }
  }

  void ddm_correlation_tail(cudaStream_t stream) {
    using Sample = std::complex<float>;
    using Index = std::int64_t;
    constexpr Index doppler = 1024, rows = 2049;
    Buffer<Sample> input(rows * doppler), output(rows * doppler), codes(doppler);
    std::fill_n(input.data, rows * doppler, Sample{});
    std::fill_n(codes.data, doppler, Sample{1, 0});
    for (const Index row : {Index{0}, rows - 2, rows - 1}) input[row * doppler + 13] = {4, -2};
    const auto source = tensor(input, std::array<Index, 2>{rows, doppler});
    const auto destination = tensor(output, std::array<Index, 3>{rows, doppler, 1});
    const auto phase = tensor(codes, std::array<Index, 2>{1, doppler});
    for (const float coefficient : {1.f, 2.f}) {
      std::fill_n(codes.data, doppler, Sample(coefficient, 0));
      correlate_ddm_codes<float>(source.dl_tensor(),
                                 phase.dl_tensor(),
                                 destination.dl_tensor(),
                                 1,
                                 2,
                                 stream);
      check(cudaStreamSynchronize(stream));
      for (const Index row : {Index{0}, rows - 2, rows - 1})
        require(std::abs(output[row * doppler + 13] - coefficient * Sample{4, -2}) < 1e-5f &&
                    std::abs(output[row * doppler + 12]) < 1e-5f,
                "DDM full tile and one-row tail preserve indices and current coefficients");
    }
  }

  void ddm_code_generation(cudaStream_t stream) {
    using Sample = std::complex<double>;
    using Index = std::int64_t;
    const std::array<Index, 2> roots{1, 3};
    for (const Index length : {5, 8}) {
      std::vector<Sample> host(2 * length);
      Buffer<Sample> device(2 * length);
      const std::array<Index, 2> shape{2, length};
      const auto cpu = curf::make_tensor_descriptor(host.data(), shape, DLDevice{kDLCPU, 0});
      const auto gpu = tensor(device, shape);
      generate_zadoff_chu_codes<double>(roots, cpu.dl_tensor(), host_execution{});
      generate_zadoff_chu_codes<double>(roots, gpu.dl_tensor(), stream);
      check(cudaStreamSynchronize(stream));
      for (Index tx = 0; tx < 2; ++tx)
        for (Index k = 0; k < length; ++k) {
          const auto phase = -std::numbers::pi * roots[tx] * k * (k + length % 2) / length;
          const auto expected = std::polar(1.0, phase);
          require(std::abs(host[tx * length + k] - expected) < 2e-14 &&
                      device[tx * length + k] == host[tx * length + k],
                  "DDM odd/even code generation");
        }
    }
  }

  void scheduled_layout(cudaStream_t stream) {
    const std::array<std::int64_t, 3> firing{2, 0, 1};
    const TxSchedule schedule(firing);
    Buffer<float> input(6), grouped(8), roundtrip(6);
    for (std::size_t i = 0; i < input.size; ++i) input[i] = static_cast<float>(i + 1);
    const auto in = vector_view(input, 6);
    const auto out = curf::make_tensor_descriptor(grouped.data,
                                                  std::array<std::int64_t, 2>{2, 3},
                                                  std::array<std::int64_t, 2>{1, 2},
                                                  DLDevice{kDLCUDAManaged, 0},
                                                  sizeof(float));
    const auto back = vector_view(roundtrip, 6);
    const auto req = deinterleave_tdm_requirements<float>(in.dl_tensor(), schedule, 0, -1);
    require(req.shape == std::vector<std::int64_t>{2, 3}, "scheduled output shape");
    deinterleave_tdm<float>(in.dl_tensor(), out.dl_tensor(), schedule, 0, -1, stream);
    interleave_tdm<float>(out.dl_tensor(), back.dl_tensor(), schedule, 1, 0, stream);
    check(cudaStreamSynchronize(stream));
    const std::array expected{2.f, 5.f, 3.f, 6.f, 1.f, 4.f};
    for (std::size_t i = 0; i < expected.size(); ++i) {
      require(grouped[i + 1] == expected[i], "hand-indexed scheduled layout");
      require(roundtrip[i] == input[i], "inverse scheduled layout");
    }
  }

  void scheduled_capture(cudaStream_t stream) {
    using Sample = std::complex<float>;
    using Index = std::int64_t;
    using curf::coordinates::Position;
    constexpr Index tx_count = 512, doppler = 4, range = 2, cells = tx_count * doppler * range;
    std::vector<Position> tx(tx_count);
    const std::array<Position, 1> rx{};
    std::vector<Index> firing(tx_count);
    for (Index t = 0; t < tx_count; ++t) {
      tx[t].x = static_cast<double>(t);
      firing[t] = tx_count - 1 - t;
    }
    const VirtualChannelAssembly assembly({tx, rx}, stream);
    Buffer<Sample> source(cells), grouped(cells), restored(cells), ranges(cells), spectrum(cells),
        corrected(cells), cube(cells), samples(tx_count);
    Buffer<Index> selection(2);
    Buffer<std::uint8_t> mask(1);
    Buffer<std::uint32_t> status(1);
    selection[0] = 3;
    const std::array<Index, 4> grouped_shape{tx_count, 1, doppler, range};
    const std::array<Index, 3> time_shape{1, tx_count * doppler, range};
    const auto in = tensor(source, time_shape);
    const auto split = tensor(grouped, grouped_shape);
    const auto roundtrip = tensor(restored, time_shape);
    const auto range_bins = tensor(ranges, grouped_shape);
    const auto doppler_bins = tensor(spectrum, grouped_shape);
    const auto rotated = tensor(corrected, grouped_shape);
    const auto ordered = tensor(cube, std::array<Index, 3>{tx_count, doppler, range});
    const auto indices = tensor(selection, std::array<Index, 2>{1, 2});
    const auto output = tensor(samples, std::array<Index, 3>{1, tx_count, 1});
    const auto validity = tensor(mask, std::array<Index, 2>{1, 1});
    const auto flags = vector_view(status, 1);
    const auto chain = [&](const TxSchedule& schedule) {
      deinterleave_tdm<float>(in.dl_tensor(), split.dl_tensor(), schedule, 1, 0, stream);
      interleave_tdm<float>(split.dl_tensor(), roundtrip.dl_tensor(), schedule, 0, 2, stream);
      range_fft<float>(split.dl_tensor(), range_bins.dl_tensor(), stream);
      doppler_fft<float>(range_bins.dl_tensor(), doppler_bins.dl_tensor(), stream);
      compensate_tdm<float>(doppler_bins.dl_tensor(),
                            rotated.dl_tensor(),
                            schedule,
                            assume_principal_interval,
                            0,
                            2,
                            SpectrumOrdering::centered,
                            stream);
      assemble_virtual<float>(rotated.dl_tensor(), assembly, ordered.dl_tensor(), 0, 1, stream);
      gather_snapshots<float>(ordered.dl_tensor(),
                              indices.dl_tensor(),
                              output.dl_tensor(),
                              validity.dl_tensor(),
                              flags.dl_tensor(),
                              {},
                              stream);
    };
    // Warm the FFT signature before capture. The schedule dies before graph instantiation.
    cudaGraph_t graph{};
    {
      const TxSchedule schedule(firing);
      chain(schedule);
      check(cudaStreamSynchronize(stream));
      check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      chain(schedule);
      check(cudaStreamEndCapture(stream, &graph));
    }
    std::fill(firing.begin(), firing.end(), -1);
    cudaGraphExec_t executable{};
    check(cudaGraphInstantiate(&executable, graph, 0));
    for (const float frame : {1.f, 2.f}) {
      for (Index d = 0; d < doppler; ++d)
        for (Index slot = 0; slot < tx_count; ++slot) {
          const float amplitude = frame + static_cast<float>(tx_count - 1 - slot) / tx_count;
          const double turns = (d + static_cast<double>(slot) / tx_count) / doppler;
          const auto tone = std::polar(amplitude, static_cast<float>(2 * std::numbers::pi * turns));
          for (Index k = 0; k < range; ++k) source[(d * tx_count + slot) * range + k] = tone;
        }
      check(cudaGraphLaunch(executable, stream));
      check(cudaStreamSynchronize(stream));
      require(status[0] == 0 && mask[0] == 1, "scheduled graph gather status");
      for (Index t = 0; t < tx_count; ++t) {
        const Index slot = tx_count - 1 - t;
        require(grouped[t * doppler * range] == source[slot * range],
                "scheduled graph captured the reversed slot table by value");
        const float expected = frame + static_cast<float>(t) / tx_count;
        require(std::abs(samples[t] / static_cast<float>(doppler * range) - expected) < 2e-5f,
                "dense graph observes current frame and recovers expected channel phase");
      }
      for (Index i = 0; i < cells; ++i)
        require(restored[i] == source[i], "scheduled graph inverse layout");
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
  }

  void geometry_and_dense(cudaStream_t stream) {
    using curf::coordinates::Position;
    const std::array<Position, 2> positions{{{0, 0, 0}, {1, 0, 0}}};
    const auto geometry =
        curf::coordinates::virtual_array(positions, positions, 0.2, AssemblyPolicy::average);
    require(geometry.positions.size() == 3 && geometry.positions[1].x == 1,
            "coincident geometry order");
    Buffer<std::complex<double>> input(12), output(9), corrected(12);
    const auto in = tensor(input, std::array<std::int64_t, 3>{2, 2, 3});
    const auto out = tensor(output, std::array<std::int64_t, 2>{3, 3});
    const auto dense = tensor(corrected, std::array<std::int64_t, 3>{2, 2, 3});
    for (std::size_t i = 0; i < input.size; ++i) input[i] = {static_cast<double>(i), 1};
    const auto schedule = TxSchedule::round_robin(2);
    assemble_virtual<double>(in.dl_tensor(),
                             {positions, positions, AssemblyPolicy::average},
                             out.dl_tensor(),
                             0,
                             1,
                             stream);
    compensate_tdm<double>(in.dl_tensor(),
                           dense.dl_tensor(),
                           schedule,
                           assume_principal_interval,
                           0,
                           2,
                           SpectrumOrdering::uncentered,
                           stream);
    check(cudaStreamSynchronize(stream));
    require(output[3] == (input[3] + input[6]) / 2.0, "coherent average samples");
    constexpr double phase = -std::numbers::pi / 3;
    require(std::abs(corrected[7] - input[7] * std::polar(1.0, phase)) < 1e-12,
            "dense signed Doppler phase");
  }

  void sparse_tdm(cudaStream_t stream, SpectrumOrdering ordering) {
    using curf::coordinates::Position;
    const std::array<Position, 2> tx{{{0, 0, 0}, {1, 0, 0}}};
    const std::array<Position, 1> rx{{{0, 0, 0}}};
    const std::array<std::int64_t, 2> order{1, 0};
    const TdmVirtualChannelAssembly assembly({tx, rx, TxSchedule(order), AssemblyPolicy::keep_all},
                                             stream);
    Buffer<std::complex<double>> input(8), output(12);
    Buffer<std::int64_t> indices(4), folds(2), count(1);
    Buffer<std::uint8_t> masks(6);
    Buffer<std::uint32_t> flags(1);
    const bool centered = ordering == SpectrumOrdering::centered;
    for (int look = 0; look < 3; ++look) {
      const auto bin = (look + (centered ? 2 : 0)) % 4;
      const auto phase = std::numbers::pi * (1.0 + look / 4.0);
      input[bin] = std::polar(2.0, phase);
      input[bin + 4] = {3, 0};
    }
    indices[0] = centered ? 3 : 1;
    indices[1] = 0;
    indices[2] = -1;
    folds[0] = 1;
    folds[1] = -1;
    count[0] = 1;
    const auto in = tensor(input, std::array<std::int64_t, 4>{2, 1, 4, 1});
    const auto selection = tensor(indices, std::array<std::int64_t, 2>{2, 2});
    const auto fold_values = vector_view(folds, 2);
    const auto counted = vector_view(count, 1);
    const auto out = tensor(output, std::array<std::int64_t, 3>{2, 2, 3});
    const auto mask = tensor(masks, std::array<std::int64_t, 2>{2, 3});
    const auto status = vector_view(flags, 1);
    const SnapshotOptions options{1, 0};
    const auto shape = gather_tdm_snapshots_requirements<double>(in.dl_tensor(),
                                                                 selection.dl_tensor(),
                                                                 fold_values.dl_tensor(),
                                                                 counted.dl_tensor(),
                                                                 assembly,
                                                                 ordering,
                                                                 options);
    require(shape.samples.shape == std::vector<std::int64_t>{2, 2, 3} &&
                shape.validation_status.shape.empty(),
            "sparse TDM requirements");
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    gather_tdm_snapshots<double>(in.dl_tensor(),
                                 selection.dl_tensor(),
                                 fold_values.dl_tensor(),
                                 counted.dl_tensor(),
                                 assembly,
                                 out.dl_tensor(),
                                 mask.dl_tensor(),
                                 status.dl_tensor(),
                                 ordering,
                                 options,
                                 stream);
    cudaGraph_t graph{};
    check(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t executable{};
    check(cudaGraphInstantiate(&executable, graph, 0));
    for (const int active : {1, 2, 0}) {
      count[0] = active;
      const double magnitude = active == 2 ? 4 : 2;
      if (active == 2) {
        folds[0] = 0;
        for (int look = 0; look < 3; ++look) {
          const auto bin = (look + (centered ? 2 : 0)) % 4;
          input[bin] = std::polar(magnitude, std::numbers::pi * look / 4);
        }
      }
      check(cudaGraphLaunch(executable, stream));
      check(cudaStreamSynchronize(stream));
      const auto expected = active == 2 ? CURF_SNAPSHOT_INVALID_INDEX : 0;
      require(flags[0] == expected, "replay status refresh and count guard");
      if (active == 0) continue;
      for (int look = 0; look < 3; ++look) {
        require(masks[look] == 1, "TDM wrap validity");
        require(std::abs(output[look] - std::complex<double>(magnitude, 0)) < 1e-12,
                "TDM fold continuity through signed seam");
        require(output[look + 3] == std::complex<double>(3, 0), "second TX phase");
      }
    }
    count[0] = 1;
    folds[0] = 2;
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    require(flags[0] == CURF_SNAPSHOT_INVALID_FOLD, "invalid active TDM fold");
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
  }

  void strided_tdm_batches(cudaStream_t stream) {
    using Sample = std::complex<double>;
    using curf::coordinates::Position;
    using Index = std::int64_t;
    const std::array<Position, 2> tx{{{0, 0, 0}, {1, 0, 0}}};
    const std::array<Position, 1> rx{};
    const TxSchedule schedule(std::array<Index, 2>{1, 0});
    const TdmVirtualChannelAssembly assembly({tx, rx, schedule, AssemblyPolicy::keep_all}, stream);
    Buffer<Sample> input(128), samples(40);
    Buffer<Index> indices(40), folds(24), counts(12);
    Buffer<std::uint8_t> masks(24);
    Buffer<std::uint32_t> status(12);
    const auto view = []<typename T, std::size_t Rank>(Buffer<T>& buffer,
                                                       std::array<Index, Rank> shape,
                                                       std::array<Index, Rank> strides) {
      return curf::make_tensor_descriptor(buffer.data,
                                          shape,
                                          strides,
                                          DLDevice{kDLCUDAManaged, 0},
                                          sizeof(T));
    };
    const auto in = view(input,
                         std::array<Index, 7>{2, 1, 2, 2, 1, 4, 2},
                         std::array<Index, 7>{32, 1, 64, 16, 1, 4, 2});
    const auto selection =
        view(indices, std::array<Index, 5>{2, 1, 2, 2, 2}, std::array<Index, 5>{20, 1, 10, 4, 2});
    const auto fold =
        view(folds, std::array<Index, 4>{2, 1, 2, 2}, std::array<Index, 4>{6, 1, 12, 2});
    const auto count = view(counts, std::array<Index, 3>{2, 1, 2}, std::array<Index, 3>{3, 1, 6});
    const auto out = view(samples,
                          std::array<Index, 6>{2, 1, 2, 2, 2, 1},
                          std::array<Index, 6>{10, 1, 20, 4, 2, 1});
    const auto mask =
        view(masks, std::array<Index, 5>{2, 1, 2, 2, 1}, std::array<Index, 5>{12, 1, 6, 2, 1});
    const auto flags = view(status, std::array<Index, 3>{2, 1, 2}, std::array<Index, 3>{6, 1, 3});
    const std::array<Index, 4> active{1, 0, 2, 1};
    const auto magnitude = [](Index batch, Index row, Index channel) {
      return static_cast<double>(1 + 8 * batch + 2 * row + channel);
    };
    for (Index b = 0; b < 4; ++b) {
      const Index outer = b / 2, inner = b % 2;
      counts[1 + 3 * outer + 6 * inner] = active[b];
      status[1 + 6 * outer + 3 * inner] = UINT32_MAX;
      for (Index row = 0; row < 2; ++row) {
        const Index bin = (3 + b - 2 * row) % 4;
        const Index ambiguity = (b / 2 + row) % 2;
        const Index index = 1 + 20 * outer + 10 * inner + 4 * row;
        indices[index] = row < active[b] ? bin : -1;
        indices[index + 2] = row;
        folds[1 + 6 * outer + 12 * inner + 2 * row] = ambiguity;
        const double phase = std::numbers::pi * (ambiguity + (bin - 2) / 4.0);
        const Index src = 1 + 32 * outer + 64 * inner + 4 * bin + 2 * row;
        input[src] = std::polar(magnitude(b, row, 0), phase);
        input[src + 16] = {magnitude(b, row, 1), 0};
      }
    }
    gather_tdm_snapshots<double>(in.dl_tensor(),
                                 selection.dl_tensor(),
                                 fold.dl_tensor(),
                                 count.dl_tensor(),
                                 assembly,
                                 out.dl_tensor(),
                                 mask.dl_tensor(),
                                 flags.dl_tensor(),
                                 SpectrumOrdering::centered,
                                 {},
                                 stream);
    check(cudaStreamSynchronize(stream));
    for (Index b = 0; b < 4; ++b) {
      const Index outer = b / 2, inner = b % 2;
      require(status[1 + 6 * outer + 3 * inner] == 0, "strided TDM per-batch status");
      for (Index row = 0; row < active[b]; ++row) {
        require(masks[1 + 12 * outer + 6 * inner + 2 * row] == 1, "strided TDM validity");
        for (Index channel = 0; channel < 2; ++channel) {
          const auto sample = samples[1 + 10 * outer + 20 * inner + 4 * row + 2 * channel];
          require(std::abs(sample - magnitude(b, row, channel)) < 1e-12,
                  "strided TDM batch, row and phase");
        }
      }
    }
  }

  void indexed(cudaStream_t stream) {
    using Index = std::int64_t;
    Buffer<std::complex<float>> input(32), output(2);
    Buffer<Index> indices(22);
    Buffer<std::uint8_t> masks(2);
    Buffer<std::uint32_t> flags(1);
    // Batch axes are logically [2, 1, 3] with the outer axis fastest in storage.
    input[1 + 4 + 8 * 2 + 2] = {11, -3};
    input[1 + 4 + 8 + 2] = {37, -7};
    input[1 + 8] = {23, 5};
    const std::array<Index, 5> first{1, 0, 2, 0, 1}, second{0, 0, 1, 0, 0};
    for (std::size_t column = 0; column < first.size(); ++column) {
      indices[1 + 2 * column] = first[column];
      indices[13 + 2 * column] = second[column];
    }
    const DLDevice managed{kDLCUDAManaged, 0};
    const auto in = curf::make_tensor_descriptor(input.data,
                                                 std::array<Index, 6>{2, 1, 3, 1, 1, 2},
                                                 std::array<Index, 6>{4, 1, 8, 1, 1, 2},
                                                 managed,
                                                 sizeof(std::complex<float>));
    const auto selection = curf::make_tensor_descriptor(indices.data,
                                                        std::array<Index, 2>{2, 5},
                                                        std::array<Index, 2>{12, 2},
                                                        managed,
                                                        sizeof(Index));
    const auto out = tensor(output, std::array<Index, 3>{2, 1, 1});
    const auto mask = tensor(masks, std::array<Index, 2>{2, 1});
    const auto status = vector_view(flags, 1);
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    gather_indexed_snapshots<float>(in.dl_tensor(),
                                    selection.dl_tensor(),
                                    out.dl_tensor(),
                                    mask.dl_tensor(),
                                    status.dl_tensor(),
                                    {},
                                    stream);
    cudaGraph_t graph{};
    check(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t executable{};
    check(cudaGraphInstantiate(&executable, graph, 0));
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    require(flags[0] == 0 && masks[0] && masks[1], "global selection status");
    require(output[0] == std::complex<float>(11, -3) && output[1] == std::complex<float>(23, 5),
            "strided multi-axis global selection preserves row order");
    indices[3] = 1;  // Nonzero coordinate on the singleton batch axis.
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    require(flags[0] == CURF_SNAPSHOT_INVALID_INDEX,
            "global replay rejects a nonzero singleton coordinate");
    indices[3] = 0;
    indices[5] = 3;
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    require(flags[0] == CURF_SNAPSHOT_INVALID_INDEX,
            "global replay rejects an out-of-range significant coordinate");
    indices[5] = 1;
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    require(flags[0] == 0 && masks[0] == 1 && output[0] == std::complex<float>(37, -7),
            "global replay refreshes status and reads the new valid selection");
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
  }

  void per_item(cudaStream_t stream) {
    Buffer<std::complex<float>> input(4), output(12);
    Buffer<std::int64_t> counts(2);
    Buffer<std::uint8_t> masks(12);
    Buffer<std::uint32_t> flags(2);
    input[1] = {7, 0};
    input[3] = {13, 0};
    counts[0] = counts[1] = 1;
    DeviceBuffer<std::int64_t> raw(8);
    const std::array<std::int64_t, 2> first{0, 1};
    check(cudaMemcpyAsync(raw.data, first.data(), sizeof(first), cudaMemcpyHostToDevice, stream));
    check(
        cudaMemcpyAsync(raw.data + 4, first.data(), sizeof(first), cudaMemcpyHostToDevice, stream));
    check(cudaStreamSynchronize(stream));
    const auto in = tensor(input, std::array<std::int64_t, 4>{2, 1, 1, 2});
    const auto selection = curf::make_tensor_descriptor(raw.data,
                                                        std::array<std::int64_t, 3>{2, 2, 2},
                                                        DLDevice{kDLCUDA, 0});
    const auto out = tensor(output, std::array<std::int64_t, 4>{2, 2, 1, 3});
    const auto mask = tensor(masks, std::array<std::int64_t, 3>{2, 2, 3});
    const auto status = vector_view(flags, 2);
    const auto count = vector_view(counts, 2);
    const SnapshotOptions options{0, 1, SnapshotBoundary::wrap, SnapshotBoundary::mask};
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    gather_snapshots<float>(in.dl_tensor(),
                            selection.dl_tensor(),
                            count.dl_tensor(),
                            out.dl_tensor(),
                            mask.dl_tensor(),
                            status.dl_tensor(),
                            options,
                            stream);
    cudaGraph_t graph{};
    check(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t executable{};
    check(cudaGraphInstantiate(&executable, graph, 0));
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    require(flags[0] == 0 && flags[1] == 0, "inactive rows are skipped");
    require(masks[0] && masks[1] && !masks[2] && masks[6] && masks[7] && !masks[8],
            "range mask preserves look slots");
    require(output[1] == input[1] && output[7] == input[3], "per-item source identity");
    counts[0] = 3;
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    require(flags[0] == CURF_SNAPSHOT_INVALID_COUNT && flags[1] == 0,
            "invalid counts are isolated by item");
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
  }

  void geometry_policies(cudaStream_t stream) {
    using curf::coordinates::Position;
    const std::array<Position, 2> positions{{{0, 0, 0}, {1, 0, 0}}};
    struct StderrCapture {
      FILE* file = std::tmpfile();
      int saved = -1;
      StderrCapture() {
        if (file) {
          saved = dup(STDERR_FILENO);
          if (saved >= 0 && dup2(fileno(file), STDERR_FILENO) >= 0) return;
          if (saved >= 0) close(saved);
          std::fclose(file);
        }
        throw std::runtime_error("Cannot capture assembly warnings");
      }
      ~StderrCapture() {
        std::fflush(stderr);
        dup2(saved, STDERR_FILENO);
        close(saved);
        std::fclose(file);
      }
      long size() const {
        std::fflush(stderr);
        return std::ftell(file);
      }
    } warnings;
    const auto dropped =
        curf::coordinates::virtual_array(positions, positions, 1.0, AssemblyPolicy::dedup);
    const auto averaged =
        curf::coordinates::virtual_array(positions, positions, 1.0, AssemblyPolicy::average);
    const auto full =
        curf::coordinates::virtual_array(positions, positions, 1.0, AssemblyPolicy::keep_all);
    require(warnings.size() == 0, "explicit assembly policies suppress coincidence warnings");
    const auto implicit = curf::coordinates::virtual_array(positions, positions, 1.0);
    require(warnings.size() > 0 && implicit.positions.size() == full.positions.size(),
            "omitted policy warns and retains all channels");
    require(dropped.positions.size() == 3 && averaged.positions.size() == 3 &&
                dropped.positions[1].x == 1 && full.positions[2].x == 1,
            "coincident geometry keeps the first representative in stable order");

    const VirtualChannelAssembly prepared({positions, positions, AssemblyPolicy::dedup}, stream);
    Buffer<std::complex<float>> input(4), dedup(3);
    input[0] = {1, 0};
    input[1] = {2, 1};
    input[2] = {8, 3};
    input[3] = {4, 0};
    const auto source = tensor(input, std::array<std::int64_t, 2>{2, 2});
    const auto output = vector_view(dedup, 3);
    require(prepared.requirements<float>(source.dl_tensor(), 0, 1).shape ==
                std::vector<std::int64_t>{3},
            "prepared requirements retain geometry");
    auto metadata = source.dl_tensor();
    metadata.dtype.bits = 128;
    require(prepared.requirements<double>(metadata, 0, 1).storage_bytes ==
                3 * sizeof(std::complex<double>),
            "same prepared map sizes double precision");
    prepared.execute<float>(source.dl_tensor(), output.dl_tensor(), 0, 1, stream);
    check(cudaStreamSynchronize(stream));
    require(dedup[0] == input[0] && dedup[1] == input[1] && dedup[2] == input[3],
            "dedup samples choose the first representative");
  }

  void grouping_boundaries(cudaStream_t stream) {
    using Sample = std::complex<double>;
    using curf::coordinates::Position;
    const std::array<Position, 1> rx{};
    const std::array<Position, 13> tx{{{-2.2e-9, 0, 0},
                                       {-0.7e-9, 0, 0},
                                       {-1.45e-9, 0, 0},
                                       {0.4e-9, 0, 0},
                                       {1.4e-9, 0, 0},
                                       {2.1e-9, -2.1e-9, 2.1e-9},
                                       {1.9e-9, -1.9e-9, 1.9e-9},
                                       {1e100, 0, 0},
                                       {-1e100, 0, 0},
                                       {1e100, 0, 0},
                                       {-1e100, 0, 0},
                                       {-2e-9, 0, 0},
                                       {2e-9, -2e-9, 2e-9}}};
    Buffer<Sample> input(tx.size());
    for (std::size_t i = 0; i < tx.size(); ++i)
      input[i] = {static_cast<double>(i + 1), -static_cast<double>(i)};
    const auto source = tensor(input, std::array<std::int64_t, 2>{tx.size(), 1});
    for (const auto policy :
         {AssemblyPolicy::omitted, AssemblyPolicy::dedup, AssemblyPolicy::average}) {
      std::vector<Position> positions;
      std::vector<Sample> sums;
      std::vector<std::size_t> counts;
      for (std::size_t i = 0; i < tx.size(); ++i) {
        const auto& p = tx[i];
        const auto first = std::find_if(positions.begin(), positions.end(), [&](const Position& q) {
          return std::abs(p.x - q.x) <= 1e-9 && std::abs(p.y - q.y) <= 1e-9 &&
                 std::abs(p.z - q.z) <= 1e-9;
        });
        if (policy == AssemblyPolicy::omitted || first == positions.end()) {
          positions.push_back(p);
          sums.push_back(input[i]);
          counts.push_back(1);
        } else if (policy == AssemblyPolicy::average) {
          const auto rep = static_cast<std::size_t>(first - positions.begin());
          sums[rep] += input[i];
          ++counts[rep];
        }
      }
      const VirtualChannelAssembly prepared({tx, rx, policy}, stream);
      const auto geometry = prepared.array_geometry(1.0);
      require(geometry.positions.size() == positions.size(), "brute-force grouping channel count");
      const auto channels = static_cast<std::int64_t>(positions.size());
      Buffer<Sample> samples(positions.size());
      const auto out = vector_view(samples, channels);
      assemble_virtual<double>(source.dl_tensor(), prepared, out.dl_tensor(), 0, 1, stream);
      check(cudaStreamSynchronize(stream));
      for (std::size_t i = 0; i < positions.size(); ++i) {
        const auto& actual = geometry.positions[i];
        const auto& expected = positions[i];
        require(actual.x == expected.x && actual.y == expected.y && actual.z == expected.z,
                "brute-force grouping first representative order");
        require(std::abs(samples[i] - sums[i] / static_cast<double>(counts[i])) < 1e-12,
                "brute-force grouping preserves coherent member samples");
      }
    }
  }

  void output_precision(cudaStream_t stream) {
    using curf::coordinates::Position;
    const std::array<Position, 1> tx{}, rx{};
    const VirtualChannelAssembly assembly({tx, rx}, stream);
    Buffer<std::complex<float>> input(1);
    Buffer<std::complex<double>> output(1);
    const auto in = tensor(input, std::array<std::int64_t, 2>{1, 1});
    const auto out = vector_view(output, 1);
    bool rejected = false;
    try {
      assemble_virtual<float>(in.dl_tensor(), assembly, out.dl_tensor(), 0, 1, stream);
    } catch (const curf::Error& error) {
      rejected = error.status() == CURF_ERROR_INVALID_ARGUMENT &&
                 std::string_view(error.diagnostic().operation) == "check_complex_type";
    }
    require(rejected, "checked C++ assembly rejects a different output precision");
  }

  void zero_capacity(cudaStream_t stream) {
    Buffer<std::complex<float>> input(2), output(0);
    Buffer<std::int64_t> indices(0), count(1);
    Buffer<std::uint8_t> mask(0);
    Buffer<std::uint32_t> flags(1);
    const auto source = tensor(input, std::array<std::int64_t, 3>{1, 2, 1});
    const auto selection = tensor(indices, std::array<std::int64_t, 2>{0, 2});
    const auto samples = tensor(output, std::array<std::int64_t, 3>{0, 1, 1});
    const auto valid = tensor(mask, std::array<std::int64_t, 2>{0, 1});
    const auto status = vector_view(flags, 1);
    const auto counts = vector_view(count, 1);
    flags[0] = 99;
    gather_snapshots<float>(source.dl_tensor(),
                            selection.dl_tensor(),
                            samples.dl_tensor(),
                            valid.dl_tensor(),
                            status.dl_tensor(),
                            {},
                            stream);
    check(cudaStreamSynchronize(stream));
    require(flags[0] == 0, "empty selection initializes status");
    for (const std::int64_t active : {1, -1, 0}) {
      count[0] = active;
      gather_snapshots<float>(source.dl_tensor(),
                              selection.dl_tensor(),
                              counts.dl_tensor(),
                              samples.dl_tensor(),
                              valid.dl_tensor(),
                              status.dl_tensor(),
                              {},
                              stream);
      check(cudaStreamSynchronize(stream));
      require(flags[0] == (active == 0 ? 0 : CURF_SNAPSHOT_INVALID_COUNT),
              "zero-capacity count validation");
    }
  }

  template <typename Function>
  void require_capture_rejection(Function function) {
    try {
      function();
    } catch (const curf::Error& error) {
      require(error.status() == CURF_ERROR_NOT_SUPPORTED, "unsupported capture status");
      return;
    }
    throw std::runtime_error("Eager-only operation accepted capture");
  }

  void scaled_composition(cudaStream_t stream, std::int64_t tx_count, std::int64_t rx_count) {
    using Sample = std::complex<float>;
    using curf::coordinates::Position;
    constexpr std::int64_t doppler = 4, range = 4, looks = 9;
    constexpr std::int64_t rows = 2;
    const std::int64_t channels = tx_count * rx_count;
    const std::int64_t cells = channels * doppler * range;
    std::vector<Position> tx(tx_count), rx(rx_count);
    std::vector<std::int64_t> firing(tx_count);
    for (std::int64_t i = 0; i < tx_count; ++i) {
      tx[i].x = static_cast<double>(i);
      firing[i] = tx_count - 1 - i;
    }
    for (std::int64_t i = 0; i < rx_count; ++i) rx[i].y = static_cast<double>(i);
    const TxSchedule schedule(firing);
    const TdmVirtualChannelAssembly prepared({tx, rx, schedule, AssemblyPolicy::keep_all}, stream);

    Buffer<Sample> source(cells), chronological(cells), restored(cells), corrected(cells),
        assembled(cells), dense(rows * channels * looks), fused(rows * channels * looks),
        functional(rows * channels * looks), gains(channels), gained(rows * channels * looks);
    Buffer<std::int64_t> indices(rows * 2), active(1);
    Buffer<std::uint8_t> validity(rows * looks);
    Buffer<std::uint32_t> validation(1), gain_status(1);
    for (std::int64_t i = 0; i < cells; ++i) source[i] = {static_cast<float>(i + 1), 1};
    for (std::int64_t i = 0; i < channels; ++i) gains[i] = {2, 0};
    indices[0] = indices[1] = 0;
    indices[2] = indices[3] = -1;
    active[0] = 1;

    const std::array grouped_shape{tx_count, rx_count, doppler, range};
    const auto in = tensor(source, grouped_shape);
    const auto time = tensor(chronological, std::array{rx_count, tx_count * doppler, range});
    const auto back = tensor(restored, grouped_shape);
    const auto comp = tensor(corrected, grouped_shape);
    const auto array = tensor(assembled, std::array{channels, doppler, range});
    const auto selection = tensor(indices, std::array{rows, std::int64_t{2}});
    const auto count = vector_view(active, 1);
    const auto status = vector_view(validation, 1);
    const auto gain_flags = vector_view(gain_status, 1);
    const auto mask = tensor(validity, std::array{rows, looks});
    const std::array snapshot_shape{rows, channels, looks};
    const auto dense_out = tensor(dense, snapshot_shape);
    const auto fused_out = tensor(fused, snapshot_shape);
    const auto functional_out = tensor(functional, snapshot_shape);
    const auto gained_out = tensor(gained, snapshot_shape);
    const auto gain_values = vector_view(gains, channels);
    const SnapshotOptions shift{1, 1, SnapshotBoundary::shift, SnapshotBoundary::shift};

    interleave_tdm<float>(in.dl_tensor(), time.dl_tensor(), schedule, 0, 2, stream);
    deinterleave_tdm<float>(time.dl_tensor(), back.dl_tensor(), schedule, 1, 0, stream);
    compensate_tdm<float>(back.dl_tensor(),
                          comp.dl_tensor(),
                          schedule,
                          assume_principal_interval,
                          0,
                          2,
                          SpectrumOrdering::centered,
                          stream);
    prepared.execute<float>(comp.dl_tensor(), array.dl_tensor(), 0, 1, stream);
    gather_snapshots<float>(array.dl_tensor(),
                            selection.dl_tensor(),
                            count.dl_tensor(),
                            dense_out.dl_tensor(),
                            mask.dl_tensor(),
                            status.dl_tensor(),
                            shift,
                            stream);
    gather_tdm_snapshots<float>(in.dl_tensor(),
                                selection.dl_tensor(),
                                assume_principal_interval,
                                count.dl_tensor(),
                                prepared,
                                fused_out.dl_tensor(),
                                mask.dl_tensor(),
                                status.dl_tensor(),
                                SpectrumOrdering::centered,
                                shift,
                                stream);
    const auto sizing = gather_tdm_snapshots_requirements<float>(
        in.dl_tensor(),
        selection.dl_tensor(),
        assume_principal_interval,
        count.dl_tensor(),
        TdmGeometry{tx, rx, schedule, AssemblyPolicy::keep_all},
        SpectrumOrdering::centered,
        shift);
    require(sizing.samples.shape ==
                std::vector<std::int64_t>(snapshot_shape.begin(), snapshot_shape.end()),
            "functional TDM sizes from host metadata");
    gather_tdm_snapshots<float>(in.dl_tensor(),
                                selection.dl_tensor(),
                                assume_principal_interval,
                                count.dl_tensor(),
                                TdmGeometry{tx, rx, schedule, AssemblyPolicy::keep_all},
                                functional_out.dl_tensor(),
                                mask.dl_tensor(),
                                status.dl_tensor(),
                                SpectrumOrdering::centered,
                                shift,
                                stream);
    apply_channel_gains<float>(functional_out.dl_tensor(),
                               gain_values.dl_tensor(),
                               count.dl_tensor(),
                               gained_out.dl_tensor(),
                               gain_flags.dl_tensor(),
                               1,
                               0,
                               stream);
    check(cudaStreamSynchronize(stream));

    if (tx_count == 4) {
      check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      require_capture_rejection([&] {
        const TdmVirtualChannelAssembly eager({tx, rx, schedule, AssemblyPolicy::keep_all}, stream);
      });
      require_capture_rejection([&] {
        gather_tdm_snapshots<float>(in.dl_tensor(),
                                    selection.dl_tensor(),
                                    assume_principal_interval,
                                    count.dl_tensor(),
                                    TdmGeometry{tx, rx, schedule, AssemblyPolicy::keep_all},
                                    functional_out.dl_tensor(),
                                    mask.dl_tensor(),
                                    status.dl_tensor(),
                                    SpectrumOrdering::centered,
                                    shift,
                                    stream);
      });
      cudaGraph_t empty{};
      check(cudaStreamEndCapture(stream, &empty));
      check(cudaGraphDestroy(empty));
    }

    if (tx_count == 513) {
      check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      require_capture_rejection(
          [&] { interleave_tdm<float>(in.dl_tensor(), time.dl_tensor(), schedule, 0, 2, stream); });
      require_capture_rejection([&] {
        deinterleave_tdm<float>(time.dl_tensor(), back.dl_tensor(), schedule, 1, 0, stream);
      });
      require_capture_rejection([&] {
        compensate_tdm<float>(back.dl_tensor(),
                              comp.dl_tensor(),
                              schedule,
                              assume_principal_interval,
                              0,
                              2,
                              SpectrumOrdering::centered,
                              stream);
      });
      cudaGraph_t empty{};
      check(cudaStreamEndCapture(stream, &empty));
      std::size_t nodes = 0;
      check(cudaGraphGetNodes(empty, nullptr, &nodes));
      check(cudaGraphDestroy(empty));
      require(nodes == 0, "staged TDM rejects capture without submitting work");
    }

    require(validation[0] == 0 && gain_status[0] == 0, "valid sparse and gain statuses");
    for (std::int64_t i = 0; i < cells; ++i)
      require(restored[i] == source[i], "large-array scheduled layout round trip");
    for (std::int64_t t = 0; t < tx_count; ++t) {
      const std::int64_t slot = tx_count - 1 - t;
      require(chronological[slot * range] == source[t * rx_count * doppler * range],
              "large-array chronological layout agrees with explicit schedule");
      for (std::int64_t r = 0; r < rx_count; ++r) {
        const std::int64_t channel = t * rx_count + r;
        for (std::int64_t look = 0; look < looks; ++look) {
          require(validity[look] == 1, "shifted neighborhood remains entirely in bounds");
          const std::int64_t selected_doppler = look / 3;
          const std::int64_t selected_range = look % 3;
          const std::int64_t out_index = channel * looks + look;
          constexpr double tau = 2 * std::numbers::pi;
          const double phase = -tau * slot * (selected_doppler - 2) / (tx_count * doppler);
          const Sample expected =
              source[(channel * doppler + selected_doppler) * range + selected_range] *
              std::polar(1.0f, static_cast<float>(phase));
          const float tolerance = 5e-7f * std::max(1.0f, std::abs(expected));
          require(std::abs(fused[out_index] - expected) < tolerance &&
                      std::abs(fused[out_index] - dense[out_index]) < tolerance &&
                      std::abs(fused[out_index] - functional[out_index]) < tolerance,
                  "shifted sparse TDM agrees with indexed phase oracle and dense processing");
          require(gained[out_index] == 2.0f * functional[out_index] &&
                      gained[channels * looks + out_index] == Sample{},
                  "count-aware gains preserve the inactive row");
        }
      }
    }
  }

}  // namespace

int main() {
  try {
    Stream stream;
    ddm_odd_and_staged_bands(stream.value);
    ddm_correlation_tail(stream.value);
    ddm_code_generation(stream.value);
    ddm_processing<float>(stream.value, 8, 1);
    ddm_processing<double>(stream.value, 10, 1);
    scheduled_layout(stream.value);
    scheduled_capture(stream.value);
    geometry_and_dense(stream.value);
    geometry_policies(stream.value);
    grouping_boundaries(stream.value);
    output_precision(stream.value);
    zero_capacity(stream.value);
    scaled_composition(stream.value, 4, 4);
    scaled_composition(stream.value, 32, 6);
    scaled_composition(stream.value, 513, 1);
    // Beyond the shared phase table, exercise the direct-computation fallback.
    scaled_composition(stream.value, 2049, 1);
    indexed(stream.value);
    per_item(stream.value);
    sparse_tdm(stream.value, SpectrumOrdering::centered);
    sparse_tdm(stream.value, SpectrumOrdering::uncentered);
    strided_tdm_batches(stream.value);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
