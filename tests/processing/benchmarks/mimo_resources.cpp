// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <chrono>
#include <complex>
#include <cstdio>
#include <numbers>
#include <string_view>
#include <vector>

#include "curf/signal/snapshot.hpp"
#include "curf/signal/spectral.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using namespace curf::signal;
  using namespace curf_test;

  template <typename T, std::size_t Rank>
  auto descriptor(Buffer<T>& buffer, const std::array<std::int64_t, Rank>& shape) {
    return curf::make_tensor_descriptor(buffer.data, shape, DLDevice{kDLCUDAManaged, 0});
  }

  template <typename Work>
  double microseconds(cudaStream_t stream, int iterations, Work work) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) work();
    check(cudaStreamSynchronize(stream));
    const auto elapsed = std::chrono::steady_clock::now() - start;
    return std::chrono::duration<double, std::micro>(elapsed).count() / iterations;
  }

  using Clock = std::chrono::steady_clock;
  using Microseconds = std::chrono::duration<double, std::micro>;

  void measure_chain(std::int64_t tx, std::int64_t rx, bool maps) {
    using Sample = std::complex<float>;
    constexpr std::int64_t doppler = 64, range = 128;
    constexpr std::int64_t doppler_tone = 3, range_tone = 7;
    const auto is_corrected_tone = [](Sample sample) {
      return std::abs(sample / static_cast<float>(doppler * range) - 1.0f) < 2e-5f;
    };
    constexpr int iterations = 50;
    const auto cells = static_cast<std::size_t>(tx * rx * doppler * range);
    Stream stream;
    Buffer<Sample> source(cells), ranges(cells), spectrum(cells), corrected(cells);
    const std::array shape{tx, rx, doppler, range};
    const auto in = descriptor(source, shape);
    const auto range_bins = descriptor(ranges, shape);
    const auto doppler_bins = descriptor(spectrum, shape);
    const auto out = descriptor(corrected, shape);
    // Reverse TX firing order so that the phase oracle tests the inverse schedule.
    std::vector<std::int64_t> order(tx);
    for (std::int64_t slot = 0; slot < tx; ++slot) order[slot] = tx - 1 - slot;
    const TxSchedule schedule(order);
    for (std::int64_t t = 0; t < tx; ++t) {
      const double slot = static_cast<double>(tx - 1 - t) / tx;
      for (std::int64_t r = 0; r < rx; ++r) {
        for (std::int64_t d = 0; d < doppler; ++d) {
          for (std::int64_t k = 0; k < range; ++k) {
            const double turns =
                doppler_tone * (d + slot) / doppler + static_cast<double>(range_tone * k) / range;
            source[((t * rx + r) * doppler + d) * range + k] =
                std::polar(1.0f, static_cast<float>(2 * std::numbers::pi * turns));
          }
        }
      }
    }
    const auto fft = [&] {
      range_fft<float>(in.dl_tensor(), range_bins.dl_tensor(), stream.value);
      doppler_fft<float>(range_bins.dl_tensor(), doppler_bins.dl_tensor(), stream.value);
    };
    const auto compensate = [&] {
      compensate_tdm<float>(doppler_bins.dl_tensor(),
                            out.dl_tensor(),
                            schedule,
                            assume_principal_interval,
                            0,
                            2,
                            SpectrumOrdering::centered,
                            stream.value);
    };
    for (int i = 0; i < 5; ++i) {
      fft();
      compensate();
      check(cudaStreamSynchronize(stream.value));
    }
    for (std::int64_t channel = 0; channel < tx * rx; ++channel) {
      const auto index = ((channel * doppler) + doppler / 2 + doppler_tone) * range + range_tone;
      require(is_corrected_tone(corrected[index]), "FFT to TDM compensation tone and phase");
    }
    fft();
    compensate();
    check(cudaStreamSynchronize(stream.value));

    cudaEvent_t ready{};
    check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    const auto measure = [&](const char* operation, auto submit_work) {
      for (int warmup = 0; warmup < 5; ++warmup) {
        submit_work();
        check(cudaStreamSynchronize(stream.value));
      }
      for (const int fft_pairs : {0, 4}) {
        std::array<double, iterations> submit{}, complete{};
        int pending = 0;
        for (int i = 0; i < iterations; ++i) {
          for (int pair = 0; pair < fft_pairs; ++pair) fft();
          check(cudaEventRecord(ready, stream.value));
          if (!fft_pairs) check(cudaEventSynchronize(ready));
          const auto query = cudaEventQuery(ready);
          if (query == cudaErrorNotReady)
            ++pending;
          else
            check(query);
          const auto start = Clock::now();
          submit_work();
          const auto returned = Clock::now();
          check(cudaStreamSynchronize(stream.value));
          submit[i] = Microseconds(returned - start).count();
          complete[i] = Microseconds(Clock::now() - start).count();
        }
        std::sort(submit.begin(), submit.end());
        std::sort(complete.begin(), complete.end());
        const auto median = [](const auto& times) {
          return (times[times.size() / 2 - 1] + times[times.size() / 2]) / 2;
        };
        std::printf("%s,%ld,%ld,%d,%d,%d,%.3f,%.3f\n",
                    operation,
                    static_cast<long>(tx),
                    static_cast<long>(rx),
                    fft_pairs,
                    pending,
                    iterations,
                    median(submit),
                    median(complete));
      }
    };
    if (maps) {
      const auto channels = tx * rx;
      std::vector<curf_array_position> transmitters(tx), receivers(rx);
      for (std::int64_t t = 0; t < tx; ++t) transmitters[t].x = static_cast<double>(t);
      for (std::int64_t r = 0; r < rx; ++r) receivers[r].y = static_cast<double>(r);
      const auto cube = descriptor(corrected, std::array{channels, doppler, range});
      Buffer<Sample> snapshot(channels);
      Buffer<std::int64_t> indices(2);
      Buffer<std::uint8_t> validity(1);
      Buffer<std::uint32_t> status(1);
      indices[0] = doppler / 2 + doppler_tone;
      indices[1] = range_tone;
      const auto selection = descriptor(indices, std::array<std::int64_t, 2>{1, 2});
      const auto output = descriptor(snapshot, std::array<std::int64_t, 3>{1, channels, 1});
      const auto mask = descriptor(validity, std::array<std::int64_t, 2>{1, 1});
      const auto flags = vector_view(status, 1);
      constexpr auto policy = AssemblyPolicy::keep_all;
      measure("assemble", [&] {
        assemble_virtual<float>(doppler_bins.dl_tensor(),
                                {transmitters, receivers, policy},
                                cube.dl_tensor(),
                                0,
                                1,
                                stream.value);
      });
      measure("sparse_tdm", [&] {
        gather_tdm_snapshots<float>(doppler_bins.dl_tensor(),
                                    selection.dl_tensor(),
                                    assume_principal_interval,
                                    TdmGeometry{transmitters, receivers, schedule, policy},
                                    output.dl_tensor(),
                                    mask.dl_tensor(),
                                    flags.dl_tensor(),
                                    SpectrumOrdering::centered,
                                    {},
                                    stream.value);
      });
      require(status[0] == 0 && validity[0] == 1, "functional sparse TDM benchmark status");
      for (std::int64_t channel = 0; channel < channels; ++channel)
        require(is_corrected_tone(snapshot[channel]), "functional sparse TDM tone and phase");
    } else {
      measure("compensate", compensate);
    }
    check(cudaEventDestroy(ready));
  }

  void measure_geometry(std::int64_t tx, std::int64_t rx) {
    std::vector<curf_array_position> transmitters(tx), receivers(rx);
    for (std::int64_t t = 0; t < tx; ++t) transmitters[t].x = static_cast<double>(t);
    for (std::int64_t r = 0; r < rx; ++r) receivers[r].y = static_cast<double>(r);
    for (const auto policy : {CURF_ASSEMBLY_KEEP_ALL,
                              CURF_ASSEMBLY_DEFAULT,
                              CURF_ASSEMBLY_DEDUP,
                              CURF_ASSEMBLY_AVERAGE}) {
      std::array<double, 21> elapsed{};
      for (auto& time : elapsed) {
        std::uint64_t channels = 0;
        const auto start = Clock::now();
        const auto result = curf_virtual_array(curf_virtual_geometry{transmitters.data(),
                                                                     transmitters.size(),
                                                                     receivers.data(),
                                                                     receivers.size(),
                                                                     policy},
                                               1.0,
                                               nullptr,
                                               0,
                                               &channels,
                                               nullptr);
        time = Microseconds(Clock::now() - start).count();
        require(result == CURF_SUCCESS && channels == static_cast<std::uint64_t>(tx * rx),
                "host grouping with unique virtual positions");
      }
      std::sort(elapsed.begin(), elapsed.end());
      std::printf("%ld,%ld,%u,%.3f\n",
                  static_cast<long>(tx),
                  static_cast<long>(rx),
                  policy,
                  elapsed[elapsed.size() / 2]);
    }
  }

  template <std::int64_t Tx, std::int64_t Rx>
  void measure(std::int64_t rows) {
    using Sample = std::complex<float>;
    using curf::coordinates::Position;
    constexpr std::int64_t tx_count = Tx, rx_count = Rx, doppler = 64, range = 128;
    constexpr std::int64_t channels = tx_count * rx_count, looks = 9;
    constexpr std::size_t dense_cells = channels * doppler * range;
    std::array<Position, tx_count> tx{};
    std::array<Position, rx_count> rx{};
    for (std::int64_t t = 0; t < tx_count; ++t) tx[t].x = static_cast<double>(t);
    for (std::int64_t r = 0; r < rx_count; ++r) rx[r].y = static_cast<double>(r);
    const auto schedule = TxSchedule::round_robin(tx_count);
    Stream stream;
    const auto start = std::chrono::steady_clock::now();
    const TdmVirtualChannelAssembly assembly({tx, rx, schedule, AssemblyPolicy::keep_all},
                                             stream.value);
    const double prepare =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();

    Buffer<Sample> source(dense_cells), corrected(dense_cells), cube(dense_cells);
    Buffer<Sample> snapshot(static_cast<std::size_t>(rows * channels * looks));
    Buffer<std::uint8_t> validity(static_cast<std::size_t>(rows * looks));
    Buffer<std::uint32_t> status(1);
    Buffer<std::int64_t> indices(static_cast<std::size_t>(rows * 2));
    for (std::int64_t row = 0; row < rows; ++row) {
      indices[2 * row] = row % doppler;
      indices[2 * row + 1] = row % range;
    }
    int device = 0;
    check(cudaGetDevice(&device));
    const cudaMemLocation location{cudaMemLocationTypeDevice, device};
    for (const auto* buffer : {&source, &corrected, &cube, &snapshot})
      check(cudaMemPrefetchAsync(buffer->data,
                                 buffer->size * sizeof(Sample),
                                 location,
                                 0,
                                 stream.value));
    check(cudaStreamSynchronize(stream.value));
    const std::array grouped_shape{tx_count, rx_count, doppler, range};
    const auto in = descriptor(source, grouped_shape);
    const auto compensated = descriptor(corrected, grouped_shape);
    const auto ordered = descriptor(cube, std::array{channels, doppler, range});
    // Exercise both layout directions once per fixture for the kernel-launch trace.
    const auto chronological = descriptor(cube, std::array{rx_count, tx_count * doppler, range});
    interleave_tdm<float>(in.dl_tensor(), chronological.dl_tensor(), schedule, 0, 2, stream.value);
    deinterleave_tdm<float>(chronological.dl_tensor(),
                            compensated.dl_tensor(),
                            schedule,
                            1,
                            0,
                            stream.value);
    check(cudaStreamSynchronize(stream.value));
    const auto selection = descriptor(indices, std::array<std::int64_t, 2>{rows, 2});
    const auto output = descriptor(snapshot, std::array{rows, channels, looks});
    const auto mask = descriptor(validity, std::array{rows, looks});
    const auto flags = vector_view(status, 1);
    const SnapshotOptions options{1, 1};
    const auto fused = [&] {
      gather_tdm_snapshots<float>(in.dl_tensor(),
                                  selection.dl_tensor(),
                                  assume_principal_interval,
                                  assembly,
                                  output.dl_tensor(),
                                  mask.dl_tensor(),
                                  flags.dl_tensor(),
                                  SpectrumOrdering::centered,
                                  options,
                                  stream.value);
    };
    const auto dense = [&] {
      compensate_tdm<float>(in.dl_tensor(),
                            compensated.dl_tensor(),
                            schedule,
                            assume_principal_interval,
                            0,
                            2,
                            SpectrumOrdering::centered,
                            stream.value);
      assembly.execute<float>(compensated.dl_tensor(), ordered.dl_tensor(), 0, 1, stream.value);
      gather_snapshots<float>(ordered.dl_tensor(),
                              selection.dl_tensor(),
                              output.dl_tensor(),
                              mask.dl_tensor(),
                              flags.dl_tensor(),
                              options,
                              stream.value);
    };
    const auto fused_first = microseconds(stream.value, 1, fused);
    const auto fused_repeated = microseconds(stream.value, 100, fused);
    const auto dense_first = microseconds(stream.value, 1, dense);
    const auto dense_repeated = microseconds(stream.value, 100, dense);
    std::printf("%ld,%ld,%ld,%.3f,%.3f,%.3f,%.3f,%.3f,%zu\n",
                static_cast<long>(tx_count),
                static_cast<long>(rx_count),
                static_cast<long>(rows),
                prepare,
                fused_first,
                fused_repeated,
                dense_first,
                dense_repeated,
                2 * dense_cells * sizeof(Sample));
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string_view fixture = argc == 1 ? "both" : argv[1];
    if (argc > 2 || (fixture != "both" && fixture != "small" && fixture != "large" &&
                     fixture != "chain" && fixture != "maps" && fixture != "geometry")) {
      std::fprintf(stderr, "Usage: %s [both|small|large|chain|maps|geometry]\n", argv[0]);
      return 2;
    }
    if (fixture == "chain" || fixture == "maps") {
      const bool maps = fixture == "maps";
      std::puts("operation,tx,rx,fft_pairs,pending,iterations,submit_median_us,complete_median_us");
      measure_chain(4, 4, maps);
      measure_chain(32, 6, maps);
      if (!maps) measure_chain(513, 1, maps);
      return 0;
    }
    if (fixture == "geometry") {
      std::puts("tx,rx,assembly_policy,median_us");
      measure_geometry(32, 6);
      measure_geometry(64, 64);
      measure_geometry(128, 64);
      return 0;
    }
    std::puts(
        "tx,rx,rows,map_prepare_us,fused_first_us,fused_repeated_us,dense_first_us,"
        "dense_repeated_us,dense_intermediate_bytes");
    if (fixture != "large") {
      measure<4, 4>(32);
      measure<4, 4>(256);
    }
    if (fixture != "small") {
      measure<32, 6>(32);
      measure<32, 6>(256);
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
