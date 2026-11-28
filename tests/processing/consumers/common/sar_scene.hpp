// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_TESTS_CONSUMERS_COMMON_SAR_SCENE_HPP_
#define CURF_TESTS_CONSUMERS_COMMON_SAR_SCENE_HPP_

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string_view>

#include "common/cuda.hpp"
#include "common/sar_backend.hpp"
#include "curf/curf.hpp"

namespace curf_example {
  using Accumulator = curf::signal::BackprojectionAccumulator<float, double>;
  using Config = curf::signal::BackprojectionConfig;
  using Model = curf::signal::BackprojectionModel;
  using Complex = std::complex<float>;

  /// @brief The caller retains these borrowed pulse selections, including outgoing video batches.
  struct PulseBatch {
    curf::TensorDescriptor profiles, positions, receivers, references;
  };

  /// @brief Small independent zero-delay point target, with no Holoscan/MatX headers or file
  /// policy. The application owns its history, images, grid, cadence and completion decisions.
  struct SarScene {
    static constexpr std::int64_t pulses = 12, frequencies = 9, bins = 17, rows = 5, columns = 5;
    Stream stream;
    Buffer<Complex> history{pulses * frequencies, stream.value};
    Buffer<Complex> profiles{pulses * bins, stream.value};
    Buffer<double> centers{pulses * 3, stream.value}, transmit{pulses * 3, stream.value},
        receive{pulses * 3, stream.value}, references{pulses * 3, stream.value};
    Buffer<Complex> image{rows * columns, stream.value},
        reference_image{rows * columns, stream.value};
    const curf::coordinates::CoordinateFrame frame{
        curf::coordinates::CoordinateFrameType::scene_local,
        curf::coordinates::Ellipsoid::wgs84};
    const curf::coordinates::SarRangeProfileSampling sampling =
        curf::coordinates::derive_sar_range_sampling(1e9, 20e6, frequencies, bins);
    Config config;

    explicit SarScene(Config choice) : config(choice) {
      for (std::int64_t p = 0; p < pulses; ++p) {
        const auto x = -55 + 10 * p;
        centers[p * 3] = x;
        transmit[p * 3] = x - 40;
        receive[p * 3] = x + 40;
        centers[p * 3 + 1] = transmit[p * 3 + 1] = receive[p * 3 + 1] = -12000;
        centers[p * 3 + 2] = transmit[p * 3 + 2] = receive[p * 3 + 2] = 9000;
        // Target/reference coincide at (0,0,0): constant negative-phase history is exact.
        for (std::int64_t f = 0; f < frequencies; ++f) history[p * frequencies + f] = {1, .25f};
      }
      const auto input = matrix(history.data(), pulses, frequencies);
      const auto compressed = matrix(profiles.data(), pulses, bins);
      curf::signal::sar_range_compress<float>(input.dl_tensor(),
                                              compressed.dl_tensor(),
                                              curf::signal::WindowSpec{},
                                              bins,
                                              curf::signal::FftNormalization::backward,
                                              stream.value);
    }

    /// @brief Select existing pulse storage; the returned descriptors own only their metadata.
    PulseBatch batch(std::int64_t first, std::int64_t count) {
      if (first < 0 || count < 0 || first + count > pulses)
        throw std::invalid_argument("Pulse subset is outside the application history");
      return {matrix(profiles.data() + first * bins, count, bins),
              matrix((config.model == Model::explicit_tx_rx ? transmit.data() : centers.data()) +
                         first * 3,
                     count,
                     3),
              matrix(receive.data() + first * 3, count, 3),
              matrix(references.data() + first * 3, count, 3)};
    }

    /// @brief A caller-selected regular grid; displacement is in whole lattice columns.
    curf::coordinates::ImageGrid grid(std::int64_t column_displacement = 0) const {
      return {frame, {-1, -1 + .5 * column_displacement, 0}, {.5, 0, 0}, {0, .5, 0}, rows, columns};
    }

    template <typename T>
    static curf::TensorDescriptor matrix(T* data, std::int64_t height, std::int64_t width) {
      return curf::make_tensor_descriptor(data,
                                          std::array<std::int64_t, 2>{height, width},
                                          DLDevice{kDLCUDAManaged, 0});
    }

    /// @brief Form one caller-owned image using the supplied aperture and physical grid.
    void form(const PulseBatch& batch, const curf::coordinates::ImageGrid& grid, Complex* output) {
      const auto destination = matrix(output, grid.rows(), grid.columns());
      curf::signal::backproject<float, double>(batch.profiles.dl_tensor(),
                                               batch.positions.dl_tensor(),
                                               receiver(batch),
                                               batch.references.dl_tensor(),
                                               grid,
                                               destination.dl_tensor(),
                                               sampling.range_spacing_m,
                                               sampling.range_origin_m,
                                               sampling.phase_reference_frequency_hz,
                                               config,
                                               nullptr,
                                               stream.value);
    }

    curf::TensorInput receiver(const PulseBatch& batch) const {
      if (config.model == Model::explicit_tx_rx) return batch.receivers.dl_tensor();
      return nullptr;
    }

    void add(Accumulator& owner, const PulseBatch& batch) const {
      owner.add_pulses(batch.profiles.dl_tensor(),
                       batch.positions.dl_tensor(),
                       receiver(batch),
                       batch.references.dl_tensor(),
                       sampling.range_spacing_m,
                       sampling.range_origin_m,
                       sampling.phase_reference_frequency_hz,
                       stream.value);
    }

    void subtract(Accumulator& owner, const PulseBatch& batch) const {
      owner.subtract_pulses(batch.profiles.dl_tensor(),
                            batch.positions.dl_tensor(),
                            receiver(batch),
                            batch.references.dl_tensor(),
                            sampling.range_spacing_m,
                            sampling.range_origin_m,
                            sampling.phase_reference_frequency_hz,
                            stream.value);
    }

    /// @brief Compare independently owned snapshots after their explicit completion boundary.
    void compare(const Complex* a, const Complex* b) const {
      check(cudaStreamSynchronize(stream.value));
      for (std::int64_t i = 0; i < rows * columns; ++i) {
        if (std::abs(a[i] - b[i]) > 2e-5f)
          throw std::runtime_error("Workflow snapshot differs from finite reformation");
      }
    }

    /// @brief Report the known physical target, checking its coherent amplitude and phase.
    void report(const char* workflow, std::int64_t count) {
      check(cudaStreamSynchronize(stream.value));
      const auto value = image[(rows / 2) * columns + columns / 2];
      const auto expected =
          Complex(1, .25f) * (static_cast<float>(count * frequencies) / static_cast<float>(bins));
      if (std::abs(value - expected) > 2e-5f)
        throw std::runtime_error("Target differs from independent zero-delay coherent sum");
      std::printf(
          "%s target %.9g %+.9gi (%lld caller-selected pulses)\n",
          workflow,
          static_cast<double>(value.real()),
          static_cast<double>(value.imag()),
          static_cast<long long>(count));  // NOLINT(runtime/int): portable printf conversion.
    }
  };

  /// @brief Keep error reporting at the application boundary, away from the numerical composition.
  template <typename Function>
  int run(int argc, char** argv, Function workflow) {
    try {
      Config config{Model::effective_center, Backend::block_taylor_fast};
      if (argc == 2 && std::string_view(argv[1]) == "explicit_tx_rx") {
        config = {Model::explicit_tx_rx, Backend::direct_fp64};
      } else if (argc == 2 && std::string_view(argv[1]) == "block_taylor_two_leg_fp64") {
        config = {Model::explicit_tx_rx, Backend::block_taylor_two_leg_fp64, 14900};
      } else {
        config.backend = backend_argument(argc, argv);
      }
      SarScene scene(config);
      workflow(scene);
      return 0;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "%s\n", error.what());
      return 1;
    }
  }
}  // namespace curf_example
#endif  // CURF_TESTS_CONSUMERS_COMMON_SAR_SCENE_HPP_
