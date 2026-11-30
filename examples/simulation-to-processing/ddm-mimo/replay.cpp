// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Replay captured FMCW IQ through the installed DDM processing calls.
 */
#include <array>
#include <complex>
#include <curf/signal/conditioning.hpp>
#include <curf/signal/ddm.hpp>
#include <curf/signal/spectral.hpp>
#include <curf/tensor.hpp>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
  using Sample = std::complex<float>;
  using Index = std::int64_t;
  using namespace curf::signal;

  void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }

  class Buffer {
   public:
    explicit Buffer(Index count) {
      void* data = nullptr;
      check(cudaMallocManaged(&data, count * sizeof(Sample)));
      data_.reset(static_cast<Sample*>(data));
    }
    Sample* data() const { return data_.get(); }

    template <std::size_t N>
    auto tensor(const std::array<Index, N>& shape) const {
      return curf::make_tensor_descriptor(data(), shape, DLDevice{kDLCUDAManaged, 0});
    }

   private:
    struct Free {
      void operator()(Sample* data) const noexcept { (void)cudaFree(data); }
    };
    std::unique_ptr<Sample, Free> data_;
  };

  void read(const char* path, Buffer& buffer, Index count) {
    std::ifstream input(path, std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(buffer.data()), count * sizeof(Sample)) ||
        input.peek() != std::ifstream::traits_type::eof())
      throw std::runtime_error("DDM replay input size differs from its descriptor");
  }

  void replay(const char* descriptor, const char* iq_path, const char* code_path) {
    Index tx = 0, rx = 0, chirps = 0, adc = 0, guards = 0;
    std::string family;
    double carrier = 0, slope = 0, rate = 0, pri = 0;
    std::ifstream metadata(descriptor);
    if (!(metadata >> family >> tx >> rx >> chirps >> adc >> guards >> carrier >> slope >> rate >>
          pri) ||
        tx < 1 || rx < 1 || chirps < 1 || adc < 1 || (family != "linear" && family != "nonlinear"))
      throw std::runtime_error("Invalid DDM replay descriptor");
    std::vector<curf::coordinates::Position> transmit(tx), receive(rx);
    for (auto* positions : {&transmit, &receive})
      for (auto& p : *positions)
        if (!(metadata >> p.x >> p.y >> p.z)) throw std::runtime_error("Missing antenna offset");

    const bool linear = family == "linear";
    const Index cells = rx * chirps * adc;
    const std::array<Index, 3> cube{rx, chirps, adc};
    Buffer iq(cells), range(cells), spectrum(cells);
    read(iq_path, iq, cells);
    const auto raw = iq.tensor(cube);
    const auto ranges = range.tensor(cube);
    const auto doppler = spectrum.tensor(cube);
    conjugate<float>(raw.dl_tensor(), raw.dl_tensor());
    range_fft<float>(raw.dl_tensor(), ranges.dl_tensor());
    doppler_fft<float>(ranges.dl_tensor(), doppler.dl_tensor());

    const Index width = linear ? chirps / tx - guards : chirps;
    Buffer separated(tx * rx * width * adc), virtual_channels(tx * rx * width * adc);
    const auto channels = separated.tensor(std::array<Index, 4>{tx, rx, width, adc});
    if (linear) {
      std::vector<double> offsets(tx);
      for (double& value : offsets)
        if (!(metadata >> value)) throw std::runtime_error("Missing TX band offset");
      Buffer code(tx);
      read(code_path, code, tx);
      const auto initial = code.tensor(std::array<Index, 1>{tx});
      demultiplex_ddm_bands<float>(doppler.dl_tensor(),
                                   initial.dl_tensor(),
                                   channels.dl_tensor(),
                                   DdmBandSpec(offsets, guards),
                                   1,
                                   0);
      check(cudaStreamSynchronize(cudaStreamPerThread));
    } else {
      Buffer code(tx * chirps);
      read(code_path, code, tx * chirps);
      const auto codes = code.tensor(std::array<Index, 2>{tx, chirps});
      correlate_ddm_codes<float>(doppler.dl_tensor(),
                                 codes.dl_tensor(),
                                 channels.dl_tensor(),
                                 1,
                                 0);
      check(cudaStreamSynchronize(cudaStreamPerThread));
    }
    const auto assembled = virtual_channels.tensor(std::array<Index, 3>{tx * rx, width, adc});
    assemble_virtual<float>(channels.dl_tensor(),
                            VirtualGeometry(transmit, receive),
                            assembled.dl_tensor(),
                            0,
                            1);
    check(cudaStreamSynchronize(cudaStreamPerThread));

    Index peak = 0;
    double peak_power = 0;
    for (Index cell = 0; cell < width * adc; ++cell) {
      double power = 0;
      for (Index channel = 0; channel < tx * rx; ++channel)
        power += std::norm(virtual_channels.data()[channel * width * adc + cell]);
      if (power > peak_power) {
        peak = cell;
        peak_power = power;
      }
    }
    const Index beat = peak % adc;
    const Index signed_beat = beat < (adc + 1) / 2 ? beat : beat - adc;
    const Index doppler_bin = peak / adc - width / 2;
    constexpr double light = 299792458.0;
    std::cout << std::setprecision(10) << peak / adc << ' ' << beat << ' '
              << -light * signed_beat * rate / (2 * slope * adc) << ' '
              << -light * doppler_bin / (2 * carrier * pri * chirps) << '\n';
    for (Index channel = 0; channel < tx * rx; ++channel) {
      const Sample value = virtual_channels.data()[channel * width * adc + peak];
      std::cout << value.real() << ' ' << value.imag() << '\n';
    }
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("usage: ddm_replay descriptor iq.c64 codes.c64");
    replay(argv[1], argv[2], argv[3]);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
