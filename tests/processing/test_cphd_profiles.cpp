// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>

#include <array>
#include <complex>
#include <cstdint>
#include <exception>
#include <filesystem>  // NOLINT(build/c++17): standalone C++20 test.
#include <iostream>
#include <string>
#include <vector>

#include "curf/io/cphd.hpp"
#include "curf/io/cphd_device.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace cp = curf::io::cphd;
using curf_test::require;

/** @brief Compare all formats against independently packed extrema, never another decoder. */
template <typename T>
void check_profile(const std::filesystem::path& path, int width, bool toa, int sign) {
  cp::File file(path);
  require(
      static_cast<int>(file.metadata().sample_format) == width &&
          file.metadata().sample_domain == (toa ? cp::SampleDomain::toa : cp::SampleDomain::fx) &&
          file.metadata().fourier_sign == sign,
      "Native encoding/domain/sign was lost");
  curf_test::Stream stream;
  curf_test::Buffer<std::complex<T>> device(12);
  auto gpu = curf_test::matrix(device, 3, 3, 4, 1);
  std::vector<std::complex<T>> host(12, {42, -17});
  auto cpu = curf::make_tensor_descriptor(host.data(),
                                          std::array<std::int64_t, 2>{3, 3},
                                          std::array<std::int64_t, 2>{4, 1},
                                          DLDevice{kDLCPU, 0});
  for (int channel = 0; channel < 2; ++channel) {
    cp::read_signal_host<T>(file, cpu.dl_tensor(), channel, 0, 3);
    cp::read_signal_device<T>(file, gpu.dl_tensor(), channel, 0, 3, stream.value);
    curf_test::check(cudaStreamSynchronize(stream.value));
    for (int row = 0; row < 3; ++row) {
      const T scale = static_cast<T>(std::array<double, 3>{0.5, 2, -1}[row]);
      for (int column = 0; column < 3; ++column) {
        const int limit = width == 4 ? 32768 : 128;
        const T real = width == 8 ? static_cast<T>(10 * channel + row + column / 4.0)
                                  : static_cast<T>(-limit + 10 * channel + row + column);
        const T imag = width == 8 ? static_cast<T>(-10 * channel - row - column / 2.0)
                                  : static_cast<T>(limit - 1 - 10 * channel - row - column);
        const std::complex<T> expected{real * scale, imag * scale};
        require(host[row * 4 + column] == expected && device.data[row * 4 + column] == expected,
                "Host/device decode disagrees with independent stored extrema and scales");
      }
      require(host[row * 4 + 3] == std::complex<T>{42, -17}, "Host padding changed");
    }
    require(file.stored_signal_bytes(channel, 3) == static_cast<std::uint64_t>(9 * width),
            "Stored signal byte query ignored encoding");
  }
}

int main(int argc, char** argv) {
  try {
    require(argc == 2, "Supply fixture directory");
    for (const auto& format : {std::pair{"CF8", 8}, {"CI4", 4}, {"CI2", 2}})
      for (bool toa : {false, true})
        for (int sign : {-1, 1}) {
          const auto name = std::string("matrix_") + format.first + (toa ? "_TOA_" : "_FX_") +
                            std::to_string(sign) + ".cphd";
          check_profile<float>(std::filesystem::path(argv[1]) / name, format.second, toa, sign);
          check_profile<double>(std::filesystem::path(argv[1]) / name, format.second, toa, sign);
        }
    std::cout << "24 CPHD format/domain/sign/precision profiles passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
