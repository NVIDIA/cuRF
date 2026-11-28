// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <charconv>
#include <complex>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "curf/io/cphd.hpp"
#include "curf/tensor.hpp"

namespace {
  /** @brief Parse explicit example selections without changing the file's vector association. */
  std::int64_t integer(const char* text) {
    const std::string_view value(text);
    std::int64_t result = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc() || parsed.ptr != value.data() + value.size())
      throw std::invalid_argument("Expected an integer channel/first/count");
    return result;
  }
}  // namespace

/** @brief Inspect and decode a bounded subset; scientific sign/geometry conversions are explicit.
 */
int main(int argc, char** argv) {
  try {
    if (argc != 5) throw std::invalid_argument("Usage: curf_cphd_inspect PATH CHANNEL FIRST COUNT");
    curf::io::cphd::File file(argv[1]);
    const auto channel = integer(argv[2]), first = integer(argv[3]), count = integer(argv[4]);
    const auto bytes = file.stored_signal_bytes(channel, count);
    // Bound this demonstration's allocation; the library has no whole-collection loading policy.
    if (bytes > (64ULL << 20))
      throw std::invalid_argument("Choose at most 64 MiB of stored samples for this example");
    const auto samples = file.channel(channel).samples;
    std::vector<std::complex<float>> values(bytes / sizeof(std::complex<float>));
    const auto output = curf::make_tensor_descriptor(values.data(),
                                                     std::array<std::int64_t, 2>{count, samples},
                                                     DLDevice{kDLCPU, 0});
    curf::io::cphd::read_signal_host<float>(file, output.dl_tensor(), channel, first, count);
    std::cout << "CPHD " << file.metadata().version
              << " channel=" << file.channel(channel).identifier << " first=" << first
              << " vectors=" << count << " samples=" << samples
              << " SGN=" << file.metadata().fourier_sign << " AmpSF=" << file.metadata().has_amp_sf
              << " stored_bytes=" << bytes << '\n';
    if (!values.empty())
      std::cout << "first_sample=" << values.front() << " last_sample=" << values.back() << '\n';
    file.close();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
