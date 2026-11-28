// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "curf/signal/ddm.hpp"
#include "curf/simulation/radio/phase_codes.hpp"
#include "curf/tensor.hpp"

namespace {
  void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
  }
}  // namespace

int main() {
  using namespace curf;
  using radio::PhaseCodeFamily;
  try {
    constexpr std::int64_t roots[]{0, 1, -3, 5, -2029, INT64_MIN, INT64_MIN + 1, INT64_MAX};
    for (std::int64_t length : {1, 2, 3, 4, 5, 8, 13, 16, 127, 128}) {
      for (const std::int64_t root : roots) {
        std::vector<c128> radio_chips;
        const Status status = radio::generate_phase_code_chips(PhaseCodeFamily::zadoff_chu,
                                                               length,
                                                               root,
                                                               4096,
                                                               radio_chips);
        if (length != 1 && std::gcd(root % length, length) != 1) {
          require(status.code == StatusCode::invalid_argument && radio_chips.empty(),
                  "Radio setup accepted a non-coprime root");
          continue;
        }
        require(is_ok(status), "Radio setup refused a valid Zadoff-Chu code");
        const bool shared_root = length >= 2 && root >= 1 && root < length;
        std::vector<std::complex<double>> sdk_chips;
        if (shared_root) {
          sdk_chips.resize(length);
          const auto view = make_tensor_descriptor(sdk_chips.data(),
                                                   std::array<std::int64_t, 2>{1, length},
                                                   DLDevice{kDLCPU, 0});
          signal::generate_zadoff_chu_codes<double>(std::span(&root, 1),
                                                    view.dl_tensor(),
                                                    signal::host_execution{});
        }
        for (std::int64_t k = 0; k < length; ++k) {
          const __int128 modulus = 2 * length;
          const __int128 numerator = static_cast<__int128>(root) * k * (k + length % 2);
          const __int128 residue = (numerator % modulus + modulus) % modulus;
          const long double phase =
              -std::numbers::pi_v<long double> * static_cast<long double>(residue) / length;
          const std::complex<double> expected(std::cos(phase), std::sin(phase));
          const std::complex<double> radio(radio_chips[k].real(), radio_chips[k].imag());
          require(std::abs(radio - expected) < 2e-15, "Zadoff-Chu modular phase differs");
          if (shared_root) {
            const std::complex<double> actual = sdk_chips[k];
            require(std::bit_cast<std::uint64_t>(actual.real()) ==
                            std::bit_cast<std::uint64_t>(radio.real()) &&
                        std::bit_cast<std::uint64_t>(actual.imag()) ==
                            std::bit_cast<std::uint64_t>(radio.imag()),
                    "Radio and SDK chips differ at the bit level");
          }
        }
      }
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
