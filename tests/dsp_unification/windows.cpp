// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <curf/signal/window.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <curf/signal/taper.hpp>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
  using namespace curf;

  void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
  }

  void named_windows() {
    constexpr std::array families{
        std::pair{TaperFamily::none, CURF_WINDOW_NONE},
        std::pair{TaperFamily::rectangular, CURF_WINDOW_NONE},
        std::pair{TaperFamily::hann, CURF_WINDOW_HANN},
        std::pair{TaperFamily::hamming, CURF_WINDOW_HAMMING},
        std::pair{TaperFamily::blackman, CURF_WINDOW_BLACKMAN},
        std::pair{TaperFamily::blackman_harris, CURF_WINDOW_BLACKMAN_HARRIS},
        std::pair{TaperFamily::taylor, CURF_WINDOW_TAYLOR},
        std::pair{TaperFamily::chebyshev, CURF_WINDOW_CHEBYSHEV},
        std::pair{TaperFamily::kaiser, CURF_WINDOW_KAISER}};
    for (const auto& [native, imported] : families) {
      for (const std::int64_t length : {1, 2, 3, 4, 5, 16, 17, 64, 65, 1000}) {
        for (const double parameter : {0.0, 6.0, 700.0}) {
          if (native != TaperFamily::kaiser && parameter != 0) continue;
          radio::Taper taper{native};
          curf_window_spec spec = CURF_WINDOW_DEFAULTS;
          spec.type = imported;
          spec.normalization = CURF_WINDOW_NORMALIZATION_NONE;
          if (native == TaperFamily::taylor) {
            taper.nbar = spec.taylor_nbar = 4;
            taper.sidelobe_db = spec.sidelobe_attenuation_db = 35;
          } else if (native == TaperFamily::chebyshev) {
            taper.sidelobe_db = spec.sidelobe_attenuation_db = 60;
          } else if (native == TaperFamily::kaiser) {
            taper.beta = spec.kaiser_beta = parameter;
            spec.has_kaiser_beta = 1;
          }
          // Strided canonical output also checks the native dense adapter against
          // a different descriptor layout, including untouched guard coefficients.
          std::vector<double> expected(static_cast<std::size_t>(length) * 2, -123);
          auto size = length;
          std::int64_t stride = 2;
          DLTensor output{expected.data(), {kDLCPU, 0}, 1, {kDLFloat, 64, 1}, &size, &stride, 0};
          require(curf_generate_window_host(&output, &spec, nullptr) == CURF_SUCCESS,
                  "canonical raw window");
          std::vector<double> actual(static_cast<std::size_t>(length));
          TaperRecord record{};
          const auto status = radio::taper_weights(taper, actual, &record);
          if (!is_ok(status))
            std::fprintf(stderr,
                         "family=%u length=%lld parameter=%g: %s\n",
                         static_cast<unsigned>(native),
                         static_cast<long long>(length),
                         parameter,
                         status.message);
          require(is_ok(status), "native window adapter");
          long double sum = 0, squares = 0;
          for (std::int64_t i = 0; i < length; ++i) {
            if (actual[i] != expected[2 * i])
              std::fprintf(stderr,
                           "family=%u length=%lld sample=%lld native=%.17g imported=%.17g\n",
                           static_cast<unsigned>(native),
                           static_cast<long long>(length),
                           static_cast<long long>(i),
                           actual[i],
                           expected[2 * i]);
            require(actual[i] == expected[2 * i], "window API mismatch");
            require(expected[2 * i + 1] == -123, "strided window guard overwritten");
            sum += actual[i];
            squares += static_cast<long double>(actual[i]) * actual[i];
          }
          require(record.family == native, "native family metadata lost");
          require(std::abs(record.coherent_gain - sum / length) <= 5e-15L,
                  "coherent gain does not describe emitted coefficients");
          if (sum != 0) {
            const long double enbw = length * squares / (sum * sum);
            require(std::abs(record.enbw_bins - enbw) <= 5e-15L * std::max(1.0L, enbw),
                    "ENBW does not describe emitted coefficients");
          }
          // Coherent-gain normalization belongs to the imported request, not
          // the native wrapper. Degenerate zero-mean windows must fail explicitly.
          spec.normalization = CURF_WINDOW_NORMALIZATION_COHERENT_GAIN;
          const auto normalized = curf_generate_window_host(&output, &spec, nullptr);
          if (sum == 0) {
            require(normalized == CURF_ERROR_INVALID_ARGUMENT, "zero mean was normalized");
          } else {
            require(normalized == CURF_SUCCESS, "canonical normalized window");
            long double mean = 0;
            for (std::int64_t i = 0; i < length; ++i) mean += expected[2 * i];
            require(std::abs(mean / length - 1) <= 5e-14L, "normalized window mean");
          }
        }
      }
    }
  }

  void native_policies() {
    radio::Taper custom{TaperFamily::custom};
    custom.coefficients = std::make_shared<const std::vector<double>>(
        std::initializer_list<double>{0.25, -1.5, 2, 0, 3.5});
    std::vector<double> weights(5);
    require(is_ok(radio::taper_weights(custom, weights)), "custom adapter");
    require(weights == *custom.coefficients, "custom scale or sign changed");
    TaperRecord empty{};
    require(is_ok(radio::taper_weights({TaperFamily::hann}, {}, &empty)), "native empty window");
    require(empty.coherent_gain == 0 && std::isnan(empty.enbw_bins), "empty gains");
    radio::Taper bad{TaperFamily::kaiser};
    bad.beta = std::numeric_limits<double>::infinity();
    require(!is_ok(radio::taper_weights(bad, weights)), "nonfinite beta admitted");

    std::vector<double> blackman(17);
    require(is_ok(radio::taper_weights({TaperFamily::blackman}, blackman)), "Blackman window");
    require(blackman.front() < 0 && blackman.front() >= -1e-15,
            "imported Blackman endpoint was clipped");
  }
}  // namespace

int main() {
  try {
    named_windows();
    native_policies();
    std::puts("DSP window contracts: PASS");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
