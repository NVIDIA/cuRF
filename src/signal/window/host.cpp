// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "signal/window/host.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "curf/error.hpp"
#include "signal/window/math.hpp"

namespace curf::detail {
  inline constexpr double kPi = std::numbers::pi_v<double>;

  namespace {

    /// @brief Evaluate raw or relative-peak Kaiser samples without overflowing the Bessel ratio.
    std::vector<double> kaiser_window(int64_t n, double beta, bool normalized) {
      std::vector<double> w(n, 1.0);
      if (n == 1) {
        return w;
      }
      for (int64_t k = 0; k < n; ++k)
        w[k] = simple_window_value(CURF_WINDOW_KAISER, n, k, beta, 0.0, normalized);
      return w;
    }

    // Dolph-Chebyshev window with the given sidelobe attenuation (positive dB),
    // via the standard frequency-sampling construction (as in
    // scipy.signal.windows.chebwin).

    /// @brief Construct an equiripple window through its frequency-domain polynomial and direct
    /// sum.
    std::vector<double> chebyshev_window(int64_t n, double atten_db) {
      if (!(atten_db > 0.0)) {
        throw std::invalid_argument(
            "WindowSpec: sidelobe_attenuation_db must be > 0 for the chebyshev "
            "window");
      }
      if (n == 1) {
        return {1.0};
      }
      const auto order = static_cast<double>(n - 1);
      const double ripple_ratio = std::pow(10.0, atten_db / 20.0);
      const double beta = std::cosh(std::acosh(ripple_ratio) / order);

      // Chebyshev polynomial T_order evaluated at beta*cos(pi*k/n).
      std::vector<double> p(n);
      for (int64_t k = 0; k < n; ++k) {
        const double x = beta * std::cos(kPi * static_cast<double>(k) / static_cast<double>(n));
        if (x > 1.0) {
          p[k] = std::cosh(order * std::acosh(x));
        } else if (x < -1.0) {
          const double c = std::cosh(order * std::acosh(-x));
          p[k] = ((n - 1) % 2 == 0) ? c : -c;
        } else {
          p[k] = std::cos(order * std::acos(x));
        }
      }

      // Symmetric inverse DFT with a (n-1)/2 sample shift: the imaginary parts
      // of the even-symmetric spectrum cancel, and the half-integer shift for
      // even n centers the peak between the two middle samples. Matches
      // scipy.signal.windows.chebwin for both parities.
      std::vector<double> w(n, 0.0);
      const double center = static_cast<double>(n - 1) / 2.0;
      for (int64_t k = 0; k < n; ++k) {
        double v = 0.0;
        for (int64_t j = 0; j < n; ++j) {
          v += p[j] * std::cos(2.0 * kPi * static_cast<double>(j) *
                               (static_cast<double>(k) - center) / static_cast<double>(n));
        }
        w[k] = v;
      }

      // Normalize to unit peak.
      const double peak = *std::max_element(w.begin(), w.end());
      for (double& v : w) {
        v /= peak;
      }
      return w;
    }

    // Taylor window (as in scipy.signal.windows.taylor): nbar nearly-constant
    // sidelobes at -atten_db dB.

    /// @brief Construct Taylor sidelobe coefficients and normalize the continuous central peak.
    std::vector<double> taylor_window(int64_t n, double atten_db, int nbar) {
      if (!(atten_db > 0.0)) {
        throw std::invalid_argument(
            "WindowSpec: sidelobe_attenuation_db must be > 0 for the taylor "
            "window");
      }
      if (nbar < 1) {
        throw std::invalid_argument("WindowSpec: taylor_nbar must be >= 1");
      }
      if (n == 1) {
        return {1.0};
      }
      const double b = std::pow(10.0, atten_db / 20.0);
      const double a = std::acosh(b) / kPi;
      const double s2 =
          static_cast<double>(nbar) * static_cast<double>(nbar) /
          (a * a + (static_cast<double>(nbar) - 0.5) * (static_cast<double>(nbar) - 0.5));

      std::vector<double> fm(static_cast<size_t>(nbar) - 1, 0.0);
      for (int mi = 1; mi <= nbar - 1; ++mi) {
        const auto m = static_cast<double>(mi);
        double numerator = 1.0;
        double denominator = 1.0;
        for (int i = 1; i <= nbar - 1; ++i) {
          const auto di = static_cast<double>(i);
          numerator *= 1.0 - (m * m) / (s2 * (a * a + (di - 0.5) * (di - 0.5)));
          if (i != mi) {
            denominator *= 1.0 - (m * m) / (di * di);
          }
        }
        // F_m carries the (-1)^(m+1) alternation: positive for odd m.
        const double sign = (mi % 2 == 1) ? 1.0 : -1.0;
        fm[static_cast<size_t>(mi) - 1] = sign * numerator / (2.0 * denominator);
      }

      std::vector<double> w(n, 1.0);
      for (int64_t k = 0; k < n; ++k) {
        const double xi =
            (static_cast<double>(k) - static_cast<double>(n) / 2.0 + 0.5) / static_cast<double>(n);
        double v = 1.0;
        for (int mi = 1; mi <= nbar - 1; ++mi) {
          v += 2.0 * fm[static_cast<size_t>(mi) - 1] *
               std::cos(2.0 * kPi * static_cast<double>(mi) * xi);
        }
        w[k] = v;
      }

      // Normalize to unit peak (scipy's norm=True normalizes the center value).
      const double peak = 1.0 + 2.0 * std::accumulate(fm.begin(), fm.end(), 0.0);
      for (double& v : w) {
        v /= peak;
      }
      return w;
    }

    // Adapted from operators/common/radar_common/dsp/window.cpp; mathematical implementation only.
    enum class WindowType {
      kNone,
      kHann,
      kHamming,
      kBlackman,
      kBlackmanHarris,
      kKaiser,
      kChebyshev,
      kTaylor,
      kFlatTop,
      kTukey
    };

    struct WindowSpec {
      WindowType type = WindowType::kNone;
      double sidelobe_attenuation_db = 30;
      std::optional<double> kaiser_beta;
      int taylor_nbar = 4;
      double tukey_alpha = 0.5;
      bool coherent_gain_normalization = true;
    };

  }  // namespace

  /// @brief Evaluate the selected window and apply any requested coherent gain.
  static std::vector<double> generate_window(const WindowSpec& spec, int64_t length) {
    if (length < 1) {
      throw std::invalid_argument("generate_window: length must be >= 1");
    }
    const auto type = static_cast<std::uint32_t>(spec.type) + 1;
    if (length == 1 || spec.type == WindowType::kNone) return std::vector<double>(length, 1.0);

    std::vector<double> w;
    const double cosine_constant = cosine_window(type).coefficients[0];
    switch (spec.type) {
      case WindowType::kHann:
      case WindowType::kHamming:
      case WindowType::kBlackman:
      case WindowType::kBlackmanHarris:
      case WindowType::kFlatTop:
      case WindowType::kTukey:
        w.resize(length);
        for (std::int64_t i = 0; i < length; ++i)
          w[i] = simple_window_value(type, length, i, 0, spec.tukey_alpha);
        break;
      case WindowType::kKaiser: {
        const double beta = spec.kaiser_beta.has_value()
                                ? *spec.kaiser_beta
                                : kaiser_beta_from_attenuation(spec.sidelobe_attenuation_db);
        w = kaiser_window(length, beta, spec.coherent_gain_normalization);
        break;
      }
      case WindowType::kChebyshev:
        w = chebyshev_window(length, spec.sidelobe_attenuation_db);
        break;
      case WindowType::kTaylor:
        w = taylor_window(length, spec.sidelobe_attenuation_db, spec.taylor_nbar);
        break;
      default:
        throw std::invalid_argument("Unknown window family");
    }

    if (spec.coherent_gain_normalization) {
      const double mean = cosine_constant ? cosine_window_mean(type, length)
                                          : std::accumulate(w.begin(), w.end(), 0.0) / length;
      if (!std::isfinite(mean) || mean == 0.0) {
        throw std::invalid_argument(
            "WindowSpec: window mean is zero; cannot apply coherent-gain "
            "normalization");
      }
      for (double& v : w) {
        v /= mean;
      }
    }
    return w;
  }

  /// @brief Validate public controls and reject non-finite generated coefficients before
  /// publication.
  std::vector<double> window_values(const curf_window_spec* source, std::int64_t n) {
    const curf_window_spec defaults = CURF_WINDOW_DEFAULTS;
    const auto& spec = source ? *source : defaults;
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_window_spec_validate(&spec, &error);
    if (status != CURF_SUCCESS) {
      throw curf::Error(status, error);
    }
    WindowSpec private_spec;
    private_spec.type = static_cast<WindowType>(spec.type - 1);
    // Inactive C record payloads need not be initialized; copy only the selected family's controls.
    if (spec.type == CURF_WINDOW_KAISER && spec.has_kaiser_beta)
      private_spec.kaiser_beta = spec.kaiser_beta;
    else if (spec.type == CURF_WINDOW_KAISER || spec.type == CURF_WINDOW_CHEBYSHEV ||
             spec.type == CURF_WINDOW_TAYLOR)
      private_spec.sidelobe_attenuation_db = spec.sidelobe_attenuation_db;
    if (spec.type == CURF_WINDOW_TAYLOR) private_spec.taylor_nbar = spec.taylor_nbar;
    if (spec.type == CURF_WINDOW_TUKEY) private_spec.tukey_alpha = spec.tukey_alpha;
    private_spec.coherent_gain_normalization =
        spec.normalization == CURF_WINDOW_NORMALIZATION_COHERENT_GAIN;
    auto values = generate_window(private_spec, n);
    for (auto v : values) {
      if (!std::isfinite(v)) {
        throw std::invalid_argument(
            "Window parameters exceed finite coefficient generation domain");
      }
    }
    return values;
  }

}  // namespace curf::detail
