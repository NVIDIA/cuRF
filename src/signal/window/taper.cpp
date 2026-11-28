// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief FP64 window weights and gains, computed on the host at setup.
 *
 * Named families delegate to the imported processing window generator with
 * normalization disabled; custom copies its coefficients without rescaling.
 * Stages compute them once at setup and apply them on the GPU per block.
 */
#include <curf/signal/window.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <curf/coordinates/math.hpp>
#include <curf/signal/taper.hpp>
#include <curf_internal/processing_status.hpp>
#include <limits>
#include <new>
#include <vector>

namespace curf::radio {
  namespace {
    curf_window_spec window_spec(const Taper& taper) {
      curf_window_spec spec = CURF_WINDOW_DEFAULTS;
      spec.normalization = CURF_WINDOW_NORMALIZATION_NONE;
      switch (taper.family) {
        case TaperFamily::hann:
          spec.type = CURF_WINDOW_HANN;
          break;
        case TaperFamily::hamming:
          spec.type = CURF_WINDOW_HAMMING;
          break;
        case TaperFamily::blackman:
          spec.type = CURF_WINDOW_BLACKMAN;
          break;
        case TaperFamily::blackman_harris:
          spec.type = CURF_WINDOW_BLACKMAN_HARRIS;
          break;
        case TaperFamily::taylor:
          spec.type = CURF_WINDOW_TAYLOR;
          spec.taylor_nbar = taper.nbar;
          spec.sidelobe_attenuation_db = taper.sidelobe_db;
          break;
        case TaperFamily::chebyshev:
          spec.type = CURF_WINDOW_CHEBYSHEV;
          spec.sidelobe_attenuation_db = taper.sidelobe_db;
          break;
        case TaperFamily::kaiser:
          spec.type = CURF_WINDOW_KAISER;
          spec.has_kaiser_beta = 1;
          spec.kaiser_beta = taper.beta;
          break;
        default:
          spec.type = CURF_WINDOW_NONE;
          break;
      }
      return spec;
    }
  }  // namespace

  Status taper_weights(const Taper& taper,
                       std::span<double> weights,
                       TaperRecord* record) noexcept {
    Status status = check_taper(taper);
    if (!is_ok(status)) return status;
    try {
      const std::size_t n = weights.size();
      if (taper.family == TaperFamily::custom) {
        if (taper.coefficients->size() != n)
          return invalid("taper custom coefficient count differs from the window length");
        std::copy(taper.coefficients->begin(), taper.coefficients->end(), weights.begin());
      } else if (n != 0) {
        if (n > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
          return invalid("taper length exceeds the processing tensor domain");
        auto length = static_cast<std::int64_t>(n);
        DLTensor output{weights.data(), {kDLCPU, 0}, 1, {kDLFloat, 64, 1}, &length, nullptr, 0};
        const auto spec = window_spec(taper);
        status = internal::processing_status(curf_generate_window_host(&output, &spec, nullptr),
                                             "taper coefficient generation failed");
        if (!is_ok(status)) return status;
      }
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "taper setup allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "taper setup failed");
    }

    double sum = 0, sum_correction = 0, squares = 0, squares_correction = 0, peak = 0;
    for (double value : weights) {
      if (!std::isfinite(value))
        return invalid("taper weights are not finite for these parameters");
      compensated(value, sum, sum_correction);
      compensated(value * value, squares, squares_correction);
      peak = std::max(peak, std::abs(value));
    }
    if (record) {
      TaperRecord value{};
      value.family = taper.family;
      value.nbar = taper.nbar;
      value.sidelobe_db = taper.sidelobe_db;
      value.beta = taper.beta;
      const auto n = static_cast<double>(weights.size());
      value.coherent_gain = weights.empty() ? 0 : sum / n;
      // N sum(w^2) / sum(w)^2 is undefined when the weights sum to zero.
      value.enbw_bins = std::nan("");
      if (sum != 0 &&
          (!(sum * sum > 0) || !std::isfinite(sum * sum) || !std::isfinite(n * squares))) {
        // Imported raw Kaiser windows can be finite but tiny (e.g. N=2,
        // beta=700). Record their scale-invariant ENBW without squaring that
        // absolute scale. This also handles large finite custom coefficients.
        double scaled_sum = 0, scaled_squares = 0, sum_carry = 0, squares_carry = 0;
        for (double coefficient : weights) {
          const double relative = coefficient / peak;
          compensated(relative, scaled_sum, sum_carry);
          compensated(relative * relative, scaled_squares, squares_carry);
        }
        value.coherent_gain = peak * (scaled_sum / n);
        value.enbw_bins =
            scaled_sum == 0 ? std::nan("") : n * scaled_squares / (scaled_sum * scaled_sum);
      } else if (sum != 0)
        value.enbw_bins = n * squares / (sum * sum);
      if (!std::isfinite(value.coherent_gain) ||
          (!std::isfinite(value.enbw_bins) &&
           !(value.coherent_gain == 0 && std::isnan(value.enbw_bins))))
        return invalid("taper gains are not finite for these parameters");
      *record = value;
    }
    return success();
  }

  Status check_taper(const Taper& taper) noexcept {
    const TaperFamily family = taper.family;
    if (family == TaperFamily::unreported || family > TaperFamily::custom)
      return invalid("taper family is unknown");
    if (family == TaperFamily::custom) {
      if (!taper.coefficients || taper.coefficients->empty())
        return invalid("taper custom coefficients are missing");
      bool nonzero = false;
      for (double value : *taper.coefficients) {
        if (!std::isfinite(value)) return invalid("taper custom coefficients must be finite");
        nonzero = nonzero || value != 0;
      }
      if (!nonzero) return invalid("taper custom coefficients are all zero");
    } else if (taper.coefficients)
      return invalid("taper coefficients belong to custom only");
    const bool taylor = family == TaperFamily::taylor;
    if (taylor ? taper.nbar < 1 || taper.nbar > kMaxTaperNbar : taper.nbar != 0)
      return invalid("taper nbar must be 1 to 1000 for taylor and absent otherwise");
    if (taylor || family == TaperFamily::chebyshev) {
      if (!(taper.sidelobe_db > 0) || !std::isfinite(taper.sidelobe_db))
        return invalid("taper sidelobe_db must be positive and finite");
    } else if (taper.sidelobe_db != 0)
      return invalid("taper sidelobe_db belongs to taylor and chebyshev only");
    if (family == TaperFamily::kaiser) {
      if (!(taper.beta >= 0) || !(taper.beta <= kMaxTaperBeta))
        return invalid("taper beta must be 0 to 700");
    } else if (taper.beta != 0)
      return invalid("taper beta belongs to kaiser only");
    return success();
  }

  bool taper_family(std::string_view name, TaperFamily& out) noexcept {
    for (auto family = TaperFamily::none; family <= TaperFamily::custom;
         family = static_cast<TaperFamily>(static_cast<std::uint8_t>(family) + 1))
      if (taper_family_name(family) == name) {
        out = family;
        return true;
      }
    return false;
  }

  Status check_taper_length(const Taper& taper,
                            std::size_t length,
                            const char* context,
                            std::span<char> message) noexcept {
    if (taper.family != TaperFamily::custom || !taper.coefficients ||
        taper.coefficients->size() == length)
      return success();
    if (message.empty()) return invalid("custom window coefficient count differs");
    std::snprintf(message.data(),
                  message.size(),
                  "%s: the custom window has %zu coefficients; it needs %zu",
                  context,
                  taper.coefficients->size(),
                  length);
    return invalid(message.data());
  }
}  // namespace curf::radio
