// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Amplitude windows (tapers) shared by the processing stages: the FP64
 *        weights and their checks. The configuration schema and reader are in
 *        taper_schema.hpp.
 *
 * Families: none, rectangular, hann, hamming, blackman, blackman_harris, taylor (nbar,
 * sidelobe_db), chebyshev (sidelobe_db), kaiser (beta) or custom (coefficients). Named families
 * use the processing window generator with normalization NONE, including its floating-point
 * endpoint values. Custom applies its coefficients as given; no weights are gain-normalized.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/signal/data.hpp>
#include <curf/signal/taper_export.hpp>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace curf::radio {
  /**
   * Largest Taylor nbar. The limits keep setup bounded and finite: Taylor costs
   * O(nbar^2 + N nbar).
   */
  inline constexpr std::int32_t kMaxTaperNbar = 1000;
  /** Largest Kaiser beta; I0(beta) overflows a double just above beta = 713. */
  inline constexpr double kMaxTaperBeta = 700;

  /** An amplitude window over N samples and its parameters: nbar (1 to 1000)
   * and sidelobe_db (> 0) for taylor, sidelobe_db (> 0) for chebyshev, beta
   * (0 to 700) for kaiser, and zero for every other family. The named families
   * are symmetric and follow scipy.signal.windows with sym=True: taylor is
   * peak-normalized (norm=True), chebyshev is the Dolph-Chebyshev window built
   * in the frequency domain and normalized to a peak of one, and none and
   * rectangular are all ones; one sample is [1] for each of them. custom is
   * its N coefficients, finite and not all zero, applied as given; every other
   * family has none. The window's gain is not normalized.
   */
  struct Taper {
    TaperFamily family = TaperFamily::none;
    std::int32_t nbar = 0;
    double sidelobe_db = 0, beta = 0;
    std::shared_ptr<const std::vector<double>> coefficients{};
  };

  /** Refuses an unreported or unknown family and parameters outside its domain,
   * including custom coefficients that are missing, not finite or all zero, and
   * parameters set for a family that has none, with invalid_argument.
   */
  CURF_RADIO_EXPORT Status check_taper(const Taper& taper) noexcept;

  /** Parses a configuration family name; false for an unknown name. */
  CURF_RADIO_EXPORT bool taper_family(std::string_view name, TaperFamily& out) noexcept;

  /** Host FP64 weights of a taper over weights.size() samples and, when record
   * is given, its family, parameters and gains (see TaperRecord). Refuses an
   * unreported or unknown family, parameters outside the family's domain and
   * weights that are not finite, such as a Kaiser beta whose Bessel value
   * overflows, and custom coefficients whose count is not weights.size(), with
   * invalid_argument; allocation failure returns out_of_memory. weights may be
   * partly written on failure; record is written only on success. Chebyshev
   * costs O(N^2) host time; the others O(N).
   */
  CURF_RADIO_EXPORT Status taper_weights(const Taper& taper,
                                         std::span<double> weights,
                                         TaperRecord* record = nullptr) noexcept;

  /** Success unless taper is custom with a coefficient count other than length. Then
   * message receives "<context>: the custom window has C coefficients; it needs <length>",
   * truncated to its size, and the returned invalid_argument status points at it, so
   * message must outlive the status. context names the stage, the key and what the length
   * counts.
   */
  CURF_RADIO_EXPORT Status check_taper_length(const Taper& taper,
                                              std::size_t length,
                                              const char* context,
                                              std::span<char> message) noexcept;
}  // namespace curf::radio
