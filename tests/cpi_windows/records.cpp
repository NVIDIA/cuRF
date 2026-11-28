// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Host checks of the blackman and custom tapers and of their contract records.
 *
 * blackman matches 0.42 - 0.5 cos(2 pi n / (N-1)) + 0.08 cos(4 pi n / (N-1)) and has
 * coherent gain 0.42 (N-1) / N (both cosine sums over n = 0..N-1 are one for N >= 4).
 * custom applies its coefficients as given, its record carries gains computed from them,
 * and missing, non-finite, all-zero or wrong-length coefficients are refused. A pulse-array
 * block accepts blackman and custom records and refuses an unknown family or a custom
 * record with another family's parameter.
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <curf/contracts/validation.hpp>
#include <curf/signal/taper.hpp>
#include <limits>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

namespace {
  using namespace curf;
  using namespace curf::radio;

  int failures = 0;

  void check(bool condition, const std::string& message) {
    if (!condition) {
      std::fprintf(stderr, "FAIL: %s\n", message.c_str());
      ++failures;
    }
  }

  void refused(Status status, const char* expected, const std::string& label) {
    check(!is_ok(status) && status.message && std::strstr(status.message, expected),
          label + ": expected refusal containing \"" + expected + "\", got \"" +
              (status.message ? status.message : "success") + "\"");
  }

  Taper custom(std::vector<double> values) {
    Taper taper{TaperFamily::custom};
    taper.coefficients = std::make_shared<const std::vector<double>>(std::move(values));
    return taper;
  }

  // An empty host [1, 0, 4] c64 pulse array carrying the given range taper.
  PulseArrayBlock pulse_array(const TaperRecord& record) {
    PulseArrayBlock block{};
    block.header.contract = kPulseArrayBlockId;
    block.data = {nullptr, DType::c64, Device::host, 3, 0, -1, {1, 0, 4}};
    block.range_taper = record;
    return block;
  }

  Status validate_record(const TaperRecord& record) {
    return validate(pulse_array(record), ContractLocation::host_export);
  }

  void blackman() {
    for (const std::size_t n :
         {std::size_t{4}, std::size_t{5}, std::size_t{13}, std::size_t{64}, std::size_t{1000}}) {
      std::vector<double> w(n);
      TaperRecord record{};
      const Status status = taper_weights({TaperFamily::blackman}, w, &record);
      check(is_ok(status), "blackman weights N=" + std::to_string(n));
      check(std::all_of(w.begin(), w.end(), [](double weight) { return weight >= -1e-15; }),
            "blackman N=" + std::to_string(n) + " endpoints have only rounding residuals");
      double worst = 0;
      for (std::size_t i = 0; i < n; ++i) {
        const double theta = 2 * std::numbers::pi * double(i) / double(n - 1);
        const double expected = 0.42 - 0.5 * std::cos(theta) + 0.08 * std::cos(2 * theta);
        worst = std::max(worst, std::abs(w[i] - expected));
      }
      check(worst <= 1e-15,
            "blackman N=" + std::to_string(n) + " weight error " + std::to_string(worst));
      const double gain = 0.42 * double(n - 1) / double(n);
      check(record.family == TaperFamily::blackman && record.nbar == 0 && record.sidelobe_db == 0 &&
                record.beta == 0 && std::abs(record.coherent_gain - gain) <= 1e-14,
            "blackman N=" + std::to_string(n) + " record");
      check(is_ok(validate_record(record)), "blackman record validates");
    }
    std::vector<double> one(1);
    check(is_ok(taper_weights({TaperFamily::blackman}, one)) && one[0] == 1,
          "one-sample blackman is [1]");
    TaperFamily family{};
    check(taper_family("blackman", family) && family == TaperFamily::blackman &&
              taper_family_name(TaperFamily::blackman) == "blackman",
          "blackman name");
  }

  void custom_weights() {
    const std::vector<double> values = {0.25, -1.5, 2.0, 0.0, 3.5};
    std::vector<double> w(values.size());
    TaperRecord record{};
    check(is_ok(taper_weights(custom(values), w, &record)), "custom weights");
    check(w == values, "custom weights are applied as given");
    const double sum = 4.25, squares = 0.0625 + 2.25 + 4 + 12.25;
    check(record.family == TaperFamily::custom && record.nbar == 0 && record.sidelobe_db == 0 &&
              record.beta == 0 && record.coherent_gain == sum / 5 &&
              std::abs(record.enbw_bins - 5 * squares / (sum * sum)) <= 1e-15,
          "custom record gains");
    check(is_ok(validate_record(record)), "custom record validates");

    // Coefficients that sum to zero: coherent gain 0 and ENBW NaN, which the contract allows.
    std::vector<double> pair(2);
    TaperRecord zero_sum{};
    check(is_ok(taper_weights(custom({1, -1}), pair, &zero_sum)) && zero_sum.coherent_gain == 0 &&
              std::isnan(zero_sum.enbw_bins),
          "zero-sum custom record");
    check(is_ok(validate_record(zero_sum)), "zero-sum custom record validates");

    TaperFamily family{};
    check(taper_family("custom", family) && family == TaperFamily::custom &&
              taper_family_name(TaperFamily::custom) == "custom",
          "custom name");
  }

  void custom_refusals() {
    std::vector<double> w(3);
    Taper missing{TaperFamily::custom};
    refused(check_taper(missing), "taper custom coefficients are missing", "no coefficients");
    refused(check_taper(custom({})), "taper custom coefficients are missing", "empty list");
    refused(check_taper(custom({1, std::numeric_limits<double>::quiet_NaN(), 1})),
            "taper custom coefficients must be finite",
            "NaN coefficient");
    refused(check_taper(custom({1, std::numeric_limits<double>::infinity(), 1})),
            "taper custom coefficients must be finite",
            "infinite coefficient");
    refused(check_taper(custom({0, 0, 0})), "taper custom coefficients are all zero", "all zero");
    refused(taper_weights(custom({1, 2}), w),
            "taper custom coefficient count differs from the window length",
            "wrong length");
    Taper hann = custom({1, 2, 3});
    hann.family = TaperFamily::hann;
    refused(check_taper(hann), "taper coefficients belong to custom only", "hann coefficients");
    Taper with_beta = custom({1, 2, 3});
    with_beta.beta = 2;
    refused(check_taper(with_beta), "taper beta belongs to kaiser only", "custom beta");
    refused(check_taper({static_cast<TaperFamily>(static_cast<int>(TaperFamily::custom) + 1)}),
            "taper family is unknown",
            "family past custom");

    char message[192];
    const Status length = check_taper_length(custom({1, 2, 3}), 7, "test window", message);
    refused(length, "test window: the custom window has 3 coefficients; it needs 7", "length");
    check(is_ok(check_taper_length(custom({1, 2, 3}), 3, "test window", message)),
          "matching custom length");
    check(is_ok(check_taper_length({TaperFamily::hann}, 7, "test window", message)),
          "a named family has no coefficient count");
  }

  void contract() {
    check(is_ok(validate_record(TaperRecord{})), "unreported record validates");
    TaperRecord unknown{};
    unknown.family = static_cast<TaperFamily>(static_cast<int>(TaperFamily::custom) + 1);
    unknown.coherent_gain = 1;
    unknown.enbw_bins = 1;
    check(!is_ok(validate_record(unknown)), "a family past custom is refused");
    std::vector<double> w(3);
    TaperRecord record{};
    check(is_ok(taper_weights(custom({1, 2, 3}), w, &record)), "custom record");
    record.beta = 2;
    check(!is_ok(validate_record(record)), "a custom record with beta is refused");
    record.beta = 0;
    record.nbar = 4;
    check(!is_ok(validate_record(record)), "a custom record with nbar is refused");
    TaperRecord blackman{};
    check(is_ok(taper_weights({TaperFamily::blackman}, w, &blackman)), "blackman record");
    blackman.sidelobe_db = 30;
    check(!is_ok(validate_record(blackman)), "a blackman record with sidelobe_db is refused");
  }
}  // namespace

int main() {
  blackman();
  custom_weights();
  custom_refusals();
  contract();
  if (failures) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("taper records: PASS\n");
  return 0;
}
