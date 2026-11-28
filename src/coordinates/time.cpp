// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <curf/coordinates/math.hpp>
#include <curf/coordinates/time.hpp>
#include <curf/core/status.hpp>
namespace curf {
  namespace {
    // Fractional cycles of a * b; fails when the product overflows.
    bool product_fraction(double a, double b, double& out) noexcept {
      const double high = a * b;
      if (!std::isfinite(high)) return false;

      out = reduced_product(a, b);
      return std::isfinite(out);
    }

    // Fractional cycles of fraction_hz * (time - origin) for a frequency below
    // 1 Hz. Writing fraction_hz = M / 2^shift with integer M = mantissa * 2^53,
    // the cycles are M * delta_ns / (1e9 * 2^shift), whose remainder is exact
    // in 128-bit integers.
    long double fractional_epoch(double fraction_hz, Epoch time, Epoch origin) noexcept {
      // The SDK host compiler has 128-bit integers. Public ABI types remain standard.
      __extension__ typedef __int128 WideInteger;
      const WideInteger delta_ns = static_cast<WideInteger>(time.gps_ns) - origin.gps_ns;
      if (fraction_hz == 0.0) return 0.0L;

      int exponent = 0;
      const double mantissa = std::frexp(fraction_hz, &exponent);
      const int shift = 53 - exponent;
      if (shift <= 90) {
        const WideInteger numerator = static_cast<WideInteger>(std::ldexp(mantissa, 53)) * delta_ns;
        const WideInteger denominator = static_cast<WideInteger>(1000000000) << shift;
        const WideInteger remainder = numerator % denominator;
        return static_cast<long double>(remainder) / static_cast<long double>(denominator);
      }

      // At these exponents the complete epoch term is below a quarter cycle.
      return static_cast<long double>(fraction_hz) *
             (static_cast<long double>(delta_ns) / 1000000000.0L);
    }

  }  // namespace
  Status validate(const PhaseReferenceStore& store) noexcept {
    if (store.clock_count < 0 || store.phase_count < 0 ||
        (store.clock_count != 0 && store.clocks == nullptr) ||
        (store.phase_count != 0 && store.phases == nullptr))
      return failure(StatusCode::invalid_argument, "invalid phase reference store");

    for (std::int32_t i = 0; i < store.clock_count; ++i) {
      if (store.clocks[i].reserved != 0)
        return failure(StatusCode::invalid_argument, "clock reserved bits must be zero");
      for (std::int32_t j = 0; j < i; ++j)
        if (store.clocks[i].id == store.clocks[j].id)
          return failure(StatusCode::invalid_argument, "duplicate clock ID");
    }

    for (std::int32_t i = 0; i < store.phase_count; ++i) {
      if (!std::isfinite(store.phases[i].phase_cycles))
        return failure(StatusCode::invalid_argument, "nonfinite phase origin");

      bool clock_found = false;
      for (std::int32_t j = 0; j < store.clock_count; ++j)
        clock_found = clock_found || store.clocks[j].id == store.phases[i].clock_id;
      if (!clock_found) return failure(StatusCode::invalid_argument, "unknown phase clock ID");

      for (std::int32_t j = 0; j < i; ++j)
        if (store.phases[i].id == store.phases[j].id)
          return failure(StatusCode::invalid_argument, "duplicate phase ID");
    }
    return success();
  }

  Status oscillator_fraction(const PhaseReference& reference,
                             Epoch epoch,
                             double offset_s,
                             double frequency_hz,
                             double& out_cycles) noexcept {
    if (!std::isfinite(reference.phase_cycles) || !std::isfinite(offset_s) ||
        !std::isfinite(frequency_hz) || frequency_hz < 0.0 || frequency_hz > 1.0e12)
      return failure(StatusCode::invalid_argument, "invalid ideal oscillator input");

    // Split the frequency into whole hertz and a sub-hertz remainder. The whole
    // part's epoch phase only needs the elapsed nanoseconds modulo one second.
    constexpr std::int64_t ns_per_second = 1000000000;
    const auto integer_hz = static_cast<std::int64_t>(std::floor(frequency_hz));
    const std::int64_t ns_mod =
        (epoch.gps_ns % ns_per_second) - (reference.origin.gps_ns % ns_per_second);
    const std::int64_t residue = (ns_mod * (integer_hz % ns_per_second)) % ns_per_second;
    const long double epoch_fraction =
        fractional_epoch(frequency_hz - static_cast<double>(integer_hz), epoch, reference.origin);

    double offset_fraction = 0.0;
    if (!product_fraction(frequency_hz, offset_s, offset_fraction))
      return failure(StatusCode::invalid_argument, "oscillator time product overflow");

    const long double fraction = std::remainder(reference.phase_cycles, 1.0) +
                                 static_cast<long double>(residue) / ns_per_second +
                                 epoch_fraction + offset_fraction;
    out_cycles = static_cast<double>(std::remainder(fraction, 1.0L));
    return success();
  }

  Status mixer_fraction(const PhaseReference& tx,
                        const PhaseReference& rx,
                        Epoch epoch,
                        double offset_s,
                        double delay_s,
                        double frequency_hz,
                        double& out_cycles) noexcept {
    if (!std::isfinite(delay_s))
      return failure(StatusCode::invalid_argument, "invalid propagation delay");

    double tx_fraction = 0.0, rx_fraction = 0.0, delay_fraction = 0.0;
    Status status = oscillator_fraction(tx, epoch, offset_s, frequency_hz, tx_fraction);
    if (!is_ok(status)) return status;
    status = oscillator_fraction(rx, epoch, offset_s, frequency_hz, rx_fraction);
    if (!is_ok(status)) return status;
    if (!product_fraction(frequency_hz, delay_s, delay_fraction))
      return failure(StatusCode::invalid_argument, "delay product overflow");

    out_cycles = std::remainder(tx_fraction - rx_fraction - delay_fraction, 1.0);
    return success();
  }

}  // namespace curf
