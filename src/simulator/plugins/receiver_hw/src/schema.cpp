// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Parameter schemas of curf.receiver_hw.stc, .filter and .adc.
 */
#include "src/schema.hpp"

#include <cstdint>
#include <curf/simulator/config/params.hpp>
#include <iterator>
#include <limits>
#include <string_view>

namespace curf::receiver_hw {
  namespace {
    // A real with an inclusive lower bound of zero.
    constexpr ParamSchema nonnegative(ParamDimension dimension, std::string_view description) {
      return {.type = ParamType::real,
              .dimension = dimension,
              .description = param_string(description),
              .has_minimum = true,
              .minimum = real_value(0)};
    }

    // Real value greater than zero.
    constexpr ParamSchema positive(ParamDimension dimension, std::string_view description) {
      return {.type = ParamType::real,
              .dimension = dimension,
              .description = param_string(description),
              .has_minimum = true,
              .minimum = real_value(0.0),
              .exclusive_minimum = true};
    }

    // ---- curf.receiver_hw.stc ----

    constexpr ParamSchema kStcRange =
        positive(ParamDimension::length,
                 "Range at which the gain reaches one (no attenuation), m; greater than 0.");
    constexpr ParamSchema kStcExponent =
        positive(ParamDimension::none,
                 "Power-gain exponent: G = (R / range_m)^exponent; greater than 0 (default 4).");
    constexpr ParamSchema kStcCap =
        nonnegative(ParamDimension::none,
                    "Largest attenuation, dB: G is at least 10^(-max_attenuation_db / 10); "
                    "at least 0 (default 60).");
    constexpr ParamField kStcFields[] = {
        {.name = param_string("range_m"), .schema = &kStcRange, .required = true},
        {.name = param_string("exponent"),
         .schema = &kStcExponent,
         .has_default = true,
         .default_value = real_value(4)},
        {.name = param_string("max_attenuation_db"),
         .schema = &kStcCap,
         .has_default = true,
         .default_value = real_value(60)}};
    constexpr ParamSchema kStc{
        .type = ParamType::object,
        .description = param_string(
            "Fast time only, before receiver noise: sensitivity time control. Each sample at "
            "range R = c (t - t_tx) / 2 from its window's nominal transmission is scaled by "
            "sqrt(G), G = max(min(1, (R / range_m)^exponent), 10^(-max_attenuation_db / 10))."),
        .fields = kStcFields,
        .field_count = std::size(kStcFields)};

    // ---- curf.receiver_hw.filter ----

    constexpr Params kFilterFamilies[] = {string_value("butterworth"),
                                          string_value("chebyshev1"),
                                          string_value("bessel")};
    constexpr ParamSchema kFilterFamily{
        .type = ParamType::string,
        .description = param_string(
            "Analog low-pass prototype (scipy.signal analog=True): butterworth, chebyshev1 "
            "(cutoff is the ripple-band edge) or bessel (norm='mag', cutoff is the -3 dB point)."),
        .enum_values = kFilterFamilies,
        .enum_count = std::size(kFilterFamilies)};
    constexpr ParamSchema kFilterOrder{.type = ParamType::integer,
                                       .description = param_string("Filter order, 1 to 10."),
                                       .has_minimum = true,
                                       .has_maximum = true,
                                       .minimum = integer_value(1),
                                       .maximum = integer_value(10)};
    constexpr ParamSchema kFilterCutoff =
        positive(ParamDimension::frequency,
                 "Cutoff, Hz, 0 < cutoff < sample rate / 2; default 0.45 * sample rate.");
    constexpr ParamSchema kFilterRipple =
        positive(ParamDimension::none,
                 "Passband ripple, dB; chebyshev1 only, greater than 0, default 0.5.");
    constexpr ParamSchema kFilterCompensate{
        .type = ParamType::boolean,
        .description = param_string("Advance the output by the filter's group delay at DC.")};
    constexpr ParamField kFilterFields[] = {
        {.name = param_string("family"),
         .schema = &kFilterFamily,
         .has_default = true,
         .default_value = string_value("butterworth")},
        {.name = param_string("order"),
         .schema = &kFilterOrder,
         .has_default = true,
         .default_value = integer_value(5)},
        {.name = param_string("cutoff_hz"), .schema = &kFilterCutoff},
        {.name = param_string("ripple_db"), .schema = &kFilterRipple},
        {.name = param_string("compensate_delay"),
         .schema = &kFilterCompensate,
         .has_default = true,
         .default_value = boolean_value(true)}};
    constexpr ParamSchema kFilter{
        .type = ParamType::object,
        .description = param_string(
            "Time domains, before the ADC: analog receiver filter H(f) = H_a(j 2 pi f) / "
            "H_a(0) * exp(+j 2 pi f tau0) on [-fs/2, fs/2), the same real filter on I and Q. "
            "Each window is filtered as if zero outside it; the filter sets the receiver "
            "noise bandwidth."),
        .fields = kFilterFields,
        .field_count = std::size(kFilterFields)};

    // ---- curf.receiver_hw.adc ----

    constexpr ParamSchema kAdcBits{.type = ParamType::integer,
                                   .description = param_string("Bits per quadrature, 2 to 24."),
                                   .has_minimum = true,
                                   .has_maximum = true,
                                   .minimum = integer_value(2),
                                   .maximum = integer_value(24)};
    constexpr ParamSchema kAdcNoiseLsb = positive(
        ParamDimension::none,
        "Per-quadrature input noise deviation in LSB, greater than 0 (default 4 when no range "
        "option is given).");
    constexpr ParamSchema kAdcHeadroom =
        positive(ParamDimension::none,
                 "Full scale above the per-quadrature noise deviation, dB, greater than 0.");
    constexpr ParamSchema kAdcFullScale =
        positive(ParamDimension::none,
                 "Per-quadrature full scale, sqrt(W), greater than 0; needed without receiver "
                 "noise.");
    constexpr ParamField kAdcFields[] = {
        {.name = param_string("bits"),
         .schema = &kAdcBits,
         .has_default = true,
         .default_value = integer_value(14)},
        {.name = param_string("noise_lsb"), .schema = &kAdcNoiseLsb},
        {.name = param_string("headroom_db"), .schema = &kAdcHeadroom},
        {.name = param_string("full_scale_sqrt_w"), .schema = &kAdcFullScale}};
    constexpr ParamSchema kAdc{
        .type = ParamType::object,
        .description = param_string(
            "Time domains, once per chain: two baseband ADCs (I and Q), mid-tread quantizers "
            "with clipping. At most one of noise_lsb, headroom_db or full_scale_sqrt_w sets "
            "the step from the noise at the ADC input."),
        .fields = kAdcFields,
        .field_count = std::size(kAdcFields)};
  }  // namespace

  const ParamSchema& stc_schema() noexcept { return kStc; }
  const ParamSchema& filter_schema() noexcept { return kFilter; }
  const ParamSchema& adc_schema() noexcept { return kAdc; }
}  // namespace curf::receiver_hw
