// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The configuration of a taper (taper.hpp): a tagged union on `family`, each family
 *        admitting only its own parameters, and its reader. Header-only; stages include it
 *        with their schemas.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/signal/taper.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/config/schema.hpp>
#include <iterator>
#include <limits>
#include <memory>
#include <string_view>
#include <vector>

namespace curf::radio {
  /** Schema tables behind taper_schema; not for direct use. */
  namespace taper_schema_detail {
    // The tags follow TaperFamily from none.
    inline constexpr Params kTags[] = {string_value("none"),
                                       string_value("rectangular"),
                                       string_value("hann"),
                                       string_value("hamming"),
                                       string_value("blackman_harris"),
                                       string_value("taylor"),
                                       string_value("chebyshev"),
                                       string_value("kaiser"),
                                       string_value("blackman"),
                                       string_value("custom")};
    constexpr ParamSchema tag(std::size_t index) noexcept {
      return {.type = ParamType::string, .enum_values = kTags + index, .enum_count = 1};
    }
    inline constexpr ParamSchema kTagSchemas[] =
        {tag(0), tag(1), tag(2), tag(3), tag(4), tag(5), tag(6), tag(7), tag(8), tag(9)};
    inline constexpr ParamSchema kNbarSchema{
        .type = ParamType::integer,
        .description = param_string("Taylor: nearly constant sidelobes next to the main lobe, "
                                    "1 to 1000 (default 4)."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = integer_value(1),
        .maximum = integer_value(kMaxTaperNbar)};
    inline constexpr ParamSchema kTaylorSidelobeSchema{
        .type = ParamType::real,
        .description = param_string("Taylor: sidelobe level in dB below the main lobe, "
                                    "positive (default 35)."),
        .has_minimum = true,
        .minimum = real_value(0.0),
        .exclusive_minimum = true};
    inline constexpr ParamSchema kChebyshevSidelobeSchema{
        .type = ParamType::real,
        .description = param_string("Dolph-Chebyshev: sidelobe level in dB below the main "
                                    "lobe, positive (default 60)."),
        .has_minimum = true,
        .minimum = real_value(0.0),
        .exclusive_minimum = true};
    inline constexpr ParamSchema kBetaSchema{
        .type = ParamType::real,
        .description = param_string("Kaiser: shape beta, 0 to 700 (default 6)."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = real_value(0.0),
        .maximum = real_value(kMaxTaperBeta)};
    inline constexpr ParamSchema kCoefficientSchema{.type = ParamType::real};
    inline constexpr ParamSchema kCoefficientsSchema{
        .type = ParamType::list,
        .description = param_string("Custom: one finite coefficient per sample the window "
                                    "covers, not all zero, applied as given."),
        .element = &kCoefficientSchema,
        .min_items = 1};
    inline constexpr ParamField kPlainFields[][1] = {
        {{.name = param_string("family"), .schema = &kTagSchemas[0], .required = true}},
        {{.name = param_string("family"), .schema = &kTagSchemas[1], .required = true}},
        {{.name = param_string("family"), .schema = &kTagSchemas[2], .required = true}},
        {{.name = param_string("family"), .schema = &kTagSchemas[3], .required = true}},
        {{.name = param_string("family"), .schema = &kTagSchemas[4], .required = true}},
        {{.name = param_string("family"), .schema = &kTagSchemas[8], .required = true}}};
    inline constexpr ParamField kTaylorFields[] = {
        {.name = param_string("family"), .schema = &kTagSchemas[5], .required = true},
        {.name = param_string("nbar"), .schema = &kNbarSchema},
        {.name = param_string("sidelobe_db"), .schema = &kTaylorSidelobeSchema}};
    inline constexpr ParamField kChebyshevFields[] = {
        {.name = param_string("family"), .schema = &kTagSchemas[6], .required = true},
        {.name = param_string("sidelobe_db"), .schema = &kChebyshevSidelobeSchema}};
    inline constexpr ParamField kKaiserFields[] = {
        {.name = param_string("family"), .schema = &kTagSchemas[7], .required = true},
        {.name = param_string("beta"), .schema = &kBetaSchema}};
    inline constexpr ParamField kCustomFields[] = {
        {.name = param_string("family"), .schema = &kTagSchemas[9], .required = true},
        {.name = param_string("coefficients"), .schema = &kCoefficientsSchema, .required = true}};
    constexpr ParamSchema plain_variant(std::size_t index) noexcept {
      return {.type = ParamType::object, .fields = kPlainFields[index], .field_count = 1};
    }
    inline constexpr ParamSchema kVariantSchemas[] = {
        plain_variant(0),
        plain_variant(1),
        plain_variant(2),
        plain_variant(3),
        plain_variant(4),
        {.type = ParamType::object, .fields = kTaylorFields, .field_count = 3},
        {.type = ParamType::object, .fields = kChebyshevFields, .field_count = 2},
        {.type = ParamType::object, .fields = kKaiserFields, .field_count = 2},
        plain_variant(5),
        {.type = ParamType::object, .fields = kCustomFields, .field_count = 2}};
    inline constexpr ParamVariant kVariants[] = {
        {param_string("none"), &kVariantSchemas[0]},
        {param_string("rectangular"), &kVariantSchemas[1]},
        {param_string("hann"), &kVariantSchemas[2]},
        {param_string("hamming"), &kVariantSchemas[3]},
        {param_string("blackman_harris"), &kVariantSchemas[4]},
        {param_string("taylor"), &kVariantSchemas[5]},
        {param_string("chebyshev"), &kVariantSchemas[6]},
        {param_string("kaiser"), &kVariantSchemas[7]},
        {param_string("blackman"), &kVariantSchemas[8]},
        {param_string("custom"), &kVariantSchemas[9]}};
  }  // namespace taper_schema_detail

  /** The schema of a taper key: a tagged union on `family` over every family, or over every
   * family but none (a window, where none and rectangular would mean the same).
   */
  constexpr ParamSchema taper_schema(ParamString description, bool with_none) noexcept {
    const std::size_t first = with_none ? 0 : 1;
    return {.type = ParamType::tagged_union,
            .description = description,
            .discriminator = param_string("family"),
            .variants = taper_schema_detail::kVariants + first,
            .variant_count = std::size(taper_schema_detail::kVariants) - first};
  }

  /** Reads a taper the schema has admitted, with each family's default parameters (taylor
   * nbar 4 and 35 dB, chebyshev 60 dB, kaiser beta 6) and custom's coefficients; fallback
   * when the key is absent. check_taper still refuses all-zero coefficients. Throws
   * ParamError or std::bad_alloc.
   */
  inline Taper read_taper(const Params& params, std::string_view key, TaperFamily fallback) {
    Taper value{fallback};
    if (const Params* object = find(params, key)) {
      const ParamString name = text(get(*object, "family"));
      require(taper_family({name.data, name.size}, value.family), "taper family is unknown");
      if (value.family == TaperFamily::taylor) {
        value.nbar = static_cast<std::int32_t>(integer(*object, "nbar", 4));
        value.sidelobe_db = real(*object, "sidelobe_db", 35);
      } else if (value.family == TaperFamily::chebyshev) {
        value.sidelobe_db = real(*object, "sidelobe_db", 60);
      } else if (value.family == TaperFamily::kaiser) {
        value.beta = real(*object, "beta", 6);
      } else if (value.family == TaperFamily::custom) {
        const ParamList list =
            curf::list(get(*object, "coefficients"), 1, std::numeric_limits<std::size_t>::max());
        auto coefficients = std::make_shared<std::vector<double>>(list.size);
        for (std::size_t i = 0; i < list.size; ++i) (*coefficients)[i] = number(list.data[i]);
        value.coefficients = std::move(coefficients);
      }
    }
    return value;
  }
}  // namespace curf::radio
