// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/simulator/config/schema.hpp>

namespace config_fixture {
  using namespace curf;
  template <std::size_t N>
  constexpr ParamString string(const char (&value)[N]) {
    return {value, N - 1};
  }
  constexpr Params integer(std::int64_t value) { return {ParamKind::integer, {.integer = value}}; }
  constexpr Params real(double value) { return {ParamKind::real, {.real = value}}; }
  constexpr Params boolean(bool value) { return {ParamKind::boolean, {.boolean = value}}; }
  constexpr Params scalar_string(ParamString value) {
    return {ParamKind::string, {.string = value}};
  }
  inline constexpr Params kColorValues[] = {scalar_string(string("red")),
                                            scalar_string(string("blue"))};
  inline constexpr Params kMonoValue[] = {scalar_string(string("mono"))};
  inline constexpr Params kBiValue[] = {scalar_string(string("bi"))};
  inline constexpr ParamSchema kText{.type = ParamType::string};
  inline constexpr ParamSchema kFlag{.type = ParamType::boolean};
  inline constexpr ParamSchema kColor{.type = ParamType::string,
                                      .enum_values = kColorValues,
                                      .enum_count = 2};
  inline constexpr ParamSchema kCount{.type = ParamType::integer,
                                      .has_minimum = true,
                                      .has_maximum = true,
                                      .minimum = integer(1),
                                      .maximum = integer(8)};
  inline constexpr ParamSchema kFrequency{
      .type = ParamType::real,
      .dimension = ParamDimension::frequency,
      .description = string("Frequency in hertz; authoring accepts MHz."),
      .has_minimum = true,
      .has_maximum = true,
      .minimum = real(1),
      .maximum = real(1e12)};
  inline constexpr ParamSchema kDistance{.type = ParamType::real,
                                         .dimension = ParamDimension::length,
                                         .has_minimum = true,
                                         .has_maximum = true,
                                         .minimum = real(0),
                                         .maximum = real(1e9)};
  inline constexpr ParamSchema kNumbers{.type = ParamType::list,
                                        .element = &kCount,
                                        .min_items = 1,
                                        .has_max_items = true,
                                        .max_items = 3};
  inline constexpr ParamSchema kMonoTag{.type = ParamType::string,
                                        .enum_values = kMonoValue,
                                        .enum_count = 1};
  inline constexpr ParamSchema kBiTag{.type = ParamType::string,
                                      .enum_values = kBiValue,
                                      .enum_count = 1};
  inline constexpr ParamField kMonoFields[] = {{string("type"), &kMonoTag, true, false, {}},
                                               {string("distance"), &kDistance, true, false, {}}};
  inline constexpr ParamField kBiFields[] = {{string("distance"), &kDistance, true, false, {}},
                                             {string("type"), &kBiTag, true, false, {}},
                                             {string("receiver"), &kText, true, false, {}}};
  inline constexpr ParamSchema kMono{.type = ParamType::object,
                                     .fields = kMonoFields,
                                     .field_count = 2};
  inline constexpr ParamSchema kBi{.type = ParamType::object,
                                   .fields = kBiFields,
                                   .field_count = 3};
  inline constexpr ParamVariant kVariants[] = {{string("mono"), &kMono}, {string("bi"), &kBi}};
  inline constexpr ParamSchema kMode{.type = ParamType::tagged_union,
                                     .discriminator = string("type"),
                                     .variants = kVariants,
                                     .variant_count = 2};
  inline constexpr Params kIntegerEnums[] = {integer(1), integer(3), integer(7)};
  inline constexpr Params kRealEnums[] = {real(1.25), real(2.5)};
  inline constexpr ParamSchema kIntegerEnum{.type = ParamType::integer,
                                            .enum_values = kIntegerEnums,
                                            .enum_count = 3};
  inline constexpr ParamSchema kRealEnum{.type = ParamType::real,
                                         .enum_values = kRealEnums,
                                         .enum_count = 2};
  inline constexpr ParamSchema kExactInteger{.type = ParamType::integer,
                                             .has_minimum = true,
                                             .has_maximum = true,
                                             .minimum = integer(9007199254740993LL),
                                             .maximum = integer(9007199254740997LL)};
  inline constexpr ParamField kInnerFields[] = {
      {string("label"), &kText, false, true, scalar_string(string("child"))},
      {string("level"), &kCount, false, true, integer(3)},
      {string("optional"), &kText, false, false, {}}};
  inline constexpr ParamSchema kInner{.type = ParamType::object,
                                      .fields = kInnerFields,
                                      .field_count = 3};
  inline constexpr Params kEmptyObject{ParamKind::object, {.object = {nullptr, 0}}};
  inline constexpr ParamField kNestedFields[] = {
      {string("inner"), &kInner, false, true, kEmptyObject},
      {string("enabled"), &kFlag, false, true, boolean(true)}};
  inline constexpr ParamSchema kNested{.type = ParamType::object,
                                       .fields = kNestedFields,
                                       .field_count = 2};
  inline constexpr ParamField kRootFields[] = {
      {string("frequency"), &kFrequency, true, false, {}},
      {string("mode"), &kMode, true, false, {}},
      {string("count"), &kCount, false, true, integer(2)},
      {string("enabled"), &kFlag, false, true, boolean(true)},
      {string("color"), &kColor, false, true, scalar_string(string("red"))},
      {string("samples"), &kNumbers, false, false, {}},
      {string("note"), &kText, false, false, {}},
      {string("backup_frequency"), &kFrequency, false, false, {}},
      {string("odd-key\"\\\n"),
       &kText,
       false,
       true,
       scalar_string(string("quote\" slash\\ newline\n \u03a9"))},
      {string("nested"), &kNested, false, true, kEmptyObject},
      {string("integer_enum"), &kIntegerEnum, false, false, {}},
      {string("real_enum"), &kRealEnum, false, false, {}},
      {string("exact_integer"), &kExactInteger, false, false, {}}};
  inline constexpr ParamSchema kRoot{.type = ParamType::object,
                                     .description = string("Representative configuration."),
                                     .fields = kRootFields,
                                     .field_count = sizeof(kRootFields) / sizeof(kRootFields[0])};
}  // namespace config_fixture
