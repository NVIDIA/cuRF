// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Parameter schema of curf.land_clutter.clutter.
 *
 * The composer validates and normalizes the params against this schema before the
 * factory runs; the model then checks the values the schema cannot express (exactly one
 * shape or terrain kind, polygon validity, the reflectivity-table and wind rules).
 */
#include <cstddef>
#include <cstdint>
#include <curf/simulator/config/params.hpp>
#include <iterator>
#include <limits>
#include <string_view>

#include "stage/mechanism.hpp"

namespace curf::land_clutter {
  namespace {
    constexpr ParamSchema kRealSchema{.type = ParamType::real};
    constexpr ParamSchema kPairSchema{.type = ParamType::list,
                                      .element = &kRealSchema,
                                      .min_items = 2,
                                      .has_max_items = true,
                                      .max_items = 2};
    constexpr ParamSchema kRealsSchema{.type = ParamType::list, .element = &kRealSchema};

    constexpr ParamField kAnnulusFields[] = {
        {.name = param_string("center_m"), .schema = &kPairSchema, .required = true},
        {.name = param_string("range_m"), .schema = &kPairSchema, .required = true},
        {.name = param_string("azimuth_deg"), .schema = &kPairSchema}};
    constexpr ParamSchema kAnnulusSchema{
        .type = ParamType::object,
        .description =
            param_string("Annular sector on z = 0: center_m [x, y] (m), range_m [min, max] with "
                         "0 <= min < max (m), azimuth_deg [min, max] counterclockwise from +x, "
                         "0 < max - min <= 360 (default the full circle; may wrap)."),
        .fields = kAnnulusFields,
        .field_count = std::size(kAnnulusFields)};
    constexpr ParamSchema kPolygonSchema{
        .type = ParamType::list,
        .description = param_string(
            "Simple polygon on z = 0: 3 to 1024 vertices [x, y] (m), consecutive vertices "
            "distinct, nonzero area, not self-intersecting."),
        .element = &kPairSchema,
        .min_items = 3,
        .has_max_items = true,
        .max_items = kMaxPolygonVertices};
    constexpr ParamField kShapeFields[] = {
        {.name = param_string("annulus"), .schema = &kAnnulusSchema},
        {.name = param_string("polygon"), .schema = &kPolygonSchema}};
    constexpr ParamSchema kShapeSchema{
        .type = ParamType::object,
        .description = param_string("Exactly one of annulus or polygon. A patch belongs to the "
                                    "region when its center lies inside."),
        .fields = kShapeFields,
        .field_count = std::size(kShapeFields)};

    constexpr Params kPresets[] = {string_value("urban"),
                                   string_value("mountains"),
                                   string_value("forest_high_relief"),
                                   string_value("forest_low_relief"),
                                   string_value("agricultural_high_relief"),
                                   string_value("agricultural_moderate_relief"),
                                   string_value("agricultural_low_relief"),
                                   string_value("desert_marsh_grassland")};
    constexpr ParamSchema kPresetSchema{.type = ParamType::string,
                                        .enum_values = kPresets,
                                        .enum_count = std::size(kPresets)};
    constexpr ParamField kTableFields[] = {
        {.name = param_string("grazing_deg"), .schema = &kRealsSchema, .required = true},
        {.name = param_string("sigma0_db"), .schema = &kRealsSchema, .required = true}};
    constexpr ParamSchema kTableSchema{
        .type = ParamType::object,
        .description =
            param_string("sigma0 (dB) against grazing angle (deg): 2 to 64 nodes, grazing strictly "
                         "increasing in [0, 90], linear in dB between nodes."),
        .fields = kTableFields,
        .field_count = std::size(kTableFields)};
    constexpr ParamField kTerrainFields[] = {
        {.name = param_string("preset"), .schema = &kPresetSchema},
        {.name = param_string("gamma_db"), .schema = &kRealSchema},
        {.name = param_string("sigma0_table"), .schema = &kTableSchema}};
    constexpr ParamSchema kTerrainSchema{
        .type = ParamType::object,
        .description = param_string(
            "Exactly one of preset (Billingsley low-angle land clutter below 2 deg, Barton "
            "constant gamma above; the preset's band is the one containing the timeline "
            "carrier, or in the 4 to 8 GHz gap between the S and X bands the band whose edge "
            "is nearer in log frequency; carriers outside 30 MHz to 12 GHz are refused), "
            "gamma_db (sigma0 = gamma sin psi) or sigma0_table."),
        .fields = kTerrainFields,
        .field_count = std::size(kTerrainFields)};

    // A tagged union on family: each family's shape has its own bounds (no shape for
    // rayleigh). The bounds keep the draws finite and nonzero: Weibull k below about
    // 0.0117 overflows Gamma(1 + 2/k), a log-normal sigma near 40 underflows exp.
    constexpr Params kFamilies[] = {string_value("k"),
                                    string_value("weibull"),
                                    string_value("lognormal"),
                                    string_value("rayleigh")};
    constexpr ParamSchema kKTag{.type = ParamType::string,
                                .enum_values = kFamilies,
                                .enum_count = 1};
    constexpr ParamSchema kWeibullTag{.type = ParamType::string,
                                      .enum_values = kFamilies + 1,
                                      .enum_count = 1};
    constexpr ParamSchema kLognormalTag{.type = ParamType::string,
                                        .enum_values = kFamilies + 2,
                                        .enum_count = 1};
    constexpr ParamSchema kRayleighTag{.type = ParamType::string,
                                       .enum_values = kFamilies + 3,
                                       .enum_count = 1};
    constexpr ParamSchema kKShape{.type = ParamType::real,
                                  .description = param_string("Texture gamma shape nu."),
                                  .has_minimum = true,
                                  .has_maximum = true,
                                  .minimum = real_value(kMinimumKShape),
                                  .maximum = real_value(kMaximumKShape)};
    constexpr ParamSchema kWeibullShape{.type = ParamType::real,
                                        .description = param_string("Amplitude shape k."),
                                        .has_minimum = true,
                                        .has_maximum = true,
                                        .minimum = real_value(kMinimumWeibullShape),
                                        .maximum = real_value(kMaximumWeibullShape)};
    constexpr ParamSchema kLognormalShape{
        .type = ParamType::real,
        .description = param_string("Standard deviation of ln power."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = real_value(kMinimumLognormalShape),
        .maximum = real_value(kMaximumLognormalShape)};
    constexpr ParamField kKFields[] = {
        {.name = param_string("family"), .schema = &kKTag, .required = true},
        {.name = param_string("shape"), .schema = &kKShape, .required = true}};
    constexpr ParamField kWeibullFields[] = {
        {.name = param_string("family"), .schema = &kWeibullTag, .required = true},
        {.name = param_string("shape"), .schema = &kWeibullShape, .required = true}};
    constexpr ParamField kLognormalFields[] = {
        {.name = param_string("family"), .schema = &kLognormalTag, .required = true},
        {.name = param_string("shape"), .schema = &kLognormalShape, .required = true}};
    constexpr ParamField kRayleighFields[] = {
        {.name = param_string("family"), .schema = &kRayleighTag, .required = true}};
    constexpr ParamSchema kKSchema{
        .type = ParamType::object,
        .description = param_string(
            "K: sqrt(texture) times complex Gaussian speckle; texture Gamma(nu, 1/nu). Exact "
            "at every time, with or without wind."),
        .fields = kKFields,
        .field_count = std::size(kKFields)};
    constexpr ParamSchema kWeibullSchema{
        .type = ParamType::object,
        .description = param_string(
            "Weibull amplitude of each patch's static value. With wind, the motion modulates "
            "the patch's own power, so the time-averaged power follows the family but a "
            "fixed-time snapshot does not; use k or rayleigh when fixed-time statistics must "
            "be exact."),
        .fields = kWeibullFields,
        .field_count = std::size(kWeibullFields)};
    constexpr ParamSchema kLognormalSchema{
        .type = ParamType::object,
        .description = param_string(
            "Log-normal power of each patch's static value. With wind, the motion modulates "
            "the patch's own power, so the time-averaged power follows the family but a "
            "fixed-time snapshot does not; use k or rayleigh when fixed-time statistics must "
            "be exact."),
        .fields = kLognormalFields,
        .field_count = std::size(kLognormalFields)};
    constexpr ParamSchema kRayleighSchema{
        .type = ParamType::object,
        .description = param_string("Complex Gaussian speckle; exact at every time."),
        .fields = kRayleighFields,
        .field_count = std::size(kRayleighFields)};
    constexpr ParamVariant kDistributionVariants[] = {
        {param_string("k"), &kKSchema},
        {param_string("weibull"), &kWeibullSchema},
        {param_string("lognormal"), &kLognormalSchema},
        {param_string("rayleigh"), &kRayleighSchema}};
    constexpr ParamSchema kDistributionSchema{
        .type = ParamType::tagged_union,
        .description = param_string(
            "Amplitude statistics at unit mean power, selected by family: k (shape nu in "
            "[0.05, 1000]), weibull (amplitude shape in [0.1, 50]), lognormal (standard "
            "deviation of ln power in [0.01, 8]) or rayleigh (no shape). Default: k with "
            "nu = 1. k and rayleigh are exact at every time; weibull and lognormal set each "
            "patch's static amplitude, which wind modulates."),
        .discriminator = param_string("family"),
        .variants = kDistributionVariants,
        .variant_count = std::size(kDistributionVariants)};

    constexpr ParamSchema kWindSchema{
        .type = ParamType::real,
        .description = param_string("Wind speed (m/s) for Billingsley internal motion: 0 "
                                    "(off, default) or 0.44704 to 26.8224 (1 to 60 mph); values "
                                    "between 0 and 0.44704 are refused at setup."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = real_value(0.0),
        .maximum = real_value(26.8224)};
    constexpr ParamSchema kSpacingSchema{
        .type = ParamType::real,
        .description = param_string("Square patch spacing (m) in (0, 1e5]; absent: auto, "
                                    "c / (2 B) with B the bound waveform's bandwidth, which "
                                    "must also be at most 1e5 m."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = real_value(0.0),
        .maximum = real_value(1e5),
        .exclusive_minimum = true};
    constexpr ParamSchema kSeedSchema{
        .type = ParamType::integer,
        .description = param_string("Seed of the region's keyed draws (default 0)."),
        .has_minimum = true,
        .minimum = integer_value(0)};
    constexpr ParamField kRegionFields[] = {
        {.name = param_string("shape"), .schema = &kShapeSchema, .required = true},
        {.name = param_string("terrain"), .schema = &kTerrainSchema, .required = true},
        {.name = param_string("distribution"), .schema = &kDistributionSchema},
        {.name = param_string("wind_mps"), .schema = &kWindSchema},
        {.name = param_string("patch_spacing_m"), .schema = &kSpacingSchema},
        {.name = param_string("seed"), .schema = &kSeedSchema}};
    constexpr ParamSchema kRegionSchema{.type = ParamType::object,
                                        .description = param_string("One clutter region."),
                                        .fields = kRegionFields,
                                        .field_count = std::size(kRegionFields)};
    constexpr ParamSchema kRegionsSchema{.type = ParamType::list,
                                         .element = &kRegionSchema,
                                         .min_items = 1,
                                         .has_max_items = true,
                                         .max_items = kMaxRegions};
    constexpr ParamSchema kMaxPatchesSchema{
        .type = ParamType::integer,
        .description = param_string(
            "Declared patch limit (carriers per source TX). A larger total over the regions is "
            "refused; patches are never thinned."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = integer_value(1),
        .maximum = integer_value(std::numeric_limits<std::int32_t>::max())};
    constexpr ParamSchema kPhasorsSchema{
        .type = ParamType::integer,
        .description = param_string("Random phasors M of each patch's internal-motion process."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = integer_value(1),
        .maximum = integer_value(1024)};
    constexpr Params kSpanModes[] = {string_value("hull"), string_value("unbounded")};
    constexpr ParamSchema kSpanSchema{
        .type = ParamType::string,
        .description = param_string(
            "hull (default): patches whose two-way delay lies outside the receive span of "
            "each transmission row get amplitude 0. unbounded: no culling; slower, used to "
            "check that culling changes nothing heard."),
        .enum_values = kSpanModes,
        .enum_count = std::size(kSpanModes)};
    constexpr ParamSchema kMotionReferenceSchema{
        .type = ParamType::integer,
        .description = param_string(
            "GPS ns origin of the internal-motion clock. Default: the timeline's collection "
            "epoch at configure. A re-armed Session keeps it, so the motion evolves across "
            "dwells.")};
    constexpr ParamField kFields[] = {
        {.name = param_string("receive_span"), .schema = &kSpanSchema},
        {.name = param_string("max_patches"),
         .schema = &kMaxPatchesSchema,
         .has_default = true,
         .default_value = integer_value(100000)},
        {.name = param_string("motion_phasors"),
         .schema = &kPhasorsSchema,
         .has_default = true,
         .default_value = integer_value(32)},
        {.name = param_string("regions"), .schema = &kRegionsSchema, .required = true},
        {.name = param_string("motion_reference_epoch_gps_ns"), .schema = &kMotionReferenceSchema}};
    constexpr ParamSchema kSchema{
        .type = ParamType::object,
        .description = param_string(
            "Statistical land clutter: one scalar carrier per ground patch (z = 0) per source "
            "TX row, with sigma0 by grazing angle, keyed per-patch amplitude statistics and "
            "Billingsley internal motion. Binds timeline and waveform."),
        .fields = kFields,
        .field_count = std::size(kFields)};
  }  // namespace

  const ParamSchema& clutter_schema() noexcept { return kSchema; }
}  // namespace curf::land_clutter
