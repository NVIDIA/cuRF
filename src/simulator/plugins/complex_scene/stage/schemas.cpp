// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Static parameter schemas of the complex-scene mesh model and mechanisms.
 *
 * Target fields follow curf.simulation.scene.points so a point list moves between the
 * two models unchanged. Only Swerling 0 is accepted: equivalent points carry
 * a fixed amplitude. A mesh scene names an OBJ file or a procedural shape, and
 * a rigid pose.
 */
#include "stage/schemas.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/simulator/config/params.hpp>
#include <iterator>
#include <limits>
#include <string_view>

#include "mesh/procedural.hpp"
#include "sbr/sbr.hpp"
#include "stage/models.hpp"

namespace curf::complex_scene {
  namespace {
    constexpr ParamSchema kRealSchema{.type = ParamType::real};
    constexpr ParamSchema kIntegerSchema{.type = ParamType::integer};
    constexpr ParamSchema kStringSchema{.type = ParamType::string};
    constexpr ParamSchema kBooleanSchema{.type = ParamType::boolean};
    constexpr ParamSchema kVector3Schema{.type = ParamType::list,
                                         .element = &kRealSchema,
                                         .min_items = 3,
                                         .has_max_items = true,
                                         .max_items = 3};
    // Complex [real, imaginary].
    constexpr ParamSchema kCoefficientSchema{.type = ParamType::list,
                                             .element = &kRealSchema,
                                             .min_items = 2,
                                             .has_max_items = true,
                                             .max_items = 2};
    constexpr Params kFluctuationModels[] = {string_value("swerling_0")};
    constexpr ParamSchema kFluctuationSchema{.type = ParamType::string,
                                             .enum_values = kFluctuationModels,
                                             .enum_count = std::size(kFluctuationModels)};
    constexpr ParamField kTargetFields[] = {
        {.name = param_string("position_m"), .schema = &kVector3Schema, .required = true},
        {.name = param_string("velocity_m_s"), .schema = &kVector3Schema},
        {.name = param_string("rcs_sqm"), .schema = &kRealSchema, .required = true},
        {.name = param_string("id"), .schema = &kIntegerSchema},
        {.name = param_string("fluctuation_model"), .schema = &kFluctuationSchema},
        {.name = param_string("coefficient"), .schema = &kCoefficientSchema},
        {.name = param_string("kinematics_entity"), .schema = &kIntegerSchema}};
    constexpr ParamSchema kTargetSchema{.type = ParamType::object,
                                        .fields = kTargetFields,
                                        .field_count = std::size(kTargetFields)};
    constexpr ParamSchema kTargetsSchema{.type = ParamType::list, .element = &kTargetSchema};

    // Procedural shapes: the arguments of mesh/procedural.hpp, selected by shape.
    constexpr Params kShapes[] = {string_value("plate"),
                                  string_value("box"),
                                  string_value("dihedral"),
                                  string_value("trihedral"),
                                  string_value("sphere")};
    constexpr ParamSchema kPlateTag{.type = ParamType::string,
                                    .enum_values = kShapes,
                                    .enum_count = 1};
    constexpr ParamSchema kBoxTag{.type = ParamType::string,
                                  .enum_values = kShapes + 1,
                                  .enum_count = 1};
    constexpr ParamSchema kDihedralTag{.type = ParamType::string,
                                       .enum_values = kShapes + 2,
                                       .enum_count = 1};
    constexpr ParamSchema kTrihedralTag{.type = ParamType::string,
                                        .enum_values = kShapes + 3,
                                        .enum_count = 1};
    constexpr ParamSchema kSphereTag{.type = ParamType::string,
                                     .enum_values = kShapes + 4,
                                     .enum_count = 1};
    // Real value greater than zero.
    constexpr ParamSchema kSizeSchema{
        .type = ParamType::real,
        .description = param_string("Size in meters; finite and greater than 0."),
        .has_minimum = true,
        .minimum = real_value(0.0),
        .exclusive_minimum = true};
    constexpr ParamSchema kSubdivisionsSchema{
        .type = ParamType::integer,
        .description = param_string("Cells per side of each flat face, 1 to 4096."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = integer_value(1),
        .maximum = integer_value(4096)};
    constexpr ParamSchema kRefinementSchema{.type = ParamType::integer,
                                            .has_minimum = true,
                                            .has_maximum = true,
                                            .minimum = integer_value(0),
                                            .maximum = integer_value(kMaxSphereRefinement)};
    constexpr ParamField kPlateFields[] = {
        {.name = param_string("shape"), .schema = &kPlateTag, .required = true},
        {.name = param_string("width_m"), .schema = &kSizeSchema, .required = true},
        {.name = param_string("height_m"), .schema = &kSizeSchema, .required = true},
        {.name = param_string("subdivisions"), .schema = &kSubdivisionsSchema, .required = true}};
    constexpr ParamField kBoxFields[] = {
        {.name = param_string("shape"), .schema = &kBoxTag, .required = true},
        {.name = param_string("size_x_m"), .schema = &kSizeSchema, .required = true},
        {.name = param_string("size_y_m"), .schema = &kSizeSchema, .required = true},
        {.name = param_string("size_z_m"), .schema = &kSizeSchema, .required = true}};
    constexpr ParamField kDihedralFields[] = {
        {.name = param_string("shape"), .schema = &kDihedralTag, .required = true},
        {.name = param_string("fold_length_m"), .schema = &kSizeSchema, .required = true},
        {.name = param_string("plate_width_m"), .schema = &kSizeSchema, .required = true},
        {.name = param_string("subdivisions"), .schema = &kSubdivisionsSchema, .required = true}};
    constexpr ParamField kTrihedralFields[] = {
        {.name = param_string("shape"), .schema = &kTrihedralTag, .required = true},
        {.name = param_string("edge_m"), .schema = &kSizeSchema, .required = true},
        {.name = param_string("subdivisions"), .schema = &kSubdivisionsSchema, .required = true}};
    constexpr ParamField kSphereFields[] = {
        {.name = param_string("shape"), .schema = &kSphereTag, .required = true},
        {.name = param_string("radius_m"), .schema = &kSizeSchema, .required = true},
        {.name = param_string("refinement"), .schema = &kRefinementSchema, .required = true}};
    constexpr ParamSchema kPlateSchema{
        .type = ParamType::object,
        .description = param_string("Plate in the z = 0 plane, centered on the origin, normal +z."),
        .fields = kPlateFields,
        .field_count = std::size(kPlateFields)};
    constexpr ParamSchema kBoxSchema{
        .type = ParamType::object,
        .description = param_string("Closed box centered on the origin."),
        .fields = kBoxFields,
        .field_count = std::size(kBoxFields)};
    constexpr ParamSchema kDihedralSchema{
        .type = ParamType::object,
        .description = param_string("Right dihedral, fold along x, plates spanning +y and +z."),
        .fields = kDihedralFields,
        .field_count = std::size(kDihedralFields)};
    constexpr ParamSchema kTrihedralSchema{
        .type = ParamType::object,
        .description = param_string("Square trihedral with its corner at the origin."),
        .fields = kTrihedralFields,
        .field_count = std::size(kTrihedralFields)};
    constexpr ParamSchema kSphereSchema{
        .type = ParamType::object,
        .description =
            param_string("Icosphere centered on the origin, 20 * 4^refinement triangles."),
        .fields = kSphereFields,
        .field_count = std::size(kSphereFields)};
    constexpr ParamVariant kShapeVariants[] = {{param_string("plate"), &kPlateSchema},
                                               {param_string("box"), &kBoxSchema},
                                               {param_string("dihedral"), &kDihedralSchema},
                                               {param_string("trihedral"), &kTrihedralSchema},
                                               {param_string("sphere"), &kSphereSchema}};
    constexpr ParamSchema kProceduralSchema{
        .type = ParamType::tagged_union,
        .description = param_string("Procedural PEC test mesh; shape selects its arguments."),
        .discriminator = param_string("shape"),
        .variants = kShapeVariants,
        .variant_count = std::size(kShapeVariants)};

    constexpr ParamField kMeshSourceFields[] = {
        {.name = param_string("obj"), .schema = &kStringSchema},
        {.name = param_string("procedural"), .schema = &kProceduralSchema},
        {.name = param_string("table"), .schema = &kStringSchema},
        {.name = param_string("materials"), .schema = &kStringSchema},
        {.name = param_string("material_map"), .schema = &kStringSchema},
        {.name = param_string("material_frequency_hz"), .schema = &kRealSchema},
        {.name = param_string("id"),
         .schema = &kIntegerSchema,
         .has_default = true,
         .default_value = integer_value(0)}};
    constexpr ParamSchema kMeshSourceSchema{
        .type = ParamType::object,
        .description = param_string(
            "Exactly one of obj (a Wavefront OBJ path), procedural, or table (a scattering-center "
            "table file, scattered by curf.complex_scene.table; it takes no materials). Relative "
            "obj, table and materials paths resolve against the process working directory (the "
            "repository root for curf-run). Without materials every face is PEC; with it, every "
            "OBJ "
            "material name must appear in the table, evaluated at material_frequency_hz, which is "
            "required with materials and refused without them. With material_map (a JSON file "
            "{\"material_map\": {label: {\"catalog_material\": name or null}}}), each OBJ label "
            "resolves through the map: an unmapped label is invalid, and a null catalog_material "
            "omits that label's faces. id "
            "is the instance_id of every carrier of the mesh."),
        .fields = kMeshSourceFields,
        .field_count = std::size(kMeshSourceFields)};

    // Scalar-first unit quaternion [w, x, y, z].
    constexpr ParamSchema kQuaternionSchema{.type = ParamType::list,
                                            .element = &kRealSchema,
                                            .min_items = 4,
                                            .has_max_items = true,
                                            .max_items = 4};
    constexpr ParamField kBodyFields[] = {
        {.name = param_string("rotation_center_m"), .schema = &kVector3Schema},
        {.name = param_string("attitude"), .schema = &kQuaternionSchema}};
    constexpr ParamSchema kBodySchema{
        .type = ParamType::object,
        .description = param_string(
            "Static mesh-to-body transform: rotation_center_m (mesh coordinates, default 0) is "
            "the body origin, where the bound kinematics position applies and about which the "
            "body turns; attitude is the unit quaternion [w, x, y, z] from the mesh axes to the "
            "body axes x bow, y port, z up (default identity)."),
        .fields = kBodyFields,
        .field_count = std::size(kBodyFields)};

    constexpr ParamField kSceneFields[] = {
        {.name = param_string("epoch_gps_ns"), .schema = &kIntegerSchema},
        {.name = param_string("targets"), .schema = &kTargetsSchema},
        {.name = param_string("mesh"), .schema = &kMeshSourceSchema},
        {.name = param_string("body"), .schema = &kBodySchema}};
    constexpr ParamSchema kMesh{
        .type = ParamType::object,
        .description = param_string(
            "Complex-scene geometry: exactly one of a point-target list (targets) or a mesh. A "
            "mesh binds exactly one IKinematics in its kinematics slot, its body motion, and may "
            "give a body transform; epoch_gps_ns is the time origin of the targets and of the "
            "mesh's discovery queries."),
        .fields = kSceneFields,
        .field_count = std::size(kSceneFields)};

    constexpr Params kPolarizations[] = {string_value("hh"), string_value("vv")};
    constexpr ParamSchema kPolarizationSchema{.type = ParamType::string,
                                              .enum_values = kPolarizations,
                                              .enum_count = std::size(kPolarizations)};
    constexpr ParamSchema kMaxBouncesSchema{.type = ParamType::integer,
                                            .has_minimum = true,
                                            .has_maximum = true,
                                            .minimum = integer_value(2),
                                            .maximum = integer_value(kMaxBounces)};
    constexpr ParamSchema kMaxTileSchema{
        .type = ParamType::real,
        .description = param_string("Largest tile edge in meters; finite and greater than 0."),
        .has_minimum = true,
        .minimum = real_value(0.0),
        .exclusive_minimum = true};
    constexpr ParamSchema kPathsPerRowSchema{
        .type = ParamType::integer,
        .description = param_string("Path slots per TX row, 1 to 2^24, at least "
                                    "the candidate count. Required, except in "
                                    "curf.complex_scene.scene_sbr with the "
                                    "surface slot bound (default 2^23)."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = integer_value(1),
        .maximum = integer_value(kMaximumPathsPerRow)};
    constexpr ParamSchema kRefinementLevelsSchema{.type = ParamType::integer,
                                                  .has_minimum = true,
                                                  .has_maximum = true,
                                                  .minimum = integer_value(0),
                                                  .maximum = integer_value(kMaxRefinementLevels)};
    constexpr ParamSchema kChunkEntriesSchema{.type = ParamType::integer,
                                              .has_minimum = true,
                                              .has_maximum = true,
                                              .minimum = integer_value(kMinimumChunkEntries),
                                              .maximum = integer_value(kMaximumChunkEntries)};
    constexpr ParamSchema kLaunchNodesSchema{.type = ParamType::integer,
                                             .has_minimum = true,
                                             .has_maximum = true,
                                             .minimum = integer_value(0),
                                             .maximum = integer_value(kMaxLaunchNodes)};
    constexpr ParamSchema kAnchorsSchema{.type = ParamType::integer,
                                         .has_minimum = true,
                                         .minimum = integer_value(2)};
    constexpr ParamSchema kCoverageSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::angle,
        .description = param_string("Anchor coverage angle in radians; finite and "
                                    "greater than 0."),
        .has_minimum = true,
        .minimum = real_value(0.0),
        .exclusive_minimum = true};
    // Only 0, 1 and 4 are accepted; the enumeration excludes 2 and 3.
    constexpr Params kSeedRayCounts[] = {integer_value(0), integer_value(1), integer_value(4)};
    constexpr ParamSchema kSeedRaysSchema{
        .type = ParamType::integer,
        .description = param_string("Seed rays per triangle: 0, 1 or 4."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = integer_value(0),
        .maximum = integer_value(4),
        .enum_values = kSeedRayCounts,
        .enum_count = std::size(kSeedRayCounts)};
    constexpr ParamField kGridFields[] = {
        {.name = param_string("launch_nodes"), .schema = &kLaunchNodesSchema},
        {.name = param_string("refinement_levels"), .schema = &kRefinementLevelsSchema}};
    constexpr ParamSchema kGridSchema{
        .type = ParamType::object,
        .description =
            param_string("Uniform launch grid per anchor: launch_nodes 0 (off) or 64..2^26 "
                         "(default 2^22; automatic pitch, never below lambda / 10) and "
                         "refinement_levels 0..8 (default 0) at face-sequence boundaries. In "
                         "curf.complex_scene.scene_sbr with the surface slot bound, the "
                         "defaults are launch_nodes 2^21 and refinement_levels 2 (0 when "
                         "launch_nodes is 0)."),
        .fields = kGridFields,
        .field_count = std::size(kGridFields)};
    constexpr ParamField kSeedFields[] = {
        {.name = param_string("rays"), .schema = &kSeedRaysSchema}};
    constexpr ParamSchema kSeedsSchema{
        .type = ParamType::object,
        .description =
            param_string("Facet seeds per anchor: rays per triangle 0 (off), 1 (centroid, "
                         "default) or 4 (centroid and three barycentric points)."),
        .fields = kSeedFields,
        .field_count = std::size(kSeedFields)};
    constexpr ParamField kDiscoveryFields[] = {
        {.name = param_string("anchors"), .schema = &kAnchorsSchema},
        {.name = param_string("coverage_rad"), .schema = &kCoverageSchema},
        {.name = param_string("grid"), .schema = &kGridSchema},
        {.name = param_string("facet_seeds"), .schema = &kSeedsSchema},
        {.name = param_string("from_receiver"), .schema = &kBooleanSchema}};
    constexpr ParamSchema kDiscoverySchema{
        .type = ParamType::object,
        .description = param_string(
            "SBR discovery, once before the first block, at anchor transmissions placed by "
            "coverage of the look directions in the mesh frame (farthest-point, first and "
            "last transmission included): either anchors (a count; every transmission when "
            "it is at least their count) or coverage_rad (a positive angle, default 0.75 "
            "degree = 0.013089969389957471 rad: every transmission within that angle of an "
            "anchor), not both. At each anchor, the grid and facet-seed launches, and with "
            "from_receiver (default true) the receiver's launches reversed. The candidates are "
            "evaluated at every pulse."),
        .fields = kDiscoveryFields,
        .field_count = std::size(kDiscoveryFields)};
    constexpr ParamSchema kSeedSchema{.type = ParamType::integer,
                                      .has_minimum = true,
                                      .minimum = integer_value(0)};
    constexpr ParamSchema kDensitySchema{
        .type = ParamType::real,
        .description = param_string("Point carriers per square meter of tile area (default 16); "
                                    "finite and greater than 0."),
        .has_minimum = true,
        .minimum = real_value(0.0),
        .exclusive_minimum = true};
    constexpr ParamField kDiffuseFields[] = {
        {.name = param_string("enabled"), .schema = &kBooleanSchema},
        {.name = param_string("density_per_m2"), .schema = &kDensitySchema},
        {.name = param_string("seed"), .schema = &kSeedSchema}};
    constexpr ParamSchema kDiffuseSchema{
        .type = ParamType::object,
        .description = param_string(
            "Diffuse scattering from materials: with enabled true (default false), "
            "each tile of a material with scattering coefficient S > 0 carries seeded point "
            "carriers at density_per_m2 (default 16, > 0; stratified, 2^m per tile), whose "
            "expected power is the effective-roughness sigma0 of the material's pattern, "
            "and S reduces the specular PO and SBR amplitudes by sqrt(1 - S^2). seed "
            "(default 1) fixes the points and phases."),
        .fields = kDiffuseFields,
        .field_count = std::size(kDiffuseFields)};
    constexpr ParamField kPoFields[] = {
        {.name = param_string("polarization"), .schema = &kPolarizationSchema, .required = true},
        {.name = param_string("max_tile_m"), .schema = &kMaxTileSchema, .required = true},
        {.name = param_string("shadowing"), .schema = &kBooleanSchema},
        {.name = param_string("max_chunk_entries"), .schema = &kChunkEntriesSchema},
        {.name = param_string("diffuse"), .schema = &kDiffuseSchema}};
    constexpr ParamSchema kPo{
        .type = ParamType::object,
        .description = param_string(
            "Single-bounce physical optics of the bound mesh: one carrier per mesh tile, "
            "splitting triangles until every edge is at most max_tile_m (required), with "
            "polarization hh or vv (required; it must match the antennas), OptiX shadowing of each "
            "tile centroid (default "
            "true), and max_chunk_entries [TX row, tile] entries per device chunk (a power of two "
            "in 256..2^24, default 2^20; results do not depend on it)."),
        .fields = kPoFields,
        .field_count = std::size(kPoFields)};
    constexpr ParamField kTableFields[] = {
        {.name = param_string("polarization"), .schema = &kPolarizationSchema, .required = true}};
    constexpr ParamSchema kTable{
        .type = ParamType::object,
        .description = param_string(
            "Scattering centers of the bound mesh model's table: once per collection, the bin of "
            "the look direction toward the radar at the collection's middle transmission (mesh "
            "frame); then, at every TX row, one carrier per center of that bin, posed with the "
            "mesh, with the co-polarized element (polarization hh or vv, required; it must match "
            "the antennas) of the center's S in the row's radar H/V basis."),
        .fields = kTableFields,
        .field_count = std::size(kTableFields)};
    constexpr ParamField kSbrFields[] = {
        {.name = param_string("polarization"), .schema = &kPolarizationSchema, .required = true},
        {.name = param_string("max_tile_m"), .schema = &kMaxTileSchema, .required = true},
        {.name = param_string("shadowing"), .schema = &kBooleanSchema},
        {.name = param_string("max_chunk_entries"), .schema = &kChunkEntriesSchema},
        {.name = param_string("max_bounces"), .schema = &kMaxBouncesSchema},
        {.name = param_string("max_paths_per_row"),
         .schema = &kPathsPerRowSchema,
         .required = true},
        {.name = param_string("discovery"), .schema = &kDiscoverySchema},
        {.name = param_string("diffuse"), .schema = &kDiffuseSchema}};
    constexpr ParamSchema kSbr{
        .type = ParamType::object,
        .description = param_string(
            "The curf.complex_scene.po carriers of the bound mesh, plus, per TX row, one "
            "carrier per candidate face sequence after the tiles and diffuse points: "
            "max_paths_per_row (required) "
            "slots, at least the candidate count, max_bounces 2..8 (default 3) and discovery, "
            "at anchor transmissions of the bound timeline and platform."),
        .fields = kSbrFields,
        .field_count = std::size(kSbrFields)};
    constexpr ParamSchema kPoints{
        .type = ParamType::object,
        .description = param_string("The bound mesh model's point-target list as carriers.")};

    // The fields of `first`, then those of `second`.
    template <std::size_t FirstCount, std::size_t SecondCount>
    constexpr std::array<ParamField, FirstCount + SecondCount> joined(
        const ParamField (&first)[FirstCount],
        const ParamField (&second)[SecondCount]) {
      std::array<ParamField, FirstCount + SecondCount> fields{};
      for (std::size_t i = 0; i < FirstCount; ++i) fields[i] = first[i];
      for (std::size_t i = 0; i < SecondCount; ++i) fields[FirstCount + i] = second[i];
      return fields;
    }

    constexpr Params kRoughnessModels[] = {string_value("miller_brown"), string_value("ament")};
    constexpr ParamSchema kRoughnessSchema{.type = ParamType::string,
                                           .enum_values = kRoughnessModels,
                                           .enum_count = std::size(kRoughnessModels)};
    constexpr ParamSchema kPositiveLengthSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Length in meters; greater than 0."),
        .has_minimum = true,
        .minimum = real_value(0.0),
        .exclusive_minimum = true};
    constexpr ParamSchema kPositiveTimeSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::time,
        .description = param_string("Time in seconds; greater than 0."),
        .has_minimum = true,
        .minimum = real_value(0.0),
        .exclusive_minimum = true};
    // The Meissner-Wentz sea-water model's validity.
    constexpr ParamSchema kSeaTemperatureSchema{.type = ParamType::real,
                                                .has_minimum = true,
                                                .has_maximum = true,
                                                .minimum = real_value(-2.0),
                                                .maximum = real_value(29.0)};
    constexpr ParamSchema kSalinitySchema{.type = ParamType::real,
                                          .has_minimum = true,
                                          .has_maximum = true,
                                          .minimum = real_value(0.0),
                                          .maximum = real_value(40.0)};
    // The foam's void fraction, in (0, 1); the parser refuses both ends.
    constexpr ParamSchema kVoidFractionSchema{
        .type = ParamType::real,
        .description = param_string("Void fraction of the foam, in (0, 1) with both ends refused."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = real_value(0.0),
        .maximum = real_value(1.0),
        .exclusive_minimum = true,
        .exclusive_maximum = true};
    constexpr ParamField kSurfacePatchFields[] = {
        {.name = param_string("spacing_m"), .schema = &kPositiveLengthSchema},
        {.name = param_string("max_extent_m"),
         .schema = &kPositiveLengthSchema,
         .has_default = true,
         .default_value = real_value(2000)},
        {.name = param_string("update_s"), .schema = &kPositiveTimeSchema},
        {.name = param_string("sea_temperature_c"), .schema = &kSeaTemperatureSchema},
        {.name = param_string("salinity_psu"), .schema = &kSalinitySchema},
        {.name = param_string("roughness"), .schema = &kRoughnessSchema},
        {.name = param_string("sample_every_pulse"), .schema = &kBooleanSchema},
        {.name = param_string("foam_void_fraction"), .schema = &kVoidFractionSchema}};
    constexpr ParamSchema kSurfacePatchSchema{
        .type = ParamType::object,
        .description = param_string(
            "The surface in the ray tracer (with the surface slot bound): a fixed-topology grid "
            "of the surface's label lattice at spacing_m (> 0; default the surface model's "
            "preferred spacing, else 0.5; the surface is sampled below k_max = pi / spacing_m) "
            "per cluster of meshes at each anchor, at most max_extent_m (default 2000) on a "
            "side (a calm specular reach beyond it is refused). A moving surface (a sea, with "
            "orbital velocity and spectral moments; planned at mean level 0) has its vertices "
            "sampled every update_s (> 0, default T_min / 50, T_min the period of the highest "
            "resolved wave present) and linear in between, or at every pulse with "
            "sample_every_pulse (default false); a static surface (elevation without orbital "
            "velocity or spectrum) is sampled once, at the first transmission, with zero "
            "velocity, and refuses update_s and sample_every_pulse. Materials: the surface "
            "model's (ISurfaceReflectivity) per lattice cell, else the default material, "
            "sea-water Fresnel at sea_temperature_c (-2..29, default 15) and salinity_psu "
            "(0..40, default 35), refused with a model's own materials; either times the "
            "roughness reduction of the sub-grid height, miller_brown (default) or ament. "
            "A sea with a wake's film, bubbles or foam changes each face: the film damps the "
            "sub-grid roughness, bubbles lower the permittivity and foam reflects with the "
            "permittivity of foam of void fraction foam_void_fraction (in (0, 1), no default, "
            "required when the surface provides foam coverage). Refused without the surface "
            "slot."),
        .fields = kSurfacePatchFields,
        .field_count = std::size(kSurfacePatchFields)};
    constexpr ParamField kSceneFieldsOnly[] = {
        {.name = param_string("surface_patch"), .schema = &kSurfacePatchSchema},
        {.name = param_string("anchor_max_s"), .schema = &kPositiveTimeSchema},
        {.name = param_string("diagnostics"),
         .schema = &kBooleanSchema,
         .has_default = true,
         .default_value = boolean_value(false)}};
    // sbr's fields, max_paths_per_row optional (default 2^23 with a surface), then the
    // scene's own.
    constexpr std::array<ParamField, std::size(kSbrFields) + std::size(kSceneFieldsOnly)>
        kSceneSbrFields = [] {
          std::array<ParamField, std::size(kSbrFields) + std::size(kSceneFieldsOnly)> fields =
              joined(kSbrFields, kSceneFieldsOnly);
          for (ParamField& field : fields)
            if (field.schema == &kPathsPerRowSchema) field.required = false;
          return fields;
        }();
    constexpr ParamSchema kSceneSbr{
        .type = ParamType::object,
        .description = param_string(
            "SBR over every bound mesh at once (repeated slot meshes), each posed per TX row by "
            "its own kinematics: the curf.complex_scene.po carriers of every mesh, shadowed "
            "by every mesh, then max_paths_per_row path slots (required without a surface; "
            "default 2^23 with one) whose face sequences may cross between meshes. The controls "
            "are sbr's; discovery anchors cover the "
            "look directions in every mesh's frame at once, and anchor_max_s (> 0, unset: "
            "unlimited, or T_min / 40 with a moving surface) adds anchors so that consecutive "
            "ones are at most that far apart in time. With the surface slot bound (any "
            "IEnvironmentModel with elevation: a sea, or a static surface such as a land "
            "model), the surface (surface_patch) joins the ray tracing: its faces reflect but "
            "carry no PO, and only paths with a mesh face count. diagnostics (default false) "
            "logs one JSON line with the discovery "
            "anchors and candidate counts. Path carriers move at half the rate of change of "
            "their exact path length."),
        .fields = kSceneSbrFields.data(),
        .field_count = kSceneSbrFields.size()};
  }  // namespace

  const ParamSchema& mesh_schema() noexcept { return kMesh; }

  const ParamSchema& points_schema() noexcept { return kPoints; }

  const ParamSchema& po_schema() noexcept { return kPo; }

  const ParamSchema& sbr_schema() noexcept { return kSbr; }

  const ParamSchema& table_schema() noexcept { return kTable; }

  const ParamSchema& scene_sbr_schema() noexcept { return kSceneSbr; }
}  // namespace curf::complex_scene
