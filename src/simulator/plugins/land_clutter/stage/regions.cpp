// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "stage/regions.hpp"

#include <algorithm>
#include <cmath>
#include <curf/simulation/land/internal_motion.hpp>
#include <limits>
#include <string_view>

namespace curf::land_clutter {
  namespace {
    // A number, finite or not: the callers check finiteness and name the path.
    double any_number(const Params& value) {
      require(value.kind == ParamKind::real || value.kind == ParamKind::integer,
              "parameter must be a number");
      return value.kind == ParamKind::real ? value.value.real
                                           : static_cast<double>(value.value.integer);
    }

    // An [a, b] pair of numbers.
    std::array<double, 2> pair(const Params& value) {
      const ParamList items = list(value, 2, 2);
      return {any_number(items.data[0]), any_number(items.data[1])};
    }

    std::vector<double> numbers(const Params& value) {
      const ParamList items = list(value, 0, std::numeric_limits<std::size_t>::max());
      std::vector<double> result(items.size);
      for (std::size_t i = 0; i < items.size; ++i) result[i] = number(items.data[i]);
      return result;
    }

    void parse_shape(std::size_t region, const Params& shape, RegionSpec& out) {
      const Params* annulus = find(shape, "annulus");
      const Params* polygon = find(shape, "polygon");
      if ((annulus != nullptr) == (polygon != nullptr))
        throw formatted(StatusCode::invalid_argument,
                        "$.params.regions[%zu].shape: give exactly one of annulus or polygon",
                        region);
      if (polygon) {
        out.kind = ShapeKind::polygon;
        const ParamList vertices = list(*polygon, 0, std::numeric_limits<std::size_t>::max());
        if (vertices.size < 3 || vertices.size > kMaxPolygonVertices)
          throw formatted(StatusCode::invalid_argument,
                          "$.params.regions[%zu].shape.polygon: a polygon needs 3 to 1024 vertices",
                          region);
        out.polygon.resize(vertices.size);
        for (std::size_t k = 0; k < vertices.size; ++k) out.polygon[k] = pair(vertices.data[k]);
        check_polygon(region, out.polygon);
        return;
      }
      out.kind = ShapeKind::annulus;
      Annulus& value = out.annulus;
      const std::array<double, 2> center = pair(get(*annulus, "center_m"));
      const std::array<double, 2> range = pair(get(*annulus, "range_m"));
      value.center_x_m = center[0];
      value.center_y_m = center[1];
      value.range_min_m = range[0];
      value.range_max_m = range[1];
      if (!finite_coordinate(center[0]) || !finite_coordinate(center[1]))
        throw formatted(
            StatusCode::invalid_argument,
            "$.params.regions[%zu].shape.annulus.center_m: the center must lie within 1e9 m "
            "of the origin",
            region);
      if (!(range[0] >= 0) || !(range[1] > range[0]) || !(range[1] <= kMaxCoordinateM))
        throw formatted(StatusCode::invalid_argument,
                        "$.params.regions[%zu].shape.annulus.range_m: need 0 <= min < max <= 1e9 m",
                        region);
      if (const Params* azimuth = find(*annulus, "azimuth_deg")) {
        const std::array<double, 2> span = pair(*azimuth);
        const double width = span[1] - span[0];
        if (!(width > 0) || !(width <= kDegreesPerTurn) || !(std::abs(span[0]) <= 1e6))
          throw formatted(
              StatusCode::invalid_argument,
              "$.params.regions[%zu].shape.annulus.azimuth_deg: need 0 < max - min <= 360",
              region);
        value.azimuth_min_deg = span[0];
        value.azimuth_span_deg = width;
        value.full = width == kDegreesPerTurn;
      }
    }

    void parse_terrain(std::size_t region, const Params& terrain, RegionSpec& out) {
      const Params* preset = find(terrain, "preset");
      const Params* gamma = find(terrain, "gamma_db");
      const Params* table = find(terrain, "sigma0_table");
      const int given = static_cast<int>(preset != nullptr) + static_cast<int>(gamma != nullptr) +
                        static_cast<int>(table != nullptr);
      if (given != 1)
        throw formatted(StatusCode::invalid_argument,
                        "$.params.regions[%zu].terrain: give exactly one of preset, gamma_db or "
                        "sigma0_table",
                        region);
      ReflectivitySpec& spec = out.terrain;
      if (preset) {
        spec.kind = ReflectivitySpec::Kind::preset;
        const ParamString name = text(*preset);
        if (!is_ok(parse_terrain_preset(std::string_view(name.data, name.size), spec.preset)))
          throw formatted(StatusCode::invalid_argument,
                          "$.params.regions[%zu].terrain.preset: unknown terrain preset",
                          region);
        return;
      }
      if (gamma) {
        spec.kind = ReflectivitySpec::Kind::gamma;
        spec.gamma_db = number(*gamma);
        return;
      }
      spec.kind = ReflectivitySpec::Kind::table;
      spec.grazing_deg = numbers(get(*table, "grazing_deg"));
      spec.sigma0_db = numbers(get(*table, "sigma0_db"));
      // A table does not depend on the carrier; check its rules now.
      ReflectivityTable built{};
      const Status status = build_reflectivity_table(spec, 1e9, built);
      if (!is_ok(status))
        throw formatted(status.code,
                        "$.params.regions[%zu].terrain.sigma0_table: %s",
                        region,
                        status.message);
    }

    void parse_distribution(std::size_t region, const Params& distribution, RegionSpec& out) {
      const ParamString family = text(get(distribution, "family"));
      const std::string_view name(family.data, family.size);
      const Params* shape = find(distribution, "shape");
      DistributionDefault& value = out.distribution;
      if (name == "rayleigh") {
        if (shape)
          throw formatted(StatusCode::invalid_argument,
                          "$.params.regions[%zu].distribution.shape: rayleigh takes no shape",
                          region);
        value = {DistributionFamily::rayleigh, 0.0};
        return;
      }
      if (name == "k")
        value.family = DistributionFamily::k;
      else if (name == "weibull")
        value.family = DistributionFamily::weibull;
      else if (name == "lognormal")
        value.family = DistributionFamily::lognormal;
      else
        throw formatted(StatusCode::invalid_argument,
                        "$.params.regions[%zu].distribution.family: unknown family",
                        region);
      if (!shape)
        throw formatted(
            StatusCode::invalid_argument,
            "$.params.regions[%zu].distribution.shape: k, weibull and lognormal need a shape",
            region);
      value.shape = any_number(*shape);
      const double low = value.family == DistributionFamily::k         ? kMinimumKShape
                         : value.family == DistributionFamily::weibull ? kMinimumWeibullShape
                                                                       : kMinimumLognormalShape;
      const double high = value.family == DistributionFamily::k         ? kMaximumKShape
                          : value.family == DistributionFamily::weibull ? kMaximumWeibullShape
                                                                        : kMaximumLognormalShape;
      if (!(value.shape >= low && value.shape <= high))
        throw formatted(StatusCode::invalid_argument,
                        "$.params.regions[%zu].distribution.shape: the %.*s shape must lie in "
                        "[%g, %g]",
                        region,
                        static_cast<int>(name.size()),
                        name.data(),
                        low,
                        high);
    }

    RegionSpec parse_region(std::size_t region, const Params& value) {
      RegionSpec out{};
      parse_shape(region, get(value, "shape"), out);
      parse_terrain(region, get(value, "terrain"), out);
      if (const Params* distribution = find(value, "distribution"))
        parse_distribution(region, *distribution, out);

      out.wind_mps = real(value, "wind_mps", 0);
      if (out.wind_mps != 0) {
        // The wind range does not depend on the carrier; the carrier is checked at bind.
        InternalMotion motion{};
        const Status status = billingsley_internal_motion(out.wind_mps, 1e9, motion);
        if (!is_ok(status))
          throw formatted(status.code,
                          "$.params.regions[%zu].wind_mps: %s",
                          region,
                          status.message);
      }

      if (const Params* spacing = find(value, "patch_spacing_m")) {
        out.auto_spacing = false;
        out.spacing_m = number(*spacing);
        if (!(out.spacing_m > 0) || !(out.spacing_m <= kMaxSpacingM))
          throw formatted(
              StatusCode::invalid_argument,
              "$.params.regions[%zu].patch_spacing_m: the spacing must lie in (0, 1e5] m",
              region);
      }
      const std::int64_t seed = integer(value, "seed", 0);
      if (seed < 0)
        throw formatted(StatusCode::invalid_argument,
                        "$.params.regions[%zu].seed: the seed must be nonnegative",
                        region);
      out.seed = static_cast<std::uint64_t>(seed);
      return out;
    }

    // Azimuth test of an annulus: (az - min) mod 360 within the span.
  }  // namespace

  ClutterSpec parse_clutter(const Params& params) {
    ClutterSpec spec{};
    spec.max_patches = integer(params, "max_patches", 100000);
    if (spec.max_patches < 1 || spec.max_patches > std::numeric_limits<std::int32_t>::max())
      throw formatted(StatusCode::invalid_argument,
                      "$.params.max_patches: need 1 <= max_patches < 2^31");
    const std::int64_t phasors = integer(params, "motion_phasors", 32);
    if (phasors < 1 || phasors > 1024)
      throw formatted(StatusCode::invalid_argument,
                      "$.params.motion_phasors: need 1 to 1024 phasors");
    spec.motion_phasors = static_cast<std::int32_t>(phasors);
    if (const Params* span = find(params, "receive_span")) {
      const ParamString mode = text(*span);
      const std::string_view name(mode.data, mode.size);
      if (name != "hull" && name != "unbounded")
        throw formatted(StatusCode::invalid_argument,
                        "$.params.receive_span: give hull or unbounded");
      spec.unbounded_span = name == "unbounded";
    }
    if (const Params* reference = find(params, "motion_reference_epoch_gps_ns")) {
      spec.has_motion_reference = true;
      spec.motion_reference_epoch_gps_ns = integer(*reference);
    }
    const ParamList regions = list(get(params, "regions"), 0, kMaxRegions);
    if (regions.size == 0)
      throw formatted(StatusCode::invalid_argument, "$.params.regions: give at least one region");
    spec.regions.reserve(regions.size);
    for (std::size_t i = 0; i < regions.size; ++i)
      spec.regions.push_back(parse_region(i, regions.data[i]));
    return spec;
  }

}  // namespace curf::land_clutter
