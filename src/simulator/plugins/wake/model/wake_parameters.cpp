// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The schema of curf.wake.vessels and the reader of its validated parameters. The
 * schema fixes the keys and types; the reader checks the ranges, with messages that name the
 * key.
 */
#include "model/wake_parameters.hpp"

#include <cmath>
#include <iterator>
#include <limits>

namespace curf::wake {
  namespace {
    constexpr Params kZero = real_value(0.0);
    constexpr Params kOne = real_value(1.0);

    // ---- Schema ----

    constexpr ParamSchema kSwitchSchema{.type = ParamType::boolean};
    constexpr ParamField kComponentFields[] = {
        {.name = param_string("kelvin"), .schema = &kSwitchSchema},
        {.name = param_string("film"), .schema = &kSwitchSchema},
        {.name = param_string("bubbles"), .schema = &kSwitchSchema},
        {.name = param_string("foam"), .schema = &kSwitchSchema}};
    constexpr ParamSchema kComponentsSchema{
        .type = ParamType::object,
        .description =
            param_string("Wake components: kelvin (Kelvin waves), film (surfactant film), "
                         "bubbles and foam (stern foam), each a boolean (default true). "
                         "With bubbles on, only vessels whose vessels entry gives "
                         "bubble_source_m emit bubbles."),
        .fields = kComponentFields,
        .field_count = std::size(kComponentFields)};

    constexpr ParamSchema kMaxAgeSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::time,
        .description =
            param_string("Cap on the wake history length in s, finite and > 0 (default: no "
                         "cap; the queried regions must then be bounded).")};

    constexpr ParamSchema kFadeThresholdSchema{
        .type = ParamType::real,
        .description =
            param_string("Bragg contrast in dB below which the film counts as faded, which "
                         "sets its history T_D; finite and >= 0, 0 never fades and then "
                         "needs max_age_s (default 0.2)."),
        .has_minimum = true,
        .minimum = kZero};

    constexpr Params kEvaluationValues[] = {string_value("per_pulse"), string_value("frozen")};
    constexpr ParamSchema kEvaluationSchema{
        .type = ParamType::string,
        .description =
            param_string("per_pulse evaluates the wake at every sample time; frozen computes "
                         "it once at a reference epoch and moves it with each ship (default "
                         "per_pulse)."),
        .enum_values = kEvaluationValues,
        .enum_count = std::size(kEvaluationValues)};

    constexpr ParamSchema kFrozenEpochSchema{
        .type = ParamType::integer,
        .description = param_string("GPS reference epoch of the frozen evaluation in ns; only with "
                                    "evaluation frozen (default: the run center).")};

    constexpr ParamSchema kMeshIdSchema{
        .type = ParamType::integer,
        .description = param_string("The mesh id of a vessel bound to the vessels slot.")};
    // Per-vessel overrides. Each replaces one value of the vessel's wake rules, which come
    // from its rest waterline length L and beam B and its water-relative speed U.
    constexpr ParamSchema kInitialWidthSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string(
            "Initial dark-wake width (the Gaussian sigma0) in m, finite and > 0 (default "
            "1.1559 B)."),
        .has_minimum = true,
        .minimum = kZero,
        .exclusive_minimum = true};
    constexpr ParamSchema kDiffusivitySchema{
        .type = ParamType::real,
        .description =
            param_string("Wake diffusivity K in m^2/s, the width's diffusive growth, finite "
                         "and >= 0 (default 0.055236 U B^2 / L)."),
        .has_minimum = true,
        .minimum = kZero};
    constexpr ParamSchema kEntrainmentSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::speed,
        .description =
            param_string("Entrainment speed w_e in m/s, the width's linear growth, finite "
                         "and >= 0 (default 0)."),
        .has_minimum = true,
        .minimum = kZero};
    constexpr ParamSchema kFilmSourceSchema{
        .type = ParamType::real,
        .description =
            param_string("Surfactant film deposited per unit track length M_f0 in mol/m, "
                         "finite and >= 0 (default: half the calibrated deposit, which "
                         "puts the straight-track centerline film peak at half the "
                         "saturation excess)."),
        .has_minimum = true,
        .minimum = kZero};
    constexpr ParamSchema kFilmYieldSchema{
        .type = ParamType::real,
        .description =
            param_string("Film yield of the rising bubbles Y_s in mol/m^2; the film they "
                         "add per unit track length is Y_s bubble_source_m, so "
                         "bubble_source_m is required with it. Finite and >= 0 (default: "
                         "the bubbles add the other half of the calibrated deposit)."),
        .has_minimum = true,
        .minimum = kZero};
    constexpr ParamSchema kFilmLifetimeSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::time,
        .description = param_string("Film lifetime tau_f in s, finite and > 0 (default 1671.04)."),
        .has_minimum = true,
        .minimum = kZero,
        .exclusive_minimum = true};
    constexpr ParamSchema kBubbleSourceSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description =
            param_string("Bubble content per unit track length M_b0 in m (the "
                         "void-fraction-weighted surface area per meter of track), finite "
                         "and >= 0. No default: a vessel without it emits no bubbles."),
        .has_minimum = true,
        .minimum = kZero};
    constexpr ParamSchema kBubbleLifetimeSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::time,
        .description = param_string("Bubble lifetime tau_b in s, finite and > 0 (default 150)."),
        .has_minimum = true,
        .minimum = kZero,
        .exclusive_minimum = true};
    constexpr ParamSchema kFoamCoverageSchema{
        .type = ParamType::real,
        .description = param_string("Stern foam coverage f0 at the stern, a fraction in [0, 1] "
                                    "(default 1)."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = kZero,
        .maximum = kOne};
    constexpr ParamSchema kFoamWidthSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::length,
        .description = param_string("Stern foam width sigma_foam in m, finite and > 0 (default "
                                    "B / 2.355, a full width at half maximum of B)."),
        .has_minimum = true,
        .minimum = kZero,
        .exclusive_minimum = true};
    constexpr ParamSchema kFoamLifetimeSchema{
        .type = ParamType::real,
        .dimension = ParamDimension::time,
        .description = param_string("Stern foam lifetime tau_foam in s, finite and > 0 (default "
                                    "min(2 B / (U ln 10), 10.4 s))."),
        .has_minimum = true,
        .minimum = kZero,
        .exclusive_minimum = true};
    constexpr ParamSchema kAmplitudeScaleSchema{
        .type = ParamType::real,
        .description =
            param_string("Kelvin amplitude scale of this vessel's thin-ship source, finite and "
                         "> 0 (default 0.407, the global calibration; 1 is uncalibrated "
                         "thin-ship theory)."),
        .has_minimum = true,
        .minimum = kZero,
        .exclusive_minimum = true};
    constexpr ParamField kVesselFields[] = {
        {.name = param_string("mesh_id"), .schema = &kMeshIdSchema, .required = true},
        {.name = param_string("initial_width_m"), .schema = &kInitialWidthSchema},
        {.name = param_string("diffusivity_m2_s"), .schema = &kDiffusivitySchema},
        {.name = param_string("entrainment_m_s"), .schema = &kEntrainmentSchema},
        {.name = param_string("film_source_mol_m"), .schema = &kFilmSourceSchema},
        {.name = param_string("film_yield_mol_m2"), .schema = &kFilmYieldSchema},
        {.name = param_string("film_lifetime_s"), .schema = &kFilmLifetimeSchema},
        {.name = param_string("bubble_source_m"), .schema = &kBubbleSourceSchema},
        {.name = param_string("bubble_lifetime_s"), .schema = &kBubbleLifetimeSchema},
        {.name = param_string("foam_coverage"), .schema = &kFoamCoverageSchema},
        {.name = param_string("foam_width_m"), .schema = &kFoamWidthSchema},
        {.name = param_string("foam_lifetime_s"), .schema = &kFoamLifetimeSchema},
        {.name = param_string("kelvin_amplitude_scale"), .schema = &kAmplitudeScaleSchema}};
    constexpr ParamSchema kVesselSchema{
        .type = ParamType::object,
        .description = param_string("Overrides of one vessel's wake parameters, keyed by mesh_id."),
        .fields = kVesselFields,
        .field_count = std::size(kVesselFields)};
    constexpr ParamSchema kVesselsSchema{
        .type = ParamType::list,
        .description = param_string("Per-vessel parameter overrides; each mesh_id appears once "
                                    "(default [])."),
        .element = &kVesselSchema};

    constexpr ParamSchema kKelvinCapSchema{
        .type = ParamType::real,
        .description =
            param_string("Cap of the Kelvin field's wavenumber band in rad/m, finite and > 0; "
                         "a sample's k_max below it drops more (default 2 pi)."),
        .has_minimum = true,
        .minimum = kZero,
        .exclusive_minimum = true};
    constexpr ParamSchema kKelvinHistorySchema{
        .type = ParamType::real,
        .dimension = ParamDimension::time,
        .description =
            param_string("Kelvin history in s, finite and > 0 (default: the horizon measured "
                         "for the queried regions).")};
    constexpr ParamSchema kRefinementLevelSchema{.type = ParamType::integer};
    constexpr ParamField kRefinementFields[] = {
        {.name = param_string("x"), .schema = &kRefinementLevelSchema},
        {.name = param_string("z"), .schema = &kRefinementLevelSchema},
        {.name = param_string("t"), .schema = &kRefinementLevelSchema}};
    constexpr ParamSchema kKelvinRefinementSchema{
        .type = ParamType::object,
        .description =
            param_string("Kelvin source refinement: x and z double the panel counts and t halves "
                         "the history step that many times, each an integer in [0, 3] (default "
                         "0)."),
        .fields = kRefinementFields,
        .field_count = std::size(kRefinementFields)};

    constexpr ParamSchema kDiagnosticsSchema{
        .type = ParamType::boolean,
        .description = param_string("Log a diagnostics record after prepare and after each "
                                    "reservation (default false).")};

    constexpr ParamField kWakeFields[] = {
        {.name = param_string("components"), .schema = &kComponentsSchema},
        {.name = param_string("max_age_s"), .schema = &kMaxAgeSchema},
        {.name = param_string("fade_threshold_db"), .schema = &kFadeThresholdSchema},
        {.name = param_string("evaluation"), .schema = &kEvaluationSchema},
        {.name = param_string("frozen_epoch_gps_ns"), .schema = &kFrozenEpochSchema},
        {.name = param_string("vessels"), .schema = &kVesselsSchema},
        {.name = param_string("diagnostics"), .schema = &kDiagnosticsSchema},
        {.name = param_string("kelvin_k_max_rad_m"), .schema = &kKelvinCapSchema},
        {.name = param_string("kelvin_history_s"), .schema = &kKelvinHistorySchema},
        {.name = param_string("kelvin_refinement"), .schema = &kKelvinRefinementSchema}};
    constexpr ParamSchema kWakeModelSchema{
        .type = ParamType::object,
        .description =
            param_string("Ship wakes over a base sea: Kelvin waves, the surfactant film, "
                         "bubbles and stern foam of every bound vessel."),
        .fields = kWakeFields,
        .field_count = std::size(kWakeFields)};

    // ---- Ranges ----

    constexpr double kInfinity = std::numeric_limits<double>::infinity();

    // A vessel parameter's key and range [minimum, maximum], the minimum excluded when
    // open_minimum is set.
    struct VesselRange {
      const char* key;
      double minimum;
      bool open_minimum;
      double maximum;
      const char* message;
    };

    constexpr VesselRange kVesselRanges[kVesselParameterCount] = {
        {"initial_width_m",
         0.0,
         true,
         kInfinity,
         "curf.wake.vessels vessels initial_width_m must be > 0"},
        {"diffusivity_m2_s",
         0.0,
         false,
         kInfinity,
         "curf.wake.vessels vessels diffusivity_m2_s must be >= 0"},
        {"entrainment_m_s",
         0.0,
         false,
         kInfinity,
         "curf.wake.vessels vessels entrainment_m_s must be >= 0"},
        {"film_source_mol_m",
         0.0,
         false,
         kInfinity,
         "curf.wake.vessels vessels film_source_mol_m must be >= 0"},
        {"film_yield_mol_m2",
         0.0,
         false,
         kInfinity,
         "curf.wake.vessels vessels film_yield_mol_m2 must be >= 0"},
        {"film_lifetime_s",
         0.0,
         true,
         kInfinity,
         "curf.wake.vessels vessels film_lifetime_s must be > 0"},
        {"bubble_source_m",
         0.0,
         false,
         kInfinity,
         "curf.wake.vessels vessels bubble_source_m must be >= 0"},
        {"bubble_lifetime_s",
         0.0,
         true,
         kInfinity,
         "curf.wake.vessels vessels bubble_lifetime_s must be > 0"},
        {"foam_coverage",
         0.0,
         false,
         1.0,
         "curf.wake.vessels vessels foam_coverage must be in [0, 1]"},
        {"foam_width_m",
         0.0,
         true,
         kInfinity,
         "curf.wake.vessels vessels foam_width_m must be > 0"},
        {"foam_lifetime_s",
         0.0,
         true,
         kInfinity,
         "curf.wake.vessels vessels foam_lifetime_s must be > 0"},
        {"kelvin_amplitude_scale",
         0.0,
         true,
         kInfinity,
         "curf.wake.vessels vessels kelvin_amplitude_scale must be > 0"},
    };

    bool in_range(const VesselRange& range, double value) noexcept {
      const bool above = range.open_minimum ? value > range.minimum : value >= range.minimum;
      return std::isfinite(value) && above && value <= range.maximum;
    }

    bool flag(const Params& value, const char* message) {
      require(value.kind == ParamKind::boolean, message);
      return value.value.boolean;
    }

    WakeComponents read_components(const Params& object) {
      constexpr const char* message = "curf.wake.vessels components must be booleans";
      WakeComponents components;
      if (const Params* value = find(object, "kelvin")) components.kelvin = flag(*value, message);
      if (const Params* value = find(object, "film")) components.film = flag(*value, message);
      if (const Params* value = find(object, "bubbles")) components.bubbles = flag(*value, message);
      if (const Params* value = find(object, "foam")) components.foam = flag(*value, message);
      return components;
    }

    double positive_number(const Params& value, const char* message) {
      require(value.kind == ParamKind::real || value.kind == ParamKind::integer, message);
      const double number = value.kind == ParamKind::real
                                ? value.value.real
                                : static_cast<double>(value.value.integer);
      require(std::isfinite(number) && number > 0.0, message);
      return number;
    }

    KelvinRefinement read_refinement(const Params& object) {
      constexpr const char* message =
          "curf.wake.vessels kelvin_refinement x, z and t must be integers in [0, 3]";
      require(object.kind == ParamKind::object, message);
      KelvinRefinement refinement;
      int* const levels[3] = {&refinement.x, &refinement.z, &refinement.t};
      const char* const keys[3] = {"x", "z", "t"};
      for (int index = 0; index < 3; ++index) {
        const Params* value = find(object, keys[index]);
        if (value == nullptr) continue;
        require(value->kind == ParamKind::integer && value->value.integer >= 0 &&
                    value->value.integer <= 3,
                message);
        *levels[index] = static_cast<int>(value->value.integer);
      }
      return refinement;
    }

    VesselOverrides read_vessel(const Params& object) {
      VesselOverrides vessel;
      vessel.mesh_id = integer(get(object, "mesh_id"));
      for (std::size_t index = 0; index < kVesselParameterCount; ++index) {
        const VesselRange& range = kVesselRanges[index];
        const Params* value = find(object, range.key);
        if (value == nullptr) continue;
        require(value->kind == ParamKind::real || value->kind == ParamKind::integer, range.message);
        const double number = value->kind == ParamKind::real
                                  ? value->value.real
                                  : static_cast<double>(value->value.integer);
        require(in_range(range, number), range.message);
        vessel.values[index] = number;
      }
      return vessel;
    }
  }  // namespace

  const ParamSchema& wake_schema() noexcept { return kWakeModelSchema; }

  WakeParameters read_wake_parameters(const Params& params) {
    require(params.kind == ParamKind::object, "curf.wake.vessels parameters must be an object");
    WakeParameters parameters;
    if (const Params* components = find(params, "components")) {
      require(components->kind == ParamKind::object,
              "curf.wake.vessels components must be an object");
      parameters.components = read_components(*components);
    }
    if (const Params* value = find(params, "max_age_s")) {
      require(value->kind == ParamKind::real || value->kind == ParamKind::integer,
              "curf.wake.vessels max_age_s must be a number");
      const double max_age_s = value->kind == ParamKind::real
                                   ? value->value.real
                                   : static_cast<double>(value->value.integer);
      require(std::isfinite(max_age_s) && max_age_s > 0.0,
              "curf.wake.vessels max_age_s must be finite and > 0");
      parameters.max_age_s = max_age_s;
    }
    if (const Params* value = find(params, "fade_threshold_db")) {
      require(value->kind == ParamKind::real || value->kind == ParamKind::integer,
              "curf.wake.vessels fade_threshold_db must be a number");
      const double threshold = value->kind == ParamKind::real
                                   ? value->value.real
                                   : static_cast<double>(value->value.integer);
      require(std::isfinite(threshold) && threshold >= 0.0,
              "curf.wake.vessels fade_threshold_db must be finite and >= 0");
      parameters.fade_threshold_db = threshold;
    }
    if (const Params* value = find(params, "evaluation")) {
      require(value->kind == ParamKind::string &&
                  (equal(value->value.string, "per_pulse") || equal(value->value.string, "frozen")),
              "curf.wake.vessels evaluation must be per_pulse or frozen");
      parameters.evaluation =
          equal(value->value.string, "frozen") ? Evaluation::frozen : Evaluation::per_pulse;
    }
    if (const Params* value = find(params, "frozen_epoch_gps_ns")) {
      require(value->kind == ParamKind::integer,
              "curf.wake.vessels frozen_epoch_gps_ns must be an integer");
      require(parameters.evaluation == Evaluation::frozen,
              "curf.wake.vessels frozen_epoch_gps_ns applies only to evaluation frozen");
      parameters.frozen_epoch_gps_ns = value->value.integer;
    }
    if (const Params* value = find(params, "vessels")) {
      require(value->kind == ParamKind::list, "curf.wake.vessels vessels must be a list");
      for (std::size_t index = 0; index < value->value.list.size; ++index) {
        const Params& entry = value->value.list.data[index];
        require(entry.kind == ParamKind::object,
                "curf.wake.vessels vessels entries must be objects with a mesh_id");
        const VesselOverrides vessel = read_vessel(entry);
        for (const VesselOverrides& earlier : parameters.vessels)
          require(earlier.mesh_id != vessel.mesh_id,
                  "curf.wake.vessels vessels mesh_id values must be unique");
        parameters.vessels.push_back(vessel);
      }
    }
    if (const Params* value = find(params, "diagnostics"))
      parameters.diagnostics = flag(*value, "curf.wake.vessels diagnostics must be a boolean");
    if (const Params* value = find(params, "kelvin_k_max_rad_m"))
      parameters.kelvin_k_max_rad_m =
          positive_number(*value, "curf.wake.vessels kelvin_k_max_rad_m must be finite and > 0");
    if (const Params* value = find(params, "kelvin_history_s"))
      parameters.kelvin_history_s =
          positive_number(*value, "curf.wake.vessels kelvin_history_s must be finite and > 0");
    if (const Params* value = find(params, "kelvin_refinement"))
      parameters.kelvin_refinement = read_refinement(*value);
    // T_D bounds the film alone; bubbles and foam keep finite windows of their own.
    require(
        parameters.fade_threshold_db > 0.0 || parameters.max_age_s || !parameters.components.film,
        "curf.wake.vessels fade_threshold_db 0 never lets the film fade; set max_age_s");
    return parameters;
  }
}  // namespace curf::wake
