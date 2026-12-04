// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Scenario expansion: every example scenario expands to parseable pipeline YAML, and
 * invalid scenarios fail at the `$.path` of the offending key.
 *
 * Usage: curf_scenario_test REPOSITORY_ROOT. Composition of the expanded
 * examples is checked separately through curf-run --validate.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <curf/simulation/sar/fd_sar_support.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/config/tree.hpp>
#include <curf/simulator/scenario/scenario.hpp>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {
  using namespace curf;

  int failures = 0;

  void check(bool condition, const std::string& what) {
    if (condition) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }

  std::string read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
  }

  struct Expansion {
    Status status{};
    config::Error error{};
    std::string yaml;
  };

  Expansion expand(const std::string& source,
                   std::vector<std::pair<std::string, std::string>> sets = {}) {
    std::vector<scenario::ScenarioOverride> overrides;
    for (const std::pair<std::string, std::string>& set : sets)
      overrides.push_back({param_string(set.first), param_string(set.second)});
    Expansion result;
    scenario::ScenarioText* output = nullptr;
    const scenario::RunIdentity identity{101, 202, 3};
    result.status = scenario::expand(param_string(source),
                                     overrides.data(),
                                     overrides.size(),
                                     identity,
                                     output,
                                     result.error);
    if (output) {
      const ParamString text = scenario::text(*output);
      result.yaml.assign(text.data, text.size);
      scenario::destroy_text(output);
    }
    return result;
  }

  // The expanded text parses as YAML and names every expected stage.
  void check_example(const std::string& root,
                     const std::string& path,
                     std::initializer_list<std::string_view> stages) {
    const std::string source = read_file(root + "/" + path);
    check(!source.empty(), path + ": readable");
    check(scenario::is_scenario(param_string(source)), path + ": is a scenario");

    const Expansion first = expand(source);
    check(is_ok(first.status),
          path + ": expands (" + first.error.path + ": " + first.error.message + ")");
    check(expand(source).yaml == first.yaml, path + ": expansion is deterministic");
    check(first.yaml.rfind("curf:\n  schema: 1\n", 0) == 0, path + ": pipeline schema header");

    config::Document* parsed = nullptr;
    config::Error error{};
    check(is_ok(config::parse_yaml_tree(param_string(first.yaml), parsed, error)),
          path + ": expansion parses (" + error.path + ": " + error.message + ")");
    config::destroy_document(parsed);
    for (const std::string_view stage : stages)
      check(first.yaml.find("\n  " + std::string(stage) + ":\n") != std::string::npos,
            path + ": stage " + std::string(stage));
  }

  // A minimal valid PD scenario; the negative cases edit it.
  const std::string kMinimal = R"(curf: {scenario: 1}
mode: pd
epoch_gps_ns: 1400000000000000000
scene:
  targets: [{id: 1, position_m: [30, 0, 0]}]
radar:
  carrier_hz: 77.0e9
  pulses: 4
  prf_hz: 20000
  samples: 64
  sample_rate_hz: 1.0e8
  waveform: {family: barker13, chip_duration: 1.0e-8}
output: {dir: out}
)";

  std::string replace(std::string text, const std::string& from, const std::string& to) {
    const std::size_t at = text.find(from);
    if (at != std::string::npos) text.replace(at, from.size(), to);
    return text;
  }

  void check_error(const std::string& name,
                   const std::string& source,
                   std::vector<std::pair<std::string, std::string>> sets,
                   const std::string& path,
                   const std::string& message) {
    const Expansion result = expand(source, std::move(sets));
    check(!is_ok(result.status), name + ": rejected");
    check(result.yaml.empty(), name + ": no output on failure");
    check(result.error.path == path, name + ": path " + result.error.path + " (want " + path + ")");
    check(std::string(result.error.message).find(message) != std::string::npos,
          name + ": message '" + result.error.message + "' (want '" + message + "')");
  }

  bool contains(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
  }

  // The values a triangle grid refusal suggests ("such as <key> A (N samples) or B (N + 1
  // samples)"), as written in the message.
  std::vector<std::string> suggestions(const std::string& message) {
    std::vector<std::string> values;
    std::size_t at = message.find("such as ");
    if (at == std::string::npos) return values;
    at = message.find(' ', at + 8);  // past the key
    while (at != std::string::npos) {
      const std::size_t end = message.find(' ', at + 1);
      values.push_back(message.substr(at + 1, end - at - 1));
      at = message.find(" or ", end);
      if (at != std::string::npos) at += 3;
    }
    return values;
  }

  // One clutter region in the scenario spelling; `extra` adds region keys.
  std::string clutter_section(const std::string& extra = "",
                              const std::string& terrain = "forest_low_relief") {
    return "{regions: [{shape: {annulus: {center_m: [0, 0], range_m: [100, 900]}}, terrain: " +
           terrain + (extra.empty() ? "" : ", " + extra) + "}]}";
  }

  // The clutter model's params block of an expansion (empty when absent).
  std::string clutter_model(const std::string& yaml) {
    const std::size_t begin = yaml.find("\n  clutter:\n    type: \"curf.land_clutter.clutter\"\n");
    if (begin == std::string::npos) return {};
    const std::size_t end = yaml.find("\n  propagation:\n", begin);
    return yaml.substr(begin, end - begin);
  }

  // Land clutter: spelling translation,
  // the scatter binding, target-free scenes, work limits, PD history and the
  // refusals at their scenario paths.
  void check_land_clutter(const std::string& root) {
    const auto with_clutter = [](const std::string& section,
                                 std::vector<std::pair<std::string, std::string>> sets = {}) {
      sets.insert(sets.begin(), {"clutter", section});
      return expand(kMinimal, std::move(sets));
    };

    // Terrain, wind, spacing, distribution, seed and max_patches translations.
    const Expansion preset = with_clutter(clutter_section());
    const std::string model = clutter_model(preset.yaml);
    check(is_ok(preset.status) && !model.empty(), "clutter expands to curf.land_clutter.clutter");
    check(contains(model, "          terrain:\n            preset: \"forest_low_relief\"\n"),
          "a preset name becomes {preset: name}");
    check(contains(model, "      max_patches: 100000\n"), "max_patches defaults to 100000");
    check(!contains(model, "wind_mps") && !contains(model, "patch_spacing_m") &&
              !contains(model, "distribution") && !contains(model, "seed"),
          "absent optional region keys stay absent");
    check(
        contains(model, "    models:\n      timeline: \"timeline\"\n      waveform: \"waveform\""),
        "clutter binds the timeline and waveform");
    check(contains(preset.yaml, "      mechanism: [\"points\", \"clutter\"]\n"),
          "targets and clutter bind [points, clutter]");
    check(contains(preset.yaml, "  truth_enabled: false\n"), "truth stays off with clutter");

    const Expansion gamma = with_clutter(clutter_section(
        "distribution: {family: weibull, shape: 1.5}, wind_mps: off, patch_spacing_m: auto, "
        "seed: 9",
        "{gamma_db: -12.5}"));
    const std::string gamma_model = clutter_model(gamma.yaml);
    check(is_ok(gamma.status) &&
              contains(gamma_model, "          terrain:\n            gamma_db: -12.5\n") &&
              contains(gamma_model,
                       "          distribution:\n            family: \"weibull\"\n"
                       "            shape: 1.5\n") &&
              contains(gamma_model, "          wind_mps: 0.0\n") &&
              !contains(gamma_model, "patch_spacing_m") &&
              contains(gamma_model, "          seed: 9\n"),
          "gamma_db, weibull, wind off, auto spacing and seed translate");

    const Expansion table = with_clutter(
        "{max_patches: 5000, regions: [{shape: {polygon: [[0, 0], [10, 0], [0, 10]]}, "
        "terrain: {sigma0_table: {grazing_deg: [1, 10], sigma0_db: [-30, -20]}}, wind_mps: 7.5, "
        "patch_spacing_m: 3}]}");
    const std::string table_model = clutter_model(table.yaml);
    check(is_ok(table.status) && contains(table_model, "      max_patches: 5000\n") &&
              contains(table_model,
                       "            sigma0_table:\n              grazing_deg: [1, 10]\n"
                       "              sigma0_db: [-30, -20]\n") &&
              contains(table_model, "          wind_mps: 7.5\n") &&
              contains(table_model, "          patch_spacing_m: 3\n") &&
              contains(table_model, "            polygon: [[0, 0], [10, 0], [0, 10]]\n"),
          "sigma0_table, polygon, wind, spacing and max_patches translate");
    const Expansion zero_wind = with_clutter(clutter_section("wind_mps: 0"));
    check(is_ok(zero_wind.status) &&
              contains(clutter_model(zero_wind.yaml), "          wind_mps: 0\n"),
          "wind_mps: 0 is kept");

    // A target-free scenario: no point-target models, [clutter] alone, truth off.
    const std::string no_targets =
        replace(kMinimal, "scene:\n  targets: [{id: 1, position_m: [30, 0, 0]}]\n", "");
    const Expansion bare = expand(no_targets, {{"clutter", clutter_section()}});
    check(is_ok(bare.status),
          std::string("a scenario with clutter and no scene expands (") + bare.error.path + ": " +
              bare.error.message + ")");
    check(contains(bare.yaml, "      mechanism: [\"clutter\"]\n") &&
              !contains(bare.yaml, "curf.simulation.scene.points") &&
              !contains(bare.yaml, "curf.simulation.rcs.swerling") &&
              !contains(bare.yaml, "curf.simulation.scattering.points") &&
              contains(bare.yaml, "  truth_enabled: false\n"),
          "a target-free scenario binds [clutter] with no point models and truth off");
    const Expansion empty_targets =
        expand(replace(kMinimal, "targets: [{id: 1, position_m: [30, 0, 0]}]", "targets: []"),
               {{"clutter", clutter_section()}});
    check(is_ok(empty_targets.status) &&
              contains(empty_targets.yaml, "      mechanism: [\"clutter\"]\n"),
          "scene.targets: [] with clutter binds [clutter]");

    // Work limits from max_patches.
    check(contains(preset.yaml,
                   "    max_carriers: 400004\n    max_paths: 100000000\n"
                   "    max_bytes: 33554432\n"),
          "work limits: 1 target + 100000 patches, 4 windows, no history, 1 channel");
    const Expansion array =
        with_clutter(clutter_section(),
                     {{"radar.array", "{rx_offsets_body_m: [[0, 0, 0], [0, 0.002, 0]]}"}});
    check(contains(array.yaml,
                   "    max_carriers: 800008\n    max_paths: 100000000\n"
                   "    max_bytes: 51200512\n"),
          "work limits: two receive channels");
    const Expansion authored =
        with_clutter(clutter_section(), {{"execution", "{work_limits: {max_bytes: 1000}}"}});
    check(contains(authored.yaml,
                   "    max_carriers: 400004\n    max_paths: 100000000\n"
                   "    max_bytes: 1000\n"),
          "an authored work limit is kept");
    check(contains(expand(kMinimal).yaml,
                   "    max_carriers: 4096\n    max_paths: 100000000\n"
                   "    max_bytes: 33554432\n"),
          "no clutter keeps the default work limits");
    const std::string fmcw =
        read_file(root + "/examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml");
    const Expansion fmcw_history =
        expand(fmcw, {{"clutter", clutter_section()}, {"radar.ramp.history_ramps", "3"}});
    check(is_ok(fmcw_history.status) &&
              contains(fmcw_history.yaml,
                       "    max_carriers: 70403520\n    max_paths: 100000000\n"
                       "    max_bytes: 4505825280\n"),
          std::string("work limits: FMCW, 5 targets, 8 ramps, 3 history ramps, 8 channels (") +
              fmcw_history.error.path + ": " + fmcw_history.error.message + ")");

    // PD history.
    const Expansion history = with_clutter(clutter_section(), {{"radar.history_pulses", "2"}});
    check(is_ok(history.status), "history_pulses expands");
    check(!contains(history.yaml, "transmission_ids") &&
              contains(history.yaml,
                       "      timing:\n        mode: \"fixed_prf\"\n"
                       "        pulse_count: 4\n        start_time_s: 0.0\n"
                       "        prf_hz: 20000.0\n        fill_count: 3\n"
                       "        lookback_s: 0.00014999995\n        first_transmission_id: 1\n") &&
              !contains(history.yaml, "pulse_times_s") &&
              contains(history.yaml, "      window_count: 4\n") &&
              !contains(history.yaml, "tx_count") &&
              contains(history.yaml, "  memory_plan:\n    pulses_per_block: 4\n") &&
              contains(history.yaml,
                       "    max_carriers: 2400024\n    max_paths: 100000000\n"
                       "    max_bytes: 153601536\n"),
          "history_pulses: 3 fills, (N + 1 - 1e-6) PRI look-back, IDs, a planned block, limits");
    // The direct TX-to-RX path adds W T n paths of `samples` c64 on top.
    const Expansion direct =
        with_clutter(clutter_section(),
                     {{"radar.history_pulses", "2"}, {"radar.synthesis", "{direct_path: true}"}});
    check(is_ok(direct.status) && contains(direct.yaml,
                                           "    max_carriers: 2400048\n    max_paths: 100000000\n"
                                           "    max_bytes: 153613824\n"),
          "work limits: the direct path adds W T n legs and their sample bytes");
    const Expansion tight =
        with_clutter(replace(clutter_section(), "{regions:", "{max_patches: 30000000, regions:"));
    check(contains(tight.yaml,
                   "    max_carriers: 120000004\n    max_paths: 120000004\n"
                   "    max_bytes: 7680000256\n"),
          "work limits: max_paths and max_bytes rise past their defaults without history");
    const Expansion one_pulse = with_clutter(clutter_section(), {{"radar.history_pulses", "1"}});
    check(contains(one_pulse.yaml,
                   "        fill_count: 2\n        lookback_s: 9.999995e-05\n"
                   "        first_transmission_id: 1\n") &&
              contains(one_pulse.yaml, "      window_count: 4\n"),
          "history_pulses: 1 hears one earlier pulse with a look-back just under two PRIs");
    const Expansion history_blocks =
        expand(kMinimal, {{"radar.history_pulses", "1"}, {"execution", "{pulses_per_block: 3}"}});
    check(is_ok(history_blocks.status) &&
              contains(history_blocks.yaml, "      window_count: 3\n") &&
              contains(history_blocks.yaml, "      window_count: 1\n") &&
              !contains(history_blocks.yaml, "tx_count") &&
              contains(history_blocks.yaml, "    pulses_per_block: 3\n") &&
              contains(history_blocks.yaml, "        first_transmission_id: 1\n"),
          "history_pulses without clutter: planned blocks of 3 and 1 windows; the timeline "
          "gives each its transmit rows");
    check(expand(kMinimal, {{"radar.history_pulses", "0"}}).yaml == expand(kMinimal).yaml,
          "history_pulses: 0 is the expansion without history");

    // Refusals at scenario paths.
    const std::string region = "$.clutter.regions[0]";
    check_error("clutter in sar",
                kMinimal,
                {{"mode", "sar"}, {"clutter", clutter_section()}},
                "$.clutter",
                "clutter applies to modes pd and fmcw");
    check_error("no regions",
                kMinimal,
                {{"clutter", "{max_patches: 10}"}},
                "$.clutter.regions",
                "required key is missing");
    check_error("empty regions",
                kMinimal,
                {{"clutter", "{regions: []}"}},
                "$.clutter.regions",
                "at least one region is required");
    check_error("region not a mapping",
                kMinimal,
                {{"clutter", "{regions: [3]}"}},
                region,
                "expected a mapping");
    check_error("unknown region key",
                kMinimal,
                {{"clutter", clutter_section("roughness: 2")}},
                region + ".roughness",
                "unknown scenario key");
    check_error("unknown clutter key",
                kMinimal,
                {{"clutter", replace(clutter_section(), "{regions:", "{patches: 3, regions:")}},
                "$.clutter.patches",
                "unknown scenario key");
    check_error("missing shape",
                kMinimal,
                {{"clutter", "{regions: [{terrain: forest_low_relief}]}"}},
                region + ".shape",
                "required key is missing");
    check_error("shape not a mapping",
                kMinimal,
                {{"clutter", "{regions: [{shape: ring, terrain: urban}]}"}},
                region + ".shape",
                "expected a mapping");
    check_error(
        "missing terrain",
        kMinimal,
        {{"clutter", "{regions: [{shape: {annulus: {center_m: [0, 0], range_m: [1, 2]}}}]}"}},
        region + ".terrain",
        "required key is missing");
    for (const char* terrain :
         {"{preset: urban}", "{gamma_db: -10, sigma0_table: {}}", "{}", "3", "[urban]"})
      check_error(std::string("terrain ") + terrain,
                  kMinimal,
                  {{"clutter", clutter_section("", terrain)}},
                  region + ".terrain",
                  "expected a preset name, {gamma_db: ...} or {sigma0_table: ...}");
    for (const char* wind : {"calm", "-1", "[1]"})
      check_error(std::string("wind ") + wind,
                  kMinimal,
                  {{"clutter", clutter_section(std::string("wind_mps: ") + wind)}},
                  region + ".wind_mps",
                  "expected a wind speed >= 0 in m/s or off");
    for (const char* spacing : {"automatic", "0", "-2"})
      check_error(std::string("spacing ") + spacing,
                  kMinimal,
                  {{"clutter", clutter_section(std::string("patch_spacing_m: ") + spacing)}},
                  region + ".patch_spacing_m",
                  "expected auto or a spacing > 0 in m");
    check_error("distribution not a mapping",
                kMinimal,
                {{"clutter", clutter_section("distribution: k")}},
                region + ".distribution",
                "expected a mapping");
    check_error("negative seed",
                kMinimal,
                {{"clutter", clutter_section("seed: -1")}},
                region + ".seed",
                "must be at least 0");
    check_error("real seed",
                kMinimal,
                {{"clutter", clutter_section("seed: 1.5")}},
                region + ".seed",
                "expected an integer");
    check_error("max_patches",
                kMinimal,
                {{"clutter", replace(clutter_section(), "{regions:", "{max_patches: 0, regions:")}},
                "$.clutter.max_patches",
                "must be at least 1");
    check_error("no targets and no clutter",
                replace(kMinimal, "targets: [{id: 1, position_m: [30, 0, 0]}]", "targets: []"),
                {},
                "$.scene.targets",
                "at least one target or a clutter section is required");
    check_error("target capacity without targets",
                no_targets,
                {{"clutter", clutter_section()}, {"scene", "{target_capacity: 3}"}},
                "$.scene.target_capacity",
                "applies only with targets");
    check_error("rcs seed without targets",
                no_targets,
                {{"clutter", clutter_section()}, {"scene", "{targets: [], rcs_seed: 3}"}},
                "$.scene.rcs_seed",
                "applies only with targets");
    check_error("history_pulses in fmcw",
                fmcw,
                {{"radar.history_pulses", "1"}},
                "$.radar.history_pulses",
                "fmcw uses radar.ramp.history_ramps");
    check_error("history_pulses in sar",
                kMinimal,
                {{"mode", "sar"}, {"radar.history_pulses", "1"}},
                "$.radar.history_pulses",
                "history_pulses applies to mode pd");
    check_error("negative history_pulses",
                kMinimal,
                {{"radar.history_pulses", "-1"}},
                "$.radar.history_pulses",
                "must be at least 0");

    // The examples expand.
    for (const char* path :
         {"examples/simulation/scenarios/land-clutter/pulse-doppler/surveillance-pd.yaml",
          "examples/simulation/scenarios/land-clutter/pulse-doppler/airborne-pd.yaml",
          "examples/simulation/scenarios/land-clutter/fmcw/fmcw-ground-clutter.yaml"}) {
      const Expansion example = expand(read_file(root + "/" + path));
      check(is_ok(example.status) && !clutter_model(example.yaml).empty(),
            std::string(path) + ": expands with clutter (" + example.error.path + ": " +
                example.error.message + ")");
    }
  }
  // Near broadside, fused position evaluation can differ from the physical
  // platform's separately rounded multiply/add enough to invalidate the declared
  // Doppler. Exercise the rural smoke trajectory through the public expander.
  // The matched FD reference's setup work limits: the default 2^34 paths (the sea-clutter SAR
  // example's collection needs about 1.3e8, more than the 100,000,000 it once had), or the
  // authored `execution.work_limits` keys.
  std::int64_t reference_setup_limit(const std::string& root,
                                     const std::vector<std::pair<std::string, std::string>>& sets,
                                     const char* key) {
    const Expansion result = expand(
        read_file(root +
                  "/examples/simulation/scenarios/sar/spotlight/config/sar-fd-scenario.yaml"),
        sets);
    check(is_ok(result.status), "FD scenario expands for the setup work limits");
    if (!is_ok(result.status)) return -1;
    config::Document* parsed = nullptr;
    config::Error error{};
    check(is_ok(config::parse_yaml_tree(param_string(result.yaml), parsed, error)),
          "FD scenario expansion parses");
    if (!parsed) return -1;
    const Params& models = get(config::params(*parsed), "models");
    const Params& limits = get(get(get(models, "reference"), "params"), "setup_work_limits");
    return integer(get(limits, key));
  }

  void check_fd_reference_work_limits(const std::string& root) {
    check(reference_setup_limit(root, {}, "max_paths") == std::int64_t{1} << 34,
          "FD reference setup max_paths defaults to 2^34");
    check(reference_setup_limit(root, {}, "max_bytes") == 67108864,
          "FD reference setup max_bytes defaults to 64 MiB");
    check(reference_setup_limit(root, {}, "max_carriers") == 0,
          "FD reference setup sets up no carriers");
    const std::vector<std::pair<std::string, std::string>> authored{
        {"execution", "{work_limits: {max_paths: 5000000000, max_bytes: 1000000000}}"}};
    check(reference_setup_limit(root, authored, "max_paths") == 5000000000,
          "an authored execution.work_limits.max_paths raises the FD reference setup limit");
    check(reference_setup_limit(root, authored, "max_bytes") == 1000000000,
          "an authored execution.work_limits.max_bytes raises the FD reference setup limit");
    check(reference_setup_limit(root, authored, "max_carriers") == 0,
          "an authored execution.work_limits leaves the FD reference carriers at zero");
  }

  // The unwritten FMCW sweep follows the slope's sign, a contradicting one is refused at the
  // authored key.
  void check_fmcw_authoring_errors() {
    const std::string fmcw = R"(curf: {scenario: 1}
mode: fmcw
epoch_gps_ns: 1400000000000000000
scene:
  targets: [{id: 1, position_m: [15, 0, 0.5], rcs_sqm: 1}]
platform: {position_m: [0, 0, 0.5]}
radar:
  carrier_hz: 77.0e9
  pulses: 8
  prf_hz: 25000
  samples: 256
  sample_rate_hz: 1.6e7
  ramp: {duration_s: 2.0e-5, slope_hz_per_s: -1.5e13}
output: {dir: out}
)";
    const Expansion down = expand(fmcw);
    check(is_ok(down.status),
          "a negative slope without sweep expands (" + std::string(down.error.path) + ": " +
              std::string(down.error.message) + ")");
    check(contains(down.yaml, "sweep: \"down\""), "a negative slope without sweep is a down ramp");
    // The range FFT puts down-ramp bins in range order, so Doppler reverses nothing.
    check(!contains(down.yaml, "reverse_range_bins"),
          "down ramps leave the Doppler range bins as the range FFT ordered them");
    const Expansion unreversed =
        expand(fmcw, {{"processing", "{doppler: {reverse_range_bins: false}}"}});
    check(is_ok(unreversed.status), "a down sweep accepts reverse_range_bins: false");
    check_error("down sweep that reverses the ordered range bins again",
                fmcw,
                {{"processing", "{doppler: {reverse_range_bins: true}}"}},
                "$.processing.doppler.reverse_range_bins",
                "already puts down-ramp range bins in range order");
    const std::string triangle =
        replace(fmcw,
                "slope_hz_per_s: -1.5e13",
                "slope_hz_per_s: 3.0e12, sweep: triangle, author_sample_rate_hz: 200.0e6");
    check_error("triangle with both directions",
                triangle,
                {},
                "$.processing.doppler.chirp_stride",
                "chirp_stride: 2");
    check(is_ok(expand(triangle, {{"processing", "{doppler: {first_chirp: 1, chirp_stride: 2}}"}})
                    .status),
          "triangle down ramps need no range bin reversal");
    check_error(
        "triangle down that reverses the ordered range bins again",
        triangle,
        {{"processing", "{doppler: {first_chirp: 1, chirp_stride: 2, reverse_range_bins: true}}"}},
        "$.processing.doppler.reverse_range_bins",
        "already puts down-ramp range bins in range order");
    // Doppler selects ramps of the whole collection, so an odd block size keeps the direction
    // and the selection may start or reach past the first block.
    check(is_ok(expand(triangle,
                       {{"processing", "{doppler: {first_chirp: 4, chirp_stride: 2, chirps: 2}}"},
                        {"execution", "{pulses_per_block: 3}"}})
                    .status),
          "a triangle selection counts ramps across odd blocks");
    check_error("triangle first chirp past the collection",
                triangle,
                {{"processing", "{doppler: {first_chirp: 8, chirp_stride: 2}}"}},
                "$.processing.doppler.first_chirp",
                "must select a ramp of the collection");
    check(is_ok(expand(triangle, {{"processing", "{doppler: {chirps: 1}}"}}).status),
          "one selected triangle chirp has only one direction");
    // prf_hz is the ramp rate for a triangle too: its pairs start every 2 / prf_hz (the
    // pair interval used to ignore prf_hz and run the pairs back to back).
    const Expansion paced =
        expand(triangle, {{"processing", "{doppler: {first_chirp: 0, chirp_stride: 2}}"}});
    check(is_ok(paced.status), "a paced triangle expands");
    check(contains(paced.yaml, "sweep_interval_s: 8.0e-05") ||
              contains(paced.yaml, "sweep_interval_s: 8e-05"),
          "a triangle at 25 kHz pairs every 2 / prf_hz = 80 us:\n" + paced.yaml);
    check(!contains(paced.yaml, " interval_s:"), "a triangle writes no sawtooth interval_s");
    const std::pair<std::string, std::string> one_direction{
        "processing",
        "{doppler: {first_chirp: 0, chirp_stride: 2}}"};
    // 62.5 kHz is 3200 authoring samples per ramp interval: on the grid, but shorter than the
    // 4000-sample ramp.
    check_error("triangle ramp rate above 1 / duration_s",
                triangle,
                {{"radar.prf_hz", "62500"}, one_direction},
                "$.radar.prf_hz",
                "triangle");
    // A triangle is drawn on its authoring grid: the ramp and the ramp interval 1 / prf_hz are
    // whole numbers of samples, or refused with the nearest whole counts, never rounded.
    check_error("triangle ramp interval off the authoring grid",
                triangle,
                {{"radar.prf_hz", "33333"}, one_direction},
                "$.radar.prf_hz",
                "6000.060001 samples of radar.ramp.author_sample_rate_hz 200000000; a triangle is "
                "drawn on that grid, so it must be a whole number of samples, such as prf_hz "
                "33333.333333333336 (6000 samples) or 33327.77870354941 (6001 samples)");
    check_error("triangle ramp off the authoring grid",
                replace(triangle, "duration_s: 2.0e-5", "duration_s: 2.0001e-5"),
                {one_direction},
                "$.radar.ramp.duration_s",
                "gives a ramp of 4000.2 samples of radar.ramp.author_sample_rate_hz 200000000; "
                "a triangle is drawn on that grid, so it must be a whole number of samples, such "
                "as duration_s 2e-05 (4000 samples) or 2.0005e-05 (4001 samples)");
    // Each suggested value, copied from the refusal into the scenario, expands: the
    // suggestions read back as the doubles that were checked. 3333 Hz is 60006.0006 samples,
    // where ten significant digits (3333.000033) would land off the grid again.
    for (const auto& [key, path, value] : std::vector<std::array<std::string, 3>>{
             {"radar.prf_hz", "$.radar.prf_hz", "3333"},
             {"radar.prf_hz", "$.radar.prf_hz", "33333"},
             {"radar.ramp.duration_s", "$.radar.ramp.duration_s", "2.0001e-5"}}) {
      const Expansion refused = expand(triangle, {{key, value}, one_direction});
      const std::string message = refused.error.message;
      check(!is_ok(refused.status) && refused.error.path == path,
            key + " " + value + " is refused at " + path);
      const std::vector<std::string> suggested = suggestions(message);
      check(suggested.size() == 2, key + " " + value + ": two suggestions in '" + message + "'");
      for (const std::string& suggestion : suggested) {
        const Expansion accepted = expand(triangle, {{key, suggestion}, one_direction});
        check(is_ok(accepted.status),
              key + " " + suggestion + ", suggested for " + value + ", expands (" +
                  std::string(accepted.error.path) + ": " + accepted.error.message + ")");
      }
    }
    // Rounding error is not off the grid: fs / 6000 written to 17 digits, and the back-to-back
    // rate 1 / duration_s, both expand. At 4008 samples, 1 / prf_hz rounds just below
    // duration_s, so the pair is compared in whole samples, not seconds.
    check(is_ok(expand(triangle, {{"radar.prf_hz", "33333.333333333336"}, one_direction}).status),
          "a triangle ramp interval of 6000 samples to rounding error expands");
    check(is_ok(expand(triangle, {{"radar.prf_hz", "50000"}, one_direction}).status),
          "a back-to-back triangle (prf_hz = 1 / duration_s) expands");
    const Expansion samples_4008 =
        expand(replace(triangle, "duration_s: 2.0e-5", "duration_s: 20.04e-6"),
               {{"radar.prf_hz", "49900.199600798405"}, one_direction});
    check(is_ok(samples_4008.status),
          "a back-to-back triangle of 4008 samples expands (" +
              std::string(samples_4008.error.path) + ": " + samples_4008.error.message + ")");
    check_error("retired triangle sweep_interval_s",
                replace(triangle,
                        "author_sample_rate_hz: 200.0e6",
                        "author_sample_rate_hz: 200.0e6, sweep_interval_s: 5.0e-5"),
                {{"processing", "{doppler: {first_chirp: 0, chirp_stride: 2}}"}},
                "$.radar.ramp.sweep_interval_s",
                "");
    // The ADC samples within each ramp: a sample delay below 0 is refused at its key; 0 runs.
    check_error("negative fmcw sample delay",
                fmcw,
                {{"radar.sample_delay_s", "-1.0e-6"}},
                "$.radar.sample_delay_s",
                "first sample must be at or after the ramp start");
    const Expansion at_start = expand(fmcw, {{"radar.sample_delay_s", "0"}});
    check(is_ok(at_start.status),
          "an fmcw sample delay of 0 expands (" + std::string(at_start.error.path) + ": " +
              std::string(at_start.error.message) + ")");
    check(contains(at_start.yaml, "axis0: 0"), "an fmcw sample delay of 0 is axis0 0");
    check_error("sweep up on a negative slope",
                replace(fmcw, "slope_hz_per_s: -1.5e13", "slope_hz_per_s: -1.5e13, sweep: up"),
                {},
                "$.radar.ramp.sweep",
                "disagrees with slope_hz_per_s");
    check_error("sweep down on a positive slope",
                replace(fmcw, "slope_hz_per_s: -1.5e13", "slope_hz_per_s: 1.5e13, sweep: down"),
                {},
                "$.radar.ramp.sweep",
                "disagrees with slope_hz_per_s");
  }

  void check_fd_geometry(const std::string& root) {
    constexpr std::size_t pulses = 352;
    constexpr double prf = 320.47508204285316;
    const fd_sar::Vector origin{-65.71493754133404, -5999.999999999999, 6000};
    const fd_sar::Vector velocity{120, 0, 0};
    std::string ids = "[";
    for (std::size_t k = 0; k < pulses; ++k) {
      if (k) ids += ", ";
      ids += std::to_string(k + 1);
    }
    ids += "]";
    const Expansion result = expand(
        read_file(root +
                  "/examples/simulation/scenarios/sar/spotlight/config/sar-fd-scenario.yaml"),
        {{"platform.position_m", "[-65.71493754133404, -5999.999999999999, 6000]"},
         {"platform.velocity_m_s", "[120, 0, 0]"},
         {"processing.image.center_m", "[0, 0, 0]"},
         {"radar.pulses", "352"},
         {"radar.prf_hz", "320.47508204285316"},
         {"radar.transmission_ids", ids}});
    check(is_ok(result.status), "FD broadside trajectory expands");
    if (!is_ok(result.status)) return;
    config::Document* parsed = nullptr;
    config::Error error{};
    check(is_ok(config::parse_yaml_tree(param_string(result.yaml), parsed, error)),
          "FD broadside trajectory parses");
    if (!parsed) return;
    const Params& models = get(config::params(*parsed), "models");
    const Params& timeline = get(get(models, "timeline"), "params");
    const Params& doppler = get(timeline, "sar_afdop");
    check(doppler.kind == ParamKind::list && doppler.value.list.size == pulses,
          "FD broadside Doppler count");
    if (doppler.kind == ParamKind::list && doppler.value.list.size == pulses) {
      const double pri = 1 / prf;
      for (std::size_t k = 0; k < pulses; ++k) {
        const double time = static_cast<double>(k) * pri;
        fd_sar::Row row{};
        row.tx_velocity = row.rx_velocity = velocity;
        for (std::size_t i = 0; i < 3; ++i) row.tx[i] = row.rx[i] = origin[i] + velocity[i] * time;
        fd_sar::Interval enclosure{};
        const Status status = fd_sar::doppler(row, enclosure);
        const double declared = number(doppler.value.list.data[k]);
        check(is_ok(status) && enclosure.lo <= declared && declared <= enclosure.hi,
              "FD broadside Doppler matches platform geometry at pulse " + std::to_string(k));
      }
    }
    config::destroy_document(parsed);
  }

  // Nodes of a parsed value: itself, then its list items and object entries.
  std::size_t node_count(const Params& value) {
    std::size_t nodes = 1;
    if (value.kind == ParamKind::list)
      for (std::size_t i = 0; i < value.value.list.size; ++i)
        nodes += node_count(value.value.list.data[i]);
    if (value.kind == ParamKind::object)
      for (std::size_t i = 0; i < value.value.object.size; ++i)
        nodes += 1 + node_count(value.value.object.data[i].value);
    return nodes;
  }

  struct ConfigSize {
    std::size_t nodes = 0, bytes = 0, blocks = 0;
  };

  // The expansion's size outside the execution section, which lists one entry per
  // block, and the number of those blocks.
  ConfigSize config_size(const std::string& yaml) {
    ConfigSize size;
    config::Document* parsed = nullptr;
    config::Error error{};
    if (!is_ok(config::parse_yaml_tree(param_string(yaml), parsed, error))) return size;
    const Params& root = config::params(*parsed);
    for (std::size_t i = 0; i < root.value.object.size; ++i) {
      const ParamEntry& entry = root.value.object.data[i];
      if (std::string_view(entry.name.data, entry.name.size) != "execution") {
        size.nodes += 1 + node_count(entry.value);
        continue;
      }
      for (std::size_t j = 0; j < entry.value.value.object.size; ++j) {
        const ParamEntry& field = entry.value.value.object.data[j];
        if (std::string_view(field.name.data, field.name.size) == "blocks")
          size.blocks = field.value.value.list.size;
      }
    }
    config::destroy_document(parsed);
    const std::size_t begin = yaml.find("\nexecution:\n");
    std::size_t end = begin == std::string::npos ? begin : yaml.find("\n", begin + 1);
    while (end != std::string::npos && end + 1 < yaml.size() && yaml[end + 1] == ' ')
      end = yaml.find("\n", end + 1);
    size.bytes =
        yaml.size() -
        (begin == std::string::npos ? 0 : (end == std::string::npos ? yaml.size() : end) - begin);
    return size;
  }

  // Forward-scatter RCS: a target's forward_scatter key puts
  // curf.simulation.rcs.forward_scatter, listing target IDs, in front of the Swerling model;
  // without one the scenario binds Swerling directly; refusals.
  void check_forward_scatter() {
    const std::string targets =
        "[{id: 1, position_m: [30, 0, 0], fluctuation: swerling_2}, "
        "{id: 12, position_m: [40, 0, 0], rcs_sqm: 0, forward_scatter: {silhouette_area_m2: 2.5}}, "
        "{id: 7, position_m: [50, 0, 0], forward_scatter: {silhouette_area_m2: 1}}]";
    const Expansion lobe = expand(kMinimal, {{"scene.targets", targets}});
    check(is_ok(lobe.status),
          std::string("forward scatter expands (") + lobe.error.path + ": " + lobe.error.message +
              ")");
    check(contains(lobe.yaml,
                   "  rcs_swerling:\n    type: \"curf.simulation.rcs.swerling\"\n    params:\n"
                   "      seed: 42\n") &&
              contains(lobe.yaml,
                       "  rcs:\n    type: \"curf.simulation.rcs.forward_scatter\"\n    params:\n"
                       "      targets:\n        - id: 12\n          silhouette_area_m2: 2.5\n"
                       "        - id: 7\n          silhouette_area_m2: 1.0\n    models:\n"
                       "      base: \"rcs_swerling\"\n") &&
              contains(lobe.yaml, "rcs: \"rcs\""),
          "forward_scatter binds the wrapper on the Swerling model, listed by target ID");
    const Expansion plain = expand(kMinimal);
    check(contains(plain.yaml, "  rcs:\n    type: \"curf.simulation.rcs.swerling\"\n") &&
              !contains(plain.yaml, "forward_scatter") && !contains(plain.yaml, "rcs_swerling"),
          "without forward_scatter the scenario binds Swerling directly");
    const auto one = [](const std::string& lobe_value) {
      return std::vector<std::pair<std::string, std::string>>{
          {"scene.targets",
           "[{id: 1, position_m: [30, 0, 0], forward_scatter: " + lobe_value + "}]"}};
    };
    const std::string at = "$.scene.targets[0].forward_scatter";
    check_error("forward_scatter missing area",
                kMinimal,
                one("{}"),
                at + ".silhouette_area_m2",
                "required key is missing");
    check_error("forward_scatter zero area",
                kMinimal,
                one("{silhouette_area_m2: 0}"),
                at + ".silhouette_area_m2",
                "must be greater than zero");
    check_error("forward_scatter negative area",
                kMinimal,
                one("{silhouette_area_m2: -1}"),
                at + ".silhouette_area_m2",
                "must be greater than zero");
    check_error("forward_scatter nonfinite area",
                kMinimal,
                one("{silhouette_area_m2: .inf}"),
                at + ".silhouette_area_m2",
                "expected a number");
    check_error("forward_scatter unknown key",
                kMinimal,
                one("{silhouette_area_m2: 1, radius_m: 1}"),
                at + ".radius_m",
                "unknown scenario key");
    check_error("forward_scatter not a mapping", kMinimal, one("2.0"), at, "expected a mapping");
  }

  // The models section of an expansion as a tree.
  ParamTree expanded_models(const Expansion& expansion) {
    config::Document* parsed = nullptr;
    config::Error error{};
    if (!is_ok(config::parse_yaml_tree(param_string(expansion.yaml), parsed, error)))
      return ParamTree::object();
    ParamTree tree = ParamTree::from_params(config::params(*parsed));
    config::destroy_document(parsed);
    const ParamTree* models = tree.find("models");
    return models ? *models : ParamTree::object();
  }

  double number_of(const ParamTree* value) {
    if (value == nullptr) return NAN;
    return value->kind() == ParamKind::integer ? static_cast<double>(value->integer())
                                               : value->real();
  }

  std::string text_of(const ParamTree* value) {
    return value ? std::string(value->string()) : std::string();
  }

  // A platform's `kinematics`: the platform model is the named model's type and params with the
  // platform's entity ID and the scenario epoch as its default reference; an oscillation's base
  // chain is added without targets; the refusals.
  void check_platform_kinematics() {
    const std::string ship =
        "{ship: {type: track, kind: constant_velocity, position_m: [10, 20, 5], heading_rad: "
        "0.5, speed_m_s: 20}}";
    const Expansion track =
        expand(kMinimal, {{"platform", "{entity_id: 5, kinematics: ship}"}, {"kinematics", ship}});
    check(is_ok(track.status),
          std::string("platform.kinematics expands (") + track.error.path + ": " +
              track.error.message + ")");
    const ParamTree models = expanded_models(track);
    const ParamTree* platform = models.find("platform");
    const ParamTree* params = platform ? platform->find("params") : nullptr;
    check(platform && text_of(platform->find("type")) == "curf.simulation.platform.track" &&
              params && text_of(params->find("kind")) == "constant_velocity" &&
              number_of(params->find("speed_m_s")) == 20 &&
              number_of(params->find("heading_rad")) == 0.5 &&
              params->find("entity_id")->integer() == 5 &&
              params->find("reference_epoch_gps_ns")->integer() == 1400000000000000000,
          "the platform model is the track with the platform's entity ID and the epoch");
    const ParamTree* body = models.find("kinematics_ship");
    check(body && body->find("params")->find("entity_id")->integer() == 6,
          "the kinematics model stays a body, its entity ID above the platform's");

    // An oscillation over a track, in a scenario without targets (clutter only).
    const std::string chain =
        "{base: {type: track, kind: stationary, position_m: [0, 0, 30]}, rock: {type: "
        "oscillation, base: base, reference_epoch_gps_ns: 7, heave: [{amplitude_m: 0.5, "
        "period_s: 2}]}}";
    const std::string no_targets =
        replace(kMinimal, "scene:\n  targets: [{id: 1, position_m: [30, 0, 0]}]\n", "");
    const Expansion rocking = expand(no_targets,
                                     {{"clutter", clutter_section()},
                                      {"platform", "{kinematics: rock}"},
                                      {"kinematics", chain}});
    check(is_ok(rocking.status),
          std::string("an oscillation platform without targets expands (") + rocking.error.path +
              ": " + rocking.error.message + ")");
    const ParamTree rocking_models = expanded_models(rocking);
    const ParamTree* rock = rocking_models.find("platform");
    check(rock && text_of(rock->find("type")) == "curf.simulation.platform.oscillation" &&
              text_of(rock->find("models")->find("base")) == "kinematics_base" &&
              rock->find("params")->find("reference_epoch_gps_ns")->integer() == 7 &&
              rocking_models.find("kinematics_base") != nullptr &&
              rocking_models.find("kinematics_rock") == nullptr &&
              !contains(rocking.yaml, "scene:"),
          "an oscillation platform binds its base, added without targets");

    // A linear model: the same motion as the platform keys.
    const Expansion keys = expand(
        kMinimal,
        {{"platform", "{position_m: [1, 2, 3], velocity_m_s: [4, 5, 6], attitude: [1, 0, 0, 0]}"}});
    const Expansion linear = expand(
        kMinimal,
        {{"platform", "{kinematics: line}"},
         {"kinematics",
          "{line: {type: linear, position_m: [1, 2, 3], velocity_m_s: [4, 5, 6], attitude: [1, 0, "
          "0, 0]}}"}});
    const ParamTree a = *expanded_models(keys).find("platform")->find("params");
    const ParamTree b = *expanded_models(linear).find("platform")->find("params");
    bool same = a.size() == b.size();
    for (const auto& [key, value] : a.entries()) {
      const ParamTree* other = b.find(key);
      same = same && other != nullptr;
      if (!same) break;
      if (value.kind() == ParamKind::list)
        for (std::size_t i = 0; i < value.size(); ++i)
          same = same && number_of(&value.items()[i]) == number_of(&other->items()[i]);
      else
        same = same && number_of(&value) == number_of(other);
    }
    check(is_ok(linear.status) && same,
          "a platform on a linear kinematics model has the platform keys' params");

    // Bistatic: each platform names its own model.
    const Expansion bistatic = expand(
        kMinimal,
        {{"platforms", "{tx_site: {position_m: [0, 0, 10]}, rx_site: {kinematics: rover}}"},
         {"radar.transmitter", "{platform: tx_site}"},
         {"radar.receivers", "[{platform: rx_site}]"},
         {"kinematics",
          "{rover: {type: track, kind: constant_turn_rate, position_m: [2000, 500, 10], speed_m_s: "
          "20, turn_rate_rad_s: 0.01}}"}});
    const ParamTree bistatic_models = expanded_models(bistatic);
    const ParamTree* receiver = bistatic_models.find("receiver_platform");
    check(is_ok(bistatic.status) && receiver &&
              text_of(receiver->find("type")) == "curf.simulation.platform.track" &&
              receiver->find("params")->find("entity_id")->integer() == 2 &&
              text_of(bistatic_models.find("platform")->find("type")) ==
                  "curf.simulation.platform.linear",
          "a bistatic receiver on a track, the transmitter on its keys");

    // Refusals.
    check_error("platform kinematics unknown",
                kMinimal,
                {{"platform", "{kinematics: ship}"}},
                "$.platform.kinematics",
                "names no kinematics model");
    check_error("platform kinematics sampled",
                kMinimal,
                {{"platform", "{kinematics: knots}"},
                 {"kinematics",
                  "{knots: {type: sampled, epoch_gps_ns: 0, times_s: [0], positions_m: [[0, 0, "
                  "0]]}}"}},
                "$.platform.kinematics",
                "not a sampled one");
    check_error("platform kinematics with position_m",
                kMinimal,
                {{"platform", "{kinematics: ship, position_m: [0, 0, 0]}"}, {"kinematics", ship}},
                "$.platform.position_m",
                "exclusive");
    check_error("platform kinematics empty",
                kMinimal,
                {{"platform", "{kinematics: ''}"}, {"kinematics", ship}},
                "$.platform.kinematics",
                "expected the name of a kinematics model");
    check_error("platform kinematics in fd",
                replace(kMinimal, "mode: pd", "mode: sar\ndomain: fd"),
                {{"platform", "{kinematics: ship}"}, {"kinematics", ship}},
                "$.platform.kinematics",
                "domain fd");
    check_error("bistatic platform kinematics unknown",
                kMinimal,
                {{"platforms", "{tx_site: {position_m: [0, 0, 10]}, rx_site: {kinematics: x}}"},
                 {"radar.transmitter", "{platform: tx_site}"},
                 {"radar.receivers", "[{platform: rx_site}]"}},
                "$.platforms.rx_site.kinematics",
                "names no kinematics model");
  }

  // Bistatic: named platforms with radar.transmitter and radar.receivers, the expansion and
  // every refusal.
  void check_bistatic() {
    const std::vector<std::pair<std::string, std::string>> roles = {
        {"platforms",
         "{tx_site: {position_m: [0, 0, 10]}, rx_site: {position_m: [2000, 500, 10], "
         "velocity_m_s: [-20, 0, 0], attitude: [1, 0, 0, 0]}}"},
        {"radar.transmitter", "{platform: tx_site}"},
        {"radar.receivers", "[{platform: rx_site}]"}};
    const auto with = [&](std::vector<std::pair<std::string, std::string>> extra) {
      std::vector<std::pair<std::string, std::string>> sets = roles;
      sets.insert(sets.end(), extra.begin(), extra.end());
      return sets;
    };

    // The transmitter's platform is `platform`, the receiver's `receiver_platform`,
    // bound to the schedule, and the timeline is bistatic.
    const Expansion bistatic = expand(kMinimal, roles);
    check(is_ok(bistatic.status),
          std::string("bistatic expands (") + bistatic.error.path + ": " + bistatic.error.message +
              ")");
    check(contains(
              bistatic.yaml,
              "  receiver_platform:\n    type: \"curf.simulation.platform.linear\"\n    params:\n"
              "      entity_id: 2\n") &&
              contains(bistatic.yaml, "position_m: [2000.0, 500.0, 10.0]") &&
              contains(bistatic.yaml, "velocity_m_s: [-20.0, 0.0, 0.0]") &&
              contains(bistatic.yaml, "position_m: [0.0, 0.0, 10.0]"),
          "both platform models with their own entity IDs");
    check(contains(bistatic.yaml, "receiver_platform: \"receiver_platform\"") &&
              contains(bistatic.yaml, "geometry: \"bistatic\""),
          "the schedule binds receiver_platform and the timeline is bistatic");
    const Expansion monostatic = expand(kMinimal);
    check(!contains(monostatic.yaml, "receiver_platform") && !contains(monostatic.yaml, "bistatic"),
          "a scenario without platforms stays monostatic");

    // A receiver on the transmitter's platform is monostatic in geometry: the same
    // expansion as `platform` with that platform.
    const Expansion same = expand(kMinimal,
                                  {{"platforms", "{site: {position_m: [0, 0, 10]}}"},
                                   {"radar.transmitter", "{platform: site}"},
                                   {"radar.receivers", "[{platform: site}]"}});
    const Expansion plain = expand(kMinimal, {{"platform", "{position_m: [0, 0, 10]}"}});
    check(is_ok(same.status) && same.yaml == plain.yaml,
          "a receiver on the transmitter's platform expands as the monostatic platform");
    // Kinematics entity IDs start above every platform's.
    const Expansion bodies =
        expand(kMinimal, with({{"kinematics", "{ship: {type: linear, position_m: [0, 0, 0]}}"}}));
    check(is_ok(bodies.status) && contains(bodies.yaml,
                                           "  kinematics_ship:\n    type: "
                                           "\"curf.simulation.platform.linear\"\n    params:\n"
                                           "      position_m: [0, 0, 0]\n      entity_id: 3\n"),
          "kinematics entity IDs start above the platforms'");

    // Refusals with their YAML paths.
    check_error("platform with platforms",
                kMinimal,
                with({{"platform", "{position_m: [0, 0, 0]}"}}),
                "$.platform",
                "platform and platforms are exclusive");
    check_error("transmitter without platforms",
                kMinimal,
                {{"radar.transmitter", "{platform: tx_site}"}},
                "$.radar.transmitter",
                "applies only with platforms");
    check_error("receivers without platforms",
                kMinimal,
                {{"radar.receivers", "[{platform: rx_site}]"}},
                "$.radar.receivers",
                "applies only with platforms");
    check_error("missing transmitter",
                kMinimal,
                {roles[0], roles[2]},
                "$.radar.transmitter",
                "required with platforms");
    check_error("missing receivers",
                kMinimal,
                {roles[0], roles[1]},
                "$.radar.receivers",
                "required with platforms");
    check_error("two receivers",
                kMinimal,
                with({{"radar.receivers", "[{platform: rx_site}, {platform: tx_site}]"}}),
                "$.radar.receivers",
                "multiple receivers are not supported yet");
    check_error("no receiver",
                kMinimal,
                with({{"radar.receivers", "[]"}}),
                "$.radar.receivers",
                "expected one receiver");
    check_error("unknown transmitter",
                kMinimal,
                with({{"radar.transmitter", "{platform: tower}"}}),
                "$.radar.transmitter.platform",
                "names no platform in platforms");
    check_error("unknown receiver",
                kMinimal,
                with({{"radar.receivers", "[{platform: tower}]"}}),
                "$.radar.receivers[0].platform",
                "names no platform in platforms");
    check_error("unused platform",
                kMinimal,
                with({{"platforms.spare", "{position_m: [1, 1, 1]}"}}),
                "$.platforms.spare",
                "is not used by radar.transmitter or radar.receivers");
    check_error("platform keys",
                kMinimal,
                with({{"platforms.rx_site.motion", "linear"}}),
                "$.platforms.rx_site.motion",
                "unknown scenario key");
    check_error("entity IDs differ",
                kMinimal,
                with({{"platforms.rx_site.entity_id", "1"}}),
                "$.platforms.rx_site.entity_id",
                "duplicates the entity_id of platform tx_site");
    check_error("role keys",
                kMinimal,
                with({{"radar.transmitter", "{platform: tx_site, id: 3}"}}),
                "$.radar.transmitter.id",
                "unknown scenario key");

    // What a bistatic radar does not support yet.
    check_error("bistatic mode",
                kMinimal,
                with({{"mode", "fmcw"}}),
                "$.mode",
                "bistatic does not support mode fmcw yet");
    check_error("bistatic domain",
                kMinimal,
                with({{"domain", "fd"}}),
                "$.domain",
                "bistatic does not support domain fd yet");
    check_error("bistatic clutter",
                kMinimal,
                with({{"clutter", clutter_section()}}),
                "$.clutter",
                "bistatic does not support clutter yet");
    check_error("bistatic terrain",
                kMinimal,
                with({{"terrain", "{clutter: {}}"}}),
                "$.terrain",
                "bistatic does not support terrain yet");
    check_error("bistatic polarized antenna",
                kMinimal,
                with({{"radar.antenna", "{type: polarized, polarization: {kind: H}}"}}),
                "$.radar.antenna",
                "bistatic does not support a polarized antenna yet");
    check_error("bistatic polarized tx antenna",
                kMinimal,
                with({{"radar.tx_antenna", "{type: polarized, polarization: {kind: H}}"}}),
                "$.radar.tx_antenna",
                "bistatic does not support a polarized antenna yet");
    check_error("bistatic polarized rx antenna",
                kMinimal,
                with({{"radar.rx_antenna", "{type: polarized, polarization: {kind: V}}"}}),
                "$.radar.rx_antenna",
                "bistatic does not support a polarized antenna yet");
    check_error("bistatic stc",
                kMinimal,
                with({{"radar.receiver", "{stc: {range_m: 500}}"}}),
                "$.radar.receiver.stc",
                "bistatic does not support stc yet");
    // The same features stay valid when the receiver shares the transmitter's platform.
    check(is_ok(expand(kMinimal,
                       {{"platforms", "{site: {position_m: [0, 0, 10]}}"},
                        {"radar.transmitter", "{platform: site}"},
                        {"radar.receivers", "[{platform: site}]"},
                        {"radar.receiver", "{stc: {range_m: 500}}"}})
                    .status),
          "a monostatic receiver on platforms keeps stc");
  }

  // Timeline and phase-error IDs as rules. No pulse_times_s; contiguous IDs as
  // first_transmission_id, others listed; the expansion does not grow with the pulse count
  // outside its per-block execution list.
  void check_generated_ids(const std::string& root) {
    const std::string fixed =
        "      timing:\n        mode: \"fixed_prf\"\n        pulse_count: 4\n"
        "        start_time_s: 0.0\n        prf_hz: 20000.0\n";
    const Expansion plain = expand(kMinimal);
    check(is_ok(plain.status) &&
              contains(plain.yaml, fixed + "        first_transmission_id: 1\n") &&
              !contains(plain.yaml, "pulse_times_s") && !contains(plain.yaml, "transmission_ids"),
          "PD expands to generated fixed-PRF timing with the default IDs as a rule");

    const Expansion contiguous = expand(kMinimal, {{"radar.transmission_ids", "[7, 8, 9, 10]"}});
    check(contains(contiguous.yaml, fixed + "        first_transmission_id: 7\n") &&
              !contains(contiguous.yaml, "transmission_ids"),
          "contiguous authored IDs expand as first_transmission_id");
    const Expansion scattered = expand(kMinimal, {{"radar.transmission_ids", "[1, 3, 2, 4]"}});
    check(contains(scattered.yaml, "      transmission_ids: [1, 3, 2, 4]\n") &&
              !contains(scattered.yaml, "first_transmission_id") &&
              !contains(scattered.yaml, "pulse_times_s"),
          "non-contiguous authored IDs stay listed");
    const Expansion scattered_history =
        expand(kMinimal,
               {{"radar.transmission_ids", "[1, 3, 2, 4]"}, {"radar.history_pulses", "1"}});
    check(contains(scattered_history.yaml, "      transmission_ids: [5, 6, 1, 3, 2, 4]\n") &&
              !contains(scattered_history.yaml, "first_transmission_id"),
          "listed fills keep the IDs after the largest receive ID");
    const Expansion contiguous_history =
        expand(kMinimal,
               {{"radar.transmission_ids", "[7, 8, 9, 10]"}, {"radar.history_pulses", "1"}});
    check(contains(contiguous_history.yaml,
                   "        fill_count: 2\n        lookback_s: 9.999995e-05\n"
                   "        first_transmission_id: 7\n") &&
              !contains(contiguous_history.yaml, "transmission_ids:"),
          "contiguous IDs with fills expand as first_transmission_id (fills 11 and 12)");

    // The SAR examples author spaced IDs (matching their hand-written configs); without
    // them the default IDs 1..N expand as the rule.
    const std::string spaced =
        "  transmission_ids: [7000000001, 7000000012, 7000000023, "
        "7000000034, 7000000045, 7000000056, 7000000067, 7000000078]\n";
    for (const char* path :
         {"examples/simulation/scenarios/sar/spotlight/config/sar-td-scenario.yaml",
          "examples/simulation/scenarios/sar/spotlight/config/sar-fd-scenario.yaml"}) {
      const std::string source = read_file(root + "/" + path);
      const Expansion authored = expand(source);
      check(is_ok(authored.status) && contains(source, spaced) &&
                contains(authored.yaml, "    " + spaced) &&
                !contains(authored.yaml, "first_transmission_id") &&
                !contains(authored.yaml, "pulse_times_s"),
            std::string(path) + ": spaced SAR IDs stay listed");
      const Expansion sar = expand(replace(source, spaced, ""));
      check(is_ok(sar.status) && contains(sar.yaml, "        first_transmission_id: 1\n") &&
                !contains(sar.yaml, "transmission_ids") && !contains(sar.yaml, "pulse_times_s"),
            std::string(path) + ": default SAR IDs expand as first_transmission_id");
    }

    const Expansion polynomial =
        expand(kMinimal, {{"radar.receiver", "{phase_error: {quadratic_rad: 0.1}}"}});
    check(is_ok(polynomial.status) &&
              contains(polynomial.yaml,
                       "      mode: \"polynomial\"\n      first_transmission_id: 1\n"
                       "      transmission_count: 4\n      quadratic_rad: 0.1\n") &&
              !contains(polynomial.yaml, "transmission_ids"),
          "phase-error polynomial over contiguous IDs expands as the generated form");
    const Expansion scattered_polynomial =
        expand(kMinimal,
               {{"radar.transmission_ids", "[1, 3, 2, 4]"},
                {"radar.receiver", "{phase_error: {quadratic_rad: 0.1}}"}});
    check(contains(scattered_polynomial.yaml,
                   "      mode: \"polynomial\"\n      transmission_ids: [1, 3, 2, 4]\n"),
          "phase-error polynomial over non-contiguous IDs stays listed");
    const Expansion table = expand(
        kMinimal,
        {{"radar.receiver", "{phase_error: {phase_rad: [0, 0.1, 0.2, 0.3], source_id: screen}}"}});
    check(contains(table.yaml, "      mode: \"table\"\n      transmission_ids: [1, 2, 3, 4]\n"),
          "phase-error table keeps its ID list");

    // Behavior 5: 1,024 and 65,536 pulses differ in node count by 0 and in bytes by at most
    // 64 outside the execution section, which lists 512-pulse blocks (2 and 128).
    const Expansion small = expand(kMinimal, {{"radar.pulses", "1024"}});
    const Expansion large = expand(kMinimal, {{"radar.pulses", "65536"}});
    const ConfigSize small_size = config_size(small.yaml), large_size = config_size(large.yaml);
    std::printf(
        "expansion size outside execution: 1,024 pulses %zu nodes %zu bytes; "
        "65,536 pulses %zu nodes %zu bytes; whole text %zu and %zu bytes\n",
        small_size.nodes,
        small_size.bytes,
        large_size.nodes,
        large_size.bytes,
        small.yaml.size(),
        large.yaml.size());
    check(is_ok(small.status) && is_ok(large.status) && small_size.nodes > 0 &&
              small_size.nodes == large_size.nodes && large_size.bytes >= small_size.bytes &&
              large_size.bytes - small_size.bytes <= 64 && small_size.blocks == 2 &&
              large_size.blocks == 128,
          "expansion size does not grow with the pulse count outside the block list");
  }
}  // namespace

// The timeline's nominal receive reference: H for an analytic antenna whose mount rolls or
// pitches it, nothing for a yaw-only mount, radar.nominal_rx_jones as authored over the
// derived value, and the refusals at the scenario's key paths.
void check_nominal_jones(const std::string& root) {
  const std::string h = "      nominal_rx_jones: [[1.0, 0.0], [0.0, 0.0]]\n";
  const std::string beam =
      "type: analytic, family: gaussian, az_beamwidth_rad: 0.1, "
      "el_beamwidth_rad: 0.1";
  // A 2-degree pitch and a 2-degree yaw, unit to double precision.
  const Expansion pitched = expand(
      kMinimal,
      {{"radar.rx_antenna",
        "{" + beam + ", pattern_to_body: [0.9998476951563913, 0, 0.01745240643728351, 0]}"}});
  check(is_ok(pitched.status) && contains(pitched.yaml, h),
        std::string("a pitched analytic antenna gives the H reference (") + pitched.error.path +
            ": " + pitched.error.message + ")");
  const Expansion rolled = expand(
      kMinimal,
      {{"radar.antenna",
        "{" + beam + ", pattern_to_body: [0.9998476951563913, 0.01745240643728351, 0, 0]}"}});
  check(is_ok(rolled.status) && contains(rolled.yaml, h),
        "a rolled analytic antenna gives the H reference");
  const Expansion yawed = expand(
      kMinimal,
      {{"radar.antenna",
        "{" + beam + ", pattern_to_body: [0.9998476951563913, 0, 0, 0.01745240643728351]}"}});
  check(is_ok(yawed.status) && !contains(yawed.yaml, "nominal_rx_jones"),
        "a yaw-only mount keeps the antenna scalar, without a reference");
  check(!contains(expand(kMinimal).yaml, "nominal_rx_jones"),
        "isotropic antennas have no reference");

  const std::string table =
      "{type: table, reference_frequency_hz: 77.0e9, coordinate_system: az_el, "
      "field_unit: sqrt_gain, phase_center_body_m: [0, 0, 0], azimuth_rad: [-0.5, 0.5], "
      "elevation_rad: [-0.5, 0.5], field_h: [[[1, 0], [1, 0]], [[1, 0], [1, 0]]], "
      "field_v: [[[0, 0], [0, 0]], [[0, 0], [0, 0]]], "
      "outside: {kind: constant, h: [0, 0], v: [0, 0]}}";
  check_error("table antenna without a reference",
              kMinimal,
              {{"radar.antenna", table}},
              "$.radar.antenna",
              "a table antenna needs radar.nominal_rx_jones");
  check_error("table rx antenna without a reference",
              kMinimal,
              {{"radar.rx_antenna", table}},
              "$.radar.rx_antenna",
              "a table antenna needs radar.nominal_rx_jones");
  const Expansion tabled =
      expand(kMinimal,
             {{"radar.tx_antenna", table}, {"radar.nominal_rx_jones", "[[0, 0], [1, 0]]"}});
  check(is_ok(tabled.status) && contains(tabled.yaml, "      nominal_rx_jones: [[0, 0], [1, 0]]\n"),
        "a table antenna takes radar.nominal_rx_jones as authored");
  const Expansion explicit_v =
      expand(kMinimal,
             {{"radar.rx_antenna", "{type: polarized, polarization: {kind: V}}"},
              {"radar.nominal_rx_jones", "[[1, 0], [0, 0.5]]"}});
  check(is_ok(explicit_v.status) &&
            contains(explicit_v.yaml, "      nominal_rx_jones: [[1, 0], [0, 0.5]]\n") &&
            !contains(explicit_v.yaml, "[[0.0, 0.0], [1.0, 0.0]]"),
        "radar.nominal_rx_jones takes precedence over the receive polarization");
  check_error("reference with scalar antennas",
              kMinimal,
              {{"radar.nominal_rx_jones", "[[1, 0], [0, 0]]"}},
              "$.radar.nominal_rx_jones",
              "applies only with a polarized, table or tilted antenna");
  check_error("reference with a yaw-only mount",
              kMinimal,
              {{"radar.antenna",
                "{" + beam +
                    ", pattern_to_body: [0.9998476951563913, 0, 0, "
                    "0.01745240643728351]}"},
               {"radar.nominal_rx_jones", "[[1, 0], [0, 0]]"}},
              "$.radar.nominal_rx_jones",
              "applies only with a polarized, table or tilted antenna");

  // FMCW follows the same rules: its dechirped timeline takes the reference too.
  const std::string fmcw =
      read_file(root + "/examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml");
  const std::string v = "      nominal_rx_jones: [[0.0, 0.0], [1.0, 0.0]]\n";
  const Expansion fmcw_scalar = expand(fmcw);
  check(is_ok(fmcw_scalar.status) && !contains(fmcw_scalar.yaml, "nominal_rx_jones"),
        "fmcw with scalar antennas has no reference");
  const Expansion fmcw_polarized = expand(
      fmcw,
      {{"radar.rx_antenna", "{type: polarized, family: isotropic, polarization: {kind: V}}"}});
  check(is_ok(fmcw_polarized.status) && contains(fmcw_polarized.yaml, v) &&
            contains(fmcw_polarized.yaml, "      domain: \"dechirped\"\n"),
        std::string("fmcw with a polarized antenna gives its polarization as the reference (") +
            fmcw_polarized.error.path + ": " + fmcw_polarized.error.message + ")");
  const Expansion fmcw_pitched = expand(
      fmcw,
      {{"radar.rx_antenna",
        "{" + beam + ", pattern_to_body: [0.9998476951563913, 0, 0.01745240643728351, 0]}"}});
  check(is_ok(fmcw_pitched.status) && contains(fmcw_pitched.yaml, h),
        "fmcw with a pitched analytic antenna gives the H reference");
  check_error("fmcw table antenna without a reference",
              fmcw,
              {{"radar.tx_antenna", table}},
              "$.radar.tx_antenna",
              "a table antenna needs radar.nominal_rx_jones");
  const Expansion fmcw_tabled =
      expand(fmcw, {{"radar.tx_antenna", table}, {"radar.nominal_rx_jones", "[[0, 0], [1, 0]]"}});
  check(is_ok(fmcw_tabled.status) &&
            contains(fmcw_tabled.yaml, "      nominal_rx_jones: [[0, 0], [1, 0]]\n"),
        "fmcw with a table antenna takes radar.nominal_rx_jones as authored");
  const Expansion fmcw_authored =
      expand(fmcw,
             {{"radar.rx_antenna", "{type: polarized, family: isotropic, polarization: {kind: V}}"},
              {"radar.nominal_rx_jones", "[[1, 0], [0, 0.5]]"}});
  check(is_ok(fmcw_authored.status) &&
            contains(fmcw_authored.yaml, "      nominal_rx_jones: [[1, 0], [0, 0.5]]\n") &&
            !contains(fmcw_authored.yaml, v),
        "fmcw takes radar.nominal_rx_jones over the receive polarization");
  check_error("fmcw reference with scalar antennas",
              fmcw,
              {{"radar.nominal_rx_jones", "[[1, 0], [0, 0]]"}},
              "$.radar.nominal_rx_jones",
              "applies only with a polarized, table or tilted antenna");
}

// An error from validating an expansion, as locate() reports it: the scenario path and message.
struct Located {
  bool rewritten = false;
  std::string path, message;
};

Located locate_error(const std::string& source,
                     const std::string& path,
                     const std::string& message = "value below minimum") {
  scenario::ScenarioText* output = nullptr;
  config::Error error{};
  const Status status =
      scenario::expand(param_string(source), nullptr, 0, scenario::RunIdentity{}, output, error);
  if (!is_ok(status) || !output) {
    check(false, "locate: expands (" + std::string(error.path) + ": " + error.message + ")");
    return {};
  }
  error = {};
  std::snprintf(error.path, sizeof(error.path), "%s", path.c_str());
  std::snprintf(error.message, sizeof(error.message), "%s", message.c_str());
  Located result;
  result.rewritten = scenario::locate(*output, error);
  result.path = error.path;
  result.message = error.message;
  scenario::destroy_text(output);
  return result;
}

void check_located(const std::string& name,
                   const std::string& source,
                   const std::string& pipeline_path,
                   const std::string& scenario_path) {
  const Located result = locate_error(source, pipeline_path);
  check(result.rewritten, name + ": rewritten");
  check(result.path == scenario_path,
        name + ": path " + result.path + " (want " + scenario_path + ")");
  check(result.message == "value below minimum (pipeline path " + pipeline_path + ")",
        name + ": message '" + result.message + "'");
}

// Errors at an expanded pipeline path name the scenario key that fed it: authored values
// at their own key, authored mappings with the rest of the path below them, generated sections
// at the section.
void check_error_origins(const std::string& root) {
  std::string pd =
      replace(kMinimal,
              "  waveform: {family: barker13, chip_duration: 1.0e-8}\n",
              "  waveform: {family: lfm, duration: 1.0e-7, bandwidth: 1.0e7}\n"
              "  peak_power_w: 5\n"
              "  antenna: {type: analytic, family: gaussian, power_gain: 100}\n"
              "  receiver: {noise: {temperature_k: 290, bandwidth_hz: 1.0e8}, gain: 2}\n");
  pd = replace(pd,
               "output: {dir: out}\n",
               "output: {dir: out}\nprocessing: {cfar: {fa_prob: 0.5}}\n");

  check_located("scalar", pd, "$.models.timeline.params.peak_power_w", "$.radar.peak_power_w");
  check_located("prf", pd, "$.models.timeline.params.timing.prf_hz", "$.radar.prf_hz");
  check_located("samples", pd, "$.models.timeline.params.sample_count", "$.radar.samples");
  check_located("waveform key",
                pd,
                "$.models.waveform.params.bandwidth",
                "$.radar.waveform.bandwidth");
  check_located("waveform missing key",
                pd,
                "$.models.waveform.params.support_sigma",
                "$.radar.waveform.support_sigma");
  check_located("waveform model", pd, "$.models.waveform", "$.radar.waveform");
  check_located("timeline section", pd, "$.models.timeline.models", "$.radar");
  check_located("compress capacity", pd, "$.stages.compress.capacity", "$.radar");
  check_located("antenna type", pd, "$.models.tx_antenna.type", "$.radar.antenna.type");
  check_located("antenna params",
                pd,
                "$.models.rx_antenna.params.az_beamwidth_rad",
                "$.radar.antenna.az_beamwidth_rad");
  check_located("renamed receiver key",
                pd,
                "$.models.receiver_noise.params.noise.noise_bandwidth_hz",
                "$.radar.receiver.noise.bandwidth_hz");
  check_located("receiver section",
                pd,
                "$.models.receiver_noise.params.noise.mode",
                "$.radar.receiver");
  check_located("target",
                pd,
                "$.models.scene.params.targets[0].rcs_sqm",
                "$.scene.targets[0].rcs_sqm");
  check_located("target entry", pd, "$.models.scene.params.targets[0].id", "$.scene.targets[0].id");
  check_located("platform", pd, "$.models.platform", "$.platform");
  check_located("platform attitude",
                pd,
                "$.models.platform.params.attitude[0]",
                "$.platform.attitude[0]");
  check_located("cfar authored", pd, "$.stages.cfar.params.fa_prob", "$.processing.cfar.fa_prob");
  check_located("cfar default",
                pd,
                "$.stages.cfar.params.range_train",
                "$.processing.cfar.range_train");
  check_located("execution",
                pd,
                "$.execution.memory_plan.pulses_per_block",
                "$.execution.pulses_per_block");

  check_located("receiver effect", pd, "$.models.receiver_gain", "$.radar.receiver.gain");
  check_located("receiver effect params",
                pd,
                "$.models.receiver_gain.params.gain",
                "$.radar.receiver.gain");

  // Paths outside anything the scenario fed are left as they are, and so are the model and
  // stage types the expansion chose: a missing one means a plug-in is not loaded.
  for (const std::string path : {"$",
                                 "$.flows[0]",
                                 "$.models",
                                 "$.models.timelines",
                                 "$.execution.host_memory_budget",
                                 "$.models.scene.type",
                                 "$.models.waveform.type",
                                 "$.stages.cfar.type"}) {
    const Located kept = locate_error(pd, path);
    check(!kept.rewritten && kept.path == path && kept.message == "value below minimum",
          "untagged " + path + ": kept (" + kept.path + ": " + kept.message + ")");
  }

  // FMCW ramp: the law's own keys and the waveform model's checks.
  const std::string fmcw =
      read_file(root + "/examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml");
  check_located("ramp slope",
                fmcw,
                "$.models.waveform.params.slope_hz_per_s",
                "$.radar.ramp.slope_hz_per_s");
  check_located("ramp model", fmcw, "$.models.waveform", "$.radar.ramp");
  check_located("ramp timing", fmcw, "$.models.timeline.models", "$.radar");

  // Land clutter regions keep their authored index.
  const std::string clutter = read_file(
      root + "/examples/simulation/scenarios/land-clutter/pulse-doppler/surveillance-pd.yaml");
  check_located("clutter shape",
                clutter,
                "$.models.clutter.params.regions[0].shape.annulus.range_m",
                "$.clutter.regions[0].shape.annulus.range_m");
  check_located("clutter terrain",
                clutter,
                "$.models.clutter.params.regions[0].terrain.gamma_db",
                "$.clutter.regions[0].terrain.gamma_db");
  check_located("clutter region",
                clutter,
                "$.models.clutter.params.regions[0].seed",
                "$.clutter.regions[0]");

  // SAR image keys.
  const std::string sar =
      read_file(root + "/examples/simulation/scenarios/sar/spotlight/config/sar-fd-scenario.yaml");
  check_located("sar image", sar, "$.stages.process.params.nx", "$.processing.image.nx");
  check_located("sar image dx", sar, "$.stages.process.params.dx", "$.processing.image.dx_m");
  check_located("sar image section",
                sar,
                "$.stages.process.params.grid_origin_m",
                "$.processing.image");

  // A long message keeps its scenario path; the note is cut to the message buffer.
  const Located long_message =
      locate_error(pd, "$.models.timeline.params.peak_power_w", std::string(600, 'x'));
  check(long_message.rewritten && long_message.path == "$.radar.peak_power_w" &&
            long_message.message.size() == sizeof(config::Error{}.message) - 1,
        "long message: path kept, message cut to the buffer");

  // Phase-code families start at support_origin 0 unless authored.
  for (const std::string family :
       {"{family: barker, chip_count: 13, chip_duration: 1.0e-8}",
        "{family: polyphase, code: frank, chip_count: 16, chip_duration: 1.0e-8}",
        "{family: rectangular, duration: 1.0e-7}",
        "{family: phase_code, chip_duration: 1.0e-8, chips: [[1, 0], [-1, 0]]}"}) {
    const Expansion defaulted =
        expand(replace(kMinimal, "{family: barker13, chip_duration: 1.0e-8}", family));
    check(is_ok(defaulted.status) && contains(defaulted.yaml, "    support_origin: 0.0\n"),
          family + ": support_origin defaults to 0");
  }
  const Expansion authored =
      expand(replace(kMinimal,
                     "{family: barker13, chip_duration: 1.0e-8}",
                     "{family: rectangular, duration: 1.0e-7, support_origin: 2.0e-9}"));
  check(contains(authored.yaml, "support_origin: ") &&
            !contains(authored.yaml, "support_origin: 0.0"),
        "authored support_origin is kept");
  const Expansion lfm = expand(replace(kMinimal,
                                       "{family: barker13, chip_duration: 1.0e-8}",
                                       "{family: lfm, duration: 1.0e-7, bandwidth: 1.0e7}"));
  check(!contains(lfm.yaml, "support_origin"), "lfm has no support_origin");
}

// Scenario execution keys: the pipeline options pass through as authored (blocks_in_flight
// and cuda_graphs over the derived values), memory_plan keys merge into the derived plan,
// RNG words take the pipeline's forms, and the keys the scenario derives stay refused.
void check_execution() {
  const Expansion options = expand(
      kMinimal,
      {{"execution",
        "{pacing: real_time, blocks_in_flight: 4, cuda_graphs: true, graph_cache_entries: 8, "
        "graph_max_nodes: 2048, host_queue_depth: 3, completed_queue_depth: 2, "
        "host_memory_budget: 1000000, replay_rate_hz: 250}"}});
  check(is_ok(options.status),
        std::string("pipeline execution options expand (") + options.error.path + ": " +
            options.error.message + ")");
  check(contains(options.yaml, "  blocks_in_flight: 4\n  cuda_graphs: true\n") &&
            !contains(options.yaml, "blocks_in_flight: 1") &&
            !contains(options.yaml, "cuda_graphs: false"),
        "authored blocks_in_flight and cuda_graphs replace the derived values");
  for (const std::string option : {"  pacing: \"real_time\"\n",
                                   "  graph_cache_entries: 8\n",
                                   "  graph_max_nodes: 2048\n",
                                   "  host_queue_depth: 3\n",
                                   "  completed_queue_depth: 2\n",
                                   "  host_memory_budget: 1000000\n",
                                   "  replay_rate_hz: 250\n"})
    check(contains(options.yaml, option), "execution passes through " + option);
  check(!contains(expand(kMinimal).yaml, "pacing") &&
            contains(expand(kMinimal).yaml, "  blocks_in_flight: 1\n  cuda_graphs: false\n"),
        "absent execution options keep the derived values");

  const Expansion plan =
      expand(kMinimal,
             {{"execution",
               "{memory_plan: {latency_budget_ns: 5000000, memory_budget_bytes: 1073741824, "
               "efficiency_windows: 2}}"}});
  check(is_ok(plan.status) &&
            contains(plan.yaml,
                     "  memory_plan:\n    pulses_per_block: 4\n    maximum_windows: 4\n"
                     "    efficiency_windows: 2\n    latency_budget_ns: 5000000\n"
                     "    memory_budget_bytes: 1073741824\n"),
        "authored memory_plan keys merge into the derived plan");
  const Expansion history_plan =
      expand(kMinimal,
             {{"radar.history_pulses", "1"},
              {"execution", "{memory_plan: {latency_budget_ns: 5000000}}"}});
  check(is_ok(history_plan.status) &&
            contains(history_plan.yaml,
                     "  memory_plan:\n    pulses_per_block: 4\n    maximum_windows: 4\n"
                     "    latency_budget_ns: 5000000\n"),
        "memory_plan keys merge into the derived plan with PD history");
  for (const char* key : {"pulses_per_block", "maximum_windows"})
    check_error(std::string("memory_plan.") + key,
                kMinimal,
                {{"execution", std::string("{memory_plan: {") + key + ": 4}}"}},
                std::string("$.execution.memory_plan.") + key,
                "the scenario derives it from execution.pulses_per_block");
  check_error("memory_plan.halo_transmissions",
              kMinimal,
              {{"execution", "{memory_plan: {halo_transmissions: 1}}"}},
              "$.execution.memory_plan.halo_transmissions",
              "unknown scenario key");
  check_error("memory_plan is a mapping",
              kMinimal,
              {{"execution", "{memory_plan: 1}"}},
              "$.execution.memory_plan",
              "expected a mapping");
  for (const char* key : {"blocks: []",
                          "run_id: 1",
                          "devices: [0]",
                          "outputs: []",
                          "truth_enabled: true",
                          "inputs: {}",
                          "release_offsets_ns: [0]"}) {
    const std::string name(key, std::string_view(key).find(':'));
    check_error("derived execution key " + name,
                kMinimal,
                {{"execution", std::string("{") + key + "}"}},
                "$.execution." + name,
                "unknown scenario key");
  }

  const Expansion words = expand(kMinimal, {{"execution", "{rng: [1, \"0x08bb6c7399fc3bfd\"]}"}});
  check(is_ok(words.status) && contains(words.yaml, "  rng: [1, \"0x08bb6c7399fc3bfd\"]\n"),
        "execution.rng takes integer and hex-text words");
  check(
      contains(expand(kMinimal).yaml, "  rng: [\"0x672fd13a5ac2114f\", \"0x08bb6c7399fc3bfd\"]\n"),
      "execution.rng defaults to the example key");
  check_error("rng word kind",
              kMinimal,
              {{"execution", "{rng: [1.5, 2]}"}},
              "$.execution.rng[0]",
              "expected an integer or 0x hex text");
  check_error("rng word count",
              kMinimal,
              {{"execution", "{rng: [1]}"}},
              "$.execution.rng",
              "expected two words");
}

namespace {
  // ------------------------------------------------------------------------------------------
  // The sea: `sea: {surface, clutter}`.

  // kMinimal in X band with polarized V antennas and a sea section (`surface` and `clutter`
  // as YAML flow mappings).
  std::string sea_minimal(const std::string& surface, const std::string& clutter) {
    std::string text = replace(kMinimal, "carrier_hz: 77.0e9", "carrier_hz: 9.65e9");
    text = replace(text,
                   "  waveform: {family: barker13, chip_duration: 1.0e-8}\n",
                   "  waveform: {family: barker13, chip_duration: 1.0e-8}\n"
                   "  antenna: {type: polarized, family: isotropic, polarization: {kind: V}}\n");
    return text + "sea:\n" + (surface.empty() ? "" : "  surface: " + surface + "\n") +
           "  clutter: " + clutter + "\n";
  }

  const std::string kSeaClutter =
      "{seed: 3, region: {origin_m: [80, -10], extent_m: [20, 20]}, patch_spacing_m: 1.0}";

  // The expansion's pipeline tree (empty when it does not parse).
  ParamTree expansion_tree(const Expansion& expansion) {
    config::Document* parsed = nullptr;
    config::Error error{};
    if (!is_ok(config::parse_yaml_tree(param_string(expansion.yaml), parsed, error)))
      return ParamTree::object();
    ParamTree tree = ParamTree::from_params(config::params(*parsed));
    config::destroy_document(parsed);
    return tree;
  }

  // The mechanism list of the scatter stage `stage`, as "[a, b]", or "(none)" without it.
  std::string sea_mechanisms(const Expansion& expansion, const char* stage = "scatter") {
    const ParamTree tree = expansion_tree(expansion);
    const ParamTree* stages = tree.find("stages");
    const ParamTree* found = stages ? stages->find(stage) : nullptr;
    if (found == nullptr) return "(none)";
    std::string list;
    for (const ParamTree& item : found->find("models")->find("mechanism")->items())
      list += (list.empty() ? "" : ", ") + std::string(item.string());
    return "[" + list + "]";
  }

  // Every scatter stage in order as "name [mechanisms] -> consumers of its carriers", joined by
  // "; ", e.g. "scatter [points] -> synthesize.carrier, raw.carrier; sea_scatter [ocean] ->
  // synthesize.carrier_1".
  std::string scatter_wiring(const Expansion& expansion) {
    const ParamTree tree = expansion_tree(expansion);
    const ParamTree* stages = tree.find("stages");
    const ParamTree* flows = tree.find("flows");
    if (stages == nullptr || flows == nullptr) return "";
    std::string wiring;
    for (const auto& [name, stage] : stages->entries()) {
      if (text_of(stage.find("type")) != "curf.simulation.stage.scatter") continue;
      std::string consumers;
      for (const ParamTree& flow : flows->items())
        if (flow.items()[0].string() == name + ".carrier")
          consumers += (consumers.empty() ? "" : ", ") + std::string(flow.items()[1].string());
      wiring += (wiring.empty() ? "" : "; ") + name + " " +
                sea_mechanisms(expansion, name.c_str()) + " -> " + consumers;
    }
    return wiring;
  }

  // The sea's models, the derived keys and their defaults, the scatter stage's mechanisms, the
  // block size, the work limits, and every refusal of the section at its path.
  void check_sea(const std::string& root) {
    const std::string text = sea_minimal("{seed: 7, sea_state: 4, direction_deg: 90}", kSeaClutter);
    const Expansion pd = expand(text);
    check(
        is_ok(pd.status),
        std::string("a pd sea scenario expands (") + pd.error.path + ": " + pd.error.message + ")");
    const ParamTree models = expanded_models(pd);
    const ParamTree* sea = models.find("sea");
    const ParamTree* surface = sea ? sea->find("params") : nullptr;
    check(sea && text_of(sea->find("type")) == "curf.ocean_surface.sea" && surface &&
              surface->entries().front().first == "epoch_gps_ns" &&
              surface->find("epoch_gps_ns")->integer() == 1400000000000000000 &&
              surface->find("seed")->integer() == 7 && surface->find("sea_state")->integer() == 4 &&
              number_of(surface->find("direction_deg")) == 90 && surface->size() == 4,
          "the sea model takes the surface as authored, its epoch first at the scenario epoch");
    const ParamTree* ocean = models.find("ocean");
    const ParamTree* clutter = ocean ? ocean->find("params") : nullptr;
    check(ocean && text_of(ocean->find("type")) == "curf.sea_clutter.ocean" &&
              text_of(ocean->find("models")->find("sea")) == "sea" && clutter &&
              clutter->find("seed")->integer() == 3 &&
              number_of(clutter->find("patch_spacing_m")) == 1.0 &&
              number_of(clutter->find("frequency_hz")) == 9.65e9 &&
              clutter->find("max_block_rows")->integer() == 4 && clutter->size() == 5,
          "the clutter binds the sea, with the carrier and the block size derived");
    check(scatter_wiring(pd) ==
              "scatter [points] -> synthesize.carrier; sea_scatter [ocean] -> synthesize.carrier_1",
          "with targets: the points in scatter, the sea clutter in sea_scatter (carrier_1): " +
              scatter_wiring(pd));
    check(contains(pd.yaml, "\n  truth_enabled: false\n"), "a sea scenario writes no truth");
    // The work limits: the scatter stage's int32 carrier bound plus the target per window.
    check(contains(pd.yaml, "    max_carriers: " + std::to_string((2147483647LL + 1) * 4) + "\n") &&
              contains(pd.yaml, "    max_bytes: " + std::to_string((2147483647LL + 1) * 4 * 64)),
          "the work limits bound the sea clutter by the scatter stage's carrier capacity");

    // Authored derived keys, and a target-free scene.
    const std::string no_targets =
        replace(sea_minimal("{epoch_gps_ns: -5, seed: 7}",
                            "{seed: 3, region: {origin_m: [80, -10], extent_m: [20, 20]}, "
                            "patch_spacing_m: 1.0, frequency_hz: 9.7e9}"),
                "scene:\n  targets: [{id: 1, position_m: [30, 0, 0]}]\n",
                "");
    const Expansion authored = expand(no_targets);
    const ParamTree authored_models = expanded_models(authored);
    check(is_ok(authored.status) &&
              authored_models.find("sea")->find("params")->find("epoch_gps_ns")->integer() == -5 &&
              number_of(authored_models.find("ocean")->find("params")->find("frequency_hz")) ==
                  9.7e9 &&
              scatter_wiring(authored) == "sea_scatter [ocean] -> synthesize.carrier" &&
              authored_models.find("points") == nullptr && authored_models.find("scene") == nullptr,
          "an authored epoch and frequency are kept; without targets pd has sea_scatter alone, on "
          "carrier: " +
              scatter_wiring(authored));
    // A surface left out is an empty mapping: the epoch alone.
    const Expansion bare = expand(sea_minimal("", kSeaClutter));
    check(is_ok(bare.status) && expanded_models(bare).find("sea")->find("params")->size() == 1,
          "an absent surface gives the sea model its epoch alone");

    // The block size: 16 by default with a sea, in pd and in sar, the clutter's max_block_rows
    // following an authored one.
    const Expansion long_pd = expand(text, {{"radar.pulses", "40"}});
    check(is_ok(long_pd.status) && contains(long_pd.yaml, "block_index: 2") &&
              !contains(long_pd.yaml, "block_index: 3") &&
              contains(long_pd.yaml, "window_begin: 32\n      window_count: 8") &&
              expanded_models(long_pd)
                      .find("ocean")
                      ->find("params")
                      ->find("max_block_rows")
                      ->integer() == 16,
          "pd with a sea: blocks of 16 pulses by default");
    const Expansion blocks =
        expand(text, {{"radar.pulses", "40"}, {"execution", "{pulses_per_block: 20}"}});
    check(is_ok(blocks.status) && expanded_models(blocks)
                                          .find("ocean")
                                          ->find("params")
                                          ->find("max_block_rows")
                                          ->integer() == 20,
          "an authored pulses_per_block is the clutter's max_block_rows");
    const std::string sar_text =
        replace(text, "mode: pd", "mode: sar") +
        "processing: {image: {center_m: [90, 0, 0], nx: 1, ny: 1, dx_m: 1, dy_m: 1, method: "
        "exact}}\n";
    const Expansion sar = expand(sar_text, {{"radar.pulses", "40"}});
    check(is_ok(sar.status) && contains(sar.yaml, "block_index: 2") &&
              !contains(sar.yaml, "block_index: 3"),
          std::string("sar with a sea: blocks of 16 pulses by default (") + sar.error.path + ": " +
              sar.error.message + ")");
    // In sar the block writer takes scatter's carriers, never sea_scatter's: with targets the
    // points feed synthesis and the writer; without them there is no stage `scatter`, no point
    // models and no writer carrier input (the run records no carriers).
    check(scatter_wiring(sar) ==
              "scatter [points] -> synthesize.carrier, raw.carrier; "
              "sea_scatter [ocean] -> synthesize.carrier_1",
          "sar with targets: " + scatter_wiring(sar));
    const Expansion sar_alone =
        expand(replace(sar_text, "scene:\n  targets: [{id: 1, position_m: [30, 0, 0]}]\n", ""));
    const ParamTree alone_models = expanded_models(sar_alone);
    check(is_ok(sar_alone.status) &&
              scatter_wiring(sar_alone) == "sea_scatter [ocean] -> synthesize.carrier",
          std::string("sar without targets: sea_scatter on carrier and nothing to the writer (") +
              sar_alone.error.path + ": " + sar_alone.error.message +
              "): " + scatter_wiring(sar_alone));
    check(alone_models.find("scene") == nullptr && alone_models.find("points") == nullptr &&
              alone_models.find("rcs") == nullptr && !contains(sar_alone.yaml, "raw.carrier"),
          "sar without targets: no placeholder target and no writer carrier input");

    // Refusals.
    check_error("sea in fmcw",
                text,
                {{"mode", "fmcw"}},
                "$.sea",
                "sea applies to modes pd and sar");
    check_error("sea with land clutter",
                text,
                {{"clutter", clutter_section()}},
                "$.sea",
                "sea is exclusive with clutter and terrain");
    check_error("sea with terrain",
                sar_text,
                {{"terrain", "{clutter: {}}"}},
                "$.sea",
                "sea is exclusive with clutter and terrain");
    check_error("sea without clutter",
                replace(text, "  clutter: " + kSeaClutter + "\n", ""),
                {},
                "$.sea.clutter",
                "required key is missing");
    check_error("sea clutter max_block_rows",
                sea_minimal("", "{seed: 3, max_block_rows: 4}"),
                {},
                "$.sea.clutter.max_block_rows",
                "the scenario derives it from execution.pulses_per_block");
    check_error("sea unknown key",
                text + "  waves: {}\n",
                {},
                "$.sea.waves",
                "unknown scenario key");
    check_error("sea surface not a mapping",
                sea_minimal("3", kSeaClutter),
                {},
                "$.sea.surface",
                "expected a mapping");
    check_error("sea with history pulses",
                text,
                {{"radar.history_pulses", "1"}},
                "$.radar.history_pulses",
                "sea clutter refuses look-back transmissions");
    check_error(
        "sea with scalar antennas",
        replace(text,
                "  antenna: {type: polarized, family: isotropic, polarization: {kind: V}}\n",
                ""),
        {},
        "$.sea.clutter",
        "need a polarized, table or tilted antenna");
    check(is_ok(expand(replace(text,
                               "  antenna: {type: polarized, family: isotropic, polarization: "
                               "{kind: V}}\n",
                               "  rx_antenna: {type: polarized, family: isotropic, polarization: "
                               "{kind: H}}\n"))
                    .status),
          "a polarized receive antenna alone is enough for the sea");
    check_error("bistatic sea",
                text,
                {{"platforms", "{tx: {}, rx: {position_m: [0, 100, 0]}}"},
                 {"radar.transmitter", "{platform: tx}"},
                 {"radar.receivers", "[{platform: rx}]"}},
                "$.sea",
                "bistatic does not support sea yet");

    // No example scenario's expansion has a sea.
    for (const char* path :
         {"examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml",
          "examples/simulation/scenarios/land-clutter/pulse-doppler/airborne-pd.yaml",
          "examples/simulation/scenarios/sar/spotlight/config/sar-fd-scenario.yaml",
          "tests/simulator/terrain_rural_64m.yaml"}) {
      const Expansion example = expand(read_file(root + "/" + path));
      check(is_ok(example.status) && !contains(example.yaml, "curf.ocean_surface") &&
                !contains(example.yaml, "curf.sea_clutter"),
            std::string(path) + ": no sea in the expansion");
    }
  }

  // ------------------------------------------------------------------------------------------
  // The sea scenario of a sea-clutter SAR example case against the example's own pipeline
  // (sea_example_case.py's directory).

  ParamTree parse_tree(const std::string& yaml, const std::string& label) {
    config::Document* parsed = nullptr;
    config::Error error{};
    if (!is_ok(config::parse_yaml_tree(param_string(yaml), parsed, error))) {
      check(false, label + ": parses (" + error.path + ": " + error.message + ")");
      return ParamTree::object();
    }
    ParamTree tree = ParamTree::from_params(config::params(*parsed));
    config::destroy_document(parsed);
    return tree;
  }

  ParamTree without_keys(const ParamTree& object, std::initializer_list<std::string_view> keys) {
    ParamTree result = ParamTree::object();
    for (const auto& [key, value] : object.entries())
      if (std::find(keys.begin(), keys.end(), key) == keys.end()) result.set(key, value);
    return result;
  }

  // The first difference of `a` and `b` (mappings compared by key, lists in order), or empty.
  std::string tree_difference(const ParamTree& a, const ParamTree& b, const std::string& path) {
    if (a.kind() == ParamKind::object && b.kind() == ParamKind::object) {
      for (const auto& [key, value] : a.entries()) {
        const ParamTree* other = b.find(key);
        if (other == nullptr) return path + "." + key + " (only in the scenario's)";
        const std::string inner = tree_difference(value, *other, path + "." + key);
        if (!inner.empty()) return inner;
      }
      for (const auto& [key, value] : b.entries())
        if (a.find(key) == nullptr) return path + "." + key + " (only in the example's)";
      return {};
    }
    if (a.kind() == ParamKind::list && b.kind() == ParamKind::list) {
      if (a.size() != b.size()) return path + " (lengths differ)";
      for (std::size_t i = 0; i < a.size(); ++i) {
        const std::string inner =
            tree_difference(a.items()[i], b.items()[i], path + "[" + std::to_string(i) + "]");
        if (!inner.empty()) return inner;
      }
      return {};
    }
    const bool numbers = (a.kind() == ParamKind::integer || a.kind() == ParamKind::real) &&
                         (b.kind() == ParamKind::integer || b.kind() == ParamKind::real);
    if (numbers) return number_of(&a) == number_of(&b) ? std::string() : path;
    if (a.kind() != b.kind()) return path + " (kinds differ)";
    if (a.kind() == ParamKind::string) return a.string() == b.string() ? std::string() : path;
    if (a.kind() == ParamKind::boolean) return a.boolean() == b.boolean() ? std::string() : path;
    return {};
  }

  // The flows of `pipeline` as sorted "producer -> consumer" text.
  std::vector<std::string> flow_list(const ParamTree& pipeline) {
    std::vector<std::string> flows;
    for (const ParamTree& flow : pipeline.find("flows")->items())
      flows.push_back(std::string(flow.items()[0].string()) + " -> " +
                      std::string(flow.items()[1].string()));
    std::sort(flows.begin(), flows.end());
    return flows;
  }

  // `directory` holds pipeline.yaml (the example's) and sea-scenario.yaml. The expansion of the
  // sea scenario under the example's run identity must equal the example's pipeline except for
  // what the format cannot express, each removed here and printed:
  // 1. the work limits: the example sizes them from its patch count, the scenario bounds the
  //    sea clutter by the scatter stage's int32 carrier capacity (both only gate);
  // 2. the matched reference's setup_work_limits, which the example raises for image formation.
  // The stages and flows are equal: both run the sea in `sea_scatter`, which feeds synthesis,
  // and neither has a stage `scatter`, point models or a writer carrier input (the example
  // drops its expanded point target).
  // `committed`, when given, is the scenario file a test keeps: its text below its comment
  // header must be sea-scenario.yaml's.
  void check_sea_example(const std::string& root,
                         const std::string& directory,
                         const std::string& committed) {
    const std::string label = directory + "/sea-scenario.yaml";
    const std::string source = read_file(label);
    check(!source.empty(), label + ": readable");
    if (!committed.empty()) {
      std::string text = read_file(committed);
      while (!text.empty() && text.front() == '#') text.erase(0, text.find('\n') + 1);
      check(text == source, committed + ": its scenario is sea_example_case.py's for its case");
    }
    // curf-run expands a scenario with the run identity 1, 1, 1.
    const scenario::RunIdentity identity{};
    scenario::ScenarioText* output = nullptr;
    config::Error error{};
    const Status status =
        scenario::expand(param_string(source), nullptr, 0, identity, output, error);
    check(is_ok(status), label + ": expands (" + error.path + ": " + error.message + ")");
    if (!is_ok(status)) return;
    const ParamString yaml = scenario::text(*output);
    ParamTree ours = parse_tree(std::string(yaml.data, yaml.size), label);
    scenario::destroy_text(output);
    ParamTree theirs = parse_tree(read_file(directory + "/pipeline.yaml"), "pipeline.yaml");

    const ParamTree* stages = theirs.find("stages");
    check(stages && stages->find("sea_scatter") && !stages->find("scatter"),
          "the example has the stage sea_scatter and no stage scatter");
    const std::vector<std::string> before = flow_list(theirs);
    check(flow_list(ours) == before, label + ": the flows differ");
    ours.set("flows", ParamTree::list());
    theirs.set("flows", ParamTree::list());
    // 1. and 2.
    for (ParamTree* tree : {&ours, &theirs}) {
      tree->set("execution", without_keys(*tree->find("execution"), {"work_limits"}));
      ParamTree models = *tree->find("models");
      ParamTree reference = *models.find("reference");
      reference.set("params", without_keys(*reference.find("params"), {"setup_work_limits"}));
      models.set("reference", reference);
      tree->set("models", models);
    }
    const std::string difference = tree_difference(ours, theirs, "$");
    check(difference.empty(), label + ": the expansion differs from the example at " + difference);
    std::printf(
        "%s: equal to the example's pipeline (%zu flows, its stages and models) but for: the "
        "work limits, the matched reference's setup_work_limits\n",
        label.c_str(),
        before.size());
  }

  // ------------------------------------------------------------------------------------------
  // Meshes: `meshes`, `mesh_scene`, `terrain.objects` and `sea.hulls`.

  // kMinimal in SAR (10 GHz) with `sections` (top-level YAML) added.
  std::string mesh_minimal(const std::string& sections) {
    std::string text = replace(kMinimal, "mode: pd", "mode: sar");
    text = replace(text, "carrier_hz: 77.0e9", "carrier_hz: 1.0e10");
    return text + sections +
           "processing: {image: {center_m: [0, 30, 0], nx: 1, ny: 1, dx_m: 1, dy_m: 1, method: "
           "exact}}\n";
  }

  const std::string kPlate =
      "  plate:\n    mesh: {procedural: {shape: plate, width_m: 2, height_m: 2, subdivisions: 1}}\n"
      "    position_m: [0, 30, 0]\n    scattering: {method: po, max_tile_m: 0.5}\n";

  std::string stage_list(const ParamTree& pipeline, const char* stage) {
    const ParamTree* found = pipeline.find("stages")->find(stage);
    if (found == nullptr) return "(none)";
    std::string list;
    for (const ParamTree& item : found->find("models")->find("mechanism")->items())
      list += (list.empty() ? "" : ", ") + std::string(item.string());
    return "[" + list + "]";
  }

  ParamTree expanded_tree(const Expansion& expansion) {
    config::Document* parsed = nullptr;
    config::Error error{};
    if (!is_ok(config::parse_yaml_tree(param_string(expansion.yaml), parsed, error)))
      return ParamTree::object();
    ParamTree tree = ParamTree::from_params(config::params(*parsed));
    config::destroy_document(parsed);
    return tree;
  }

  // The models, stages, flows, derived keys, block size and work limits of the mesh sections, and
  // every refusal at its path.
  void check_meshes(const std::string& root) {
    // With targets: [points] in scatter, the mesh in mesh_scatter feeding carrier_1.
    const Expansion two = expand(mesh_minimal("meshes:\n" + kPlate));
    check(
        is_ok(two.status),
        std::string("a mesh scenario expands (") + two.error.path + ": " + two.error.message + ")");
    const ParamTree pipeline = expanded_tree(two);
    const ParamTree& models = *pipeline.find("models");
    check(stage_list(pipeline, "scatter") == "[points]" &&
              stage_list(pipeline, "mesh_scatter") == "[mesh_plate_po]",
          "with targets the mesh runs in mesh_scatter");
    check(contains(two.yaml, "[\"schedule.pulse\", \"mesh_scatter.pulse\"]") &&
              contains(two.yaml, "[\"mesh_scatter.carrier\", \"synthesize.carrier_1\"]") &&
              contains(two.yaml, "[\"scatter.carrier\", \"raw.carrier\"]") &&
              !contains(two.yaml, "mesh_scatter.carrier\", \"raw"),
          "mesh_scatter feeds synthesize.carrier_1 only");
    const ParamTree* motion = models.find("mesh_plate_motion");
    const ParamTree* mesh = models.find("mesh_plate");
    const ParamTree* po = models.find("mesh_plate_po");
    check(motion && text_of(motion->find("type")) == "curf.simulation.platform.linear" &&
              motion->find("params")->find("entity_id")->integer() == 2 &&
              motion->find("params")->find("reference_epoch_gps_ns")->integer() ==
                  1400000000000000000,
          "the mesh's linear keys become mesh_plate_motion, entity 2, at the scenario epoch");
    check(mesh && text_of(mesh->find("type")) == "curf.complex_scene.mesh" &&
              mesh->find("params")->find("epoch_gps_ns")->integer() == 1400000000000000000 &&
              mesh->find("params")->find("mesh")->find("procedural") &&
              text_of(&mesh->find("models")->find("kinematics")->items()[0]) == "mesh_plate_motion",
          "the mesh model takes `mesh` as authored, the scenario epoch and its motion");
    check(po && text_of(po->find("type")) == "curf.complex_scene.po" &&
              text_of(po->find("models")->find("scene")) == "mesh_plate" &&
              po->find("models")->find("timeline") == nullptr &&
              number_of(po->find("params")->find("max_tile_m")) == 0.5 &&
              po->find("params")->find("method") == nullptr,
          "po binds the mesh with `scattering` as its params, without method");
    // The mesh solvers' one co-polarized amplitude is derived from the antennas: hh for scalar or
    // H/H antennas, vv for V/V; authoring it, or any other pair, is refused.
    check(text_of(po->find("params")->find("polarization")) == "hh",
          "scalar antennas give the mesh solver hh");
    const std::string vertical = "{type: polarized, family: isotropic, polarization: {kind: V}}";
    const std::string horizontal = "{type: polarized, family: isotropic, polarization: {kind: H}}";
    const ParamTree vv_models =
        expanded_models(expand(mesh_minimal("meshes:\n" + kPlate), {{"radar.antenna", vertical}}));
    check(
        vv_models.find("mesh_plate_po") &&
            text_of(vv_models.find("mesh_plate_po")->find("params")->find("polarization")) == "vv",
        "V/V antennas give the mesh solver vv");
    const ParamTree hh_models = expanded_models(
        expand(mesh_minimal("meshes:\n" + kPlate), {{"radar.antenna", horizontal}}));
    check(
        hh_models.find("mesh_plate_po") &&
            text_of(hh_models.find("mesh_plate_po")->find("params")->find("polarization")) == "hh",
        "H/H antennas give the mesh solver hh");
    check_error(
        "an authored mesh polarization",
        mesh_minimal("meshes:\n" + replace(kPlate,
                                           "{method: po, max_tile_m: 0.5}",
                                           "{method: po, polarization: vv, max_tile_m: 0.5}")),
        {},
        "$.meshes.plate.scattering.polarization",
        "is derived from the radar antennas");
    check_error(
        "a circular antenna with a mesh",
        mesh_minimal("meshes:\n" + kPlate),
        {{"radar.antenna", "{type: polarized, family: isotropic, polarization: {kind: RHC}}"}},
        "$.meshes.plate.scattering",
        "needs H/H, V/V or scalar antennas");
    check_error("H transmit and V receive with a mesh",
                mesh_minimal("meshes:\n" + kPlate),
                {{"radar.tx_antenna", horizontal}, {"radar.rx_antenna", vertical}},
                "$.meshes.plate.scattering",
                "transmit antenna polarized H with a receive antenna polarized V");
    check_error("a scalar transmit and V receive with a mesh",
                mesh_minimal("meshes:\n" + kPlate),
                {{"radar.rx_antenna", vertical}},
                "$.meshes.plate.scattering",
                "needs H/H, V/V or scalar antennas");

    // The work limits: the targets plus the int32 bound of the mesh stage, per window.
    check(contains(two.yaml, "    max_carriers: " + std::to_string((2147483647LL + 1) * 4) + "\n"),
          "the work limits bound the meshes by the scatter stage's carrier capacity");
    const Expansion authored = expand(mesh_minimal("meshes:\n" + kPlate),
                                      {{"execution", "{work_limits: {max_carriers: 99}}"}});
    check(contains(authored.yaml, "    max_carriers: 99\n"), "an authored work limit is kept");

    // Without targets the mesh mechanisms run in scatter; sbr binds the timeline and platform;
    // a body named only by a mesh is built; a scene of meshes.
    const std::string no_targets = "scene:\n  targets: [{id: 1, position_m: [30, 0, 0]}]\n";
    const std::string alone_text = replace(
        mesh_minimal("kinematics:\n  drift: {type: linear, position_m: [5, 40, 0], velocity_m_s: "
                     "[1, 0, 0]}\nmeshes:\n" +
                     kPlate +
                     "  corner:\n    mesh: {procedural: {shape: trihedral, edge_m: 1, "
                     "subdivisions: 1}}\n    kinematics: drift\n    body: {rotation_center_m: "
                     "[0.5, 0, 0]}\n    scattering: {method: sbr, max_tile_m: 0.5, "
                     "max_paths_per_row: 64}\n"),
        no_targets,
        "");
    const Expansion alone = expand(alone_text);
    const ParamTree alone_tree = expanded_tree(alone);
    const ParamTree& alone_models = *alone_tree.find("models");
    check(is_ok(alone.status) &&
              stage_list(alone_tree, "scatter") == "[mesh_plate_po, mesh_corner_sbr]" &&
              stage_list(alone_tree, "mesh_scatter") == "(none)" &&
              alone_models.find("points") == nullptr,
          std::string("without targets the meshes run in scatter (") + alone.error.path + ": " +
              alone.error.message + ")");
    const ParamTree* sbr = alone_models.find("mesh_corner_sbr");
    check(sbr && text_of(sbr->find("models")->find("timeline")) == "timeline" &&
              text_of(sbr->find("models")->find("platform")) == "platform" &&
              alone_models.find("kinematics_drift") &&
              alone_models.find("mesh_corner")->find("params")->find("body") &&
              text_of(&alone_models.find("mesh_corner")
                           ->find("models")
                           ->find("kinematics")
                           ->items()[0]) == "kinematics_drift",
          "sbr binds the timeline and the platform; a body a mesh names is built");
    check(
        alone_models.find("kinematics_drift")->find("params")->find("entity_id")->integer() == 2 &&
            alone_models.find("mesh_plate_motion")->find("params")->find("entity_id")->integer() ==
                3,
        "entity IDs: the kinematics models, then the meshes' own motions");

    // A scene of meshes.
    const Expansion scene = expand(
        replace(mesh_minimal("meshes:\n" +
                             replace(kPlate, "{method: po, max_tile_m: 0.5}", "{method: scene}") +
                             "mesh_scene: {max_tile_m: 0.5, max_paths_per_row: 64}\n"),
                no_targets,
                ""));
    const ParamTree scene_tree = expanded_tree(scene);
    const ParamTree* scene_model =
        is_ok(scene.status) ? scene_tree.find("models")->find("mesh_scene") : nullptr;
    check(scene_model && text_of(scene_model->find("type")) == "curf.complex_scene.scene_sbr" &&
              scene_model->find("models")->find("meshes")->size() == 1 &&
              scene_model->find("models")->find("surface") == nullptr &&
              stage_list(scene_tree, "scatter") == "[mesh_scene]",
          std::string("mesh_scene binds the scene meshes (") + scene.error.path + ": " +
              scene.error.message + ")");

    const std::string scene_text =
        replace(mesh_minimal("meshes:\n" +
                             replace(kPlate, "{method: po, max_tile_m: 0.5}", "{method: scene}") +
                             "mesh_scene: {max_tile_m: 0.5, max_paths_per_row: 64}\n"),
                no_targets,
                "");
    const ParamTree vv_scene = expanded_models(expand(scene_text, {{"radar.antenna", vertical}}));
    check(vv_scene.find("mesh_scene") &&
              text_of(vv_scene.find("mesh_scene")->find("params")->find("polarization")) == "vv",
          "V/V antennas give mesh_scene vv");
    check_error("an authored mesh_scene polarization",
                replace(scene_text,
                        "mesh_scene: {max_tile_m: 0.5",
                        "mesh_scene: {polarization: hh, max_tile_m: 0.5"),
                {},
                "$.mesh_scene.polarization",
                "is derived from the radar antennas");
    check_error("a slant antenna with mesh_scene",
                scene_text,
                {{"radar.antenna",
                  "{type: polarized, family: isotropic, polarization: {kind: slant, angle_rad: "
                  "0.5}}"}},
                "$.mesh_scene",
                "needs H/H, V/V or scalar antennas");

    // Materials: material_frequency_hz derived from the carrier, or as authored.
    const std::string materials =
        "  yard:\n    mesh: {obj: yard.obj, materials: materials.json}\n    scattering: {method: "
        "po, max_tile_m: 3}\n";
    const ParamTree derived = expanded_models(expand(mesh_minimal("meshes:\n" + materials)));
    check(number_of(derived.find("mesh_yard")
                        ->find("params")
                        ->find("mesh")
                        ->find("material_frequency_hz")) == 1.0e10,
          "material_frequency_hz is the carrier with materials");
    const ParamTree kept = expanded_models(expand(mesh_minimal(
        "meshes:\n" + replace(materials,
                              "materials: materials.json}",
                              "materials: materials.json, material_frequency_hz: 9.5e9}"))));
    check(
        number_of(
            kept.find("mesh_yard")->find("params")->find("mesh")->find("material_frequency_hz")) ==
            9.5e9,
        "an authored material_frequency_hz is kept");
    check(expanded_models(expand(mesh_minimal("meshes:\n" + kPlate)))
                  .find("mesh_plate")
                  ->find("params")
                  ->find("mesh")
                  ->find("material_frequency_hz") == nullptr,
          "no material_frequency_hz without materials");

    // Blocks: sar defaults to the smaller of the pulses and 512 with meshes; more is refused.
    const Expansion long_sar =
        expand(mesh_minimal("meshes:\n" + kPlate), {{"radar.pulses", "600"}});
    check(is_ok(long_sar.status) && contains(long_sar.yaml, "block_index: 1") &&
              contains(long_sar.yaml, "window_begin: 512\n      window_count: 88"),
          "sar with meshes: blocks of 512 pulses by default");
    check(contains(expand(mesh_minimal("")).yaml, "window_count: 4"),
          "sar without meshes keeps one block");

    // Terrain objects, mesh shadows and a scene on the terrain.
    const std::string terrain =
        "terrain:\n  surface: {seed: 1, origin_m: [-32, -32], extent_m: [64, 64], spacing_m: 0.5}\n"
        "  clutter: {seed: 3, region: {origin_m: [-16, -16], extent_m: [32, 32]}}\n"
        "  objects:\n    shed: {position_m: [0, 8], footprint_m: [6, 4], height_m: 3}\n"
        "    pile: {position_m: [-8, 8], footprint_m: [2, 2], height_m: 1, shadow: false}\n";
    const std::string placed =
        "meshes:\n  roof:\n    mesh: {procedural: {shape: box, size_x_m: 6, size_y_m: 4, "
        "size_z_m: 3}}\n    placement: shed\n    terrain_shadow: true\n    scattering: {method: "
        "scene}\n  heap:\n    mesh: {procedural: {shape: box, size_x_m: 2, size_y_m: 2, size_z_m: "
        "1}}\n    placement: pile\n    scattering: {method: scene}\nmesh_scene: {surface: terrain, "
        "max_tile_m: 0.5}\n";
    const std::string antenna =
        "  antenna: {type: polarized, family: isotropic, polarization: {kind: V}}\n";
    const std::string terrain_text =
        replace(replace(mesh_minimal(terrain + placed), no_targets, ""),
                "  waveform: {family: barker13, chip_duration: 1.0e-8}\n",
                "  waveform: {family: barker13, chip_duration: 1.0e-8}\n" + antenna);
    const Expansion objects = expand(terrain_text);
    const ParamTree objects_tree = expanded_tree(objects);
    const ParamTree* clutter =
        is_ok(objects.status) ? objects_tree.find("models")->find("terrain_clutter") : nullptr;
    const ParamTree* shed =
        is_ok(objects.status) ? objects_tree.find("models")->find("terrain_object_shed") : nullptr;
    check(
        clutter && shed && text_of(shed->find("type")) == "curf.terrain.placement" &&
            text_of(shed->find("models")->find("terrain")) == "terrain" &&
            shed->find("params")->find("entity_id")->integer() == 2 &&
            clutter->find("models")->find("objects")->size() == 1 &&
            text_of(&clutter->find("models")->find("objects")->items()[0]) ==
                "terrain_object_shed" &&
            clutter->find("models")->find("meshes")->size() == 1 &&
            text_of(&clutter->find("models")->find("meshes")->items()[0]) == "mesh_roof" &&
            text_of(&objects_tree.find("models")
                         ->find("mesh_heap")
                         ->find("models")
                         ->find("kinematics")
                         ->items()[0]) == "terrain_object_pile" &&
            text_of(
                objects_tree.find("models")->find("mesh_scene")->find("models")->find("surface")) ==
                "terrain" &&
            stage_list(objects_tree, "scatter") == "[terrain_clutter]" &&
            stage_list(objects_tree, "mesh_scatter") == "[mesh_scene]",
        std::string("terrain objects, mesh shadows and a scene on the terrain (") +
            objects.error.path + ": " + objects.error.message + ")");

    // Sea hulls: a mesh that does not scatter.
    const std::string hull =
        "  hulls: [boat]\nmeshes:\n  boat:\n    mesh: {procedural: {shape: box, size_x_m: 8, "
        "size_y_m: 3, size_z_m: 2}}\n    position_m: [90, 0, 0]\n";
    const Expansion hulled = expand(sea_minimal("", kSeaClutter) + hull);
    const ParamTree hulled_models = expanded_models(hulled);
    check(is_ok(hulled.status) && hulled_models.find("ocean")->find("models")->find("hulls") &&
              text_of(&hulled_models.find("ocean")->find("models")->find("hulls")->items()[0]) ==
                  "mesh_boat" &&
              hulled_models.find("mesh_boat_po") == nullptr &&
              sea_mechanisms(hulled) == "[points]" &&
              sea_mechanisms(hulled, "sea_scatter") == "[ocean]" &&
              !contains(hulled.yaml, "mesh_scatter"),
          std::string("sea.hulls binds the clutter's hulls (") + hulled.error.path + ": " +
              hulled.error.message + ")");

    // Refusals.
    const std::string plate_text = mesh_minimal("meshes:\n" + kPlate);
    check_error("meshes empty",
                mesh_minimal("meshes: {}\n"),
                {},
                "$.meshes",
                "expected a mapping of mesh names to meshes");
    check_error("a mesh without mesh",
                mesh_minimal("meshes:\n  a: {position_m: [0, 30, 0]}\n"),
                {},
                "$.meshes.a.mesh",
                "required key is missing");
    check_error("kinematics and placement",
                mesh_minimal("meshes:\n  a: {mesh: {}, kinematics: x, placement: y}\n"),
                {},
                "$.meshes.a.placement",
                "not by both");
    check_error("kinematics and linear keys",
                mesh_minimal("kinematics:\n  x: {type: linear}\nmeshes:\n  a: {mesh: {}, "
                             "kinematics: x, position_m: [0, 0, 0]}\n"),
                {},
                "$.meshes.a.position_m",
                "exclusive with it");
    check_error("an unknown body",
                mesh_minimal("meshes:\n  a: {mesh: {}, kinematics: x}\n"),
                {},
                "$.meshes.a.kinematics",
                "names no kinematics model");
    check_error("a placement without terrain",
                mesh_minimal("meshes:\n  a: {mesh: {}, placement: x}\n"),
                {},
                "$.meshes.a.placement",
                "applies only with terrain.objects");
    check_error(
        "a terrain shadow without placement",
        mesh_minimal("meshes:\n  a: {mesh: {}, terrain_shadow: true, scattering: {method: po}}\n"),
        {},
        "$.meshes.a.terrain_shadow",
        "applies only to a mesh placed on a terrain object");
    check_error("a method that is not one",
                mesh_minimal("meshes:\n  a: {mesh: {}, scattering: {method: fdtd}}\n"),
                {},
                "$.meshes.a.scattering.method",
                "expected po, sbr, table or scene");
    check_error("method table without a table",
                mesh_minimal("meshes:\n  a: {mesh: {}, scattering: {method: table}}\n"),
                {},
                "$.meshes.a.scattering.method",
                "method table needs mesh.table");
    check_error(
        "a table with method po",
        mesh_minimal("meshes:\n  a: {mesh: {table: a.curfsct}, scattering: {method: po}}\n"),
        {},
        "$.meshes.a.scattering.method",
        "is scattered by method table");
    check_error("a scattering without method",
                mesh_minimal("meshes:\n  a: {mesh: {}, scattering: {max_tile_m: 1}}\n"),
                {},
                "$.meshes.a.scattering.method",
                "required key is missing");
    check_error(
        "scene controls on a mesh",
        mesh_minimal("meshes:\n  a: {mesh: {}, scattering: {method: scene, max_tile_m: 1}}\n"
                     "mesh_scene: {max_tile_m: 1}\n"),
        {},
        "$.meshes.a.scattering.max_tile_m",
        "takes its controls from mesh_scene");
    check_error("method scene without mesh_scene",
                mesh_minimal("meshes:\n  a: {mesh: {}, scattering: {method: scene}}\n"),
                {},
                "$.meshes.a.scattering.method",
                "method scene needs the mesh_scene section");
    check_error("mesh_scene without a scene mesh",
                plate_text + "mesh_scene: {max_tile_m: 1}\n",
                {},
                "$.mesh_scene",
                "needs at least one mesh with scattering method scene");
    check_error("a mesh that does not scatter",
                mesh_minimal("meshes:\n  a: {mesh: {}}\n"),
                {},
                "$.meshes.a",
                "must be a sea hull (sea.hulls) or shade the terrain clutter");
    check_error("a scene surface without its section",
                mesh_minimal("meshes:\n  a: {mesh: {}, scattering: {method: scene}}\n"
                             "mesh_scene: {surface: sea}\n"),
                {},
                "$.mesh_scene.surface",
                "surface sea needs the sea section");
    check_error("a scene surface that is not one",
                mesh_minimal("meshes:\n  a: {mesh: {}, scattering: {method: scene}}\n"
                             "mesh_scene: {surface: lava}\n"),
                {},
                "$.mesh_scene.surface",
                "expected none, terrain or sea");
    check_error("a hull that names no mesh",
                sea_minimal("", kSeaClutter) + "  hulls: [ghost]\n",
                {},
                "$.sea.hulls[0]",
                "names no mesh in meshes");
    check_error("a hull twice",
                sea_minimal("", kSeaClutter) + "  hulls: [boat, boat]\n" +
                    hull.substr(hull.find("meshes:")),
                {},
                "$.sea.hulls[1]",
                "names a hull twice");
    check_error("an object that neither shadows nor places a mesh",
                replace(replace(mesh_minimal(terrain), no_targets, ""),
                        "  waveform: {family: barker13, chip_duration: 1.0e-8}\n",
                        "  waveform: {family: barker13, chip_duration: 1.0e-8}\n" + antenna),
                {},
                "$.terrain.objects.pile",
                "must place a mesh");
    check_error("a mesh shadow on an object that does not shadow",
                replace(terrain_text,
                        "    placement: pile\n",
                        "    placement: pile\n    terrain_shadow: true\n"),
                {},
                "$.meshes.heap.terrain_shadow",
                "needs its object to shadow the clutter");
    check_error("an object's entity ID",
                replace(terrain_text, "shed: {", "shed: {entity_id: 4, "),
                {},
                "$.terrain.objects.shed.entity_id",
                "the scenario assigns terrain object entity IDs");
    check_error("history pulses with meshes",
                replace(plate_text, "mode: sar", "mode: pd"),
                {{"radar.history_pulses", "1"}},
                "$.radar.history_pulses",
                "po, sbr and scene refuse look-back transmissions");
    check_error("a block above 512 with meshes",
                plate_text,
                {{"radar.pulses", "600"}, {"execution", "{pulses_per_block: 513}"}},
                "$.execution.pulses_per_block",
                "the 512-pulse block limit of the complex-scene");
    check_error("bistatic meshes",
                replace(plate_text, "mode: sar", "mode: pd"),
                {{"platforms", "{tx: {}, rx: {position_m: [0, 100, 0]}}"},
                 {"radar.transmitter", "{platform: tx}"},
                 {"radar.receivers", "[{platform: rx}]"}},
                "$.meshes",
                "bistatic does not support meshes yet");

    // No repository scenario has meshes.
    for (const char* path :
         {"examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml",
          "examples/simulation/scenarios/sar/spotlight/config/sar-fd-scenario.yaml",
          "tests/simulator/terrain_rural_64m.yaml",
          "tests/simulator/sea_x_ss3_32m.yaml"}) {
      const Expansion example = expand(read_file(root + "/" + path));
      check(is_ok(example.status) && !contains(example.yaml, "curf.complex_scene") &&
                !contains(example.yaml, "mesh_scatter") &&
                !contains(example.yaml, "curf.terrain.placement"),
            std::string(path) + ": no mesh in the expansion");
    }
  }

  // ------------------------------------------------------------------------------------------
  // The complex-scene examples' own pipelines against the scenario of the same case.

  ParamTree renamed_models(const ParamTree& models,
                           const std::vector<std::pair<std::string, std::string>>& names);

  // `value` with every string that is a name of `names` (or starts with "name.") renamed.
  ParamTree renamed(const ParamTree& value,
                    const std::vector<std::pair<std::string, std::string>>& names) {
    if (value.kind() == ParamKind::string) {
      const std::string text(value.string());
      for (const auto& [from, to] : names) {
        if (text == from) return ParamTree(to);
        if (text.starts_with(from + ".")) return ParamTree(to + text.substr(from.size()));
      }
      return value;
    }
    if (value.kind() == ParamKind::list) {
      ParamTree list = ParamTree::list();
      for (const ParamTree& item : value.items()) list.push(renamed(item, names));
      return list;
    }
    return value;
  }

  // A pipeline's models or stages with their names and their slot bindings renamed.
  ParamTree renamed_models(const ParamTree& models,
                           const std::vector<std::pair<std::string, std::string>>& names) {
    ParamTree result = ParamTree::object();
    for (const auto& [name, model] : models.entries()) {
      ParamTree copy = model;
      if (const ParamTree* slots = model.find("models")) {
        ParamTree bound = ParamTree::object();
        for (const auto& [slot, value] : slots->entries()) bound.set(slot, renamed(value, names));
        copy.set("models", bound);
      }
      std::string key = name;
      for (const auto& [from, to] : names)
        if (name == from) key = to;
      result.set(key, copy);
    }
    return result;
  }

  // The scenario of one complex-scene example case.
  std::string example_scenario(bool fd, bool boat, bool sbr, bool diffuse) {
    std::string ids;
    const std::int64_t pulses = boat ? 8 : 216;
    for (std::int64_t k = 0; k < pulses; ++k)
      ids += (ids.empty() ? "" : ", ") + std::to_string(7000000001 + 11 * k);
    std::string text = "curf: {scenario: 1}\nmode: sar\ndomain: " + std::string(fd ? "fd" : "td") +
                       "\nepoch_gps_ns: 1300000000000000000\n";
    if (boat)
      text +=
          "scene:\n  rcs_seed: 1\n  target_capacity: 3\n  targets:\n"
          "    - {id: 11, position_m: [-18.0, 950.0, 0.0], rcs_sqm: 20000.0, coefficient: [1, 0]}\n"
          "    - {id: 12, position_m: [12.0, 1057.0, 0.0], rcs_sqm: 28000.0, coefficient: [1, 0]}\n"
          "    - {id: 13, position_m: [-6.0, 1088.0, 0.0], rcs_sqm: 33600.0, coefficient: [1, 0]}\n"
          "platform: {entity_id: 7, velocity_m_s: [1000.0, 0.0, 0.0]}\n";
    else
      text +=
          "platform: {entity_id: 7, position_m: [-60.42691731562499, 0.0, 1720.7293090531382], "
          "velocity_m_s: [562.1108587499999, 0.0, 0.0]}\n";
    text +=
        "radar:\n  id: 7\n  collection_id: 282195190\n  first_window: 1000000\n"
        "  carrier_hz: 1.0e10\n  pulses: " +
        std::to_string(pulses) + "\n  prf_hz: " + std::string(boat ? "3000.0" : "1000.0") + "\n";
    if (!fd)
      text +=
          "  samples: 256\n  sample_rate_hz: 1.0e8\n  sample_delay_s: 6.0e-6\n"
          "  waveform: {family: lfm, duration: 8.0e-7, bandwidth: 2.0e7, phase_policy: reset}\n";
    else if (boat)
      text +=
          "  samples: 33\n  frequency_step_hz: 8.0e5\n"
          "  waveform: {family: lfm, duration: 2.0e-6, bandwidth: 2.0e8, phase_policy: reset}\n";
    else
      text +=
          "  samples: 383\n  frequency_step_hz: 1.25e6\n"
          "  waveform: {family: lfm, duration: 2.0e-6, bandwidth: 6.0e8, phase_policy: reset}\n";
    text += "  transmission_ids: [" + ids +
            "]\n  antenna: {type: isotropic, power_gain: 1}\n"
            "  receiver: {system_loss: 1}\n";
    if (boat) {
      text +=
          "meshes:\n  boat:\n    mesh: {obj: "
          "examples/simulation/assets/boat/boat.obj, id: 1}\n"
          "    position_m: [0.0, 1000.0, 0.0]\n    attitude: [0.7071067811865476, 0.0, 0.0, "
          "-0.7071067811865476]\n    scattering: {method: " +
          std::string(sbr ? "sbr" : "po") + ", max_tile_m: 1.17, shadowing: true" +
          (sbr ? ", max_bounces: 2, max_paths_per_row: 1048576, discovery: {grid: {launch_nodes: "
                 "65536, refinement_levels: 2}}"
               : "") +
          "}\n";
      text +=
          "processing:\n  image: {center_m: [0.0, 1000.0, 0.0], nx: 43, ny: 160, dx_m: 1.0, "
          "dy_m: 1.0, method: exact, frequency_window: {family: rectangular}, pulse_window: "
          "{family: rectangular}, normalization_id: phy00_physical_image" +
          std::string(fd ? "" : ", frequency_count: 65, first_bin: -32") + "}\n";
    } else {
      text +=
          "meshes:\n  yard:\n    mesh: {obj: examples/simulation/scenarios/sar/complex-scene/"
          "assets/diffuse-yard/diffuse-yard.obj, id: 1, materials: "
          "examples/simulation/scenarios/sar/complex-scene/assets/diffuse-yard/materials.json, "
          "material_map: examples/simulation/scenarios/sar/complex-scene/assets/diffuse-yard/"
          "material_map.json}\n    position_m: [0.0, 2457.4561328669756, 0.0]\n    scattering: "
          "{method: sbr, max_tile_m: 3.01, shadowing: true, max_bounces: 2, "
          "max_paths_per_row: 65536, diffuse: {enabled: " +
          std::string(diffuse ? "true" : "false") + ", density_per_m2: 16.0, seed: 1}}\n";
      text +=
          "processing:\n  image: {center_m: [0.0, 2457.4561328669756, 0.0], nx: 241, ny: 241, "
          "dx_m: 0.25, dy_m: 0.25, method: exact, delay_support_s: [-3.0e-7, 3.0e-7], "
          "frequency_window: {family: hamming}, pulse_window: {family: hamming}, "
          "normalization_id: phy00_physical_image}\n";
    }
    text += "output: {dir: /REPLACE_WITH_FRESH_OUTPUT_PATH}\nexecution:\n  pulses_per_block: " +
            std::string(boat ? "2" : "8") +
            "\n  rng: ['0xc5d8c32abc74eca3', '0xfbf577f43cf3541c']\n  provenance_hash: "
            "9007199254740993\n";
    // The examples' budgets.
    const char* budgets =
        boat
            ? (sbr ? "2415919104, 469762048, 4294967296" : "536870912, 67108864, 67108864")
            : (diffuse ? "1879048192, 268435456, 4294967296" : "1610612736, 134217728, 4294967296");
    const std::string list(budgets);
    const std::size_t a = list.find(", "), b = list.rfind(", ");
    text += "  device_budget_bytes: " + list.substr(0, a) +
            "\n  pinned_budget_bytes: " + list.substr(a + 2, b - a - 2) +
            "\n  host_budget_bytes: " + list.substr(b + 2) + "\n";
    return text;
  }

  // Each example's pipeline (config/*.yaml of complex-scene, generated by the Python helpers
  // of tests/physics_pipeline/complex_scene) against the expansion of the scenario of the same
  // case, under the example's run identity, with the example's names mapped to the scenario's
  // (timing -> timeline, tx_pattern and rx_pattern -> tx_antenna and rx_antenna, noise ->
  // receiver_noise, complex_mesh -> mesh_<name>, complex_mesh_motion -> mesh_<name>_motion,
  // complex_mechanism -> mesh_<name>_<method>, the boat's stage complex -> mesh_scatter, write ->
  // raw). Equal but for what the format cannot express, each removed here and printed:
  // 1. the timeline's srp_scene_m, sar_toa1_s and sar_toa2_s are one row for every pulse in the
  //    scenario and one per pulse (all equal) in the example;
  // 2. the example's timeline states tx_loss 1 and its receive effect has no system_loss (both
  //    the defaults); the scenario's effect has the system_loss 1 it is authored with;
  // 3. the mesh motion's entity_id: the example leaves the model's default, the scenario assigns
  //    one;
  // 4. the boat's image grid is not centered on the scene reference point, which a scenario's
  //    image is (process grid_origin_m and the matched reference's processing_srp_scene_m);
  //    imaging only;
  // 5. the timeline's sar_afdop (the boat in the frequency domain): the example's are correctly
  //    rounded decimal values, the scenario's its own extended-precision arithmetic; they agree
  //    within 1e-14 relative and enter no IQ (the pipeline only certifies them);
  // 6. the block writer's file settings, the matched reference's setup_work_limits, the work
  //    limits, cuda_graphs (written false by the scenario, the pipeline default), empty params
  //    maps, and `plugins`.
  void check_mesh_examples(const std::string& root) {
    const std::vector<std::pair<std::string, std::string>> common{{"timing", "timeline"},
                                                                  {"tx_pattern", "tx_antenna"},
                                                                  {"rx_pattern", "rx_antenna"},
                                                                  {"noise", "receiver_noise"},
                                                                  {"write", "raw"},
                                                                  {"complex", "mesh_scatter"}};
    struct Case {
      const char* file;
      bool fd, boat, sbr, diffuse;
    };
    const Case cases[] = {{"diffuse-yard-fd-sbr.yaml", true, false, true, true},
                          {"diffuse-yard-fd-sbr-off.yaml", true, false, true, false},
                          {"boat-and-reflectors-td-po.yaml", false, true, false, false},
                          {"boat-and-reflectors-td-sbr.yaml", false, true, true, false},
                          {"boat-and-reflectors-fd-po.yaml", true, true, false, false},
                          {"boat-and-reflectors-fd-sbr.yaml", true, true, true, false}};
    for (const Case& c : cases) {
      const std::string label = std::string("complex-scene/config/") + c.file;
      const std::string name = c.boat ? "boat" : "yard";
      const std::string method = c.sbr ? "sbr" : "po";
      std::vector<std::pair<std::string, std::string>> names = common;
      names.emplace_back("complex_mesh_motion", "mesh_" + name + "_motion");
      names.emplace_back("complex_mesh", "mesh_" + name);
      names.emplace_back("complex_mechanism", "mesh_" + name + "_" + method);
      scenario::ScenarioText* output = nullptr;
      config::Error error{};
      const std::string source = example_scenario(c.fd, c.boat, c.sbr, c.diffuse);
      const Status status =
          scenario::expand(param_string(source), nullptr, 0, {997016010, 991, 17}, output, error);
      check(is_ok(status),
            label + ": its scenario expands (" + error.path + ": " + error.message + ")");
      if (!is_ok(status)) continue;
      const ParamString yaml = scenario::text(*output);
      ParamTree ours = parse_tree(std::string(yaml.data, yaml.size), label);
      scenario::destroy_text(output);
      ParamTree theirs = parse_tree(
          read_file(root + "/examples/simulation/scenarios/sar/complex-scene/config/" + c.file),
          label);
      theirs = without_keys(theirs, {"plugins"});
      theirs.set("models", renamed_models(*theirs.find("models"), names));
      theirs.set("stages", renamed_models(*theirs.find("stages"), names));
      theirs.set("flows", renamed(*theirs.find("flows"), names));
      ParamTree flows = ParamTree::list();
      for (const ParamTree& flow : theirs.find("flows")->items()) flows.push(renamed(flow, names));
      theirs.set("flows", flows);
      check(flow_list(ours) == flow_list(theirs), label + ": the flows differ");
      // 5. The SRP Doppler values.
      {
        const ParamTree* a =
            ours.find("models")->find("timeline")->find("params")->find("sar_afdop");
        const ParamTree* b =
            theirs.find("models")->find("timeline")->find("params")->find("sar_afdop");
        check((a == nullptr) == (b == nullptr), label + ": only one side has sar_afdop");
        double largest = 0;
        if (a && b && a->size() == b->size())
          for (std::size_t i = 0; i < a->size(); ++i) {
            const double x = number_of(&a->items()[i]), y = number_of(&b->items()[i]);
            largest = std::max(largest, std::abs(x - y) / std::max(std::abs(y), 1e-300));
          }
        check(!a || (a->size() == b->size() && largest <= 1e-14),
              label + ": sar_afdop differs by more than 1e-14 relative");
        if (a) std::printf("%s: sar_afdop within %.3g relative\n", label.c_str(), largest);
      }
      for (ParamTree* tree : {&ours, &theirs}) {
        tree->set("flows", ParamTree::list());
        tree->set("execution",
                  without_keys(*tree->find("execution"), {"work_limits", "cuda_graphs"}));
        ParamTree models = *tree->find("models");
        ParamTree reference = *models.find("reference");
        reference.set("params",
                      without_keys(*reference.find("params"),
                                   {"setup_work_limits", "processing_srp_scene_m"}));
        models.set("reference", reference);
        ParamTree timeline = *models.find("timeline");
        ParamTree timing = without_keys(*timeline.find("params"), {"tx_loss", "sar_afdop"});
        // 1. One row stands for every pulse.
        for (const char* key : {"srp_scene_m", "sar_toa1_s", "sar_toa2_s"})
          if (const ParamTree* rows = timing.find(key)) {
            bool same = true;
            for (const ParamTree& row : rows->items())
              same = same && tree_difference(row, rows->items().front(), "").empty();
            check(same, label + ": the timeline's " + key + " differs between pulses");
            timing.set(key, ParamTree::list({rows->items().front()}));
          }
        timeline.set("params", timing);
        models.set("timeline", timeline);
        ParamTree motion = *models.find("mesh_" + name + "_motion");
        motion.set("params", without_keys(*motion.find("params"), {"entity_id"}));
        models.set("mesh_" + name + "_motion", motion);
        ParamTree noise = *models.find("receiver_noise");
        noise.set("params", without_keys(*noise.find("params"), {"system_loss"}));
        models.set("receiver_noise", noise);
        ParamTree trimmed = ParamTree::object();
        for (const auto& [model_name, model] : models.entries()) {
          const ParamTree* params = model.find("params");
          trimmed.set(model_name,
                      params && params->size() == 0 ? without_keys(model, {"params"}) : model);
        }
        models = trimmed;
        tree->set("models", models);
        ParamTree stages = ParamTree::object();
        for (const auto& [stage_name, stage] : tree->find("stages")->entries()) {
          ParamTree copy = stage;
          const ParamTree* params = stage.find("params");
          if (params && params->size() == 0) copy = without_keys(copy, {"params"});
          if (stage_name == "raw")
            copy.set("params",
                     without_keys(
                         *copy.find("params"),
                         {"file_limit_bytes", "metadata_limit_bytes", "chunk_bytes", "overwrite"}));
          if (stage_name == "process" && c.boat)
            copy.set("params", without_keys(*copy.find("params"), {"grid_origin_m"}));
          stages.set(stage_name, copy);
        }
        tree->set("stages", stages);
      }
      const std::string difference = tree_difference(ours, theirs, "$");
      check(difference.empty(),
            label + ": the expansion differs from the example at " + difference);
      if (difference.empty())
        std::printf("%s: equal to the scenario's expansion but for the listed differences\n",
                    label.c_str());
    }
  }
}  // namespace

namespace {
  // ------------------------------------------------------------------------------------------
  // The wake scenario of a wake SAR example case against the example's own pipeline
  // (wake_example_case.py's directory).

  // `tree` with every string equal to `from` replaced by `to` (model names and their bindings).
  ParamTree renamed(const ParamTree& tree, const std::string& from, const std::string& to) {
    if (tree.kind() == ParamKind::string)
      return std::string(tree.string()) == from ? ParamTree(to) : tree;
    if (tree.kind() == ParamKind::list) {
      ParamTree list = ParamTree::list();
      for (const ParamTree& item : tree.items()) list.push(renamed(item, from, to));
      return list;
    }
    if (tree.kind() == ParamKind::object) {
      ParamTree object = ParamTree::object();
      for (const auto& [key, value] : tree.entries())
        object.set(key == from ? to : key, renamed(value, from, to));
      return object;
    }
    return tree;
  }

  // `directory` holds pipeline.yaml (the example's) and wake-scenario.yaml. The expansion of the
  // wake scenario under the example's run identity must equal the example's pipeline except for
  // what the format cannot express, each removed here and printed:
  // 1.-2. as check_sea_example: the work limits and the matched reference's setup_work_limits
  //    (the stages and flows are equal: sea_scatter, no stage scatter);
  // 4. the model names the scenario derives from its section names: kinematics_<track> and
  //    mesh_<hull> for the example's <track> and <hull>;
  // 5. each track's entity_id, which the scenario assigns (it refuses an authored one): the
  //    example numbers its ships' tracks from 1101.
  void check_wake_example(const std::string& root, const std::string& directory) {
    const std::string label = directory + "/wake-scenario.yaml";
    const std::string source = read_file(label);
    check(!source.empty(), label + ": readable");
    // curf-run expands a scenario with the run identity 1, 1, 1.
    const scenario::RunIdentity identity{};
    scenario::ScenarioText* output = nullptr;
    config::Error error{};
    const Status status =
        scenario::expand(param_string(source), nullptr, 0, identity, output, error);
    check(is_ok(status), label + ": expands (" + error.path + ": " + error.message + ")");
    if (!is_ok(status)) return;
    const ParamString yaml = scenario::text(*output);
    ParamTree ours = parse_tree(std::string(yaml.data, yaml.size), label);
    scenario::destroy_text(output);
    ParamTree theirs = parse_tree(read_file(directory + "/pipeline.yaml"), "pipeline.yaml");

    const ParamTree* stages = theirs.find("stages");
    check(stages && stages->find("sea_scatter") && !stages->find("scatter"),
          "the example has the stage sea_scatter and no stage scatter");
    check(flow_list(ours) == flow_list(theirs), label + ": the flows differ");
    ours.set("flows", ParamTree::list());
    theirs.set("flows", ParamTree::list());
    ParamTree example_models = *theirs.find("models");
    // 4. and 5.
    const ParamTree* wake = example_models.find("wake");
    check(wake && wake->find("models") && wake->find("models")->find("vessels"),
          "the example's wake binds vessels");
    if (!wake || !wake->find("models") || !wake->find("models")->find("vessels")) return;
    const auto drop_entity = [](ParamTree& models, const std::string& name) {
      const ParamTree* found = models.find(name);
      check(found != nullptr, "no model " + name);
      if (found == nullptr) return;
      ParamTree entry = *found;
      entry.set("params", without_keys(*entry.find("params"), {"entity_id"}));
      models.set(name, entry);
    };
    ParamTree our_models = *ours.find("models");
    std::size_t vessels = 0;
    for (const ParamTree& item : wake->find("models")->find("vessels")->items()) {
      const std::string hull(item.string());
      const std::string track(
          example_models.find(hull)->find("models")->find("kinematics")->items()[0].string());
      drop_entity(our_models, "kinematics_" + track);
      drop_entity(example_models, track);
      example_models =
          renamed(renamed(example_models, track, "kinematics_" + track), hull, "mesh_" + hull);
      ++vessels;
    }
    ours.set("models", our_models);
    theirs.set("models", example_models);
    // 1. and 2.
    for (ParamTree* tree : {&ours, &theirs}) {
      tree->set("execution", without_keys(*tree->find("execution"), {"work_limits"}));
      ParamTree models = *tree->find("models");
      ParamTree reference = *models.find("reference");
      reference.set("params", without_keys(*reference.find("params"), {"setup_work_limits"}));
      models.set("reference", reference);
      tree->set("models", models);
    }
    const std::string difference = tree_difference(ours, theirs, "$");
    check(difference.empty(), label + ": the expansion differs from the example at " + difference);
    std::printf(
        "%s: equal to the example's pipeline (%zu vessel(s), its stages and flows) but for: the "
        "work limits, the matched reference's setup_work_limits, the derived model names "
        "kinematics_<track> and "
        "mesh_<hull>, and the tracks' entity IDs\n",
        label.c_str(),
        vessels);
  }
}  // namespace

namespace {
  // ------------------------------------------------------------------------------------------
  // Wakes: `wakes` over the sea, its vessels naming meshes.

  // Mesh names whose derived model names would collide are refused at the later mesh.
  void check_mesh_names() {
    const std::string plate =
        "{mesh: {procedural: {shape: plate, width_m: 2, height_m: 2, subdivisions: 1}}, "
        "position_m: [0, 30, 0], scattering: {method: po, max_tile_m: 0.5}}";
    const std::string scene_plate =
        "{mesh: {procedural: {shape: plate, width_m: 2, height_m: 2, subdivisions: 1}}, "
        "position_m: [0, 30, 0], scattering: {method: scene}}";
    check_error("a mesh named scene with mesh_scene",
                mesh_minimal("meshes:\n  scene: " + scene_plate +
                             "\nmesh_scene: {max_tile_m: 1, max_paths_per_row: 8}\n"),
                {},
                "$.meshes.scene",
                "its model mesh_scene is also the mesh_scene section's model");
    check_error("meshes a and a_motion",
                mesh_minimal("meshes:\n  a: " + plate + "\n  a_motion: " + plate + "\n"),
                {},
                "$.meshes.a_motion",
                "its model mesh_a_motion is also a model of mesh a");
    check_error("meshes a_po and a",
                mesh_minimal("meshes:\n  a_po: " + plate + "\n  a: " + plate + "\n"),
                {},
                "$.meshes.a",
                "its model mesh_a_po is also a model of mesh a_po");
    check(is_ok(expand(mesh_minimal("meshes:\n  a: " + plate + "\n  b_motion: " + plate + "\n"))
                    .status),
          "meshes whose model names differ expand");
  }

  // sea_minimal with two closed boxes `boat` (mesh id 1) and `tug` (no id) that do not scatter,
  // and `wakes` as `section` (YAML block lines below `wakes:`).
  std::string wake_minimal(const std::string& section) {
    return sea_minimal("{seed: 7}", kSeaClutter) +
           "meshes:\n"
           "  boat:\n    mesh: {id: 1, procedural: {shape: box, size_x_m: 6, size_y_m: 2, "
           "size_z_m: 2}}\n    position_m: [120, 0, 0]\n    velocity_m_s: [5, 0, 0]\n"
           "  tug:\n    mesh: {procedural: {shape: box, size_x_m: 4, size_y_m: 2, size_z_m: 2}}\n"
           "    position_m: [120, 20, 0]\n    scattering: {method: po, max_tile_m: 1}\n"
           "wakes:\n" +
           section;
  }

  std::string slot_text(const ParamTree* model, const char* slot) {
    if (model == nullptr || model->find("models") == nullptr) return "(none)";
    const ParamTree* value = model->find("models")->find(slot);
    if (value == nullptr) return "(none)";
    if (value->kind() == ParamKind::string) return std::string(value->string());
    std::string list;
    for (const ParamTree& item : value->items())
      list += (list.empty() ? "" : ", ") + std::string(item.string());
    return "[" + list + "]";
  }

  // The wake model, its params, slots and derived mesh ids, the clutter's sea, a traced sea, and
  // every refusal of the section at its path.
  void check_wakes(const std::string& root) {
    const std::string text = wake_minimal(
        "  components: {kelvin: false}\n  max_age_s: 120\n  evaluation: frozen\n"
        "  vessels:\n    - {mesh: boat, bubble_source_m: 4.5}\n    - {mesh: tug}\n");
    const Expansion two = expand(text);
    check(
        is_ok(two.status),
        std::string("a wake scenario expands (") + two.error.path + ": " + two.error.message + ")");
    const ParamTree models = expanded_models(two);
    const ParamTree* wake = models.find("wake");
    const ParamTree* params = wake ? wake->find("params") : nullptr;
    check(wake && text_of(wake->find("type")) == "curf.wake.vessels" && params &&
              params->find("components")->find("kelvin")->boolean() == false &&
              number_of(params->find("max_age_s")) == 120 &&
              text_of(params->find("evaluation")) == "frozen" && params->size() == 4,
          "the wake model takes the section's keys as authored, then its vessels");
    const ParamTree* vessels = params ? params->find("vessels") : nullptr;
    check(vessels && vessels->size() == 2 &&
              vessels->items()[0].entries().front().first == "mesh_id" &&
              vessels->items()[0].find("mesh_id")->integer() == 1 &&
              number_of(vessels->items()[0].find("bubble_source_m")) == 4.5 &&
              vessels->items()[0].size() == 2 &&
              vessels->items()[1].find("mesh_id")->integer() == 0 &&
              vessels->items()[1].size() == 1,
          "each vessel's entry: its mesh's id (0 when absent) first, then its overrides");
    check(slot_text(wake, "sea") == "sea" && slot_text(wake, "timeline") == "timeline" &&
              slot_text(wake, "vessels") == "[mesh_boat, mesh_tug]",
          "the wake binds the sea, the timeline and the vessels' meshes in order");
    check(slot_text(models.find("ocean"), "sea") == "wake", "the sea clutter's sea is the wake");
    check(sea_mechanisms(two) == "[points]" && sea_mechanisms(two, "sea_scatter") == "[ocean]" &&
              contains(two.yaml, "mesh_scatter") &&
              contains(two.yaml, "[\"mesh_scatter.carrier\", \"synthesize.carrier_2\"]") &&
              models.find("mesh_boat") && models.find("mesh_boat_motion") &&
              !models.find("mesh_boat_po"),
          "a vessel that does not scatter is a mesh model only; the other mesh scatters");

    // No vessels: the empty list, no vessels slot.
    const Expansion none = expand(sea_minimal("{seed: 7}", kSeaClutter) + "wakes: {vessels: []}\n");
    const ParamTree none_models = expanded_models(none);
    check(is_ok(none.status) &&
              none_models.find("wake")->find("params")->find("vessels")->size() == 0 &&
              slot_text(none_models.find("wake"), "vessels") == "(none)" &&
              slot_text(none_models.find("ocean"), "sea") == "wake",
          "a wake without vessels: an empty list and no vessels slot");

    // A traced sea is the sea with its wakes; without wakes it is the sea.
    const std::string scene =
        "  tower:\n    mesh: {procedural: {shape: box, size_x_m: 2, size_y_m: 2, size_z_m: 2}}\n"
        "    position_m: [90, 0, 5]\n    scattering: {method: scene}\n"
        "mesh_scene: {surface: sea, max_tile_m: 1, max_paths_per_row: 8}\n";
    const Expansion traced = expand(replace(text, "wakes:\n", scene + "wakes:\n"));
    check(is_ok(traced.status) &&
              slot_text(expanded_models(traced).find("mesh_scene"), "surface") == "wake",
          std::string("a mesh scene over the sea traces the wake (") + traced.error.path + ": " +
              traced.error.message + ")");
    const Expansion plain_traced =
        expand(sea_minimal("{seed: 7}", kSeaClutter) + "meshes:\n" + scene);
    check(is_ok(plain_traced.status) &&
              slot_text(expanded_models(plain_traced).find("mesh_scene"), "surface") == "sea",
          "without wakes a mesh scene traces the sea");

    // Refusals.
    check_error("wakes without a sea",
                kMinimal + "wakes: {vessels: []}\n",
                {},
                "$.wakes",
                "wakes need the sea section");
    check_error("wakes in fmcw",
                text,
                {{"mode", "fmcw"}},
                "$.sea",
                "sea applies to modes pd and sar");
    check_error("bistatic wakes",
                text,
                {{"platforms", "{tx: {}, rx: {position_m: [0, 100, 0]}}"},
                 {"radar.transmitter", "{platform: tx}"},
                 {"radar.receivers", "[{platform: rx}]"}},
                "$.sea",
                "bistatic does not support sea yet");
    check_error("wakes not a mapping",
                sea_minimal("{seed: 7}", kSeaClutter) + "wakes: 3\n",
                {},
                "$.wakes",
                "expected a mapping");
    check_error("wakes without vessels",
                sea_minimal("{seed: 7}", kSeaClutter) + "wakes: {max_age_s: 1}\n",
                {},
                "$.wakes.vessels",
                "required key is missing");
    check_error("vessels not a list",
                sea_minimal("{seed: 7}", kSeaClutter) + "wakes: {vessels: {mesh: boat}}\n",
                {},
                "$.wakes.vessels",
                "expected a list of vessels");
    check_error("a vessel that is not a mapping",
                wake_minimal("  vessels: [boat]\n"),
                {},
                "$.wakes.vessels[0]",
                "expected a mapping");
    check_error("a vessel without a mesh",
                wake_minimal("  vessels: [{initial_width_m: 2}]\n"),
                {},
                "$.wakes.vessels[0].mesh",
                "required key is missing");
    check_error("a vessel mesh that is not a name",
                wake_minimal("  vessels: [{mesh: 3}]\n"),
                {},
                "$.wakes.vessels[0].mesh",
                "expected the name of a mesh");
    check_error("a vessel that names no mesh",
                wake_minimal("  vessels: [{mesh: barge}]\n"),
                {},
                "$.wakes.vessels[0].mesh",
                "names no mesh in meshes");
    check_error("a vessel mesh twice",
                wake_minimal("  vessels: [{mesh: boat}, {mesh: boat}]\n"),
                {},
                "$.wakes.vessels[1].mesh",
                "names a vessel mesh twice");
    check_error("two vessel meshes of one id",
                replace(wake_minimal("  vessels: [{mesh: boat}, {mesh: tug}]\n"),
                        "mesh: {procedural: {shape: box, size_x_m: 4",
                        "mesh: {id: 1, procedural: {shape: box, size_x_m: 4"),
                {},
                "$.wakes.vessels[1].mesh",
                "names a mesh whose mesh.id another vessel's mesh has");
    check_error("an authored mesh_id",
                wake_minimal("  vessels: [{mesh: boat, mesh_id: 1}]\n"),
                {},
                "$.wakes.vessels[0].mesh_id",
                "the scenario derives it from the mesh's mesh.id");
    check_error("a vessel mesh id that is not an integer",
                replace(wake_minimal("  vessels: [{mesh: boat}]\n"),
                        "{id: 1, procedural",
                        "{id: one, procedural"),
                {},
                "$.meshes.boat.mesh.id",
                "a wake vessel's mesh id must be an integer");
    check_error("a mesh that is neither scatterer nor vessel",
                wake_minimal("  vessels: [{mesh: tug}]\n"),
                {},
                "$.meshes.boat",
                "or be a wake vessel (wakes.vessels)");

    // No example scenario's expansion has a wake.
    for (const char* path :
         {"examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml",
          "examples/simulation/scenarios/sar/spotlight/config/sar-fd-scenario.yaml",
          "tests/simulator/sea_x_ss3_32m.yaml",
          "tests/simulator/mesh_yard_16.yaml"}) {
      const Expansion example = expand(read_file(root + "/" + path));
      check(is_ok(example.status) && !contains(example.yaml, "curf.wake"),
            std::string(path) + ": no wake in the expansion");
    }
    // The wake references expand with their wake.
    for (const char* path :
         {"tests/simulator/wake_box_32m.yaml", "tests/simulator/wake_kelvin_32m.yaml"}) {
      const Expansion reference = expand(read_file(root + "/" + path));
      check(is_ok(reference.status) && contains(reference.yaml, "curf.wake.vessels"),
            std::string(path) + ": expands with its wake");
    }
  }
}  // namespace

namespace {
  // ------------------------------------------------------------------------------------------
  // Ship motion: kinematics `type: seakeeping` (tests/simulator/seakeeping_pd.yaml).

  // The models of `expansion` of a type.
  std::size_t models_of_type(const ParamTree& models, std::string_view type) {
    std::size_t count = 0;
    for (const auto& [name, model] : models.entries())
      if (text_of(model.find("type")) == type) ++count;
    return count;
  }

  // The seakeeping model's slots and params, the body naming of a shipborne radar (one model,
  // the platform's), a sea without clutter, the mesh's rotation center on a ship, a wake vessel
  // on a ship, and every refusal of the type at its path.
  void check_seakeeping(const std::string& root) {
    const std::string text = read_file(root + "/tests/simulator/seakeeping_pd.yaml");
    const Expansion ship = expand(text);
    check(is_ok(ship.status),
          std::string("the seakeeping scenario expands (") + ship.error.path + ": " +
              ship.error.message + ")");
    const ParamTree models = expanded_models(ship);
    const ParamTree* body = models.find("kinematics_tug");
    const ParamTree* params = body ? body->find("params") : nullptr;
    check(body && text_of(body->find("type")) == "curf.simulation.platform.seakeeping" && params &&
              params->find("reference_epoch_gps_ns") == nullptr &&
              params->find("entity_id")->integer() == 9 &&
              text_of(params->find("method")) == "wave_follower" && params->find("hull") &&
              slot_text(body, "base") == "kinematics_tug_track" &&
              slot_text(body, "sea") == "sea" && slot_text(body, "timeline") == "timeline",
          "the seakeeping body: its params as authored, its entity ID, no reference epoch, and "
          "its base, the sea and the timeline bound");
    check(models.find("ocean") == nullptr && sea_mechanisms(ship) == "[points]" &&
              !contains(ship.yaml, "block_index: 1") &&
              text_of(models.find("platform")->find("type")) == "curf.simulation.platform.linear",
          "a sea without clutter adds no mechanism and keeps pd's one block of 64 pulses");
    const ParamTree* scene = models.find("scene");
    check(scene && slot_text(scene, "kinematics") == "[kinematics_tug_track, kinematics_tug]" &&
              scene->find("params")
                      ->find("targets")
                      ->items()[0]
                      .find("kinematics_entity")
                      ->integer() == 9,
          "the targets ride the seakeeping body by its entity ID");

    // A shipborne radar: the platform model is the seakeeping body, built once. Target 1, at
    // the body origin, would sit on the radar (refused), so it moves 10 m down.
    const std::string shipborne_text =
        replace(replace(text,
                        "platform: {entity_id: 7, position_m: [0.0, 0.0, 4000.0]}",
                        "platform: {entity_id: 7, kinematics: tug}"),
                "{id: 1, position_m: [0.0, 0.0, 0.0], kinematics: tug",
                "{id: 1, position_m: [0.0, 0.0, -10.0], kinematics: tug");
    const Expansion shipborne = expand(shipborne_text);
    const ParamTree shipborne_models = expanded_models(shipborne);
    const ParamTree* platform = shipborne_models.find("platform");
    check(is_ok(shipborne.status) && platform &&
              text_of(platform->find("type")) == "curf.simulation.platform.seakeeping" &&
              platform->find("params")->find("entity_id")->integer() == 7 &&
              slot_text(platform, "base") == "kinematics_tug_track" &&
              shipborne_models.find("kinematics_tug") == nullptr &&
              models_of_type(shipborne_models, "curf.simulation.platform.seakeeping") == 1 &&
              slot_text(shipborne_models.find("scene"), "kinematics") ==
                  "[kinematics_tug_track, platform]" &&
              shipborne_models.find("scene")
                      ->find("params")
                      ->find("targets")
                      ->items()[0]
                      .find("kinematics_entity")
                      ->integer() == 7,
          std::string("a shipborne radar: one seakeeping model, the platform, which the targets "
                      "ride (") +
              shipborne.error.path + ": " + shipborne.error.message + ")");

    // A mesh on the ship rotates about the hull's center of gravity.
    const std::string hull =
        "meshes:\n  hull:\n    mesh: {procedural: {shape: box, size_x_m: 60, size_y_m: 10, "
        "size_z_m: 8}}\n    kinematics: tug\n    scattering: {method: po, max_tile_m: 1}\n";
    const Expansion meshed = expand(text + hull);
    const ParamTree meshed_models = expanded_models(meshed);
    const ParamTree* mesh = meshed_models.find("mesh_hull");
    check(
        is_ok(meshed.status) && mesh &&
            mesh->find("params")->find("body")->find("rotation_center_m")->size() == 3 &&
            number_of(&mesh->find("params")->find("body")->find("rotation_center_m")->items()[2]) ==
                1.02 &&
            slot_text(mesh, "kinematics") == "[kinematics_tug]",
        std::string("a mesh on the ship takes the hull's center of gravity as its rotation "
                    "center (") +
            meshed.error.path + ": " + meshed.error.message + ")");
    const Expansion attitude =
        expand(replace(text + hull,
                       "    kinematics: tug\n",
                       "    body: {attitude: [1, 0, 0, 0]}\n    kinematics: tug\n"));
    const ParamTree attitude_models = expanded_models(attitude);
    const ParamTree* turned = attitude_models.find("mesh_hull");
    check(is_ok(attitude.status) && turned &&
              turned->find("params")->find("body")->find("rotation_center_m") &&
              turned->find("params")->find("body")->find("attitude"),
          "a mesh body without a rotation center takes the hull's center of gravity");
    check(
        is_ok(expand(
                  replace(text + hull,
                          "    kinematics: tug\n",
                          "    body: {rotation_center_m: [-2.13, 0, 1.02]}\n    kinematics: tug\n"))
                  .status),
        "a mesh's rotation center equal to the hull's center of gravity is accepted");
    check_error("a mesh's rotation center off the center of gravity",
                replace(text + hull,
                        "    kinematics: tug\n",
                        "    body: {rotation_center_m: [0, 0, 0]}\n    kinematics: tug\n"),
                {},
                "$.meshes.hull.body.rotation_center_m",
                "rotates about its hull.center_of_gravity_m");

    // A wake vessel on the ship: the wake takes the hull, the seakeeping model the base sea.
    const std::string wake_text =
        replace(
            replace(text,
                    "  antenna: {type: isotropic, power_gain: 1.0}\n",
                    "  antenna: {type: polarized, family: isotropic, polarization: {kind: V}}\n"),
            "    second_order: {enabled: false}\n",
            "    second_order: {enabled: false}\n  clutter: {seed: 3, region: {origin_m: "
            "[-16, 1984], extent_m: [32, 32]}, patch_spacing_m: 1.0}\n  hulls: [hull]\n") +
        hull + "wakes: {components: {kelvin: false}, max_age_s: 30, vessels: [{mesh: hull}]}\n";
    const Expansion waked = expand(wake_text);
    const ParamTree waked_models = expanded_models(waked);
    check(is_ok(waked.status) && slot_text(waked_models.find("kinematics_tug"), "sea") == "sea" &&
              slot_text(waked_models.find("ocean"), "sea") == "wake" &&
              slot_text(waked_models.find("wake"), "vessels") == "[mesh_hull]" &&
              slot_text(waked_models.find("ocean"), "hulls") == "[mesh_hull]",
          std::string("a ship's hull is a sea hull and a wake vessel; the seakeeping model binds "
                      "the base sea (") +
              waked.error.path + ": " + waked.error.message + ")");

    // Refusals.
    const std::string seakeeping_entry = "  tug:\n    type: seakeeping\n    base: tug_track\n";
    check_error(
        "seakeeping without a sea",
        text.substr(0, text.find("sea:\n")) + text.substr(text.find("platform: {entity_id: 7")),
        {},
        "$.kinematics.tug",
        "a seakeeping model needs the sea section");
    check_error("seakeeping without a base",
                replace(text, "    base: tug_track\n", ""),
                {},
                "$.kinematics.tug.base",
                "names its base");
    check_error("a base the section lacks",
                replace(text, "    base: tug_track\n", "    base: absent\n"),
                {},
                "$.kinematics.tug.base",
                "names no kinematics model");
    check_error(
        "a reference epoch",
        replace(text, seakeeping_entry, seakeeping_entry + "    reference_epoch_gps_ns: 5\n"),
        {},
        "$.kinematics.tug.reference_epoch_gps_ns",
        "a seakeeping model has no reference epoch");
    check_error("a base cycle",
                replace(text,
                        "    base: tug_track\n",
                        "    base: other\n  other:\n    type: oscillation\n    base: tug\n"),
                {},
                "$.kinematics.tug.base",
                "a cycle");
    check_error("seakeeping in fmcw",
                text,
                {{"mode", "fmcw"}},
                "$.sea",
                "sea applies to modes pd and sar");
    check_error(
        "bistatic seakeeping",
        replace(text, "platform: {entity_id: 7, position_m: [0.0, 0.0, 4000.0]}\n", ""),
        {{"platforms", "{tx: {position_m: [0, 0, 4000]}, rx: {position_m: [0, 100, 4000]}}"},
         {"radar.transmitter", "{platform: tx}"},
         {"radar.receivers", "[{platform: rx}]"}},
        "$.sea",
        "bistatic does not support sea yet");
    {
      // Only a mesh on the track scatters: the seakeeping body is built for nothing.
      const std::size_t from = text.find("scene:\n"), to = text.find("kinematics:\n");
      check_error("a sea without clutter whose seakeeping body nothing rides",
                  text.substr(0, from) + text.substr(to) +
                      replace(hull, "    kinematics: tug\n", "    kinematics: tug_track\n"),
                  {},
                  "$.sea.clutter",
                  "a sea without clutter needs a reader");
    }
    check_error("a sea without clutter and no seakeeping body",
                kMinimal + "sea: {surface: {seed: 7}}\n",
                {},
                "$.sea.clutter",
                "required key is missing");
    check_error("hulls without the clutter",
                replace(text,
                        "    second_order: {enabled: false}\n",
                        "    second_order: {enabled: false}\n  hulls: [hull]\n") +
                    hull,
                {},
                "$.sea.hulls",
                "they need sea.clutter");
    check_error("wakes nothing reads",
                text + hull + "wakes: {vessels: [{mesh: hull}]}\n",
                {},
                "$.wakes",
                "nothing reads the wake");

    // No example scenario's expansion has a seakeeping model.
    for (const char* path :
         {"examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml",
          "examples/simulation/scenarios/sar/spotlight/config/sar-fd-scenario.yaml",
          "tests/simulator/sea_x_ss3_32m.yaml"}) {
      const Expansion example = expand(read_file(root + "/" + path));
      check(is_ok(example.status) && !contains(example.yaml, "platform.seakeeping"),
            std::string(path) + ": no seakeeping model in the expansion");
    }
  }
}  // namespace

int main(int argc, char** argv) {
  if (argc == 4 && std::string_view(argv[2]) == "--wake-example") {
    check_wake_example(argv[1], argv[3]);
    if (failures) {
      std::fprintf(stderr, "%d scenario check(s) failed\n", failures);
      return 1;
    }
    std::printf("wake example checks passed\n");
    return 0;
  }
  if (argc == 4 || argc == 5) {
    if (std::string_view(argv[2]) != "--sea-example") {
      std::fprintf(stderr,
                   "usage: %s REPOSITORY_ROOT --sea-example DIRECTORY [COMMITTED]\n",
                   argv[0]);
      return 2;
    }
    check_sea_example(argv[1], argv[3], argc == 5 ? argv[4] : "");
    if (failures) {
      std::fprintf(stderr, "%d scenario check(s) failed\n", failures);
      return 1;
    }
    std::printf("sea example checks passed\n");
    return 0;
  }
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s REPOSITORY_ROOT\n", argv[0]);
    return 2;
  }
  const std::string root = argv[1];

  check_example(
      root,
      "examples/simulation/scenarios/pulse-doppler/point-target/config/pd-array-scenario.yaml",
      {"schedule", "receive", "raw", "compress", "beam", "doppler", "cfar", "detections"});
  check_example(root,
                "examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml",
                {"schedule",
                 "scatter",
                 "synthesize",
                 "receive",
                 "raw",
                 "compress",
                 "doppler",
                 "cfar",
                 "detections"});
  check_example(
      root,
      "examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml",
      {"schedule", "receive", "raw", "incident", "range", "beam", "doppler", "cfar", "detections"});
  check_example(root,
                "examples/simulation/scenarios/fmcw/tdm-mimo/tdm-mimo-scenario.yaml",
                {"schedule", "receive", "raw", "range"});
  for (const char* variant :
       {"static-receiver", "moving-receiver", "moving-direct-path", "forward-scatter"})
    check_example(
        root,
        std::string("examples/simulation/scenarios/pulse-doppler/bistatic/") + variant + ".yaml",
        {"schedule",
         "scatter",
         "synthesize",
         "receive",
         "raw",
         "compress",
         "doppler",
         "cfar",
         "detections"});
  check_example(root,
                "examples/simulation/scenarios/sar/spotlight/config/sar-td-scenario.yaml",
                {"schedule", "receive", "process", "raw"});
  check_example(root,
                "examples/simulation/scenarios/sar/spotlight/config/sar-fd-scenario.yaml",
                {"schedule", "receive", "process", "raw"});

  // Pipeline configs are not scenarios.
  check(!scenario::is_scenario(param_string(read_file(
            root + "/examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml"))),
        "pd.yaml is not a scenario");
  check(is_ok(expand(kMinimal).status), "minimal scenario expands");

  // Overrides edit the scenario before expansion.
  const Expansion blocks = expand(kMinimal, {{"execution", "{pulses_per_block: 3}"}});
  check(is_ok(blocks.status) && blocks.yaml.find("block_index: 1") != std::string::npos &&
            blocks.yaml.find("window_count: 1\n") != std::string::npos,
        "pulses_per_block splits 4 pulses into blocks of 3 and 1");

  // A relative output.dir, authored or overridden, resolves against the
  // working directory and is normalized; an absolute one is normalized only.
  const std::string cwd = std::filesystem::current_path().string();
  const std::string base = cwd == "/" ? "" : cwd;
  check(contains(expand(kMinimal).yaml, "output_dir: \"" + base + "/out/raw\""),
        "relative output.dir resolves against the working directory");
  check(contains(expand(kMinimal, {{"output.dir", "a/./b/../c/"}}).yaml,
                 "output_dir: \"" + base + "/a/c/detections\""),
        "relative output.dir override is resolved and normalized");
  check(contains(expand(kMinimal, {{"output.dir", "/x/y/../z"}}).yaml, "output_dir: \"/x/z/raw\""),
        "absolute output.dir is normalized");

  // A CPI longer than one block. The default block is min(512, pulses); an
  // explicit block may be shorter, and both plan the authored block size.
  const Expansion long_default = expand(kMinimal, {{"radar.pulses", "1200"}});
  check(is_ok(long_default.status) && contains(long_default.yaml, "block_index: 2") &&
            !contains(long_default.yaml, "block_index: 3") &&
            contains(long_default.yaml, "window_begin: 1024\n      window_count: 176") &&
            contains(long_default.yaml, "pulses_per_block: 512\n    maximum_windows: 512"),
        "a 1200-pulse CPI defaults to blocks of 512, 512 and 176");
  const Expansion long_blocks =
      expand(kMinimal, {{"radar.pulses", "2048"}, {"execution", "{pulses_per_block: 64}"}});
  check(is_ok(long_blocks.status) && contains(long_blocks.yaml, "block_index: 31") &&
            !contains(long_blocks.yaml, "block_index: 32") &&
            contains(long_blocks.yaml, "pulses_per_block: 64\n    maximum_windows: 64"),
        "a 2048-pulse CPI in blocks of 64 expands to 32 blocks");
  // Every mode caps the default block at 512 and refuses an explicit one above it. SAR
  // image formation adds every block's pulses, so its default splits the collection.
  const Expansion sar_default = expand(mesh_minimal(""), {{"radar.pulses", "1024"}});
  check(is_ok(sar_default.status) && contains(sar_default.yaml, "block_index: 1\n") &&
            !contains(sar_default.yaml, "block_index: 2\n") &&
            contains(sar_default.yaml, "pulses_per_block: 512\n    maximum_windows: 512"),
        "a 1024-pulse SAR collection defaults to two blocks of 512 (" +
            std::string(sar_default.error.path) + ": " + std::string(sar_default.error.message) +
            ")");
  check_error("sar block limit",
              mesh_minimal(""),
              {{"radar.pulses", "1024"}, {"execution", "{pulses_per_block: 1024}"}},
              "$.execution.pulses_per_block",
              "exceeds the 512-pulse block limit");
  // FMCW Doppler gathers every block into one map, so a longer collection splits by default
  // into blocks of 512 and keeps one Doppler FFT over all its ramps.
  const std::string fmcw_source =
      read_file(root + "/examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml");
  const Expansion fmcw_split = expand(fmcw_source, {{"radar.pulses", "1024"}});
  check(is_ok(fmcw_split.status) && contains(fmcw_split.yaml, "block_index: 1\n") &&
            !contains(fmcw_split.yaml, "block_index: 2\n") &&
            contains(fmcw_split.yaml, "pulses_per_block: 512\n    maximum_windows: 512") &&
            contains(fmcw_split.yaml, "fft_size: 1024"),
        "1024 FMCW ramps default to two blocks of 512 and one 1024-point Doppler FFT (" +
            std::string(fmcw_split.error.path) + ": " + std::string(fmcw_split.error.message) +
            ")");
  check_error("fmcw block limit",
              fmcw_source,
              {{"radar.pulses", "1200"}, {"execution", "{pulses_per_block: 600}"}},
              "$.execution.pulses_per_block",
              "exceeds the 512-pulse block limit");
  const Expansion fmcw_single = expand(fmcw_source, {{"radar.pulses", "512"}});
  check(is_ok(fmcw_single.status) && !contains(fmcw_single.yaml, "block_index: 1\n") &&
            contains(fmcw_single.yaml, "window_count: 512"),
        "512 FMCW ramps stay one block by default");
  // Point targets raise the work limits to their per-block bound: 5 targets x 512 windows x
  // 8 receive channels carriers; an authored key stays as authored.
  check(contains(fmcw_single.yaml, "max_carriers: 20480"),
        "point targets raise max_carriers to 5 x 512 x 8");
  check(contains(
            expand(fmcw_source,
                   {{"radar.pulses", "512"}, {"execution", "{work_limits: {max_carriers: 5000}}"}})
                .yaml,
            "max_carriers: 5000"),
        "an authored max_carriers is not raised");
  const Expansion fmcw_blocks =
      expand(fmcw_source, {{"radar.pulses", "1200"}, {"execution", "{pulses_per_block: 400}"}});
  check(is_ok(fmcw_blocks.status) && contains(fmcw_blocks.yaml, "window_count: 400") &&
            contains(fmcw_blocks.yaml, "block_index: 2\n") &&
            !contains(fmcw_blocks.yaml, "block_index: 3\n"),
        "an authored FMCW block of at most 512 splits the ramps");
  // Without Doppler (time-division transmit antennas) the default block splits the ramps.
  const Expansion tdm_default = expand(
      read_file(root + "/examples/simulation/scenarios/fmcw/tdm-mimo/tdm-mimo-scenario.yaml"),
      {{"radar.pulses", "1024"}});
  check(is_ok(tdm_default.status) && contains(tdm_default.yaml, "block_index: 1\n") &&
            contains(tdm_default.yaml, "pulses_per_block: 512\n    maximum_windows: 512"),
        "TDM FMCW without Doppler defaults to blocks of 512 (" +
            std::string(tdm_default.error.path) + ": " + std::string(tdm_default.error.message) +
            ")");

  // radar.receiver expands to effect models in the fixed chain order, whatever
  // the key order, and the receive stage lists them in that order.
  const Expansion receiver = expand(
      kMinimal,
      {{"radar.receiver",
        "{blanks_s: [[1.0e-7, 2.0e-7]], gain: 2, noise: {temperature_k: 290, bandwidth_hz: 1.0e8}, "
        "gate_s: [0, 5.0e-7]}"}});
  check(is_ok(receiver.status) &&
            receiver.yaml.find("effects: [\"receiver_gate\", \"receiver_noise\", "
                               "\"receiver_gain\", \"receiver_blank\"]") != std::string::npos &&
            receiver.yaml.find("type: \"curf.simulation.receiver.thermal_noise\"") !=
                std::string::npos &&
            receiver.yaml.find("noise_bandwidth_hz: 1.0e+08") != std::string::npos,
        "radar.receiver expands to ordered effect models");
  check(is_ok(blocks.status) && blocks.yaml.find("effects: []") != std::string::npos,
        "no radar.receiver gives an empty effect list");

  // Receiver hardware: stc, filter and adc name the receiver hardware plug-in's
  // models at their fixed places (gate, stc, noise, phase, filter, gain, IQ, DC, adc,
  // correction, blanking); an empty map gives the models' defaults.
  const Expansion hardware =
      expand(kMinimal,
             {{"radar.receiver",
               "{adc: {bits: 12}, dc_sqrt_w: [0, 0], filter: {}, gain: 2, stc: {range_m: 500}, "
               "noise: {temperature_k: 290}, gate_s: [0, 5.0e-7], blanks_s: [[1.0e-7, 2.0e-7]]}"}});
  check(is_ok(hardware.status) &&
            contains(hardware.yaml,
                     "effects: [\"receiver_gate\", \"receiver_stc\", \"receiver_noise\", "
                     "\"receiver_filter\", \"receiver_gain\", \"receiver_dc\", \"receiver_adc\", "
                     "\"receiver_blank\"]") &&
            contains(hardware.yaml, "type: \"curf.receiver_hw.stc\"") &&
            contains(hardware.yaml, "type: \"curf.receiver_hw.filter\"") &&
            contains(hardware.yaml, "type: \"curf.receiver_hw.adc\"") &&
            contains(hardware.yaml, "range_m: 500") && contains(hardware.yaml, "bits: 12"),
        "receiver stc, filter and adc expand to the receiver hardware models in chain order");
  const Expansion adc_only = expand(kMinimal, {{"radar.receiver", "{adc: {}}"}});
  check(is_ok(adc_only.status) && contains(adc_only.yaml, "effects: [\"receiver_adc\"]") &&
            contains(adc_only.yaml, "type: \"curf.receiver_hw.adc\"") &&
            !contains(adc_only.yaml, "receiver_hw.filter") &&
            !contains(adc_only.yaml, "receiver_hw.stc"),
        "an empty adc map adds the ADC alone with its defaults");
  check(is_ok(blocks.status) && !contains(blocks.yaml, "receiver_hw"),
        "absent receiver hardware keys add nothing");
  check_error("receiver hardware key needs a map",
              kMinimal,
              {{"radar.receiver", "{adc: 12}"}},
              "$.radar.receiver.adc",
              "expected a mapping");
  check_error("unknown receiver key",
              kMinimal,
              {{"radar.receiver", "{namespace_name: rx}"}},
              "$.radar.receiver.namespace_name",
              "unknown scenario key");
  check_error("unknown noise key",
              kMinimal,
              {{"radar.receiver", "{noise: {mode: hardware}}"}},
              "$.radar.receiver.noise.mode",
              "unknown scenario key");

  // radar.array inserts the beamformer between compression and range-Doppler,
  // steered broadside by default; processing.beam overrides its params.
  const std::string array = "{rx_offsets_body_m: [[0, 0, 0], [0, 0.002, 0]]}";
  const Expansion pd_array = expand(kMinimal, {{"radar.array", array}});
  check(
      is_ok(pd_array.status) &&
          pd_array.yaml.find("  beam:\n    type: \"curf.dsp_beamforming.beamforming\"") !=
              std::string::npos &&
          pd_array.yaml.find("[\"compress.array_out\", \"beam.array_in\"]") != std::string::npos &&
          pd_array.yaml.find("[\"beam.array_out\", \"doppler.array_in\"]") != std::string::npos &&
          pd_array.yaml.find("[\"compress.array_out\", \"doppler.array_in\"]") ==
              std::string::npos &&
          pd_array.yaml.find("normalization: \"unit_noise\"") != std::string::npos,
      "pd radar.array inserts compress -> beam -> doppler");
  const Expansion pd_steered =
      expand(kMinimal, {{"radar.array", array}, {"processing", "{beam: {azimuth_rad: 0.5}}"}});
  check(is_ok(pd_steered.status) && pd_steered.yaml.find("azimuth_rad: 0.5\n") != std::string::npos,
        "pd processing.beam overrides the beamformer params");
  check(is_ok(expand(kMinimal).status) &&
            expand(kMinimal).yaml.find("curf.dsp_beamforming.beamforming") == std::string::npos &&
            expand(kMinimal).yaml.find("[\"compress.array_out\", \"doppler.array_in\"]") !=
                std::string::npos,
        "pd without radar.array has no beamformer");
  // FMCW follows the same rule: radar.array alone inserts a broadside beamformer
  // between the range FFT and Doppler.
  const std::string fmcw_array_source =
      read_file(root + "/examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml");
  const std::string fmcw_cfar =
      "{cfar: {doppler_train: 1, doppler_guard: 0, range_train: 2, range_guard: 1}}";
  const Expansion fmcw_array = expand(fmcw_array_source, {{"processing", fmcw_cfar}});
  check(is_ok(fmcw_array.status) &&
            contains(fmcw_array.yaml, "  beam:\n    type: \"curf.dsp_beamforming.beamforming\"") &&
            contains(fmcw_array.yaml, "[\"range.array\", \"beam.array_in\"]") &&
            contains(fmcw_array.yaml, "[\"beam.array_out\", \"doppler.array\"]") &&
            !contains(fmcw_array.yaml, "[\"range.array\", \"doppler.array\"]") &&
            contains(fmcw_array.yaml, "normalization: \"unit_noise\"") &&
            contains(fmcw_array.yaml, "azimuth_rad: 0.0\n"),
        "fmcw radar.array inserts range -> beam -> doppler");
  const Expansion fmcw_steered = expand(fmcw_array_source);
  check(is_ok(fmcw_steered.status) &&
            contains(fmcw_steered.yaml, "azimuth_rad: 0.5235987755982988\n"),
        "fmcw processing.beam overrides the beamformer params");
  // Time-division transmit antennas. radar.ramp.tx_sequence reaches the
  // timeline's fmcw block as authored; the expander writes no default.
  check(!contains(fmcw_array.yaml, "tx_sequence"), "fmcw without ramp.tx_sequence writes none");
  const Expansion fmcw_sequence = expand(fmcw_array_source, {{"radar.ramp.tx_sequence", "[0, 0]"}});
  check(
      is_ok(fmcw_sequence.status) &&
          contains(fmcw_sequence.yaml, "        history_ramps: 0\n        tx_sequence: [0, 0]\n") &&
          contains(fmcw_sequence.yaml, "curf.dsp_fmcw_fft.doppler_fft"),
      "fmcw ramp.tx_sequence passes to the timeline; one transmit antenna keeps the chain");
  check_error("tx_sequence outside fmcw",
              kMinimal,
              {{"radar.tx_sequence", "[0]"}},
              "$.radar.tx_sequence",
              "unknown scenario key");
  // With several transmit antennas in radar.array the chain ends at the range
  // FFT, and the steps that are not TDM-aware are refused when authored.
  const std::string tdm_source =
      read_file(root + "/examples/simulation/scenarios/fmcw/tdm-mimo/tdm-mimo-scenario.yaml");
  const Expansion tdm = expand(tdm_source);
  check(is_ok(tdm.status) && contains(tdm.yaml, "        tx_sequence: [0, 1]\n") &&
            contains(tdm.yaml, "tx_offsets_body_m:") &&
            contains(tdm.yaml, "curf.signal_io.signal_writer") &&
            contains(tdm.yaml, "curf.dsp_fmcw_fft.range_fft") &&
            contains(tdm.yaml, "[\"receive.signal\", \"raw.signal\"]") &&
            contains(tdm.yaml, "[\"receive.signal\", \"range.signal\"]") &&
            !contains(tdm.yaml, "curf.dsp_beamforming.beamforming") &&
            !contains(tdm.yaml, "curf.dsp_fmcw_fft.doppler_fft") &&
            !contains(tdm.yaml, "curf.dsp_cfar.cfar") &&
            !contains(tdm.yaml, "curf.signal_io.detection_writer") &&
            !contains(tdm.yaml, "beam.array_out"),
        std::string("fmcw with two transmit antennas ends at the range FFT (") + tdm.error.path +
            ": " + tdm.error.message + ")");
  const Expansion tdm_range = expand(tdm_source, {{"processing", "{range: {fft_size: 128}}"}});
  check(is_ok(tdm_range.status) && contains(tdm_range.yaml, "fft_size: 128\n"),
        "fmcw with two transmit antennas keeps processing.range");
  for (const char* step : {"beam", "doppler", "cfar"})
    check_error(std::string("two transmit antennas with processing.") + step,
                tdm_source,
                {{"processing", std::string("{") + step + ": {}}"}},
                std::string("$.processing.") + step,
                "the built-in FMCW chain is not TDM-aware");
  const char* ddm_ramp =
      "{duration_s: 0.00002, slope_hz_per_s: 3.0e12, "
      "ddm: {num_tx: 2, doppler_offsets: [0, 0.5]}}";
  const Expansion ddm = expand(tdm_source, {{"radar.ramp", ddm_ramp}});
  check(is_ok(ddm.status) && contains(ddm.yaml, "num_tx: 2") &&
            contains(ddm.yaml, "doppler_offsets: [0, 0.5]") &&
            contains(ddm.yaml, "[\"schedule.pulse\", \"raw.pulse\"]") &&
            contains(ddm.yaml, "[\"receive.signal\", \"raw.signal\"]") &&
            !contains(ddm.yaml, "curf.dsp_fmcw_fft.range_fft") &&
            !contains(ddm.yaml, "curf.dsp_fmcw_fft.doppler_fft"),
        "DDM code schedule reaches the timeline and its raw writer retains pulse metadata");
  for (const char* step : {"range", "beam", "doppler", "cfar"})
    check_error(std::string("DDM with processing.") + step,
                tdm_source,
                {{"radar.ramp", ddm_ramp}, {"processing", std::string("{") + step + ": {}}"}},
                std::string("$.processing.") + step,
                "FMCW DDM scenarios write raw IQ for standalone processing");
  check_error("DDM with TX sequence",
              tdm_source,
              {{"radar.ramp.ddm", "{num_tx: 2, doppler_offsets: [0, 0.5]}"}},
              "$.radar.ramp.ddm",
              "mutually exclusive with tx_sequence");
  check_error("DDM requires a mapping",
              tdm_source,
              {{"radar.ramp.ddm", "[1, 2]"}},
              "$.radar.ramp.ddm",
              "expected a mapping");
  check_error("DDM count differs from the geometry",
              tdm_source,
              {{"radar.ramp",
                "{duration_s: 0.00002, slope_hz_per_s: 3.0e12, "
                "ddm: {num_tx: 1, doppler_offsets: [0.25]}}"}},
              "$.radar.ramp.ddm.num_tx",
              "must match the transmit antenna geometry");
  std::string max_tx_geometry = "[";
  for (int tx = 0; tx < 64; ++tx)
    max_tx_geometry += (tx ? ", [" : "[") + std::to_string(tx) + ", 0, 0]";
  max_tx_geometry += "]";
  check_error("DDM history exceeds the minimum block",
              tdm_source,
              {{"radar.pulses", "64"},
               {"radar.array.tx_offsets_body_m", max_tx_geometry},
               {"radar.ramp",
                "{duration_s: 0.00002, slope_hz_per_s: 3.0e12, history_ramps: 20, "
                "ddm: {num_tx: 64}}"}},
              "$.radar.ramp.history_ramps",
              "DDM history exceeds the TX row budget");
  // processing.range_taper and doppler_window pass through to compression
  // and range-Doppler; the stages validate them. Setting one twice, or in FMCW, fails.
  const Expansion windowed =
      expand(kMinimal,
             {{"processing",
               "{range_taper: {family: hann}, doppler_window: {family: taylor, nbar: 5}, "
               "doppler: {time_origin_s: 2}}"}});
  check(is_ok(windowed.status) &&
            contains(windowed.yaml, "params:\n      range_taper:\n        family: \"hann\"") &&
            contains(windowed.yaml,
                     "time_origin_s: 2\n      doppler_window:\n        family: \"taylor\"\n"
                     "        nbar: 5"),
        "pd processing.range_taper and doppler_window reach the stage params");
  check_error("pd doppler_window twice",
              kMinimal,
              {{"processing",
                "{doppler_window: {family: hann}, doppler: {doppler_window: {family: hann}}}"}},
              "$.processing.doppler_window",
              "also set in processing.doppler");
  check_error(
      "pd range_taper twice",
      kMinimal,
      {{"processing", "{range_taper: {family: hann}, compress: {range_taper: {family: none}}}"}},
      "$.processing.range_taper",
      "also set in processing.compress");
  check_error("fmcw doppler_window",
              fmcw_source,
              {{"processing", "{doppler_window: {family: hann}}"}},
              "$.processing.doppler_window",
              "unknown scenario key");
  check_error("pd beam without array",
              kMinimal,
              {{"processing", "{beam: {azimuth_rad: 0.5}}"}},
              "$.processing.beam",
              "beamforming requires radar.array");

  // The FMCW range and Doppler FFTs bind the timeline and waveform, from
  // which they publish the map's axes; the detection writer takes no axis
  // params. The Doppler stage's chirp_stride passes through unchanged (its
  // schema checks it at composition).
  const std::string fmcw =
      read_file(root + "/examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml");
  const Expansion stride1 = expand(fmcw);
  const Expansion stride2 = expand(fmcw, {{"processing.doppler", "{chirp_stride: 2}"}});
  check(is_ok(stride1.status) && is_ok(stride2.status), "fmcw chirp strides expand");
  const std::string source_models =
      "    models:\n      timeline: \"timeline\"\n      waveform: \"waveform\"\n";
  for (const std::string stage : {"range", "doppler"})
    check(stride1.yaml.find("  " + stage + ":\n    type: \"curf.dsp_fmcw_fft." + stage +
                            "_fft\"\n" + source_models) != std::string::npos,
          "fmcw " + stage + " FFT binds the timeline and waveform");
  check(stride1.yaml.find("  detections:\n    type: \"curf.signal_io.detection_writer\"\n    "
                          "models: {}\n") != std::string::npos,
        "fmcw detection writer binds no models");
  check(stride2.yaml.find("      chirp_stride: 2\n") != std::string::npos,
        "fmcw chirp_stride reaches the Doppler stage");
  for (const char* key : {"range_bin_spacing_m",
                          "doppler_bin_spacing_hz",
                          "velocity_bin_spacing_mps",
                          "doppler_zero_bin"})
    for (const Expansion* expansion : {&stride1, &stride2, &pd_array})
      check(expansion->yaml.find(key) == std::string::npos,
            std::string(key) + " is not a scenario expansion param");
  check(pd_array.yaml.find("  detections:\n    type: \"curf.signal_io.detection_writer\"\n    "
                           "models: {}\n") != std::string::npos,
        "pd detection writer binds no models");

  check_error("unknown key",
              kMinimal,
              {{"radar.carier_hz", "1"}},
              "$.radar.carier_hz",
              "unknown scenario key");
  check_error("unknown root key", kMinimal, {{"radars", "{}"}}, "$.radars", "unknown scenario key");
  check_error("fd with pd",
              kMinimal,
              {{"domain", "fd"}},
              "$.domain",
              "domain fd is supported for mode sar only");
  check_error("missing carrier",
              replace(kMinimal, "  carrier_hz: 77.0e9\n", ""),
              {},
              "$.radar.carrier_hz",
              "required key is missing");
  check_error("missing scene",
              replace(kMinimal, "scene:\n  targets: [{id: 1, position_m: [30, 0, 0]}]\n", ""),
              {},
              "$.scene",
              "required key is missing");
  check_error("unknown mode",
              kMinimal,
              {{"mode", "cw"}},
              "$.mode",
              "expected one of: pd, fmcw, sar");
  check_error("bad target",
              kMinimal,
              {{"scene.targets.0.position_m", "[1, 2]"}},
              "$.scene.targets[0].position_m",
              "expected three numbers");
  check_error("bad fluctuation",
              kMinimal,
              {{"scene.targets.0.fluctuation", "swerling_9"}},
              "$.scene.targets[0].fluctuation",
              "expected one of");
  check_error("transmission IDs",
              kMinimal,
              {{"radar.transmission_ids", "[1, 2]"}},
              "$.radar.transmission_ids",
              "one transmission ID per pulse");
  // An analytic family is not an antenna type; the refusal names the right form.
  check_error("antenna family as type",
              kMinimal,
              {{"radar.antenna", "{type: gaussian, az_beamwidth_rad: 0.1, el_beamwidth_rad: 0.1}"}},
              "$.radar.antenna.type",
              "gaussian is a family of the analytic antenna, not a type; use type: analytic "
              "with family: gaussian");
  check_error("rx antenna family as type",
              kMinimal,
              {{"radar.rx_antenna", "{type: cos_n}"}},
              "$.radar.rx_antenna.type",
              "use type: analytic with family: cos_n");
  check(is_ok(expand(kMinimal,
                     {{"radar.antenna",
                       "{type: analytic, family: sinc, az_null_rad: 0.2, el_null_rad: 0.2}"}})
                  .status),
        "type: analytic with a family expands");
  check_error("fmcw waveform",
              kMinimal,
              {{"mode", "fmcw"}},
              "$.radar.ramp",
              "required key is missing");
  check_error("blocks",
              kMinimal,
              {{"execution", "{pulses_per_block: 5}"}},
              "$.execution.pulses_per_block",
              "exceeds radar.pulses");
  check_error("block limit",
              kMinimal,
              {{"radar.pulses", "1024"}, {"execution", "{pulses_per_block: 600}"}},
              "$.execution.pulses_per_block",
              "exceeds the 512-pulse block limit");
  check_error("sar without image",
              kMinimal,
              {{"mode", "sar"}},
              "$.processing",
              "sar requires processing.image");
  check_error("fd sample rate",
              kMinimal,
              {{"mode", "sar"}, {"domain", "fd"}},
              "$.radar.frequency_step_hz",
              "required key is missing");
  check_error("version",
              kMinimal,
              {{"curf.scenario", "2"}},
              "$.curf.scenario",
              "unsupported scenario version");
  // A failed override is reported at its index and path, as for a pipeline config.
  check_error("override parent",
              kMinimal,
              {{"radar.pulses", "8"}, {"stages.new.type", "x"}},
              "$.overrides[1][\"stages.new.type\"]",
              "override parent does not exist");

  check_fd_geometry(root);
  check_fd_reference_work_limits(root);
  check_fmcw_authoring_errors();
  check_land_clutter(root);
  check_generated_ids(root);
  check_bistatic();
  check_platform_kinematics();
  check_forward_scatter();
  check_nominal_jones(root);
  check_execution();
  check_error_origins(root);
  check_sea(root);
  check_meshes(root);
  check_wakes(root);
  check_seakeeping(root);
  check_mesh_names();
  check_mesh_examples(root);

  if (failures) {
    std::fprintf(stderr, "%d scenario check(s) failed\n", failures);
    return 1;
  }
  std::printf("scenario expansion checks passed\n");
  return 0;
}
