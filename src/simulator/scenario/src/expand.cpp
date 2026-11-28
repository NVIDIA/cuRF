// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Scenario entry points: detect a scenario and expand it into pipeline YAML.
 *
 * Expansion parses the scenario, applies the --set overrides, validates it
 * (parse.cpp) and then builds the shared simulation chain plus the mode's
 * processing graph and execution.
 */
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <vector>

#include "spec.hpp"

namespace curf::scenario {
  class ScenarioText {
   public:
    std::string value;
    // Tagged pipeline paths and their scenario origins (node.hpp).
    std::vector<scenario_detail::OriginEntry> origins;
  };

  ParamString text(const ScenarioText& value) noexcept {
    return {value.value.data(), value.value.size()};
  }

  void destroy_text(ScenarioText* value) noexcept { delete value; }

  namespace {
    // `prefix` is `path` or a path above it: the rest starts a field or an index.
    bool path_prefix(std::string_view prefix, std::string_view path) {
      return path.substr(0, prefix.size()) == prefix &&
             (path.size() == prefix.size() || path[prefix.size()] == '.' ||
              path[prefix.size()] == '[');
    }
  }  // namespace

  bool locate(const ScenarioText& expansion, config::Error& error) noexcept {
    try {
      const std::string path(error.path, strnlen(error.path, sizeof(error.path)));
      const scenario_detail::OriginEntry* best = nullptr;
      for (const scenario_detail::OriginEntry& entry : expansion.origins)
        if (path_prefix(entry.path, path) && (!best || entry.path.size() > best->path.size()))
          best = &entry;
      if (!best || best->kind == scenario_detail::Node::Origin::pipeline) return false;
      // An authored value keeps the scenario's key names below it; a generated
      // section has no such names, so the error belongs to the section.
      const std::string located = best->kind == scenario_detail::Node::Origin::section
                                      ? best->origin
                                      : best->origin + path.substr(best->path.size());
      const std::string message =
          std::string(error.message, strnlen(error.message, sizeof(error.message))) +
          " (pipeline path " + path + ")";
      std::snprintf(error.path, sizeof(error.path), "%s", located.c_str());
      std::snprintf(error.message, sizeof(error.message), "%s", message.c_str());
      return true;
    } catch (...) {
      return false;
    }
  }

  namespace {
    using namespace scenario_detail;
    using DocumentOwner = std::unique_ptr<config::Document, decltype(&config::destroy_document)>;

    const Params* member(const Params& object, std::string_view key) {
      if (object.kind != ParamKind::object) return nullptr;
      for (std::size_t i = 0; i < object.value.object.size; ++i) {
        const ParamEntry& entry = object.value.object.data[i];
        if (std::string_view(entry.name.data, entry.name.size) == key) return &entry.value;
      }
      return nullptr;
    }

    ScenarioText build(const Scenario& scenario) {
      Pipeline pipeline;
      add_scene(scenario, pipeline);
      add_platform(scenario, pipeline);
      add_radar(scenario, pipeline);
      add_simulation(scenario, pipeline);

      std::vector<std::string> outputs;
      switch (scenario.mode) {
        case Mode::pd:
          outputs = add_pd_processing(scenario, pipeline);
          break;
        case Mode::fmcw:
          outputs = add_fmcw_processing(scenario, pipeline);
          break;
        case Mode::sar:
          outputs = add_sar_processing(scenario, pipeline);
          break;
      }
      add_execution(scenario, outputs, pipeline);
      const Node document = pipeline.document();
      return {to_yaml(document), origins(document)};
    }

    void describe(config::Error& error, const std::string& path, const char* message) {
      std::snprintf(error.path, sizeof(error.path), "%s", path.c_str());
      std::snprintf(error.message, sizeof(error.message), "%s", message);
    }

    // The path of a failed override, in the pipeline config's form:
    // $.overrides[i]["path"] followed by the detail below the override, if any.
    std::string override_path(const ScenarioOverride& entry,
                              std::size_t index,
                              const config::Limits& limits,
                              const char* detail) {
      std::string path = "$.overrides[" + std::to_string(index) + "]";
      if (entry.path.data && entry.path.size <= limits.max_string_bytes) {
        path += "[\"";
        for (const unsigned char byte : std::string_view(entry.path.data, entry.path.size)) {
          if (byte == '"' || byte == '\\') {
            path += '\\';
            path += static_cast<char>(byte);
          } else if (byte < 0x20) {
            char escaped[7];
            std::snprintf(escaped, sizeof(escaped), "\\u%04x", byte);
            path += escaped;
          } else
            path += static_cast<char>(byte);
        }
        path += "\"]";
      }
      if (detail[0] == '$') path += detail + 1;
      return path;
    }
  }  // namespace

  bool is_scenario(ParamString source, const config::Limits& limits) noexcept {
    config::Document* parsed = nullptr;
    config::Error error{};
    if (!is_ok(config::parse_yaml_tree(source, parsed, error, limits))) return false;
    const DocumentOwner document(parsed, config::destroy_document);
    const Params* header = member(config::params(*document), "curf");
    return (header != nullptr) && (member(*header, "scenario") != nullptr);
  }

  Status expand(ParamString source,
                const ScenarioOverride* overrides,
                std::size_t override_count,
                const RunIdentity& identity,
                ScenarioText*& output,
                config::Error& error,
                const config::Limits& limits) noexcept {
    error = {};
    try {
      config::Document* parsed = nullptr;
      Status status = config::parse_yaml_tree(source, parsed, error, limits);
      if (!is_ok(status)) return status;
      DocumentOwner document(parsed, config::destroy_document);

      // Overrides edit the scenario, before any default or derivation.
      for (std::size_t i = 0; i < override_count; ++i) {
        config::Document* edited = nullptr;
        status = config::override_yaml(*document,
                                       overrides[i].path,
                                       overrides[i].value,
                                       edited,
                                       error,
                                       limits);
        if (!is_ok(status)) {
          const std::string message = error.message;
          describe(error, override_path(overrides[i], i, limits, error.path), message.c_str());
          return status;
        }
        document.reset(edited);
      }

      const Scenario scenario = parse_scenario(config::params(*document), identity);
      check_plausibility(scenario);
      auto* result = new ScenarioText(build(scenario));
      output = result;
      return success();
    } catch (const ScenarioError& failure_detail) {
      describe(error, failure_detail.path, failure_detail.what());
      return failure(StatusCode::invalid_argument, "invalid scenario");
    } catch (const std::bad_alloc&) {
      describe(error, "$", "out of memory");
      return failure(StatusCode::out_of_memory, "scenario expansion is out of memory");
    } catch (const std::exception& unexpected) {
      describe(error, "$", unexpected.what());
      return failure(StatusCode::internal, "scenario expansion failed");
    }
  }
}  // namespace curf::scenario
