// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf-run: loads plug-ins, then runs, validates or introspects a YAML composition.
 *
 * FILE is a pipeline config (`curf: {schema: 1}`) or a scenario
 * (`curf: {scenario: 1}`). A scenario is expanded into a pipeline config
 * first: --set edits the scenario. --expand OUT writes that pipeline config
 * and exits. The run context (identity, scene frame, clock and phase
 * reference) is built from the configured pipeline: see build_run_context.
 *
 * Execution uses a Composition (one block at a time) or, with --overlap, a
 * Session with bounded slots. Results are printed as one JSON object per line
 * on stdout; diagnostics, the memory plan and graph counters go to stderr.
 * Exit codes: 0 success, 1 runtime failure, 2 usage or configuration error,
 * 130 cancelled by a signal.
 */
#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/composer.hpp>
#include <curf/simulator/runtime/run_context.hpp>
#include <curf/simulator/runtime/session.hpp>
#include <curf/simulator/scenario/scenario.hpp>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {
  using namespace curf;

  volatile std::sig_atomic_t cancelled = 0;

  void cancel(int /*signal*/) { cancelled = 1; }

  // JSON string literal.
  std::string quote(std::string_view value) {
    constexpr char digits[] = "0123456789abcdef";
    std::string result = "\"";
    for (const unsigned char byte : value) {
      if (byte == '"' || byte == '\\') {
        result += '\\';
        result += static_cast<char>(byte);
      } else if (byte < 32) {
        result += "\\u00";
        result += digits[byte >> 4];
        result += digits[byte & 15];
      } else
        result += static_cast<char>(byte);
    }
    return result + '"';
  }

  struct Plugin {
    std::string path;
    std::string sha256;
    bool override = false;
  };

  struct Override {
    std::string path;
    std::string value;
  };

  struct Arguments {
    enum class Action : std::uint8_t { run, list, describe, schema, validate, expand, help };
    Action action = Action::run;
    bool action_selected = false;
    bool use_environment_path = false;
    bool plugin_directory_selected = false;
    bool overlap = false;
    bool graph_stats = false;
    bool memory_plan = false;
    std::string config_file;
    std::string describe_type;
    std::string expand_file;
    std::string plugin_directory;
    std::vector<Plugin> plugins;
    std::vector<Override> overrides;
  };

  void help() {
    std::cout
        << "Usage: curf-run FILE [--validate | --expand OUT] [--set PATH=VALUE]\n"
           "       curf-run --list | --describe TYPE | --json-schema\n"
           "Options: --plugin PATH [--plugin-sha256 HEX] [--plugin-override]\n"
           "         --plugin-dir ABSOLUTE_DIRECTORY --plugin-env-path\n"
           "         --help\n"
           "         --overlap (Session; requires execution.host_memory_budget)\n"
           "         --graph-stats (write actual graph counters as JSON to stderr)\n"
           "         --memory-plan (write selected plan and block mapping to stderr)\n"
           "FILE is a pipeline config or a scenario (curf: {scenario: 1}). A scenario is\n"
           "expanded first: --set edits the scenario, and --expand OUT writes the expanded\n"
           "pipeline config and exits. The run identity comes from execution.run_id and the\n"
           "blocks; the clock and phase reference start at the first block's epoch.\n"
           "Introspection uses explicit plug-ins and does not create or prepare objects.\n"
           "--validate configures every stage on the host without preparing it.\n"
           "Execution uses logical CUDA device 0. --overlap enables bounded slots and pacing.\n"
           "Outputs are bounded contract metadata; device tensors are not read. An output\n"
           "a stage did not publish for a block is not printed for that block.\n";
  }

  // Throws std::runtime_error on a usage error.
  Arguments arguments(int argc, char** argv) {
    Arguments result;
    const auto select_action = [&](Arguments::Action value) {
      if (result.action_selected) throw std::runtime_error("select one CLI action");
      result.action = value;
      result.action_selected = true;
    };

    for (int i = 1; i < argc; ++i) {
      const std::string argument = argv[i];
      const auto next_value = [&]() -> std::string {
        if (++i >= argc) throw std::runtime_error("missing value for " + argument);
        return argv[i];
      };
      if (argument == "--help" || argument == "-h")
        select_action(Arguments::Action::help);
      else if (argument == "--list")
        select_action(Arguments::Action::list);
      else if (argument == "--describe") {
        select_action(Arguments::Action::describe);
        result.describe_type = next_value();
      } else if (argument == "--json-schema")
        select_action(Arguments::Action::schema);
      else if (argument == "--overlap")
        result.overlap = true;
      else if (argument == "--graph-stats")
        result.graph_stats = true;
      else if (argument == "--memory-plan")
        result.memory_plan = true;
      else if (argument == "--run-context" || argument == "--run-context-schema")
        throw std::runtime_error(argument +
                                 " was removed: curf-run builds the run context from FILE");
      else if (argument == "--validate")
        select_action(Arguments::Action::validate);
      else if (argument == "--expand") {
        select_action(Arguments::Action::expand);
        result.expand_file = next_value();
        if (result.expand_file.empty()) throw std::runtime_error("--expand requires a file");
      } else if (argument == "--plugin")
        result.plugins.push_back({next_value(), "", false});
      else if (argument == "--plugin-sha256") {
        if (result.plugins.empty())
          throw std::runtime_error("--plugin-sha256 needs a preceding --plugin");
        result.plugins.back().sha256 = next_value();
      } else if (argument == "--plugin-override") {
        if (result.plugins.empty())
          throw std::runtime_error("--plugin-override needs a preceding --plugin");
        result.plugins.back().override = true;
      } else if (argument == "--plugin-dir") {
        if (result.plugin_directory_selected)
          throw std::runtime_error("--plugin-dir accepts one optional directory");
        result.plugin_directory_selected = true;
        result.plugin_directory = next_value();
      } else if (argument == "--plugin-env-path")
        result.use_environment_path = true;
      else if (argument == "--set") {
        const std::string expression = next_value();
        const std::size_t equals = expression.find('=');
        if (equals == std::string::npos || equals == 0 || equals + 1 == expression.size())
          throw std::runtime_error("--set requires PATH=VALUE");
        result.overrides.push_back({expression.substr(0, equals), expression.substr(equals + 1)});
      } else if (!argument.empty() && argument[0] == '-')
        throw std::runtime_error("unknown option " + argument);
      else {
        if (!result.config_file.empty())
          throw std::runtime_error("only one configuration file is accepted");
        result.config_file = argument;
      }
    }

    const bool uses_config = result.action == Arguments::Action::run ||
                             result.action == Arguments::Action::validate ||
                             result.action == Arguments::Action::expand;
    if (result.action != Arguments::Action::help) {
      if (uses_config && result.config_file.empty())
        throw std::runtime_error("configuration file is required");
      if (!uses_config && (!result.config_file.empty() || !result.overrides.empty()))
        throw std::runtime_error(
            "introspection uses --plugin; files and overrides require execution or validation");
      if (result.overlap && !uses_config)
        throw std::runtime_error("--overlap requires execution or validation");
    }
    return result;
  }

  // Prints "path: message" to stderr, preferring the detailed config error, and
  // returns exit_code.
  int report(Status status, const config::Error* error = nullptr, int exit_code = 1) {
    std::cerr << (error && error->path[0] ? error->path : "$") << ": "
              << (error && error->message[0] ? error->message : status.message) << '\n';
    return exit_code;
  }

  // Drains the composition and then the run context exactly once, on every
  // exit path. The first failure is the result.
  struct ExecutionCleanup {
    Composition& composition;
    RunContextOwner& context;
    bool finished = false;
    Status result = success();
    // What close() saw from the composition and from the run context.
    Status failures[2] = {success(), success()};

    Status close() noexcept {
      if (finished) return result;
      failures[0] = composition.drain();
      if (context.valid()) failures[1] = context.drain();
      result = is_ok(failures[0]) ? failures[1] : failures[0];
      finished = true;
      return result;
    }

    void stop() noexcept { (void)composition.stop(); }

    // An exit path that did not call close() already has its result.
    ~ExecutionCleanup() { static_cast<void>(close()); }
  };

  // Same contract as ExecutionCleanup, for a Session.
  struct SessionCleanup {
    Session& session;
    RunContextOwner& context;
    bool finished = false;
    Status result = success();
    // What close() saw from the Session and from the run context.
    Status failures[2] = {success(), success()};

    Status close() noexcept {
      if (finished) return result;
      failures[0] = session.close();
      if (context.valid()) failures[1] = context.drain();
      result = is_ok(failures[0]) ? failures[1] : failures[0];
      finished = true;
      return result;
    }

    void stop() noexcept { (void)session.stop(); }

    // An exit path that did not call close() already has its result.
    ~SessionCleanup() { static_cast<void>(close()); }
  };

  // After SIGINT or SIGTERM the run is stopped before its last block, so
  // output stages mark their output incomplete, and ends with 130. Stages may
  // refuse the incomplete collection at close; each close error is logged as
  // a consequence of the interrupt and does not change the exit status.
  template <class Cleanup>
  int interrupted(Cleanup& cleanup) {
    cleanup.stop();
    static_cast<void>(cleanup.close());  // close() keeps each failure in failures.
    for (const Status& failure : cleanup.failures)
      if (!is_ok(failure)) std::cerr << "$: after interrupt: " << failure.message << '\n';
    return 130;
  }

  std::string read_file(const std::string& path, std::size_t limit_bytes) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("cannot open configuration file " + path);
    const std::streampos size = file.tellg();
    if (size < 0 || static_cast<std::uint64_t>(size) > limit_bytes)
      throw std::runtime_error("configuration file exceeds input byte limit");

    std::string input(static_cast<std::size_t>(size), '\0');
    file.seekg(0);
    if (!input.empty() && !file.read(input.data(), static_cast<std::streamsize>(input.size())))
      throw std::runtime_error("cannot read configuration file");
    return input;
  }

  // Views of the --set overrides; valid while args lives.
  std::vector<CompositionOverride> composition_overrides(const Arguments& args) {
    std::vector<CompositionOverride> overrides;
    overrides.reserve(args.overrides.size());
    for (const Override& entry : args.overrides)
      overrides.push_back({param_string(entry.path), param_string(entry.value)});
    return overrides;
  }

  // The pipeline YAML to configure and the overrides still to apply to it.
  // `expansion` is the scenario it was expanded from, if any.
  struct PipelineInput {
    std::string yaml;
    std::vector<CompositionOverride> overrides;
    std::unique_ptr<scenario::ScenarioText, decltype(&scenario::destroy_text)> expansion{
        nullptr,
        scenario::destroy_text};

    // An error in the expanded pipeline, pointed at the scenario key it came from.
    config::Error* located(config::Error& error) const {
      if (expansion) scenario::locate(*expansion, error);
      return &error;
    }
  };

  // Reads FILE and expands it when it is a scenario: the overrides then edit
  // the scenario, and the run identity is the expander's default (1, 1, 1).
  // Returns 0 or the exit code of a scenario error.
  int pipeline_input(const Arguments& args, const config::Limits& limits, PipelineInput& input) {
    input.yaml = read_file(args.config_file, limits.max_input_bytes);
    if (!scenario::is_scenario(param_string(input.yaml), limits)) {
      input.overrides = composition_overrides(args);
      return 0;
    }

    std::vector<scenario::ScenarioOverride> overrides;
    overrides.reserve(args.overrides.size());
    for (const Override& entry : args.overrides)
      overrides.push_back({param_string(entry.path), param_string(entry.value)});
    scenario::ScenarioText* expanded = nullptr;
    config::Error error{};
    const Status status = scenario::expand(param_string(input.yaml),
                                           overrides.data(),
                                           overrides.size(),
                                           scenario::RunIdentity{},
                                           expanded,
                                           error,
                                           limits);
    if (!is_ok(status)) return report(status, &error, 2);
    input.expansion.reset(expanded);
    const ParamString text = scenario::text(*input.expansion);
    input.yaml.assign(text.data, text.size);
    input.overrides.clear();
    return 0;
  }

  // Builds the run context from the configured pipeline, as the embedded
  // Simulator does: the identity of the first block (execution.run_id,
  // scenario_id, scene_version), logical device 0, a zero scene frame with no
  // CRS, and clock 1 with phase reference 1 (phase 0) at the first block's
  // epoch. Every block must carry the same identity. Returns 0 or the exit code.
  template <class Facade>
  int build_run_context(const Facade& facade,
                        const config::Limits& limits,
                        RunContextOwner& context,
                        config::Error& error) {
    BlockHeader first{};
    Status status = facade.block_at(0, first);
    if (!is_ok(status)) return report(status, nullptr, 2);
    const std::string document =
        "curf_run_context: {schema: 1}\nrun_id: " + std::to_string(first.run_id) +
        "\ndevice: 0\nscenario_id: " + std::to_string(first.scenario_id) +
        "\nscene_version: " + std::to_string(first.scene_version) +
        "\nframe: {crs: \"\", reference_anchor: [0, 0, 0], recenter_origin: [0, 0, 0]}\n"
        "clocks: [{id: 1, origin_gps_ns: " +
        std::to_string(first.epoch.gps_ns) +
        "}]\nphases: [{id: 1, clock_id: 1, origin_gps_ns: " + std::to_string(first.epoch.gps_ns) +
        ", phase_cycles: 0}]\n";
    status = RunContextOwner::from_yaml(param_string(document), context, error, limits);
    if (!is_ok(status)) return report(status, &error, 2);
    for (std::size_t i = 1; i < facade.block_count(); ++i) {
      BlockHeader header{};
      status = facade.block_at(i, header);
      if (!is_ok(status)) return report(status, nullptr, 2);
      if (header.run_id != first.run_id || header.scenario_id != first.scenario_id ||
          header.scene_version != first.scene_version) {
        std::snprintf(error.path, sizeof(error.path), "$.execution.blocks[%zu]", i);
        std::snprintf(error.message,
                      sizeof(error.message),
                      "block scenario_id %llu, scene_version %llu differ from the first "
                      "block's %llu, %llu: every block of a run has one identity",
                      static_cast<unsigned long long>(header.scenario_id),
                      static_cast<unsigned long long>(header.scene_version),
                      static_cast<unsigned long long>(first.scenario_id),
                      static_cast<unsigned long long>(first.scene_version));
        return report(failure(StatusCode::invalid_argument, "block identity differs"), &error, 2);
      }
    }
    return 0;
  }

  // --expand OUT: write the pipeline config that FILE expands to.
  int write_expansion(const Arguments& args) {
    const config::Limits limits{};
    PipelineInput input;
    if (const int exit_code = pipeline_input(args, limits, input)) return exit_code;
    if (!input.overrides.empty()) throw std::runtime_error("--expand applies --set to scenarios");

    std::ofstream file(args.expand_file, std::ios::binary | std::ios::trunc);
    if (!file || !file.write(input.yaml.data(), static_cast<std::streamsize>(input.yaml.size())))
      throw std::runtime_error("cannot write " + args.expand_file);
    return 0;
  }

  // Loads every --plugin into a Composition or Session; returns 0 or the exit code.
  template <class Facade>
  int load_plugins(Facade& facade, const Arguments& args, config::Error& error) {
    for (const Plugin& plugin : args.plugins) {
      const Status status =
          facade.load_plugin({plugin.path.c_str(),
                              plugin.sha256.empty() ? nullptr : plugin.sha256.c_str(),
                              plugin.override},
                             error);
      if (!is_ok(status)) return report(status, &error);
    }
    return 0;
  }

  const char* kind_name(const RegisteredType& type) {
    return type.kind == RegisteredKind::model ? "model" : "stage";
  }

  void print_output(const BlockHeader& header,
                    ParamString stage,
                    ParamString port,
                    const MessageView& message) {
    std::cout << "{\"run_id\":" << header.run_id << ",\"block_index\":" << header.block_index
              << ",\"output\":"
              << quote(std::string(stage.data, stage.size) + "." +
                       std::string(port.data, port.size))
              << ",\"contract\":[" << message.contract.id << ',' << message.contract.major << ','
              << message.contract.minor << "],\"view_bytes\":" << message.bytes
              << "}\n"
              // One line per block: flush so a pipe reader sees blocks as they finish.
              << std::flush;
  }

  // Handles --list, --json-schema and --describe.
  int introspect(Composition& composition, const Arguments& args) {
    config::Error error{};
    const Registry& registry = composition.registry();
    if (args.action == Arguments::Action::list) {
      std::cout << '[';
      for (std::size_t i = 0; i < registry.size(); ++i) {
        RegisteredType type{};
        const Status status = registry.at(i, type);
        if (!is_ok(status)) return report(status);
        if (i) std::cout << ',';
        std::cout << "{\"name\":" << quote(type.name) << ",\"kind\":" << quote(kind_name(type))
                  << '}';
      }
      std::cout << "]\n";
      return 0;
    }

    if (args.action == Arguments::Action::schema) {
      CompositionText* result = nullptr;
      const Status status = composition_json_schema(registry, result, error);
      const std::unique_ptr<CompositionText, decltype(&destroy_composition_text)> owner(
          result,
          destroy_composition_text);
      if (!is_ok(status)) return report(status, &error);
      const ParamString text = composition_text(*result);
      std::cout.write(text.data, static_cast<std::streamsize>(text.size));
      std::cout << '\n';
      return 0;
    }

    // --describe TYPE: parameter schema plus model interface and slots or stage ports and slots.
    RegisteredType type{};
    Status status = registry.find(args.describe_type.c_str(), type);
    if (!is_ok(status)) return report(status, nullptr, 2);
    config::Text* result = nullptr;
    status = config::describe(*type.schema, result, error);
    const std::unique_ptr<config::Text, decltype(&config::destroy_text)> owner(
        result,
        config::destroy_text);
    if (!is_ok(status)) return report(status, &error);

    std::cout << "{\"name\":" << quote(type.name) << ",\"kind\":" << quote(kind_name(type))
              << ",\"params\":";
    const ParamString text = config::text(*result);
    std::cout.write(text.data, static_cast<std::streamsize>(text.size));
    // Model slots of a stage or of a model that binds other models.
    const auto print_slots = [](const ModelSlotInfo* slots, std::int32_t count) {
      std::cout << ",\"models\":[";
      for (std::int32_t i = 0; i < count; ++i) {
        if (i) std::cout << ',';
        const ModelSlotInfo& slot = slots[i];
        std::cout << "{\"name\":" << quote(slot.name)
                  << ",\"interface\":" << quote(slot.interface_id)
                  << ",\"major\":" << slot.interface_major << ",\"minor\":" << slot.interface_minor
                  << ",\"required_capabilities\":" << slot.required_capabilities
                  << ",\"optional\":" << (slot.optional ? "true" : "false")
                  << ",\"repeated\":" << (slot.repeated ? "true" : "false") << '}';
      }
      std::cout << ']';
    };
    if (type.model) {
      std::cout << R"(,"interface":{"id":)" << quote(type.model->info.interface_id)
                << ",\"major\":" << type.model->info.interface_major
                << ",\"minor\":" << type.model->info.interface_minor
                << ",\"capabilities\":" << type.model->info.capabilities << '}';
      print_slots(type.model->models, type.model->model_count);
    }
    if (type.stage) {
      using PortList = std::pair<const PortInfo*, std::int32_t>;
      for (const std::pair<const char*, PortList>& direction :
           {std::pair{"inputs", PortList{type.stage->info.inputs, type.stage->info.input_count}},
            std::pair{"outputs",
                      PortList{type.stage->info.outputs, type.stage->info.output_count}}}) {
        std::cout << ',' << quote(direction.first) << ":[";
        for (std::int32_t i = 0; i < direction.second.second; ++i) {
          if (i) std::cout << ',';
          const PortInfo& port = direction.second.first[i];
          std::cout << "{\"name\":" << quote(port.name) << ",\"contract\":[" << port.contract.id
                    << ',' << port.contract.major << ',' << port.contract.minor
                    << "],\"optional\":" << (port.optional ? "true" : "false") << '}';
        }
        std::cout << ']';
      }
      print_slots(type.stage->info.models, type.stage->info.model_count);
    }
    std::cout << "}\n";
    return 0;
  }

  // Reports a failed --memory-plan report. After a successful preparation the
  // only unsupported case is a pipeline without a memory plan.
  int report_plan_failure(Status status) {
    if (status.code != StatusCode::not_supported) return report(status);
    config::Error error{};
    std::snprintf(error.path, sizeof(error.path), "$.execution.memory_plan");
    std::snprintf(error.message,
                  sizeof(error.message),
                  "--memory-plan needs execution.memory_plan in the pipeline config");
    return report(status, &error);
  }

  // Writes the prepared memory plan, per-participant contributions and the
  // authored-to-selected block window mapping as one JSON line on stderr.
  template <class Facade>
  Status emit_memory_plan(const Facade& facade) {
    PlanReport plan{};
    Status status = facade.plan_report(plan);
    if (!is_ok(status)) return status;
    std::cerr << R"({"memory_plan":{"windows":)" << plan.shape.windows
              << ",\"transmissions\":" << plan.shape.transmissions << ",\"slots\":" << plan.slots
              << ",\"completed_queue_depth\":" << plan.completed_queue_depth
              << ",\"host_queue_depth\":" << plan.host_queue_depth
              << ",\"host_queue_bytes\":" << plan.host_queue_bytes
              << ",\"device_budget\":" << plan.device_budget
              << ",\"device_required\":" << plan.device_required
              << ",\"pinned_budget\":" << plan.pinned_budget
              << ",\"pinned_required\":" << plan.pinned_required
              << ",\"host_budget\":" << plan.host_budget
              << ",\"host_required\":" << plan.host_required
              << ",\"total_host_budget\":" << plan.total_host_budget
              << ",\"total_host_required\":" << plan.total_host_required
              << ",\"device_reserved\":" << plan.device_reserved
              << ",\"pinned_reserved\":" << plan.pinned_reserved
              << ",\"host_reserved\":" << plan.host_reserved
              << ",\"failure_resource\":" << static_cast<unsigned>(plan.failure_resource)
              << ",\"shortfall\":" << plan.shortfall << ",\"largest_node\":" << plan.largest_node
              << ",\"largest_model\":" << plan.largest_model
              << ",\"shared_memory_required\":" << plan.shared_memory_required
              << ",\"integrated_memory\":" << (plan.integrated_memory ? "true" : "false")
              << ",\"below_efficiency_floor\":" << (plan.below_efficiency_floor ? "true" : "false")
              << ",\"contributions\":[";

    for (std::size_t i = 0; i < facade.plan_contribution_count(); ++i) {
      PlanContribution row{};
      status = facade.plan_contribution(i, row);
      if (!is_ok(status)) return status;
      if (i) std::cerr << ',';
      std::cerr << "{\"node\":";
      if (row.node == kNoPlanParticipant)
        std::cerr << "null";
      else
        std::cerr << row.node;
      std::cerr << ",\"model\":";
      if (row.model == kNoPlanParticipant)
        std::cerr << "null";
      else
        std::cerr << row.model;
      std::cerr << ",\"resident_device\":" << row.resident_device
                << ",\"resident_pinned\":" << row.resident_pinned
                << ",\"resident_host\":" << row.resident_host
                << ",\"selected_private_device\":" << row.selected_private_device
                << ",\"selected_private_pinned\":" << row.selected_private_pinned
                << ",\"selected_private_host\":" << row.selected_private_host
                << ",\"slot_device\":" << row.slot_device << ",\"slot_pinned\":" << row.slot_pinned
                << ",\"slot_host\":" << row.slot_host << ",\"scratch_min\":" << row.scratch_min
                << ",\"scratch_chosen\":" << row.scratch_chosen
                << ",\"persistent\":" << row.persistent
                << ",\"scratch_leases\":" << row.scratch_leases << ",\"scratch_policy\":"
                << quote(row.policy == ScratchPolicy::per_slot ? "per_slot" : "shared_serialized")
                << '}';
    }

    // Merge the two block lists by window range and print each overlap.
    std::cerr << "],\"window_mapping\":[";
    std::size_t authored_index = 0;
    std::size_t selected_index = 0;
    bool first = true;
    while (authored_index < facade.authored_block_count() &&
           selected_index < facade.block_count()) {
      BlockHeader authored{};
      BlockHeader selected{};
      status = facade.authored_block_at(authored_index, authored);
      if (is_ok(status)) status = facade.block_at(selected_index, selected);
      if (!is_ok(status)) return status;
      const std::int64_t begin = std::max(authored.window_begin, selected.window_begin);
      const std::int64_t authored_end = authored.window_begin + authored.window_count;
      const std::int64_t selected_end = selected.window_begin + selected.window_count;
      const std::int64_t end = std::min(authored_end, selected_end);
      if (begin < end) {
        if (!std::exchange(first, false)) std::cerr << ',';
        std::cerr << "{\"authored_block_index\":" << authored.block_index
                  << ",\"selected_block_index\":" << selected.block_index
                  << ",\"first_window\":" << begin << ",\"window_count\":" << end - begin << '}';
      }
      if (authored_end <= selected_end) ++authored_index;
      if (selected_end <= authored_end) ++selected_index;
    }
    std::cerr << "]}}\n";
    return success();
  }

  template <class Facade>
  Status emit_graph_stats(const Facade& facade) {
    GraphStats stats;
    const Status status = facade.graph_stats(stats);
    if (!is_ok(status)) return status;
    std::cerr << R"({"graph_stats":{"warm_calls":)" << stats.warm_calls
              << ",\"capture_attempts\":" << stats.capture_attempts
              << ",\"captures\":" << stats.captures
              << ",\"instantiations\":" << stats.instantiations
              << ",\"update_attempts\":" << stats.update_attempts
              << ",\"updates\":" << stats.updates << ",\"launches\":" << stats.launches
              << ",\"evictions\":" << stats.evictions
              << ",\"cached_graphs\":" << stats.cached_graphs
              << ",\"cached_nodes\":" << stats.cached_nodes << "}}\n";
    return success();
  }

  // Print every published output of one completed block.
  Status print_frame_outputs(Session& session,
                             const CompletedBlock& frame,
                             const BlockHeader& header) {
    for (std::size_t i = 0; i < session.output_count(); ++i) {
      ParamString stage{};
      ParamString port{};
      Status status = session.output_at(i, stage, port);
      if (!is_ok(status)) return status;
      std::size_t node = 0;
      std::size_t output = 0;
      status = session.output_endpoint(stage, port, node, output);
      if (!is_ok(status)) return status;
      // A stage may leave an output unpublished for a block; skip it.
      if (!frame.published(node, output)) continue;
      OutputLease lease;
      status = frame.output(node, output, lease);
      if (!is_ok(status)) return status;
      print_output(header, stage, port, lease.view());
    }
    return success();
  }

  // --overlap: push blocks into a Session until it applies back pressure, step
  // it, and print completed blocks in admission order.
  int run_overlap(const Arguments& args) {
    RunContextOwner context;
    ComposerOptions options{};
    options.loader.installed_directory =
        args.plugin_directory.empty() ? nullptr : args.plugin_directory.c_str();
    options.loader.use_environment_path = args.use_environment_path;
    Session session(options);
    if (session.failure_origin() != CompositionFailureOrigin::none)
      return report(failure(StatusCode::internal, "Session construction failed"));
    config::Error error{};
    if (const int exit_code = load_plugins(session, args, error)) return exit_code;

    PipelineInput input;
    if (const int exit_code = pipeline_input(args, options.config, input)) return exit_code;
    Status status = session.configure_yaml(param_string(input.yaml),
                                           input.overrides.data(),
                                           input.overrides.size(),
                                           error);
    if (!is_ok(status))
      return report(status,
                    input.located(error),
                    session.failure_origin() == CompositionFailureOrigin::configuration ? 2 : 1);
    if (const int exit_code = build_run_context(session, options.config, context, error))
      return exit_code;
    if (args.action == Arguments::Action::validate) {
      status = session.check(error);
      if (!is_ok(status))
        return report(status,
                      input.located(error),
                      session.failure_origin() == CompositionFailureOrigin::configuration ? 2 : 1);
      std::cout << "{\"valid\":true}\n";
      return 0;
    }

    SessionCleanup cleanup{session, context};
    RunContext run_context{};
    status = context.context(run_context);
    if (is_ok(status)) status = session.prepare(run_context, context.owner(), error);
    if (!is_ok(status)) {
      if (args.memory_plan) (void)emit_memory_plan(session);
      return report(status, input.located(error));
    }
    if (args.memory_plan) {
      status = emit_memory_plan(session);
      if (!is_ok(status)) return report_plan_failure(status);
    }

    const std::size_t block_count = session.block_count();
    std::size_t next = 0;
    std::size_t completed = 0;
    std::chrono::steady_clock::time_point last_progress = std::chrono::steady_clock::now();
    const auto fail_run = [&](Status fault) {
      const Status completion = cleanup.close();
      // A completed frame may still be held here, so its work_limit from close()
      // must not replace the error being reported.
      return report(is_ok(completion) || completion.code == StatusCode::work_limit ? fault
                                                                                   : completion);
    };
    while (completed < block_count && !cancelled) {
      while (next < block_count && !cancelled) {
        BlockHeader header{};
        status = session.block_at(next, header);
        if (!is_ok(status)) return fail_run(status);
        const StepResult result = session.push(header);
        if (result.state == StepState::accepted) {
          ++next;
          last_progress = std::chrono::steady_clock::now();
        } else if (result.state == StepState::back_pressure)
          break;
        else
          return fail_run(
              result.state == StepState::failed
                  ? result.status
                  : failure(StatusCode::internal, "Session did not report its admission result"));
      }

      const StepResult result = session.step();
      if (result.state == StepState::failed) return fail_run(result.status);
      for (;;) {
        CompletedBlock frame;
        status = session.pull(frame);
        if (status.code == StatusCode::work_limit) break;
        if (!is_ok(status)) return fail_run(status);
        if (frame.sequence() != completed)
          return fail_run(failure(StatusCode::internal, "completed admission order differs"));
        const BlockHeader header = frame.header();
        status = print_frame_outputs(session, frame, header);
        if (!is_ok(status)) return fail_run(status);
        frame.reset();
        ++completed;
        last_progress = std::chrono::steady_clock::now();
      }
      if (completed == block_count || cancelled) break;

      const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
      std::chrono::steady_clock::time_point due;
      const Status deadline = session.next_deadline(due);
      if (!is_ok(deadline) && deadline.code != StatusCode::work_limit) return fail_run(deadline);
      if (now - last_progress > std::chrono::minutes(5) && (!is_ok(deadline) || now >= due))
        return fail_run(failure(StatusCode::work_limit, "Session polling deadline exceeded"));
      // Sleep at most 1 ms so completions and cancellation are still handled
      // while a later block's release time is pending.
      const std::chrono::steady_clock::time_point wake = now + std::chrono::milliseconds(1);
      std::this_thread::sleep_until(is_ok(deadline) && due > now ? std::min(wake, due) : wake);
    }

    if (args.graph_stats) {
      status = emit_graph_stats(session);
      if (!is_ok(status)) return fail_run(status);
    }
    if (cancelled) return interrupted(cleanup);
    status = cleanup.close();
    if (!is_ok(status)) return report(status);
    return 0;
  }

  // Runs or validates one block at a time with a Composition, or introspects.
  int run(const Arguments& args) {
    if (args.overlap) return run_overlap(args);
    RunContextOwner context;
    ComposerOptions options{};
    options.loader.installed_directory =
        args.plugin_directory.empty() ? nullptr : args.plugin_directory.c_str();
    options.loader.use_environment_path = args.use_environment_path;
    Composition composition(options);
    if (composition.failure_origin() != CompositionFailureOrigin::none)
      return report(failure(StatusCode::internal, "composition construction failed"));
    config::Error error{};
    if (const int exit_code = load_plugins(composition, args, error)) return exit_code;
    if (args.action != Arguments::Action::run && args.action != Arguments::Action::validate)
      return introspect(composition, args);

    PipelineInput input;
    if (const int exit_code = pipeline_input(args, options.config, input)) return exit_code;
    Status status = composition.configure_yaml(param_string(input.yaml),
                                               input.overrides.data(),
                                               input.overrides.size(),
                                               error);
    if (!is_ok(status))
      return report(
          status,
          input.located(error),
          composition.failure_origin() == CompositionFailureOrigin::configuration ? 2 : 1);
    if (const int exit_code = build_run_context(composition, options.config, context, error))
      return exit_code;
    if (args.action == Arguments::Action::validate) {
      status = composition.check(error);
      if (!is_ok(status))
        return report(
            status,
            input.located(error),
            composition.failure_origin() == CompositionFailureOrigin::configuration ? 2 : 1);
      std::cout << "{\"valid\":true}\n";
      return 0;
    }

    // Declared after the Composition so it is destroyed first, on every exit
    // path, while the context's stream handles are still live.
    ExecutionCleanup cleanup{composition, context};
    RunContext run_context{};
    status = context.context(run_context);
    if (is_ok(status)) status = composition.prepare(run_context, context.owner(), error);
    if (!is_ok(status)) {
      if (args.memory_plan) (void)emit_memory_plan(composition);
      return report(status, input.located(error));
    }
    if (args.memory_plan) {
      status = emit_memory_plan(composition);
      if (!is_ok(status)) return report_plan_failure(status);
    }

    for (std::size_t i = 0; i < composition.block_count() && !cancelled; ++i) {
      BlockHeader header{};
      status = composition.block_at(i, header);
      if (!is_ok(status)) return report(status);
      StepResult result = composition.step(header);
      const std::chrono::steady_clock::time_point deadline =
          std::chrono::steady_clock::now() + std::chrono::minutes(5);
      while (result.state != StepState::completed && result.state != StepState::failed &&
             !cancelled) {
        if (std::chrono::steady_clock::now() > deadline) {
          const Status completion = cleanup.close();
          return report(is_ok(completion)
                            ? failure(StatusCode::work_limit, "block polling deadline exceeded")
                            : completion);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        result = composition.poll();
      }
      if (result.state == StepState::failed) {
        const Status completion = cleanup.close();
        return report(is_ok(completion) ? result.status : completion);
      }
      if (cancelled) break;

      for (std::size_t output_index = 0; output_index < composition.output_count();
           ++output_index) {
        ParamString stage{};
        ParamString port{};
        status = composition.output_at(output_index, stage, port);
        if (!is_ok(status)) return report(status);
        if (!composition.published(stage, port)) continue;
        OutputLease lease;
        status = composition.output(stage, port, lease);
        if (!is_ok(status)) {
          // The output failure is the result; close() only drains first.
          static_cast<void>(cleanup.close());
          return report(status);
        }
        print_output(header, stage, port, lease.view());
      }
    }

    if (args.graph_stats) {
      status = emit_graph_stats(composition);
      if (!is_ok(status)) return report(status);
    }
    if (cancelled) return interrupted(cleanup);
    status = cleanup.close();
    if (!is_ok(status)) return report(status);
    return 0;
  }
}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, cancel);
  std::signal(SIGTERM, cancel);
  try {
    const Arguments args = arguments(argc, argv);
    if (args.action == Arguments::Action::help) {
      help();
      return 0;
    }
    if (args.action == Arguments::Action::expand) return write_expansion(args);
    return run(args);
  } catch (const std::exception& error) {
    std::cerr << "$: " << error.what() << '\n';
    return 2;
  }
}
