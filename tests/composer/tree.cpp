// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Composition::configure from a pipeline tree, with the fixture plug-in.
 *
 * The fixture pipeline of public.cpp runs three times: configured from its
 * YAML text, from the tree that config::parse_yaml_tree reads from the same
 * text with plain SI numbers, and from a ParamTree built in code and destroyed
 * before prepare. Every block header and every leased output's bytes must be
 * identical. Then the tree path's refusals: quantity strings and `{value,
 * unit}` maps where a number is expected, duplicate keys, nonfinite reals,
 * a missing or unsupported schema, unknown keys, a second configuration from
 * either entry, and closing after a failure, each with its StatusCode, error
 * path and failure origin; a failed configuration never reaches a factory.
 *
 * Usage: curf_composer_tree_test PLUGIN LOG
 */
#include <cuda_runtime_api.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <curf/simulator/config/tree.hpp>
#include <curf/simulator/runtime/composer.hpp>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
  using namespace curf;

  void require(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
  }
  ParamString view(const std::string& text) { return {text.data(), text.size()}; }
  std::string read(const std::string& path) {
    std::ifstream file(path);
    std::ostringstream out;
    out << file.rdbuf();
    return out.str();
  }
  std::string escape(const std::string& value) {
    std::string out = "\"";
    for (const char c : value) {
      if (c == '"' || c == '\\') out += '\\';
      out += c;
    }
    return out + '"';
  }
  // The fixture pipeline of public.cpp, with `delay` as authored.
  std::string configuration(const std::string& plugin,
                            const std::string& log,
                            const std::string& delay) {
    const std::string tensors = "{data: {dtype: c64, shape: [1, 1, 4]}}";
    const std::string outputs = "capacity: {outputs: {signal: {tensors: " + tensors + "}}}";
    const std::string models = "models: {primary: shared, secondary: shared}";
    return "curf: {schema: 1}\nplugins: [{path: " + escape(plugin) +
           "}]\n"
           "models:\n  shared: {type: fixture.model, params: {log: " +
           escape(log) + ", delay: " + delay +
           "}}\n"
           "stages:\n"
           "  host: {type: fixture.host, params: {log: " +
           escape(log) + "}, capacity: {host_copies: {signal: " + tensors +
           "}}}\n"
           "  left: {type: fixture.consumer, " +
           models + ", params: {log: " + escape(log) + "}, stream: 1, " + outputs +
           "}\n"
           "  right: {type: fixture.consumer, " +
           models + ", params: {log: " + escape(log) + "}, stream: 2, " + outputs +
           "}\n"
           "  source: {type: fixture.producer, " +
           models + ", params: {log: " + escape(log) + "}, " + outputs +
           "}\n"
           "flows: [[source.signal, left.signal], [source.signal, right.signal], [left.signal, "
           "host.signal]]\n"
           "execution: {run_id: 12, stream_capacity: 3, device_budget_bytes: 8192, "
           "pinned_budget_bytes: 8192, host_budget_bytes: 8192, blocks: [{block_index: 41, "
           "window_begin: 8, window_count: 1, epoch_gps_ns: 12345}, {block_index: 42, "
           "window_begin: 9, window_count: 1, epoch_gps_ns: 12346}], outputs: "
           "[left.signal, right.signal]}\n";
  }

  // An object tree from key/value pairs, in order.
  ParamTree object(std::initializer_list<std::pair<std::string_view, ParamTree>> entries) {
    ParamTree result = ParamTree::object();
    for (const auto& [key, value] : entries) result.set(key, value);
    return result;
  }

  // The same pipeline as configuration(plugin, log, "1.0e-6"), built in code.
  ParamTree tree(const std::string& plugin, const std::string& log) {
    const ParamTree tensors =
        object({{"data", object({{"dtype", "c64"}, {"shape", ParamTree::list({1, 1, 4})}})}});
    const ParamTree outputs =
        object({{"outputs", object({{"signal", object({{"tensors", tensors}})}})}});
    const ParamTree models = object({{"primary", "shared"}, {"secondary", "shared"}});
    const ParamTree params = object({{"log", log}});
    const auto block = [](std::int64_t index, std::int64_t begin, std::int64_t epoch) {
      return object({{"block_index", index},
                     {"window_begin", begin},
                     {"window_count", 1},
                     {"epoch_gps_ns", epoch}});
    };
    return object(
        {{"curf", object({{"schema", 1}})},
         {"plugins", ParamTree::list({object({{"path", plugin}})})},
         {"models",
          object({{"shared",
                   object({{"type", "fixture.model"},
                           {"params", object({{"log", log}, {"delay", 1.0e-6}})}})}})},
         {"stages",
          object(
              {{"host",
                object({{"type", "fixture.host"},
                        {"params", params},
                        {"capacity", object({{"host_copies", object({{"signal", tensors}})}})}})},
               {"left",
                object({{"type", "fixture.consumer"},
                        {"models", models},
                        {"params", params},
                        {"stream", 1},
                        {"capacity", outputs}})},
               {"right",
                object({{"type", "fixture.consumer"},
                        {"models", models},
                        {"params", params},
                        {"stream", 2},
                        {"capacity", outputs}})},
               {"source",
                object({{"type", "fixture.producer"},
                        {"models", models},
                        {"params", params},
                        {"capacity", outputs}})}})},
         {"flows",
          ParamTree::list({ParamTree::list({"source.signal", "left.signal"}),
                           ParamTree::list({"source.signal", "right.signal"}),
                           ParamTree::list({"left.signal", "host.signal"})})},
         {"execution",
          object({{"run_id", 12},
                  {"stream_capacity", 3},
                  {"device_budget_bytes", 8192},
                  {"pinned_budget_bytes", 8192},
                  {"host_budget_bytes", 8192},
                  {"blocks", ParamTree::list({block(41, 8, 12345), block(42, 9, 12346)})},
                  {"outputs", ParamTree::list({"left.signal", "right.signal"})}})}});
  }

  // A parse_yaml_tree document, released with the holder.
  struct Parsed {
    config::Document* document = nullptr;
    explicit Parsed(const std::string& text) {
      config::Error error{};
      require(is_ok(config::parse_yaml_tree(view(text), document, error)),
              std::string("parse_yaml_tree: ") + error.path + ": " + error.message);
    }
    ~Parsed() { config::destroy_document(document); }
    Parsed(const Parsed&) = delete;
    Parsed& operator=(const Parsed&) = delete;
    const Params& root() const { return config::params(*document); }
  };

  // Every block's header and the bytes of each listed output, in block order.
  struct Run {
    std::vector<BlockHeader> headers;
    std::vector<std::vector<unsigned char>> outputs;
  };

  void compare(const Run& expected, const Run& actual, const char* label) {
    require(expected.headers.size() == actual.headers.size() &&
                expected.outputs.size() == actual.outputs.size() && !actual.outputs.empty(),
            std::string(label) + ": block or output count differs");
    for (std::size_t i = 0; i < expected.headers.size(); ++i)
      require(std::memcmp(&expected.headers[i], &actual.headers[i], sizeof(BlockHeader)) == 0,
              std::string(label) + ": block header differs");
    for (std::size_t i = 0; i < expected.outputs.size(); ++i)
      require(expected.outputs[i] == actual.outputs[i],
              std::string(label) + ": output bytes differ");
  }

  // Prepare a configured composition and run every block, collecting the
  // SignalBlock POD and its device samples of every listed output.
  Run run(Composition& composition) {
    config::Error error{};
    require(is_ok(composition.prepare(error)),
            std::string("prepare: ") + error.path + ": " + error.message);
    Run result;
    for (std::size_t i = 0; i < composition.block_count(); ++i) {
      BlockHeader header{};
      require(is_ok(composition.block_at(i, header)), "block header lookup failed");
      result.headers.push_back(header);
      StepResult step = composition.step(header);
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
      while (step.state != StepState::completed && step.state != StepState::failed) {
        require(std::chrono::steady_clock::now() < deadline, "one-slot pipeline timed out");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        step = composition.poll();
      }
      require(step.state == StepState::completed, "pipeline execution failed");
      for (std::size_t o = 0; o < composition.output_count(); ++o) {
        ParamString stage{}, port{};
        require(is_ok(composition.output_at(o, stage, port)), "output lookup failed");
        OutputLease lease;
        require(is_ok(composition.output(stage, port, lease)), "output lease failed");
        const auto& block = *static_cast<const SignalBlock*>(lease.view().data);
        std::vector<unsigned char> bytes(sizeof(SignalBlock::header) + 4 * sizeof(c64));
        std::memcpy(bytes.data(), &block.header, sizeof(block.header));
        require(cudaDeviceSynchronize() == cudaSuccess &&
                    cudaMemcpy(bytes.data() + sizeof(block.header),
                               block.data.data,
                               4 * sizeof(c64),
                               cudaMemcpyDeviceToHost) == cudaSuccess,
                "output copy failed");
        result.outputs.push_back(std::move(bytes));
      }
    }
    require(is_ok(composition.drain()), "drain failed");
    return result;
  }

  void configured(Status status, const config::Error& error, const char* label) {
    require(is_ok(status), std::string(label) + ": " + error.path + ": " + error.message);
  }

  void equivalence(const std::string& plugin, const std::string& log) {
    Run text;
    {
      Composition composition;
      config::Error error{};
      const std::string yaml = configuration(plugin, log, "1 us");
      configured(composition.configure_yaml(view(yaml), nullptr, 0, error), error, "text");
      text = run(composition);
    }
    for (const auto value : {1, 2}) {
      const auto expected = static_cast<float>((7 + 41 + value - 1) * 3);
      c64 sample{};
      std::memcpy(&sample,
                  text.outputs[(value - 1) * 2 + 1].data() + sizeof(SignalBlockHeader),
                  sizeof(sample));
      require(sample == c64(expected, -expected), "text run produced unexpected samples");
    }

    {
      Composition composition;
      config::Error error{};
      {
        const Parsed parsed(configuration(plugin, log, "1.0e-6"));
        configured(composition.configure(parsed.root(), error), error, "parsed tree");
        require(composition.failure_origin() == CompositionFailureOrigin::none,
                "a configured tree kept a failure origin");
      }
      compare(text, run(composition), "parsed tree");
    }
    {
      Composition composition;
      config::Error error{};
      {
        // The tree is destroyed before prepare: configure must not borrow it.
        const ParamTree pipeline = tree(plugin, log);
        configured(composition.configure(pipeline.view(), error), error, "built tree");
      }
      require(composition.block_count() == 2 && composition.authored_block_count() == 2 &&
                  composition.output_count() == 2,
              "built tree block or output counts differ");
      compare(text, run(composition), "built tree");
    }
    {
      // Negative control: another multiplier on `right` changes its samples.
      Composition composition;
      config::Error error{};
      ParamTree pipeline = tree(plugin, log);
      pipeline.find("stages")->find("right")->find("params")->set("multiplier", 4);
      configured(composition.configure(pipeline.view(), error), error, "control tree");
      const Run control = run(composition);
      require(control.outputs.size() == text.outputs.size() && control.outputs != text.outputs,
              "the comparison does not see a changed stage parameter");
    }
  }

  // A tree refusal: exact StatusCode, exact path and origin; no factory runs,
  // and the owner is closed afterwards.
  void refused(const Params& pipeline,
               StatusCode code,
               const std::string& path,
               const std::string& log,
               CompositionFailureOrigin origin = CompositionFailureOrigin::configuration) {
    const std::string before = read(log);
    Composition composition;
    config::Error error{};
    const Status status = composition.configure(pipeline, error);
    if (status.code != code || path != error.path || composition.failure_origin() != origin)
      throw std::runtime_error(
          "tree refusal differs; expected " + path + " code " +
          std::to_string(static_cast<int>(code)) + ", got " + error.path + " code " +
          std::to_string(static_cast<int>(status.code)) + " origin " +
          std::to_string(static_cast<int>(composition.failure_origin())) + ": " + error.message);
    if (origin == CompositionFailureOrigin::configuration)
      require(read(log) == before, "a refused tree reached a factory at " + path);
    // Any failure closes the owner.
    const Status again = composition.configure(pipeline, error);
    require(again.code == StatusCode::invalid_argument &&
                composition.failure_origin() == CompositionFailureOrigin::internal &&
                composition.block_count() == 0,
            "a failed configure did not close the owner at " + path);
  }

  void refusals(const std::string& plugin, const std::string& log) {
    const ParamTree good = tree(plugin, log);
    const auto edited = [&](auto&& edit) {
      ParamTree copy = good;
      edit(copy);
      return copy;
    };
    const auto model_params = [](ParamTree& root) -> ParamTree& {
      return *root.find("models")->find("shared")->find("params");
    };
    const auto stage_params = [](ParamTree& root) -> ParamTree& {
      return *root.find("stages")->find("source")->find("params");
    };
    const ParamTree quantity = object({{"value", 1}, {"unit", "us"}});

    // A quantity where a number is expected, in a model's and a stage's params.
    refused(edited([&](ParamTree& root) { model_params(root).set("delay", "1 us"); }).view(),
            StatusCode::invalid_argument,
            "$.models.shared.params.delay",
            log);
    refused(edited([&](ParamTree& root) { model_params(root).set("delay", quantity); }).view(),
            StatusCode::invalid_argument,
            "$.models.shared.params.delay",
            log);
    refused(edited([&](ParamTree& root) { stage_params(root).set("delay", "1 us"); }).view(),
            StatusCode::invalid_argument,
            "$.stages.source.params.delay",
            log);
    refused(edited([&](ParamTree& root) { stage_params(root).set("delay", quantity); }).view(),
            StatusCode::invalid_argument,
            "$.stages.source.params.delay",
            log);
    // A value outside the schema's range, and an unknown parameter.
    refused(edited([&](ParamTree& root) { model_params(root).set("delay", 2.0); }).view(),
            StatusCode::invalid_argument,
            "$.models.shared.params.delay",
            log);
    refused(edited([&](ParamTree& root) { stage_params(root).set("bogus", 1); }).view(),
            StatusCode::invalid_argument,
            "$.stages.source.params.bogus",
            log);
    // A nonfinite real anywhere in the tree.
    refused(edited([&](ParamTree& root) {
              model_params(root).set("delay", std::numeric_limits<double>::infinity());
            }).view(),
            StatusCode::invalid_argument,
            "$.models.shared.params.delay",
            log);
    refused(
        edited([&](ParamTree& root) { root.find("execution")->set("extra", std::nan("")); }).view(),
        StatusCode::invalid_argument,
        "$.execution.extra",
        log);
    // Missing, unsupported or mistyped schema, and unknown keys.
    refused(edited([&](ParamTree& root) { root.set("curf", ParamTree::object()); }).view(),
            StatusCode::invalid_argument,
            "$.curf.schema",
            log);
    {
      ParamTree root = ParamTree::object();
      for (const auto& [key, value] : good.entries())
        if (key != "curf") root.set(key, value);
      refused(root.view(), StatusCode::invalid_argument, "$.curf", log);
    }
    refused(edited([&](ParamTree& root) { root.set("curf", object({{"schema", 2}})); }).view(),
            StatusCode::not_supported,
            "$.curf.schema",
            log);
    refused(edited([&](ParamTree& root) { root.set("curf", object({{"schema", "1"}})); }).view(),
            StatusCode::invalid_argument,
            "$.curf.schema",
            log);
    refused(edited([&](ParamTree& root) { root.set("unknown", 1); }).view(),
            StatusCode::invalid_argument,
            "$.unknown",
            log);
    refused(ParamTree(1).view(), StatusCode::invalid_argument, "$", log);
    // An unknown model reference and a malformed flow keep their YAML paths.
    refused(edited([&](ParamTree& root) {
              root.find("stages")->find("left")->find("models")->set("primary", "missing");
            }).view(),
            StatusCode::invalid_argument,
            "$.stages.left.models.primary",
            log);
    // A duplicate key, which ParamTree cannot hold: append a second
    // `curf` entry to the root's borrowed view.
    {
      const Params root = good.view();
      std::vector<ParamEntry> entries(root.value.object.data,
                                      root.value.object.data + root.value.object.size);
      entries.push_back(entries.front());
      Params duplicate{ParamKind::object, {.object = {entries.data(), entries.size()}}};
      refused(duplicate, StatusCode::invalid_argument, "$.curf", log);
    }
    // A tree beyond the configured node limit.
    {
      ComposerOptions options;
      options.config.max_nodes = 8;
      Composition composition(options);
      config::Error error{};
      require(composition.configure(good.view(), error).code == StatusCode::work_limit &&
                  composition.failure_origin() == CompositionFailureOrigin::configuration,
              "a tree beyond max_nodes was not a configuration work_limit");
    }
    // A factory refusal keeps its StatusCode and the factory origin.
    refused(edited([&](ParamTree& root) {
              model_params(root).set("factory_invalid_argument", true);
            }).view(),
            StatusCode::invalid_argument,
            "$.models.shared",
            log,
            CompositionFailureOrigin::factory);
    // A plug-in that cannot be loaded reports the plug-in origin.
    refused(edited([&](ParamTree& root) {
              root.set("plugins", ParamTree::list({object({{"path", plugin + ".missing"}})}));
            }).view(),
            StatusCode::io_error,
            "$.plugins[0]",
            log,
            CompositionFailureOrigin::plugin);
  }

  // One owner accepts one configuration, whichever entry made it.
  void lifecycle(const std::string& plugin, const std::string& log) {
    const ParamTree pipeline = tree(plugin, log);
    const std::string yaml = configuration(plugin, log, "1 us");
    {
      Composition composition;
      config::Error error{};
      configured(composition.configure(pipeline.view(), error), error, "first tree");
      require(composition.configure(pipeline.view(), error).code == StatusCode::invalid_argument &&
                  std::string(error.path) == "$" &&
                  composition.failure_origin() == CompositionFailureOrigin::internal,
              "a second configure was accepted");
      require(composition.block_count() == 0, "a refused second configure kept the owner open");
    }
    {
      Composition composition;
      config::Error error{};
      configured(composition.configure(pipeline.view(), error), error, "tree before YAML");
      require(composition.configure_yaml(view(yaml), nullptr, 0, error).code ==
                      StatusCode::invalid_argument &&
                  composition.failure_origin() == CompositionFailureOrigin::internal,
              "configure_yaml after configure was accepted");
    }
    {
      Composition composition;
      config::Error error{};
      configured(composition.configure_yaml(view(yaml), nullptr, 0, error), error, "YAML first");
      require(composition.configure(pipeline.view(), error).code == StatusCode::invalid_argument &&
                  composition.failure_origin() == CompositionFailureOrigin::internal,
              "configure after configure_yaml was accepted");
    }
    {
      // A configured tree also serves check, which then closes the owner.
      Composition composition;
      config::Error error{};
      configured(composition.configure(pipeline.view(), error), error, "check tree");
      require(is_ok(composition.check(error)), "check after configure failed");
      require(!is_ok(composition.prepare(error)), "prepare after check was accepted");
    }
    {
      // load_plugin before configure, with a tree that lists no plug-ins.
      Composition composition;
      config::Error error{};
      const std::uint64_t before = config::detail::yaml_use_count();
      require(is_ok(composition.load_plugin({plugin.c_str()}, error)), "load_plugin failed");
      const std::uint64_t loaded = config::detail::yaml_use_count();
      ParamTree root = pipeline;
      ParamTree without = ParamTree::object();
      for (const auto& [key, value] : root.entries())
        if (key != "plugins") without.set(key, value);
      configured(composition.configure(without.view(), error), error, "tree after load_plugin");
      require(config::detail::yaml_use_count() == loaded,
              "configure from a tree performed YAML work");
      std::printf("load_plugin YAML uses: %llu\n",
                  static_cast<unsigned long long>(loaded - before));
      require(loaded == before, "load_plugin performed YAML work");
      static_cast<void>(run(composition));
    }
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 3, "usage: curf_composer_tree_test PLUGIN LOG");
    const std::string plugin = argv[1], log = argv[2];
    std::ofstream(log, std::ios::trunc).close();
    equivalence(plugin, log);
    refusals(plugin, log);
    lifecycle(plugin, log);
    std::puts("composer tree configuration passed");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
}
