// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <curf/simulator/runtime/composer.hpp>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
  using namespace curf;
  void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
  }
  ParamString view(const std::string& text) { return {text.data(), text.size()}; }
  std::string escape(const std::string& value) {
    std::string out = "\"";
    for (const char c : value) {
      if (c == '"' || c == '\\') out += '\\';
      out += c;
    }
    return out + '"';
  }
  std::string configuration(const std::string& plugin, const std::string& log) {
    return "curf: {schema: 1}\nplugins: [{path: " + escape(plugin) +
           "}]\n"
           "models:\n  shared: {type: fixture.model, params: {log: " +
           escape(log) +
           ", delay: 1 us}}\n"
           "stages:\n"
           "  host: {type: fixture.host, params: {log: " +
           escape(log) +
           "}, capacity: {host_copies: {signal: {data: {dtype: c64, shape: [1, 1, 4]}}}}}\n"
           "  left: {type: fixture.consumer, models: {primary: shared, secondary: shared}, params: "
           "{log: " +
           escape(log) +
           "}, stream: 1, capacity: {outputs: {signal: {tensors: {data: {dtype: c64, shape: [1, 1, "
           "4]}}}}}}\n"
           "  right: {type: fixture.consumer, models: {primary: shared, secondary: shared}, "
           "params: {log: " +
           escape(log) +
           "}, stream: 2, capacity: {outputs: {signal: {tensors: {data: {dtype: c64, shape: [1, 1, "
           "4]}}}}}}\n"
           "  source: {type: fixture.producer, models: {primary: shared, secondary: shared}, "
           "params: {log: " +
           escape(log) +
           "}, capacity: {outputs: {signal: {tensors: {data: {dtype: c64, shape: [1, 1, 4]}}}}}}\n"
           "flows: [[source.signal, left.signal], [source.signal, right.signal], [left.signal, "
           "host.signal]]\n"
           "execution: {run_id: 12, stream_capacity: 3, device_budget_bytes: 8192, "
           "pinned_budget_bytes: 8192, host_budget_bytes: 8192, blocks: [{block_index: 41, "
           "window_begin: 8, window_count: 1, epoch_gps_ns: 12345}, {block_index: 42, "
           "window_begin: 9, window_count: 1, epoch_gps_ns: 12346}], outputs: "
           "[left.signal, right.signal]}\n";
  }
  std::string read(const std::string& path) {
    std::ifstream file(path);
    std::ostringstream out;
    out << file.rdbuf();
    return out.str();
  }
  std::size_t count(const std::string& text, const std::string& match) {
    std::size_t n = 0, pos = 0;
    while ((pos = text.find(match, pos)) != std::string::npos) {
      ++n;
      pos += match.size();
    }
    return n;
  }
  void compose(Composition& composition,
               const std::string& yaml,
               const CompositionOverride* overrides = nullptr,
               std::size_t n = 0) {
    config::Error error{};
    const auto status = composition.configure_yaml(view(yaml), overrides, n, error);
    if (!is_ok(status)) throw std::runtime_error(std::string(error.path) + ": " + error.message);
    require(composition.failure_origin() == CompositionFailureOrigin::none,
            "successful configuration retained a failure origin");
  }
  void rejected(const std::string& yaml,
                const std::string& path,
                const std::string& log,
                const CompositionOverride* overrides = nullptr,
                std::size_t n = 0) {
    const auto before = read(log);
    Composition composition;
    config::Error error{};
    const auto status = composition.configure_yaml(view(yaml), overrides, n, error);
    require(!is_ok(status), "invalid composition was accepted");
    if (composition.failure_origin() != CompositionFailureOrigin::configuration)
      throw std::runtime_error(
          "configuration rejection lost its origin during cleanup: path=" +
          std::string(error.path) + "; message=" + error.message +
          "; origin=" + std::to_string(static_cast<int>(composition.failure_origin())));
    if (std::string(error.path).find(path) == std::string::npos)
      throw std::runtime_error("rejection path is not useful; expected=" + path + "; actual=" +
                               error.path + "; message=" + error.message + "; yaml=" + yaml);
    require(read(log) == before, "invalid composition invoked a factory");
  }
  std::string replaced(std::string value, const std::string& from, const std::string& to) {
    const auto pos = value.find(from);
    require(pos != std::string::npos, "test input token is absent");
    value.replace(pos, from.size(), to);
    return value;
  }
  void rejection_cases(const std::string& yaml, const std::string& log) {
    rejected("unknown: 1\n" + yaml, "$.unknown", log);
    rejected(replaced(yaml, "schema: 1", "schema: 2"), "$.curf.schema", log);
    rejected(replaced(yaml, "schema: 1", "schema: true"), "$.curf.schema", log);
    rejected(replaced(yaml, "schema: 1", "schema: 1, schema: 1"), "schema", log);
    rejected(replaced(yaml, "delay: 1 us", "delay: 1 MHz"), "$.models.shared.params.delay", log);
    rejected(replaced(yaml, "delay: 1 us", "delay: 2 s"), "$.models.shared.params.delay", log);
    rejected(replaced(yaml, "type: fixture.model", "type: fixture.producer"),
             "$.models.shared.type",
             log);
    for (const auto* type : {"fixture.wrong_interface",
                             "fixture.low_minor",
                             "fixture.wrong_major",
                             "fixture.no_capability"})
      rejected(replaced(yaml, "type: fixture.model", std::string("type: ") + type),
               ".models.primary",
               log);
    for (const auto* type : {"fixture.contract_minor", "fixture.contract_identity"})
      rejected(replaced(yaml, "type: fixture.consumer", std::string("type: ") + type),
               "$.flows",
               log);
    rejected(replaced(yaml, "primary: shared", "primary: missing"), "models.primary", log);
    rejected(replaced(yaml, "secondary: shared", "unknown: shared"), "models.unknown", log);
    rejected(replaced(yaml,
                      ", secondary: shared}, params: {log: " + escape(log) + "}, stream: 1",
                      "}, params: {log: " + escape(log) + "}, stream: 1"),
             "$.stages.left.models.secondary",
             log);
    rejected(replaced(yaml, "source.signal, left.signal", "source.missing, left.signal"),
             "$.flows",
             log);
    rejected(replaced(yaml, "[source.signal, right.signal]", "[source.signal, left.signal]"),
             "$.flows",
             log);
    rejected(replaced(yaml, "[source.signal, left.signal], ", ""),
             "$.stages.left.inputs.signal",
             log);
    // Add the opposite edge to form a consumer cycle while preserving each destination.
    rejected(replaced(replaced(yaml, "[source.signal, left.signal]", "[right.signal, left.signal]"),
                      "[source.signal, right.signal]",
                      "[left.signal, right.signal]"),
             "$.flows",
             log);
    rejected(replaced(yaml, "stream_capacity: 3", "stream_capacity: 1"), ".stream", log);
    rejected(replaced(yaml, "run_id: 12", "run_id: 12, pacing: realtime"),
             "$.execution.pacing",
             log);
    rejected(replaced(yaml, "run_id: 12", "run_id: 12, blocks_in_flight: 2"),
             "$.execution.blocks_in_flight",
             log);
    rejected(replaced(yaml, "run_id: 12", "run_id: 12, cuda_graphs: 1"),
             "$.execution.cuda_graphs",
             log);
    rejected(replaced(yaml, "run_id: 12", "run_id: 12, graph_cache_entries: 0"),
             "$.execution.graph_cache_entries",
             log);
    rejected(replaced(yaml, "run_id: 12", "run_id: 12, graph_max_nodes: 16385"),
             "$.execution.graph_max_nodes",
             log);
    rejected(replaced(yaml, "run_id: 12", "run_id: 12, devices: [1]"), "$.execution.devices", log);
    rejected(replaced(yaml, "run_id: 12", "run_id: 9223372036854775808"), "run_id", log);
    rejected(replaced(yaml, "block_index: 42", "block_index: 41"), "block_index", log);
    rejected(replaced(yaml, "epoch_gps_ns: 12345", "epoch_gps_ns: true"), "epoch_gps_ns", log);
    rejected(replaced(yaml, "tensors: {data:", "tensors: {missing:"), ".tensors.missing", log);
    rejected(replaced(yaml,
                      "host_copies: {signal: {data: {dtype: c64, shape: [1, 1, 4]}}}",
                      "host_copies: {signal: {data: {dtype: f32, shape: [1, 1, 4]}}}"),
             ".host_copies.signal.data",
             log);
    const std::string path = "models..shared.gain", value = "9";
    const CompositionOverride bad{view(path), view(value)};
    rejected(yaml, "models", log, &bad, 1);
    const std::string good_path = "models.shared.params.gain", bad_value = "true";
    const CompositionOverride invalid{view(good_path), view(bad_value)};
    rejected(yaml, ".gain", log, &invalid, 1);
  }
  void successful(const std::string& yaml, const std::string& log) {
    struct ContextOwner {
      unsigned refs = 1;
      ContractOwner handle() noexcept {
        return {this,
                [](void* p) noexcept {
                  ++static_cast<ContextOwner*>(p)->refs;
                  return success();
                },
                [](void* p) noexcept { --static_cast<ContextOwner*>(p)->refs; },
                [](void*, cudaStream_t) noexcept { return success(); },
                [](void*, cudaStream_t) noexcept { return success(); }};
      }
    } context_owner;
    SceneSnapshot scene{};
    int phase_store = 0;
    OutputLease retained;
    auto composition = std::make_unique<Composition>();
    compose(*composition, yaml);
    const auto validate_log = read(log);
    require(count(validate_log, "model create\n") == 1, "named model was created more than once");
    require(count(validate_log, " prepare\n") == 0 && count(validate_log, " execute\n") == 0,
            "validate-only prepared or executed an object");
    require(composition->block_count() == 2 && composition->output_count() == 2,
            "configured records/outputs differ");
    config::Error error{};
    RunContext run{13,
                   0,
                   nullptr,
                   &scene,
                   reinterpret_cast<const PhaseReferenceStore*>(&phase_store)};
    require(!is_ok(composition->prepare(run, context_owner.handle(), error)),
            "foreign run identity was accepted");
    run.run_id = 12;
    require(is_ok(composition->prepare(run, context_owner.handle(), error)),
            "pipeline preparation failed");
    for (std::size_t i = 0; i < 2; ++i) {
      BlockHeader header{};
      require(is_ok(composition->block_at(i, header)), "block header lookup failed");
      require(header.run_id == 12 && header.block_index == static_cast<std::int64_t>(41 + i),
              "real block/run identity differs");
      auto result = composition->step(header);
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
      while (result.state != StepState::completed && result.state != StepState::failed) {
        require(std::chrono::steady_clock::now() < deadline, "one-slot pipeline timed out");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        result = composition->poll();
      }
      require(result.state == StepState::completed, "pipeline execution failed");
      const std::string stage = "right", port = "signal";
      OutputLease lease;
      require(is_ok(composition->output(view(stage), view(port), lease)),
              "fan-out output lookup failed");
      const auto& block = *static_cast<const SignalBlock*>(lease.view().data);
      c64 values[4]{};
      require(cudaMemcpy(values, block.data.data, sizeof(values), cudaMemcpyDeviceToHost) ==
                  cudaSuccess,
              "completed output copy failed");
      const auto expected = static_cast<float>((7 + header.block_index) * 3);
      for (const auto value : values)
        require(value == c64(expected, -expected), "fan-out exact arithmetic differs");
      if (i == 1) retained = std::move(lease);
    }
    require(composition->drain().code == StatusCode::work_limit,
            "retained output did not hold ownership");
    composition.reset();
    require(context_owner.refs > 1, "retained output released scene/phase owner early");
    auto counters = read(log);
    require(count(counters, "model destroy\n") == 0,
            "retained output destroyed shared model early");
    require(retained.valid(), "retained output died with composer");
    retained.reset();
    require(context_owner.refs == 1, "final output did not release scene/phase owner");
    counters = read(log);
    require(count(counters, "model prepare\n") == 1 && count(counters, "model destroy\n") == 1,
            "model prepare/destroy count differs");
    require(count(counters, "fixture.host exact\n") == 2, "bounded host output did not run twice");
    require(count(counters, "document_bad\n") == 0 && count(counters, "document_live\n") == 5,
            "borrowed normalized documents did not survive cleanup");
    require(count(counters, "payload retain\n") + 1 == count(counters, "payload release\n"),
            "payload owner references are unbalanced");
  }
  void failure_case(const std::string& yaml, const std::string& log, const char* flag) {
    const auto before = read(log);
    const auto path = std::string("stages.source.params.") + flag;
    const std::string yes = "true";
    const CompositionOverride override{view(path), view(yes)};
    {
      Composition composition;
      config::Error error{};
      const auto configured = composition.configure_yaml(view(yaml), &override, 1, error);
      if (std::string(flag) == "factory_fail") {
        require(!is_ok(configured), "factory failure was hidden");
        require(composition.failure_origin() == CompositionFailureOrigin::factory,
                "factory failure lost its origin during cleanup");
      } else {
        require(is_ok(configured), "failure fixture configuration failed");
        const auto prepared = composition.prepare(error);
        if (std::string(flag) == "prepare_fail") {
          require(!is_ok(prepared), "prepare failure after enqueue was hidden");
          require(composition.failure_origin() == CompositionFailureOrigin::runtime,
                  "prepare failure lost its origin during cleanup");
        } else {
          require(is_ok(prepared), "failure fixture preparation failed");
          BlockHeader header{};
          require(is_ok(composition.block_at(0, header)), "failure header lookup failed");
          auto result = composition.step(header);
          const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
          while (result.state != StepState::failed && result.state != StepState::completed) {
            require(std::chrono::steady_clock::now() < deadline, "failure pipeline timed out");
            result = composition.poll();
          }
          require(result.state == StepState::failed, "execute/payload retain failure was hidden");
          require(composition.failure_origin() == CompositionFailureOrigin::runtime,
                  "execute failure origin differs");
          require(!is_ok(composition.drain()), "failure drain lost original error");
          require(composition.failure_origin() == CompositionFailureOrigin::runtime,
                  "drain failure origin differs");
        }
      }
    }
    const auto tail = read(log).substr(before.size());
    require(count(tail, "model create\n") == count(tail, "model destroy\n"),
            "failure leaked a shared model");
    require(count(tail, "document_bad\n") == 0 && count(tail, "setup_bad\n") == 0,
            "failure released borrowed resources too early");
    if (std::string(flag) == "prepare_fail")
      require(count(tail, "setup_safe\n") == 1, "enqueued prepare cleanup was not observed");
    if (std::string(flag) == "owner_fail")
      require(count(tail, "payload retain_fail\n") == 1 && count(tail, "payload retain\n") == 0,
              "failed retain acquired a reference");
  }
  void failure_origin_cases(const std::string& yaml,
                            const std::string& plugin,
                            const std::string& log) {
    {
      ComposerOptions options;
      options.pipeline.maximum_nodes = 3;
      Composition composition(options);
      config::Error error{};
      const auto before = read(log);
      const auto status = composition.configure_yaml(view(yaml), nullptr, 0, error);
      require(status.code == StatusCode::work_limit &&
                  composition.failure_origin() == CompositionFailureOrigin::configuration,
              "structural work_limit was not a configuration failure");
      require(read(log) == before, "structural work_limit invoked a factory");
      require(!is_ok(composition.load_plugin({plugin.c_str()}, error)) &&
                  composition.failure_origin() == CompositionFailureOrigin::internal,
              "new closed-owner operation retained an old failure origin");
      require(is_ok(composition.drain()) &&
                  composition.failure_origin() == CompositionFailureOrigin::none,
              "closed-owner cleanup was not idempotent or failed to clear its origin");
    }
    for (const auto* target : {"models.shared.params.", "stages.source.params."}) {
      for (const auto* flag : {"factory_invalid_argument", "factory_not_supported"}) {
        Composition composition;
        config::Error error{};
        const auto path = std::string(target) + flag;
        const std::string yes = "true";
        const CompositionOverride override{view(path), view(yes)};
        const auto before = read(log);
        const auto status = composition.configure_yaml(view(yaml), &override, 1, error);
        const auto expected = std::string(flag) == "factory_invalid_argument"
                                  ? StatusCode::invalid_argument
                                  : StatusCode::not_supported;
        require(status.code == expected &&
                    composition.failure_origin() == CompositionFailureOrigin::factory,
                "actual factory rejection was classified from its StatusCode");
        const auto marker = std::string(target) == "models.shared.params."
                                ? std::string("model ")
                                : std::string("fixture.producer ");
        require(read(log).substr(before.size()).find(marker + flag + "\n") != std::string::npos,
                "factory rejection did not reach the real callback");
      }
    }
    {
      Composition composition;
      config::Error error{};
      const auto missing = plugin + ".missing";
      require(!is_ok(composition.load_plugin({missing.c_str()}, error)) &&
                  composition.failure_origin() == CompositionFailureOrigin::plugin,
              "loader failure origin differs");
      require(is_ok(composition.load_plugin({plugin.c_str()}, error)) &&
                  composition.failure_origin() == CompositionFailureOrigin::none,
              "successful loader operation retained a failure origin");
    }
    {
      Composition composition;
      const std::string path = "execution.device_budget_bytes", zero = "0";
      const CompositionOverride override{view(path), view(zero)};
      compose(composition, yaml, &override, 1);
      config::Error error{};
      const auto status = composition.prepare(error);
      require(status.code == StatusCode::work_limit &&
                  composition.failure_origin() == CompositionFailureOrigin::runtime,
              "prepare budget failure was classified as structural validation");
    }
    {
      ComposerOptions options;
      options.builtins = [](curf_registry*, const curf_host_info*) { return 1; };
      Composition composition(options);
      require(composition.failure_origin() == CompositionFailureOrigin::internal,
              "constructor failure origin differs");
      config::Error error{};
      require(!is_ok(composition.configure_yaml(view(yaml), nullptr, 0, error)) &&
                  composition.failure_origin() == CompositionFailureOrigin::internal,
              "constructor failure became a configuration error");
    }
  }
  // Swap the source for a producer whose secondary slot is optional, binding
  // only the required slot or both.
  std::string optional_configuration(const std::string& plugin,
                                     const std::string& log,
                                     bool bind_secondary) {
    const std::string bound =
        bind_secondary ? "primary: shared, secondary: shared" : "primary: shared";
    return replaced(configuration(plugin, log),
                    "source: {type: fixture.producer, models: {primary: shared, secondary: shared}",
                    "source: {type: fixture.optional_producer, models: {" + bound + "}");
  }

  void optional_model_slot_cases(const std::string& plugin, const std::string& log) {
    const std::string unbound_log = log + ".optional-unbound";
    successful(optional_configuration(plugin, unbound_log, false), unbound_log);
    const std::string unbound = read(unbound_log);
    require(count(unbound, "fixture.optional_producer secondary_null\n") >= 1 &&
                count(unbound, "secondary_bound\n") == 0,
            "unbound optional model slot did not reach the stage as null");

    const std::string bound_log = log + ".optional-bound";
    successful(optional_configuration(plugin, bound_log, true), bound_log);
    const std::string bound = read(bound_log);
    require(count(bound, "fixture.optional_producer secondary_bound\n") >= 1 &&
                count(bound, "secondary_null\n") == 0,
            "bound optional model slot did not reach the stage");

    // The required slot of the same stage stays mandatory.
    const std::string required_log = log + ".optional-required";
    const std::string missing_required =
        replaced(optional_configuration(plugin, required_log, false),
                 "models: {primary: shared}",
                 "models: {}");
    rejected(missing_required, "$.stages.source.models.primary", required_log);
    rejected(replaced(optional_configuration(plugin, required_log, false),
                      "models: {primary: shared}",
                      "models: {primary: shared, other: shared}"),
             "$.stages.source.models.other",
             required_log);
  }
  // Swap the source for a producer with a repeated `effects` slot bound to
  // the YAML list `effects`.
  std::string repeated_configuration(const std::string& plugin,
                                     const std::string& log,
                                     const std::string& effects) {
    return replaced(
        configuration(plugin, log),
        "source: {type: fixture.producer, models: {primary: shared, secondary: shared}",
        "source: {type: fixture.repeated_producer, models: {primary: shared, effects: " + effects +
            "}");
  }

  void repeated_model_slot_cases(const std::string& plugin, const std::string& log) {
    // A list binds in order (the same model may repeat); an empty list binds nothing.
    const std::string listed_log = log + ".repeated-listed";
    successful(repeated_configuration(plugin, listed_log, "[shared, shared]"), listed_log);
    require(count(read(listed_log), "fixture.repeated_producer effects 7 7\n") >= 1,
            "repeated model slot did not bind its list");
    const std::string empty_log = log + ".repeated-empty";
    successful(repeated_configuration(plugin, empty_log, "[]"), empty_log);
    require(count(read(empty_log), "fixture.repeated_producer effects\n") >= 1,
            "empty repeated model slot did not reach the stage empty");

    // Two distinct models keep the authored order.
    const std::string order_log = log + ".repeated-order";
    {
      const std::string yaml =
          replaced(repeated_configuration(plugin, order_log, "[other, shared]"),
                   "stages:\n",
                   "  other: {type: fixture.model, params: {log: " + escape(order_log) +
                       ", gain: 9}}\nstages:\n");
      Composition composition;
      compose(composition, yaml);
      config::Error error{};
      require(is_ok(composition.prepare(error)), "repeated order preparation failed");
    }
    require(count(read(order_log), "fixture.repeated_producer effects 9 7\n") == 1,
            "repeated model slot lost the authored order");

    // A scalar on a repeated slot, a list on a single slot and an unknown
    // listed model are rejected at their own paths.
    const std::string rejected_log = log + ".repeated-rejected";
    rejected(repeated_configuration(plugin, rejected_log, "shared"),
             "$.stages.source.models.effects",
             rejected_log);
    rejected(replaced(repeated_configuration(plugin, rejected_log, "[shared]"),
                      "models: {primary: shared, effects",
                      "models: {primary: [shared], effects"),
             "$.stages.source.models.primary",
             rejected_log);
    rejected(repeated_configuration(plugin, rejected_log, "[shared, missing]"),
             "$.stages.source.models.effects[1]",
             rejected_log);
  }
  // The source binds `binder`, which binds `other` through its own `inner`
  // slot; both models are defined before the stages that use them.
  std::string binder_configuration(const std::string& plugin,
                                   const std::string& log,
                                   const std::string& bindings) {
    return replaced(
        replaced(configuration(plugin, log),
                 "stages:\n",
                 "  binder: {type: fixture.binder, models: " + bindings +
                     ", params: {log: " + escape(log) +
                     ", gain: 5}}\n  other: {type: fixture.model, params: {log: " + escape(log) +
                     ", gain: 9}}\nstages:\n"),
        "source: {type: fixture.producer, models: {primary: shared, secondary: shared}",
        "source: {type: fixture.producer, models: {primary: binder, secondary: binder}");
  }

  void model_binding_cases(const std::string& plugin, const std::string& log) {
    // The binder receives `other` before any prepare, and the pipeline
    // prepares `other` (reachable only through the binder) before it.
    const std::string bound_log = log + ".model-bound";
    {
      Composition composition;
      compose(composition, binder_configuration(plugin, bound_log, "{inner: other}"));
      config::Error error{};
      require(is_ok(composition.prepare(error)), "model binding preparation failed");
    }
    const std::string bound = read(bound_log);
    require(count(bound, "binder bind 9\n") == 1, "model binding did not reach the binder");
    const std::size_t binder_prepare = bound.find("binder prepare\n");
    require(binder_prepare != std::string::npos && count(bound, "model prepare\n") == 2 &&
                bound.rfind("model prepare\n") < binder_prepare,
            "a bound model was not prepared before the model that binds it");
    require(bound.rfind("model create\n") < bound.find("binder create\n") &&
                bound.find("binder create\n") < bound.find("binder bind 9\n"),
            "models were not created in dependency order");
    const std::string optional_log = log + ".model-optional";
    {
      Composition composition;
      compose(composition,
              binder_configuration(plugin, optional_log, "{inner: other, extra: shared}"));
    }
    require(count(read(optional_log), "binder bind 9 extra\n") == 1,
            "optional model slot binding did not reach the binder");

    // Every rejection happens before any factory runs.
    const std::string rejected_log = log + ".model-rejected";
    rejected(binder_configuration(plugin, rejected_log, "{inner: binder}"),
             "$.models.binder.models.inner",
             rejected_log);
    rejected(replaced(binder_configuration(plugin, rejected_log, "{inner: other}"),
                      "  other: {type: fixture.model, params:",
                      "  other: {type: fixture.binder, models: {inner: binder}, params:"),
             "$.models.other.models.inner",
             rejected_log);
    rejected(replaced(binder_configuration(plugin, rejected_log, "{inner: other}"),
                      "  other: {type: fixture.model,",
                      "  other: {type: fixture.wrong_interface,"),
             "$.models.binder.models.inner",
             rejected_log);
    rejected(binder_configuration(plugin, rejected_log, "{}"),
             "$.models.binder.models.inner",
             rejected_log);
    rejected(binder_configuration(plugin, rejected_log, "{inner: missing}"),
             "$.models.binder.models.inner",
             rejected_log);
    rejected(binder_configuration(plugin, rejected_log, "{inner: other, bogus: other}"),
             "$.models.binder.models.bogus",
             rejected_log);
    rejected(replaced(binder_configuration(plugin, rejected_log, "{inner: other}"),
                      "shared: {type: fixture.model,",
                      "shared: {type: fixture.model, models: {inner: other},"),
             "$.models.shared.models.inner",
             rejected_log);
  }
}  // namespace
int main(int argc, char** argv) {
  try {
    require(argc == 3, "usage: composer_consumer PLUGIN LOG");
    const std::string plugin = argv[1], log = argv[2];
    require(read(log).empty(), "test log must be fresh");
    const auto yaml = configuration(plugin, log);
    rejection_cases(yaml, log);
    successful(yaml, log);
    for (const auto* flag : {"factory_fail", "prepare_fail", "execute_fail", "owner_fail"})
      failure_case(yaml, log, flag);
    {
      Composition composition;
      config::Error error{};
      require(is_ok(composition.load_plugin({plugin.c_str()}, error)),
              "retain fixture plugin load failed");
      require(setenv("CURF_COMPOSER_RETAIN_FAIL", "1", 1) == 0,
              "cannot set retain failure fixture");
      const auto no_plugins = replaced(yaml, "plugins: [{path: " + escape(plugin) + "}]\n", "");
      const auto status = composition.configure_yaml(view(no_plugins), nullptr, 0, error);
      unsetenv("CURF_COMPOSER_RETAIN_FAIL");
      require(status.code == StatusCode::out_of_memory, "registry owner retain failure was hidden");
      require(composition.failure_origin() == CompositionFailureOrigin::factory,
              "registry retain failure origin differs");
    }
    failure_origin_cases(yaml, plugin, log);
    optional_model_slot_cases(plugin, log);
    repeated_model_slot_cases(plugin, log);
    model_binding_cases(plugin, log);
    std::puts("composer public fixture passed");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
