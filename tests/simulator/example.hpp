// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The example-comparison harness: a repository example and a curf::Simulator run for
 * the same case, compared as a Simulator dwell must equal the YAML path.
 *
 * 1. An example is a pipeline document: a scenario file expanded by scenario::expand (run
 *    identity 1, 1, 1, as the Simulator's run context) or a pipeline YAML file. reduce()
 *    keeps its simulation stages (types curf.simulation.stage.schedule, scatter,
 *    synthesize and receive, whatever their names), the flows between them and the models
 *    they reach, so a model only a dropped stage binds (a SAR imager's matched reference) is
 *    left out too; every other stage (processing, writers) is dropped and reported in
 *    `dropped`, and every top-level key other than curf, models, stages, flows and
 *    execution (`plugins`: the simulation models are registered as built-ins) in `ignored`.
 *    The execution section stays as authored (blocks, memory plan, budgets, work limits),
 *    with host_memory_budget set to 1 GiB when absent (a Session requires it) and `outputs`
 *    reduced to the kept stages. A timeline without a nonzero epoch_gps_ns is refused.
 * 2. run_example() runs it through a Session with the built-in simulation types and the
 *    Simulator's run identity and run context (run 1, scenario 1, scene version 1, one clock
 *    and one phase reference at the timeline's epoch, or at a given origin), and gathers
 *    receive.signal of every block into one [channels, pulses, samples] dwell, with each
 *    pulse's transmit time and transmit row (transmission ID, waveform ID and transmit
 *    antenna, from schedule.pulse) and the declared noise power. The reference is
 *    therefore the example's pipeline run as the Simulator runs, not the example's own
 *    recorded run: the Simulator always runs as run 1, and the run identity only selects the
 *    keyed random draws (noise, Swerling, jitter), which are then the same on both sides. The
 *    run context enters the IQ only through the clock phase between the timeline's transmit
 *    and receive phase references (their origin difference and their phase-cycle
 *    difference), which is zero in the Simulator's context and in the one curf-run
 *    builds, so the deterministic part of the IQ is the example's own.
 * 3. run_simulator() runs a Simulator the test configured for the same case: setup(), the
 *    test's updates, one execute().
 * 4. compare() applies the rule a Simulator dwell must meet against the YAML path: shape,
 *    start, pulse times and noise power exact, and the IQ byte for byte, or, when only the IQ
 *    bytes differ, within 1e-6 of the example's peak |IQ| (a difference of floating-point
 *    order alone). It reports which criterion held and the largest IQ difference.
 *
 * Examples that a script produces (a scenario expanded, then edited) are fed the same way:
 * the script writes its pipeline YAML, and example_from_pipeline() reads it; a test that
 * reproduces the edits on the expanded tree passes that tree to reduce().
 */
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <curf/simulator/config/tree.hpp>
#include <curf/simulator/scenario/scenario.hpp>
#include <fstream>
#include <functional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "support.hpp"

namespace simtest {
  /** A repository example reduced to its simulation stages. */
  struct Example {
    std::string label;                 ///< what it came from
    ParamTree pipeline;                ///< the reduced pipeline document
    std::int64_t epoch_gps_ns = 0;     ///< the timeline's epoch: the run context's origin
    std::string receive_stage;         ///< the name of the receive stage
    std::string schedule_stage;        ///< the name of the schedule stage
    std::vector<std::string> dropped;  ///< the stages left out, as "name (type)"
    std::vector<std::string> ignored;  ///< the top-level keys left out
    /// The timeline's transmit and receive phase reference IDs (1 when absent).
    std::int64_t tx_phase_ref_id = 1, rx_phase_ref_id = 1;
  };

  /** A file below the repository root. */
  inline std::string repository_path(const std::string& relative) {
    return std::string(CURF_SIMULATOR_TEST_DIR) + "/../../" + relative;
  }

  /** A YAML document as a ParamTree. */
  inline ParamTree parse_tree(const std::string& text) {
    config::Document* document = nullptr;
    config::Error error{};
    require(is_ok(config::parse_yaml_tree({text.data(), text.size()}, document, error)),
            std::string("parse_yaml_tree: ") + error.path + ": " + error.message);
    ParamTree tree = ParamTree::from_params(config::params(*document));
    config::destroy_document(document);
    return tree;
  }

  /** The simulation part of `pipeline` (see the file comment). */
  inline Example reduce(const std::string& label, const ParamTree& pipeline) {
    static const std::set<std::string> kSimulation{"curf.simulation.stage.schedule",
                                                   "curf.simulation.stage.scatter",
                                                   "curf.simulation.stage.synthesize",
                                                   "curf.simulation.stage.receive"};
    Example example;
    example.label = label;
    const ParamTree* stages = pipeline.find("stages");
    const ParamTree* models = pipeline.find("models");
    require(stages && models, label + ": the pipeline has no stages or models");
    ParamTree kept_stages = ParamTree::object();
    std::set<std::string> kept;
    std::vector<std::string> pending;
    const auto reach = [&](const ParamTree* bindings) {
      if (!bindings) return;
      for (const auto& [slot, value] : bindings->entries()) {
        if (value.kind() == ParamKind::string) pending.emplace_back(value.string());
        if (value.kind() == ParamKind::list)
          for (const ParamTree& item : value.items()) {
            require(item.kind() == ParamKind::string,
                    label + ": model binding " + slot + " lists a value that is not a name");
            pending.emplace_back(item.string());
          }
      }
    };
    for (const auto& [key, value] : pipeline.entries())
      if (key != "curf" && key != "models" && key != "stages" && key != "flows" &&
          key != "execution")
        example.ignored.push_back(key);
    for (const auto& [name, stage] : stages->entries()) {
      const std::string type(stage.find("type")->string());
      if (!kSimulation.count(type)) {
        example.dropped.push_back(name + " (" + type + ")");
        continue;
      }
      if (type == "curf.simulation.stage.receive") example.receive_stage = name;
      if (type == "curf.simulation.stage.schedule") example.schedule_stage = name;
      kept.insert(name);
      kept_stages.set(name, stage);
      reach(stage.find("models"));
    }
    require(!example.receive_stage.empty() && !example.schedule_stage.empty(),
            label + ": the pipeline has no schedule or receive stage");
    ParamTree kept_models = ParamTree::object();
    while (!pending.empty()) {
      const std::string name = pending.back();
      pending.pop_back();
      if (kept_models.find(name)) continue;
      const ParamTree* model = models->find(name);
      require(model != nullptr, label + ": unknown model " + name);
      kept_models.set(name, *model);
      reach(model->find("models"));
      const ParamTree* params = model->find("params");
      if (model->find("type")->string() == std::string_view("curf.simulation.timeline") && params) {
        if (const ParamTree* epoch = params->find("epoch_gps_ns"))
          example.epoch_gps_ns = epoch->integer();
        if (const ParamTree* id = params->find("tx_phase_ref_id"))
          example.tx_phase_ref_id = id->integer();
        if (const ParamTree* id = params->find("rx_phase_ref_id"))
          example.rx_phase_ref_id = id->integer();
      }
    }
    // Models keep the authored order.
    ParamTree ordered = ParamTree::object();
    for (const auto& [name, model] : models->entries())
      if (kept_models.find(name)) ordered.set(name, model);
    const auto stage_of = [](std::string_view endpoint) {
      return std::string(endpoint.substr(0, endpoint.find('.')));
    };
    ParamTree flows = ParamTree::list();
    if (const ParamTree* authored = pipeline.find("flows"))
      for (const ParamTree& flow : authored->items())
        if (kept.count(stage_of(flow.items()[0].string())) &&
            kept.count(stage_of(flow.items()[1].string())))
          flows.push(flow);
    const ParamTree* authored_execution = pipeline.find("execution");
    require(authored_execution != nullptr, label + ": the pipeline has no execution section");
    ParamTree execution = *authored_execution;
    if (!execution.find("host_memory_budget"))
      execution.set("host_memory_budget", std::int64_t{1} << 30);
    if (const ParamTree* outputs = execution.find("outputs")) {
      ParamTree reported = ParamTree::list();
      for (const ParamTree& output : outputs->items())
        if (kept.count(stage_of(output.string()))) reported.push(output);
      execution.set("outputs", reported);
    }
    ParamTree reduced = ParamTree::object();
    reduced.set("curf", *pipeline.find("curf"));
    reduced.set("models", ordered);
    reduced.set("stages", kept_stages);
    reduced.set("flows", flows);
    reduced.set("execution", execution);
    example.pipeline = reduced;
    require(example.epoch_gps_ns > 0,
            label +
                ": the timeline has no positive epoch_gps_ns, so the run context's origin (and "
                "the Simulator's epoch) would not be the example's");
    return example;
  }

  /**
   * Scenario text expanded by scenario::expand and reduced; `label` names it.
   */
  inline Example example_from_scenario_text(const std::string& label, const std::string& text) {
    scenario::ScenarioText* expanded = nullptr;
    config::Error error{};
    const Status status =
        scenario::expand({text.data(), text.size()}, nullptr, 0, {1, 1, 1}, expanded, error);
    require(is_ok(status), label + ": scenario expansion: " + error.path + ": " + error.message);
    const ParamString yaml = scenario::text(*expanded);
    const std::string copy(yaml.data, yaml.size);
    scenario::destroy_text(expanded);
    return reduce(label, parse_tree(copy));
  }

  /**
   * A scenario file below the repository root, expanded by scenario::expand and reduced.
   */
  inline Example example_from_scenario(const std::string& relative) {
    return example_from_scenario_text(relative, read_file(repository_path(relative)));
  }

  /**
   * A pipeline YAML file (`relative` to the repository root), reduced.
   */
  inline Example example_from_pipeline(const std::string& relative) {
    return reduce(relative, parse_tree(read_file(repository_path(relative))));
  }

  /**
   * `example` through a Session with the built-in simulation types and the Simulator's run
   * context, with its origin at `origin_gps_ns` (0: the timeline's epoch): receive.signal of
   * every block gathered at its window offset.
   */
  inline Dwell run_example(const Example& example, std::int64_t origin_gps_ns = 0) {
    struct Block {
      BlockHeader header{};
      std::int64_t channels = 0, windows = 0, samples = 0;
      std::vector<unsigned char> iq;
      std::vector<double> times;
      std::vector<sim::PulseInfo> info;
      double noise_power = 0;
    };
    std::vector<Block> blocks;
    const std::string context_text =
        context_yaml(origin_gps_ns ? origin_gps_ns : example.epoch_gps_ns);
    Stream stream;
    require(is_ok(Stream::create(0, stream)), "stream");
    RunContextOwner context;
    {
      ComposerOptions options;
      options.builtins = builtins;
      Session session(options);
      config::Error error{};
      Status status = session.configure(example.pipeline.view(), error);
      require(is_ok(status), example.label + ": configure: " + error.path + ": " + error.message);
      status =
          RunContextOwner::from_yaml({context_text.data(), context_text.size()}, context, error);
      require(is_ok(status), example.label + ": run context: " + error.message);
      require(is_ok(session.set_consumer_streams({&stream, 1})), "consumer streams");
      RunContext run{};
      require(is_ok(context.context(run)), "context view");
      status = session.prepare(run, context.owner(), error);
      require(is_ok(status), example.label + ": prepare: " + error.path + ": " + error.message);
      std::size_t signal_node = 0, signal_port = 0, pulse_node = 0, pulse_port = 0;
      const std::string& receive = example.receive_stage;
      const std::string& schedule = example.schedule_stage;
      require(is_ok(session.output_endpoint({receive.data(), receive.size()},
                                            {"signal", 6},
                                            signal_node,
                                            signal_port)),
              "receive.signal endpoint");
      require(is_ok(session.output_endpoint({schedule.data(), schedule.size()},
                                            {"pulse", 5},
                                            pulse_node,
                                            pulse_port)),
              "schedule.pulse endpoint");
      const std::size_t count = session.block_count();
      std::size_t next = 0;
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(600);
      while (blocks.size() < count) {
        while (next < count) {
          BlockHeader header{};
          require(is_ok(session.block_at(next, header)), "block header");
          const StepResult pushed = session.push(header);
          if (pushed.state == StepState::back_pressure) break;
          require(pushed.state != StepState::failed, example.label + ": push failed");
          ++next;
        }
        require(session.step().state != StepState::failed, example.label + ": step failed");
        for (;;) {
          CompletedBlock frame;
          const Status pulled = session.pull(frame);
          if (pulled.code == StatusCode::work_limit) break;
          require(is_ok(pulled), example.label + ": pull failed");
          Block& block = blocks.emplace_back();
          block.header = frame.header();
          OutputLease lease;
          require(is_ok(frame.output(signal_node, signal_port, lease)), "receive.signal lease");
          require(lease.view().bytes == sizeof(SignalBlock), "receive.signal is not a SignalBlock");
          const auto& signal = *static_cast<const SignalBlock*>(lease.view().data);
          require(signal.header.dtype == DType::c64, "receive.signal is not c64");
          block.channels = signal.header.n_ch;
          block.windows = signal.header.n_win;
          block.samples = signal.header.n_samp;
          block.noise_power = signal.header.noise_power;
          block.iq.resize(static_cast<std::size_t>(block.channels * block.windows * block.samples) *
                          8);
          require(cudaDeviceSynchronize() == cudaSuccess, "device synchronize");
          require(
              cudaMemcpy(block.iq.data(), signal.data.data, block.iq.size(), cudaMemcpyDefault) ==
                  cudaSuccess,
              "receive.signal copy");
          lease.reset();
          OutputLease pulse;
          require(is_ok(frame.output(pulse_node, pulse_port, pulse)), "schedule.pulse lease");
          require(pulse.view().bytes == sizeof(PulseBlock) && pulse.view().data != nullptr,
                  example.label + ": schedule.pulse is not a PulseBlock");
          const auto& rows = *static_cast<const PulseBlock*>(pulse.view().data);
          const auto* ids = static_cast<const std::int64_t*>(rows.tx.transmission_id.data);
          const auto* times = static_cast<const double*>(rows.tx.TxTime.data);
          const auto* nominal = static_cast<const std::int64_t*>(rows.windows.NominalTx.data);
          const auto* laws = static_cast<const std::uint32_t*>(rows.tx.waveform_id.data);
          const auto* antennas = static_cast<const std::uint32_t*>(rows.tx.tx_config_id.data);
          require(ids && times && nominal && laws && antennas && rows.tx.count >= 0 &&
                      rows.header.window_count == block.windows,
                  example.label + ": schedule.pulse lacks its transmit or window rows");
          block.times.assign(static_cast<std::size_t>(block.windows), std::nan(""));
          block.info.assign(static_cast<std::size_t>(block.windows), sim::PulseInfo{});
          for (std::int64_t window = 0; window < block.windows; ++window) {
            for (std::int32_t r = 0; r < rows.tx.count; ++r)
              if (ids[r] == nominal[window]) {
                block.times[static_cast<std::size_t>(window)] = times[r];
                block.info[static_cast<std::size_t>(window)] = {ids[r], laws[r], antennas[r]};
                break;
              }
            require(!std::isnan(block.times[static_cast<std::size_t>(window)]),
                    example.label + ": a window's transmission is absent from schedule.pulse");
          }
        }
        require(std::chrono::steady_clock::now() < deadline, example.label + ": timed out");
      }
      require(is_ok(session.close()), "close");
      require(is_ok(context.drain()), "drain");
    }
    require(!blocks.empty(), example.label + ": no block");
    // The blocks in window order, contiguous, one shape.
    std::sort(blocks.begin(), blocks.end(), [](const Block& a, const Block& b) {
      return a.header.window_begin < b.header.window_begin;
    });
    Dwell dwell;
    dwell.channels = blocks.front().channels;
    dwell.samples = blocks.front().samples;
    dwell.first_window = blocks.front().header.window_begin;
    dwell.start = blocks.front().header.epoch;
    for (const Block& block : blocks) {
      require(block.channels == dwell.channels && block.samples == dwell.samples,
              example.label + ": the blocks differ in shape");
      require(block.header.window_begin == dwell.first_window + dwell.pulses,
              example.label + ": the blocks are not contiguous");
      require(block.header.epoch.gps_ns >= dwell.start.gps_ns,
              example.label + ": a block precedes the first");
      dwell.pulses += block.windows;
      dwell.headers.push_back(block.header);
    }
    const std::size_t row = static_cast<std::size_t>(dwell.samples) * 8;
    dwell.iq.assign(static_cast<std::size_t>(dwell.channels * dwell.pulses) * row, 0);
    dwell.pulse_times_s.assign(static_cast<std::size_t>(dwell.pulses), 0.0);
    dwell.pulse_info.assign(static_cast<std::size_t>(dwell.pulses), sim::PulseInfo{});
    for (const Block& block : blocks) {
      const std::int64_t first = block.header.window_begin - dwell.first_window;
      for (std::int64_t channel = 0; channel < dwell.channels; ++channel)
        std::memcpy(
            dwell.iq.data() + static_cast<std::size_t>(channel * dwell.pulses + first) * row,
            block.iq.data() + static_cast<std::size_t>(channel * block.windows) * row,
            static_cast<std::size_t>(block.windows) * row);
      // Times relative to the first block's epoch, as the Simulator reports them.
      const double offset_s =
          static_cast<double>(block.header.epoch.gps_ns - dwell.start.gps_ns) * 1e-9;
      for (std::int64_t window = 0; window < block.windows; ++window) {
        const double time_s = block.times[static_cast<std::size_t>(window)];
        dwell.pulse_times_s[static_cast<std::size_t>(first + window)] =
            block.header.epoch.gps_ns == dwell.start.gps_ns ? time_s : offset_s + time_s;
        dwell.pulse_info[static_cast<std::size_t>(first + window)] =
            block.info[static_cast<std::size_t>(window)];
      }
      dwell.noise_power = block.noise_power;
    }
    return dwell;
  }

  /** One dwell of a Simulator: setup(config), then `updates`, then execute(). */
  inline Dwell run_simulator(const sim::SimulatorConfig& config,
                             const std::function<void(Simulator&)>& updates = {}) {
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    if (updates) updates(simulator);
    ok(simulator.execute(), simulator, "execute");
    return typed_dwell(simulator);
  }

  /** Which criterion a Simulator dwell met against an example. */
  enum class Agreement : std::uint8_t {
    bytes,      ///< every IQ byte, the shape, start, pulse times and noise power equal
    tolerance,  ///< all but the IQ bytes equal; the IQ within 1e-6 of the peak |IQ|
    none        ///< neither
  };

  inline const char* agreement_name(Agreement agreement) {
    switch (agreement) {
      case Agreement::bytes:
        return "byte equality";
      case Agreement::tolerance:
        return "IQ within 1e-6 of the peak |IQ|";
      case Agreement::none:
        return "no agreement";
    }
    return "?";
  }

  /** The result of compare(). */
  struct Comparison {
    Agreement agreement = Agreement::none;
    double largest_difference = 0;  ///< the largest |IQ difference| of one complex sample
    double peak = 0;                ///< the example's peak |IQ|
    std::string detail;             ///< what failed, for Agreement::none
  };

  /** The IQ of `dwell` as float components (re, im interleaved). */
  inline std::vector<float> components(const Dwell& dwell) {
    std::vector<float> values(dwell.iq.size() / sizeof(float));
    std::memcpy(values.data(), dwell.iq.data(), values.size() * sizeof(float));
    return values;
  }

  /** `simulator` against `example` (see the file comment). */
  inline Comparison compare(const Dwell& simulator, const Dwell& example) {
    Comparison result;
    const auto refuse = [&](const std::string& detail) {
      result.agreement = Agreement::none;
      result.detail = detail;
      return result;
    };
    if (simulator.channels != example.channels || simulator.pulses != example.pulses ||
        simulator.samples != example.samples || simulator.iq.size() != example.iq.size())
      return refuse("the shapes differ: [" + std::to_string(simulator.channels) + ", " +
                    std::to_string(simulator.pulses) + ", " + std::to_string(simulator.samples) +
                    "] against [" + std::to_string(example.channels) + ", " +
                    std::to_string(example.pulses) + ", " + std::to_string(example.samples) + "]");
    const std::vector<float> a = components(simulator), b = components(example);
    bool finite = true;
    for (std::size_t i = 0; i + 1 < b.size(); i += 2) {
      const double magnitude = std::hypot(double(b[i]), double(b[i + 1]));
      const double difference =
          std::hypot(double(a[i]) - double(b[i]), double(a[i + 1]) - double(b[i + 1]));
      finite = finite && std::isfinite(magnitude) && std::isfinite(difference);
      result.peak = std::max(result.peak, magnitude);
      result.largest_difference = std::max(result.largest_difference, difference);
    }
    if (!finite) return refuse("an IQ value is not finite");
    if (!(result.peak > 0)) return refuse("the example's IQ is all zero");
    if (simulator.start.gps_ns != example.start.gps_ns) return refuse("the starts differ");
    if (simulator.pulse_times_s.size() != example.pulse_times_s.size() ||
        std::memcmp(simulator.pulse_times_s.data(),
                    example.pulse_times_s.data(),
                    simulator.pulse_times_s.size() * sizeof(double)) != 0)
      return refuse("the pulse times differ");
    if (std::memcmp(&simulator.noise_power, &example.noise_power, sizeof(double)) != 0)
      return refuse("the noise powers differ");
    if (simulator.iq == example.iq) {
      result.agreement = Agreement::bytes;
      return result;
    }
    if (result.largest_difference <= 1e-6 * result.peak) {
      result.agreement = Agreement::tolerance;
      return result;
    }
    char text[160];
    std::snprintf(text,
                  sizeof(text),
                  "the IQ differs by %.3g, more than 1e-6 of the peak |IQ| %.3g",
                  result.largest_difference,
                  result.peak);
    return refuse(text);
  }

  /** Throws unless `comparison` holds; prints the criterion and the largest difference. */
  inline void require_agreement(const Comparison& comparison, const std::string& label) {
    std::printf("%s: %s (largest |IQ difference| %.3g, peak |IQ| %.3g)\n",
                label.c_str(),
                agreement_name(comparison.agreement),
                comparison.largest_difference,
                comparison.peak);
    require(comparison.agreement != Agreement::none, label + ": " + comparison.detail);
  }

  /** Requires the two dwells to agree byte for byte, and returns the comparison. */
  inline Comparison agree_bytes(const Dwell& typed,
                                const Dwell& reference,
                                const std::string& label) {
    const Comparison comparison = compare(typed, reference);
    require_agreement(comparison, label);
    require(comparison.agreement == Agreement::bytes, label + ": not byte for byte");
    return comparison;
  }

  /** Sets `key` to `value` in `model`'s params in the reduced pipeline of `example`. */
  inline void set_param(Example& example,
                        const std::string& model,
                        const std::string& key,
                        const ParamTree& value) {
    ParamTree models = *example.pipeline.find("models");
    const ParamTree* found = models.find(model);
    require(found != nullptr, example.label + ": no model " + model);
    ParamTree copy = *found;
    ParamTree params = copy.find("params") ? *copy.find("params") : ParamTree::object();
    params.set(key, value);
    copy.set("params", params);
    models.set(model, copy);
    example.pipeline.set("models", models);
  }
}  // namespace simtest
