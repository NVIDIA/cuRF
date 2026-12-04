// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief A point-target pulse-Doppler pipeline configured from a tree, and
 * RunContextOwner::from_params.
 *
 * The pipeline is the expansion of
 * examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml (curf-run
 * --expand) with its simulation stages only (schedule, scatter, synthesize,
 * receive), receive.signal listed as an output and the memory plan cut into
 * blocks of eight pulses. Its run context is
 * tests/data/run-context/five-swerling.yaml. The
 * simulation types are registered through ComposerOptions::builtins.
 *
 * - Session: YAML text with RunContextOwner::from_yaml, the
 *   config::parse_yaml_tree trees of both texts with from_params, and
 *   ParamTree values built in code with from_params, each over two dwells
 *   (one re-arm). The raw receive IQ bytes and the headers of every block must
 *   be identical. The built-tree run, from configure to the run context's
 *   drain, makes no call into the YAML reader.
 * - Composition: the same comparison of text and built tree, with
 *   check_composition, again without YAML work on the tree path, and a
 *   negative control.
 * - Refusals of quantities in model params on the tree path.
 * - from_params: the same context as from_yaml for the same values, the same
 *   check_composition results, refusals with code and path, limits, and an
 *   unchanged output on failure.
 */
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <curf/simulator/config/tree.hpp>
#include <curf/simulator/runtime/run_context.hpp>
#include <curf/simulator/runtime/session.hpp>
#include <curf/simulator/scene/models.hpp>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
  using namespace curf;

  void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
  }
  ParamString view(const std::string& text) noexcept { return {text.data(), text.size()}; }
  void configured(Status status, const config::Error& error, const std::string& label) {
    require(is_ok(status), label + ": " + error.path + ": " + error.message);
  }

  int builtins(curf_registry* registry, const curf_host_info*) {
    return is_ok(scene::register_types(*registry)) ? 0 : 1;
  }
  ComposerOptions options() noexcept {
    ComposerOptions value;
    value.builtins = builtins;
    return value;
  }

  // An object tree from key/value pairs, in order.
  ParamTree object(std::initializer_list<std::pair<std::string_view, ParamTree>> entries) {
    ParamTree result = ParamTree::object();
    for (const auto& [key, value] : entries) result.set(key, value);
    return result;
  }
  ParamTree vector3(double x, double y, double z) { return ParamTree::list({x, y, z}); }

  constexpr const char* kContextYaml = R"(curf_run_context: {schema: 1}
run_id: 101
device: 0
scenario_id: 202
scene_version: 3
frame:
  crs: ""
  reference_anchor: [0, 0, 0]
  recenter_origin: [0, 0, 0]
clocks:
  - {id: 1, origin_gps_ns: 1400000000000000000}
phases:
  - {id: 1, clock_id: 1, origin_gps_ns: 1400000000000000000, phase_cycles: 0}
)";

  ParamTree context_tree() {
    return object(
        {{"curf_run_context", object({{"schema", 1}})},
         {"run_id", 101},
         {"device", 0},
         {"scenario_id", 202},
         {"scene_version", 3},
         {"frame",
          object({{"crs", ""},
                  {"reference_anchor", ParamTree::list({0, 0, 0})},
                  {"recenter_origin", ParamTree::list({0, 0, 0})}})},
         {"clocks", ParamTree::list({object({{"id", 1}, {"origin_gps_ns", 1400000000000000000}})})},
         {"phases",
          ParamTree::list({object({{"id", 1},
                                   {"clock_id", 1},
                                   {"origin_gps_ns", 1400000000000000000},
                                   {"phase_cycles", 0}})})}});
  }

  // The pipeline text; a Session runs two blocks in flight with a host budget.
  std::string pipeline_yaml(bool session) {
    std::string text = R"(curf:
  schema: 1
models:
  scene:
    type: "curf.simulation.scene.points"
    params:
      epoch_gps_ns: 1400000000000000000
      targets:
        - id: 100
          position_m: [30.0, 0.0, 0.0]
          velocity_m_s: [-12.0, 0.0, 0.0]
          rcs_sqm: 1.0
          fluctuation_model: "swerling_0"
        - id: 101
          position_m: [55.0, 0.0, 0.0]
          velocity_m_s: [-6.0, 0.0, 0.0]
          rcs_sqm: 1.0
          fluctuation_model: "swerling_1"
        - id: 102
          position_m: [80.0, 0.0, 0.0]
          velocity_m_s: [0.0, 0.0, 0.0]
          rcs_sqm: 1.0
          fluctuation_model: "swerling_2"
        - id: 103
          position_m: [105.0, 0.0, 0.0]
          velocity_m_s: [6.0, 0.0, 0.0]
          rcs_sqm: 1.0
          fluctuation_model: "swerling_3"
        - id: 104
          position_m: [130.0, 0.0, 0.0]
          velocity_m_s: [12.0, 0.0, 0.0]
          rcs_sqm: 1.0
          fluctuation_model: "swerling_4"
      target_capacity: 7
  rcs:
    type: "curf.simulation.rcs.swerling"
    params:
      seed: 42
  platform:
    type: "curf.simulation.platform.linear"
    params:
      entity_id: 1
      reference_epoch_gps_ns: 1400000000000000000
      position_m: [0.0, 0.0, 0.0]
      velocity_m_s: [0.0, 0.0, 0.0]
      attitude: [1.0, 0.0, 0.0, 0.0]
  timeline:
    type: "curf.simulation.timeline"
    params:
      domain: "fast_time"
      collection_id: 1
      first_window: 0
      epoch_gps_ns: 1400000000000000000
      carrier_hz: 7.7e+10
      peak_power_w: 1.0
      sample_count: 128
      axis0: 0.0
      axis_step: 1.0e-08
      receiver_id: 7
      transmitter_id: 7
      tx_phase_ref_id: 1
      rx_phase_ref_id: 1
      timing:
        mode: "fixed_prf"
        pulse_count: 32
        start_time_s: 0.0
        prf_hz: 20000.0
        first_transmission_id: 1
  waveform:
    type: "curf.simulation.waveform.pulsed"
    params:
      family: "barker13"
      chip_duration: 1.0e-08
      support_origin: 0
  tx_antenna:
    type: "curf.simulation.antenna.isotropic"
    params:
      power_gain: 1000
  rx_antenna:
    type: "curf.simulation.antenna.isotropic"
    params:
      power_gain: 1000
  points:
    type: "curf.simulation.scattering.points"
    params: {}
    models:
      scene: "scene"
      rcs: "rcs"
  propagation:
    type: "curf.simulation.propagation.vacuum"
    params: {}
stages:
  schedule:
    type: "curf.simulation.stage.schedule"
    models:
      timeline: "timeline"
      platform: "platform"
    params: {}
  scatter:
    type: "curf.simulation.stage.scatter"
    models:
      mechanism: ["points"]
      tx_antenna: "tx_antenna"
      rx_antenna: "rx_antenna"
      propagation: "propagation"
      timeline: "timeline"
    params: {}
  synthesize:
    type: "curf.simulation.stage.synthesize"
    models:
      waveform: "waveform"
      timeline: "timeline"
    params:
      motion: "intra_pulse_velocity"
  receive:
    type: "curf.simulation.stage.receive"
    models:
      effects: []
    params: {}
flows:
  - ["schedule.pulse", "scatter.pulse"]
  - ["schedule.pulse", "synthesize.pulse"]
  - ["scatter.carrier", "synthesize.carrier"]
  - ["schedule.pulse", "receive.pulse"]
  - ["synthesize.signal", "receive.signal"]
execution:
  run_id: 101
  devices: [0]
  stream_capacity: 1
  device_budget_bytes: 268435456
  pinned_budget_bytes: 33554432
  host_budget_bytes: 33554432
  work_limits:
    max_carriers: 4096
    max_paths: 100000000
    max_bytes: 33554432
  rng: ["0x672fd13a5ac2114f", "0x08bb6c7399fc3bfd"]
  truth_enabled: false
  blocks:
    - block_index: 0
      window_begin: 0
      window_count: 32
      epoch_gps_ns: 1400000000000000000
      scenario_id: 202
      receiver_id: 7
      presence: 0
      scene_version: 3
      provenance_hash: 4660
  cuda_graphs: false
  memory_plan:
    pulses_per_block: 8
    maximum_windows: 8
  outputs: [receive.signal]
)";
    text += session ? "  blocks_in_flight: 2\n  host_memory_budget: 1073741824\n"
                    : "  blocks_in_flight: 1\n";
    return text;
  }

  // The same pipeline as pipeline_yaml(session), built in code.
  ParamTree pipeline_tree(bool session) {
    const auto target = [](std::int64_t id, double x, double v, const char* fluctuation) {
      return object({{"id", id},
                     {"position_m", vector3(x, 0.0, 0.0)},
                     {"velocity_m_s", vector3(v, 0.0, 0.0)},
                     {"rcs_sqm", 1.0},
                     {"fluctuation_model", fluctuation}});
    };
    const auto typed = [](const char* type, ParamTree params) {
      return object({{"type", type}, {"params", std::move(params)}});
    };
    ParamTree models = ParamTree::object();
    models.set("scene",
               typed("curf.simulation.scene.points",
                     object({{"epoch_gps_ns", 1400000000000000000},
                             {"targets",
                              ParamTree::list({target(100, 30.0, -12.0, "swerling_0"),
                                               target(101, 55.0, -6.0, "swerling_1"),
                                               target(102, 80.0, 0.0, "swerling_2"),
                                               target(103, 105.0, 6.0, "swerling_3"),
                                               target(104, 130.0, 12.0, "swerling_4")})},
                             {"target_capacity", 7}})));
    models.set("rcs", typed("curf.simulation.rcs.swerling", object({{"seed", 42}})));
    models.set("platform",
               typed("curf.simulation.platform.linear",
                     object({{"entity_id", 1},
                             {"reference_epoch_gps_ns", 1400000000000000000},
                             {"position_m", vector3(0.0, 0.0, 0.0)},
                             {"velocity_m_s", vector3(0.0, 0.0, 0.0)},
                             {"attitude", ParamTree::list({1.0, 0.0, 0.0, 0.0})}})));
    models.set("timeline",
               typed("curf.simulation.timeline",
                     object({{"domain", "fast_time"},
                             {"collection_id", 1},
                             {"first_window", 0},
                             {"epoch_gps_ns", 1400000000000000000},
                             {"carrier_hz", 7.7e+10},
                             {"peak_power_w", 1.0},
                             {"sample_count", 128},
                             {"axis0", 0.0},
                             {"axis_step", 1.0e-08},
                             {"receiver_id", 7},
                             {"transmitter_id", 7},
                             {"tx_phase_ref_id", 1},
                             {"rx_phase_ref_id", 1},
                             {"timing",
                              object({{"mode", "fixed_prf"},
                                      {"pulse_count", 32},
                                      {"start_time_s", 0.0},
                                      {"prf_hz", 20000.0},
                                      {"first_transmission_id", 1}})}})));
    models.set(
        "waveform",
        typed("curf.simulation.waveform.pulsed",
              object({{"family", "barker13"}, {"chip_duration", 1.0e-08}, {"support_origin", 0}})));
    models.set("tx_antenna",
               typed("curf.simulation.antenna.isotropic", object({{"power_gain", 1000}})));
    models.set("rx_antenna",
               typed("curf.simulation.antenna.isotropic", object({{"power_gain", 1000}})));
    models.set("points",
               object({{"type", "curf.simulation.scattering.points"},
                       {"params", ParamTree::object()},
                       {"models", object({{"scene", "scene"}, {"rcs", "rcs"}})}}));
    models.set("propagation", typed("curf.simulation.propagation.vacuum", ParamTree::object()));

    const auto stage = [](const char* type, ParamTree bindings, ParamTree params) {
      return object(
          {{"type", type}, {"models", std::move(bindings)}, {"params", std::move(params)}});
    };
    ParamTree stages = ParamTree::object();
    stages.set("schedule",
               stage("curf.simulation.stage.schedule",
                     object({{"timeline", "timeline"}, {"platform", "platform"}}),
                     ParamTree::object()));
    stages.set("scatter",
               stage("curf.simulation.stage.scatter",
                     object({{"mechanism", ParamTree::list({"points"})},
                             {"tx_antenna", "tx_antenna"},
                             {"rx_antenna", "rx_antenna"},
                             {"propagation", "propagation"},
                             {"timeline", "timeline"}}),
                     ParamTree::object()));
    stages.set("synthesize",
               stage("curf.simulation.stage.synthesize",
                     object({{"waveform", "waveform"}, {"timeline", "timeline"}}),
                     object({{"motion", "intra_pulse_velocity"}})));
    stages.set("receive",
               stage("curf.simulation.stage.receive",
                     object({{"effects", ParamTree::list()}}),
                     ParamTree::object()));

    ParamTree flows = ParamTree::list();
    for (const auto& [from, to] : {std::pair{"schedule.pulse", "scatter.pulse"},
                                   std::pair{"schedule.pulse", "synthesize.pulse"},
                                   std::pair{"scatter.carrier", "synthesize.carrier"},
                                   std::pair{"schedule.pulse", "receive.pulse"},
                                   std::pair{"synthesize.signal", "receive.signal"}})
      flows.push(ParamTree::list({from, to}));

    ParamTree execution = object(
        {{"run_id", 101},
         {"devices", ParamTree::list({0})},
         {"stream_capacity", 1},
         {"device_budget_bytes", 268435456},
         {"pinned_budget_bytes", 33554432},
         {"host_budget_bytes", 33554432},
         {"work_limits",
          object({{"max_carriers", 4096}, {"max_paths", 100000000}, {"max_bytes", 33554432}})},
         {"rng", ParamTree::list({"0x672fd13a5ac2114f", "0x08bb6c7399fc3bfd"})},
         {"truth_enabled", false},
         {"blocks",
          ParamTree::list({object({{"block_index", 0},
                                   {"window_begin", 0},
                                   {"window_count", 32},
                                   {"epoch_gps_ns", 1400000000000000000},
                                   {"scenario_id", 202},
                                   {"receiver_id", 7},
                                   {"presence", 0},
                                   {"scene_version", 3},
                                   {"provenance_hash", 4660}})})},
         {"cuda_graphs", false},
         {"memory_plan", object({{"pulses_per_block", 8}, {"maximum_windows", 8}})},
         {"outputs", ParamTree::list({"receive.signal"})}});
    execution.set("blocks_in_flight", session ? 2 : 1);
    if (session) execution.set("host_memory_budget", 1073741824);

    return object({{"curf", object({{"schema", 1}})},
                   {"models", std::move(models)},
                   {"stages", std::move(stages)},
                   {"flows", std::move(flows)},
                   {"execution", std::move(execution)}});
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

  using Record = std::vector<unsigned char>;

  void append(Record& record, const void* data, std::size_t bytes) {
    const auto* begin = static_cast<const unsigned char*>(data);
    record.insert(record.end(), begin, begin + bytes);
  }

  // The block header, the SignalBlock header and the raw IQ bytes of one
  // receive.signal output.
  void append_signal(Record& record, const BlockHeader& header, const OutputLease& lease) {
    require(lease.view().bytes == sizeof(SignalBlock), "receive.signal is not a SignalBlock");
    const auto& block = *static_cast<const SignalBlock*>(lease.view().data);
    require(block.header.dtype == DType::c64 && block.data.dtype == DType::c64,
            "receive.signal is not c64");
    const std::size_t bytes = static_cast<std::size_t>(block.header.n_ch) *
                              static_cast<std::size_t>(block.header.n_win) *
                              static_cast<std::size_t>(block.header.n_samp) * sizeof(c64);
    require(bytes > 0, "receive.signal is empty");
    append(record, &header, sizeof(header));
    append(record, &block.header, sizeof(block.header));
    const std::size_t offset = record.size();
    record.resize(offset + bytes);
    require(
        cudaDeviceSynchronize() == cudaSuccess &&
            cudaMemcpy(record.data() + offset, block.data.data, bytes, cudaMemcpyDeviceToHost) ==
                cudaSuccess,
        "receive.signal copy failed");
  }

  // Pull every completed block, appending its receive.signal; returns how many.
  std::size_t collect(Session& session, std::size_t node, std::size_t port, Record& record) {
    std::size_t pulled = 0;
    for (;;) {
      CompletedBlock frame;
      const Status status = session.pull(frame);
      if (status.code == StatusCode::work_limit) return pulled;
      require(is_ok(status), "pull failed");
      OutputLease lease;
      require(is_ok(frame.output(node, port, lease)), "receive.signal lease failed");
      append_signal(record, frame.header(), lease);
      ++pulled;
    }
  }

  // Push every block of the current dwell and pull all of them in order.
  void run_dwell(Session& session, Record& record) {
    std::size_t node = 0, port = 0;
    require(is_ok(session.output_endpoint({"receive", 7}, {"signal", 6}, node, port)),
            "receive.signal endpoint");
    std::size_t outstanding = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    for (std::size_t i = 0; i < session.block_count(); ++i) {
      BlockHeader header{};
      require(is_ok(session.block_at(i, header)), "block header lookup failed");
      for (;;) {
        const StepResult pushed = session.push(header);
        if (pushed.state == StepState::accepted) break;
        require(pushed.state == StepState::back_pressure, "push failed");
        require(session.step().state != StepState::failed, "step failed");
        outstanding -= collect(session, node, port, record);
        require(std::chrono::steady_clock::now() < deadline, "dwell timed out");
      }
      ++outstanding;
    }
    while (outstanding) {
      require(session.step().state != StepState::failed, "step failed");
      outstanding -= collect(session, node, port, record);
      require(std::chrono::steady_clock::now() < deadline, "dwell timed out");
    }
  }

  // How a run obtains its pipeline and run context.
  enum class Source { text, parsed, built };

  // Two dwells through one Session; for the built tree, require that nothing
  // from configure to the run context's drain calls into the YAML reader.
  Record session_run(Source source, const Stream& stream) {
    const std::string pipeline_text = pipeline_yaml(true);
    const std::string context_text = kContextYaml;
    const ParamTree pipeline_built = pipeline_tree(true);
    const ParamTree context_built = context_tree();
    std::unique_ptr<Parsed> pipeline_parsed, context_parsed;
    if (source == Source::parsed) {
      pipeline_parsed = std::make_unique<Parsed>(pipeline_text);
      context_parsed = std::make_unique<Parsed>(context_text);
    }
    const Params pipeline = source == Source::built    ? pipeline_built.view()
                            : source == Source::parsed ? pipeline_parsed->root()
                                                       : Params{};
    const Params context = source == Source::built    ? context_built.view()
                           : source == Source::parsed ? context_parsed->root()
                                                      : Params{};

    const std::uint64_t before = config::detail::yaml_use_count();
    Record record;
    RunContextOwner run_context;
    {
      Session session(options());
      config::Error error{};
      if (source == Source::text) {
        configured(session.configure_yaml(view(pipeline_text), nullptr, 0, error),
                   error,
                   "session text");
        configured(RunContextOwner::from_yaml(view(context_text), run_context, error),
                   error,
                   "context text");
      } else {
        configured(session.configure(pipeline, error), error, "session tree");
        configured(RunContextOwner::from_params(context, run_context, error),
                   error,
                   "context tree");
      }
      require(is_ok(session.set_consumer_streams({&stream, 1})), "consumer streams refused");
      RunContext identity{};
      require(is_ok(run_context.context(identity)), "run context view");
      configured(session.prepare(identity, run_context.owner(), error), error, "session prepare");
      require(session.block_count() == 4, "the memory plan did not give four blocks");
      run_dwell(session, record);
      // The memory plan runs blocks of 8 windows, and the authored block of 32 stays for
      // authored_block_at. A re-arm bounds only the running blocks by their storage: the
      // authored header keeps its 32 rows, and all four blocks of the next dwell run.
      configured(session.rearm({}), error, "rearm");
      require(session.block_count() == 4, "the re-armed dwell did not keep four blocks");
      BlockHeader authored{};
      require(session.authored_block_count() == 1 &&
                  is_ok(session.authored_block_at(0, authored)) && authored.window_count == 32 &&
                  authored.tx_count == 32,
              "the re-arm changed the authored block's rows");
      run_dwell(session, record);
      require(is_ok(session.close()), "session close");
      // After close and before the Session's streams are destroyed.
      require(is_ok(run_context.drain()), "run context drain");
    }
    if (source == Source::built)
      require(config::detail::yaml_use_count() == before,
              "the Session tree path called into the YAML reader");
    return record;
  }

  // Every block through the one-slot executor, with check_composition.
  Record composition_run(const ParamTree* built) {
    const std::string pipeline_text = pipeline_yaml(false);
    const std::string context_text = kContextYaml;
    const ParamTree context_built = context_tree();
    const std::uint64_t before = config::detail::yaml_use_count();
    Record record;
    RunContextOwner run_context;
    {
      Composition composition(options());
      config::Error error{};
      if (built) {
        configured(composition.configure(built->view(), error), error, "composition tree");
        configured(RunContextOwner::from_params(context_built.view(), run_context, error),
                   error,
                   "context tree");
      } else {
        configured(composition.configure_yaml(view(pipeline_text), nullptr, 0, error),
                   error,
                   "composition text");
        configured(RunContextOwner::from_yaml(view(context_text), run_context, error),
                   error,
                   "context text");
      }
      configured(run_context.check_composition(composition, error), error, "check_composition");
      RunContext identity{};
      require(is_ok(run_context.context(identity)), "run context view");
      configured(composition.prepare(identity, run_context.owner(), error),
                 error,
                 "composition prepare");
      require(composition.block_count() == 4, "the memory plan did not give four blocks");
      for (std::size_t i = 0; i < composition.block_count(); ++i) {
        BlockHeader header{};
        require(is_ok(composition.block_at(i, header)), "block header lookup failed");
        StepResult step = composition.step(header);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (step.state != StepState::completed && step.state != StepState::failed) {
          require(std::chrono::steady_clock::now() < deadline, "block timed out");
          step = composition.poll();
        }
        require(step.state == StepState::completed, "block failed");
        OutputLease lease;
        require(is_ok(composition.output({"receive", 7}, {"signal", 6}, lease)),
                "receive.signal lease failed");
        append_signal(record, header, lease);
      }
      require(is_ok(composition.drain()), "composition drain");
      require(is_ok(run_context.drain()), "run context drain");
    }
    if (built)
      require(config::detail::yaml_use_count() == before,
              "the Composition tree path called into the YAML reader");
    return record;
  }

  void equivalence() {
    Stream stream;
    require(is_ok(Stream::create(0, stream)), "consumer stream creation failed");
    // The counter sees the YAML path, so an unchanged count on the tree path means something.
    const std::uint64_t before = config::detail::yaml_use_count();
    const Record text = session_run(Source::text, stream);
    require(config::detail::yaml_use_count() > before, "the YAML path was not counted");
    // Two dwells of 32 windows of 128 samples, with eight blocks of headers.
    const std::size_t half = text.size() / 2;
    require(text.size() ==
                2 * 32 * 128 * sizeof(c64) + 8 * (sizeof(BlockHeader) + sizeof(SignalBlockHeader)),
            "the Session text run has an unexpected size");
    require(std::any_of(text.begin(), text.end(), [](unsigned char byte) { return byte != 0; }) &&
                !std::equal(text.begin(), text.begin() + half, text.begin() + half),
            "the Session text run is trivial or its dwells are equal");
    require(session_run(Source::parsed, stream) == text,
            "the parsed-tree Session run differs from the text run");
    require(session_run(Source::built, stream) == text,
            "the built-tree Session run differs from the text run");

    const Record composition_text = composition_run(nullptr);
    const ParamTree built = pipeline_tree(false);
    require(composition_run(&built) == composition_text,
            "the built-tree Composition run differs from the text run");
    // The first dwell of the Session equals the Composition run.
    require(std::equal(composition_text.begin(), composition_text.end(), text.begin()),
            "the Session's first dwell differs from the Composition run");

    // Negative control: another target position changes the IQ bytes.
    ParamTree moved = pipeline_tree(false);
    ParamTree& targets = *moved.find("models")->find("scene")->find("params")->find("targets");
    ParamTree first = targets.items().front();
    first.set("position_m", vector3(31.0, 0.0, 0.0));
    ParamTree edited = ParamTree::list({first});
    for (std::size_t i = 1; i < targets.items().size(); ++i) edited.push(targets.items()[i]);
    targets = edited;
    const Record control = composition_run(&moved);
    require(control.size() == composition_text.size() && control != composition_text,
            "the comparison does not see a moved target");
  }

  void refusals() {
    const ParamTree good = pipeline_tree(false);
    for (const ParamTree& carrier :
         {ParamTree("77 GHz"), object({{"value", 77}, {"unit", "GHz"}}), ParamTree(true)}) {
      ParamTree bad = good;
      bad.find("models")->find("timeline")->find("params")->set("carrier_hz", carrier);
      Composition composition(options());
      config::Error error{};
      require(composition.configure(bad.view(), error).code == StatusCode::invalid_argument &&
                  std::string(error.path) == "$.models.timeline.params.carrier_hz" &&
                  composition.failure_origin() == CompositionFailureOrigin::configuration,
              std::string("a quantity in a model's params was not refused at its path: ") +
                  error.path + ": " + error.message);
    }
    {
      ParamTree bad = good;
      bad.find("models")->find("timeline")->find("params")->find("timing")->set("prf_hz", "20 kHz");
      Composition composition(options());
      config::Error error{};
      require(composition.configure(bad.view(), error).code == StatusCode::invalid_argument &&
                  std::string(error.path) == "$.models.timeline.params.timing.prf_hz",
              std::string("a nested quantity was not refused at its path: ") + error.path);
    }
  }

  // The fields that the context and its stores carry.
  void same_context(const RunContextOwner& left, const RunContextOwner& right) {
    RunContext a{}, b{};
    require(is_ok(left.context(a)) && is_ok(right.context(b)), "context view failed");
    require(a.run_id == b.run_id && a.device == b.device && !a.alloc && !b.alloc,
            "run identity differs");
    require(std::memcmp(a.scene, b.scene, sizeof(SceneSnapshot)) == 0, "scene snapshot differs");
    require(a.phases->clock_count == b.phases->clock_count &&
                a.phases->phase_count == b.phases->phase_count,
            "store sizes differ");
    require(std::memcmp(a.phases->clocks,
                        b.phases->clocks,
                        sizeof(ClockReference) * static_cast<std::size_t>(a.phases->clock_count)) ==
                    0 &&
                std::memcmp(
                    a.phases->phases,
                    b.phases->phases,
                    sizeof(PhaseReference) * static_cast<std::size_t>(a.phases->phase_count)) == 0,
            "clock or phase references differ");
  }

  void from_params() {
    RunContextOwner text, built, parsed;
    config::Error error{};
    configured(RunContextOwner::from_yaml(view(kContextYaml), text, error), error, "from_yaml");
    const ParamTree tree = context_tree();
    configured(RunContextOwner::from_params(tree.view(), built, error), error, "from_params");
    {
      const Parsed document(kContextYaml);
      configured(RunContextOwner::from_params(document.root(), parsed, error),
                 error,
                 "from_params of a parsed tree");
    }
    same_context(text, built);
    same_context(text, parsed);
    RunContext values{};
    require(is_ok(built.context(values)) && values.run_id == 101 &&
                values.scene->scenario_id == 202 && values.scene->version == 3 &&
                values.phases->clock_count == 1 &&
                values.phases->phases[0].origin.gps_ns == 1400000000000000000,
            "from_params values differ");

    // check_composition gives the same result for both owners.
    {
      Composition composition(options());
      configured(composition.configure_yaml(view(pipeline_yaml(false)), nullptr, 0, error),
                 error,
                 "check pipeline");
      configured(text.check_composition(composition, error), error, "text check");
      configured(built.check_composition(composition, error), error, "built check");
      ParamTree other = tree;
      other.set("run_id", 102);
      RunContextOwner mismatched;
      configured(RunContextOwner::from_params(other.view(), mismatched, error),
                 error,
                 "mismatched context");
      require(
          mismatched.check_composition(composition, error).code == StatusCode::invalid_argument &&
              std::string(error.path) == "$.run_id",
          "a mismatched run_id was accepted");
    }

    // Refusals with code and path; the output keeps its earlier context.
    struct Case {
      const char* label;
      ParamTree input;
      StatusCode code;
      const char* path;
      config::Limits limits;
    };
    const auto edit = [&](auto&& change) {
      ParamTree copy = tree;
      change(copy);
      return copy;
    };
    std::vector<Case> cases;
    {
      ParamTree root = ParamTree::object();
      for (const auto& [key, value] : tree.entries())
        if (key != "run_id") root.set(key, value);
      cases.push_back({"missing run_id", root, StatusCode::invalid_argument, "$.run_id", {}});
    }
    cases.push_back({"unknown key",
                     edit([](ParamTree& root) { root.set("extra", 1); }),
                     StatusCode::invalid_argument,
                     "$.extra",
                     {}});
    cases.push_back(
        {"long CRS",
         edit([](ParamTree& root) { root.find("frame")->set("crs", std::string(64, 'x')); }),
         StatusCode::invalid_argument,
         "$.frame.crs",
         {}});
    cases.push_back({"short anchor",
                     edit([](ParamTree& root) {
                       root.find("frame")->set("reference_anchor", ParamTree::list({0, 0}));
                     }),
                     StatusCode::invalid_argument,
                     "$.frame.reference_anchor",
                     {}});
    cases.push_back({"unit string",
                     edit([](ParamTree& root) {
                       root.find("frame")->set("reference_anchor", ParamTree::list({"1 m", 0, 0}));
                     }),
                     StatusCode::invalid_argument,
                     "$.frame.reference_anchor[0]",
                     {}});
    cases.push_back({"quantity map",
                     edit([](ParamTree& root) {
                       root.find("frame")->set(
                           "recenter_origin",
                           ParamTree::list({0, object({{"value", 1}, {"unit", "km"}}), 0}));
                     }),
                     StatusCode::invalid_argument,
                     "$.frame.recenter_origin[1]",
                     {}});
    cases.push_back({"device 1",
                     edit([](ParamTree& root) { root.set("device", 1); }),
                     StatusCode::invalid_argument,
                     "$.device",
                     {}});
    cases.push_back(
        {"unknown clock",
         edit([](ParamTree& root) {
           root.set(
               "phases",
               ParamTree::list({object(
                   {{"id", 1}, {"clock_id", 2}, {"origin_gps_ns", 0}, {"phase_cycles", 0.0}})}));
         }),
         StatusCode::invalid_argument,
         "$.phases",
         {}});
    {
      config::Limits limits;
      // Above every schema name, below the CRS.
      limits.max_string_bytes = 24;
      cases.push_back(
          {"string limit",
           edit([](ParamTree& root) { root.find("frame")->set("crs", std::string(30, 'x')); }),
           StatusCode::work_limit,
           "$.frame.crs",
           limits});
    }
    {
      config::Limits limits;
      limits.max_nodes = 4;
      cases.push_back({"node limit", tree, StatusCode::work_limit, "", limits});
    }
    for (const Case& c : cases) {
      RunContextOwner output;
      configured(RunContextOwner::from_params(tree.view(), output, error), error, "valid output");
      const Status status = RunContextOwner::from_params(c.input.view(), output, error, c.limits);
      if (status.code != c.code || (c.path[0] && std::string(error.path) != c.path))
        throw std::runtime_error(
            std::string("from_params refusal ") + c.label + ": got " + error.path + " code " +
            std::to_string(static_cast<int>(status.code)) + ": " + error.message);
      require(output.valid(), std::string(c.label) + ": a refusal emptied the output");
      same_context(output, text);
    }
    // A refusal also leaves an empty output empty.
    RunContextOwner empty;
    require(!is_ok(RunContextOwner::from_params(cases.front().input.view(), empty, error)) &&
                !empty.valid(),
            "a refusal filled an empty output");
  }
}  // namespace

int main() {
  try {
    from_params();
    refusals();
    equivalence();
    std::puts("pulse-Doppler tree pipeline and run context: PASS");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
}
