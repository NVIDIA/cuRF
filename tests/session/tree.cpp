// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Session::configure from a pipeline tree, with built-in test stages.
 *
 * The inline pipelines of session.cpp (a source, an echo fed by external
 * inputs, a sparse source with an optional relay) run three times each:
 * configured from YAML text, from the config::parse_yaml_tree tree of that
 * text, and from a ParamTree built in code. Every completed block's header,
 * publication pattern and payload bytes must be identical. A tree built in
 * code then goes through configure, set_consumer_streams,
 * RunContextOwner::from_params, prepare, every block, close and the run
 * context's drain without any call into the YAML reader. Finally the Session
 * refusals: one configuration per owner from either entry, and a failed
 * configure closes the owner.
 */
#include <chrono>
#include <cstdio>
#include <cstring>
#include <curf/simulator/config/tree.hpp>
#include <curf/simulator/runtime/run_context.hpp>
#include <curf/simulator/runtime/session.hpp>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
  using namespace curf;
  using Clock = std::chrono::steady_clock;
  constexpr ContractId kPayloadId{60003, 1, 0};
  struct Payload {
    std::uint64_t first, second;
  };

  void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
  }
  ParamString view(const std::string& text) noexcept { return {text.data(), text.size()}; }

  // A published payload needs an owner; this one keeps no state.
  ContractOwner owner() noexcept {
    static int state = 0;
    return {&state,
            [](void*) noexcept { return success(); },
            [](void*) noexcept {},
            [](void*, cudaStream_t) noexcept { return success(); },
            [](void*, cudaStream_t) noexcept { return success(); }};
  }

  constexpr PortInfo kPorts[] = {{"value", kPayloadId, false, {}}};
  constexpr PortInfo kOptionalPorts[] = {{"value", kPayloadId, true, {}}};
  // A source publishes every block; a sparse source only odd block indices.
  // An echo republishes its required input; a relay its optional one.
  enum class Kind { source, echo, sparse, relay };
  constexpr const char* kTypeNames[] = {"tree.source", "tree.echo", "tree.sparse", "tree.relay"};
  StageInfo information(Kind kind) noexcept {
    const bool input = kind == Kind::echo || kind == Kind::relay;
    return {kTypeNames[static_cast<int>(kind)],
            !input               ? nullptr
            : kind == Kind::echo ? kPorts
                                 : kOptionalPorts,
            input ? 1 : 0,
            kPorts,
            1,
            nullptr,
            0,
            0,
            {},
            ReusePolicy::gpu_complete};
  }
  class Stage final : public IStage {
   public:
    explicit Stage(Kind kind) : kind_(kind) {}
    StageInfo info() const noexcept override { return information(kind_); }
    Status configure(const Params&, const ModelBindings&) noexcept override { return success(); }
    Status prepare(const RunContext&) noexcept override { return success(); }
    Status execute(BlockContext& context,
                   const Inputs& inputs,
                   Outputs& outputs) noexcept override {
      if (kind_ == Kind::echo || kind_ == Kind::relay) {
        const auto* input = inputs.at(0);
        if (!input)
          return kind_ == Kind::relay ? success()
                                      : failure(StatusCode::invalid_argument, "missing test input");
        return outputs.publish(0, kPayloadId, input->data, input->bytes, input->owner);
      }
      if (kind_ == Kind::sparse && context.header->block_index % 2 == 0) return success();
      const Payload value{static_cast<std::uint64_t>(context.header->block_index) * 3 + 1,
                          static_cast<std::uint64_t>(context.header->window_begin)};
      return outputs.publish(0, kPayloadId, &value, sizeof(value), owner());
    }
    Status finish(const RunContext&) noexcept override { return success(); }

   private:
    Kind kind_;
  };
  int builtins(curf_registry* registry, const curf_host_info*) {
    static constexpr char description[] = "Tree test stage without parameters.";
    static const ParamSchema schema{.type = ParamType::object,
                                    .description = {description, sizeof(description) - 1}};
    static Kind kinds[] = {Kind::source, Kind::echo, Kind::sparse, Kind::relay};
    for (Kind& kind : kinds) {
      const StageFactory factory{
          &kind,
          [](void* p, const Params&, IStage*& out) noexcept {
            out = new (std::nothrow) Stage(*static_cast<Kind*>(p));
            return out ? success() : failure(StatusCode::out_of_memory, "test factory allocation");
          },
          [](void*, IStage* p) noexcept { delete p; }};
      if (!is_ok(registry->add_stage({information(kind), &schema, factory, {}}))) return 1;
    }
    return 0;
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

  constexpr const char* kExecution =
      "execution:\n  run_id: 17\n  blocks_in_flight: 2\n  host_queue_depth: 2\n"
      "  completed_queue_depth: 2\n  host_memory_budget: 65536\n"
      "  device_budget_bytes: 1048576\n  pinned_budget_bytes: 1048576\n"
      "  host_budget_bytes: 1048576\n";

  ParamTree execution(ParamTree outputs, ParamTree blocks) {
    return object({{"run_id", 17},
                   {"blocks_in_flight", 2},
                   {"host_queue_depth", 2},
                   {"completed_queue_depth", 2},
                   {"host_memory_budget", 65536},
                   {"device_budget_bytes", 1048576},
                   {"pinned_budget_bytes", 1048576},
                   {"host_budget_bytes", 1048576},
                   {"outputs", std::move(outputs)},
                   {"blocks", std::move(blocks)}});
  }
  ParamTree block(std::int64_t index, std::int64_t begin) {
    return object({{"block_index", index},
                   {"window_begin", begin},
                   {"window_count", 1},
                   {"epoch_gps_ns", 1}});
  }
  ParamTree capacity(bool input) {
    ParamTree result = object({{"outputs", object({{"value", object({{"view_bytes", 16}})}})}});
    if (input) result.set("inputs", object({{"value", object({{"view_bytes", 16}})}}));
    return result;
  }

  // One stage, a source or an echo fed by an external input, over two blocks.
  std::string single_yaml(bool echo) {
    return "curf: {schema: 1}\nstages:\n  node:\n    type: tree." +
           std::string(echo ? "echo" : "source") +
           "\n    capacity:\n      outputs: {value: {view_bytes: 16}}\n" +
           (echo ? "      inputs: {value: {view_bytes: 16}}\n" : "") + kExecution +
           "  outputs: [node.value]\n" + (echo ? "  inputs: [node.value]\n" : "") +
           "  blocks:\n    - {block_index: 7, window_begin: 0, window_count: 1, "
           "epoch_gps_ns: 1}\n"
           "    - {block_index: 91, window_begin: 1, window_count: 1, epoch_gps_ns: "
           "1}\n";
  }
  ParamTree single_tree(bool echo) {
    ParamTree exec = execution(ParamTree::list({"node.value"}), ParamTree::list());
    if (echo) exec.set("inputs", ParamTree::list({"node.value"}));
    exec.set("blocks", ParamTree::list({block(7, 0), block(91, 1)}));
    return object({{"curf", object({{"schema", 1}})},
                   {"stages",
                    object({{"node",
                             object({{"type", echo ? "tree.echo" : "tree.source"},
                                     {"capacity", capacity(echo)}})}})},
                   {"execution", std::move(exec)}});
  }

  // A sparse source feeding an optional relay over four blocks.
  std::string sparse_yaml() {
    std::string text =
        "curf: {schema: 1}\nstages:\n  source:\n    type: tree.sparse\n"
        "    capacity:\n      outputs: {value: {view_bytes: 16}}\n"
        "  consumer:\n    type: tree.relay\n"
        "    capacity:\n      outputs: {value: {view_bytes: 16}}\n"
        "flows:\n- [source.value, consumer.value]\n" +
        std::string(kExecution) + "  outputs: [source.value, consumer.value]\n  blocks:\n";
    for (int i = 0; i < 4; ++i)
      text += "    - {block_index: " + std::to_string(i) + ", window_begin: " + std::to_string(i) +
              ", window_count: 1, epoch_gps_ns: 1}\n";
    return text;
  }
  ParamTree sparse_tree() {
    ParamTree blocks = ParamTree::list();
    for (int i = 0; i < 4; ++i) blocks.push(block(i, i));
    return object(
        {{"curf", object({{"schema", 1}})},
         {"stages",
          object({{"source", object({{"type", "tree.sparse"}, {"capacity", capacity(false)}})},
                  {"consumer", object({{"type", "tree.relay"}, {"capacity", capacity(false)}})}})},
         {"flows", ParamTree::list({ParamTree::list({"source.value", "consumer.value"})})},
         {"execution",
          execution(ParamTree::list({"source.value", "consumer.value"}), std::move(blocks))}});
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

  CompletedBlock next(Session& session) {
    const auto deadline = Clock::now() + std::chrono::seconds(5);
    CompletedBlock frame;
    for (;;) {
      const auto status = session.pull(frame);
      if (is_ok(status)) return frame;
      require(status.code == StatusCode::work_limit, "unexpected pull failure");
      require(session.step().state != StepState::failed, "unexpected progress failure");
      require(Clock::now() < deadline, "Session completion deadline");
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  // Each completed block's header bytes, then for each listed output a
  // published flag and the payload bytes.
  using Record = std::vector<unsigned char>;

  void append(Record& record, const void* data, std::size_t bytes) {
    const auto* begin = static_cast<const unsigned char*>(data);
    record.insert(record.end(), begin, begin + bytes);
  }

  // Run every block of a prepared Session; an echo pipeline gets one input per block.
  Record run(Session& session, bool echo) {
    Record record;
    std::vector<std::pair<std::size_t, std::size_t>> endpoints;
    for (std::size_t i = 0; i < session.output_count(); ++i) {
      ParamString stage{}, port{};
      std::size_t node = 0, index = 0;
      require(is_ok(session.output_at(i, stage, port)) &&
                  is_ok(session.output_endpoint(stage, port, node, index)),
              "output endpoint lookup failed");
      endpoints.emplace_back(node, index);
    }
    for (std::size_t i = 0; i < session.block_count(); ++i) {
      BlockHeader header{};
      require(is_ok(session.block_at(i, header)), "authored header lookup failed");
      Payload input{0xabc0 + i, 0xdef0 + i};
      std::size_t node = 0, port = 0;
      std::vector<InputBinding> inputs;
      if (echo) {
        require(is_ok(session.input_endpoint({"node", 4}, {"value", 5}, node, port)),
                "ingress endpoint lookup failed");
        inputs.push_back({node, port, {kPayloadId, &input, sizeof(input), owner()}});
      }
      require(session.push(header, inputs).state == StepState::accepted, "admission failed");
      CompletedBlock frame = next(session);
      const BlockHeader completed = frame.header();
      append(record, &completed, sizeof(completed));
      for (const auto& [stage, output] : endpoints) {
        const unsigned char published = frame.published(stage, output) ? 1 : 0;
        append(record, &published, 1);
        if (!published) continue;
        OutputLease lease;
        require(is_ok(frame.output(stage, output, lease)) && lease.view().bytes == sizeof(Payload),
                "completed output lookup failed");
        append(record, lease.view().data, lease.view().bytes);
      }
    }
    require(is_ok(session.close()), "close failed");
    return record;
  }

  void configured(Status status, const config::Error& error, const char* label) {
    require(is_ok(status), std::string(label) + ": " + error.path + ": " + error.message);
  }

  Record text_run(const std::string& yaml, bool echo) {
    Session session(options());
    config::Error error{};
    configured(session.configure_yaml(view(yaml), nullptr, 0, error), error, "text");
    configured(session.prepare(error), error, "text prepare");
    return run(session, echo);
  }

  Record tree_run(const Params& pipeline, bool echo) {
    Session session(options());
    config::Error error{};
    configured(session.configure(pipeline, error), error, "tree");
    require(session.failure_origin() == CompositionFailureOrigin::none,
            "a configured tree kept a failure origin");
    configured(session.prepare(error), error, "tree prepare");
    return run(session, echo);
  }

  void equivalence(const std::string& yaml, const ParamTree& built, bool echo, const char* label) {
    const Record text = text_run(yaml, echo);
    require(!text.empty(), std::string(label) + ": no completed blocks");
    Record parsed;
    {
      const Parsed document(yaml);
      parsed = tree_run(document.root(), echo);
    }
    require(parsed == text, std::string(label) + ": parsed tree differs from text");
    require(tree_run(built.view(), echo) == text,
            std::string(label) + ": built tree differs from text");
  }

  // The tree path end to end without any call into the YAML reader.
  void no_yaml() {
    const ParamTree pipeline = single_tree(false);
    const ParamTree context = object(
        {{"curf_run_context", object({{"schema", 1}})},
         {"run_id", 17},
         {"device", 0},
         {"scenario_id", 0},
         {"scene_version", 0},
         {"frame",
          object({{"crs", ""},
                  {"reference_anchor", ParamTree::list({0, 0, 0})},
                  {"recenter_origin", ParamTree::list({0, 0, 0})}})},
         {"clocks", ParamTree::list({object({{"id", 1}, {"origin_gps_ns", 1}})})},
         {"phases",
          ParamTree::list({object(
              {{"id", 1}, {"clock_id", 1}, {"origin_gps_ns", 1}, {"phase_cycles", 0.0}})})}});
    Stream stream;
    require(is_ok(Stream::create(0, stream)), "consumer stream creation failed");
    const std::uint64_t before = config::detail::yaml_use_count();
    Record record;
    {
      RunContextOwner run_context;
      {
        Session session(options());
        config::Error error{};
        configured(session.configure(pipeline.view(), error), error, "no-YAML tree");
        require(is_ok(session.set_consumer_streams({&stream, 1})), "consumer streams refused");
        configured(RunContextOwner::from_params(context.view(), run_context, error),
                   error,
                   "no-YAML run context");
        RunContext identity{};
        require(is_ok(run_context.context(identity)), "run context view failed");
        configured(session.prepare(identity, run_context.owner(), error), error, "no-YAML prepare");
        record = run(session, false);
        // After close and before the Session's streams are destroyed, as curf-run does.
        require(is_ok(run_context.drain()), "run context drain failed");
      }
    }
    require(config::detail::yaml_use_count() == before,
            "the tree path called into the YAML reader");
    require(record == text_run(single_yaml(false), false),
            "the run with a context differs from the text run");
  }

  void refusals() {
    const ParamTree pipeline = single_tree(false);
    const std::string yaml = single_yaml(false);
    {
      Session session(options());
      config::Error error{};
      configured(session.configure(pipeline.view(), error), error, "first tree");
      require(session.configure(pipeline.view(), error).code == StatusCode::invalid_argument &&
                  session.failure_origin() == CompositionFailureOrigin::internal,
              "a second configure was accepted");
      require(
          session.block_count() == 0 && session.prepare(error).code == StatusCode::invalid_argument,
          "a refused second configure kept the owner open");
    }
    {
      Session session(options());
      config::Error error{};
      configured(session.configure_yaml(view(yaml), nullptr, 0, error), error, "YAML first");
      require(session.configure(pipeline.view(), error).code == StatusCode::invalid_argument &&
                  session.failure_origin() == CompositionFailureOrigin::internal,
              "configure after configure_yaml was accepted");
    }
    {
      Session session(options());
      config::Error error{};
      configured(session.configure(pipeline.view(), error), error, "tree first");
      require(session.configure_yaml(view(yaml), nullptr, 0, error).code ==
                      StatusCode::invalid_argument &&
                  session.failure_origin() == CompositionFailureOrigin::internal,
              "configure_yaml after configure was accepted");
    }
    {
      Session session(options());
      config::Error error{};
      ParamTree bad = pipeline;
      bad.find("execution")->set("pacing", "sometimes");
      require(session.configure(bad.view(), error).code == StatusCode::invalid_argument &&
                  std::string(error.path) == "$.execution.pacing" &&
                  session.failure_origin() == CompositionFailureOrigin::configuration,
              "an invalid execution option was not refused at its path");
      require(session.configure(pipeline.view(), error).code == StatusCode::invalid_argument &&
                  session.failure_origin() == CompositionFailureOrigin::internal,
              "a failed configure did not close the Session");
      require(is_ok(session.close()), "close after a failed configure");
    }
    {
      Session session(options());
      config::Error error{};
      ParamTree bad = pipeline;
      bad.find("stages")->find("node")->set("params", object({{"gain", 1}}));
      require(session.configure(bad.view(), error).code == StatusCode::invalid_argument &&
                  std::string(error.path) == "$.stages.node.params.gain" &&
                  session.failure_origin() == CompositionFailureOrigin::configuration,
              "an unknown stage parameter was not refused at its path");
    }
  }
}  // namespace

int main() {
  try {
    equivalence(single_yaml(false), single_tree(false), false, "source");
    equivalence(single_yaml(true), single_tree(true), true, "echo with inputs");
    equivalence(sparse_yaml(), sparse_tree(), false, "sparse with optional relay");
    no_yaml();
    refusals();
    std::puts("Session tree configuration: PASS");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
}
