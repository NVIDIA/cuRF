// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <curf/simulator/runtime/session.hpp>
#include <future>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
  using namespace curf;
  using Clock = std::chrono::steady_clock;
  constexpr ContractId kPayloadId{60001, 1, 0};
  struct Payload {
    std::uint64_t first, second;
  };
  struct Owner {
    int references = 1, retains = 0, releases = 0, reads = 0, uses = 0;
    Payload payload{13, 29};
    ContractOwner handle() noexcept {
      return {this,
              [](void* p) noexcept {
                auto& v = *static_cast<Owner*>(p);
                ++v.references;
                ++v.retains;
                return success();
              },
              [](void* p) noexcept {
                auto& v = *static_cast<Owner*>(p);
                --v.references;
                ++v.releases;
              },
              [](void* p, cudaStream_t) noexcept {
                ++static_cast<Owner*>(p)->reads;
                return success();
              },
              [](void* p, cudaStream_t) noexcept {
                ++static_cast<Owner*>(p)->uses;
                return success();
              }};
    }
  } source_owner;
  std::atomic<int> configured{0}, prepared{0}, executed{0}, finished{0}, destroyed{0};
  void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
  }
  ParamString view(const std::string& text) noexcept { return {text.data(), text.size()}; }
  constexpr PortInfo kPorts[] = {{"value", kPayloadId, false, {}}};
  constexpr PortInfo kOptionalPorts[] = {{"value", kPayloadId, true, {}}};
  // A source publishes every block; a sparse source only odd block indices.
  // An echo republishes its required input; a relay its optional one, and
  // nothing when it is absent.
  enum class Kind { source, echo, sparse, relay };
  constexpr const char* kTypeNames[] = {"session.source",
                                        "session.echo",
                                        "session.sparse",
                                        "session.relay"};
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
  std::atomic<int> relay_calls{0}, relay_absent{0};
  struct CallbackGate {
    Session* session;
    std::atomic<bool> entered{false}, released{false};
    std::atomic<StatusCode> reentrant{StatusCode::internal};
  };
  CallbackGate* callback_gate = nullptr;
  class Stage final : public IStage {
   public:
    explicit Stage(Kind kind) : kind_(kind) {}
    ~Stage() override { ++destroyed; }
    StageInfo info() const noexcept override { return information(kind_); }
    Status configure(const Params&, const ModelBindings&) noexcept override {
      ++configured;
      return success();
    }
    Status prepare(const RunContext&) noexcept override {
      ++prepared;
      return success();
    }
    Status execute(BlockContext& context,
                   const Inputs& inputs,
                   Outputs& outputs) noexcept override {
      ++executed;
      if (callback_gate) {
        auto& gate = *callback_gate;
        gate.reentrant = gate.session->close().code;
        gate.entered.store(true, std::memory_order_release);
        const auto stop = Clock::now() + std::chrono::seconds(5);
        while (!gate.released.load(std::memory_order_acquire)) {
          if (Clock::now() >= stop)
            return failure(StatusCode::work_limit, "bounded Session callback gate timed out");
          std::this_thread::yield();
        }
      }
      if (kind_ == Kind::relay) {
        ++relay_calls;
        const auto* input = inputs.at(0);
        if (!input) {
          ++relay_absent;
          return success();
        }
        return outputs.publish(0, kPayloadId, input->data, input->bytes, input->owner);
      }
      if (kind_ == Kind::echo) {
        const auto* input = inputs.at(0);
        return input ? outputs.publish(0, kPayloadId, input->data, input->bytes, input->owner)
                     : failure(StatusCode::invalid_argument, "missing test input");
      }
      if (kind_ == Kind::sparse && context.header->block_index % 2 == 0) return success();
      const Payload value{static_cast<std::uint64_t>(context.header->block_index),
                          static_cast<std::uint64_t>(context.header->window_begin)};
      return outputs.publish(0, kPayloadId, &value, sizeof(value), source_owner.handle());
    }
    Status finish(const RunContext&) noexcept override {
      ++finished;
      return success();
    }

   private:
    Kind kind_;
  };
  int builtins(curf_registry* registry, const curf_host_info*) {
    static constexpr char description[] = "Session test stage without parameters.";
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
    ComposerOptions v;
    v.builtins = builtins;
    return v;
  }
  std::string yaml(bool echo = false, const std::string& pacing = "") {
    return "curf: {schema: 1}\nstages:\n  node:\n    type: session." +
           std::string(echo ? "echo" : "source") +
           "\n    capacity:\n      outputs: {value: {view_bytes: 16}}\n" +
           (echo ? "      inputs: {value: {view_bytes: 16}}\n" : "") +
           "execution:\n  run_id: 17\n  blocks_in_flight: 2\n  host_queue_depth: 2\n"
           "  completed_queue_depth: 2\n  host_memory_budget: 65536\n"
           "  device_budget_bytes: 1048576\n  pinned_budget_bytes: 1048576\n"
           "  host_budget_bytes: 1048576\n  outputs: [node.value]\n" +
           (echo ? "  inputs: [node.value]\n" : "") + pacing +
           "  blocks:\n    - {block_index: 7, window_begin: 0, window_count: 1, "
           "epoch_gps_ns: 1}\n"
           "    - {block_index: 91, window_begin: 1, window_count: 1, epoch_gps_ns: "
           "1}\n";
  }
  void configure(Session& session, const std::string& text) {
    config::Error error{};
    const auto status = session.configure_yaml(view(text), nullptr, 0, error);
    if (!is_ok(status)) {
      std::fprintf(stderr, "%s: %s\n", error.path, error.message);
      throw std::runtime_error("test Session configuration failed");
    }
    require(is_ok(session.prepare(error)), "test Session prepare failed");
  }
  CompletedBlock next(Session& session) {
    const auto deadline = Clock::now() + std::chrono::seconds(3);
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
  Payload output(const CompletedBlock& frame) {
    OutputLease lease;
    require(is_ok(frame.output(0, 0, lease)), "completed output lookup failed");
    const auto message = lease.view();
    require(message.bytes == sizeof(Payload) && message.data, "complete output POD is absent");
    Payload value;
    std::memcpy(&value, message.data, sizeof(value));
    return value;
  }
  void lifetime() {
    const auto before = destroyed.load(), setup = prepared.load();
    CompletedBlock first, second;
    {
      auto session = std::make_unique<Session>(options());
      configure(*session, yaml());
      require(prepared == setup + 1, "one shared stage prepares once");
      BlockHeader a{}, b{};
      require(is_ok(session->block_at(0, a)) && is_ok(session->block_at(1, b)), "authored headers");
      require(session->step().state != StepState::failed, "idle prepared progress");
      require(session->push(a).state == StepState::accepted, "first admission");
      require(session->push(b).state == StepState::accepted, "second admission");
      first = next(*session);
      second = next(*session);
      require(first.sequence() == 0 && second.sequence() == 1, "FIFO completed sequence");
      require(output(first).first == 7 && output(second).first == 91, "both complete slot values");
      require(session->close().code == StatusCode::work_limit,
              "close reports held completed handles");
      require(session->push(a).state == StepState::failed, "closed Session rejects admission");
      session.reset();
    }
    require(destroyed == before, "completed handles keep the stage owner alive");
    require(output(first).second == 0 && output(second).second == 1,
            "new output leases remain valid after facade destruction");
    first.reset();
    require(destroyed == before, "second generation remains live");
    second.reset();
    require(destroyed == before + 1 && source_owner.references == 1,
            "final completed release performs positive teardown");
  }
  void ingress() {
    Session session(options());
    configure(session, yaml(true));
    std::size_t node = 999, port = 999;
    require(is_ok(session.input_endpoint({"node", 4}, {"value", 5}, node, port)) && node == 0 &&
                port == 0,
            "declared ingress lookup");
    Owner owner;
    InputBinding input{node,
                       port,
                       {kPayloadId, &owner.payload, sizeof(owner.payload), owner.handle()}};
    BlockHeader header{};
    require(is_ok(session.block_at(0, header)), "ingress header");
    require(session.push(header).state == StepState::failed && owner.references == 1,
            "missing ingress fails without acquiring a reference");
    auto invalid = input;
    invalid.message.bytes = sizeof(Payload) + 1;
    require(session.push(header, {&invalid, 1}).state == StepState::failed && owner.references == 1,
            "over-capacity ingress fails without acquiring a reference");
    require(session.push(header, {&input, 1}).state == StepState::accepted,
            "real borrowed ingress accepted");
    auto frame = next(session);
    const auto value = output(frame);
    require(value.first == 13 && value.second == 29 && owner.payload.first == 13 &&
                owner.payload.second == 29,
            "full ingress POD preserved and copied");
    frame.reset();
    require(is_ok(session.close()), "ingress close");
    require(owner.references == 1 && owner.retains == owner.releases && owner.reads > 0 &&
                owner.uses > 0,
            "ingress callbacks and actual owner references balance");
  }
  void pacing(const std::string& schedule) {
    Session session(options());
    configure(session, yaml(false, "  pacing: real_time\n" + schedule));
    require(session.step().state != StepState::failed, "paced idle progress");
    for (std::size_t i = 0; i < 2; ++i) {
      BlockHeader header{};
      require(is_ok(session.block_at(i, header)), "paced authored header");
      Clock::time_point due;
      require(is_ok(session.next_deadline(due)), "paced deadline exists");
      const auto stop = Clock::now() + std::chrono::seconds(3);
      for (;;) {
        const auto result = session.push(header);
        if (result.state == StepState::accepted) {
          require(Clock::now() >= due,
                  "pacing never admits before its unchanged monotonic deadline");
          break;
        }
        require(result.state == StepState::back_pressure && result.pressure == Pressure::pacing,
                "future release reports pacing pressure");
        require(Clock::now() < stop && session.step().state != StepState::failed,
                "bounded pacing wait");
        Clock::time_point same;
        require(is_ok(session.next_deadline(same)) && same == due,
                "pressure does not rebase pacing");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      auto frame = next(session);
      require(output(frame).first == static_cast<std::uint64_t>(header.block_index),
              "paced output identity");
      frame.reset();
    }
    require(is_ok(session.close()), "paced close");
  }
  void invalid_schedules() {
    for (const std::string schedule :
         {"  pacing: real_time\n",
          "  pacing: real_time\n  release_offsets_ns: [0]\n",
          "  pacing: real_time\n  release_offsets_ns: [2, 1]\n",
          "  pacing: real_time\n  release_offsets_ns: [0, 1]\n  replay_rate_hz: 1\n",
          "  pacing: real_time\n  replay_rate_hz: 0\n",
          "  pacing: offline\n  replay_rate_hz: 1\n"}) {
      Session session(options());
      config::Error error{};
      const auto text = yaml(false, schedule);
      require(session.configure_yaml(view(text), nullptr, 0, error).code ==
                  StatusCode::invalid_argument,
              "invalid pacing configuration rejects before dispatch");
    }
    Session session(options());
    configure(session,
              yaml(false, "  pacing: real_time\n  release_offsets_ns: [0, 9223372036854775807]\n"));
    const auto before = executed.load();
    BlockHeader header{};
    require(is_ok(session.block_at(0, header)), "overflow schedule header");
    require(session.push(header).state == StepState::failed && executed == before,
            "complete monotonic schedule overflow rejects before first dispatch");
    require(is_ok(session.close()), "overflow rejection has safe cleanup");
  }
  // A sparse source feeding `consumer` (session.relay or session.echo) over
  // four blocks; both outputs are listed.
  std::string sparse_yaml(const std::string& consumer) {
    std::string text =
        "curf: {schema: 1}\nstages:\n  source:\n    type: session.sparse\n"
        "    capacity:\n      outputs: {value: {view_bytes: 16}}\n"
        "  consumer:\n    type: " +
        consumer +
        "\n    capacity:\n      outputs: {value: {view_bytes: 16}}\n"
        "flows:\n- [source.value, consumer.value]\n"
        "execution:\n  run_id: 17\n  blocks_in_flight: 2\n  host_queue_depth: 2\n"
        "  completed_queue_depth: 2\n  host_memory_budget: 65536\n"
        "  device_budget_bytes: 1048576\n  pinned_budget_bytes: 1048576\n"
        "  host_budget_bytes: 1048576\n  outputs: [source.value, consumer.value]\n"
        "  blocks:\n";
    for (int i = 0; i < 4; ++i)
      text += "    - {block_index: " + std::to_string(i) + ", window_begin: " + std::to_string(i) +
              ", window_count: 1, epoch_gps_ns: 1}\n";
    return text;
  }
  // Odd blocks publish, even ones do not. The optional relay runs on every
  // block; published() and output() report each completed block's outputs.
  void absent_outputs() {
    const int calls = relay_calls, absent = relay_absent;
    require(!CompletedBlock{}.published(0, 0), "an empty completed block reported published");
    Session session(options());
    configure(session, sparse_yaml("session.relay"));
    std::size_t source = 9, relay = 9, source_port = 9, relay_port = 9;
    require(is_ok(session.output_endpoint({"source", 6}, {"value", 5}, source, source_port)) &&
                is_ok(session.output_endpoint({"consumer", 8}, {"value", 5}, relay, relay_port)),
            "sparse endpoints");
    for (std::size_t i = 0; i < 4; ++i) {
      BlockHeader header{};
      require(is_ok(session.block_at(i, header)), "sparse authored header");
      require(session.push(header).state == StepState::accepted, "sparse admission");
      auto frame = next(session);
      const bool odd = header.block_index % 2 != 0;
      require(frame.header().block_index == header.block_index, "sparse completed order");
      require(
          frame.published(source, source_port) == odd && frame.published(relay, relay_port) == odd,
          "published() differs from the per-block publication");
      require(!frame.published(relay, relay_port + 1) && !frame.published(relay + 5, 0),
              "an invalid node or port reported published");
      OutputLease lease;
      const auto status = frame.output(relay, relay_port, lease);
      if (odd) {
        require(is_ok(status) && lease.view().bytes == sizeof(Payload), "published relay output");
        Payload value;
        std::memcpy(&value, lease.view().data, sizeof(value));
        require(value.first == static_cast<std::uint64_t>(header.block_index),
                "relayed output identity");
      } else {
        require(status.code == StatusCode::invalid_argument && !lease.valid() &&
                    std::strcmp(status.message, "output was not published") == 0,
                "an unpublished output did not report invalid_argument");
      }
      lease.reset();
      frame.reset();
      require(!frame.published(relay, relay_port), "a reset completed block reported published");
    }
    require(relay_calls - calls == 4 && relay_absent - absent == 2,
            "the optional relay did not run on every block");
    require(is_ok(session.close()), "sparse close");
  }
  // A required input left unpublished still fails the block, with the stage's
  // message in the Status.
  void required_absent() {
    Session session(options());
    configure(session, sparse_yaml("session.echo"));
    BlockHeader header{};
    require(is_ok(session.block_at(0, header)), "required authored header");
    Status failed = success();
    StepResult result = session.push(header);
    if (result.state == StepState::failed) failed = result.status;
    const auto deadline = Clock::now() + std::chrono::seconds(3);
    while (is_ok(failed)) {
      require(Clock::now() < deadline, "required absent input did not fail");
      result = session.step();
      if (result.state == StepState::failed) {
        failed = result.status;
        break;
      }
      CompletedBlock frame;
      const auto status = session.pull(frame);
      require(status.code != StatusCode::ok, "a block with a missing required input completed");
      if (status.code != StatusCode::work_limit) failed = status;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    require(failed.code == StatusCode::invalid_argument && failed.message &&
                std::string(failed.message).find("required producer output was not published") !=
                    std::string::npos,
            "a required input left unpublished did not fail with its message");
    (void)session.close();
  }
  void concurrent_calls() {
    Session session(options());
    configure(session, yaml());
    BlockHeader first{}, second{};
    require(is_ok(session.block_at(0, first)) && is_ok(session.block_at(1, second)),
            "concurrent test authored headers");
    CallbackGate gate{&session};
    callback_gate = &gate;
    struct ClearHook {
      ~ClearHook() { callback_gate = nullptr; }
    } clear_hook;
    auto active = std::async(std::launch::async, [&] {
      auto result = session.push(first);
      const auto stop = Clock::now() + std::chrono::seconds(3);
      while (result.state != StepState::failed && !gate.entered.load(std::memory_order_acquire) &&
             Clock::now() < stop)
        result = session.step();
      return result;
    });
    struct ReleaseGate {
      CallbackGate& gate;
      ~ReleaseGate() { gate.released.store(true, std::memory_order_release); }
    } release_gate{gate};
    const auto stop = Clock::now() + std::chrono::seconds(3);
    while (!gate.entered.load(std::memory_order_acquire) && Clock::now() < stop)
      std::this_thread::yield();
    require(gate.entered && gate.reentrant == StatusCode::work_limit,
            "callback reentry did not report busy without closing admission");
    require(session.step().status.code == StatusCode::work_limit &&
                session.close().code == StatusCode::work_limit,
            "concurrent facade call did not report busy");
    gate.released.store(true, std::memory_order_release);
    require(active.get().state != StepState::failed, "active facade call did not finish");
    callback_gate = nullptr;
    auto a = next(session);
    const auto first_value = output(a);
    require(first_value.first == static_cast<std::uint64_t>(first.block_index) &&
                first_value.second == static_cast<std::uint64_t>(first.window_begin),
            "full first output after busy calls");
    a.reset();
    require(session.push(second).state == StepState::accepted,
            "busy close incorrectly closed later admission");
    auto b = next(session);
    const auto second_value = output(b);
    require(second_value.first == static_cast<std::uint64_t>(second.block_index) &&
                second_value.second == static_cast<std::uint64_t>(second.window_begin),
            "full second output after busy close");
    b.reset();
    require(is_ok(session.close()), "concurrent-call test positive cleanup");
  }
}  // namespace
int main() {
  try {
    lifetime();
    ingress();
    pacing("  release_offsets_ns: [20000000, 40000000]\n");
    pacing("  replay_rate_hz: 50\n");
    invalid_schedules();
    concurrent_calls();
    absent_outputs();
    required_absent();
    require(configured == prepared && executed > 0 && finished == prepared && destroyed == prepared,
            "each prepared stage has one positive finish and destroy");
    std::puts(
        "Session full PODs, ingress, retained generations, pacing, absent outputs and cleanup: "
        "PASS");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
}
