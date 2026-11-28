// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Composition::stop and Session::stop: after the call no further block is
// accepted (StatusCode::stopped), and at close every IRunFaultObserver stage
// receives the stopped status once, before its finish. A run that never calls
// stop notifies no observer.
#include <chrono>
#include <cstdio>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/run_outcome.hpp>
#include <curf/simulator/runtime/session.hpp>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
  using namespace curf;
  using Clock = std::chrono::steady_clock;
  constexpr ContractId kPayloadId{60002, 1, 0};
  struct Payload {
    std::uint64_t block;
  };
  constexpr PortInfo kPorts[] = {{"value", kPayloadId, false, {}}};

  // A published payload needs an owner; this one keeps no state.
  ContractOwner owner() noexcept {
    static int state = 0;
    return {&state,
            [](void*) noexcept { return success(); },
            [](void*) noexcept {},
            [](void*, cudaStream_t) noexcept { return success(); },
            [](void*, cudaStream_t) noexcept { return success(); }};
  }

  // What the observer saw: notifications, their last code, and whether the
  // notification came before finish.
  struct Record {
    int notified = 0, finished = 0;
    StatusCode code = StatusCode::ok;
    bool notified_before_finish = false;
  } record;

  void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
  }

  class Observer final : public IStage, public IRunFaultObserver {
   public:
    StageInfo info() const noexcept override {
      return {"stop.observer", nullptr, 0, kPorts, 1, nullptr, 0, 0, {}, ReusePolicy::gpu_complete};
    }
    Status configure(const Params&, const ModelBindings&) noexcept override { return success(); }
    Status prepare(const RunContext&) noexcept override { return success(); }
    Status execute(BlockContext& context, const Inputs&, Outputs& outputs) noexcept override {
      const Payload value{static_cast<std::uint64_t>(context.header->block_index)};
      return outputs.publish(0, kPayloadId, &value, sizeof(value), owner());
    }
    void run_faulted(Status fault) noexcept override {
      ++record.notified;
      record.code = fault.code;
      record.notified_before_finish = record.finished == 0;
    }
    Status finish(const RunContext&) noexcept override {
      ++record.finished;
      return success();
    }
  };

  int builtins(curf_registry* registry, const curf_host_info*) {
    static constexpr char description[] = "Stop test stage without parameters.";
    static const ParamSchema schema{.type = ParamType::object,
                                    .description = {description, sizeof(description) - 1}};
    const StageFactory factory{nullptr,
                               [](void*, const Params&, IStage*& out) noexcept {
                                 out = new (std::nothrow) Observer;
                                 return out ? success()
                                            : failure(StatusCode::out_of_memory, "test allocation");
                               },
                               [](void*, IStage* stage) noexcept { delete stage; }};
    const StageInfo
        info{"stop.observer", nullptr, 0, kPorts, 1, nullptr, 0, 0, {}, ReusePolicy::gpu_complete};
    return is_ok(registry->add_stage({info, &schema, factory, {}})) ? 0 : 1;
  }

  ComposerOptions options() {
    ComposerOptions value;
    value.builtins = builtins;
    return value;
  }

  // A Session needs host_memory_budget; a Composition refuses it.
  std::string yaml(bool session) {
    return std::string(
               "curf: {schema: 1}\nstages:\n  node:\n    type: stop.observer\n"
               "    capacity:\n      outputs: {value: {view_bytes: 8}}\n"
               "execution:\n  run_id: 23\n") +
           (session ? "  host_memory_budget: 65536\n" : "") +
           "  device_budget_bytes: 1048576\n  pinned_budget_bytes: 1048576\n"
           "  host_budget_bytes: 1048576\n"
           "  blocks:\n"
           "    - {block_index: 0, window_begin: 0, window_count: 1, epoch_gps_ns: "
           "1}\n"
           "    - {block_index: 1, window_begin: 1, window_count: 1, epoch_gps_ns: "
           "1}\n";
  }

  template <class Facade>
  void configure(Facade& facade, bool session) {
    config::Error error{};
    const std::string text = yaml(session);
    Status status = facade.configure_yaml(param_string(text), nullptr, 0, error);
    if (!is_ok(status)) {
      std::fprintf(stderr, "%s: %s\n", error.path, error.message);
      throw std::runtime_error("test configuration failed");
    }
    require(is_ok(facade.prepare(error)), "test prepare failed");
  }

  // Runs block 0 to completion and, if `stop`, stops before block 1.
  void composition(bool stop) {
    record = {};
    Composition composition(options());
    require(composition.stop().code == StatusCode::invalid_argument,
            "stop before prepare is refused");
    configure(composition, false);
    BlockHeader first{}, second{};
    require(is_ok(composition.block_at(0, first)) && is_ok(composition.block_at(1, second)),
            "authored headers");
    StepResult result = composition.step(first);
    const Clock::time_point deadline = Clock::now() + std::chrono::seconds(5);
    while (result.state != StepState::completed && result.state != StepState::failed &&
           Clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      result = composition.poll();
    }
    require(result.state == StepState::completed, "first block completes");
    if (stop) {
      require(is_ok(composition.stop()) && is_ok(composition.stop()), "stop is idempotent");
      result = composition.step(second);
      require(result.state == StepState::failed && result.status.code == StatusCode::stopped,
              "a stopped Composition refuses the next block");
    }
    require(is_ok(composition.drain()), "drain after a stop succeeds");
    require(record.finished == 1, "the stage finishes once");
    if (stop)
      require(record.notified == 1 && record.code == StatusCode::stopped &&
                  record.notified_before_finish,
              "the observer hears the stop once, before finish");
    else
      require(record.notified == 0, "a run without stop notifies no observer");
  }

  // Pushes and pulls block 0 and, if `stop`, stops before block 1.
  void session(bool stop) {
    record = {};
    Session session(options());
    configure(session, true);
    BlockHeader first{}, second{};
    require(is_ok(session.block_at(0, first)) && is_ok(session.block_at(1, second)),
            "authored headers");
    require(session.push(first).state == StepState::accepted, "first admission");
    const Clock::time_point deadline = Clock::now() + std::chrono::seconds(5);
    for (;;) {
      CompletedBlock frame;
      const Status status = session.pull(frame);
      if (is_ok(status)) break;
      require(status.code == StatusCode::work_limit && Clock::now() < deadline,
              "first block completes");
      require(session.step().state != StepState::failed, "progress");
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (stop) {
      require(is_ok(session.stop()) && is_ok(session.stop()), "stop is idempotent");
      const StepResult result = session.push(second);
      require(result.state == StepState::failed && result.status.code == StatusCode::stopped,
              "a stopped Session refuses the next block");
    }
    require(is_ok(session.close()), "close after a stop succeeds");
    require(record.finished == 1, "the stage finishes once");
    if (stop)
      require(record.notified == 1 && record.code == StatusCode::stopped &&
                  record.notified_before_finish,
              "the observer hears the stop once, before finish");
    else
      require(record.notified == 0, "a run without stop notifies no observer");
  }
}  // namespace

int main() {
  try {
    composition(false);
    composition(true);
    session(false);
    session(true);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
  std::puts("Composition and Session stop: PASS");
  return 0;
}
