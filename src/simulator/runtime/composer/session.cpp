// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Session facade: a queued Composition behind a one-call-at-a-time
// reservation. A concurrent or reentrant call gets a work_limit "busy" result
// instead of blocking, so callbacks and GPU waits never hold a lock.
#include <atomic>
#include <curf/simulator/runtime/session.hpp>
#include <new>

namespace curf {
  namespace {
    constexpr Status kUnavailable{StatusCode::out_of_memory, "Session allocation failed"};
    constexpr Status kBusy{StatusCode::work_limit, "another Session call is active"};
    constexpr StepResult kUnavailableStep{StepState::failed, Pressure::none, -1, kUnavailable};
    constexpr StepResult kBusyStep{StepState::back_pressure, Pressure::progress, -1, kBusy};
  }  // namespace

  struct Session::Impl {
    Composition composition;
    std::atomic_flag active = ATOMIC_FLAG_INIT;

    explicit Impl(const ComposerOptions& options) : composition(options, true) {}

    // Run `operation` under the reservation, or return `blocked` if it is held.
    template <class Result, class Operation>
    Result call(Result blocked, Operation&& operation) noexcept {
      if (active.test_and_set(std::memory_order_acquire)) return blocked;
      struct Release {
        std::atomic_flag& active;
        ~Release() { active.clear(std::memory_order_release); }
      } release{active};
      return operation(composition);
    }
  };

  Session::Session(const ComposerOptions& options) noexcept {
    try {
      impl_ = new Impl(options);
    } catch (...) {
      impl_ = nullptr;  // Every member function checks for a missing Impl.
    }
  }

  Session::~Session() {
    static_cast<void>(close());  // A destructor cannot report a failure.
    delete impl_;
  }

  Status Session::load_plugin(const PluginRequest& request, config::Error& error) noexcept {
    return impl_ ? impl_->call(kBusy,
                               [&](Composition& composition) {
                                 return composition.load_plugin(request, error);
                               })
                 : kUnavailable;
  }

  const Registry& Session::registry() const noexcept {
    if (impl_) return impl_->composition.registry();
    static const Registry empty({0, 0, 0, 0});
    return empty;
  }

  CompositionFailureOrigin Session::failure_origin() const noexcept {
    return impl_ ? impl_->composition.failure_origin() : CompositionFailureOrigin::internal;
  }

  Status Session::configure_yaml(ParamString text,
                                 const CompositionOverride* overrides,
                                 std::size_t count,
                                 config::Error& error) noexcept {
    return impl_ ? impl_->call(kBusy,
                               [&](Composition& composition) {
                                 return composition.configure_yaml(text, overrides, count, error);
                               })
                 : kUnavailable;
  }

  Status Session::configure(const Params& pipeline, config::Error& error) noexcept {
    return impl_ ? impl_->call(kBusy,
                               [&](Composition& composition) {
                                 return composition.configure(pipeline, error);
                               })
                 : kUnavailable;
  }

  Status Session::load_antenna_table(ParamString model, const AntennaTableGrid& grid) noexcept {
    return impl_ ? impl_->call(kBusy,
                               [&](Composition& composition) {
                                 return composition.load_antenna_table(model, grid);
                               })
                 : kUnavailable;
  }

  Status Session::stop() noexcept {
    return impl_ ? impl_->call(kBusy, [&](Composition& composition) { return composition.stop(); })
                 : kUnavailable;
  }

  Status Session::check(config::Error& error) noexcept {
    return impl_ ? impl_->call(kBusy,
                               [&](Composition& composition) { return composition.check(error); })
                 : kUnavailable;
  }

  Status Session::check_without_run_context(config::Error& error) const noexcept {
    return impl_ ? impl_->composition.check_without_run_context(error) : kUnavailable;
  }

  Status Session::prepare(config::Error& error) noexcept {
    return impl_ ? impl_->call(kBusy,
                               [&](Composition& composition) { return composition.prepare(error); })
                 : kUnavailable;
  }

  Status Session::set_consumer_streams(std::span<const Stream> streams) noexcept {
    return impl_ ? impl_->call(kBusy,
                               [&](Composition& composition) {
                                 return composition.session_consumer_streams(streams);
                               })
                 : kUnavailable;
  }

  Status Session::prepare(const RunContext& run,
                          const ContractOwner& owner,
                          config::Error& error) noexcept {
    return impl_ ? impl_->call(kBusy,
                               [&](Composition& composition) {
                                 return composition.prepare(run, owner, error);
                               })
                 : kUnavailable;
  }

  std::size_t Session::block_count() const noexcept {
    return impl_ ? impl_->composition.block_count() : 0;
  }

  std::size_t Session::authored_block_count() const noexcept {
    return impl_ ? impl_->composition.authored_block_count() : 0;
  }

  Status Session::authored_block_at(std::size_t index, BlockHeader& out) const noexcept {
    return impl_ ? impl_->call(kBusy,
                               [&](Composition& composition) {
                                 return composition.authored_block_at(index, out);
                               })
                 : kUnavailable;
  }

  Status Session::graph_stats(GraphStats& out) const noexcept {
    return impl_
               ? impl_->call(kBusy,
                             [&](Composition& composition) { return composition.graph_stats(out); })
               : kUnavailable;
  }

  Status Session::plan_report(PlanReport& out) const noexcept {
    return impl_
               ? impl_->call(kBusy,
                             [&](Composition& composition) { return composition.plan_report(out); })
               : kUnavailable;
  }

  std::size_t Session::plan_contribution_count() const noexcept {
    return impl_ ? impl_->composition.plan_contribution_count() : 0;
  }

  Status Session::plan_contribution(std::size_t index, PlanContribution& out) const noexcept {
    return impl_ ? impl_->call(kBusy,
                               [&](Composition& composition) {
                                 return composition.plan_contribution(index, out);
                               })
                 : kUnavailable;
  }

  Status Session::block_at(std::size_t index, BlockHeader& out) const noexcept {
    return impl_ ? impl_->call(
                       kBusy,
                       [&](Composition& composition) { return composition.block_at(index, out); })
                 : kUnavailable;
  }

  std::size_t Session::output_count() const noexcept {
    return impl_ ? impl_->composition.output_count() : 0;
  }

  Status Session::output_at(std::size_t index,
                            ParamString& stage,
                            ParamString& port) const noexcept {
    return impl_ ? impl_->call(kBusy,
                               [&](Composition& composition) {
                                 return composition.output_at(index, stage, port);
                               })
                 : kUnavailable;
  }

  Status Session::input_endpoint(ParamString stage,
                                 ParamString port,
                                 std::size_t& node,
                                 std::size_t& input) const noexcept {
    return impl_
               ? impl_->call(kBusy,
                             [&](Composition& composition) {
                               return composition.session_endpoint(stage, port, true, node, input);
                             })
               : kUnavailable;
  }

  Status Session::output_endpoint(ParamString stage,
                                  ParamString port,
                                  std::size_t& node,
                                  std::size_t& output) const noexcept {
    return impl_ ? impl_->call(
                       kBusy,
                       [&](Composition& composition) {
                         return composition.session_endpoint(stage, port, false, node, output);
                       })
                 : kUnavailable;
  }

  StepResult Session::push(const BlockHeader& header,
                           std::span<const InputBinding> inputs) noexcept {
    return impl_ ? impl_->call(kBusyStep,
                               [&](Composition& composition) {
                                 return composition.session_push(header, inputs);
                               })
                 : kUnavailableStep;
  }

  StepResult Session::step() noexcept {
    return impl_ ? impl_->call(kBusyStep,
                               [](Composition& composition) { return composition.session_step(); })
                 : kUnavailableStep;
  }

  Status Session::pull(CompletedBlock& out) noexcept {
    return impl_ ? impl_->call(
                       kBusy,
                       [&](Composition& composition) { return composition.session_pull(out); })
                 : kUnavailable;
  }

  Status Session::next_deadline(std::chrono::steady_clock::time_point& out) const noexcept {
    return impl_ ? impl_->call(
                       kBusy,
                       [&](Composition& composition) { return composition.session_deadline(out); })
                 : kUnavailable;
  }

  Status Session::rearm(const DwellUpdate& update) noexcept {
    return impl_ ? impl_->call(
                       kBusy,
                       [&](Composition& composition) { return composition.session_rearm(update); })
                 : kUnavailable;
  }

  Status Session::restage(const DwellUpdate& update) noexcept {
    return impl_ ? impl_->call(kBusy,
                               [&](Composition& composition) {
                                 return composition.session_restage(update);
                               })
                 : kUnavailable;
  }

  Status Session::close() noexcept {
    return impl_ ? impl_->call(kBusy,
                               [](Composition& composition) { return composition.session_close(); })
                 : success();
  }
}  // namespace curf
