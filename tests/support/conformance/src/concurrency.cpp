// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Checks that one model accepts two simultaneous callers.
 *
 * Two harnesses with distinct streams and fixture storage invoke the same
 * model from two threads that start together. Plain models get one harness
 * each; prepared models are created once and shared with a fixture-only
 * companion. Both callers must drain before any shared object is destroyed.
 */
#include "harness.hpp"

namespace curf::testing::detail {
  namespace {
    // Runs both callers on separate threads, released together so their
    // invocations overlap. Both call the model owned by `first`.
    std::array<Status, 2> invoke_concurrently(Harness& first,
                                              Harness& second,
                                              const RunOptions& options) {
      std::mutex mutex;
      std::condition_variable condition;
      unsigned ready = 0;
      bool start = false;
      std::array<Status, 2> statuses{};
      auto invoke = [&](Harness& caller, std::size_t index) {
        {
          std::unique_lock lock(mutex);
          ++ready;
          condition.notify_all();
          condition.wait(lock, [&] { return start; });
        }
        const Status selected = cuda_status(cudaSetDevice(options.device));
        statuses[index] = is_ok(selected) ? caller.execute(first.model.object) : selected;
      };

      std::thread first_caller(invoke, std::ref(first), 0);
      try {
        std::thread second_caller(invoke, std::ref(second), 1);
        {
          std::unique_lock lock(mutex);
          condition.wait(lock, [&] { return ready == 2; });
          start = true;
          condition.notify_all();
        }
        first_caller.join();
        second_caller.join();
      } catch (...) {
        // Release the first caller so it can be joined before rethrowing.
        {
          std::lock_guard lock(mutex);
          start = true;
          condition.notify_all();
        }
        if (first_caller.joinable()) first_caller.join();
        throw;
      }
      return statuses;
    }

    void grade_concurrent_outputs(Harness& first, Harness& second, Emitter& emit) {
      const bool copied_first = first.copy_outputs(emit);
      const bool copied_second = second.copy_outputs(emit);
      need(first.wait(first.stream, "concurrency.copy"));
      need(second.wait(second.stream, "concurrency.copy"));
      if (copied_first)
        grade_outputs(first, emit, CheckId::concurrency, "concurrency.first_stream_reference");
      if (copied_second)
        grade_outputs(second, emit, CheckId::concurrency, "concurrency.second_stream_reference");
    }

    // Prepared models are created once by `first`; `second` owns only fixture
    // tensors and its own streams and execution allocator.
    void run_prepared_concurrency(Registry& registry,
                                  const RegisteredType& type,
                                  const CaseDefinition& definition,
                                  const CaseVariant& variant,
                                  const RunOptions& options,
                                  Emitter& emit,
                                  bool& quarantine,
                                  ProviderStorage* provider) {
      HarnessLifetime lifetime(type, definition, variant, options, quarantine, provider);
      Harness& first = lifetime.get();
      first.concurrent_fixture = std::make_shared<Harness>(type, definition, variant, options);
      Harness& second = *first.concurrent_fixture;
      second.fixture_only = true;
      Status fault = success();

      try {
        // Both companion streams and all fixture tensors exist before the
        // model prepares.
        second.setup();
        first.create(registry);
        need(first.wait(first.stream, "concurrency.prepared"));
        first.load_inputs();
        second.load_inputs();
        need(first.wait(first.producer, "concurrency.inputs"));
        need(second.wait(second.producer, "concurrency.inputs"));
        require(first.stream.handle() != second.stream.handle() &&
                    first.context.exec.alloc != second.context.exec.alloc,
                "prepared concurrent callers share their stream or execution allocator");

        const std::array<Status, 2> statuses = invoke_concurrently(first, second, options);
        for (const Status& status : statuses)
          emit.grade(CheckId::concurrency,
                     "concurrency.concurrent_status",
                     is_ok(status),
                     status,
                     static_cast<double>(status.code),
                     0,
                     "two caller threads invoke one actual prepared subject with distinct "
                     "streams, fixture storage and sealed execution allocators");
        if (is_ok(statuses[0]) && is_ok(statuses[1])) grade_concurrent_outputs(first, second, emit);
        if (definition.checks & kResources) grade_prepared_resources(first, emit);
      } catch (const Problem& problem) {
        fault = problem.status;
      } catch (...) {
        fault = failure(StatusCode::internal, "prepared concurrent setup or caller failed");
      }

      const Status first_drain = first.drain_streams();
      const Status second_drain = second.drain_streams();
      if (!is_ok(first_drain) || !is_ok(second_drain)) {
        const Status failed = !is_ok(first_drain) ? first_drain : second_drain;
        if (is_ok(first.completion_status)) first.completion_status = failed;
        quarantine = true;
        emit.grade(CheckId::ownership,
                   "ownership.concurrent_drain",
                   false,
                   failed,
                   static_cast<double>(failed.code),
                   0,
                   "an uncertain wait retains the complete prepared subject, both callers and "
                   "the complete provider owner");
        return;
      }
      emit.grade(
          CheckId::ownership,
          "ownership.concurrent_drain",
          true,
          success(),
          2,
          2,
          "both caller stream sets complete before the shared prepared subject is destroyed");
      if (factory_failed(first.factory_phase))
        emit.grade(CheckId::abi,
                   "abi.factory_interface_identity",
                   false,
                   fault,
                   0,
                   1,
                   "actual prepared subject and sibling factories must match registration");

      // Runtime teardown destroys the subject while both caller buffers are
      // still owned; the fixture-only companion then closes without a finish.
      const Status first_closed = lifetime.close();
      if (!is_ok(first.completion_status)) {
        emit.grade(CheckId::ownership,
                   "ownership.concurrent_shutdown",
                   false,
                   first.completion_status,
                   static_cast<double>(first.completion_status.code),
                   0,
                   "uncertain runtime teardown retains both complete callers");
        return;
      }
      const Status second_closed = second.close(true);
      if (is_ok(fault) && !is_ok(first_closed)) fault = first_closed;
      if (is_ok(fault) && !is_ok(second_closed)) fault = second_closed;
      if (!is_ok(fault))
        emit.grade(CheckId::concurrency,
                   "concurrency.two_streams",
                   false,
                   fault,
                   static_cast<double>(fault.code),
                   0,
                   "prepared concurrent setup, observations and safe shutdown succeed");
    }
  }  // namespace

  void run_concurrency(Registry& registry,
                       const RegisteredType& type,
                       const CaseDefinition& definition,
                       const CaseVariant& variant,
                       const RunOptions& options,
                       Emitter& emit,
                       bool& quarantine,
                       ProviderStorage* provider) {
    if (type.kind != RegisteredKind::model || !definition.invoke_model) {
      emit.pending(CheckId::concurrency,
                   "concurrency.two_streams",
                   "concurrency provider requires a model invocation");
      return;
    }
    if ((definition.checks & kPreparedRunContext) || definition.model_count != 0) {
      run_prepared_concurrency(registry,
                               type,
                               definition,
                               variant,
                               options,
                               emit,
                               quarantine,
                               provider);
      return;
    }

    auto first_owner = std::make_unique<Harness>(type, definition, variant, options);
    auto second_owner = std::make_unique<Harness>(type, definition, variant, options);
    Harness& first = *first_owner;
    Harness& second = *second_owner;
    Status fault = success();
    try {
      first.create(registry);
      second.create(registry);
      first.load_inputs();
      second.load_inputs();
      need(first.wait(first.producer, "concurrency.inputs"));
      need(second.wait(second.producer, "concurrency.inputs"));

      const std::array<Status, 2> statuses = invoke_concurrently(first, second, options);
      for (const Status& status : statuses) {
        emit.grade(CheckId::concurrency,
                   "concurrency.concurrent_status",
                   is_ok(status),
                   status,
                   static_cast<double>(status.code),
                   0,
                   "same model accepts simultaneous calls with distinct streams and outputs");
      }
      if (is_ok(statuses[0]) && is_ok(statuses[1])) grade_concurrent_outputs(first, second, emit);
    } catch (const Problem& problem) {
      fault = problem.status;
    } catch (...) {
      fault = failure(StatusCode::internal, "concurrent setup or caller thread failed");
    }

    // The second stream can still use first.model, its allocator and
    // workspace even after either invocation returned an error. Drain both
    // harnesses before destroying any object from either.
    const Status first_drain = first.drain_streams();
    const Status second_drain = second.drain_streams();
    if (!is_ok(first_drain) || !is_ok(second_drain)) {
      quarantine = true;
      // Quarantine: undrained streams may still use the storage, so it is never freed.
      first_owner.release();   // NOLINT(bugprone-unused-return-value)
      second_owner.release();  // NOLINT(bugprone-unused-return-value)
      const Status failed = !is_ok(first_drain) ? first_drain : second_drain;
      emit.grade(CheckId::ownership,
                 "ownership.concurrent_drain",
                 false,
                 failed,
                 static_cast<double>(failed.code),
                 0,
                 "unproven completion quarantines both harnesses and their provider storage");
      return;
    }
    emit.grade(CheckId::ownership,
               "ownership.concurrent_drain",
               true,
               success(),
               2,
               2,
               "both concurrent stream sets complete before shared model destruction");

    const Status first_closed = first.close(true);
    const Status second_closed = second.close(true);
    if (factory_failed(first.factory_phase) || factory_failed(second.factory_phase))
      emit.grade(CheckId::abi,
                 "abi.factory_interface_identity",
                 false,
                 fault,
                 0,
                 1,
                 "stage, model and bound model factory creation and identity match registration");
    if (is_ok(fault) && !is_ok(first_closed)) fault = first_closed;
    if (is_ok(fault) && !is_ok(second_closed)) fault = second_closed;
    if (!is_ok(fault))
      emit.grade(CheckId::concurrency,
                 "concurrency.two_streams",
                 false,
                 fault,
                 static_cast<double>(fault.code),
                 0,
                 "same model concurrent calls and observations succeed");
  }
}  // namespace curf::testing::detail
